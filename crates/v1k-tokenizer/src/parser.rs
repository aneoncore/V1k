use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String, // JSON string (OpenAI format)
}

#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Thinking,
    Content,
    ToolCall,
}

/// Incremental streaming parser for `<think>...</think>` reasoning blocks and
/// Qwen3.8 XML / JSON `<tool_call>...</tool_call>` blocks.
pub struct StreamParser {
    state: State,
    buf: String,
    tool_buf: String,
    utf8_pending: Vec<u8>,
    stop_seqs: Vec<String>,
    stopped: bool,
}

impl StreamParser {
    pub fn new(start_in_thinking: bool, stop_seqs: Vec<String>) -> Self {
        Self {
            state: if start_in_thinking { State::Thinking } else { State::Content },
            buf: String::new(),
            tool_buf: String::new(),
            utf8_pending: Vec::new(),
            stop_seqs,
            stopped: false,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Push raw decoded bytes from one token; returns any newly completed events.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<StreamEvent> {
        if self.stopped {
            return Vec::new();
        }
        self.utf8_pending.extend_from_slice(bytes);
        // Decode valid UTF-8 prefix, leaving incomplete trailing multi-byte sequence in utf8_pending
        let mut text = String::new();
        loop {
            match std::str::from_utf8(&self.utf8_pending) {
                Ok(s) => {
                    text.push_str(s);
                    self.utf8_pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        text.push_str(std::str::from_utf8(&self.utf8_pending[..valid]).unwrap());
                    }
                    if let Some(err_len) = e.error_len() {
                        text.push('\u{FFFD}');
                        self.utf8_pending.drain(..valid + err_len);
                    } else {
                        self.utf8_pending.drain(..valid);
                        break;
                    }
                }
            }
        }
        if text.is_empty() {
            return Vec::new();
        }
        self.push_str(&text)
    }

    pub fn push_str(&mut self, chunk: &str) -> Vec<StreamEvent> {
        if self.stopped {
            return Vec::new();
        }
        self.buf.push_str(chunk);
        self.drain(false)
    }

    pub fn finish(&mut self) -> Vec<StreamEvent> {
        if !self.utf8_pending.is_empty() {
            let s = String::from_utf8_lossy(&self.utf8_pending).into_owned();
            self.utf8_pending.clear();
            self.buf.push_str(&s);
        }
        self.drain(true)
    }

    fn drain(&mut self, eof: bool) -> Vec<StreamEvent> {
        let mut events = Vec::new();

        // Check user stop sequences first
        if !self.stop_seqs.is_empty() {
            let mut best_stop: Option<usize> = None;
            for stop in &self.stop_seqs {
                if !stop.is_empty() {
                    if let Some(pos) = self.buf.find(stop.as_str()) {
                        best_stop = Some(best_stop.map_or(pos, |b| b.min(pos)));
                    }
                }
            }
            if let Some(pos) = best_stop {
                self.buf.truncate(pos);
                self.stopped = true;
                let mut rest = self.drain_state_machine(true);
                events.append(&mut rest);
                return events;
            }
        }

        let mut rest = self.drain_state_machine(eof);
        events.append(&mut rest);
        events
    }

    fn max_guard_len(&self) -> usize {
        let tag_guard = match self.state {
            State::Thinking => "</think>".len(),
            State::Content => "<tool_call>".len().max("<think>".len()),
            State::ToolCall => "</tool_call>".len(),
        };
        let stop_guard = self.stop_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
        tag_guard.max(stop_guard)
    }

    fn drain_state_machine(&mut self, eof: bool) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        loop {
            match self.state {
                State::Thinking => {
                    if let Some(idx) = self.buf.find("</think>") {
                        let before = self.buf[..idx].to_string();
                        if !before.is_empty() {
                            events.push(StreamEvent::Reasoning(before));
                        }
                        self.buf.drain(..idx + "</think>".len());
                        // Trim leading newlines after </think>
                        let trimmed = self.buf.trim_start_matches('\n').len();
                        let strip = self.buf.len() - trimmed;
                        if strip > 0 {
                            self.buf.drain(..strip);
                        }
                        self.state = State::Content;
                        continue;
                    }
                    let keep = if eof { 0 } else { self.max_guard_len() };
                    if self.buf.len() > keep {
                        let mut cut = self.buf.len() - keep;
                        while cut > 0 && !self.buf.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        if cut > 0 {
                            let piece = self.buf.drain(..cut).collect::<String>();
                            events.push(StreamEvent::Reasoning(piece));
                        }
                    }
                    break;
                }
                State::Content => {
                    if let Some(idx) = self.buf.find("<tool_call>") {
                        let before = self.buf[..idx].to_string();
                        if !before.is_empty() {
                            events.push(StreamEvent::Content(before));
                        }
                        self.buf.drain(..idx + "<tool_call>".len());
                        self.tool_buf.clear();
                        self.state = State::ToolCall;
                        continue;
                    }
                    let keep = if eof { 0 } else { self.max_guard_len() };
                    if self.buf.len() > keep {
                        let mut cut = self.buf.len() - keep;
                        while cut > 0 && !self.buf.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        if cut > 0 {
                            let piece = self.buf.drain(..cut).collect::<String>();
                            events.push(StreamEvent::Content(piece));
                        }
                    }
                    break;
                }
                State::ToolCall => {
                    if let Some(idx) = self.buf.find("</tool_call>") {
                        self.tool_buf.push_str(&self.buf[..idx]);
                        self.buf.drain(..idx + "</tool_call>".len());
                        if let Some(tc) = parse_tool_call_body(&self.tool_buf) {
                            events.push(StreamEvent::ToolCall(tc));
                        } else if !self.tool_buf.trim().is_empty() {
                            events.push(StreamEvent::Content(format!(
                                "<tool_call>{}</tool_call>",
                                self.tool_buf
                            )));
                        }
                        self.tool_buf.clear();
                        self.state = State::Content;
                        continue;
                    }
                    if eof {
                        self.tool_buf.push_str(&self.buf);
                        self.buf.clear();
                        if let Some(tc) = parse_tool_call_body(&self.tool_buf) {
                            events.push(StreamEvent::ToolCall(tc));
                        } else if !self.tool_buf.is_empty() {
                            events.push(StreamEvent::Content(format!("<tool_call>{}", self.tool_buf)));
                        }
                        self.tool_buf.clear();
                        self.state = State::Content;
                    }
                    break;
                }
            }
        }
        events
    }
}

/// Parse either Qwen3.8 XML `<function=NAME><parameter=K>V</parameter></function>`
/// OR standard JSON `{"name":"...","arguments":{...}}`.
pub fn parse_tool_call_body(raw: &str) -> Option<ParsedToolCall> {
    let body = raw.trim();
    if body.is_empty() {
        return None;
    }
    let id = format!("call_{}", &Uuid::new_v4().simple().to_string()[..12]);

    // 1. JSON format
    if body.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<Value>(body) {
            if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
                let args = match v.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                    None => "{}".to_string(),
                };
                return Some(ParsedToolCall {
                    id,
                    name: name.to_string(),
                    arguments: args,
                });
            }
        }
    }

    // 2. Qwen3.8 XML format: <function=NAME> ... <parameter=K>V</parameter> ... </function>
    let fstart = body.find("<function=")?;
    let after_eq = &body[fstart + "<function=".len()..];
    let name_end = after_eq.find('>')?;
    let name = after_eq[..name_end].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let inner_start = fstart + "<function=".len() + name_end + 1;
    let inner_end = body[inner_start..]
        .find("</function>")
        .map(|i| inner_start + i)
        .unwrap_or(body.len());
    let mut rest = &body[inner_start..inner_end];
    let mut params = Map::new();

    while let Some(pstart) = rest.find("<parameter=") {
        let after_peq = &rest[pstart + "<parameter=".len()..];
        let Some(pname_end) = after_peq.find('>') else { break };
        let pname = after_peq[..pname_end].trim().to_string();
        let vstart = pstart + "<parameter=".len() + pname_end + 1;
        let vend = rest[vstart..]
            .find("</parameter>")
            .map(|i| vstart + i)
            .unwrap_or(rest.len());
        let raw_val = &rest[vstart..vend];
        // Strip single leading/trailing newline from XML block formatting
        let val_str = raw_val
            .strip_prefix('\n')
            .unwrap_or(raw_val)
            .strip_suffix('\n')
            .unwrap_or(raw_val.strip_prefix('\n').unwrap_or(raw_val));
        let json_val = serde_json::from_str::<Value>(val_str.trim())
            .ok()
            .filter(|v| !matches!(v, Value::String(_)) && (val_str.trim().starts_with('{') || val_str.trim().starts_with('[') || val_str.trim() == "true" || val_str.trim() == "false" || val_str.trim() == "null" || val_str.trim().parse::<f64>().is_ok()))
            .unwrap_or_else(|| Value::String(val_str.to_string()));
        params.insert(pname, json_val);
        let next = if vend + "</parameter>".len() <= rest.len() {
            vend + "</parameter>".len()
        } else {
            rest.len()
        };
        rest = &rest[next..];
    }

    Some(ParsedToolCall {
        id,
        name,
        arguments: serde_json::to_string(&Value::Object(params)).unwrap_or_else(|_| "{}".to_string()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_think_content_and_xml_tool_call() {
        let mut p = StreamParser::new(true, vec![]);
        let ev1 = p.push_str("Let me check.\n</think>\n\nSure!\n<tool_call>\n<function=read_file>\n<parameter=path>\n/tmp/a.txt\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>");
        let mut all = ev1;
        all.extend(p.finish());
        assert!(all.iter().any(|e| matches!(e, StreamEvent::Reasoning(r) if r.contains("Let me check."))));
        assert!(all.iter().any(|e| matches!(e, StreamEvent::Content(c) if c.contains("Sure!"))));
        let tc = all.iter().find_map(|e| match e {
            StreamEvent::ToolCall(t) => Some(t),
            _ => None,
        }).expect("tool call parsed");
        assert_eq!(tc.name, "read_file");
        let v: Value = serde_json::from_str(&tc.arguments).unwrap();
        assert_eq!(v["path"], "/tmp/a.txt");
        assert_eq!(v["limit"], 50);
    }

    #[test]
    fn parses_json_tool_call() {
        let tc = parse_tool_call_body(r#"{"name":"get_weather","arguments":{"city":"Chicago"}}"#).unwrap();
        assert_eq!(tc.name, "get_weather");
        let v: Value = serde_json::from_str(&tc.arguments).unwrap();
        assert_eq!(v["city"], "Chicago");
    }
}
