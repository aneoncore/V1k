use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub enable_thinking: bool,
    pub reasoning_effort: String, // "xhigh" | "medium" | "low"
    pub add_generation_prompt: bool,
    pub preserve_thinking: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            enable_thinking: true,
            reasoning_effort: "xhigh".to_string(),
            add_generation_prompt: true,
            preserve_thinking: true,
        }
    }
}

/// Extract image URLs/data-URIs in order and render message content to text (with vision placeholders).
pub fn render_content(content: &Value, images_out: &mut Vec<String>) -> String {
    match content {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                let ty = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if ty == "text" {
                    if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                        out.push_str(t);
                    }
                } else if ty == "image_url" || ty == "image" || item.get("image_url").is_some() || item.get("image").is_some() {
                    let src: Option<String> = item
                        .get("image_url")
                        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str())))
                        .or_else(|| item.get("image").and_then(|v| v.as_str()))
                        .map(|s| s.to_string())
                        .or_else(|| {
                            // Messages API format: {type:"image", source:{type:"base64", media_type, data}}
                            item.get("source").and_then(|s| {
                                let stype = s.get("type").and_then(|t| t.as_str()).unwrap_or("base64");
                                if stype == "url" {
                                    return s.get("url").and_then(|u| u.as_str()).map(|u| u.to_string());
                                }
                                let data = s.get("data")?.as_str()?;
                                let mt = s.get("media_type").and_then(|m| m.as_str()).unwrap_or("image/png");
                                Some(format!("data:{};base64,{}", mt, data))
                            })
                        });
                    if let Some(u) = src {
                        images_out.push(u);
                        out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                    }
                }
            }
            out
        }
        other => other.to_string(),
    }
}

/// Character-for-character faithful native Rust renderer for Qwen3.5 / Qwen3.8 chat_template.jinja.
pub fn render_qwen_chat(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    opts: &RenderOptions,
) -> (String, Vec<String>) {
    let mut out = String::with_capacity(4096);
    let mut images = Vec::new();

    // 1. Merge leading system/developer messages
    let mut num_sys = 0usize;
    let mut merged_system = String::new();
    for (i, m) in messages.iter().enumerate() {
        if num_sys == i && (m.role == "system" || m.role == "developer") {
            let mut dummy_imgs = Vec::new();
            let c = render_content(&m.content, &mut dummy_imgs).trim().to_string();
            if !c.is_empty() {
                if !merged_system.is_empty() {
                    merged_system.push('\n');
                }
                merged_system.push_str(&c);
            }
            num_sys += 1;
        }
    }

    // 2. Reasoning effort instructions
    let reasoning_instructions = if opts.enable_thinking {
        match opts.reasoning_effort.as_str() {
            "high" | "xhigh" | "" => "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
            "low" => "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
            _ => "",
        }
    } else {
        ""
    };

    // 3. System + Tools block
    let has_tools = tools.map(|t| !t.is_empty()).unwrap_or(false);
    if has_tools {
        let tools = tools.unwrap();
        out.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            out.push_str(reasoning_instructions);
            out.push_str("\n\n");
        }
        out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for tool in tools {
            out.push('\n');
            out.push_str(&serde_json::to_string(tool).unwrap_or_default());
        }
        out.push_str("\n</tools>");
        out.push_str("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        if !merged_system.is_empty() {
            out.push_str("\n\n");
            out.push_str(&merged_system);
        }
        out.push_str("<|im_end|>\n");
    } else if !merged_system.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            out.push_str(reasoning_instructions);
            out.push_str("\n\n");
        }
        out.push_str(&merged_system);
        out.push_str("<|im_end|>\n");
    } else if !reasoning_instructions.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(reasoning_instructions);
        out.push_str("<|im_end|>\n");
    }

    // 4. Find last non-tool-response user message
    let mut last_query_index = messages.len().saturating_sub(1);
    for i in (0..messages.len()).rev() {
        if messages[i].role == "user" {
            let mut dummy = Vec::new();
            let c = render_content(&messages[i].content, &mut dummy);
            let ct = c.trim();
            if !(ct.starts_with("<tool_response>") && ct.ends_with("</tool_response>")) {
                last_query_index = i;
                break;
            }
        }
    }

    // 5. Render non-system messages
    for i in num_sys..messages.len() {
        let m = &messages[i];
        let content = render_content(&m.content, &mut images).trim().to_string();
        match m.role.as_str() {
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let rc = m.reasoning_content.as_deref().unwrap_or("").trim();
                if opts.preserve_thinking || i > last_query_index {
                    out.push_str("<|im_start|>assistant\n<think>\n");
                    out.push_str(rc);
                    out.push_str("\n</think>\n\n");
                    out.push_str(&content);
                } else {
                    out.push_str("<|im_start|>assistant\n");
                    out.push_str(&content);
                }
                if let Some(tcs) = &m.tool_calls {
                    for (ti, tc) in tcs.iter().enumerate() {
                        let func = tc.get("function").unwrap_or(tc);
                        let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("unknown");
                        if ti == 0 {
                            if !content.is_empty() {
                                out.push_str("\n\n<tool_call>\n<function=");
                            } else {
                                out.push_str("<tool_call>\n<function=");
                            }
                        } else {
                            out.push_str("\n<tool_call>\n<function=");
                        }
                        out.push_str(name);
                        out.push_str(">\n");
                        let args_val = match func.get("arguments") {
                            Some(Value::String(s)) if !s.trim().is_empty() => {
                                serde_json::from_str::<Value>(s).unwrap_or(Value::Null)
                            }
                            Some(v) => v.clone(),
                            None => Value::Null,
                        };
                        if let Value::Object(map) = args_val {
                            for (k, v) in map {
                                out.push_str("<parameter=");
                                out.push_str(&k);
                                out.push_str(">\n");
                                match v {
                                    Value::String(vs) => out.push_str(&vs),
                                    other => out.push_str(&serde_json::to_string(&other).unwrap_or_default()),
                                }
                                out.push_str("\n</parameter>\n");
                            }
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_is_tool = i > num_sys && messages[i - 1].role == "tool";
                let next_is_tool = i + 1 < messages.len() && messages[i + 1].role == "tool";
                if !prev_is_tool {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(&content);
                out.push_str("\n</tool_response>");
                if !next_is_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            _ => {
                // Treat unexpected mid-conversation system/developer as user note
                out.push_str("<|im_start|>user\n");
                out.push_str(&content);
                out.push_str("<|im_end|>\n");
            }
        }
    }

    if opts.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if opts.enable_thinking {
            out.push_str("<think>\n");
        } else {
            out.push_str("<think>\n\n</think>\n\n");
        }
    }
    (out, images)
}

/// Native Mistral-5 chat renderer ([INST] ... [/INST]).
pub fn render_mistral_chat(messages: &[ChatMessage], tools: Option<&[Value]>) -> (String, Vec<String>) {
    let mut out = String::with_capacity(4096);
    let mut images = Vec::new();
    let mut sys = String::new();
    for m in messages {
        if m.role == "system" || m.role == "developer" {
            let mut d = Vec::new();
            let c = render_content(&m.content, &mut d);
            if !sys.is_empty() {
                sys.push('\n');
            }
            sys.push_str(c.trim());
        }
    }
    if let Some(ts) = tools {
        if !ts.is_empty() {
            if !sys.is_empty() {
                sys.push_str("\n\n");
            }
            sys.push_str("Available tools:\n");
            sys.push_str(&serde_json::to_string(ts).unwrap_or_default());
        }
    }
    let mut first_user = true;
    for m in messages {
        match m.role.as_str() {
            "system" | "developer" => {}
            "user" | "tool" => {
                let c = render_content(&m.content, &mut images);
                out.push_str("[INST] ");
                if first_user && !sys.is_empty() {
                    out.push_str(&sys);
                    out.push_str("\n\n");
                    first_user = false;
                }
                out.push_str(c.trim());
                out.push_str(" [/INST]");
            }
            "assistant" => {
                let c = render_content(&m.content, &mut images);
                out.push_str(c.trim());
                out.push_str("</s>");
            }
            _ => {}
        }
    }
    (out, images)
}
