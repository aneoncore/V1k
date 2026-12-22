use anyhow::{Context, Result};
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct TokenizerMeta {
    #[serde(default)]
    pre_pattern: Option<String>,
    #[serde(default)]
    special_ids: FxHashMap<String, u32>,
    #[serde(default)]
    add_bos_token: bool,
}

pub struct QwenBpeTokenizer {
    vocab: FxHashMap<String, u32>,
    inv_vocab: Vec<String>,
    merges: FxHashMap<(u32, u32), (u32, u32)>, // (a, b) -> (rank, merged_id)
    special_tokens: Vec<(String, u32)>,        // sorted longest-first
    pre_re: Regex,
    byte_to_char: [char; 256],
    char_to_byte: FxHashMap<char, u8>,
    eos_id: u32,
    eot_id: u32,
    bos_id: u32,
    add_bos: bool,
    image_pad_id: Option<u32>,
}

fn build_byte_tables() -> ([char; 256], FxHashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = FxHashMap::default();
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

impl QwenBpeTokenizer {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let meta_str = std::fs::read_to_string(dir.join("tokenizer.json"))
            .with_context(|| format!("missing tokenizer.json in {}", dir.display()))?;
        let meta: TokenizerMeta = serde_json::from_str(&meta_str)?;

        let vocab_str = std::fs::read_to_string(dir.join("vocab.json"))
            .context("failed to read vocab.json")?;
        let vocab: FxHashMap<String, u32> = serde_json::from_str(&vocab_str)?;

        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let mut inv_vocab = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            inv_vocab[id as usize] = tok.clone();
        }

        let mut special_tokens = Vec::new();
        let tt_path = dir.join("token_type.json");
        if tt_path.exists() {
            let tt_str = std::fs::read_to_string(&tt_path)?;
            let tt: Vec<u8> = serde_json::from_str(&tt_str)?;
            for (id, &ty) in tt.iter().enumerate() {
                if (ty == 3 || ty == 4) && id < inv_vocab.len() && !inv_vocab[id].is_empty() {
                    special_tokens.push((inv_vocab[id].clone(), id as u32));
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let merges_str = std::fs::read_to_string(dir.join("merges.txt"))
            .context("failed to read merges.txt")?;
        let mut merges = FxHashMap::default();
        merges.reserve(250_000);
        let mut rank = 0u32;
        for line in merges_str.lines() {
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                if let (Some(&ia), Some(&ib)) = (vocab.get(a), vocab.get(b)) {
                    let mut ab = String::with_capacity(a.len() + b.len());
                    ab.push_str(a);
                    ab.push_str(b);
                    if let Some(&iab) = vocab.get(&ab) {
                        merges.insert((ia, ib), (rank, iab));
                    }
                }
                rank += 1;
            }
        }

        let pat = meta.pre_pattern.unwrap_or_else(|| {
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+".to_string()
        });
        let pre_re = Regex::new(&pat).context("failed to compile BPE pre-tokenizer regex")?;
        let (byte_to_char, char_to_byte) = build_byte_tables();

        let eos_id = meta
            .special_ids
            .get("tokenizer.ggml.eos_token_id")
            .copied()
            .or_else(|| vocab.get("<|im_end|>").copied())
            .unwrap_or(248046);
        let eot_id = vocab.get("<|endoftext|>").copied().unwrap_or(248044);
        let bos_id = meta
            .special_ids
            .get("tokenizer.ggml.bos_token_id")
            .copied()
            .unwrap_or(eot_id);
        let image_pad_id = vocab.get("<|image_pad|>").copied();

        Ok(Self {
            vocab,
            inv_vocab,
            merges,
            special_tokens,
            pre_re,
            byte_to_char,
            char_to_byte,
            eos_id,
            eot_id,
            bos_id,
            add_bos: meta.add_bos_token,
            image_pad_id,
        })
    }

    pub fn eos_id(&self) -> u32 {
        self.eos_id
    }
    pub fn eot_id(&self) -> u32 {
        self.eot_id
    }
    pub fn image_pad_id(&self) -> Option<u32> {
        self.image_pad_id
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut mapped = String::with_capacity(piece.len() * 2);
        for &b in piece.as_bytes() {
            mapped.push(self.byte_to_char[b as usize]);
        }
        if let Some(&id) = self.vocab.get(&mapped) {
            out.push(id);
            return;
        }
        let mut ids: Vec<u32> = Vec::with_capacity(piece.len());
        let mut buf = [0u8; 4];
        for ch in mapped.chars() {
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.vocab.get(s) {
                ids.push(id);
            }
        }
        if ids.len() <= 1 {
            out.extend_from_slice(&ids);
            return;
        }
        loop {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..(ids.len() - 1) {
                if let Some(&(r, m)) = self.merges.get(&(ids[i], ids[i + 1])) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = i;
                        best_merged = m;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            ids[best_idx] = best_merged;
            ids.remove(best_idx + 1);
            if ids.len() <= 1 {
                break;
            }
        }
        out.extend_from_slice(&ids);
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let mut pos = 0;
        let bytes = text.len();
        while pos < bytes {
            match self.pre_re.find_from_pos(text, pos) {
                Ok(Some(m)) => {
                    if m.start() > pos {
                        self.encode_piece(&text[pos..m.start()], out);
                    }
                    self.encode_piece(m.as_str(), out);
                    pos = m.end();
                }
                _ => {
                    self.encode_piece(&text[pos..], out);
                    break;
                }
            }
        }
    }

    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        if self.add_bos {
            out.push(self.bos_id);
        }
        if !parse_special || self.special_tokens.is_empty() {
            self.encode_plain(text, &mut out);
            return out;
        }
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (tok, id) in &self.special_tokens {
                if let Some(idx) = rest.find(tok.as_str()) {
                    match earliest {
                        None => earliest = Some((idx, tok.len(), *id)),
                        Some((e_idx, e_len, _)) => {
                            if idx < e_idx || (idx == e_idx && tok.len() > e_len) {
                                earliest = Some((idx, tok.len(), *id));
                            }
                        }
                    }
                    if idx == 0 {
                        break;
                    }
                }
            }
            match earliest {
                Some((idx, len, id)) => {
                    if idx > 0 {
                        self.encode_plain(&rest[..idx], &mut out);
                    }
                    out.push(id);
                    rest = &rest[idx + len..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let idx = id as usize;
        if idx >= self.inv_vocab.len() {
            return Vec::new();
        }
        let s = &self.inv_vocab[idx];
        if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
            return s.as_bytes().to_vec();
        }
        let mut bytes = Vec::with_capacity(s.len());
        for ch in s.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        bytes
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            raw.extend_from_slice(&self.token_bytes(id));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}
