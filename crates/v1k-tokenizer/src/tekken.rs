use anyhow::{Context, Result};
use base64::Engine as _;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TekkenEntry>,
}

#[derive(Debug, Deserialize)]
struct TekkenConfig {
    default_num_special_tokens: u32,
}

#[derive(Debug, Deserialize)]
struct TekkenEntry {
    token_bytes: String,
}

pub struct MistralTekkenTokenizer {
    bytes_to_id: FxHashMap<Vec<u8>, u32>,
    id_to_bytes: Vec<Vec<u8>>,
    special_offset: u32,
    max_tok_len: usize,
}

impl MistralTekkenTokenizer {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let path = dir.as_ref().join("tekken.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("missing tekken.json in {}", dir.as_ref().display()))?;
        let tk: TekkenFile = serde_json::from_str(&text)?;
        let off = tk.config.default_num_special_tokens;
        let total = off as usize + tk.vocab.len();
        let mut id_to_bytes = vec![Vec::new(); total];
        let mut bytes_to_id = FxHashMap::default();
        bytes_to_id.reserve(tk.vocab.len());
        let mut max_tok_len = 1usize;

        for (i, entry) in tk.vocab.iter().enumerate() {
            if let Ok(b) = base64::engine::general_purpose::STANDARD.decode(&entry.token_bytes) {
                let id = off + i as u32;
                if b.len() > max_tok_len {
                    max_tok_len = b.len();
                }
                bytes_to_id.insert(b.clone(), id);
                id_to_bytes[id as usize] = b;
            }
        }
        Ok(Self {
            bytes_to_id,
            id_to_bytes,
            special_offset: off,
            max_tok_len: max_tok_len.min(32),
        })
    }

    pub fn eos_id(&self) -> u32 {
        2
    }
    pub fn bos_id(&self) -> u32 {
        1
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let data = text.as_bytes();
        let mut ids = Vec::with_capacity(data.len() / 3 + 4);
        ids.push(self.bos_id());
        let mut i = 0;
        let n = data.len();
        while i < n {
            if data[i..].starts_with(b"[INST]") {
                ids.push(3);
                i += 6;
                continue;
            }
            if data[i..].starts_with(b"[/INST]") {
                ids.push(4);
                i += 7;
                continue;
            }
            let max_l = self.max_tok_len.min(n - i);
            let mut matched = false;
            for l in (1..=max_l).rev() {
                if let Some(&id) = self.bytes_to_id.get(&data[i..i + l]) {
                    ids.push(id);
                    i += l;
                    matched = true;
                    break;
                }
            }
            if !matched {
                ids.push(self.special_offset + data[i] as u32);
                i += 1;
            }
        }
        ids
    }

    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        self.id_to_bytes.get(id as usize).cloned().unwrap_or_default()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            raw.extend_from_slice(&self.token_bytes(id));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}
