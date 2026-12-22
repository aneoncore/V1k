pub mod bpe;
pub mod parser;
pub mod tekken;
pub mod template;

use anyhow::Result;
use std::path::Path;
use v1k_core::TokenizerKind;

pub enum V1kTokenizer {
    Qwen(bpe::QwenBpeTokenizer),
    Mistral(tekken::MistralTekkenTokenizer),
}

impl V1kTokenizer {
    pub fn load(kind: &TokenizerKind, dir: impl AsRef<Path>) -> Result<Self> {
        match kind {
            TokenizerKind::QwenBpe => Ok(Self::Qwen(bpe::QwenBpeTokenizer::load(dir)?)),
            TokenizerKind::MistralTekken => Ok(Self::Mistral(tekken::MistralTekkenTokenizer::load(dir)?)),
        }
    }

    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        match self {
            Self::Qwen(t) => t.encode(text, parse_special),
            Self::Mistral(t) => t.encode(text),
        }
    }

    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        match self {
            Self::Qwen(t) => t.token_bytes(id),
            Self::Mistral(t) => t.token_bytes(id),
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        match self {
            Self::Qwen(t) => t.decode(ids),
            Self::Mistral(t) => t.decode(ids),
        }
    }

    pub fn eos_id(&self) -> u32 {
        match self {
            Self::Qwen(t) => t.eos_id(),
            Self::Mistral(t) => t.eos_id(),
        }
    }

    pub fn eot_id(&self) -> u32 {
        match self {
            Self::Qwen(t) => t.eot_id(),
            Self::Mistral(t) => t.eos_id(),
        }
    }

    pub fn image_pad_id(&self) -> Option<u32> {
        match self {
            Self::Qwen(t) => t.image_pad_id(),
            Self::Mistral(_) => None,
        }
    }

    pub fn is_qwen(&self) -> bool {
        matches!(self, Self::Qwen(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_bpe_roundtrip_and_specials() {
        let tok = V1kTokenizer::load(&TokenizerKind::QwenBpe, "./data/tokenizer")
            .expect("load qwen tokenizer");
        let sample = "<|im_start|>user\nHello V100! 3x32GB = 96GB 🚀<|im_end|>\n<|im_start|>assistant\n<think>\n";
        let ids = tok.encode(sample, true);
        assert_eq!(ids[0], 248045); // <|im_start|>
        assert!(ids.contains(&248046)); // <|im_end|>
        let dec = tok.decode(&ids);
        assert_eq!(dec, sample);
    }
}
