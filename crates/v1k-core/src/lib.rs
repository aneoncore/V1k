use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct V1kConfig {
    pub server: ServerConfig,
    pub profiles: BTreeMap<String, ModelProfile>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ServerConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default)]
    pub api_key: Option<String>,
    pub default_profile: String,
    #[serde(default = "default_history_limit")]
    pub history_limit: usize,
}

fn default_host() -> String {
    "0.0.0.0".to_string()
}
fn default_port() -> u16 {
    8084
}
fn default_history_limit() -> usize {
    100
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    Sfnx,
    M5,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerKind {
    QwenBpe,
    MistralTekken,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelProfile {
    pub display_name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub backend: BackendKind,
    pub engine_exe: String,
    pub engine_cwd: String,
    pub tokenizer_dir: String,
    pub tokenizer_kind: TokenizerKind,
    pub max_context: usize,
    #[serde(default = "default_batch_slots")]
    pub batch_slots: usize,
    #[serde(default)]
    pub gpus: Vec<usize>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub sampling: SamplingDefaults,
    #[serde(default)]
    pub vision: Option<VisionConfig>,
}

fn default_batch_slots() -> usize {
    1
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct SamplingDefaults {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub penalty_last_n: Option<i64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VisionConfig {
    pub exe: String,
    pub mmproj: String,
    pub model: String,
    #[serde(default)]
    pub cuda_device: usize,
    #[serde(default = "default_vision_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_true")]
    pub gpu: bool,
}

fn default_vision_tokens() -> usize {
    1024
}
fn default_true() -> bool {
    true
}

impl V1kConfig {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let text = std::fs::read_to_string(p)
            .with_context(|| format!("failed to read V1k config: {}", p.display()))?;
        let cfg: Self = toml::from_str(&text)
            .with_context(|| format!("failed to parse V1k config: {}", p.display()))?;
        if !cfg.profiles.contains_key(&cfg.server.default_profile) {
            anyhow::bail!(
                "default_profile {} not found in [profiles]",
                cfg.server.default_profile
            );
        }
        Ok(cfg)
    }

    pub fn resolve_profile(&self, name: &str) -> Option<(&str, &ModelProfile)> {
        if let Some((k, p)) = self.profiles.get_key_value(name) {
            return Some((k.as_str(), p));
        }
        for (k, p) in &self.profiles {
            if p.display_name == name || p.aliases.iter().any(|a| a == name) {
                return Some((k.as_str(), p));
            }
        }
        None
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub penalty_last_n: Option<i64>,
    pub seed: Option<i64>,
    pub stop: Vec<String>,
}

impl SamplingParams {
    pub fn merge_defaults(&self, d: &SamplingDefaults) -> Self {
        Self {
            temperature: self.temperature.or(d.temperature),
            top_p: self.top_p.or(d.top_p),
            top_k: self.top_k.or(d.top_k),
            min_p: self.min_p.or(d.min_p),
            repetition_penalty: self.repetition_penalty.or(d.repetition_penalty),
            frequency_penalty: self.frequency_penalty.or(d.frequency_penalty),
            presence_penalty: self.presence_penalty.or(d.presence_penalty),
            penalty_last_n: self.penalty_last_n.or(d.penalty_last_n),
            seed: self.seed,
            stop: self.stop.clone(),
        }
    }

    /// Encode sampling keys for the V1k/sfnx/m5 CUDA engine wire protocol.
    pub fn to_wire_keys(&self) -> String {
        let mut out = String::new();
        if let Some(t) = self.temperature {
            if t > 0.0 {
                out.push_str(&format!(" temperature={}", t));
            }
        }
        if let Some(tp) = self.top_p {
            if tp > 0.0 && tp < 1.0 {
                out.push_str(&format!(" top_p={}", tp));
            }
        }
        if let Some(tk) = self.top_k {
            if tk >= 0 {
                let capped = if (1..=256).contains(&tk) { tk } else { 256 };
                out.push_str(&format!(" top_k={}", capped));
            }
        }
        if let Some(mp) = self.min_p {
            if mp > 0.0 && mp <= 1.0 {
                out.push_str(&format!(" min_p={}", mp));
            }
        }
        let rp_on = self.repetition_penalty.map(|v| (v - 1.0).abs() > 1e-6).unwrap_or(false);
        let pf_on = self.frequency_penalty.map(|v| v.abs() > 1e-6).unwrap_or(false);
        let pp_on = self.presence_penalty.map(|v| v.abs() > 1e-6).unwrap_or(false);
        if rp_on {
            out.push_str(&format!(" penalty_repeat={}", self.repetition_penalty.unwrap()));
        }
        if pf_on {
            out.push_str(&format!(" penalty_freq={}", self.frequency_penalty.unwrap()));
        }
        if pp_on {
            out.push_str(&format!(" penalty_present={}", self.presence_penalty.unwrap()));
        }
        if rp_on || pf_on || pp_on {
            let pln = self.penalty_last_n.filter(|&v| v > 0).unwrap_or(256);
            out.push_str(&format!(" penalty_last_n={}", pln));
        }
        if let Some(seed) = self.seed {
            if seed >= 0 {
                out.push_str(&format!(" seed={}", seed));
            }
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuTelemetry {
    pub index: usize,
    pub name: String,
    pub vram_used_mib: u64,
    pub vram_total_mib: u64,
    pub temp_c: u32,
    pub power_w: f32,
    pub power_limit_w: f32,
    pub sm_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub util_gpu_pct: u32,
}

pub async fn query_gpu_telemetry() -> Vec<GpuTelemetry> {
    let out = tokio::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.current.sm,clocks.current.memory,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .await;
    let Ok(out) = out else { return Vec::new() };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if parts.len() < 10 {
                return None;
            }
            Some(GpuTelemetry {
                index: parts[0].parse().ok()?,
                name: parts[1].to_string(),
                vram_used_mib: parts[2].parse().ok()?,
                vram_total_mib: parts[3].parse().ok()?,
                temp_c: parts[4].parse().ok()?,
                power_w: parts[5].parse().unwrap_or(0.0),
                power_limit_w: parts[6].parse().unwrap_or(0.0),
                sm_clock_mhz: parts[7].parse().unwrap_or(0),
                mem_clock_mhz: parts[8].parse().unwrap_or(0),
                util_gpu_pct: parts[9].parse().unwrap_or(0),
            })
        })
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestRecord {
    pub id: String,
    pub timestamp_ms: u64,
    pub model: String,
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub drafts_accepted: usize,
    pub drafts_tried: usize,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PrefillProgress {
    pub done: usize,
    pub total: usize,
    pub elapsed_ms: f64,
    pub tok_s: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DecodeProgress {
    pub active: bool,
    pub tokens: usize,
    pub tok_s: f64,
    pub active_slots: usize,
}


#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlotCacheInfo {
    pub slot: usize,
    pub active: bool,
    pub tokens: usize,
    pub reused_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheEvent {
    pub kind: String,
    pub tokens: usize,
    pub detail: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConversationCacheInfo {
    pub budget_mib: u64,
    pub parked_count: usize,
    pub parked_bytes: u64,
    pub total_clones: usize,
    pub slots: Vec<SlotCacheInfo>,
    pub recent_events: Vec<CacheEvent>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires local v1k.toml"]
    fn loads_v1k_toml_and_resolves_aliases() {
        let cfg = V1kConfig::load("./v1k.toml").expect("v1k.toml loads");
        let (id, p) = cfg.resolve_profile("Qwen3.8-Flash-Next GSQ-RCO-IQ3_S (sFNX)").expect("alias resolves");
        assert_eq!(id, "qfn-iq3s");
        assert_eq!(cfg.resolve_profile("qfn").unwrap().0, "qfn-q4");
        assert_eq!(p.max_context, 262144);
        assert!(cfg.resolve_profile("mistral5").is_some());
    }

    #[test]
    fn encodes_wire_sampling_keys() {
        let sp = SamplingParams {
            temperature: Some(0.6),
            top_p: Some(0.95),
            presence_penalty: Some(1.0),
            ..Default::default()
        };
        let w = sp.to_wire_keys();
        assert!(w.contains("temperature=0.6"));
        assert!(w.contains("top_p=0.95"));
        assert!(w.contains("penalty_present=1"));
        assert!(w.contains("penalty_last_n=256"));
    }
}
