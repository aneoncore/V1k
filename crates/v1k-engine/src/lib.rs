pub mod backend;
pub mod vision;

use anyhow::{bail, Result};
use parking_lot::{Mutex as SyncMutex, RwLock};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{mpsc, Mutex as AsyncMutex};
use tracing::info;
use v1k_core::{DecodeProgress, ModelProfile, PrefillProgress, RequestRecord, SamplingParams, V1kConfig};
use v1k_tokenizer::V1kTokenizer;

pub use backend::{CudaEngine, DoneStats, EngineEvent};
pub use vision::VisionEncoder;

pub struct LoadedModel {
    pub profile_id: String,
    pub profile: ModelProfile,
    pub tokenizer: Arc<V1kTokenizer>,
    pub engine: Arc<CudaEngine>,
    pub vision: Option<Arc<VisionEncoder>>,
}

pub struct EngineManager {
    pub config: V1kConfig,
    loaded: RwLock<Option<Arc<LoadedModel>>>,
    load_lock: AsyncMutex<()>,
    status_msg: RwLock<String>,
    progress: Arc<RwLock<Option<PrefillProgress>>>,
    decode_tokens: Arc<SyncMutex<VecDeque<Instant>>>,
    active_requests: Arc<RwLock<usize>>,
    history: RwLock<VecDeque<RequestRecord>>,
}

impl EngineManager {
    pub fn new(config: V1kConfig) -> Self {
        Self {
            config,
            loaded: RwLock::new(None),
            load_lock: AsyncMutex::new(()),
            status_msg: RwLock::new("initializing".to_string()),
            progress: Arc::new(RwLock::new(None)),
            decode_tokens: Arc::new(SyncMutex::new(VecDeque::with_capacity(512))),
            active_requests: Arc::new(RwLock::new(0)),
            history: RwLock::new(VecDeque::with_capacity(128)),
        }
    }

    pub async fn load_profile(&self, name: &str) -> Result<Arc<LoadedModel>> {
        let _guard = self.load_lock.lock().await;
        let (pid, profile) = self
            .config
            .resolve_profile(name)
            .ok_or_else(|| anyhow::anyhow!("unknown V1k profile '{}'", name))?;
        let pid = pid.to_string();
        let profile = profile.clone();

        // Validate and load tokenizer before tearing down the running model
        *self.status_msg.write() = format!("loading tokenizer for {}", pid);
        let tok_dir = profile.tokenizer_dir.clone();
        let tok_kind = profile.tokenizer_kind.clone();
        let tokenizer = match tokio::task::spawn_blocking(move || {
            V1kTokenizer::load(&tok_kind, &tok_dir)
        })
        .await
        {
            Ok(Ok(t)) => Arc::new(t),
            Ok(Err(e)) => {
                *self.status_msg.write() = format!("tokenizer load failed ({}): {}", pid, e);
                return Err(e);
            }
            Err(e) => {
                *self.status_msg.write() = format!("tokenizer task failed ({}): {}", pid, e);
                return Err(e.into());
            }
        };

        // Shut down previous engine cleanly so VRAM is 100% freed before starting the next
        let prev = self.loaded.write().take();
        if let Some(old) = prev {
            *self.status_msg.write() = format!("unloading {}", old.profile_id);
            old.engine.shutdown().await;
            drop(old);
            tokio::time::sleep(std::time::Duration::from_millis(800)).await;
        }

        let vision = if let Some(vcfg) = &profile.vision {
            *self.status_msg.write() = format!("starting vision encoder for {}", pid);
            let ld = profile.env.get("LD_LIBRARY_PATH").map(|s| s.as_str());
            match VisionEncoder::start(vcfg, ld).await {
                Ok(v) => Some(Arc::new(v)),
                Err(e) => {
                    tracing::warn!("vision encoder failed to start ({}); continuing text-only", e);
                    None
                }
            }
        } else {
            None
        };

        *self.status_msg.write() = format!("loading CUDA weights for {} onto V100s", pid);
        let engine = match CudaEngine::start(
            &profile,
            self.progress.clone(),
            self.decode_tokens.clone(),
            self.active_requests.clone(),
        )
        .await
        {
            Ok(e) => Arc::new(e),
            Err(e) => {
                *self.status_msg.write() = format!("load failed ({}): {}", pid, e);
                return Err(e);
            }
        };

        let lm = Arc::new(LoadedModel {
            profile_id: pid.clone(),
            profile,
            tokenizer,
            engine,
            vision,
        });
        *self.loaded.write() = Some(lm.clone());
        *self.status_msg.write() = format!("ready ({})", pid);
        info!("v1k: profile '{}' is live and ready", pid);
        Ok(lm)
    }

    pub fn current(&self) -> Option<Arc<LoadedModel>> {
        self.loaded.read().clone()
    }

    pub async fn shutdown(&self) {
        let prev = self.loaded.write().take();
        if let Some(old) = prev {
            info!("v1k: shutting down engine cleanly ({})", old.profile_id);
            old.engine.shutdown().await;
            drop(old);
        }
    }

    pub fn status_message(&self) -> String {
        self.status_msg.read().clone()
    }

    pub fn prefill_progress(&self) -> Option<PrefillProgress> {
        self.progress.read().clone()
    }

    pub fn decode_progress(&self) -> DecodeProgress {
        let now = Instant::now();
        let active_slots = *self.active_requests.read();
        let mut q = self.decode_tokens.lock();
        while let Some(&t) = q.front() {
            if now.duration_since(t).as_secs_f64() > 2.0 {
                q.pop_front();
            } else {
                break;
            }
        }
        let tokens = q.len();
        let recent = q
            .back()
            .map(|&t| now.duration_since(t).as_secs_f64() < 1.5)
            .unwrap_or(false);
        if active_slots == 0 || tokens == 0 || !recent {
            return DecodeProgress {
                active: false,
                tokens: 0,
                tok_s: 0.0,
                active_slots,
            };
        }
        let span = q
            .front()
            .map(|&t| now.duration_since(t).as_secs_f64())
            .unwrap_or(0.25)
            .max(0.25);
        DecodeProgress {
            active: true,
            tokens,
            tok_s: tokens as f64 / span,
            active_slots,
        }
    }

    pub fn active_requests(&self) -> usize {
        *self.active_requests.read()
    }

    pub fn record_request(&self, rec: RequestRecord) {
        let mut h = self.history.write();
        h.push_front(rec);
        while h.len() > self.config.server.history_limit {
            h.pop_back();
        }
    }

    pub fn conversation_cache(&self) -> v1k_core::ConversationCacheInfo {
        self.current()
            .map(|c| c.engine.cache_snapshot())
            .unwrap_or_default()
    }

    pub fn recent_requests(&self) -> Vec<RequestRecord> {
        self.history.read().iter().cloned().collect()
    }

    pub async fn generate(
        &self,
        prompt_ids: &[u32],
        max_new: usize,
        sampling: &SamplingParams,
        image_sources: &[String],
        tx: mpsc::UnboundedSender<EngineEvent>,
        cancel_rx: tokio::sync::oneshot::Receiver<()>,
    ) -> Result<()> {
        let lm = self
            .current()
            .ok_or_else(|| anyhow::anyhow!("engine is loading; try again in a moment"))?;

        // Encode any images via VisionEncoder and expand <|image_pad|> tokens
        let mut final_ids = prompt_ids.to_vec();
        let mut emb_paths: Vec<PathBuf> = Vec::new();
        if !image_sources.is_empty() {
            let Some(vision) = &lm.vision else {
                bail!("this profile does not have a vision encoder loaded");
            };
            let Some(pad_id) = lm.tokenizer.image_pad_id() else {
                bail!("tokenizer has no <|image_pad|> token");
            };
            let placeholders = final_ids.iter().filter(|&&id| id == pad_id).count();
            if placeholders != image_sources.len() {
                bail!(
                    "image placeholder mismatch: {} placeholders, {} images",
                    placeholders,
                    image_sources.len()
                );
            }
            let mut counts = Vec::with_capacity(image_sources.len());
            for src in image_sources {
                let (path, n_tok) = vision.encode_source(src).await?;
                emb_paths.push(path);
                counts.push(n_tok);
            }
            // Replace each single <|image_pad|> placeholder with n_tok copies of pad_id
            let mut expanded = Vec::with_capacity(final_ids.len() + counts.iter().sum::<usize>());
            let mut img_idx = 0;
            for &id in &final_ids {
                if id == pad_id && img_idx < counts.len() {
                    for _ in 0..counts[img_idx] {
                        expanded.push(pad_id);
                    }
                    img_idx += 1;
                } else {
                    expanded.push(id);
                }
            }
            final_ids = expanded;
        }

        // Re-clamp max_new after image expansion: final_ids holds the exact token
        // count sent to CUDA (C++ checks ids.size() + max_new + 8 <= max_ctx).
        let max_avail = lm
            .engine
            .max_context
            .saturating_sub(final_ids.len().saturating_add(8));
        if max_avail == 0 {
            bail!(
                "This model's maximum context length is {} tokens, but your prompt (with images) resulted in {} tokens.",
                lm.engine.max_context,
                final_ids.len()
            );
        }
        let max_new = max_new.min(max_avail);

        let merged = sampling.merge_defaults(&lm.profile.sampling);
        let mut combined_temp: Option<PathBuf> = None;
        let single_emb: Option<PathBuf> = if emb_paths.len() > 1 {
            let vision = lm.vision.as_ref().expect("vision checked above");
            let p = vision.combine_embeddings(&emb_paths).await?;
            combined_temp = Some(p.clone());
            Some(p)
        } else {
            emb_paths.into_iter().next()
        };
        let res = lm
            .engine
            .generate(&final_ids, max_new, &merged, single_emb.as_deref(), tx, cancel_rx)
            .await;
        if let Some(tmp) = combined_temp {
            let _ = tokio::fs::remove_file(tmp).await;
        }
        res
    }
}
