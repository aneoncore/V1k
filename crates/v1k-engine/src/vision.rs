use anyhow::{bail, Context, Result};
use base64::Engine as _;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;
use tracing::info;
use v1k_core::VisionConfig;

const VISION_READY_TIMEOUT: Duration = Duration::from_secs(60);
const VISION_ENCODE_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_VISION_CACHE_ENTRIES: usize = 64;

static VISION_INSTANCE_SEQ: AtomicU64 = AtomicU64::new(0);

struct VisionInner {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    cache: HashMap<String, (PathBuf, usize)>,
    cache_order: VecDeque<String>,
}

pub struct VisionEncoder {
    dir: PathBuf,
    inner: Mutex<VisionInner>,
}

impl Drop for VisionEncoder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl VisionEncoder {
    pub async fn start(cfg: &VisionConfig, ld_library_path: Option<&str>) -> Result<Self> {
        let seq = VISION_INSTANCE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("v1k-vision-{}-{}", std::process::id(), seq));
        std::fs::create_dir_all(&dir)?;

        let try_spawn = |use_gpu: bool| -> Result<Child> {
            let mut cmd = Command::new(&cfg.exe);
            cmd.arg("--mmproj")
                .arg(&cfg.mmproj)
                .arg("--model")
                .arg(&cfg.model)
                .arg("--max-tokens")
                .arg(cfg.max_tokens.to_string())
                .current_dir(&dir)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .kill_on_drop(true);
            if use_gpu {
                cmd.arg("--gpu");
                cmd.env("CUDA_VISIBLE_DEVICES", cfg.cuda_device.to_string());
            } else {
                cmd.env("CUDA_VISIBLE_DEVICES", "");
            }
            if let Some(ld) = ld_library_path {
                cmd.env("LD_LIBRARY_PATH", ld);
            }
            cmd.spawn()
                .with_context(|| format!("failed to spawn vision encoder {}", cfg.exe))
        };

        let mut active_gpu = cfg.gpu;
        let mut child = try_spawn(active_gpu)?;
        let mut stdin = child.stdin.take().context("vision stdin missing")?;
        let mut stdout = child.stdout.take().context("vision stdout missing")?;
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let n = tokio::time::timeout(VISION_READY_TIMEOUT, reader.read_line(&mut line))
            .await
            .context("timed out waiting for vision encoder READY")??;

        let gpu_ready = n > 0 && line.starts_with("READY");
        if !gpu_ready && active_gpu {
            tracing::warn!(
                "v1k-vision GPU start failed ({}); falling back to CPU",
                if n == 0 { "exited before READY" } else { line.trim() }
            );
            let _ = child.kill().await;
            active_gpu = false;
            child = try_spawn(false)?;
            stdin = child.stdin.take().context("vision stdin missing")?;
            stdout = child.stdout.take().context("vision stdout missing")?;
            reader = BufReader::new(stdout);
            line.clear();
            let n2 = tokio::time::timeout(VISION_READY_TIMEOUT, reader.read_line(&mut line))
                .await
                .context("timed out waiting for CPU vision encoder READY")??;
            if n2 == 0 {
                bail!("vision encoder exited before reporting READY");
            }
            if !line.starts_with("READY") {
                bail!("vision encoder did not report READY: {}", line.trim());
            }
        } else if n == 0 {
            bail!("vision encoder exited before reporting READY");
        } else if !line.starts_with("READY") {
            bail!("vision encoder did not report READY: {}", line.trim());
        }
        if active_gpu {
            info!("v1k-vision ready on cuda:{} ({})", cfg.cuda_device, line.trim());
        } else {
            info!("v1k-vision ready on CPU ({})", line.trim());
        }
        Ok(Self {
            dir,
            inner: Mutex::new(VisionInner {
                _child: child,
                stdin,
                stdout: reader,
                cache: HashMap::new(),
                cache_order: VecDeque::new(),
            }),
        })
    }

    pub async fn encode_source(&self, source: &str) -> Result<(PathBuf, usize)> {
        let data = load_image_bytes(source).await?;
        let key = format!("{:032x}", fnv1a_128(&data));
        let mut guard = self.inner.lock().await;
        if let Some(hit) = guard.cache.get(&key).cloned() {
            if hit.0.exists() {
                if let Some(pos) = guard.cache_order.iter().position(|k| k == &key) {
                    guard.cache_order.remove(pos);
                }
                guard.cache_order.push_back(key);
                return Ok(hit);
            }
            guard.cache.remove(&key);
            if let Some(pos) = guard.cache_order.iter().position(|k| k == &key) {
                guard.cache_order.remove(pos);
            }
        }
        let img_name = format!("{}.img", key);
        let out_name = format!("{}.sve", key);
        let img_path = self.dir.join(&img_name);
        let out_path = self.dir.join(&out_name);
        tokio::fs::write(&img_path, &data).await?;

        let write_res = tokio::time::timeout(VISION_ENCODE_TIMEOUT, async {
            guard
                .stdin
                .write_all(format!("ENC {} {}\n", img_name, out_name).as_bytes())
                .await?;
            guard.stdin.flush().await
        })
        .await;
        if let Err(_) | Ok(Err(_)) = write_res {
            let _ = tokio::fs::remove_file(&img_path).await;
            bail!("vision encoder write failed or timed out");
        }

        let mut line = String::new();
        let read_res = tokio::time::timeout(VISION_ENCODE_TIMEOUT, guard.stdout.read_line(&mut line)).await;
        let _ = tokio::fs::remove_file(&img_path).await;
        let n = read_res.context("timed out waiting for vision encoder response")??;
        if n == 0 {
            bail!("vision encoder exited unexpectedly during encode");
        }
        let trimmed = line.trim();
        if !trimmed.starts_with("OK") {
            bail!("vision encode failed: {}", trimmed);
        }
        let n_tok: usize = trimmed
            .split_whitespace()
            .nth(1)
            .context("vision encoder OK response missing token count")?
            .parse()
            .with_context(|| format!("invalid vision token count in response: '{}'", trimmed))?;
        if n_tok == 0 {
            let _ = tokio::fs::remove_file(&out_path).await;
            bail!("vision encoder returned 0 image tokens");
        }

        while guard.cache.len() >= MAX_VISION_CACHE_ENTRIES {
            if let Some(old_key) = guard.cache_order.pop_front() {
                if let Some((old_path, _)) = guard.cache.remove(&old_key) {
                    let _ = tokio::fs::remove_file(&old_path).await;
                }
            } else {
                break;
            }
        }
        guard.cache.insert(key.clone(), (out_path.clone(), n_tok));
        guard.cache_order.push_back(key);
        Ok((out_path, n_tok))
    }

    /// Concatenate multiple single-image `.sve` files into one combined `.sve` file
    /// in prompt order (each `.sve` is a self-framing `SVE1` record).
    pub async fn combine_embeddings(&self, paths: &[PathBuf]) -> Result<PathBuf> {
        let seq = VISION_INSTANCE_SEQ.fetch_add(1, Ordering::Relaxed);
        let out_path = self.dir.join(format!("multi-{}.sve", seq));
        let mut combined = Vec::new();
        for p in paths {
            let bytes = tokio::fs::read(p)
                .await
                .with_context(|| format!("failed to read embedding file {}", p.display()))?;
            combined.extend_from_slice(&bytes);
        }
        tokio::fs::write(&out_path, &combined)
            .await
            .with_context(|| format!("failed to write combined embeddings {}", out_path.display()))?;
        Ok(out_path)
    }
}

fn fnv1a_128(data: &[u8]) -> u128 {
    let mut h: u128 = 0x6c62272e07bb014262b821756295c58d;
    for &b in data {
        h ^= b as u128;
        h = h.wrapping_mul(0x0000000001000000000000000000013b);
    }
    h
}

async fn load_image_bytes(source: &str) -> Result<Vec<u8>> {
    if let Some(rest) = source.strip_prefix("data:") {
        let (_, b64) = rest
            .split_once(',')
            .context("malformed data: URL for image")?;
        let cleaned: String = b64.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        return Ok(base64::engine::general_purpose::STANDARD.decode(cleaned)?);
    }
    if source.starts_with("http://") || source.starts_with("https://") {
        let resp = reqwest::get(source).await?.error_for_status()?;
        return Ok(resp.bytes().await?.to_vec());
    }
    let path = source.strip_prefix("file://").unwrap_or(source);
    Ok(tokio::fs::read(path).await?)
}
