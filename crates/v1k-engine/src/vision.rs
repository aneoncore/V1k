use anyhow::{bail, Context, Result};
use base64::Engine as _;
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;
use tracing::info;
use v1k_core::VisionConfig;

struct VisionInner {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    cache: HashMap<String, (PathBuf, usize)>,
}

pub struct VisionEncoder {
    dir: PathBuf,
    inner: Mutex<VisionInner>,
}

impl VisionEncoder {
    pub async fn start(cfg: &VisionConfig, ld_library_path: Option<&str>) -> Result<Self> {
        let dir = PathBuf::from("/tmp/v1k-vision");
        std::fs::create_dir_all(&dir)?;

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

        if cfg.gpu {
            cmd.env("CUDA_VISIBLE_DEVICES", cfg.cuda_device.to_string());
        } else {
            cmd.env("CUDA_VISIBLE_DEVICES", "");
        }
        if let Some(ld) = ld_library_path {
            cmd.env("LD_LIBRARY_PATH", ld);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn vision encoder {}", cfg.exe))?;
        let stdin = child.stdin.take().context("vision stdin missing")?;
        let stdout = child.stdout.take().context("vision stdout missing")?;
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        reader.read_line(&mut line).await?;
        if !line.starts_with("READY") {
            bail!("vision encoder did not report READY: {}", line.trim());
        }
        info!("v1k-vision ready on cuda:{} ({})", cfg.cuda_device, line.trim());
        Ok(Self {
            dir,
            inner: Mutex::new(VisionInner {
                _child: child,
                stdin,
                stdout: reader,
                cache: HashMap::new(),
            }),
        })
    }

    pub async fn encode_source(&self, source: &str) -> Result<(PathBuf, usize)> {
        let data = load_image_bytes(source).await?;
        let key = format!("{:x}", md5_or_hash(&data));
        let mut guard = self.inner.lock().await;
        if let Some(hit) = guard.cache.get(&key) {
            if hit.0.exists() {
                return Ok(hit.clone());
            }
        }
        let img_name = format!("{}.img", key);
        let out_name = format!("{}.sve", key);
        let img_path = self.dir.join(&img_name);
        let out_path = self.dir.join(&out_name);
        tokio::fs::write(&img_path, &data).await?;

        guard
            .stdin
            .write_all(format!("ENC {} {}\n", img_name, out_name).as_bytes())
            .await?;
        guard.stdin.flush().await?;

        let mut line = String::new();
        guard.stdout.read_line(&mut line).await?;
        let _ = tokio::fs::remove_file(&img_path).await;
        let trimmed = line.trim();
        if !trimmed.starts_with("OK") {
            bail!("vision encode failed: {}", trimmed);
        }
        let n_tok: usize = trimmed
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        guard.cache.insert(key, (out_path.clone(), n_tok));
        Ok((out_path, n_tok))
    }
}

fn md5_or_hash(data: &[u8]) -> u128 {
    // Fast FNV-1a 128-bit hash for image cache keys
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
        return Ok(base64::engine::general_purpose::STANDARD.decode(b64.trim())?);
    }
    if source.starts_with("http://") || source.starts_with("https://") {
        let resp = reqwest::get(source).await?.error_for_status()?;
        return Ok(resp.bytes().await?.to_vec());
    }
    let path = source.strip_prefix("file://").unwrap_or(source);
    Ok(tokio::fs::read(path).await?)
}
