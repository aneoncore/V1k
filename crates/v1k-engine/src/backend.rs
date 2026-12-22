use anyhow::{bail, Context, Result};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, oneshot, Mutex, Semaphore};
use tracing::{info, warn};
use v1k_core::{CacheEvent, ConversationCacheInfo, ModelProfile, PrefillProgress, SamplingParams, SlotCacheInfo};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoneStats {
    pub generated: usize,
    pub prompt_tokens: usize,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub finish: String,
    pub drafts_accepted: usize,
    pub drafts_tried: usize,
    pub reused_tokens: usize,
}

#[derive(Debug, Clone)]
pub enum EngineEvent {
    Prefill(PrefillProgress),
    Token(u32),
    Done(DoneStats),
    Error(String),
}

struct LiveProc {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

struct ActiveSlot {
    tx: mpsc::UnboundedSender<EngineEvent>,
    prompt_tokens: usize,
    prompt_ms: f64,
    reused_tokens: usize,
    prefill_t0: std::time::Instant,
    first_generated: usize,
    first_tok_decode_ms: f64,
    first_finish: String,
    admit_tx: Option<oneshot::Sender<Result<bool>>>,
    done_tx: Option<oneshot::Sender<Result<()>>>,
}

struct BatchState {
    slots: HashMap<usize, ActiveSlot>,
    admitting_slot: Option<usize>,
    /// Tracks a short prefix fingerprint of each slot's last prompt for warm-slot affinity
    last_prefix: Vec<Vec<u32>>,
    terminated: Option<String>,
}

struct BatchRuntime {
    batch_slots: usize,
    stdin: Arc<Mutex<ChildStdin>>,
    child: Mutex<Child>,
    state: Arc<RwLock<BatchState>>,
    slot_sem: Arc<Semaphore>,
    admit_lock: Mutex<()>,
    reader_task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

enum EngineMode {
    Solo(Mutex<LiveProc>),
    Batch(Arc<BatchRuntime>),
}

pub struct CudaEngine {
    pub max_context: usize,
    pub can_stop: bool,
    pub batch_slots: usize,
    mode: EngineMode,
    progress: Arc<RwLock<Option<PrefillProgress>>>,
    active_requests: Arc<RwLock<usize>>,
    cache_stats: Arc<RwLock<ConversationCacheInfo>>,
}

impl CudaEngine {
    pub async fn start(
        profile: &ModelProfile,
        progress: Arc<RwLock<Option<PrefillProgress>>>,
        active_requests: Arc<RwLock<usize>>,
    ) -> Result<Self> {
        let mut cmd = Command::new(&profile.engine_exe);
        cmd.arg("--serve")
            .args(&profile.args)
            .current_dir(&profile.engine_cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        if !profile.gpus.is_empty() {
            let gpus = profile
                .gpus
                .iter()
                .map(|g| g.to_string())
                .collect::<Vec<_>>()
                .join(",");
            cmd.env("CUDA_VISIBLE_DEVICES", gpus);
        }
        for (k, v) in &profile.env {
            cmd.env(k, v);
        }

        info!(
            "v1k-engine: spawning {} ({})",
            profile.engine_exe, profile.display_name
        );
        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn CUDA engine {}", profile.engine_exe))?;
        let stdin = child.stdin.take().context("engine stdin missing")?;
        let stdout = child.stdout.take().context("engine stdout missing")?;
        let stderr = child.stderr.take();

        let mut budget_mib: u64 = 0;
        let mut iter = profile.args.iter();
        while let Some(a) = iter.next() {
            if a == "--conversation-cache-mib" {
                if let Some(v) = iter.next() {
                    budget_mib = v.parse().unwrap_or(0);
                }
            }
        }
        let cache_stats = Arc::new(RwLock::new(ConversationCacheInfo {
            budget_mib,
            ..Default::default()
        }));
        if let Some(err_pipe) = stderr {
            let cs = cache_stats.clone();
            tokio::spawn(async move {
                let mut er = BufReader::new(err_pipe);
                let mut eline = String::new();
                while let Ok(n) = er.read_line(&mut eline).await {
                    if n == 0 { break; }
                    let t = eline.trim_end();
                    eprintln!("{t}");
                    parse_cache_stderr_line(t, &cs);
                    eline.clear();
                }
            });
        }
        let mut reader = BufReader::new(stdout);

        let startup_timeout_secs: u64 = profile
            .env
            .get("V1K_STARTUP_TIMEOUT_SECS")
            .and_then(|v| v.parse().ok())
            .or_else(|| {
                std::env::var("V1K_STARTUP_TIMEOUT_SECS")
                    .ok()
                    .and_then(|v| v.parse().ok())
            })
            .unwrap_or(300);

        let mut max_context = profile.max_context;
        let mut batch_slots: usize = 1;
        let can_stop;
        let mut line = String::new();
        let handshake = tokio::time::timeout(
            std::time::Duration::from_secs(startup_timeout_secs),
            async {
                loop {
                    line.clear();
                    let n = reader.read_line(&mut line).await?;
                    if n == 0 {
                        bail!(
                            "CUDA engine exited before READY for profile '{}'",
                            profile.display_name
                        );
                    }
                    let trimmed = line.trim();
                    if trimmed.starts_with("INFO ") {
                        for tok in trimmed.split_whitespace().skip(1) {
                            if let Some(v) = tok.strip_prefix("batch_slots=") {
                                if let Ok(bs) = v.parse::<usize>() {
                                    batch_slots = bs.max(1);
                                }
                            }
                        }
                    } else if trimmed.starts_with("READY") {
                        let parts: Vec<&str> = trimmed.split_whitespace().collect();
                        if let Some(ctx) = parts.get(1).and_then(|s| s.parse::<usize>().ok()) {
                            max_context = ctx;
                        }
                        let stop = parts.iter().any(|&p| p == "stop");
                        info!(
                            "v1k-engine READY: max_ctx={} can_stop={} batch_slots={} ({})",
                            max_context, stop, batch_slots, profile.display_name
                        );
                        return Ok::<bool, anyhow::Error>(stop);
                    }
                }
            },
        )
        .await;

        match handshake {
            Ok(Ok(stop)) => can_stop = stop,
            Ok(Err(e)) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                return Err(e);
            }
            Err(_) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                bail!(
                    "CUDA engine startup timed out after {}s waiting for READY (profile '{}')",
                    startup_timeout_secs,
                    profile.display_name
                );
            }
        }

        if batch_slots > 1 {
            let stdin_arc = Arc::new(Mutex::new(stdin));
            let state = Arc::new(RwLock::new(BatchState {
                slots: HashMap::new(),
                admitting_slot: None,
                last_prefix: vec![Vec::new(); batch_slots],
                terminated: None,
            }));
            // Dedicated stdout demultiplexer task: routes BT/BDONE concurrently to all active slots
            let prog_clone = progress.clone();
            let stdin_reader = stdin_arc.clone();
            let state_reader = state.clone();
            let reader_handle = tokio::spawn(async move {
                batch_reader_loop(reader, stdin_reader, state_reader, prog_clone).await;
            });
            let rt = Arc::new(BatchRuntime {
                batch_slots,
                stdin: stdin_arc,
                child: Mutex::new(child),
                state,
                slot_sem: Arc::new(Semaphore::new(batch_slots)),
                admit_lock: Mutex::new(()),
                reader_task: Mutex::new(Some(reader_handle)),
            });
            Ok(Self {
                max_context,
                can_stop,
                batch_slots,
                mode: EngineMode::Batch(rt),
                progress,
                active_requests,
                cache_stats,
            })
        } else {
            Ok(Self {
                max_context,
                can_stop,
                batch_slots: 1,
                mode: EngineMode::Solo(Mutex::new(LiveProc {
                    child,
                    stdin,
                    stdout: reader,
                })),
                progress,
                active_requests,
                cache_stats,
            })
        }
    }

    pub async fn generate(
        &self,
        prompt_ids: &[u32],
        max_new: usize,
        sampling: &SamplingParams,
        embeddings: Option<&[PathBuf]>,
        tx: mpsc::UnboundedSender<EngineEvent>,
        mut cancel_rx: oneshot::Receiver<()>,
    ) -> Result<()> {
        match &self.mode {
            EngineMode::Solo(proc_mtx) => {
                let mut guard = tokio::select! {
                    biased;
                    _ = &mut cancel_rx => {
                        return Ok(());
                    }
                    g = proc_mtx.lock() => g,
                };
                *self.active_requests.write() += 1;
                *self.progress.write() = None;
                let res = self
                    .run_solo(&mut guard, prompt_ids, max_new, sampling, embeddings, &tx, &mut cancel_rx)
                    .await;
                *self.progress.write() = None;
                let mut ar = self.active_requests.write();
                *ar = ar.saturating_sub(1);
                res
            }
            EngineMode::Batch(rt) => {
                self.run_batch(rt, prompt_ids, max_new, sampling, embeddings, tx, cancel_rx)
                    .await
            }
        }
    }

    async fn run_batch(
        &self,
        rt: &Arc<BatchRuntime>,
        prompt_ids: &[u32],
        max_new: usize,
        sampling: &SamplingParams,
        embeddings: Option<&[PathBuf]>,
        tx: mpsc::UnboundedSender<EngineEvent>,
        mut cancel_rx: oneshot::Receiver<()>,
    ) -> Result<()> {
        // 1. Wait for a free GPU batch slot (abort immediately if cancelled while queued)
        let _permit = tokio::select! {
            biased;
            _ = &mut cancel_rx => {
                return Ok(());
            }
            p = rt.slot_sem.clone().acquire_owned() => {
                p.context("batch slot semaphore closed")?
            }
        };

        *self.active_requests.write() += 1;
        struct ActiveGuard(Arc<RwLock<usize>>);
        impl Drop for ActiveGuard {
            fn drop(&mut self) {
                let mut ar = self.0.write();
                *ar = ar.saturating_sub(1);
            }
        }
        let _active_guard = ActiveGuard(self.active_requests.clone());

        // 2. Serialize ONLY the BGEN admission handshake; already-admitted slots keep decoding concurrently!
        let (slot_id, admit_rx, done_rx) = {
            let _admit_guard = tokio::select! {
                biased;
                _ = &mut cancel_rx => {
                    return Ok(());
                }
                g = rt.admit_lock.lock() => g,
            };

            // Pick best free slot (preferring warm prefix affinity, else first free)
            let fp_len = prompt_ids.len().min(64);
            let fp = &prompt_ids[..fp_len];
            let (slot_id, admit_rx, done_rx) = {
                let mut st = rt.state.write();
                if let Some(err) = &st.terminated {
                    bail!("CUDA engine terminated: {}", err);
                }
                let mut best_slot = None;
                let mut best_match = 0usize;
                for s in 0..rt.batch_slots {
                    if st.slots.contains_key(&s) {
                        continue;
                    }
                    let common = st.last_prefix[s]
                        .iter()
                        .zip(fp.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    if best_slot.is_none() || common > best_match {
                        best_slot = Some(s);
                        best_match = common;
                    }
                }
                let slot = best_slot.context("no free batch slot available despite semaphore")?;
                st.last_prefix[slot] = fp.to_vec();

                let (admit_tx, admit_rx) = oneshot::channel();
                let (done_tx, done_rx) = oneshot::channel();
                st.slots.insert(
                    slot,
                    ActiveSlot {
                        tx: tx.clone(),
                        prompt_tokens: prompt_ids.len(),
                        prompt_ms: 0.0,
                        reused_tokens: 0,
                        prefill_t0: std::time::Instant::now(),
                        first_generated: 0,
                        first_tok_decode_ms: 0.0,
                        first_finish: "stop".to_string(),
                        admit_tx: Some(admit_tx),
                        done_tx: Some(done_tx),
                    },
                );
                st.admitting_slot = Some(slot);
                (slot, admit_rx, done_rx)
            };

            // Format BGEN / BGENI command
            let keys = sampling.to_wire_keys();
            let mut cmd = String::with_capacity(prompt_ids.len() * 7 + 128);
            if let Some(embs) = embeddings {
                if !embs.is_empty() {
                    let joined = embs
                        .iter()
                        .map(|p| p.to_string_lossy().into_owned())
                        .collect::<Vec<_>>()
                        .join(",");
                    let _ = write!(&mut cmd, "BGENI {} {}{} {} ", slot_id, max_new, keys, joined);
                } else {
                    let _ = write!(&mut cmd, "BGEN {} {}{} ", slot_id, max_new, keys);
                }
            } else {
                let _ = write!(&mut cmd, "BGEN {} {}{} ", slot_id, max_new, keys);
            }
            for (i, id) in prompt_ids.iter().enumerate() {
                if i > 0 {
                    cmd.push(',');
                }
                let _ = write!(&mut cmd, "{}", id);
            }
            cmd.push('\n');

            {
                let mut sin = rt.stdin.lock().await;
                let send_res = async {
                    sin.write_all(cmd.as_bytes()).await?;
                    sin.flush().await
                }
                .await;
                if let Err(e) = send_res {
                    let mut st = rt.state.write();
                    st.slots.remove(&slot_id);
                    if st.admitting_slot == Some(slot_id) {
                        st.admitting_slot = None;
                    }
                    return Err(e.into());
                }
            }

            // Spawn cancel watcher for this slot (works during both prefill and concurrent decode!)
            let stdin_cancel = rt.stdin.clone();
            let state_cancel = rt.state.clone();
            let can_stop = self.can_stop;
            tokio::spawn(async move {
                if cancel_rx.await.is_ok() && can_stop {
                    let still_active = state_cancel.read().slots.contains_key(&slot_id);
                    if still_active {
                        let mut sin = stdin_cancel.lock().await;
                        let _ = sin.write_all(format!("BSTOP {}\n", slot_id).as_bytes()).await;
                        let _ = sin.flush().await;
                    }
                }
            });

            // Wait for BADM <slot> <1|0> before releasing admit_lock for the next queued subagent
            let admitted = admit_rx
                .await
                .unwrap_or_else(|_| Err(anyhow::anyhow!("engine closed during BGEN admission")))?;
            *self.progress.write() = None;
            if !admitted {
                // Finished on token 1 or cancelled during prefill; already cleaned up
                return Ok(());
            }
            (slot_id, (), done_rx)
        };
        let _ = (slot_id, admit_rx);

        // 3. Concurrent decode phase: admit_lock is FREE! Wait for BDONE <slot_id>.
        done_rx
            .await
            .unwrap_or_else(|_| Err(anyhow::anyhow!("engine closed during concurrent decode")))
    }

    async fn run_solo(
        &self,
        p: &mut LiveProc,
        prompt_ids: &[u32],
        max_new: usize,
        sampling: &SamplingParams,
        embeddings: Option<&[PathBuf]>,
        tx: &mpsc::UnboundedSender<EngineEvent>,
        cancel_rx: &mut oneshot::Receiver<()>,
    ) -> Result<()> {
        let keys = sampling.to_wire_keys();
        let mut cmd = String::with_capacity(prompt_ids.len() * 7 + 128);
        if let Some(embs) = embeddings {
            if !embs.is_empty() {
                let joined = embs
                    .iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join(",");
                let _ = write!(&mut cmd, "GENI {}{} {} ", max_new, keys, joined);
            } else {
                let _ = write!(&mut cmd, "GEN {}{} ", max_new, keys);
            }
        } else {
            let _ = write!(&mut cmd, "GEN {}{} ", max_new, keys);
        }
        for (i, id) in prompt_ids.iter().enumerate() {
            if i > 0 {
                cmd.push(',');
            }
            let _ = write!(&mut cmd, "{}", id);
        }
        cmd.push('\n');

        p.stdin.write_all(cmd.as_bytes()).await?;
        p.stdin.flush().await?;
        let prefill_t0 = std::time::Instant::now();

        let mut stopped = false;
        let mut line = String::new();
        loop {
            line.clear();
            let read_res = tokio::select! {
                r = p.stdout.read_line(&mut line) => r,
                _ = &mut *cancel_rx, if !stopped => {
                    stopped = true;
                    if self.can_stop {
                        let _ = p.stdin.write_all(b"STOP\n").await;
                        let _ = p.stdin.flush().await;
                    }
                    p.stdout.read_line(&mut line).await
                }
            };
            let n = read_res?;
            if n == 0 {
                let _ = tx.send(EngineEvent::Error("CUDA engine process terminated".to_string()));
                bail!("CUDA engine stdout closed mid-request");
            }
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("T ") {
                if let Ok(tok) = rest.parse::<u32>() {
                    if tx.send(EngineEvent::Token(tok)).is_err() && !stopped {
                        stopped = true;
                        if self.can_stop {
                            let _ = p.stdin.write_all(b"STOP\n").await;
                            let _ = p.stdin.flush().await;
                        }
                    }
                }
            } else if let Some(rest) = trimmed.strip_prefix("PP ") {
                if let Some(prog) = parse_pp(rest, prefill_t0) {
                    *self.progress.write() = Some(prog.clone());
                    let _ = tx.send(EngineEvent::Prefill(prog));
                }
            } else if let Some(rest) = trimmed.strip_prefix("DONE ") {
                match parse_done(rest) {
                    Ok(stats) => {
                        let _ = tx.send(EngineEvent::Done(stats));
                        break;
                    }
                    Err(e) => {
                        let msg = format!("malformed DONE from engine: {}", e);
                        let _ = tx.send(EngineEvent::Error(msg.clone()));
                        bail!(msg);
                    }
                }
            } else if let Some(rest) = trimmed.strip_prefix("ERR") {
                let msg = rest.trim().to_string();
                let _ = tx.send(EngineEvent::Error(msg.clone()));
                bail!("engine error: {}", msg);
            }
        }
        Ok(())
    }

    pub async fn shutdown(&self) {
        match &self.mode {
            EngineMode::Solo(proc_mtx) => {
                let mut guard = proc_mtx.lock().await;
                let _ = guard.stdin.write_all(b"QUIT\n").await;
                let _ = guard.stdin.flush().await;
                match tokio::time::timeout(std::time::Duration::from_secs(5), guard.child.wait()).await {
                    Ok(_) => {}
                    Err(_) => {
                        warn!("v1k-engine: QUIT timed out, killing child");
                        let _ = guard.child.kill().await;
                        let _ = guard.child.wait().await;
                    }
                }
            }
            EngineMode::Batch(rt) => {
                {
                    let mut sin = rt.stdin.lock().await;
                    let _ = sin.write_all(b"QUIT\n").await;
                    let _ = sin.flush().await;
                }
                let mut child = rt.child.lock().await;
                match tokio::time::timeout(std::time::Duration::from_secs(5), child.wait()).await {
                    Ok(_) => {}
                    Err(_) => {
                        warn!("v1k-engine: QUIT timed out, killing child");
                        let _ = child.kill().await;
                        let _ = child.wait().await;
                    }
                }
                if let Some(handle) = rt.reader_task.lock().await.take() {
                    let abort_handle = handle.abort_handle();
                    if tokio::time::timeout(std::time::Duration::from_secs(2), handle)
                        .await
                        .is_err()
                    {
                        abort_handle.abort();
                    }
                }
            }
        }
    }
}

async fn batch_reader_loop(
    mut reader: BufReader<ChildStdout>,
    stdin: Arc<Mutex<ChildStdin>>,
    state: Arc<RwLock<BatchState>>,
    progress: Arc<RwLock<Option<PrefillProgress>>>,
) {
    let mut line = String::new();
    loop {
        line.clear();
        let n = match reader.read_line(&mut line).await {
            Ok(n) => n,
            Err(e) => {
                fail_all_slots(&state, format!("CUDA engine read error: {}", e));
                return;
            }
        };
        if n == 0 {
            fail_all_slots(&state, "CUDA engine process terminated".to_string());
            return;
        }
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("BT ") {
            let mut it = rest.split_whitespace();
            if let (Some(s_str), Some(t_str)) = (it.next(), it.next()) {
                if let (Ok(slot), Ok(tok)) = (s_str.parse::<usize>(), t_str.parse::<u32>()) {
                    let dropped = {
                        let st = state.read();
                        if let Some(sl) = st.slots.get(&slot) {
                            sl.tx.send(EngineEvent::Token(tok)).is_err()
                        } else {
                            false
                        }
                    };
                    if dropped {
                        let mut sin = stdin.lock().await;
                        let _ = sin.write_all(format!("BSTOP {}\n", slot).as_bytes()).await;
                        let _ = sin.flush().await;
                    }
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("BDONE ") {
            // BDONE <slot> <produced> <finish> <ms> <drafts_accepted> <drafts_offered> <rounds>
            match parse_bdone(rest) {
                Ok((slot, produced, finish, decode_ms, drafts_accepted, drafts_tried)) => {
                    let removed = state.write().slots.remove(&slot);
                    if let Some(mut sl) = removed {
                        let stats = DoneStats {
                            generated: produced,
                            prompt_tokens: sl.prompt_tokens,
                            prompt_ms: sl.prompt_ms,
                            decode_ms: sl.first_tok_decode_ms + decode_ms,
                            finish,
                            drafts_accepted,
                            drafts_tried,
                            reused_tokens: sl.reused_tokens,
                        };
                        let _ = sl.tx.send(EngineEvent::Done(stats));
                        if let Some(dtx) = sl.done_tx.take() {
                            let _ = dtx.send(Ok(()));
                        }
                    }
                }
                Err(e) => {
                    warn!("v1k-engine: malformed BDONE '{}': {}", rest, e);
                    if let Some(slot) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<usize>().ok())
                    {
                        if let Some(mut sl) = state.write().slots.remove(&slot) {
                            let msg = format!("malformed BDONE from engine: {}", e);
                            let _ = sl.tx.send(EngineEvent::Error(msg.clone()));
                            if let Some(dtx) = sl.done_tx.take() {
                                let _ = dtx.send(Err(anyhow::anyhow!(msg)));
                            }
                        }
                    }
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("T ") {
            if let Ok(tok) = rest.parse::<u32>() {
                let st = state.read();
                if let Some(slot) = st.admitting_slot {
                    if let Some(sl) = st.slots.get(&slot) {
                        let _ = sl.tx.send(EngineEvent::Token(tok));
                    }
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("PP ") {
            let mut st = state.write();
            if let Some(slot) = st.admitting_slot {
                if let Some(sl) = st.slots.get_mut(&slot) {
                    if let Some(prog) = parse_pp(rest, sl.prefill_t0) {
                        *progress.write() = Some(prog.clone());
                        let _ = sl.tx.send(EngineEvent::Prefill(prog));
                    }
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("DONE ") {
            let mut st = state.write();
            if let Some(slot) = st.admitting_slot {
                match parse_done(rest) {
                    Ok(d) => {
                        if let Some(sl) = st.slots.get_mut(&slot) {
                            sl.prompt_tokens = d.prompt_tokens;
                            sl.prompt_ms = d.prompt_ms;
                            sl.first_generated = d.generated;
                            sl.first_tok_decode_ms = d.decode_ms;
                            sl.reused_tokens = d.reused_tokens;
                            sl.first_finish = d.finish;
                        }
                    }
                    Err(e) => {
                        warn!("v1k-engine: malformed DONE '{}' on slot {}: {}", rest, slot, e);
                        st.admitting_slot = None;
                        if let Some(mut sl) = st.slots.remove(&slot) {
                            let msg = format!("malformed DONE from engine: {}", e);
                            let _ = sl.tx.send(EngineEvent::Error(msg.clone()));
                            if let Some(atx) = sl.admit_tx.take() {
                                let _ = atx.send(Err(anyhow::anyhow!(msg.clone())));
                            }
                            if let Some(dtx) = sl.done_tx.take() {
                                let _ = dtx.send(Err(anyhow::anyhow!(msg)));
                            }
                        }
                    }
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("BADM ") {
            let f: Vec<&str> = rest.split_whitespace().collect();
            if let (Some(slot), Some(flag)) = (
                f.first().and_then(|s| s.parse::<usize>().ok()),
                f.get(1).and_then(|s| s.parse::<u32>().ok()),
            ) {
                let mut st = state.write();
                if st.admitting_slot == Some(slot) {
                    st.admitting_slot = None;
                }
                if flag == 1 {
                    if let Some(sl) = st.slots.get_mut(&slot) {
                        if let Some(atx) = sl.admit_tx.take() {
                            let _ = atx.send(Ok(true));
                        }
                    }
                } else {
                    if let Some(mut sl) = st.slots.remove(&slot) {
                        let stats = DoneStats {
                            generated: sl.first_generated,
                            prompt_tokens: sl.prompt_tokens,
                            prompt_ms: sl.prompt_ms,
                            decode_ms: sl.first_tok_decode_ms,
                            finish: sl.first_finish.clone(),
                            drafts_accepted: 0,
                            drafts_tried: 0,
                            reused_tokens: sl.reused_tokens,
                        };
                        let _ = sl.tx.send(EngineEvent::Done(stats));
                        if let Some(atx) = sl.admit_tx.take() {
                            let _ = atx.send(Ok(false));
                        }
                        if let Some(dtx) = sl.done_tx.take() {
                            let _ = dtx.send(Ok(()));
                        }
                    }
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("ERR") {
            let msg = rest.trim().to_string();
            let mut st = state.write();
            if let Some(slot) = st.admitting_slot.take() {
                if let Some(mut sl) = st.slots.remove(&slot) {
                    let _ = sl.tx.send(EngineEvent::Error(msg.clone()));
                    if let Some(atx) = sl.admit_tx.take() {
                        let _ = atx.send(Err(anyhow::anyhow!("engine error: {}", msg)));
                    }
                    if let Some(dtx) = sl.done_tx.take() {
                        let _ = dtx.send(Err(anyhow::anyhow!("engine error: {}", msg)));
                    }
                }
            } else {
                drop(st);
                fail_all_slots(&state, format!("engine error: {}", msg));
            }
        }
    }
}

fn fail_all_slots(state: &Arc<RwLock<BatchState>>, msg: String) {
    let mut st = state.write();
    st.terminated = Some(msg.clone());
    st.admitting_slot = None;
    for (_, mut sl) in st.slots.drain() {
        let _ = sl.tx.send(EngineEvent::Error(msg.clone()));
        if let Some(atx) = sl.admit_tx.take() {
            let _ = atx.send(Err(anyhow::anyhow!("{}", msg)));
        }
        if let Some(dtx) = sl.done_tx.take() {
            let _ = dtx.send(Err(anyhow::anyhow!("{}", msg)));
        }
    }
}

fn parse_pp(rest: &str, prefill_t0: std::time::Instant) -> Option<PrefillProgress> {
    let f: Vec<&str> = rest.split_whitespace().collect();
    if f.len() < 2 {
        return None;
    }
    let done = f[0].parse::<usize>().ok()?;
    let total = f[1].parse::<usize>().ok()?;
    let elapsed_ms = f
        .get(2)
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or_else(|| prefill_t0.elapsed().as_secs_f64() * 1000.0);
    let tok_s = f
        .get(3)
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or_else(|| {
            if elapsed_ms > 0.0 && done > 0 {
                done as f64 * 1000.0 / elapsed_ms
            } else {
                0.0
            }
        });
    Some(PrefillProgress {
        done,
        total,
        elapsed_ms,
        tok_s,
    })
}

fn parse_done(rest: &str) -> Result<DoneStats> {
    let f: Vec<&str> = rest.split_whitespace().collect();
    if f.len() < 5 {
        bail!("expected at least 5 fields in DONE, got {}", f.len());
    }
    Ok(DoneStats {
        generated: f[0].parse().context("invalid DONE generated count")?,
        prompt_tokens: f[1].parse().context("invalid DONE prompt_tokens")?,
        prompt_ms: f[2].parse().context("invalid DONE prompt_ms")?,
        decode_ms: f[3].parse().context("invalid DONE decode_ms")?,
        finish: f[4].to_string(),
        drafts_accepted: f.get(5).map(|s| s.parse()).transpose().context("invalid DONE drafts_accepted")?.unwrap_or(0),
        drafts_tried: f.get(6).map(|s| s.parse()).transpose().context("invalid DONE drafts_tried")?.unwrap_or(0),
        reused_tokens: f.get(7).map(|s| s.parse()).transpose().context("invalid DONE reused_tokens")?.unwrap_or(0),
    })
}

fn parse_bdone(rest: &str) -> Result<(usize, usize, String, f64, usize, usize)> {
    let f: Vec<&str> = rest.split_whitespace().collect();
    if f.len() < 4 {
        bail!("expected at least 4 fields in BDONE, got {}", f.len());
    }
    let slot: usize = f[0].parse().context("invalid BDONE slot")?;
    let produced: usize = f[1].parse().context("invalid BDONE produced")?;
    let finish = f[2].to_string();
    let decode_ms: f64 = f[3].parse().context("invalid BDONE decode_ms")?;
    let drafts_accepted: usize = f.get(4).map(|s| s.parse()).transpose().context("invalid BDONE drafts_accepted")?.unwrap_or(0);
    let drafts_tried: usize = f.get(5).map(|s| s.parse()).transpose().context("invalid BDONE drafts_tried")?.unwrap_or(0);
    Ok((slot, produced, finish, decode_ms, drafts_accepted, drafts_tried))
}


impl CudaEngine {
    pub fn cache_snapshot(&self) -> ConversationCacheInfo {
        let mut info = self.cache_stats.read().clone();
        match &self.mode {
            EngineMode::Batch(rt) => {
                let st = rt.state.read();
                let mut slots = Vec::with_capacity(rt.batch_slots);
                for i in 0..rt.batch_slots {
                    let active_slot = st.slots.get(&i);
                    let tokens = active_slot
                        .map(|a| a.prompt_tokens)
                        .unwrap_or_else(|| st.last_prefix.get(i).map(|v| v.len()).unwrap_or(0));
                    let reused = active_slot.map(|a| a.reused_tokens).unwrap_or(0);
                    slots.push(SlotCacheInfo {
                        slot: i,
                        active: active_slot.is_some(),
                        tokens,
                        reused_tokens: reused,
                    });
                }
                info.slots = slots;
            }
            EngineMode::Solo(_) => {
                info.slots = vec![SlotCacheInfo {
                    slot: 0,
                    active: *self.active_requests.read() > 0,
                    tokens: 0,
                    reused_tokens: 0,
                }];
            }
        }
        info
    }
}

fn parse_cache_stderr_line(line: &str, cs: &Arc<RwLock<ConversationCacheInfo>>) {
    if line.starts_with("conversation cache:") {
        let mut info = cs.write();
        if let Some(rest) = line.strip_prefix("conversation cache: parked ") {
            // e.g. "63034 tokens in 217 ms, parked=2 bytes=3865772032"
            let toks = rest.split_whitespace().next().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            let mut ms = 0.0;
            if let Some(idx) = rest.find(" in ") {
                ms = rest[idx + 4..].split_whitespace().next().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
            }
            for tok in rest.split_whitespace() {
                if let Some(v) = tok.strip_prefix("parked=") {
                    if let Ok(p) = v.parse::<usize>() { info.parked_count = p; }
                } else if let Some(v) = tok.strip_prefix("bytes=") {
                    if let Ok(b) = v.parse::<u64>() { info.parked_bytes = b; }
                }
            }
            let detail = format!("{} parked ({:.2} GiB)", info.parked_count, info.parked_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
            info.recent_events.insert(0, CacheEvent {
                kind: "parked".into(),
                tokens: toks,
                detail,
                elapsed_ms: ms,
            });
            info.recent_events.truncate(12);
        } else if line.contains("the first message (") {
            // e.g. "conversation cache: the first message (28192 tokens) parked on its own with 6 checkpoints inside, in 119 ms"
            let toks = line.split('(').nth(1).and_then(|s| s.split_whitespace().next()).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            let ms = line.rsplit(" in ").next().and_then(|s| s.split_whitespace().next()).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
            info.parked_count = info.parked_count.max(1);
            info.recent_events.insert(0, CacheEvent {
                kind: "root".into(),
                tokens: toks,
                detail: "system prompt root checkpointed".into(),
                elapsed_ms: ms,
            });
            info.recent_events.truncate(12);
        } else if line.contains("evicted") || line.contains("dropped") {
            info.recent_events.insert(0, CacheEvent {
                kind: "evict".into(),
                tokens: 0,
                detail: line.trim_start_matches("conversation cache: ").to_string(),
                elapsed_ms: 0.0,
            });
            info.recent_events.truncate(12);
        }
    } else if line.contains("cloned ") && line.contains(" tokens from slot ") {
        // e.g. "v1k: slot 1 cloned 62687 tokens from slot 0 for a 62658-token shared prefix, kept to its checkpoint at 62650, in 345 ms"
        let mut info = cs.write();
        info.total_clones += 1;
        let toks = line.split("cloned ").nth(1).and_then(|s| s.split_whitespace().next()).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let ms = line.rsplit(" in ").next().and_then(|s| s.split_whitespace().next()).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
        info.recent_events.insert(0, CacheEvent {
            kind: "clone".into(),
            tokens: toks,
            detail: line.split(": ").nth(1).unwrap_or(line).to_string(),
            elapsed_ms: ms,
        });
        info.recent_events.truncate(12);
    }
}
