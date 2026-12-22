use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;
use v1k_core::V1kConfig;
use v1k_engine::EngineManager;

#[derive(Parser)]
#[command(name = "v1k", version, about = "V1k: Native Rust Multi-GPU V100 Inference Engine")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the V1k inference server and live Volta monitor UI
    Serve {
        #[arg(short, long, default_value = "./v1k.toml")]
        config: PathBuf,
        #[arg(short, long)]
        profile: Option<String>,
        #[arg(long)]
        port: Option<u16>,
    },
    /// Show live V1k server and 3x V100 GPU status
    Status {
        #[arg(long, default_value = "http://127.0.0.1:8084")]
        url: String,
    },
    /// Hot-swap the active model profile on a running V1k server
    Load {
        profile: String,
        #[arg(long, default_value = "http://127.0.0.1:8084")]
        url: String,
    },
    /// List configured model profiles in v1k.toml
    Models {
        #[arg(short, long, default_value = "./v1k.toml")]
        config: PathBuf,
    },
    /// Run a cold prefill + decode benchmark against a running V1k server
    Bench {
        #[arg(long, default_value = "http://127.0.0.1:8084")]
        url: String,
        #[arg(long, default_value = "local")]
        api_key: String,
        #[arg(long, default_value_t = 85)]
        reps: usize,
        #[arg(long, default_value_t = 200)]
        max_new: usize,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Serve { config, profile, port } => {
            let mut cfg = V1kConfig::load(&config)?;
            if let Some(p) = port {
                cfg.server.port = p;
            }
            let target_profile = profile.unwrap_or_else(|| cfg.server.default_profile.clone());
            let mgr = Arc::new(EngineManager::new(cfg));

            // Spawn initial model load in background so /health and Monitor UI respond immediately
            let mgr_load = mgr.clone();
            let prof_load = target_profile.clone();
            tokio::spawn(async move {
                if let Err(e) = mgr_load.load_profile(&prof_load).await {
                    error!("failed to load initial profile '{}': {:#}", prof_load, e);
                }
            });

            // Graceful Ctrl-C / SIGTERM shutdown
            let mgr_sig = mgr.clone();
            tokio::spawn(async move {
                let _ = tokio::signal::ctrl_c().await;
                info!("v1k: shutting down cleanly...");
                if let Some(cur) = mgr_sig.current() {
                    cur.engine.shutdown().await;
                }
                std::process::exit(0);
            });

            v1k_server::serve(mgr).await?;
        }
        Cmd::Status { url } => {
            let client = reqwest::Client::new();
            let resp: serde_json::Value = client
                .get(format!("{}/api/status", url.trim_end_matches('/')))
                .send()
                .await?
                .json()
                .await?;
            println!("V1k Status: {}", resp["status"].as_str().unwrap_or("unknown"));
            println!(
                "Active Model: {} (ctx={})",
                resp["active_display_name"].as_str().unwrap_or("none"),
                resp["max_context"].as_u64().unwrap_or(0)
            );
            if let Some(gpus) = resp["gpus"].as_array() {
                for g in gpus {
                    println!(
                        "  GPU {}: {} | VRAM {:.2}/{:.1} GiB | {}°C | {:.0}/{:.0} W | SM {} MHz / HBM {} MHz",
                        g["index"].as_u64().unwrap_or(0),
                        g["name"].as_str().unwrap_or(""),
                        g["vram_used_mib"].as_f64().unwrap_or(0.0) / 1024.0,
                        g["vram_total_mib"].as_f64().unwrap_or(0.0) / 1024.0,
                        g["temp_c"].as_u64().unwrap_or(0),
                        g["power_w"].as_f64().unwrap_or(0.0),
                        g["power_limit_w"].as_f64().unwrap_or(0.0),
                        g["sm_clock_mhz"].as_u64().unwrap_or(0),
                        g["mem_clock_mhz"].as_u64().unwrap_or(0),
                    );
                }
            }
        }
        Cmd::Load { profile, url } => {
            let client = reqwest::Client::new();
            let resp = client
                .post(format!("{}/api/load", url.trim_end_matches('/')))
                .json(&serde_json::json!({"profile": profile}))
                .send()
                .await?;
            println!("{}", resp.text().await?);
        }
        Cmd::Models { config } => {
            let cfg = V1kConfig::load(&config)?;
            for (k, p) in &cfg.profiles {
                let def = if k == &cfg.server.default_profile { " (default)" } else { "" };
                println!("{}{} - {} [ctx={}, batch={}]", k, def, p.display_name, p.max_context, p.batch_slots);
            }
        }
        Cmd::Bench { url, api_key, reps, max_new } => {
            let para = "In multi-GPU inference on NVIDIA Volta (sm_70) PCIe accelerators, memory bandwidth and PCIe Gen3 synchronization dominate decode latency, while prefill is compute-bound on FP16 Tensor Cores. Quantized Mixture-of-Experts models balance active parameter bytes against dequantization ALU cost across streaming multiprocessors and shared L2 caches. ";
            let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis();
            let prompt = format!("[V1kBench {}] {}\n\nList the three main hardware factors mentioned above and explain each in two sentences.", nonce, para.repeat(reps));
            let client = reqwest::Client::new();
            let t0 = Instant::now();
            let resp: serde_json::Value = client
                .post(format!("{}/v1/chat/completions", url.trim_end_matches('/')))
                .header("Authorization", format!("Bearer {}", api_key))
                .json(&serde_json::json!({
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_new,
                    "temperature": 0.0,
                    "stream": false
                }))
                .send()
                .await?
                .json()
                .await?;
            let total_s = t0.elapsed().as_secs_f64();
            let ptok = resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
            let ctok = resp["usage"]["completion_tokens"].as_u64().unwrap_or(0);
            println!("V1k Bench: prompt={} tok, gen={} tok, wall={:.2}s", ptok, ctok, total_s);
        }
    }
    Ok(())
}
