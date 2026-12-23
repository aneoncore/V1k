pub mod ui;

use anyhow::Result;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};
use tower_http::cors::CorsLayer;
use tracing::{error, info};
use uuid::Uuid;
use v1k_core::{query_gpu_telemetry, RequestRecord, SamplingParams};
use v1k_engine::{DoneStats, EngineEvent, EngineManager};
use v1k_tokenizer::parser::{ParsedToolCall, StreamEvent, StreamParser};
use v1k_tokenizer::template::{render_mistral_chat, render_qwen_chat, ChatMessage, RenderOptions};

#[derive(Clone)]
pub struct AppState {
    pub manager: Arc<EngineManager>,
}

pub fn build_router(manager: Arc<EngineManager>) -> Router {
    let state = AppState { manager };
    Router::new()
        .route("/", get(monitor_ui))
        .route("/health", get(health))
        .route("/api/status", get(api_status))
        .route("/api/load", post(api_load))
        .route("/v1/models", get(v1_models))
        .route("/v1/chat/completions", post(v1_chat_completions))
        .route("/v1/messages", post(v1_messages))
        .layer(DefaultBodyLimit::max(256 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
    info!("V1k server received shutdown signal; draining and releasing GPUs...");
}

pub async fn serve(manager: Arc<EngineManager>) -> Result<()> {
    let host = manager.config.server.host.clone();
    let port = manager.config.server.port;
    let addr = format!("{}:{}", host, port);
    let mgr_for_shutdown = manager.clone();
    let app = build_router(manager);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!("V1k server listening on http://{}/ (OpenAI /v1/chat/completions, Messages API /v1/messages)", addr);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    mgr_for_shutdown.shutdown().await;
    info!("V1k server stopped cleanly.");
    Ok(())
}

fn check_auth(headers: &HeaderMap, expected: Option<&str>) -> bool {
    let Some(key) = expected else { return true };
    if key.is_empty() {
        return true;
    }
    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        if let Some(tok) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer ")) {
            if tok.trim() == key {
                return true;
            }
        }
    }
    if let Some(xkey) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        if xkey.trim() == key {
            return true;
        }
    }
    false
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

async fn monitor_ui() -> Html<&'static str> {
    Html(ui::MONITOR_HTML)
}

async fn health(State(st): State<AppState>) -> impl IntoResponse {
    let ready = st.manager.current().is_some();
    let code = if ready { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    (
        code,
        Json(json!({
            "status": if ready { "ok" } else { "loading" },
            "message": st.manager.status_message(),
        })),
    )
}

async fn api_status(State(st): State<AppState>) -> impl IntoResponse {
    let cur = st.manager.current();
    let gpus = query_gpu_telemetry().await;
    let profiles: Vec<String> = st.manager.config.profiles.keys().cloned().collect();
    Json(json!({
        "status": st.manager.status_message(),
        "ready": cur.is_some(),
        "active_profile": cur.as_ref().map(|c| c.profile_id.clone()),
        "active_display_name": cur.as_ref().map(|c| c.profile.display_name.clone()),
        "max_context": cur.as_ref().map(|c| c.engine.max_context),
        "active_requests": st.manager.active_requests(),
        "prefill": st.manager.prefill_progress(),
        "decode": st.manager.decode_progress(),
        "profiles": profiles,
        "gpus": gpus,
        "conversation_cache": st.manager.conversation_cache(),
        "recent_requests": st.manager.recent_requests(),
    }))
}

#[derive(Deserialize)]
struct LoadReq {
    profile: String,
}

async fn api_load(State(st): State<AppState>, Json(req): Json<LoadReq>) -> impl IntoResponse {
    let mgr = st.manager.clone();
    let prof = req.profile.clone();
    if mgr.config.resolve_profile(&prof).is_none() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": format!("unknown profile '{}'", prof)})),
        );
    }
    tokio::spawn(async move {
        if let Err(e) = mgr.load_profile(&prof).await {
            error!("v1k: failed to load profile '{}': {:#}", prof, e);
        }
    });
    (
        StatusCode::ACCEPTED,
        Json(json!({"status": "loading", "profile": req.profile})),
    )
}

async fn v1_models(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !check_auth(&headers, st.manager.config.server.api_key.as_deref()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let mut data = Vec::new();
    let ts = now_unix();
    if let Some(cur) = st.manager.current() {
        data.push(json!({
            "id": cur.profile.display_name,
            "object": "model",
            "created": ts,
            "owned_by": "v1k",
            "context_length": cur.engine.max_context,
        }));
        for alias in &cur.profile.aliases {
            data.push(json!({
                "id": alias,
                "object": "model",
                "created": ts,
                "owned_by": "v1k",
                "context_length": cur.engine.max_context,
            }));
        }
    }
    Json(json!({"object": "list", "data": data})).into_response()
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    min_p: Option<f64>,
    #[serde(default)]
    repetition_penalty: Option<f64>,
    #[serde(default)]
    frequency_penalty: Option<f64>,
    #[serde(default)]
    presence_penalty: Option<f64>,
    #[serde(default)]
    penalty_last_n: Option<i64>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
}

fn parse_stop_seqs(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

fn record_done(mgr: &EngineManager, req_id: &str, model: &str, stats: &DoneStats) {
    let read_tok = stats.prompt_tokens.saturating_sub(stats.reused_tokens);
    let pp_tps = if stats.prompt_ms > 0.0 {
        read_tok as f64 * 1000.0 / stats.prompt_ms
    } else {
        0.0
    };
    let dec_tps = if stats.decode_ms > 0.0 {
        stats.generated as f64 * 1000.0 / stats.decode_ms
    } else {
        0.0
    };
    mgr.record_request(RequestRecord {
        id: req_id.to_string(),
        timestamp_ms: now_ms(),
        model: model.to_string(),
        prompt_tokens: stats.prompt_tokens,
        reused_tokens: stats.reused_tokens,
        completion_tokens: stats.generated,
        prefill_ms: stats.prompt_ms,
        decode_ms: stats.decode_ms,
        prefill_tok_s: pp_tps,
        decode_tok_s: dec_tps,
        drafts_accepted: stats.drafts_accepted,
        drafts_tried: stats.drafts_tried,
        finish_reason: stats.finish.clone(),
    });
}

async fn v1_chat_completions(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    if !check_auth(&headers, st.manager.config.server.api_key.as_deref()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let Some(lm) = st.manager.current() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": st.manager.status_message(), "type": "server_error"}})),
        )
            .into_response();
    };

    let enable_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let req_max_hint = req.max_completion_tokens.or(req.max_tokens).unwrap_or(4096);
    let reasoning_effort = req
        .reasoning_effort
        .clone()
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|v| v.get("reasoning_effort"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| {
            if req_max_hint < 2048 {
                "low".to_string()
            } else if req_max_hint < 8192 {
                "medium".to_string()
            } else {
                "xhigh".to_string()
            }
        });

    let (prompt_text, images) = if lm.tokenizer.is_qwen() {
        render_qwen_chat(
            &req.messages,
            req.tools.as_deref(),
            &RenderOptions {
                enable_thinking,
                reasoning_effort,
                add_generation_prompt: true,
                preserve_thinking: true,
            },
        )
    } else {
        render_mistral_chat(&req.messages, req.tools.as_deref())
    };

    let tok_clone = lm.tokenizer.clone();
    let prompt_ids = match tokio::task::spawn_blocking(move || tok_clone.encode(&prompt_text, true)).await {
        Ok(ids) => ids,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": format!("tokenization failed: {}", e)}})),
            )
                .into_response();
        }
    };

    let max_avail = lm.engine.max_context.saturating_sub(prompt_ids.len().saturating_add(8));
    if max_avail == 0 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": format!(
                        "This model's maximum context length is {} tokens, but your messages resulted in {} tokens.",
                        lm.engine.max_context,
                        prompt_ids.len()
                    ),
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded"
                }
            })),
        )
            .into_response();
    }
    let max_new = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(32768)
        .min(max_avail);

    let stop_seqs = parse_stop_seqs(req.stop.as_ref());
    let sampling = SamplingParams {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        repetition_penalty: req.repetition_penalty,
        frequency_penalty: req.frequency_penalty,
        presence_penalty: req.presence_penalty,
        penalty_last_n: req.penalty_last_n,
        seed: req.seed,
        stop: stop_seqs.clone(),
    };

    let req_id = format!("chatcmpl-{}", &Uuid::new_v4().simple().to_string()[..16]);
    let model_name = if req.model.is_empty() {
        lm.profile.display_name.clone()
    } else {
        req.model.clone()
    };
    let created = now_unix();
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let start_in_thinking = lm.tokenizer.is_qwen() && enable_thinking;

    let (tx, mut rx) = mpsc::unbounded_channel::<EngineEvent>();
    let (cancel_tx, cancel_rx) = oneshot::channel::<()>();
    let mgr_bg = st.manager.clone();
    let prompt_ids_bg = prompt_ids.clone();
    let images_bg = images.clone();
    let sampling_bg = sampling.clone();
    tokio::spawn(async move {
        if let Err(e) = mgr_bg
            .generate(&prompt_ids_bg, max_new, &sampling_bg, &images_bg, tx, cancel_rx)
            .await
        {
            error!("v1k generation error: {:#}", e);
        }
    });

    if req.stream {
        let mgr_done = st.manager.clone();
        let tok = lm.tokenizer.clone();
        let eos_id = tok.eos_id();
        let eot_id = tok.eot_id();
        let stream = async_stream::stream! {
            let mut cancel_opt = Some(cancel_tx);
            let mut parser = StreamParser::new(start_in_thinking, stop_seqs);
            let mut tool_idx: usize = 0;
            let mut had_tool_calls = false;
            let mut final_stats: Option<DoneStats> = None;

            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineEvent::Prefill(_) => {}
                    EngineEvent::Token(id) => {
                        if id == eos_id || id == eot_id {
                            continue;
                        }
                        let bytes = tok.token_bytes(id);
                        let parsed = parser.push_bytes(&bytes);
                        for pe in parsed {
                            let chunk = match pe {
                                StreamEvent::Reasoning(r) => json!({
                                    "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                    "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": r}, "finish_reason": null}]
                                }),
                                StreamEvent::Content(c) => json!({
                                    "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": c}, "finish_reason": null}]
                                }),
                                StreamEvent::ToolCall(tc) => {
                                    had_tool_calls = true;
                                    let idx = tool_idx;
                                    tool_idx += 1;
                                    json!({
                                        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                        "choices": [{"index": 0, "delta": {
                                            "role": "assistant",
                                            "tool_calls": [{
                                                "index": idx,
                                                "id": tc.id,
                                                "type": "function",
                                                "function": {"name": tc.name, "arguments": tc.arguments}
                                            }]
                                        }, "finish_reason": null}]
                                    })
                                }
                            };
                            yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
                        }
                        if parser.is_stopped() {
                            if let Some(c) = cancel_opt.take() {
                                let _ = c.send(());
                            }
                        }
                    }
                    EngineEvent::Done(stats) => {
                        final_stats = Some(stats);
                        break;
                    }
                    EngineEvent::Error(msg) => {
                        let err_chunk = json!({"error": {"message": msg, "type": "server_error"}});
                        yield Ok::<Event, Infallible>(Event::default().data(err_chunk.to_string()));
                        break;
                    }
                }
            }

            // Flush remaining parser buffer
            for pe in parser.finish() {
                let chunk = match pe {
                    StreamEvent::Reasoning(r) => json!({
                        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": {"reasoning_content": r}, "finish_reason": null}]
                    }),
                    StreamEvent::Content(c) => json!({
                        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": {"content": c}, "finish_reason": null}]
                    }),
                    StreamEvent::ToolCall(tc) => {
                        had_tool_calls = true;
                        let idx = tool_idx;
                        tool_idx += 1;
                        json!({
                            "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                            "choices": [{"index": 0, "delta": {
                                "tool_calls": [{
                                    "index": idx,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {"name": tc.name, "arguments": tc.arguments}
                                }]
                            }, "finish_reason": null}]
                        })
                    }
                };
                yield Ok::<Event, Infallible>(Event::default().data(chunk.to_string()));
            }

            let finish_reason = if had_tool_calls {
                "tool_calls".to_string()
            } else if let Some(ref s) = final_stats {
                if s.finish == "length" { "length".to_string() } else { "stop".to_string() }
            } else {
                "stop".to_string()
            };

            let end_chunk = json!({
                "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
            });
            yield Ok::<Event, Infallible>(Event::default().data(end_chunk.to_string()));

            if let Some(ref s) = final_stats {
                record_done(&mgr_done, &req_id, &model_name, s);
                if include_usage {
                    let uchunk = json!({
                        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": s.prompt_tokens,
                            "completion_tokens": s.generated,
                            "total_tokens": s.prompt_tokens + s.generated,
                        }
                    });
                    yield Ok::<Event, Infallible>(Event::default().data(uchunk.to_string()));
                }
            }
            yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
        };
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    // Non-streaming OpenAI response
    let mut cancel_opt = Some(cancel_tx);
    let mut parser = StreamParser::new(start_in_thinking, stop_seqs);
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
    let mut final_stats: Option<DoneStats> = None;
    let eos_id = lm.tokenizer.eos_id();
    let eot_id = lm.tokenizer.eot_id();

    while let Some(ev) = rx.recv().await {
        match ev {
            EngineEvent::Prefill(_) => {}
            EngineEvent::Token(id) => {
                if id == eos_id || id == eot_id {
                    continue;
                }
                let bytes = lm.tokenizer.token_bytes(id);
                for pe in parser.push_bytes(&bytes) {
                    match pe {
                        StreamEvent::Reasoning(r) => reasoning.push_str(&r),
                        StreamEvent::Content(c) => content.push_str(&c),
                        StreamEvent::ToolCall(tc) => tool_calls.push(tc),
                    }
                }
                if parser.is_stopped() {
                    if let Some(c) = cancel_opt.take() {
                        let _ = c.send(());
                    }
                }
            }
            EngineEvent::Done(s) => {
                final_stats = Some(s);
                break;
            }
            EngineEvent::Error(msg) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error": {"message": msg, "type": "server_error"}})),
                )
                    .into_response();
            }
        }
    }
    for pe in parser.finish() {
        match pe {
            StreamEvent::Reasoning(r) => reasoning.push_str(&r),
            StreamEvent::Content(c) => content.push_str(&c),
            StreamEvent::ToolCall(tc) => tool_calls.push(tc),
        }
    }

    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else if final_stats.as_ref().map(|s| s.finish.as_str()) == Some("length") {
        "length"
    } else {
        "stop"
    };

    let (ptok, ctok) = if let Some(ref s) = final_stats {
        record_done(&st.manager, &req_id, &model_name, s);
        (s.prompt_tokens, s.generated)
    } else {
        (prompt_ids.len(), 0)
    };

    let mut msg = json!({
        "role": "assistant",
        "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(content) },
    });
    if !reasoning.is_empty() {
        msg["reasoning_content"] = Value::String(reasoning);
    }
    if !tool_calls.is_empty() {
        msg["tool_calls"] = Value::Array(
            tool_calls
                .into_iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments}
                    })
                })
                .collect(),
        );
    }

    Json(json!({
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": ptok,
            "completion_tokens": ctok,
            "total_tokens": ptok + ctok,
        }
    }))
    .into_response()
}

// ---- Messages API /v1/messages endpoint ----

#[derive(Debug, Deserialize)]
struct MessagesRequest {
    #[serde(default)]
    model: String,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default = "default_anth_max")]
    max_tokens: usize,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    stream: bool,
}
fn default_anth_max() -> usize {
    4096
}

fn messages_to_chat(req: &MessagesRequest) -> (Vec<ChatMessage>, Option<Vec<Value>>) {
    let mut out = Vec::new();
    if let Some(sys) = &req.system {
        let s = match sys {
            Value::String(s) => s.clone(),
            Value::Array(arr) => arr
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if !s.is_empty() {
            out.push(ChatMessage {
                role: "system".to_string(),
                content: Value::String(s),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
        }
    }
    for m in &req.messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
        let content = m.get("content").cloned().unwrap_or(Value::Null);
        out.push(ChatMessage {
            role,
            content,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
    }
    let tools = req.tools.as_ref().map(|ts| {
        ts.iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.get("name").and_then(|v| v.as_str()).unwrap_or("tool"),
                        "description": t.get("description").and_then(|v| v.as_str()).unwrap_or(""),
                        "parameters": t.get("input_schema").cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                    }
                })
            })
            .collect()
    });
    (out, tools)
}

async fn v1_messages(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<MessagesRequest>,
) -> Response {
    if !check_auth(&headers, st.manager.config.server.api_key.as_deref()) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": {"type": "authentication_error", "message": "unauthorized"}}))).into_response();
    }
    let Some(lm) = st.manager.current() else {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {"type": "overloaded_error", "message": st.manager.status_message()}}))).into_response();
    };
    let (messages, tools) = messages_to_chat(&req);
    let (prompt_text, images) = if lm.tokenizer.is_qwen() {
        render_qwen_chat(&messages, tools.as_deref(), &RenderOptions::default())
    } else {
        render_mistral_chat(&messages, tools.as_deref())
    };
    let tok_clone = lm.tokenizer.clone();
    let Ok(prompt_ids) = tokio::task::spawn_blocking(move || tok_clone.encode(&prompt_text, true)).await else {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": "tokenization failed"}}))).into_response();
    };
    let stop_seqs = req.stop_sequences.clone().unwrap_or_default();
    let sampling = SamplingParams {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        stop: stop_seqs.clone(),
        ..Default::default()
    };
    let msg_id = format!("msg_{}", &Uuid::new_v4().simple().to_string()[..16]);
    let model_name = if req.model.is_empty() { lm.profile.display_name.clone() } else { req.model.clone() };
    let (tx, mut rx) = mpsc::unbounded_channel::<EngineEvent>();
    let (cancel_tx, cancel_rx) = oneshot::channel::<()>();
    let mgr_bg = st.manager.clone();
    let pids_bg = prompt_ids.clone();
    let max_avail = lm.engine.max_context.saturating_sub(prompt_ids.len().saturating_add(8));
    if max_avail == 0 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": format!(
                        "This model's maximum context length is {} tokens, but your messages resulted in {} tokens.",
                        lm.engine.max_context,
                        prompt_ids.len()
                    )
                }
            })),
        )
            .into_response();
    }
    let max_new = req.max_tokens.min(max_avail);
    tokio::spawn(async move {
        let _ = mgr_bg.generate(&pids_bg, max_new, &sampling, &images, tx, cancel_rx).await;
    });

    let mut cancel_opt = Some(cancel_tx);
    let mut parser = StreamParser::new(lm.tokenizer.is_qwen(), stop_seqs);
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut final_stats = None;
    let eos_id = lm.tokenizer.eos_id();
    let eot_id = lm.tokenizer.eot_id();

    while let Some(ev) = rx.recv().await {
        match ev {
            EngineEvent::Token(id) => {
                if id == eos_id || id == eot_id { continue; }
                for pe in parser.push_bytes(&lm.tokenizer.token_bytes(id)) {
                    match pe {
                        StreamEvent::Reasoning(r) => reasoning.push_str(&r),
                        StreamEvent::Content(c) => content.push_str(&c),
                        StreamEvent::ToolCall(tc) => tool_calls.push(tc),
                    }
                }
                if parser.is_stopped() {
                    if let Some(c) = cancel_opt.take() { let _ = c.send(()); }
                }
            }
            EngineEvent::Done(s) => { final_stats = Some(s); break; }
            EngineEvent::Error(e) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"type": "api_error", "message": e}}))).into_response();
            }
            EngineEvent::Prefill(_) => {}
        }
    }
    for pe in parser.finish() {
        match pe {
            StreamEvent::Reasoning(r) => reasoning.push_str(&r),
            StreamEvent::Content(c) => content.push_str(&c),
            StreamEvent::ToolCall(tc) => tool_calls.push(tc),
        }
    }
    let mut blocks = Vec::new();
    if !reasoning.is_empty() {
        blocks.push(json!({"type": "thinking", "thinking": reasoning}));
    }
    if !content.is_empty() {
        blocks.push(json!({"type": "text", "text": content}));
    }
    for tc in &tool_calls {
        let input: Value = serde_json::from_str(&tc.arguments).unwrap_or_else(|_| json!({}));
        blocks.push(json!({"type": "tool_use", "id": tc.id, "name": tc.name, "input": input}));
    }
    let (ptok, ctok) = if let Some(ref s) = final_stats {
        record_done(&st.manager, &msg_id, &model_name, s);
        (s.prompt_tokens, s.generated)
    } else {
        (prompt_ids.len(), 0)
    };
    let stop_reason = if !tool_calls.is_empty() { "tool_use" } else { "end_turn" };
    let _ = req.stream; // non-streaming JSON response (clients also accept standard JSON)
    Json(json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": blocks,
        "stop_reason": stop_reason,
        "usage": {"input_tokens": ptok, "output_tokens": ctok}
    }))
    .into_response()
}
