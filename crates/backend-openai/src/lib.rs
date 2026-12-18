//! Synchronous OpenAI-compatible chat-completions backend for NyArness.
//!
//! The driver can talk to any endpoint exposing `POST {base_url}/chat/completions`
//! (OpenAI, OpenRouter, llama.cpp server, LM Studio, vLLM, Ollama's OpenAI shim, ...).
//! It is a normal [`BackendDriver`]: commands arrive on a channel, one background
//! thread owns the control loop, and each generation runs on its own blocking thread.
//!
//! Backend-specific notes:
//! - `LoadModel` is a logical load: it emits `Loaded` immediately with an empty placement.
//!   The remote model id comes from [`OpenAiConfig::model`]; `LoadConfig::model_path` is ignored.
//! - Only standard Chat Completions fields are sent: `model`, `messages`, `stream`,
//!   `max_tokens`, `temperature`, `top_p`, and optionally `seed` and `stop`.
//! - `kv_used_tokens` is always `0` (the cache is remote and opaque). `prompt_tokens` /
//!   `eval_tokens` come from a `usage` block when the server reports one; otherwise
//!   `prompt_tokens` is `0` and `eval_tokens` counts streamed content chunks, which is
//!   an approximation, not a tokenizer count.

use anyhow::{Context, Result};
use core_ipc::{
    ActualPlacement, BackendDriver, ChatMessage, SamplingParams, ToolCall, ToolDef, UiCommand,
    WorkerEvent,
};
use crossbeam_channel::{Receiver, Sender, unbounded};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

const MAX_JSON_RESPONSE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ERROR_BODY_BYTES: u64 = 64 * 1024;

/// Connection settings for an OpenAI-compatible endpoint.
#[derive(Debug, Clone)]
pub struct OpenAiConfig {
    /// API root without `/chat/completions`, e.g. `https://api.openai.com/v1`.
    /// A trailing slash or a trailing `/chat/completions` is normalized away.
    pub base_url: String,
    /// Optional bearer token. `None`, empty or whitespace-only omits `Authorization`.
    pub api_key: Option<String>,
    /// Remote model id sent as the `model` field.
    pub model: String,
    /// TCP/TLS connect budget.
    pub connect_timeout: Duration,
    /// Time allowed until response headers arrive.
    pub response_timeout: Duration,
    /// Maximum idle time between network reads during a streamed response.
    /// There is deliberately no global request timeout, so long generations are allowed.
    pub read_timeout: Duration,
}

impl OpenAiConfig {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: normalize_base_url(&base_url.into()),
            api_key: None,
            model: model.into(),
            connect_timeout: Duration::from_secs(10),
            response_timeout: Duration::from_secs(60),
            read_timeout: Duration::from_secs(60),
        }
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    pub fn endpoint(&self) -> String {
        format!("{}/chat/completions", self.base_url)
    }
}

fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    let without_endpoint = trimmed.strip_suffix("/chat/completions").unwrap_or(trimmed);
    let trimmed = without_endpoint.trim_end_matches('/');
    if trimmed.is_empty() {
        DEFAULT_BASE_URL.to_owned()
    } else {
        trimmed.to_owned()
    }
}

type GenerationSlot = Arc<Mutex<Option<(u64, Arc<AtomicBool>)>>>;

/// Driver for an OpenAI-compatible HTTP endpoint. Dropping it asks the control thread
/// to cancel any active stream and exit.
pub struct OpenAiDriver {
    id: String,
    cmd_tx: Sender<UiCommand>,
    events: Receiver<WorkerEvent>,
}

impl OpenAiDriver {
    pub fn new(config: OpenAiConfig) -> Result<Self> {
        let (cmd_tx, cmd_rx) = unbounded();
        let (ev_tx, ev_rx) = unbounded();
        let slot: GenerationSlot = Arc::new(Mutex::new(None));
        thread::Builder::new()
            .name("openai-driver".into())
            .spawn(move || control_loop(config, cmd_rx, ev_tx, slot))
            .context("failed to spawn OpenAI driver thread")?;
        Ok(Self {
            id: "openai".into(),
            cmd_tx,
            events: ev_rx,
        })
    }
}

impl Drop for OpenAiDriver {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(UiCommand::Shutdown);
    }
}

impl BackendDriver for OpenAiDriver {
    fn id(&self) -> &str {
        &self.id
    }

    fn send(&mut self, cmd: UiCommand) -> Result<()> {
        cmd.validate()
            .map_err(|msg| anyhow::anyhow!("invalid command for openai driver: {msg}"))?;
        self.cmd_tx
            .send(cmd)
            .map_err(|_| anyhow::anyhow!("openai driver control channel is closed"))
    }

    fn events(&self) -> &Receiver<WorkerEvent> {
        &self.events
    }

    fn worker_pid(&self) -> Option<u32> {
        None
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn emit(events: &Sender<WorkerEvent>, event: &WorkerEvent) {
    let _ = events.send(event.clone());
}

fn cancel_current(slot: &GenerationSlot) {
    if let Some((_, flag)) = lock(slot).as_ref() {
        flag.store(true, Ordering::Relaxed);
    }
}

fn cancel_request(slot: &GenerationSlot, req_id: u64) {
    if let Some((active_id, flag)) = lock(slot).as_ref()
        && *active_id == req_id
    {
        flag.store(true, Ordering::Relaxed);
    }
}

fn clear_slot(slot: &GenerationSlot, req_id: u64) {
    let mut guard = lock(slot);
    if guard
        .as_ref()
        .is_some_and(|(active_id, _)| *active_id == req_id)
    {
        *guard = None;
    }
}

fn control_loop(
    config: OpenAiConfig,
    cmd_rx: Receiver<UiCommand>,
    events: Sender<WorkerEvent>,
    slot: GenerationSlot,
) {
    let mut loaded = false;

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            UiCommand::Probe => emit(
                &events,
                &WorkerEvent::Capabilities {
                    backend: "openai".into(),
                    version: env!("CARGO_PKG_VERSION").into(),
                    devices: Vec::new(),
                    supports_tensor_override: false,
                    supports_kv_quant: false,
                    supports_tools: true,
                },
            ),
            UiCommand::LoadModel { req_id, cfg: _ } => {
                // Remote models are not paged into local memory; loading is logical.
                loaded = true;
                emit(
                    &events,
                    &WorkerEvent::Loaded {
                        req_id,
                        placement: ActualPlacement::default(),
                        load_ms: 0,
                    },
                );
            }
            UiCommand::UnloadModel { req_id } => {
                cancel_current(&slot);
                loaded = false;
                emit(&events, &WorkerEvent::Unloaded { req_id });
            }
            UiCommand::Generate {
                req_id,
                prompt,
                messages,
                tools,
                sampling,
            } => {
                if !loaded {
                    emit(
                        &events,
                        &WorkerEvent::Error {
                            req_id: Some(req_id),
                            code: "not_loaded".into(),
                            message: "no model is loaded; send load_model first".into(),
                        },
                    );
                    continue;
                }
                if lock(&slot).is_some() {
                    emit(
                        &events,
                        &WorkerEvent::Error {
                            req_id: Some(req_id),
                            code: "busy".into(),
                            message: "a generation is already running".into(),
                        },
                    );
                    continue;
                }

                let cancel = Arc::new(AtomicBool::new(false));
                *lock(&slot) = Some((req_id, Arc::clone(&cancel)));
                let thread_config = config.clone();
                let thread_events = events.clone();
                let thread_slot = Arc::clone(&slot);
                let spawned = thread::Builder::new()
                    .name(format!("openai-gen-{req_id}"))
                    .spawn(move || {
                        run_generation(
                            req_id,
                            thread_config,
                            prompt,
                            messages,
                            tools,
                            sampling,
                            &thread_events,
                            &thread_slot,
                            cancel,
                        );
                    });
                if let Err(err) = spawned {
                    clear_slot(&slot, req_id);
                    emit(
                        &events,
                        &WorkerEvent::Error {
                            req_id: Some(req_id),
                            code: "spawn_failed".into(),
                            message: format!("failed to spawn generation thread: {err}"),
                        },
                    );
                }
            }
            UiCommand::Cancel { req_id } => cancel_request(&slot, req_id),
            UiCommand::Shutdown => {
                cancel_current(&slot);
                break;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_generation(
    req_id: u64,
    config: OpenAiConfig,
    prompt: String,
    messages: Option<Vec<ChatMessage>>,
    tools: Option<Vec<ToolDef>>,
    sampling: SamplingParams,
    events: &Sender<WorkerEvent>,
    slot: &GenerationSlot,
    cancel: Arc<AtomicBool>,
) {
    let end = request_generation(
        req_id,
        &config,
        &prompt,
        messages.as_deref(),
        tools.as_deref(),
        &sampling,
        events,
        &cancel,
    );
    // Clear before emitting the final event, so an immediate follow-up Generate is accepted.
    clear_slot(slot, req_id);
    match end {
        GenerationEnd::Stats {
            prompt_tokens,
            prompt_ms,
            eval_tokens,
            eval_ms,
            stop_reason,
        } => emit(
            events,
            &WorkerEvent::GenerationStats {
                req_id,
                prompt_tokens,
                prompt_ms,
                eval_tokens,
                eval_ms,
                kv_used_tokens: 0,
                stop_reason,
            },
        ),
        GenerationEnd::Error { code, message } => emit(
            events,
            &WorkerEvent::Error {
                req_id: Some(req_id),
                code,
                message,
            },
        ),
    }
}

enum GenerationEnd {
    Stats {
        prompt_tokens: u32,
        prompt_ms: f64,
        eval_tokens: u32,
        eval_ms: f64,
        stop_reason: String,
    },
    Error {
        code: String,
        message: String,
    },
}

impl GenerationEnd {
    fn error(code: &str, message: impl Into<String>) -> Self {
        Self::Error {
            code: code.to_owned(),
            message: message.into(),
        }
    }

    fn cancelled() -> Self {
        Self::Stats {
            prompt_tokens: 0,
            prompt_ms: 0.0,
            eval_tokens: 0,
            eval_ms: 0.0,
            stop_reason: "cancelled".into(),
        }
    }
}

fn build_agent(config: &OpenAiConfig) -> ureq::Agent {
    let built = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(config.connect_timeout))
        .timeout_recv_response(Some(config.response_timeout))
        .timeout_per_read(Some(config.read_timeout))
        .build();
    built.into()
}

fn wire_message_to_json(msg: &ChatMessage) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("role".into(), json!(msg.role));
    obj.insert("content".into(), json!(msg.content));
    if let Some(calls) = &msg.tool_calls
        && !calls.is_empty()
    {
        let arr: Vec<Value> = calls
            .iter()
            .map(|c| {
                json!({
                    "id": c.id,
                    "type": "function",
                    "function": {
                        "name": c.name,
                        "arguments": c.arguments,
                    }
                })
            })
            .collect();
        obj.insert("tool_calls".into(), Value::Array(arr));
    }
    if let Some(id) = &msg.tool_call_id {
        obj.insert("tool_call_id".into(), json!(id));
    }
    if let Some(name) = &msg.name {
        obj.insert("name".into(), json!(name));
    }
    Value::Object(obj)
}

fn build_payload(
    model: &str,
    prompt: &str,
    messages: Option<&[ChatMessage]>,
    tools: Option<&[ToolDef]>,
    sampling: &SamplingParams,
) -> String {
    let mut body = serde_json::Map::new();
    body.insert("model".into(), json!(model));
    let wire_messages = match messages {
        Some(list) if !list.is_empty() => {
            Value::Array(list.iter().map(wire_message_to_json).collect())
        }
        _ => json!([{ "role": "user", "content": prompt }]),
    };
    body.insert("messages".into(), wire_messages);
    if let Some(tools) = tools
        && !tools.is_empty()
    {
        let arr: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                })
            })
            .collect();
        body.insert("tools".into(), Value::Array(arr));
        body.insert("tool_choice".into(), json!("auto"));
    }
    body.insert("stream".into(), json!(true));
    body.insert("max_tokens".into(), json!(sampling.max_tokens));
    body.insert("temperature".into(), json!(sampling.temperature));
    body.insert("top_p".into(), json!(sampling.top_p));
    if let Some(seed) = sampling.seed {
        body.insert("seed".into(), json!(seed));
    }
    if !sampling.stop.is_empty() {
        body.insert("stop".into(), json!(sampling.stop));
    }
    if let Some(effort) = sampling
        .reasoning_effort
        .as_deref()
        .map(str::trim)
        .filter(|e| !e.is_empty())
    {
        body.insert("reasoning_effort".into(), json!(effort));
    }
    Value::Object(body).to_string()
}

#[allow(clippy::too_many_arguments)]
fn request_generation(
    req_id: u64,
    config: &OpenAiConfig,
    prompt: &str,
    messages: Option<&[ChatMessage]>,
    tools: Option<&[ToolDef]>,
    sampling: &SamplingParams,
    events: &Sender<WorkerEvent>,
    cancel: &AtomicBool,
) -> GenerationEnd {
    if cancel.load(Ordering::Relaxed) {
        return GenerationEnd::cancelled();
    }

    let endpoint = config.endpoint();
    let payload = build_payload(&config.model, prompt, messages, tools, sampling);
    let agent = build_agent(config);
    let mut request = agent
        .post(&endpoint)
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream");
    if let Some(key) = config
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|key| !key.is_empty())
    {
        request = request.header("Authorization", format!("Bearer {key}"));
    }

    let started = Instant::now();
    let response = match request.send(payload) {
        Ok(response) => response,
        Err(err) => {
            if cancel.load(Ordering::Relaxed) {
                return GenerationEnd::cancelled();
            }
            return GenerationEnd::error(
                "request_failed",
                format!("request to {endpoint} failed: {err}"),
            );
        }
    };
    let (parts, body) = response.into_parts();
    let status = parts.status.as_u16();
    if !(200..300).contains(&status) {
        let body_text = read_limited(body.into_reader(), MAX_ERROR_BODY_BYTES).unwrap_or_default();
        return GenerationEnd::error(
            &format!("http_{status}"),
            error_message_from_body(&body_text, status),
        );
    }

    let is_sse = parts
        .headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.to_ascii_lowercase().contains("text/event-stream"));
    if is_sse {
        consume_sse(req_id, body.into_reader(), events, cancel, started)
    } else {
        consume_json(req_id, body.into_reader(), events, cancel, started)
    }
}

fn read_limited(mut reader: impl Read, limit: u64) -> std::io::Result<String> {
    let mut buf = Vec::new();
    reader.by_ref().take(limit).read_to_end(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn error_message_from_body(body: &str, status: u16) -> String {
    if let Ok(value) = serde_json::from_str::<Value>(body) {
        if let Some(message) = value.pointer("/error/message").and_then(Value::as_str) {
            return message.to_owned();
        }
        if let Some(message) = value.get("message").and_then(Value::as_str) {
            return message.to_owned();
        }
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        format!("HTTP {status}")
    } else {
        trimmed.chars().take(512).collect()
    }
}

#[derive(Debug, Deserialize, Default)]
struct Usage {
    #[serde(default)]
    prompt_tokens: Option<u32>,
    #[serde(default)]
    completion_tokens: Option<u32>,
}

#[derive(Debug, Deserialize, Default)]
struct WireToolCallDelta {
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<WireToolFunctionDelta>,
}

#[derive(Debug, Deserialize, Default)]
struct WireToolFunctionDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct Delta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<WireToolCallDelta>>,
}

#[derive(Debug, Deserialize, Default)]
struct StreamChoice {
    #[serde(default)]
    delta: Delta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    #[serde(default)]
    usage: Option<Usage>,
    /// Some compatible servers report mid-stream failures as `data: {"error": ...}`.
    #[serde(default)]
    error: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletion {
    #[serde(default)]
    choices: Vec<CompletionChoice>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
struct CompletionChoice {
    #[serde(default)]
    message: Option<CompletionMessage>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CompletionMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<WireToolCallDelta>>,
}

fn consume_sse(
    req_id: u64,
    reader: impl Read,
    events: &Sender<WorkerEvent>,
    cancel: &AtomicBool,
    started: Instant,
) -> GenerationEnd {
    let mut reader = BufReader::new(reader);
    let mut line = String::new();
    let mut usage: Option<Usage> = None;
    let mut finish_reason: Option<String> = None;
    let mut chunks = 0u32;
    let mut done = false;
    let mut cancelled = false;
    let mut first_token_at: Option<Instant> = None;
    let mut tool_calls_acc: Vec<ToolCall> = Vec::new();

    loop {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) => {
                if cancel.load(Ordering::Relaxed) {
                    cancelled = true;
                    break;
                }
                return GenerationEnd::error(
                    "stream_read",
                    format!("failed to read SSE stream: {err}"),
                );
            }
        }
        // Cancellation may have been requested while blocked waiting for the next line.
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }

        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            continue;
        }
        let Some(data) = trimmed.strip_prefix("data:") else {
            continue; // event:, id:, retry: and unknown SSE fields are ignored
        };
        let data = data.trim();
        if data.is_empty() {
            continue;
        }
        if data == "[DONE]" {
            done = true;
            break;
        }

        let chunk: StreamChunk = match serde_json::from_str(data) {
            Ok(chunk) => chunk,
            Err(err) => {
                let preview: String = data.chars().take(200).collect();
                return GenerationEnd::error(
                    "invalid_stream",
                    format!("invalid SSE JSON chunk from server ({err}): {preview}"),
                );
            }
        };
        if let Some(error) = chunk.error {
            let message = error
                .pointer("/message")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| error.to_string());
            return GenerationEnd::error("stream_error", message);
        }
        if let Some(new_usage) = chunk.usage {
            usage = Some(new_usage);
        }
        if let Some(choice) = chunk.choices.into_iter().next() {
            if let Some(reason) = choice.finish_reason.filter(|reason| !reason.is_empty()) {
                finish_reason = Some(reason);
            }
            if let Some(reasoning) = choice
                .delta
                .reasoning_content
                .or(choice.delta.reasoning)
                .filter(|text| !text.is_empty())
            {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                chunks = chunks.saturating_add(1);
                emit(
                    events,
                    &WorkerEvent::ReasoningToken {
                        req_id,
                        text: reasoning,
                    },
                );
            }
            if let Some(deltas) = choice.delta.tool_calls {
                for delta in deltas {
                    let idx = delta.index.unwrap_or(tool_calls_acc.len());
                    while tool_calls_acc.len() <= idx {
                        tool_calls_acc.push(ToolCall {
                            id: String::new(),
                            name: String::new(),
                            arguments: String::new(),
                        });
                    }
                    let slot = &mut tool_calls_acc[idx];
                    if let Some(id) = delta.id.filter(|s| !s.is_empty()) {
                        slot.id = id;
                    }
                    if let Some(func) = delta.function {
                        if let Some(name) = func.name.filter(|s| !s.is_empty()) {
                            slot.name.push_str(&name);
                        }
                        if let Some(args) = func.arguments {
                            slot.arguments.push_str(&args);
                        }
                    }
                }
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
            }
            if let Some(text) = choice.delta.content.filter(|text| !text.is_empty()) {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                chunks = chunks.saturating_add(1);
                emit(events, &WorkerEvent::Token { req_id, text });
            }
        }
    }

    if !cancelled && !tool_calls_acc.is_empty() {
        for (i, call) in tool_calls_acc.iter_mut().enumerate() {
            if call.id.is_empty() {
                call.id = format!("call_{req_id}_{i}");
            }
        }
        emit(
            events,
            &WorkerEvent::ToolCalls {
                req_id,
                calls: tool_calls_acc,
            },
        );
    }

    let elapsed = started.elapsed();
    let prompt_ms = first_token_at
        .map(|at| at.saturating_duration_since(started).as_secs_f64() * 1000.0)
        .unwrap_or(elapsed.as_secs_f64() * 1000.0);
    let eval_ms = first_token_at
        .map(|at| at.elapsed().as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let stop_reason = if cancelled {
        "cancelled".to_owned()
    } else if let Some(reason) = finish_reason {
        reason
    } else if done {
        "stop".to_owned()
    } else {
        "eof".to_owned()
    };
    let prompt_tokens = usage
        .as_ref()
        .and_then(|usage| usage.prompt_tokens)
        .unwrap_or(0);
    let eval_tokens = usage
        .as_ref()
        .and_then(|usage| usage.completion_tokens)
        .unwrap_or(chunks);

    GenerationEnd::Stats {
        prompt_tokens,
        prompt_ms,
        eval_tokens,
        eval_ms,
        stop_reason,
    }
}

fn consume_json(
    req_id: u64,
    reader: impl Read,
    events: &Sender<WorkerEvent>,
    cancel: &AtomicBool,
    started: Instant,
) -> GenerationEnd {
    let text = match read_limited(reader, MAX_JSON_RESPONSE_BYTES) {
        Ok(text) => text,
        Err(err) => {
            return GenerationEnd::error(
                "response_read",
                format!("failed to read response body: {err}"),
            );
        }
    };
    if cancel.load(Ordering::Relaxed) {
        return GenerationEnd::cancelled();
    }
    let parsed: ChatCompletion = match serde_json::from_str(&text) {
        Ok(parsed) => parsed,
        Err(err) => {
            let preview: String = text.trim().chars().take(200).collect();
            return GenerationEnd::error(
                "invalid_response",
                format!(
                    "server returned non-stream JSON that is not a chat completion ({err}): {preview}"
                ),
            );
        }
    };
    let Some(choice) = parsed.choices.into_iter().next() else {
        return GenerationEnd::error("invalid_response", "response contained no choices");
    };

    let (reasoning, content, raw_tool_calls) = match choice.message {
        Some(message) => (
            message
                .reasoning_content
                .or(message.reasoning)
                .unwrap_or_default(),
            message.content.unwrap_or_default(),
            message.tool_calls,
        ),
        None => (String::new(), String::new(), None),
    };
    let mut emitted = 0u32;
    if !reasoning.is_empty() {
        emitted = emitted.saturating_add(1);
        emit(
            events,
            &WorkerEvent::ReasoningToken {
                req_id,
                text: reasoning,
            },
        );
    }
    if !content.is_empty() {
        emitted = emitted.saturating_add(1);
        emit(
            events,
            &WorkerEvent::Token {
                req_id,
                text: content,
            },
        );
    }
    if let Some(calls) = raw_tool_calls
        && !calls.is_empty()
    {
        let parsed: Vec<ToolCall> = calls
            .into_iter()
            .enumerate()
            .map(|(i, c)| ToolCall {
                id: c
                    .id
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("call_{req_id}_{i}")),
                name: c
                    .function
                    .as_ref()
                    .and_then(|f| f.name.clone())
                    .unwrap_or_default(),
                arguments: c
                    .function
                    .and_then(|f| f.arguments)
                    .unwrap_or_else(|| "{}".into()),
            })
            .collect();
        emit(
            events,
            &WorkerEvent::ToolCalls {
                req_id,
                calls: parsed,
            },
        );
    }
    let prompt_tokens = parsed
        .usage
        .as_ref()
        .and_then(|usage| usage.prompt_tokens)
        .unwrap_or(0);
    let eval_tokens = parsed
        .usage
        .as_ref()
        .and_then(|usage| usage.completion_tokens)
        .unwrap_or(emitted);
    let stop_reason = choice
        .finish_reason
        .filter(|reason| !reason.is_empty())
        .unwrap_or_else(|| "stop".into());
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;

    GenerationEnd::Stats {
        prompt_tokens,
        prompt_ms: total_ms,
        eval_tokens,
        eval_ms: 0.0,
        stop_reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_url_is_normalized() {
        assert_eq!(normalize_base_url("  "), DEFAULT_BASE_URL);
        assert_eq!(
            normalize_base_url("http://localhost:11434/v1/"),
            "http://localhost:11434/v1"
        );
        assert_eq!(
            normalize_base_url("https://example.test/v1/chat/completions/"),
            "https://example.test/v1"
        );
        let config = OpenAiConfig::new("http://localhost:1234/v1/", "local-model");
        assert_eq!(
            config.endpoint(),
            "http://localhost:1234/v1/chat/completions"
        );
    }

    #[test]
    fn payload_contains_only_standard_chat_completion_fields() {
        let sampling = SamplingParams {
            max_tokens: 64,
            temperature: 0.25,
            top_p: 0.9,
            seed: Some(42),
            stop: vec!["END".into()],
            ..SamplingParams::default()
        };
        let payload: Value =
            serde_json::from_str(&build_payload("my-model", "hi", None, None, &sampling)).unwrap();
        assert_eq!(payload["model"], "my-model");
        assert_eq!(payload["stream"], true);
        assert_eq!(payload["messages"][0]["role"], "user");
        assert_eq!(payload["messages"][0]["content"], "hi");
        assert_eq!(payload["max_tokens"], 64);
        assert_eq!(payload["seed"], 42);
        assert_eq!(payload["stop"], json!(["END"]));
        for omitted in ["top_k", "min_p", "repeat_penalty"] {
            assert!(payload.get(omitted).is_none(), "{omitted} must not be sent");
        }

        let payload: Value = serde_json::from_str(&build_payload(
            "m",
            "p",
            None,
            None,
            &SamplingParams::default(),
        ))
        .unwrap();
        assert!(
            payload.get("seed").is_none(),
            "absent seed must be omitted, not null"
        );
        assert!(payload.get("stop").is_none(), "empty stop must be omitted");

        let structured = vec![
            ChatMessage::new("system", "Answer concisely."),
            ChatMessage::new("user", "Hello"),
            ChatMessage::new("assistant", "Hi!"),
            ChatMessage::new("user", "Status?"),
        ];
        let payload: Value = serde_json::from_str(&build_payload(
            "m",
            "ignored fallback",
            Some(&structured),
            None,
            &SamplingParams::default(),
        ))
        .unwrap();
        assert_eq!(payload["messages"].as_array().unwrap().len(), 4);
        assert_eq!(payload["messages"][0]["role"], "system");
        assert_eq!(payload["messages"][0]["content"], "Answer concisely.");
        assert_eq!(payload["messages"][3]["role"], "user");
        assert_eq!(payload["messages"][3]["content"], "Status?");
    }

    #[test]
    fn error_body_prefers_json_error_message() {
        assert_eq!(
            error_message_from_body(r#"{"error":{"message":"bad key"}}"#, 401),
            "bad key"
        );
        assert_eq!(
            error_message_from_body(r#"{"message":"nope"}"#, 400),
            "nope"
        );
        assert_eq!(
            error_message_from_body("  plain error  ", 500),
            "plain error"
        );
        assert_eq!(error_message_from_body("", 503), "HTTP 503");
    }
}
