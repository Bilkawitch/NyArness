//! `worker-llama`: pure-Rust JSON-lines sidecar for NyArness that owns a private
//! `llama-server` subprocess on `127.0.0.1:<ephemeral-port>`.
//!
//! Invariants:
//! - `stdout` carries **only** `core_ipc::WorkerEvent` JSON lines. All diagnostics and
//!   child `llama-server` output stay on `stderr` or `WorkerEvent::Log`.
//! - Each `llama-server` process runs with its own directory as `cwd` (DLL isolation) and
//!   is attached to a Windows Job Object with `KILL_ON_JOB_CLOSE` so no zombie survives.

mod log_parser;

use anyhow::{Context, Result, anyhow};
use core_ipc::{
    ChatMessage, LoadConfig, SamplingParams, ToolCall, ToolDef, UiCommand, WorkerEvent,
};
use crossbeam_channel::{Sender, bounded, unbounded};
use log_parser::{LogParser, parse_list_devices};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

const MAX_ERROR_BODY_BYTES: u64 = 64 * 1024;
const LOAD_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Clone)]
struct Emitter {
    out: Arc<Mutex<io::Stdout>>,
}

impl Emitter {
    fn new() -> Self {
        Self {
            out: Arc::new(Mutex::new(io::stdout())),
        }
    }

    fn emit(&self, event: &WorkerEvent) {
        let mut out = lock(&self.out);
        let res = (|| -> io::Result<()> {
            serde_json::to_writer(&mut *out, event).map_err(io::Error::other)?;
            out.write_all(b"\n")?;
            out.flush()
        })();
        let _ = res;
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

enum Incoming {
    Command(UiCommand),
    BadJson(String),
}

type GenerationSlot = Arc<Mutex<Option<(u64, Arc<AtomicBool>)>>>;

struct RunningServer {
    child: Child,
    port: u16,
    n_ctx: u32,
    #[cfg(windows)]
    _job: Option<std::os::windows::io::OwnedHandle>,
}

impl RunningServer {
    fn stop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn main() -> Result<()> {
    let server_bin = find_llama_server();
    let emitter = Emitter::new();
    match &server_bin {
        Some(path) => eprintln!(
            "worker-llama {} ready (llama-server: {})",
            env!("CARGO_PKG_VERSION"),
            path.display()
        ),
        None => eprintln!(
            "worker-llama {} started, but llama-server was not found",
            env!("CARGO_PKG_VERSION")
        ),
    }

    let (tx, rx) = unbounded::<Incoming>();
    spawn_stdin_reader(tx);

    let slot: GenerationSlot = Arc::new(Mutex::new(None));
    let mut running: Option<RunningServer> = None;

    while let Ok(incoming) = rx.recv() {
        let cmd = match incoming {
            Incoming::BadJson(message) => {
                emitter.emit(&WorkerEvent::Error {
                    req_id: None,
                    code: "bad_json".into(),
                    message,
                });
                continue;
            }
            Incoming::Command(cmd) => cmd,
        };

        match cmd {
            UiCommand::Probe => handle_probe(server_bin.as_deref(), &emitter),
            UiCommand::LoadModel { req_id, cfg } => {
                cancel_current(&slot);
                if let Some(mut prev) = running.take() {
                    prev.stop();
                }
                let Some(bin) = server_bin.as_deref() else {
                    emitter.emit(&WorkerEvent::Error {
                        req_id: Some(req_id),
                        code: "missing_runtime".into(),
                        message: "llama-server executable not found (set NYARNESS_LLAMA_SERVER or place it under llama-runtime/)".into(),
                    });
                    continue;
                };
                match load_server(bin, req_id, &cfg, &emitter) {
                    Ok(server) => running = Some(server),
                    Err(err) => emitter.emit(&WorkerEvent::Error {
                        req_id: Some(req_id),
                        code: "load_failed".into(),
                        message: format!("{err:#}"),
                    }),
                }
            }
            UiCommand::UnloadModel { req_id } => {
                cancel_current(&slot);
                if let Some(mut prev) = running.take() {
                    prev.stop();
                }
                emitter.emit(&WorkerEvent::Unloaded { req_id });
            }
            UiCommand::Generate {
                req_id,
                prompt,
                messages,
                tools,
                sampling,
            } => {
                handle_generate(
                    req_id,
                    prompt,
                    messages,
                    tools,
                    sampling,
                    running.as_ref(),
                    &emitter,
                    &slot,
                );
            }
            UiCommand::Cancel { req_id } => cancel_request(&slot, req_id),
            UiCommand::Shutdown => {
                cancel_current(&slot);
                if let Some(mut prev) = running.take() {
                    prev.stop();
                }
                break;
            }
        }
    }
    Ok(())
}

fn spawn_stdin_reader(tx: Sender<Incoming>) {
    thread::Builder::new()
        .name("llama-stdin".into())
        .spawn(move || {
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let line = match line {
                    Ok(line) => line,
                    Err(err) => {
                        let _ = tx.send(Incoming::BadJson(format!("stdin read error: {err}")));
                        break;
                    }
                };
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let incoming = match serde_json::from_str::<UiCommand>(line) {
                    Ok(cmd) => Incoming::Command(cmd),
                    Err(err) => Incoming::BadJson(err.to_string()),
                };
                if tx.send(incoming).is_err() {
                    break;
                }
            }
        })
        .expect("spawn worker-llama stdin reader");
}

fn find_llama_server() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };

    if let Some(explicit) = std::env::var_os("NYARNESS_LLAMA_SERVER") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for candidate in [dir.join("llama-runtime").join(exe_name), dir.join(exe_name)] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    #[cfg(windows)]
    for candidate in [
        r"C:\AI\llama\cuda\llama-server.exe",
        r"C:\AI\llama\cpu\llama-server.exe",
    ] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return Some(p);
        }
    }

    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn handle_probe(server_bin: Option<&Path>, emitter: &Emitter) {
    let (version, devices) = match server_bin {
        Some(bin) => {
            let version = probe_version(bin).unwrap_or_else(|| "unknown".into());
            let devices = probe_devices(bin);
            (version, devices)
        }
        None => ("missing".into(), Vec::new()),
    };

    emitter.emit(&WorkerEvent::Capabilities {
        backend: "llama.cpp".into(),
        version,
        devices,
        supports_tensor_override: true,
        supports_kv_quant: true,
        supports_tools: true,
    });
}

fn configure_hidden(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
}

fn probe_version(bin: &Path) -> Option<String> {
    let mut cmd = Command::new(bin);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = bin.parent() {
        cmd.current_dir(dir);
    }
    configure_hidden(&mut cmd);
    let out = cmd.output().ok()?;
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    text.lines()
        .find(|line| line.to_ascii_lowercase().contains("version:"))
        .map(|line| line.trim().to_owned())
}

fn probe_devices(bin: &Path) -> Vec<core_ipc::DeviceSpec> {
    let mut cmd = Command::new(bin);
    cmd.arg("--list-devices")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = bin.parent() {
        cmd.current_dir(dir);
    }
    configure_hidden(&mut cmd);
    match cmd.output() {
        Ok(out) => {
            let text = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            parse_list_devices(&text)
        }
        Err(_) => parse_list_devices(""),
    }
}

fn pick_free_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0").context("failed to bind ephemeral port")?;
    Ok(listener.local_addr()?.port())
}

fn needs_flash_attn_for_kv(kv_type_v: &str) -> bool {
    let lower = kv_type_v.trim().to_ascii_lowercase();
    !matches!(lower.as_str(), "f16" | "bf16" | "f32" | "")
}

fn build_server_args(cfg: &LoadConfig, port: u16) -> Vec<String> {
    let flash_attn = cfg.flash_attn || needs_flash_attn_for_kv(&cfg.kv_type_v);
    let mut args = vec![
        "-m".into(),
        cfg.model_path.clone(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
        "-c".into(),
        cfg.n_ctx.max(512).to_string(),
        "-b".into(),
        cfg.n_batch.max(1).to_string(),
        "-ub".into(),
        cfg.n_ubatch.max(1).to_string(),
        "-ngl".into(),
        cfg.n_gpu_layers.to_string(),
        "-ctk".into(),
        cfg.kv_type_k.clone(),
        "-ctv".into(),
        cfg.kv_type_v.clone(),
        "-fa".into(),
        if flash_attn { "on" } else { "off" }.into(),
        "-lm".into(),
        if cfg.mmap { "mmap" } else { "none" }.into(),
        "-np".into(),
        "1".into(),
        "--no-webui".into(),
        "--jinja".into(),
        "--reasoning-format".into(),
        "deepseek".into(),
        "-fit".into(),
        "off".into(),
        "-v".into(),
    ];
    if cfg.n_threads > 0 {
        args.push("-t".into());
        args.push(cfg.n_threads.to_string());
    }
    if let Some(main_gpu) = cfg.main_gpu {
        args.push("-mg".into());
        args.push(main_gpu.to_string());
    }
    if !cfg.tensor_split.is_empty() {
        let split = cfg
            .tensor_split
            .iter()
            .map(|v| format!("{v:.4}"))
            .collect::<Vec<_>>()
            .join(",");
        args.push("-ts".into());
        args.push(split);
    }
    for ov in &cfg.tensor_overrides {
        args.push("-ot".into());
        args.push(format!("{}={}", ov.pattern, ov.device));
    }
    args
}

enum LoadSignal {
    Ready(core_ipc::ActualPlacement),
    Failed(String),
}

fn load_server(
    bin: &Path,
    req_id: u64,
    cfg: &LoadConfig,
    emitter: &Emitter,
) -> Result<RunningServer> {
    if !Path::new(&cfg.model_path).is_file() {
        return Err(anyhow!("model file does not exist: {}", cfg.model_path));
    }

    let port = pick_free_port()?;
    let args = build_server_args(cfg, port);
    eprintln!(
        "worker-llama launching: {} {}",
        bin.display(),
        args.join(" ")
    );
    emitter.emit(&WorkerEvent::LoadProgress {
        req_id,
        progress: 0.08,
        stage: "starting llama-server".into(),
    });

    let mut cmd = Command::new(bin);
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = bin.parent() {
        cmd.current_dir(dir);
    }
    configure_hidden(&mut cmd);

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn {}", bin.display()))?;
    #[cfg(windows)]
    let job = attach_to_kill_on_close_job(&child).ok();

    let stdout = child.stdout.take().expect("piped llama-server stdout");
    let stderr = child.stderr.take().expect("piped llama-server stderr");

    // Redirect llama-server stdout to our stderr so it can never contaminate JSON-lines stdout.
    thread::Builder::new()
        .name("llama-srv-stdout".into())
        .spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match reader.read_until(b'\n', &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let line = String::from_utf8_lossy(&buf);
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            eprintln!("[llama-stdout] {trimmed}");
                        }
                    }
                }
            }
        })
        .ok();

    let (ready_tx, ready_rx) = bounded::<LoadSignal>(1);
    let log_emitter = emitter.clone();
    thread::Builder::new()
        .name("llama-srv-stderr".into())
        .spawn(move || {
            let mut reader = BufReader::new(stderr);
            let mut parser = LogParser::default();
            let mut signaled = false;
            let mut last_progress = 0.08_f32;
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match reader.read_until(b'\n', &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
                let raw = String::from_utf8_lossy(&buf);
                let line = raw.trim();
                if line.is_empty() {
                    continue;
                }
                let is_noisy_dump = line.contains("llama_model_loader: - kv")
                    || line.contains("assigned to device ")
                    || line.contains("create_tensor: loading tensor ")
                    || line.contains("notifying SSE clients about event 'status_change'");
                if !is_noisy_dump {
                    eprintln!("[llama] {line}");
                }

                if let Some((progress, stage)) = parser.feed_line(line) {
                    if !signaled && progress >= last_progress {
                        last_progress = progress;
                        log_emitter.emit(&WorkerEvent::LoadProgress {
                            req_id,
                            progress,
                            stage: stage.into(),
                        });
                    }
                    if parser.listening && !signaled {
                        signaled = true;
                        let _ = ready_tx.try_send(LoadSignal::Ready(parser.build_placement()));
                    }
                }

                // Surface key llama.cpp lines inside the UI console too.
                let lower = line.to_ascii_lowercase();
                if lower.contains("offloaded ")
                    || lower.contains("buffer size =")
                    || line.contains(" E ")
                    || lower.contains("error")
                    || lower.contains("failed")
                    || lower.contains("requires flash_attn")
                    || lower.contains("warning")
                    || lower.contains("listening on")
                    || lower.contains("tensor overrides")
                {
                    log_emitter.emit(&WorkerEvent::Log {
                        level: if line.contains(" E ")
                            || lower.contains("error")
                            || lower.contains("failed")
                            || lower.contains("requires flash_attn")
                        {
                            "error".into()
                        } else if lower.contains("warning") || line.contains(" W ") {
                            "warn".into()
                        } else {
                            "info".into()
                        },
                        text: line.chars().take(320).collect(),
                    });
                }
            }
            if !signaled {
                let _ = ready_tx.try_send(LoadSignal::Failed(parser.error_summary()));
            }
        })
        .context("failed to spawn llama-server stderr thread")?;

    let started = Instant::now();
    match ready_rx.recv_timeout(LOAD_TIMEOUT) {
        Ok(LoadSignal::Ready(placement)) => {
            let load_ms = started.elapsed().as_millis() as u64;
            emitter.emit(&WorkerEvent::Loaded {
                req_id,
                placement,
                load_ms,
            });
            Ok(RunningServer {
                child,
                port,
                n_ctx: cfg.n_ctx.max(512),
                #[cfg(windows)]
                _job: job,
            })
        }
        Ok(LoadSignal::Failed(msg)) => {
            let _ = child.kill();
            let _ = child.wait();
            Err(anyhow!("{msg}"))
        }
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            Err(anyhow!(
                "timed out after {}s waiting for llama-server to load",
                LOAD_TIMEOUT.as_secs()
            ))
        }
    }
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

#[allow(clippy::too_many_arguments)]
fn handle_generate(
    req_id: u64,
    prompt: String,
    messages: Option<Vec<ChatMessage>>,
    tools: Option<Vec<ToolDef>>,
    sampling: SamplingParams,
    running: Option<&RunningServer>,
    emitter: &Emitter,
    slot: &GenerationSlot,
) {
    let Some(server) = running else {
        emitter.emit(&WorkerEvent::Error {
            req_id: Some(req_id),
            code: "not_loaded".into(),
            message: "no model is loaded; send load_model first".into(),
        });
        return;
    };
    if lock(slot).is_some() {
        emitter.emit(&WorkerEvent::Error {
            req_id: Some(req_id),
            code: "busy".into(),
            message: "a generation is already running".into(),
        });
        return;
    }

    let cancel = Arc::new(AtomicBool::new(false));
    *lock(slot) = Some((req_id, Arc::clone(&cancel)));
    let port = server.port;
    let n_ctx = server.n_ctx;
    let thread_emitter = emitter.clone();
    let thread_slot = Arc::clone(slot);

    let spawned = thread::Builder::new()
        .name(format!("llama-gen-{req_id}"))
        .spawn(move || {
            let end = request_completion(
                req_id,
                port,
                &prompt,
                messages.as_deref(),
                tools.as_deref(),
                &sampling,
                n_ctx,
                &thread_emitter,
                &cancel,
            );
            clear_slot(&thread_slot, req_id);
            match end {
                Ok(stats) => thread_emitter.emit(&stats),
                Err((code, message)) => thread_emitter.emit(&WorkerEvent::Error {
                    req_id: Some(req_id),
                    code,
                    message,
                }),
            }
        });
    if let Err(err) = spawned {
        clear_slot(slot, req_id);
        emitter.emit(&WorkerEvent::Error {
            req_id: Some(req_id),
            code: "spawn_failed".into(),
            message: format!("failed to spawn generation thread: {err}"),
        });
    }
}

#[derive(Debug, Deserialize, Default)]
struct Timings {
    #[serde(default)]
    prompt_n: Option<u32>,
    #[serde(default)]
    prompt_ms: Option<f64>,
    #[serde(default)]
    predicted_n: Option<u32>,
    #[serde(default)]
    predicted_ms: Option<f64>,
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
    #[serde(default)]
    timings: Option<Timings>,
    #[serde(default)]
    error: Option<Value>,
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

#[allow(clippy::too_many_arguments)]
fn request_completion(
    req_id: u64,
    port: u16,
    prompt: &str,
    messages: Option<&[ChatMessage]>,
    tools: Option<&[ToolDef]>,
    sampling: &SamplingParams,
    n_ctx: u32,
    emitter: &Emitter,
    cancel: &AtomicBool,
) -> Result<WorkerEvent, (String, String)> {
    let endpoint = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let wire_messages = match messages {
        Some(list) if !list.is_empty() => {
            Value::Array(list.iter().map(wire_message_to_json).collect())
        }
        _ => json!([{ "role": "user", "content": prompt }]),
    };
    let mut body = serde_json::Map::new();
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
    body.insert("n_predict".into(), json!(sampling.max_tokens));
    body.insert("max_tokens".into(), json!(sampling.max_tokens));
    body.insert("temperature".into(), json!(sampling.temperature));
    body.insert("top_p".into(), json!(sampling.top_p));
    body.insert("top_k".into(), json!(sampling.top_k));
    body.insert("min_p".into(), json!(sampling.min_p));
    body.insert("repeat_penalty".into(), json!(sampling.repeat_penalty));
    body.insert("cache_prompt".into(), json!(true));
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
        if effort.eq_ignore_ascii_case("none") {
            body.insert("reasoning_budget".into(), json!(0));
            body.insert(
                "chat_template_kwargs".into(),
                json!({ "enable_thinking": false }),
            );
        }
    }
    let payload = Value::Object(body).to_string();

    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(5)))
        .timeout_recv_response(Some(Duration::from_secs(180)))
        .timeout_per_read(Some(Duration::from_secs(180)))
        .build()
        .into();

    let started = Instant::now();
    let response = agent
        .post(&endpoint)
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream")
        .send(payload)
        .map_err(|err| {
            (
                "request_failed".into(),
                format!("llama-server request failed: {err}"),
            )
        })?;

    let (parts, body) = response.into_parts();
    let status = parts.status.as_u16();
    if !(200..300).contains(&status) {
        let mut buf = Vec::new();
        let _ = body
            .into_reader()
            .take(MAX_ERROR_BODY_BYTES)
            .read_to_end(&mut buf);
        let msg = String::from_utf8_lossy(&buf).trim().to_owned();
        return Err((format!("http_{status}"), msg));
    }

    let mut reader = BufReader::new(body.into_reader());
    let mut line = String::new();
    let mut first_token_at: Option<Instant> = None;
    let mut usage: Option<Usage> = None;
    let mut timings: Option<Timings> = None;
    let mut finish_reason: Option<String> = None;
    let mut chunks = 0u32;
    let mut cancelled = false;
    let mut done = false;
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
                return Err(("stream_read".into(), format!("SSE read error: {err}")));
            }
        }
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }

        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data:") else {
            continue;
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
                return Err((
                    "invalid_stream".into(),
                    format!("invalid SSE chunk ({err}): {preview}"),
                ));
            }
        };
        if let Some(error) = chunk.error {
            return Err(("stream_error".into(), error.to_string()));
        }
        if let Some(u) = chunk.usage {
            usage = Some(u);
        }
        if let Some(t) = chunk.timings {
            timings = Some(t);
        }
        if let Some(choice) = chunk.choices.into_iter().next() {
            if let Some(reason) = choice.finish_reason.filter(|r| !r.is_empty()) {
                finish_reason = Some(reason);
            }
            if let Some(reasoning) = choice
                .delta
                .reasoning_content
                .or(choice.delta.reasoning)
                .filter(|t| !t.is_empty())
            {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                chunks = chunks.saturating_add(1);
                emitter.emit(&WorkerEvent::ReasoningToken {
                    req_id,
                    text: reasoning,
                });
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
            if let Some(text) = choice.delta.content.filter(|t| !t.is_empty()) {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                chunks = chunks.saturating_add(1);
                emitter.emit(&WorkerEvent::Token { req_id, text });
            }
        }
    }

    if !cancelled && !tool_calls_acc.is_empty() {
        for (i, call) in tool_calls_acc.iter_mut().enumerate() {
            if call.id.is_empty() {
                call.id = format!("call_{req_id}_{i}");
            }
        }
        emitter.emit(&WorkerEvent::ToolCalls {
            req_id,
            calls: tool_calls_acc,
        });
    }

    let prompt_tokens = timings
        .as_ref()
        .and_then(|t| t.prompt_n)
        .or_else(|| usage.as_ref().and_then(|u| u.prompt_tokens))
        .unwrap_or(0);
    let eval_tokens = timings
        .as_ref()
        .and_then(|t| t.predicted_n)
        .or_else(|| usage.as_ref().and_then(|u| u.completion_tokens))
        .unwrap_or(chunks);
    let prompt_ms = timings
        .as_ref()
        .and_then(|t| t.prompt_ms)
        .unwrap_or_else(|| {
            first_token_at
                .map(|at| at.saturating_duration_since(started).as_secs_f64() * 1000.0)
                .unwrap_or(started.elapsed().as_secs_f64() * 1000.0)
        });
    let eval_ms = timings
        .as_ref()
        .and_then(|t| t.predicted_ms)
        .unwrap_or_else(|| {
            first_token_at
                .map(|at| at.elapsed().as_secs_f64() * 1000.0)
                .unwrap_or(0.0)
        });
    let stop_reason = if cancelled {
        "cancelled".into()
    } else if let Some(reason) = finish_reason {
        reason
    } else if done {
        "stop".into()
    } else {
        "eof".into()
    };
    let kv_used_tokens = prompt_tokens.saturating_add(eval_tokens).min(n_ctx);

    Ok(WorkerEvent::GenerationStats {
        req_id,
        prompt_tokens,
        prompt_ms,
        eval_tokens,
        eval_ms,
        kv_used_tokens,
        stop_reason,
    })
}

#[cfg(windows)]
fn attach_to_kill_on_close_job(child: &Child) -> Result<std::os::windows::io::OwnedHandle> {
    use std::ffi::c_void;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };
    use windows::core::PCWSTR;

    let raw_job =
        unsafe { CreateJobObjectW(None, PCWSTR::null()) }.context("CreateJobObjectW failed")?;
    let job = unsafe { OwnedHandle::from_raw_handle(raw_job.0) };

    let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    unsafe {
        SetInformationJobObject(
            HANDLE(job.as_raw_handle()),
            JobObjectExtendedLimitInformation,
            &info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION as *const c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    }
    .context("SetInformationJobObject failed")?;

    unsafe { AssignProcessToJobObject(HANDLE(job.as_raw_handle()), HANDLE(child.as_raw_handle())) }
        .context("AssignProcessToJobObject failed")?;
    Ok(job)
}
