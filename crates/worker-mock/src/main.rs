//! Protocol-complete fake LLM worker for developing the NyArness UI without a GPU,
//! weights, or llama.cpp.
//!
//! Environment overrides:
//! - `NYARNESS_MOCK_LOAD_MS`   total simulated load time (default 360)
//! - `NYARNESS_MOCK_PREFILL_MS` simulated prompt prefill time (default 40)
//! - `NYARNESS_MOCK_TOKEN_MS`  delay per streamed token (default 8)

use anyhow::Result;
use core_ipc::{
    ActualPlacement, DeviceMemoryBreakdown, DeviceSpec, SamplingParams, UiCommand, WorkerEvent,
};
use crossbeam_channel::{Sender, unbounded};
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

const TOTAL_LAYERS: u32 = 32;
const MIB: u64 = 1024 * 1024;
const MOCK_MODEL_BYTES: u64 = 4 * 1024 * MIB;
const MOCK_COMPUTE_BYTES: u64 = 256 * MIB;
const KV_BYTES_PER_TOKEN_ALL_LAYERS: u64 = 128 * 1024; // 32 layers * 4 KiB

const RESPONSE_PIECES: &[&str] = &[
    "Mock",
    " response",
    " from",
    " worker-mock:",
    " no",
    " GPU",
    " or",
    " weights",
    " are",
    " involved.",
    " Streaming",
    " tokens",
    " lets",
    " the",
    " chat",
    " UI",
    " be",
    " developed",
    " before",
    " llama.cpp",
    " lands.",
];

#[derive(Debug, Clone, Copy)]
struct MockTiming {
    load_ms: u64,
    prefill_ms: u64,
    token_ms: u64,
}

impl MockTiming {
    fn from_env() -> Self {
        Self {
            load_ms: env_ms("NYARNESS_MOCK_LOAD_MS", 360),
            prefill_ms: env_ms("NYARNESS_MOCK_PREFILL_MS", 40),
            token_ms: env_ms("NYARNESS_MOCK_TOKEN_MS", 8),
        }
    }
}

fn env_ms(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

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
        let result = (|| -> io::Result<()> {
            serde_json::to_writer(&mut *out, event).map_err(io::Error::other)?;
            out.write_all(b"\n")?;
            out.flush()
        })();
        // A closed stdout means the parent is gone; the stdin reader will see EOF too.
        let _ = result;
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

struct LoadedState {
    n_ctx: u32,
}

type GenerationSlot = Arc<Mutex<Option<(u64, Arc<AtomicBool>)>>>;

fn main() -> Result<()> {
    let timing = MockTiming::from_env();
    let emitter = Emitter::new();
    eprintln!(
        "worker-mock {} ready (load={}ms prefill={}ms token={}ms)",
        env!("CARGO_PKG_VERSION"),
        timing.load_ms,
        timing.prefill_ms,
        timing.token_ms
    );

    let (tx, rx) = unbounded::<Incoming>();
    spawn_stdin_reader(tx);

    let slot: GenerationSlot = Arc::new(Mutex::new(None));
    let mut loaded: Option<LoadedState> = None;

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
            UiCommand::Probe => emitter.emit(&WorkerEvent::Capabilities {
                backend: "mock".into(),
                version: env!("CARGO_PKG_VERSION").into(),
                devices: mock_devices(),
                supports_tensor_override: true,
                supports_kv_quant: true,
                supports_tools: false,
            }),
            UiCommand::LoadModel { req_id, cfg } => {
                loaded = Some(handle_load(req_id, &cfg, timing, &emitter));
            }
            UiCommand::UnloadModel { req_id } => {
                cancel_current(&slot);
                loaded = None;
                emitter.emit(&WorkerEvent::Unloaded { req_id });
            }
            UiCommand::Generate {
                req_id,
                prompt,
                messages: _,
                tools: _,
                sampling,
            } => {
                handle_generate(
                    req_id,
                    prompt,
                    sampling,
                    loaded.as_ref(),
                    timing,
                    &emitter,
                    &slot,
                );
            }
            UiCommand::Cancel { req_id } => cancel_request(&slot, req_id),
            UiCommand::Shutdown => break,
        }
    }
    Ok(())
}

fn spawn_stdin_reader(tx: Sender<Incoming>) {
    thread::Builder::new()
        .name("mock-stdin".into())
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
            // EOF closes the channel: the control loop exits and the process ends.
        })
        .expect("spawn worker-mock stdin reader");
}

fn mock_devices() -> Vec<DeviceSpec> {
    vec![
        DeviceSpec {
            id: "CUDA0".into(),
            name: "Mock GPU 0 (8 GiB)".into(),
            vram_total: 8 * 1024 * MIB,
            is_unified: false,
        },
        DeviceSpec {
            id: "CPU".into(),
            name: "Mock CPU".into(),
            vram_total: 0,
            is_unified: false,
        },
    ]
}

fn load_stage(progress: f32) -> &'static str {
    if progress < 0.25 {
        "reading gguf"
    } else if progress < 0.55 {
        "allocating tensors"
    } else if progress < 0.8 {
        "initializing kv cache"
    } else if progress < 1.0 {
        "warming up"
    } else {
        "ready"
    }
}

fn mock_placement(n_gpu_layers: i32, n_ctx: u32) -> (u32, ActualPlacement) {
    let offloaded = n_gpu_layers.clamp(0, TOTAL_LAYERS as i32) as u32;
    let layers = u64::from(TOTAL_LAYERS.max(1));
    let n_ctx = u64::from(n_ctx.max(1));
    let kv_total = n_ctx.saturating_mul(KV_BYTES_PER_TOKEN_ALL_LAYERS);

    let gpu_model = MOCK_MODEL_BYTES * u64::from(offloaded) / layers;
    let gpu_kv = kv_total * u64::from(offloaded) / layers;
    let gpu_compute = if offloaded > 0 { MOCK_COMPUTE_BYTES } else { 0 };

    let mut devices = Vec::new();
    if offloaded > 0 {
        devices.push(DeviceMemoryBreakdown {
            device_id: "CUDA0".into(),
            model_bytes: gpu_model,
            kv_bytes: gpu_kv,
            compute_bytes: gpu_compute,
            other_bytes: 0,
        });
    }
    if offloaded < TOTAL_LAYERS || offloaded == 0 {
        devices.push(DeviceMemoryBreakdown {
            device_id: "CPU".into(),
            model_bytes: MOCK_MODEL_BYTES - gpu_model,
            kv_bytes: kv_total - gpu_kv,
            compute_bytes: 0,
            other_bytes: 0,
        });
    }

    (
        offloaded,
        ActualPlacement {
            offloaded_layers: offloaded,
            total_layers: TOTAL_LAYERS,
            devices,
            exact_from_backend: false,
        },
    )
}

fn handle_load(
    req_id: u64,
    cfg: &core_ipc::LoadConfig,
    timing: MockTiming,
    emitter: &Emitter,
) -> LoadedState {
    let started = Instant::now();
    let steps = 10u32;
    let step_ms = timing.load_ms / u64::from(steps);

    for step in 0..=steps {
        let progress = step as f32 / steps as f32;
        emitter.emit(&WorkerEvent::LoadProgress {
            req_id,
            progress,
            stage: load_stage(progress).into(),
        });
        if step < steps && step_ms > 0 {
            thread::sleep(Duration::from_millis(step_ms));
        }
    }

    let n_ctx = cfg.n_ctx.max(1);
    let (_, placement) = mock_placement(cfg.n_gpu_layers, n_ctx);
    emitter.emit(&WorkerEvent::Loaded {
        req_id,
        placement,
        load_ms: started.elapsed().as_millis() as u64,
    });
    LoadedState { n_ctx }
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

fn handle_generate(
    req_id: u64,
    prompt: String,
    sampling: SamplingParams,
    loaded: Option<&LoadedState>,
    timing: MockTiming,
    emitter: &Emitter,
    slot: &GenerationSlot,
) {
    let Some(loaded) = loaded else {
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
    let n_ctx = loaded.n_ctx;
    let thread_emitter = emitter.clone();
    let thread_slot = Arc::clone(slot);

    let spawned = thread::Builder::new()
        .name(format!("mock-gen-{req_id}"))
        .spawn(move || {
            run_generation(
                req_id,
                prompt,
                sampling,
                n_ctx,
                timing,
                &thread_emitter,
                &thread_slot,
                cancel,
            );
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

fn clear_slot(slot: &GenerationSlot, req_id: u64) {
    let mut guard = lock(slot);
    if guard
        .as_ref()
        .is_some_and(|(active_id, _)| *active_id == req_id)
    {
        *guard = None;
    }
}

fn sleep_cancellable(total_ms: u64, cancel: &AtomicBool) -> bool {
    let mut remaining = total_ms;
    while remaining > 0 {
        if cancel.load(Ordering::Relaxed) {
            return false;
        }
        let chunk = remaining.min(5);
        thread::sleep(Duration::from_millis(chunk));
        remaining -= chunk;
    }
    !cancel.load(Ordering::Relaxed)
}

#[allow(clippy::too_many_arguments)]
fn run_generation(
    req_id: u64,
    prompt: String,
    sampling: SamplingParams,
    n_ctx: u32,
    timing: MockTiming,
    emitter: &Emitter,
    slot: &GenerationSlot,
    cancel: Arc<AtomicBool>,
) {
    let prompt_tokens = prompt.split_whitespace().count().max(1) as u32;

    // Simulated prefill, cancellable in small slices.
    let prefill_started = Instant::now();
    let prefill_ok = sleep_cancellable(timing.prefill_ms, &cancel);
    let prompt_ms = prefill_started.elapsed().as_secs_f64() * 1000.0;
    if !prefill_ok {
        finish_generation(
            req_id,
            slot,
            emitter,
            WorkerEvent::GenerationStats {
                req_id,
                prompt_tokens,
                prompt_ms,
                eval_tokens: 0,
                eval_ms: 0.0,
                kv_used_tokens: prompt_tokens.min(n_ctx),
                stop_reason: "cancelled".into(),
            },
        );
        return;
    }

    let eval_started = Instant::now();
    let mut generated = String::new();
    let mut emitted: u32 = 0;
    let mut stop_reason = "length";

    for index in 0..sampling.max_tokens {
        // Sleep in small slices so Cancel stays responsive even with a large token delay.
        if !sleep_cancellable(timing.token_ms, &cancel) {
            stop_reason = "cancelled";
            break;
        }

        let piece = RESPONSE_PIECES[index as usize % RESPONSE_PIECES.len()];
        generated.push_str(piece);
        emitted = emitted.saturating_add(1);
        emitter.emit(&WorkerEvent::Token {
            req_id,
            text: piece.to_owned(),
        });

        let hit_stop = sampling
            .stop
            .iter()
            .any(|stop| !stop.is_empty() && generated.ends_with(stop));
        if hit_stop {
            stop_reason = "stop";
            break;
        }
    }

    let eval_ms = eval_started.elapsed().as_secs_f64() * 1000.0;
    finish_generation(
        req_id,
        slot,
        emitter,
        WorkerEvent::GenerationStats {
            req_id,
            prompt_tokens,
            prompt_ms,
            eval_tokens: emitted,
            eval_ms,
            kv_used_tokens: prompt_tokens.saturating_add(emitted).min(n_ctx),
            stop_reason: stop_reason.into(),
        },
    );
}

fn finish_generation(req_id: u64, slot: &GenerationSlot, emitter: &Emitter, stats: WorkerEvent) {
    // Clear before emitting stats so a UI that immediately starts the next request
    // does not race with this thread's cleanup.
    clear_slot(slot, req_id);
    emitter.emit(&stats);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_placement_splits_weights_kv_and_compute_consistently() {
        let (offloaded, placement) = mock_placement(16, 4096);
        assert_eq!(offloaded, 16);
        assert_eq!(placement.total_layers, TOTAL_LAYERS);
        assert!(!placement.exact_from_backend);
        assert_eq!(placement.devices.len(), 2);

        let gpu = &placement.devices[0];
        let cpu = &placement.devices[1];
        assert_eq!(gpu.device_id, "CUDA0");
        assert_eq!(cpu.device_id, "CPU");
        assert_eq!(gpu.model_bytes + cpu.model_bytes, MOCK_MODEL_BYTES);
        let kv_total = 4096 * KV_BYTES_PER_TOKEN_ALL_LAYERS;
        assert_eq!(gpu.kv_bytes + cpu.kv_bytes, kv_total);
        assert_eq!(gpu.compute_bytes, MOCK_COMPUTE_BYTES);
        assert_eq!(cpu.compute_bytes, 0);
        assert_eq!(gpu.model_bytes, MOCK_MODEL_BYTES / 2);
    }

    #[test]
    fn cpu_only_placement_has_no_gpu_entry() {
        let (offloaded, placement) = mock_placement(0, 4096);
        assert_eq!(offloaded, 0);
        assert_eq!(placement.devices.len(), 1);
        assert_eq!(placement.devices[0].device_id, "CPU");
        assert_eq!(placement.devices[0].model_bytes, MOCK_MODEL_BYTES);
        assert_eq!(placement.devices[0].compute_bytes, 0);
    }

    #[test]
    fn all_layers_on_gpu_have_no_zero_cpu_entry() {
        let (offloaded, placement) = mock_placement(999, 2048);
        assert_eq!(offloaded, TOTAL_LAYERS);
        assert_eq!(placement.devices.len(), 1);
        assert_eq!(placement.devices[0].device_id, "CUDA0");
        assert_eq!(placement.devices[0].model_bytes, MOCK_MODEL_BYTES);
    }

    #[test]
    fn load_stages_progress_in_order() {
        assert_eq!(load_stage(0.0), "reading gguf");
        assert_eq!(load_stage(0.5), "allocating tensors");
        assert_eq!(load_stage(0.7), "initializing kv cache");
        assert_eq!(load_stage(0.9), "warming up");
        assert_eq!(load_stage(1.0), "ready");
    }
}
