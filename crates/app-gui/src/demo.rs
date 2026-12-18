//! Non-default demo preset for the Win98 GUI prototype.
//!
//! Everything in this module is compiled **only** with `--features demo`. Normal builds
//! contain no canned chat replies, demo models or scripted telemetry. This module is the
//! single place to delete/replace when real `gguf-inspector`, `hw-telemetry`,
//! `storage-sqlite` and `worker-host` wiring is connected to the panels.

use crate::state::*;
use egui::Context;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Scripted demo response streamed into a pending branch while the `demo` feature is on.
const STREAM_SCRIPT: &[&str] = &[
    "Если ",
    "переключить ",
    "KV-кэш ",
    "в ",
    "Q8_0, ",
    "объём ",
    "на ",
    "8K ",
    "уменьшится ",
    "примерно ",
    "до ",
    "0.53 ",
    "GiB. ",
    "На ",
    "4 ГиБ ",
    "VRAM ",
    "это ",
    "освободит ",
    "место ",
    "ещё ",
    "под ",
    "2–3 ",
    "слоя ",
    "attention.",
];

const PREFILL_MS: u64 = 240;
const TOKEN_INTERVAL_MS: u64 = 75;
const LOAD_STEP_MS: u64 = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemoPhase {
    Idle,
    Prefill,
    Decode,
}

/// Runtime bookkeeping for the scripted demo phase. Not present in normal builds.
#[derive(Debug)]
pub struct DemoRuntime {
    phase: DemoPhase,
    phase_started: Instant,
    stream_cursor: usize,
    stream_chunks: u32,
    target_msg: Option<usize>,
}

impl DemoRuntime {
    fn new() -> Self {
        Self {
            phase: DemoPhase::Idle,
            phase_started: Instant::now(),
            stream_cursor: 0,
            stream_chunks: 0,
            target_msg: None,
        }
    }
}

impl AppState {
    /// Builds the Win98 demo workspace. Only available with the `demo` Cargo feature.
    pub fn demo() -> Self {
        let mut state = AppState::empty();
        state.backends = vec![
            "llama.cpp".into(),
            "prismllm".into(),
            "ik_llama.cpp".into(),
            "OpenAI-compat".into(),
        ];
        state.models = vec![
            ModelSpec {
                name: "Qwen2.5-3B-Q4_K_M.gguf".into(),
                layers: 32,
                weights_gib: 2.0,
                kv_heads: 4,
                head_dim: 128,
                is_moe: false,
                moe_exps_frac: 0.0,
                path: None,
                gguf: None,
            },
            ModelSpec {
                name: "Llama-3.1-8B-Q4_K_M.gguf".into(),
                layers: 32,
                weights_gib: 4.9,
                kv_heads: 8,
                head_dim: 128,
                is_moe: false,
                moe_exps_frac: 0.0,
                path: None,
                gguf: None,
            },
            ModelSpec {
                name: "Qwen2.5-14B-Q4_K_M.gguf".into(),
                layers: 40,
                weights_gib: 9.0,
                kv_heads: 8,
                head_dim: 128,
                is_moe: false,
                moe_exps_frac: 0.0,
                path: None,
                gguf: None,
            },
            ModelSpec {
                name: "Qwen3-MoE-30B-A3B-Q4.gguf".into(),
                layers: 48,
                weights_gib: 18.6,
                kv_heads: 4,
                head_dim: 128,
                is_moe: true,
                moe_exps_frac: 0.72,
                path: None,
                gguf: None,
            },
        ];
        state.model_idx = 1;
        state.vram_cap_gib = 4.0;
        state.ram_cap_gib = 16.0;
        state.gpu_layers = 14;
        state.n_ctx = 8192;
        state.kv_quant = KvQuant::F16;
        state.mem_mode = MemViewMode::Diff;
        state.show_logs = false;

        state.chats = demo_chats();
        state.active_chat = Some(0);
        state.next_chat_id = 3;

        state.telemetry = demo_telemetry();
        state.logs = vec![
            "[DEMO] scripted UI preset; no real backend or weights are attached".into(),
            "[IPC] -> {\"type\":\"probe\"}".into(),
            "[IPC] <- {\"type\":\"capabilities\",\"backend\":\"mock\",\"devices\":[\"CUDA0\",\"CPU\"]}".into(),
            "[GGUF] header parsed (demo): 32 blocks, kv_heads=8, head_dim=128".into(),
        ];
        state.demo = Some(DemoRuntime::new());
        state
    }
}

fn demo_chats() -> Vec<ChatThread> {
    let mut kv_reply = ChatMessage::assistant(
        "В `Llama-8B` (32 слоя, 8 KV-голов, `head_dim = 128`) формула на один слой для F16 простая:\n\
         `2 * n_ctx * n_kv_heads * head_dim * 2 байта`.\n\
         На 8K это **1.00 GiB** только под KV-кэш, причём он делится между GPU и CPU пропорционально `n_gpu_layers`. Переключение в `Q8_0` почти вдвое ужимает жёлтый сегмент без заметной деградации.",
        13.8,
        128.0,
        94,
    );
    kv_reply.branches.push(
        "Ветка 2/2: при `Q4_0` KV-кэш занимает около **0.50 GiB** на 8K, но качество на длинном контексте стоит проверить на своих задачах. Для 4 ГиБ VRAM обычно разумен компромисс `Q8_0`.".into(),
    );

    let mut first = ChatThread::new(0, "Квантование KV-кэша", "19:14");
    first.messages = vec![
        ChatMessage::user("Почему на 8K контексте KV-кэш в F16 отъедает так много VRAM?"),
        kv_reply,
        ChatMessage::user("Понял, а как проверить сколько реально съел compute-буфер?"),
        ChatMessage::assistant(
            "Переключи правую панель в режим `Сверка`: там рядом показан предрасчёт по заголовку GGUF и реальный лог `llama_log_set` + дельта NVML. В `memory_calibrations` сохраняется фактический `Δcompute`.",
            14.1,
            132.0,
            41,
        ),
    ];

    let mut second = ChatThread::new(1, "Тест парсера GGUF", "18:02");
    second.messages = vec![
        ChatMessage::user("Что уже умеет `gguf-inspector`?"),
        ChatMessage::assistant(
            "Читает заголовок v2/v3, метаданные и таблицу тензоров без весов, считает размеры слоёв и KV-кэша. Незнакомый `ggml_type` не ломает парсер: размеры берутся из разницы смещений.",
            15.2,
            140.0,
            52,
        ),
    ];

    let mut third = ChatThread::new(2, "MoE и -от на малой карте", "вчера");
    third.messages = vec![
        ChatMessage::user("Как вынести экспертов MoE на CPU?"),
        ChatMessage::assistant(
            "Правый клик по строке `blk.i` в стеке слоёв добавляет правило `-ot \"blk.i.ffn_.*_exps\"=CPU`. Attention и KV-кэш остаются на GPU, а плотные слои и роутер можно держать на видеокарте.",
            12.9,
            121.0,
            63,
        ),
    ];

    vec![first, second, third]
}

fn demo_telemetry() -> TelemetryData {
    TelemetryData {
        gpu_label: "CUDA0".into(),
        gpu_util_pct: 10.0,
        temp_c: 45.0,
        power_w: 15.0,
        cpu_util_pct: 5.0,
        gen_tps: 0.0,
        prefill_tps: 0.0,
        gen_history: VecDeque::from(vec![
            0.0, 0.0, 0.0, 1.2, 5.0, 8.5, 11.0, 12.2, 12.6, 12.4, 12.8, 13.0, 12.7, 9.0, 4.0, 0.0,
            0.0, 0.0, 0.0, 2.0, 7.0, 10.5, 12.0, 13.2, 13.8, 14.1, 13.9, 13.5, 13.0, 10.0, 5.5,
            1.0, 0.0, 0.0, 0.0, 0.0,
        ]),
        prefill_history: VecDeque::from(vec![
            0.0, 0.0, 0.0, 0.0, 2.0, 8.0, 14.0, 16.5, 17.0, 15.0, 9.0, 3.0, 0.0, 0.0, 0.0, 0.0,
            1.5, 7.0, 13.0, 15.5, 16.0, 13.0, 8.0, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ]),
        calibrations: vec![
            CalibrationEntry {
                model: "Llama-8B".into(),
                ctx: 8192,
                ngl: 14,
                delta_compute_mib: 112,
            },
            CalibrationEntry {
                model: "Qwen2.5-14B".into(),
                ctx: 16384,
                ngl: 20,
                delta_compute_mib: 186,
            },
            CalibrationEntry {
                model: "Qwen3-MoE-30B".into(),
                ctx: 8192,
                ngl: 12,
                delta_compute_mib: 241,
            },
        ],
        last_prefill_tps: 128.0,
        has_live_hw: false,
        has_live_gpu: false,
        gpu_is_unified: false,
        ram_total_gib: 0.0,
        ram_used_gib: 0.0,
        ram_available_gib: 0.0,
        worker_rss_gib: None,
        vram_total_gib: None,
        vram_used_gib: None,
        vram_worker_gib: None,
        shared_total_gib: None,
        shared_used_gib: None,
        gpu_util_opt: None,
        temp_c_opt: None,
        power_w_opt: None,
    }
}

fn reset_idle_readings(telemetry: &mut TelemetryData) {
    telemetry.gpu_util_pct = 10.0;
    telemetry.temp_c = 45.0;
    telemetry.power_w = 15.0;
    telemetry.cpu_util_pct = 5.0;
}

/// Enters the simulated prompt-prefill phase for the target assistant message.
pub fn begin_prefill(state: &mut AppState, target_msg: usize) -> bool {
    let prompt_tokens = state.kv_used_tokens().max(1) as f32;
    let prefill_tps = (prompt_tokens * 0.75).clamp(96.0, 180.0);

    let Some(runtime) = state.demo.as_mut() else {
        return false;
    };
    runtime.phase = DemoPhase::Prefill;
    runtime.phase_started = Instant::now();
    runtime.stream_cursor = 0;
    runtime.stream_chunks = 0;
    runtime.target_msg = Some(target_msg);

    state.generating = true;
    state.current_tps = 0.0;
    state.last_tick = Instant::now();
    state.telemetry.last_prefill_tps = prefill_tps;
    state.telemetry.prefill_tps = prefill_tps;
    state.telemetry.gen_tps = 0.0;
    state.telemetry.push_prefill(prefill_tps);
    state.telemetry.gpu_util_pct = 72.0;
    state.telemetry.temp_c = 51.0;
    state.telemetry.power_w = 33.0;
    state.telemetry.cpu_util_pct = 13.0;
    true
}

/// Advances demo-only loading, prefill and token streaming phases.
pub fn tick(state: &mut AppState, ctx: &Context) {
    // Simulated LoadModel progress.
    if let Some(progress) = state.loading_progress {
        if state.last_tick.elapsed() >= Duration::from_millis(LOAD_STEP_MS) {
            state.last_tick = Instant::now();
            let next = progress + 0.08;
            state.telemetry.gpu_util_pct = 18.0 + next * 25.0;
            state.telemetry.power_w = 14.0 + next * 10.0;
            state.telemetry.temp_c = 45.0 + next * 5.0;
            state.telemetry.cpu_util_pct = 10.0 + next * 8.0;
            if next >= 1.0 {
                state.loading_progress = None;
                state.model_loaded = true;
                reset_idle_readings(&mut state.telemetry);
                let est = state.estimate();
                state.push_log(format!(
                    "[IPC] <- loaded: vram={:.2}G, ram={:.2}G",
                    est.vram_total(),
                    est.ram_total()
                ));
            } else {
                state.loading_progress = Some(next);
            }
        }
        ctx.request_repaint_after(Duration::from_millis(LOAD_STEP_MS));
        return;
    }

    let Some(runtime) = state.demo.as_ref() else {
        return;
    };
    let phase = runtime.phase;
    let phase_elapsed = runtime.phase_started.elapsed();

    match phase {
        DemoPhase::Idle => {}
        DemoPhase::Prefill => {
            if phase_elapsed >= Duration::from_millis(PREFILL_MS) {
                if let Some(runtime) = state.demo.as_mut() {
                    runtime.phase = DemoPhase::Decode;
                    runtime.phase_started = Instant::now();
                }
                state.telemetry.prefill_tps = 0.0;
                state.telemetry.push_prefill(0.0);
                state.last_tick = Instant::now();
            }
            ctx.request_repaint_after(Duration::from_millis(24));
        }
        DemoPhase::Decode => {
            if state.last_tick.elapsed() >= Duration::from_millis(TOKEN_INTERVAL_MS) {
                state.last_tick = Instant::now();
                step_decode(state);
            }
            ctx.request_repaint_after(Duration::from_millis(TOKEN_INTERVAL_MS));
        }
    }
}

fn step_decode(state: &mut AppState) {
    let Some(runtime) = state.demo.as_ref() else {
        return;
    };
    let cursor = runtime.stream_cursor;
    let chunks = runtime.stream_chunks;
    let target = runtime.target_msg;
    let Some(piece) = STREAM_SCRIPT.get(cursor).copied() else {
        finish_decode(state);
        return;
    };

    let next_cursor = cursor + 1;
    let next_chunks = chunks + 1;
    let tps = 12.0 + ((next_cursor * 37) % 10) as f32 * 0.45;

    if let Some(runtime) = state.demo.as_mut() {
        runtime.stream_cursor = next_cursor;
        runtime.stream_chunks = next_chunks;
    }

    let prefill_tps = state.telemetry.last_prefill_tps;
    if let Some(target) = target
        && let Some(chat) = state.active_chat_mut()
    {
        if let Some(message) = chat.messages.get_mut(target) {
            if let Some(branch) = message.branches.get_mut(message.active_branch) {
                branch.push_str(piece);
            }
            message.tps = tps;
            message.prefill_tps = prefill_tps;
            message.tokens = next_chunks;
        }
        chat.updated_label = "сейчас".into();
    }

    state.current_tps = tps;
    state.telemetry.gen_tps = tps;
    state.telemetry.push_gen(tps);
    state.telemetry.gpu_util_pct = 82.0 + (next_cursor % 6) as f32;
    state.telemetry.temp_c = 55.0 + (next_cursor % 4) as f32 * 0.5;
    state.telemetry.power_w = 37.0 + (next_cursor % 5) as f32 * 0.4;
    state.telemetry.cpu_util_pct = 11.0 + (next_cursor % 4) as f32;

    if next_cursor >= STREAM_SCRIPT.len() {
        finish_decode(state);
    }
}

fn finish_decode(state: &mut AppState) {
    let Some(runtime) = state.demo.as_mut() else {
        return;
    };
    let target = runtime.target_msg.take();
    let chunks = runtime.stream_chunks;
    runtime.phase = DemoPhase::Idle;

    let tps = state.current_tps;
    let prefill_tps = state.telemetry.last_prefill_tps;
    state.telemetry.gen_tps = 0.0;
    state.telemetry.prefill_tps = 0.0;
    state.telemetry.push_gen(0.0);
    state.generating = false;

    if let Some(target) = target
        && let Some(chat) = state.active_chat_mut()
        && let Some(message) = chat.messages.get_mut(target)
    {
        message.tps = tps;
        message.prefill_tps = prefill_tps;
        message.tokens = chunks;
    }

    reset_idle_readings(&mut state.telemetry);
    state.push_log("[IPC] <- generation_stats: ok");
}

/// Cancels the demo prefill/decode phase and closes the active generation counters.
pub fn on_cancel(state: &mut AppState) {
    let (phase, target, chunks) = {
        let Some(runtime) = state.demo.as_mut() else {
            return;
        };
        let phase = runtime.phase;
        if phase == DemoPhase::Idle {
            return;
        }
        let target = runtime.target_msg.take();
        let chunks = runtime.stream_chunks;
        runtime.phase = DemoPhase::Idle;
        (phase, target, chunks)
    };

    let prefill_tps = state.telemetry.last_prefill_tps;
    state.telemetry.gen_tps = 0.0;
    state.telemetry.prefill_tps = 0.0;
    match phase {
        DemoPhase::Prefill => {
            state.telemetry.push_prefill(0.0);
        }
        DemoPhase::Decode => {
            state.telemetry.push_gen(0.0);
        }
        DemoPhase::Idle => {}
    }

    if let Some(target) = target
        && let Some(chat) = state.active_chat_mut()
        && let Some(message) = chat.messages.get_mut(target)
    {
        message.tps = 0.0;
        message.prefill_tps = prefill_tps;
        message.tokens = chunks;
    }

    reset_idle_readings(&mut state.telemetry);
    state.push_log("[IPC] <- generation_stats: cancelled");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_state_is_populated_only_on_request() {
        let state = AppState::demo();
        assert_eq!(state.chats.len(), 3);
        assert_eq!(state.models.len(), 4);
        assert_eq!(state.kv_quant, KvQuant::F16);
        assert_eq!(state.mem_mode, MemViewMode::Diff);
        assert!(state.current_model().is_some());
        assert!(state.demo.is_some());
        // Initial JSON estimate for Llama-8B, 14 layers, 8K F16: 14/32 of 1.00 GiB KV.
        let plan = state.estimate_for(MemViewMode::Plan);
        assert!((plan.kv_per_layer_gib * 32.0 - 1.0).abs() < 0.01);
        let fact = state.estimate_for(MemViewMode::Fact);
        assert!(fact.vram_compute > plan.vram_compute);
        assert_eq!(fact.vram_weights, plan.vram_weights);
    }

    #[test]
    fn kv_quant_and_context_scale_cache_size() {
        let mut state = AppState::demo();
        state.kv_quant = KvQuant::F16;
        let f16 = state.estimate().kv_per_layer_gib;
        state.kv_quant = KvQuant::Q8_0;
        let q8 = state.estimate().kv_per_layer_gib;
        state.kv_quant = KvQuant::Q4_0;
        let q4 = state.estimate().kv_per_layer_gib;
        assert!(f16 > q8 && q8 > q4 && q4 > 0.0);

        state.kv_quant = KvQuant::F16;
        state.n_ctx = 16384;
        let doubled = state.estimate().kv_per_layer_gib;
        state.n_ctx = 8192;
        let single = state.estimate().kv_per_layer_gib;
        assert!((doubled - single * 2.0).abs() < 1e-5);
    }

    #[test]
    fn moe_expert_offload_moves_only_expert_weights_to_cpu() {
        let mut state = AppState::demo();
        state.model_idx = 3; // Qwen3-MoE-30B-A3B
        state.gpu_layers = 48;
        let before = state.estimate_for(MemViewMode::Plan);
        assert_eq!(before.ram_weights, 0.0);
        assert_eq!(before.ram_compute, 0.0);
        assert!(before.vram_kv > 0.0);

        state.moe_cpu_layers.insert(0);
        let after = state.estimate_for(MemViewMode::Plan);
        let model = state.current_model().expect("demo model");
        let expected_delta = model.weights_gib / model.layers as f32 * model.moe_exps_frac;

        assert!((before.vram_weights - after.vram_weights - expected_delta).abs() < 1e-4);
        assert!((after.ram_weights - expected_delta).abs() < 1e-4);
        assert!((after.vram_kv - before.vram_kv).abs() < 1e-6);
        assert_eq!(after.ram_kv, 0.0);
        assert!(after.ram_compute > 0.0);
    }

    #[test]
    fn send_regenerate_branch_and_cancel_flow_tracks_messages() {
        let mut state = AppState::demo();
        let chat_id = state.active_chat.expect("active chat");
        let before = state.active_chat().expect("active chat").messages.len();
        state.draft = "Новый вопрос".into();
        state.send_draft();
        assert!(state.generating);
        assert_eq!(state.active_chat().unwrap().messages.len(), before + 2);
        assert!(state.telemetry.prefill_tps > 0.0);

        // Cancelling during prefill closes the phase and logs cancelled stats.
        state.cancel_generation();
        assert!(!state.generating);
        assert_eq!(state.telemetry.prefill_tps, 0.0);
        let runtime = state.demo.as_ref().expect("demo runtime");
        assert_eq!(runtime.phase, DemoPhase::Idle);

        // Regeneration appends a branch to the assistant message and selects it.
        let assistant_idx = state
            .active_chat()
            .unwrap()
            .messages
            .iter()
            .rposition(|m| !m.is_user)
            .expect("assistant message");
        let old_branches = state.active_chat().unwrap().messages[assistant_idx]
            .branches
            .len();
        state.regenerate_message(assistant_idx);
        let message = &state.active_chat().unwrap().messages[assistant_idx];
        assert_eq!(message.branches.len(), old_branches + 1);
        assert_eq!(message.active_branch, old_branches);
        assert!(state.generating);
        state.cancel_generation();
        assert_eq!(state.active_chat, Some(chat_id));
    }

    #[test]
    fn finish_decode_sets_stats_and_resets_live_telemetry() {
        let mut state = AppState::demo();
        state.draft = "Проверка".into();
        state.send_draft();
        state.demo.as_mut().unwrap().phase = DemoPhase::Decode;
        for _ in 0..64 {
            // step_decode consumes one script token per call.
            if state.generating {
                step_decode(&mut state);
            }
        }
        assert!(!state.generating);
        assert_eq!(state.telemetry.gen_tps, 0.0);
        assert!(state.current_tps > 12.0); // last generated rate kept for toolbar
        let message = state.active_chat().unwrap().messages.last().unwrap();
        assert_eq!(message.tokens, STREAM_SCRIPT.len() as u32);
        assert!(message.active_text().contains("0.53"));
        let runtime = state.demo.as_ref().unwrap();
        assert_eq!(runtime.phase, DemoPhase::Idle);
    }
}
