//! Shared GUI state and pure memory-estimate logic for the Win98 NYArness client.
//!
//! This module contains no demo/model reply text. The mock UI preset lives behind the
//! non-default `demo` Cargo feature (`crate::demo`) and is not compiled into normal builds.

use std::collections::{HashSet, VecDeque};
use std::time::Instant;

/// Number of points kept in the gen/prefill throughput sparklines.
#[allow(dead_code)]
pub const HISTORY_LEN: usize = 48;

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub name: String,
    pub layers: usize,
    pub weights_gib: f32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub is_moe: bool,
    pub moe_exps_frac: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidebarTab {
    Chats,
    Models,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemViewMode {
    Plan,
    Fact,
    Diff,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvQuant {
    F16,
    Q8_0,
    Q4_0,
}

impl KvQuant {
    pub fn label(self) -> &'static str {
        match self {
            Self::F16 => "F16",
            Self::Q8_0 => "Q8_0",
            Self::Q4_0 => "Q4_0",
        }
    }

    /// Bytes per KV element for the estimate (block overhead included).
    pub fn bytes_per_elem(self) -> f32 {
        match self {
            Self::F16 => 2.0,
            Self::Q8_0 => 1.0625,
            Self::Q4_0 => 0.5625,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub is_user: bool,
    pub branches: Vec<String>,
    pub active_branch: usize,
    pub tps: f32,
    pub prefill_tps: f32,
    pub tokens: u32,
}

impl ChatMessage {
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            is_user: true,
            branches: vec![text.into()],
            active_branch: 0,
            tps: 0.0,
            prefill_tps: 0.0,
            tokens: 0,
        }
    }

    pub fn assistant(text: impl Into<String>, tps: f32, prefill_tps: f32, tokens: u32) -> Self {
        Self {
            is_user: false,
            branches: vec![text.into()],
            active_branch: 0,
            tps,
            prefill_tps,
            tokens,
        }
    }

    /// Assistant branch that is about to receive streamed tokens.
    pub fn assistant_pending() -> Self {
        Self::assistant(String::new(), 0.0, 0.0, 0)
    }

    pub fn active_text(&self) -> &str {
        self.branches
            .get(self.active_branch)
            .map(String::as_str)
            .unwrap_or("")
    }
}

#[derive(Debug, Clone)]
pub struct ChatThread {
    pub id: usize,
    pub title: String,
    pub updated_label: String,
    pub messages: Vec<ChatMessage>,
}

impl ChatThread {
    pub fn new(id: usize, title: impl Into<String>, updated_label: impl Into<String>) -> Self {
        Self {
            id,
            title: title.into(),
            updated_label: updated_label.into(),
            messages: Vec::new(),
        }
    }

    pub fn subtitle(&self) -> String {
        format!("{}  {} сообщ.", self.updated_label, self.messages.len())
    }
}

#[derive(Debug, Clone)]
pub struct CalibrationEntry {
    pub model: String,
    pub ctx: u32,
    pub ngl: usize,
    pub delta_compute_mib: i32,
}

#[derive(Debug, Clone)]
pub struct TelemetryData {
    pub gpu_label: String,
    pub gpu_util_pct: f32,
    pub temp_c: f32,
    pub power_w: f32,
    pub cpu_util_pct: f32,
    /// Live generation throughput; zero when decoding is idle.
    pub gen_tps: f32,
    /// Live prompt-processing throughput; zero outside the prefill phase.
    pub prefill_tps: f32,
    pub gen_history: VecDeque<f32>,
    pub prefill_history: VecDeque<f32>,
    pub calibrations: Vec<CalibrationEntry>,
    /// Last measured prefill rate, kept for assistant message stats after decoding.
    #[allow(dead_code)]
    pub last_prefill_tps: f32,
}

impl Default for TelemetryData {
    fn default() -> Self {
        Self {
            gpu_label: "GPU0".into(),
            gpu_util_pct: 0.0,
            temp_c: 0.0,
            power_w: 0.0,
            cpu_util_pct: 0.0,
            gen_tps: 0.0,
            prefill_tps: 0.0,
            gen_history: VecDeque::new(),
            prefill_history: VecDeque::new(),
            calibrations: Vec::new(),
            last_prefill_tps: 0.0,
        }
    }
}

#[allow(dead_code)]
impl TelemetryData {
    pub fn push_gen(&mut self, value: f32) {
        push_history(&mut self.gen_history, value);
    }

    pub fn push_prefill(&mut self, value: f32) {
        push_history(&mut self.prefill_history, value);
    }
}

#[allow(dead_code)]
fn push_history(history: &mut VecDeque<f32>, value: f32) {
    history.push_back(value);
    while history.len() > HISTORY_LEN {
        history.pop_front();
    }
}

#[derive(Debug, Clone)]
pub struct MemoryEstimate {
    pub vram_weights: f32,
    pub vram_kv: f32,
    pub vram_compute: f32,
    pub vram_other: f32,
    pub ram_weights: f32,
    pub ram_kv: f32,
    pub ram_compute: f32,
    pub ram_other: f32,
    pub layer_weights_gib: Vec<f32>,
    pub kv_per_layer_gib: f32,
}

impl MemoryEstimate {
    pub fn zero() -> Self {
        Self {
            vram_weights: 0.0,
            vram_kv: 0.0,
            vram_compute: 0.0,
            vram_other: 0.0,
            ram_weights: 0.0,
            ram_kv: 0.0,
            ram_compute: 0.0,
            ram_other: 0.0,
            layer_weights_gib: Vec::new(),
            kv_per_layer_gib: 0.0,
        }
    }

    pub fn vram_total(&self) -> f32 {
        self.vram_weights + self.vram_kv + self.vram_compute + self.vram_other
    }

    pub fn ram_total(&self) -> f32 {
        self.ram_weights + self.ram_kv + self.ram_compute + self.ram_other
    }
}

pub struct AppState {
    pub backends: Vec<String>,
    pub backend_idx: usize,
    pub models: Vec<ModelSpec>,
    pub model_idx: usize,

    pub vram_cap_gib: f32,
    pub ram_cap_gib: f32,

    pub gpu_layers: usize,
    pub n_ctx: u32,
    pub kv_quant: KvQuant,
    pub moe_cpu_layers: HashSet<usize>,
    pub mem_mode: MemViewMode,
    pub sampling_preset: usize,

    pub model_loaded: bool,
    pub loading_progress: Option<f32>,

    pub show_left: bool,
    pub show_logs: bool,
    pub sidebar_tab: SidebarTab,
    pub chat_search: String,

    pub chats: Vec<ChatThread>,
    pub active_chat: Option<usize>,
    pub next_chat_id: usize,
    pub draft: String,

    pub generating: bool,
    pub current_tps: f32,
    pub last_tick: Instant,
    pub telemetry: TelemetryData,
    pub logs: Vec<String>,

    /// Present only in builds compiled with the non-default `demo` feature.
    #[cfg(feature = "demo")]
    pub demo: Option<crate::demo::DemoRuntime>,
}

impl AppState {
    /// Clean state without any canned demo content. Used by normal builds.
    pub fn empty() -> Self {
        Self {
            backends: Vec::new(),
            backend_idx: 0,
            models: Vec::new(),
            model_idx: 0,
            vram_cap_gib: 4.0,
            ram_cap_gib: 16.0,
            gpu_layers: 0,
            n_ctx: 8192,
            kv_quant: KvQuant::F16,
            moe_cpu_layers: HashSet::new(),
            mem_mode: MemViewMode::Plan,
            sampling_preset: 0,
            model_loaded: false,
            loading_progress: None,
            show_left: true,
            show_logs: false,
            sidebar_tab: SidebarTab::Chats,
            chat_search: String::new(),
            chats: Vec::new(),
            active_chat: None,
            next_chat_id: 0,
            draft: String::new(),
            generating: false,
            current_tps: 0.0,
            last_tick: Instant::now(),
            telemetry: TelemetryData::default(),
            logs: Vec::new(),
            #[cfg(feature = "demo")]
            demo: None,
        }
    }

    pub fn current_model(&self) -> Option<&ModelSpec> {
        self.models.get(self.model_idx)
    }

    pub fn current_backend(&self) -> Option<&str> {
        self.backends.get(self.backend_idx).map(String::as_str)
    }

    pub fn active_chat(&self) -> Option<&ChatThread> {
        let id = self.active_chat?;
        self.chats.iter().find(|chat| chat.id == id)
    }

    pub fn active_chat_mut(&mut self) -> Option<&mut ChatThread> {
        let id = self.active_chat?;
        self.chats.iter_mut().find(|chat| chat.id == id)
    }

    /// Estimated KV-cache tokens occupied by the active chat branch.
    pub fn kv_used_tokens(&self) -> u32 {
        let Some(chat) = self.active_chat() else {
            return 0;
        };
        let estimated: usize = chat
            .messages
            .iter()
            .map(|message| message.active_text().chars().count() / 4 + 1)
            .sum();
        (estimated.min(u32::MAX as usize) as u32).min(self.n_ctx.max(1))
    }

    /// Mock memory model. Layer weights are spread evenly; MoE expert tensors can be
    /// moved to CPU per layer while attention and KV stay on the GPU; compute and
    /// "other" buffers differ between Plan and Fact/Diff modes.
    pub fn estimate_for(&self, mode: MemViewMode) -> MemoryEstimate {
        let Some(model) = self.current_model() else {
            return MemoryEstimate::zero();
        };
        if model.layers == 0 {
            return MemoryEstimate::zero();
        }

        let layers = model.layers;
        let per_layer_w = model.weights_gib / layers as f32;
        let kv_per_layer_gib = (2.0
            * model.kv_heads as f32
            * model.head_dim as f32
            * self.kv_quant.bytes_per_elem()
            * self.n_ctx as f32)
            / (1024.0_f32.powi(3));
        let gpu_layers = self.gpu_layers.min(layers);

        let mut vram_w = 0.0;
        let mut ram_w = 0.0;
        let mut vram_kv = 0.0;
        let mut ram_kv = 0.0;
        let mut layer_weights_gib = Vec::with_capacity(layers);

        for layer in 0..layers {
            layer_weights_gib.push(per_layer_w);
            if layer < gpu_layers {
                if model.is_moe && self.moe_cpu_layers.contains(&layer) {
                    let cpu_part = per_layer_w * model.moe_exps_frac;
                    vram_w += per_layer_w - cpu_part;
                    ram_w += cpu_part;
                } else {
                    vram_w += per_layer_w;
                }
                vram_kv += kv_per_layer_gib;
            } else {
                ram_w += per_layer_w;
                ram_kv += kv_per_layer_gib;
            }
        }

        let fact_jitter = match mode {
            MemViewMode::Plan => 1.0,
            MemViewMode::Fact | MemViewMode::Diff => 1.08,
        };
        // CPU compute is needed for offloaded layers or when MoE experts of a GPU layer
        // were explicitly sent to CPU via -ot.
        let cpu_work =
            gpu_layers < layers || self.moe_cpu_layers.iter().any(|&layer| layer < gpu_layers);
        let vram_compute = if gpu_layers > 0 {
            (0.32 + self.n_ctx as f32 / 32768.0 * 0.42) * fact_jitter
        } else {
            0.0
        };
        let ram_compute = if cpu_work {
            (0.24 + self.n_ctx as f32 / 32768.0 * 0.25) * fact_jitter
        } else {
            0.0
        };

        MemoryEstimate {
            vram_weights: vram_w,
            vram_kv,
            vram_compute,
            vram_other: 0.35,
            ram_weights: ram_w,
            ram_kv,
            ram_compute,
            ram_other: 2.1,
            layer_weights_gib,
            kv_per_layer_gib,
        }
    }

    pub fn estimate(&self) -> MemoryEstimate {
        self.estimate_for(self.mem_mode)
    }

    pub fn push_log(&mut self, line: impl Into<String>) {
        self.logs.push(line.into());
        if self.logs.len() > 200 {
            self.logs.remove(0);
        }
    }

    /// Creates an empty chat and makes it active.
    pub fn new_chat(&mut self) {
        if self.generating {
            self.cancel_generation();
        }
        let id = self.next_chat_id;
        self.next_chat_id += 1;
        self.chats
            .insert(0, ChatThread::new(id, "Новый чат", "сейчас"));
        self.active_chat = Some(id);
        self.sidebar_tab = SidebarTab::Chats;
        self.draft.clear();
        self.push_log("[UI] new chat");
    }

    pub fn select_chat(&mut self, id: usize) {
        if self.active_chat == Some(id) || !self.chats.iter().any(|chat| chat.id == id) {
            return;
        }
        if self.generating {
            self.cancel_generation();
        }
        self.active_chat = Some(id);
    }

    pub fn send_draft(&mut self) {
        if self.generating
            || self.loading_progress.is_some()
            || self.current_model().is_none()
            || self.draft.trim().is_empty()
        {
            return;
        }
        if self.active_chat.is_none() {
            self.new_chat();
        }

        let text = std::mem::take(&mut self.draft).trim().to_owned();
        let Some(chat) = self.active_chat_mut() else {
            return;
        };
        chat.messages.push(ChatMessage::user(text));
        chat.messages.push(ChatMessage::assistant_pending());
        let target = chat.messages.len() - 1;
        chat.updated_label = "сейчас".into();

        self.generating = true;
        self.current_tps = 0.0;
        self.telemetry.gen_tps = 0.0;
        self.telemetry.prefill_tps = 0.0;
        self.push_log("[IPC] -> {\"type\":\"generate\"}");
        if !self.begin_simulation(target) {
            self.generating = false;
        }
    }

    pub fn regenerate_message(&mut self, index: usize) {
        if self.generating || self.loading_progress.is_some() || self.current_model().is_none() {
            return;
        }
        let Some(chat) = self.active_chat_mut() else {
            return;
        };
        let Some(message) = chat.messages.get_mut(index) else {
            return;
        };
        if message.is_user {
            return;
        }
        message.branches.push(String::new());
        message.active_branch = message.branches.len() - 1;
        message.tps = 0.0;
        message.prefill_tps = 0.0;
        message.tokens = 0;
        let branch_no = message.branches.len();
        chat.updated_label = "сейчас".into();

        self.generating = true;
        self.current_tps = 0.0;
        self.telemetry.gen_tps = 0.0;
        self.telemetry.prefill_tps = 0.0;
        self.push_log(format!(
            "[SQLite] branch created for msg #{index} -> v{branch_no}"
        ));
        if !self.begin_simulation(index) {
            self.generating = false;
        }
    }

    pub fn cancel_generation(&mut self) {
        if !self.generating {
            return;
        }
        self.generating = false;
        self.current_tps = 0.0;
        self.telemetry.gen_tps = 0.0;
        self.telemetry.prefill_tps = 0.0;
        self.cancel_simulation();
    }

    #[cfg(feature = "demo")]
    fn begin_simulation(&mut self, target_message: usize) -> bool {
        crate::demo::begin_prefill(self, target_message)
    }

    #[cfg(not(feature = "demo"))]
    fn begin_simulation(&mut self, _target_message: usize) -> bool {
        false
    }

    #[cfg(feature = "demo")]
    fn cancel_simulation(&mut self) {
        crate::demo::on_cancel(self);
    }

    #[cfg(not(feature = "demo"))]
    fn cancel_simulation(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_state_has_no_models_chats_or_canned_messages() {
        let state = AppState::empty();
        assert!(state.models.is_empty());
        assert!(state.chats.is_empty());
        assert!(state.backends.is_empty());
        assert!(state.logs.is_empty());
        assert!(!state.model_loaded);
        assert!(!state.generating);
        assert!(state.current_model().is_none());
        assert_eq!(state.estimate().vram_total(), 0.0);
        assert_eq!(state.kv_used_tokens(), 0);
    }

    #[test]
    fn chat_helpers_keep_active_branch_and_subtitle() {
        let mut chat = ChatThread::new(7, "Title", "12:30");
        let mut reply = ChatMessage::assistant("branch one", 10.0, 100.0, 20);
        reply.branches.push("branch two".into());
        reply.active_branch = 1;
        chat.messages.push(ChatMessage::user("hello"));
        chat.messages.push(reply);
        assert_eq!(chat.messages[1].active_text(), "branch two");
        assert_eq!(chat.subtitle(), "12:30  2 сообщ.");

        let pending = ChatMessage::assistant_pending();
        assert_eq!(pending.active_branch, 0);
        assert_eq!(pending.active_text(), "");
    }

    #[test]
    fn history_push_caps_length() {
        let mut data = TelemetryData::default();
        for i in 0..(HISTORY_LEN + 10) {
            data.push_gen(i as f32);
            data.push_prefill(i as f32);
        }
        assert_eq!(data.gen_history.len(), HISTORY_LEN);
        assert_eq!(data.prefill_history.len(), HISTORY_LEN);
        assert_eq!(data.gen_history.front().copied(), Some(10.0));
        assert_eq!(data.gen_history.back().copied(), Some(57.0));
    }
}
