//! Shared GUI state and memory-estimate logic for the Win98 NyArness client.
//!
//! This module contains no demo/model reply text. The mock UI preset lives behind the
//! non-default `demo` Cargo feature (`crate::demo`) and is not compiled into normal builds.

use crate::model_meta::GgufModelData;
use agent_tools::{ApprovalMode, McpTransport, ToolSettings};
use core_ipc::{ActualPlacement, SamplingParams};
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
#[cfg(feature = "demo")]
use std::time::Instant;

/// Number of points kept in the gen/prefill throughput sparklines.
pub const HISTORY_LEN: usize = 48;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const GIB_F32: f32 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub name: String,
    pub layers: usize,
    pub weights_gib: f32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub is_moe: bool,
    pub moe_exps_frac: f32,
    /// Present for real `.gguf` files inspected via `gguf-inspector`.
    pub path: Option<PathBuf>,
    pub gguf: Option<GgufModelData>,
}

#[cfg_attr(feature = "demo", allow(dead_code))]
impl ModelSpec {
    pub fn from_gguf(gguf: GgufModelData) -> Self {
        let layers = gguf.layers.len();
        let weights_gib = (gguf.total_weight_bytes as f64 / GIB) as f32;
        let kv_heads = gguf.summary.head_count_kv;
        let head_dim = gguf.summary.key_dim.max(gguf.summary.value_dim);
        let is_moe = gguf.is_moe();
        let moe_exps_frac = gguf.moe_exps_fraction();
        let path = Some(gguf.path.clone());
        let name = gguf.display_name();
        Self {
            name,
            layers,
            weights_gib,
            kv_heads,
            head_dim,
            is_moe,
            moe_exps_frac,
            path,
            gguf: Some(gguf),
        }
    }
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

    pub fn protocol_name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    #[cfg_attr(feature = "demo", allow(dead_code))]
    pub fn from_protocol_name(name: &str) -> Self {
        let lower = name.trim().to_ascii_lowercase();
        if lower == "q8_0" {
            Self::Q8_0
        } else if lower == "q4_0" {
            Self::Q4_0
        } else {
            Self::F16
        }
    }

    /// Bytes per KV element for the fallback uniform estimate (block overhead included).
    pub fn bytes_per_elem(self) -> f32 {
        match self {
            Self::F16 => 2.0,
            Self::Q8_0 => 1.0625,
            Self::Q4_0 => 0.5625,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CapabilitiesView {
    pub backend: String,
    pub version: String,
    pub device_names: Vec<String>,
    pub supports_tensor_override: bool,
    pub supports_kv_quant: bool,
    pub supports_tools: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttachmentItem {
    pub path: String,
    pub name: String,
    pub size_bytes: u64,
    pub mime_hint: String,
}

#[derive(Debug, Clone)]
pub struct AgentStepView {
    pub step_index: usize,
    #[cfg_attr(feature = "demo", allow(dead_code))]
    pub tool_call_id: String,
    pub tool_name: String,
    pub args_json: String,
    pub output_text: String,
    pub is_error: bool,
    pub duration_ms: u64,
    pub expanded: bool,
}

#[derive(Debug, Clone)]
pub struct PendingApprovalView {
    pub tool_name: String,
    pub args_json: String,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentTab {
    Tools,
    Skills,
    Mcp,
}

#[derive(Debug, Clone)]
pub struct SkillRootItem {
    pub path: String,
    pub enabled: bool,
}

#[derive(Debug, Clone)]
pub struct SkillEntryView {
    pub name: String,
    pub description: String,
    pub license: Option<String>,
    pub skill_file: String,
}

#[derive(Debug, Clone)]
pub struct McpServerView {
    #[cfg_attr(feature = "demo", allow(dead_code))]
    pub id: i64,
    pub name: String,
    pub transport: McpTransport,
    pub target: String,
    #[cfg_attr(feature = "demo", allow(dead_code))]
    pub args_text: String,
    #[cfg_attr(feature = "demo", allow(dead_code))]
    pub env_text: String,
    pub enabled: bool,
    pub approval_mode: ApprovalMode,
    pub status: String,
    pub tool_names: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct McpEditorDraft {
    pub name: String,
    pub transport: McpTransport,
    pub target: String,
    pub args_text: String,
    pub env_text: String,
    pub approval_mode: ApprovalMode,
}

impl Default for McpEditorDraft {
    fn default() -> Self {
        Self {
            name: String::new(),
            transport: McpTransport::Stdio,
            target: String::new(),
            args_text: String::new(),
            env_text: String::new(),
            approval_mode: ApprovalMode::Ask,
        }
    }
}

pub struct AgentUiState {
    pub show_dialog: bool,
    pub active_tab: AgentTab,
    pub settings: ToolSettings,
    pub skill_roots: Vec<SkillRootItem>,
    pub new_skill_root: String,
    pub skills: Vec<SkillEntryView>,
    pub mcp_servers: Vec<McpServerView>,
    pub mcp_draft: McpEditorDraft,
    pub pending_attachments: Vec<AttachmentItem>,
    pub pending_approval: Option<PendingApprovalView>,
    pub active_step_label: String,
    pub approved_tools_in_chat: HashSet<String>,
}

impl Default for AgentUiState {
    fn default() -> Self {
        Self {
            show_dialog: false,
            active_tab: AgentTab::Tools,
            settings: ToolSettings::default(),
            skill_roots: Vec::new(),
            new_skill_root: String::new(),
            skills: Vec::new(),
            mcp_servers: Vec::new(),
            mcp_draft: McpEditorDraft::default(),
            pending_attachments: Vec::new(),
            pending_approval: None,
            active_step_label: String::new(),
            approved_tools_in_chat: HashSet::new(),
        }
    }
}

#[cfg_attr(feature = "demo", allow(dead_code))]
#[derive(Debug, Clone)]
pub struct PlacementView {
    pub offloaded_layers: u32,
    pub total_layers: u32,
    pub vram_model_gib: f32,
    pub vram_kv_gib: f32,
    pub vram_compute_gib: f32,
    pub ram_model_gib: f32,
    pub ram_kv_gib: f32,
    pub ram_compute_gib: f32,
    pub exact_from_backend: bool,
}

#[cfg_attr(feature = "demo", allow(dead_code))]
impl PlacementView {
    pub fn from_protocol(placement: &ActualPlacement) -> Self {
        let mut out = Self {
            offloaded_layers: placement.offloaded_layers,
            total_layers: placement.total_layers,
            vram_model_gib: 0.0,
            vram_kv_gib: 0.0,
            vram_compute_gib: 0.0,
            ram_model_gib: 0.0,
            ram_kv_gib: 0.0,
            ram_compute_gib: 0.0,
            exact_from_backend: placement.exact_from_backend,
        };
        for dev in &placement.devices {
            if dev.device_id.eq_ignore_ascii_case("CPU") {
                out.ram_model_gib += dev.model_bytes as f32 / GIB_F32;
                out.ram_kv_gib += dev.kv_bytes as f32 / GIB_F32;
                out.ram_compute_gib += dev.compute_bytes as f32 / GIB_F32;
            } else {
                out.vram_model_gib += dev.model_bytes as f32 / GIB_F32;
                out.vram_kv_gib += dev.kv_bytes as f32 / GIB_F32;
                out.vram_compute_gib += dev.compute_bytes as f32 / GIB_F32;
            }
        }
        out
    }

    pub fn vram_total(&self) -> f32 {
        self.vram_model_gib + self.vram_kv_gib + self.vram_compute_gib
    }

    pub fn ram_total(&self) -> f32 {
        self.ram_model_gib + self.ram_kv_gib + self.ram_compute_gib
    }
}

#[derive(Debug, Clone)]
pub struct OpenAiSettings {
    pub base_url: String,
    pub model: String,
    pub api_key: String,
    pub show_dialog: bool,
}

impl Default for OpenAiSettings {
    fn default() -> Self {
        Self {
            base_url: "http://localhost:1234/v1".into(),
            model: String::new(),
            api_key: String::new(),
            show_dialog: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FtsHitView {
    pub conversation_id: i64,
    pub snippet: String,
}

#[cfg_attr(feature = "demo", allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Default,
    None,
    Low,
    Medium,
    High,
}

#[cfg_attr(feature = "demo", allow(dead_code))]
impl ReasoningEffort {
    pub const ALL: [Self; 5] = [
        Self::Default,
        Self::None,
        Self::Low,
        Self::Medium,
        Self::High,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "auto",
            Self::None => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    pub fn protocol_value(self) -> Option<&'static str> {
        match self {
            Self::Default => None,
            Self::None => Some("none"),
            Self::Low => Some("low"),
            Self::Medium => Some("medium"),
            Self::High => Some("high"),
        }
    }

    pub fn from_protocol(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("none" | "off") => Self::None,
            Some("low") => Self::Low,
            Some("medium") => Self::Medium,
            Some("high" | "xhigh" | "max") => Self::High,
            _ => Self::Default,
        }
    }
}

/// Splits a leading `<think>...</think>` block stored in SQLite back into `(reasoning, answer)`.
#[cfg_attr(feature = "demo", allow(dead_code))]
pub fn split_think_tags(raw: &str) -> (String, String) {
    let trimmed = raw.trim_start();
    let Some(rest) = trimmed.strip_prefix("<think>") else {
        return (String::new(), raw.to_owned());
    };
    if let Some((thought, answer)) = rest.split_once("</think>") {
        (thought.trim().to_owned(), answer.trim_start().to_owned())
    } else {
        (rest.trim().to_owned(), String::new())
    }
}

#[cfg_attr(feature = "demo", allow(dead_code))]
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub is_user: bool,
    pub branches: Vec<String>,
    /// Reasoning/thinking text per branch (matching `branches` order).
    pub reasoning_branches: Vec<String>,
    /// Multi-step tool execution cards per branch (matching `branches` order).
    pub step_branches: Vec<Vec<AgentStepView>>,
    /// Attached files displayed on user messages (and encoded into model turns).
    pub attachments: Vec<AttachmentItem>,
    pub show_reasoning: bool,
    pub active_branch: usize,
    pub tps: f32,
    pub prefill_tps: f32,
    pub tokens: u32,
    /// SQLite row id for the currently displayed branch (non-demo builds).
    pub db_id: Option<i64>,
    /// Parent SQLite row id shared by all sibling branches of this turn.
    pub parent_db_id: Option<i64>,
    /// Sibling SQLite row ids matching `branches` order.
    pub branch_ids: Vec<i64>,
    /// Per-branch `(eval_tps, prefill_tps, tokens)` matching `branches` order.
    pub branch_stats: Vec<(f32, f32, u32)>,
}

impl ChatMessage {
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            is_user: true,
            branches: vec![text.into()],
            reasoning_branches: vec![String::new()],
            step_branches: vec![Vec::new()],
            attachments: Vec::new(),
            show_reasoning: false,
            active_branch: 0,
            tps: 0.0,
            prefill_tps: 0.0,
            tokens: 0,
            db_id: None,
            parent_db_id: None,
            branch_ids: Vec::new(),
            branch_stats: vec![(0.0, 0.0, 0)],
        }
    }

    pub fn assistant(text: impl Into<String>, tps: f32, prefill_tps: f32, tokens: u32) -> Self {
        Self {
            is_user: false,
            branches: vec![text.into()],
            reasoning_branches: vec![String::new()],
            step_branches: vec![Vec::new()],
            attachments: Vec::new(),
            show_reasoning: false,
            active_branch: 0,
            tps,
            prefill_tps,
            tokens,
            db_id: None,
            parent_db_id: None,
            branch_ids: Vec::new(),
            branch_stats: vec![(tps, prefill_tps, tokens)],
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

    pub fn active_reasoning(&self) -> &str {
        self.reasoning_branches
            .get(self.active_branch)
            .map(String::as_str)
            .unwrap_or("")
    }

    pub fn active_steps(&self) -> &[AgentStepView] {
        self.step_branches
            .get(self.active_branch)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn active_steps_mut(&mut self) -> &mut Vec<AgentStepView> {
        while self.step_branches.len() <= self.active_branch {
            self.step_branches.push(Vec::new());
        }
        &mut self.step_branches[self.active_branch]
    }
}

#[cfg_attr(feature = "demo", allow(dead_code))]
#[derive(Debug, Clone)]
pub struct ChatThread {
    pub id: usize,
    pub db_id: Option<i64>,
    pub title: String,
    pub system_prompt: String,
    pub updated_label: String,
    pub messages: Vec<ChatMessage>,
}

impl ChatThread {
    pub fn new(id: usize, title: impl Into<String>, updated_label: impl Into<String>) -> Self {
        Self {
            id,
            db_id: None,
            title: title.into(),
            system_prompt: String::new(),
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

#[cfg_attr(feature = "demo", allow(dead_code))]
#[derive(Debug, Clone)]
pub struct TelemetryData {
    pub gpu_label: String,
    pub gpu_util_pct: f32,
    pub temp_c: f32,
    pub power_w: f32,
    pub cpu_util_pct: f32,
    /// Honest live hardware readings from `hw-telemetry`.
    pub has_live_hw: bool,
    pub has_live_gpu: bool,
    pub gpu_is_unified: bool,
    pub ram_total_gib: f32,
    pub ram_used_gib: f32,
    pub ram_available_gib: f32,
    pub worker_rss_gib: Option<f32>,
    pub vram_total_gib: Option<f32>,
    pub vram_used_gib: Option<f32>,
    pub vram_worker_gib: Option<f32>,
    pub shared_total_gib: Option<f32>,
    pub shared_used_gib: Option<f32>,
    pub gpu_util_opt: Option<u32>,
    pub temp_c_opt: Option<u32>,
    pub power_w_opt: Option<f32>,
    /// Live generation throughput; zero when decoding is idle.
    pub gen_tps: f32,
    /// Live prompt-processing throughput; zero outside the prefill phase.
    pub prefill_tps: f32,
    pub gen_history: VecDeque<f32>,
    pub prefill_history: VecDeque<f32>,
    pub calibrations: Vec<CalibrationEntry>,
    /// Last measured prefill rate, kept for assistant message stats after decoding.
    pub last_prefill_tps: f32,
}

impl Default for TelemetryData {
    fn default() -> Self {
        Self {
            gpu_label: "—".into(),
            gpu_util_pct: 0.0,
            temp_c: 0.0,
            power_w: 0.0,
            cpu_util_pct: 0.0,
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
            gen_tps: 0.0,
            prefill_tps: 0.0,
            gen_history: VecDeque::new(),
            prefill_history: VecDeque::new(),
            calibrations: Vec::new(),
            last_prefill_tps: 0.0,
        }
    }
}

impl TelemetryData {
    pub fn push_gen(&mut self, value: f32) {
        push_history(&mut self.gen_history, value);
    }

    pub fn push_prefill(&mut self, value: f32) {
        push_history(&mut self.prefill_history, value);
    }
}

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
    pub embed_gib: f32,
    pub output_gib: f32,
    pub layer_weights_gib: Vec<f32>,
    pub layer_moe_gib: Vec<f32>,
    pub layer_kv_gib: Vec<f32>,
    pub kv_per_layer_gib: f32,
    pub kv_total_min_gib: f32,
    pub kv_total_max_gib: f32,
    pub kv_caveat: Option<&'static str>,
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
            embed_gib: 0.0,
            output_gib: 0.0,
            layer_weights_gib: Vec::new(),
            layer_moe_gib: Vec::new(),
            layer_kv_gib: Vec::new(),
            kv_per_layer_gib: 0.0,
            kv_total_min_gib: 0.0,
            kv_total_max_gib: 0.0,
            kv_caveat: None,
        }
    }

    pub fn vram_total(&self) -> f32 {
        self.vram_weights + self.vram_kv + self.vram_compute + self.vram_other
    }

    pub fn ram_total(&self) -> f32 {
        self.ram_weights + self.ram_kv + self.ram_compute + self.ram_other
    }
}

#[cfg_attr(feature = "demo", allow(dead_code))]
pub struct AppState {
    pub backends: Vec<String>,
    pub backend_idx: usize,
    pub models: Vec<ModelSpec>,
    pub model_idx: usize,
    pub model_path_input: String,
    pub inspect_busy: bool,

    pub vram_cap_gib: f32,
    pub ram_cap_gib: f32,

    pub gpu_layers: usize,
    pub n_ctx: u32,
    pub kv_quant: KvQuant,
    pub moe_cpu_layers: HashSet<usize>,
    pub mem_mode: MemViewMode,
    pub sampling_preset: usize,
    pub max_tokens: u32,
    pub reasoning_effort: ReasoningEffort,

    pub model_loaded: bool,
    pub remote_loaded_model: Option<String>,
    pub loading_progress: Option<f32>,
    pub loading_stage: String,
    pub capabilities: Option<CapabilitiesView>,
    pub active_placement: Option<PlacementView>,
    /// Pre-load host memory baselines captured before spawning the backend model,
    /// avoiding double-counting grandchild processes (like `llama-server.exe`).
    pub baseline_vram_used_gib: Option<f32>,
    pub baseline_ram_used_gib: Option<f32>,
    pub openai_settings: OpenAiSettings,
    pub status_message: String,
    pub live_hw_gpu_name: String,

    pub show_left: bool,
    pub show_logs: bool,
    pub sidebar_tab: SidebarTab,
    pub chat_search: String,
    pub fts_hits: Vec<FtsHitView>,
    pub last_fts_query: String,

    pub chats: Vec<ChatThread>,
    pub active_chat: Option<usize>,
    pub next_chat_id: usize,
    pub draft: String,
    pub db_status: String,
    pub agent: AgentUiState,

    pub generating: bool,
    pub current_tps: f32,
    #[cfg(feature = "demo")]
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
            model_path_input: String::new(),
            inspect_busy: false,
            vram_cap_gib: 0.0,
            ram_cap_gib: 0.0,
            gpu_layers: 0,
            n_ctx: 8192,
            kv_quant: KvQuant::F16,
            moe_cpu_layers: HashSet::new(),
            mem_mode: MemViewMode::Plan,
            sampling_preset: 0,
            max_tokens: 4096,
            reasoning_effort: ReasoningEffort::Default,
            model_loaded: false,
            remote_loaded_model: None,
            loading_progress: None,
            loading_stage: String::new(),
            capabilities: None,
            active_placement: None,
            baseline_vram_used_gib: None,
            baseline_ram_used_gib: None,
            openai_settings: OpenAiSettings::default(),
            status_message: String::new(),
            live_hw_gpu_name: String::new(),
            show_left: true,
            show_logs: false,
            sidebar_tab: SidebarTab::Chats,
            chat_search: String::new(),
            fts_hits: Vec::new(),
            last_fts_query: String::new(),
            chats: Vec::new(),
            active_chat: None,
            next_chat_id: 0,
            draft: String::new(),
            db_status: String::new(),
            agent: AgentUiState::default(),
            generating: false,
            current_tps: 0.0,
            #[cfg(feature = "demo")]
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

    pub fn is_openai_backend(&self) -> bool {
        self.current_backend() == Some("OpenAI-compat")
    }

    pub fn can_send_message(&self) -> bool {
        if self.generating || self.loading_progress.is_some() {
            return false;
        }
        #[cfg(feature = "demo")]
        {
            self.current_model().is_some()
        }
        #[cfg(not(feature = "demo"))]
        {
            self.model_loaded
        }
    }

    pub fn active_chat(&self) -> Option<&ChatThread> {
        let id = self.active_chat?;
        self.chats.iter().find(|chat| chat.id == id)
    }

    pub fn active_chat_mut(&mut self) -> Option<&mut ChatThread> {
        let id = self.active_chat?;
        self.chats.iter_mut().find(|chat| chat.id == id)
    }

    #[cfg_attr(feature = "demo", allow(dead_code))]
    pub fn active_sampling_params(&self) -> SamplingParams {
        let mut params = SamplingParams {
            max_tokens: self.max_tokens,
            reasoning_effort: self.reasoning_effort.protocol_value().map(str::to_owned),
            ..SamplingParams::default()
        };
        match self.sampling_preset {
            1 => {
                params.temperature = 0.2;
                params.top_p = 0.85;
                params.min_p = 0.1;
            }
            2 => {
                params.temperature = 1.0;
                params.top_p = 0.98;
                params.min_p = 0.02;
            }
            _ => {
                params.temperature = 0.8;
                params.top_p = 0.95;
                params.min_p = 0.05;
            }
        }
        params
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

    /// Memory plan for the active model.
    ///
    /// Real GGUF models use exact header tensor bytes from `gguf-inspector` (per-layer
    /// `attn`/`ffn`/`moe_exps`/`other`, `Embed`, `Output`, `Misc`) and `estimate_kv_range`.
    /// No fake jitter is applied to real models; `1.08` applies only to `demo` builds.
    pub fn estimate_for(&self, mode: MemViewMode) -> MemoryEstimate {
        let Some(model) = self.current_model() else {
            return MemoryEstimate::zero();
        };
        if let Some(gguf) = &model.gguf {
            let mut est = self.estimate_from_gguf(gguf);
            if matches!(mode, MemViewMode::Fact | MemViewMode::Diff)
                && let Some(placement) = &self.active_placement
            {
                est.vram_weights = placement.vram_model_gib;
                est.vram_kv = placement.vram_kv_gib;
                est.vram_compute = placement.vram_compute_gib;
                est.ram_weights = placement.ram_model_gib;
                est.ram_kv = placement.ram_kv_gib;
                est.ram_compute = placement.ram_compute_gib;
            }
            return est;
        }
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
            / GIB_F32;
        let gpu_layers = self.gpu_layers.min(layers);

        let mut vram_w = 0.0;
        let mut ram_w = 0.0;
        let mut vram_kv = 0.0;
        let mut ram_kv = 0.0;
        let mut layer_weights_gib = Vec::with_capacity(layers);
        let mut layer_moe_gib = Vec::with_capacity(layers);
        let mut layer_kv_gib = Vec::with_capacity(layers);

        for layer in 0..layers {
            layer_weights_gib.push(per_layer_w);
            let moe_w = if model.is_moe {
                per_layer_w * model.moe_exps_frac
            } else {
                0.0
            };
            layer_moe_gib.push(moe_w);
            layer_kv_gib.push(kv_per_layer_gib);

            if layer < gpu_layers {
                if model.is_moe && self.moe_cpu_layers.contains(&layer) {
                    vram_w += per_layer_w - moe_w;
                    ram_w += moe_w;
                } else {
                    vram_w += per_layer_w;
                }
                vram_kv += kv_per_layer_gib;
            } else {
                ram_w += per_layer_w;
                ram_kv += kv_per_layer_gib;
            }
        }

        let fact_jitter = if cfg!(feature = "demo") {
            match mode {
                MemViewMode::Plan => 1.0,
                MemViewMode::Fact | MemViewMode::Diff => 1.08,
            }
        } else {
            1.0
        };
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
        let kv_total = kv_per_layer_gib * layers as f32;

        MemoryEstimate {
            vram_weights: vram_w,
            vram_kv,
            vram_compute,
            vram_other: 0.35,
            ram_weights: ram_w,
            ram_kv,
            ram_compute,
            ram_other: 2.1,
            embed_gib: per_layer_w * 0.5,
            output_gib: per_layer_w * 0.62,
            layer_weights_gib,
            layer_moe_gib,
            layer_kv_gib,
            kv_per_layer_gib,
            kv_total_min_gib: kv_total,
            kv_total_max_gib: kv_total,
            kv_caveat: None,
        }
    }

    fn estimate_from_gguf(&self, gguf: &GgufModelData) -> MemoryEstimate {
        let layers = gguf.layers.len();
        let gpu_layers = self.gpu_layers.min(layers);
        let kv_type = self.kv_quant.protocol_name();
        let kv_range = gguf.kv_range(self.n_ctx, kv_type);
        let layer_kv_gib = gguf.per_layer_kv_gib(self.n_ctx, kv_type);

        let embed_gib = (gguf.embed_bytes as f64 / GIB) as f32;
        let output_gib = (gguf.output_bytes as f64 / GIB) as f32;
        let misc_gib = (gguf.misc_bytes as f64 / GIB) as f32;

        let mut vram_w = 0.0;
        // Embed, Output and Misc stay on CPU in this plan (conservative).
        let mut ram_w = embed_gib + output_gib + misc_gib;
        let mut vram_kv = 0.0;
        let mut ram_kv = 0.0;
        let mut layer_weights_gib = Vec::with_capacity(layers);
        let mut layer_moe_gib = Vec::with_capacity(layers);

        for (layer_idx, layer) in gguf.layers.iter().enumerate() {
            let total_w = (layer.total() as f64 / GIB) as f32;
            let moe_w = (layer.moe_exps as f64 / GIB) as f32;
            let kv = layer_kv_gib.get(layer_idx).copied().unwrap_or(0.0);
            layer_weights_gib.push(total_w);
            layer_moe_gib.push(moe_w);

            if layer_idx < gpu_layers {
                if moe_w > 0.0 && self.moe_cpu_layers.contains(&layer_idx) {
                    vram_w += (total_w - moe_w).max(0.0);
                    ram_w += moe_w;
                } else {
                    vram_w += total_w;
                }
                vram_kv += kv;
            } else {
                ram_w += total_w;
                ram_kv += kv;
            }
        }

        // Use the pre-load snapshot when a model is already loaded so a grandchild backend
        // (such as `llama-server.exe` under `worker-llama`) is never double-counted with live
        // system `vram_used` / `ram_used`.
        let vram_other = if self.model_loaded {
            self.baseline_vram_used_gib.unwrap_or(0.0).max(0.0)
        } else {
            self.telemetry.vram_used_gib.unwrap_or(0.0).max(0.0)
        };
        let ram_other = if self.model_loaded {
            self.baseline_ram_used_gib.unwrap_or(0.0).max(0.0)
        } else if self.telemetry.has_live_hw {
            self.telemetry.ram_used_gib.max(0.0)
        } else {
            0.0
        };
        let kv_per_layer_max = layer_kv_gib.iter().copied().fold(0.0_f32, f32::max);

        MemoryEstimate {
            vram_weights: vram_w,
            vram_kv,
            vram_compute: 0.0,
            vram_other,
            ram_weights: ram_w,
            ram_kv,
            ram_compute: 0.0,
            ram_other,
            embed_gib,
            output_gib,
            layer_weights_gib,
            layer_moe_gib,
            layer_kv_gib,
            kv_per_layer_gib: kv_per_layer_max,
            kv_total_min_gib: (kv_range.min_bytes as f64 / GIB) as f32,
            kv_total_max_gib: (kv_range.max_bytes as f64 / GIB) as f32,
            kv_caveat: gguf.kv_caveat,
        }
    }

    pub fn estimate(&self) -> MemoryEstimate {
        self.estimate_for(self.mem_mode)
    }

    pub fn push_log(&mut self, line: impl Into<String>) {
        self.logs.push(line.into());
        if self.logs.len() > 400 {
            let excess = self.logs.len() - 400;
            self.logs.drain(0..excess);
        }
    }

    /// Creates an empty chat and makes it active (demo preset path).
    #[cfg(feature = "demo")]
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
        self.agent.approved_tools_in_chat.clear();
    }

    #[cfg(feature = "demo")]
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

    #[cfg(feature = "demo")]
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
        message.reasoning_branches.push(String::new());
        message.step_branches.push(Vec::new());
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

    #[cfg(feature = "demo")]
    fn cancel_simulation(&mut self) {
        crate::demo::on_cancel(self);
    }

    #[cfg(not(feature = "demo"))]
    fn cancel_simulation(&mut self) {}
}

/// Human-readable file size formatter (B / KiB / MiB / GiB).
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB_U: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB_U {
        format!("{:.1} GiB", b / GIB_U)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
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

    #[test]
    fn splits_leading_think_blocks_cleanly() {
        let (thought, answer) = split_think_tags("<think>\nstep 1\nstep 2\n</think>\nFinal answer");
        assert_eq!(thought, "step 1\nstep 2");
        assert_eq!(answer, "Final answer");

        let (thought, answer) = split_think_tags("Plain answer");
        assert_eq!(thought, "");
        assert_eq!(answer, "Plain answer");

        let (thought, answer) = split_think_tags("<think>unclosed reasoning");
        assert_eq!(thought, "unclosed reasoning");
        assert_eq!(answer, "");
    }
}
