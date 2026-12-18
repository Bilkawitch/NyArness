//! Live runtime wiring for non-demo builds of `app-gui`.
//!
//! Connects the Win98 UI to the real workspace crates without blocking the UI thread:
//! - `hw-telemetry`: polled on a dedicated background thread (400 ms active / 1500 ms idle).
//! - `gguf-inspector`: header inspection runs on a background thread (never reads weights).
//! - `storage-sqlite`: WAL database for conversations, branches, FTS5 search, model presets
//!   and exact memory calibrations.
//! - `worker-host` (`worker-mock` sidecar) & `backend-openai`: driven through `BackendDriver`,
//!   with events forwarded to the UI via a background pump calling `ctx.request_repaint()`.
//!
//! On Linux, `WorkerProcess::spawn` installs `PR_SET_PDEATHSIG`, which triggers when the
//! **calling thread** exits. Therefore backend spawning is always executed on the UI (main)
//! thread inside `LiveRuntime::switch_backend`, never on a short-lived worker thread.

use crate::agent_helpers::{
    approval_mode_to_db, build_static_system_prompt, compact_tool_messages, default_skill_roots,
    describe_runtime_env, format_args_text, format_attachment_context, format_env_text,
    guess_mime_hint, mcp_row_to_config, parse_args_text, parse_env_text, utc_timestamp_now,
    with_volatile_marker,
};
use crate::model_meta::{GgufModelData, build_moe_overrides, overrides_hash};
use crate::state::{
    AgentStepView, AppState, AttachmentItem, CalibrationEntry, CapabilitiesView, ChatMessage,
    ChatThread, FtsHitView, KvQuant, McpServerView, MemViewMode, ModelSpec, PendingApprovalView,
    PlacementView, ReasoningEffort, SkillEntryView, SkillRootItem, split_think_tags,
};
use agent_tools::{
    ApprovalMode, McpClient, McpServerConfig, McpToolInfo, SkillCatalog, ToolOutcome,
    builtin_tool_defs, call_outside_workspace_path, execute_builtin_with_options,
};
use backend_openai::{OpenAiConfig, OpenAiDriver};
use core_ipc::{
    BackendDriver, ChatMessage as WireChatMessage, LoadConfig, TensorOverride, ToolCall, ToolDef,
    UiCommand, WorkerEvent,
};
use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded, unbounded};
use egui::Context;
use hw_telemetry::{HardwareSnapshot, TelemetrySampler};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use storage_sqlite::{
    AgentStepRow, AttachmentRow, Conversation, MemoryCalibration, ModelPreset,
    NewMemoryCalibration, NewMessage, Role, Storage, now_unix,
};
use worker_host::{LogBuffer, WorkerProcess, WorkerSpec};

pub const BACKEND_LLAMA: &str = "llama.cpp";
pub const BACKEND_MOCK: &str = "worker-mock";
pub const BACKEND_OPENAI: &str = "OpenAI-compat";

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB: f64 = 1024.0 * 1024.0;
const TELEMETRY_FAST_MS: u64 = 400;
const TELEMETRY_IDLE_MS: u64 = 1500;
const RATE_UPDATE_INTERVAL_MS: u64 = 120;

enum TelemetryCmd {
    SetWorkerPid(Option<u32>),
    Shutdown,
}

const MAX_CONSECUTIVE_IDENTICAL_ERRORS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    AllowOnce,
    AllowInChat,
    Deny,
}

enum RuntimeEvent {
    Worker {
        driver_gen: u64,
        event: WorkerEvent,
    },
    GgufInspected {
        path: PathBuf,
        result: Result<gguf_inspector::GgufSummary, String>,
    },
    McpConnected {
        name: String,
        result: Result<(McpClient, Vec<McpToolInfo>), String>,
    },
    ToolFinished {
        run_id: u64,
        step_index: usize,
        call: ToolCall,
        outcome: ToolOutcome,
    },
}

struct PendingLoadMeta {
    req_id: u64,
    model_fingerprint: String,
    backend: String,
    gpu_name: String,
    n_ctx: u32,
    n_gpu_layers: i32,
    kv_type_k: String,
    kv_type_v: String,
    overrides_hash: String,
    predicted_vram_bytes: u64,
    predicted_ram_bytes: u64,
}

struct ActiveGen {
    req_id: u64,
    first_token_at: Option<Instant>,
    chunks: u32,
    last_rate_at: Instant,
    chunks_since_rate: u32,
}

struct PausedApproval {
    call: ToolCall,
    outside_root: bool,
}

struct ActiveAgentRun {
    run_id: u64,
    chat_id: usize,
    msg_idx: usize,
    parent_db_id: Option<i64>,
    model_name: String,
    messages_wire: Vec<WireChatMessage>,
    tools_snapshot: Vec<ToolDef>,
    step_index: usize,
    max_steps: usize,
    started_at: Instant,
    step_text: String,
    step_has_text: bool,
    step_calls: Vec<ToolCall>,
    pending_calls: VecDeque<ToolCall>,
    paused_call: Option<PausedApproval>,
    cancel: Arc<AtomicBool>,
    tool_inflight: bool,
    final_step_forced: bool,
    consecutive_errors: usize,
    last_error_sig: String,
    step_records: Vec<AgentStepView>,
    total_prompt_tokens: u32,
    total_eval_tokens: u32,
    last_eval_tps: f32,
    last_prefill_tps: f32,
}

pub struct LiveRuntime {
    ctx: Context,
    db: Option<Storage>,
    driver: Option<Box<dyn BackendDriver>>,
    driver_gen: u64,
    stderr_logs: Option<LogBuffer>,
    stderr_seq: u64,

    telemetry_tx: Sender<TelemetryCmd>,
    telemetry_rx: Receiver<HardwareSnapshot>,
    telemetry_fast: Arc<AtomicBool>,
    telemetry_thread: Option<JoinHandle<()>>,

    events_tx: Sender<RuntimeEvent>,
    events_rx: Receiver<RuntimeEvent>,

    next_req_id: u64,
    next_run_id: u64,
    active_load: Option<PendingLoadMeta>,
    active_unload_req: Option<u64>,
    active_gen: Option<ActiveGen>,
    active_run: Option<ActiveAgentRun>,
    inspect_inflight: usize,

    skill_catalog: SkillCatalog,
    mcp_clients: HashMap<String, Arc<Mutex<McpClient>>>,
    mcp_tools: Vec<McpToolInfo>,
}

impl LiveRuntime {
    pub fn new(ctx: Context, state: &mut AppState) -> Self {
        state.backends = vec![
            BACKEND_LLAMA.into(),
            BACKEND_MOCK.into(),
            BACKEND_OPENAI.into(),
        ];
        state.backend_idx = 0;

        let db_path = default_db_path();
        let db = match Storage::open(&db_path) {
            Ok(storage) => {
                state.db_status = format!("SQLite: {}", db_path.display());
                state.push_log(format!("[SQLite] opened {}", db_path.display()));
                Some(storage)
            }
            Err(err) => {
                let msg = format!("SQLite error: {err:#}");
                state.db_status = msg.clone();
                state.push_log(format!("[SQLite] error: {err:#}"));
                None
            }
        };

        let (events_tx, events_rx) = unbounded::<RuntimeEvent>();
        let (telemetry_tx, telemetry_cmd_rx) = bounded::<TelemetryCmd>(32);
        let (hw_tx, telemetry_rx) = bounded::<HardwareSnapshot>(4);
        let telemetry_fast = Arc::new(AtomicBool::new(false));
        let telemetry_thread = spawn_telemetry_thread(
            ctx.clone(),
            telemetry_cmd_rx,
            hw_tx,
            Arc::clone(&telemetry_fast),
        );

        let mut runtime = Self {
            ctx,
            db,
            driver: None,
            driver_gen: 0,
            stderr_logs: None,
            stderr_seq: 0,
            telemetry_tx,
            telemetry_rx,
            telemetry_fast,
            telemetry_thread,
            events_tx,
            events_rx,
            next_req_id: 1,
            next_run_id: 1,
            active_load: None,
            active_unload_req: None,
            active_gen: None,
            active_run: None,
            inspect_inflight: 0,
            skill_catalog: SkillCatalog::default(),
            mcp_clients: HashMap::new(),
            mcp_tools: Vec::new(),
        };

        runtime.load_agent_config(state);
        runtime.load_initial_chats(state);
        runtime.queue_saved_models(state);
        let default_idx = if find_worker_binary("worker-llama").is_some() {
            0
        } else {
            1
        };
        runtime.connect_backend(state, default_idx);
        runtime
    }

    fn next_run(&mut self) -> u64 {
        let id = self.next_run_id;
        self.next_run_id = self.next_run_id.wrapping_add(1).max(1);
        id
    }

    fn load_agent_config(&mut self, state: &mut AppState) {
        if let Some(db) = &self.db {
            if let Ok(Some(json)) = db.get_tool_setting("tool_settings") {
                match serde_json::from_str::<agent_tools::ToolSettings>(&json) {
                    Ok(settings) => {
                        state.agent.settings = settings;
                    }
                    Err(err) => {
                        state.push_log(format!("[Agent] invalid saved tool_settings: {err}"));
                    }
                }
            }
            match db.list_skill_roots() {
                Ok(rows) if !rows.is_empty() => {
                    state.agent.skill_roots = rows
                        .into_iter()
                        .map(|r| SkillRootItem {
                            path: r.path,
                            enabled: r.enabled,
                        })
                        .collect();
                }
                Ok(_) => {
                    state.agent.skill_roots =
                        default_skill_roots(&state.agent.settings.workspace_root)
                            .into_iter()
                            .map(|path| SkillRootItem {
                                path,
                                enabled: true,
                            })
                            .collect();
                }
                Err(err) => {
                    state.push_log(format!("[SQLite] error loading skill roots: {err:#}"));
                }
            }
            match db.list_mcp_servers() {
                Ok(rows) => {
                    state.agent.mcp_servers.clear();
                    for row in rows {
                        let cfg = mcp_row_to_config(&row);
                        let status = if cfg.enabled {
                            "подключение...".to_owned()
                        } else {
                            "отключён".to_owned()
                        };
                        state.agent.mcp_servers.push(McpServerView {
                            id: cfg.id,
                            name: cfg.name.clone(),
                            transport: cfg.transport,
                            target: cfg.target.clone(),
                            args_text: format_args_text(&cfg.args),
                            env_text: format_env_text(&cfg.env),
                            enabled: cfg.enabled,
                            approval_mode: cfg.approval_mode,
                            status,
                            tool_names: Vec::new(),
                        });
                        if cfg.enabled {
                            self.spawn_mcp_connect(cfg);
                        }
                    }
                }
                Err(err) => {
                    state.push_log(format!("[SQLite] error loading MCP servers: {err:#}"));
                }
            }
        } else {
            state.agent.skill_roots = default_skill_roots(&state.agent.settings.workspace_root)
                .into_iter()
                .map(|path| SkillRootItem {
                    path,
                    enabled: true,
                })
                .collect();
        }
        self.refresh_skills(state);
    }

    pub fn save_agent_settings(&self, state: &mut AppState) {
        if let Some(db) = &self.db {
            match serde_json::to_string(&state.agent.settings) {
                Ok(json) => {
                    if let Err(err) = db.set_tool_setting("tool_settings", &json) {
                        state.push_log(format!("[SQLite] error saving tool_settings: {err:#}"));
                    } else {
                        state.status_message = "Настройки агента сохранены".into();
                        state.push_log("[Agent] saved tool_settings");
                    }
                }
                Err(err) => {
                    state.push_log(format!("[Agent] error serializing tool_settings: {err}"));
                }
            }
        }
    }

    pub fn refresh_skills(&mut self, state: &mut AppState) {
        let roots: Vec<PathBuf> = state
            .agent
            .skill_roots
            .iter()
            .filter(|r| r.enabled)
            .map(|r| PathBuf::from(&r.path))
            .collect();
        self.skill_catalog = SkillCatalog::scan_roots(&roots);
        state.agent.skills = self
            .skill_catalog
            .skills
            .iter()
            .map(|s| SkillEntryView {
                name: s.name.clone(),
                description: s.description.clone(),
                license: s.license.clone(),
                skill_file: s.skill_file.to_string_lossy().into_owned(),
            })
            .collect();
        state.push_log(format!(
            "[Skills] discovered {} SKILL.md entries from {} roots",
            state.agent.skills.len(),
            roots.len()
        ));
    }

    pub fn add_skill_root(&mut self, state: &mut AppState, path: String) {
        let trimmed = path.trim().trim_matches('"').to_owned();
        if trimmed.is_empty() {
            return;
        }
        if let Some(existing) = state
            .agent
            .skill_roots
            .iter_mut()
            .find(|r| r.path == trimmed)
        {
            existing.enabled = true;
        } else {
            state.agent.skill_roots.push(SkillRootItem {
                path: trimmed.clone(),
                enabled: true,
            });
        }
        if let Some(db) = &self.db
            && let Err(err) = db.upsert_skill_root(&trimmed, true)
        {
            state.push_log(format!("[SQLite] error saving skill root: {err:#}"));
        }
        state.agent.new_skill_root.clear();
        self.refresh_skills(state);
    }

    pub fn toggle_skill_root(&mut self, state: &mut AppState, idx: usize) {
        let Some(item) = state.agent.skill_roots.get_mut(idx) else {
            return;
        };
        item.enabled = !item.enabled;
        let path = item.path.clone();
        let enabled = item.enabled;
        if let Some(db) = &self.db
            && let Err(err) = db.upsert_skill_root(&path, enabled)
        {
            state.push_log(format!("[SQLite] error updating skill root: {err:#}"));
        }
        self.refresh_skills(state);
    }

    pub fn delete_skill_root(&mut self, state: &mut AppState, idx: usize) {
        if idx >= state.agent.skill_roots.len() {
            return;
        }
        let removed = state.agent.skill_roots.remove(idx);
        if let Some(db) = &self.db
            && let Err(err) = db.delete_skill_root(&removed.path)
        {
            state.push_log(format!("[SQLite] error deleting skill root: {err:#}"));
        }
        self.refresh_skills(state);
    }

    pub fn save_mcp_from_draft(&mut self, state: &mut AppState) {
        let name = state.agent.mcp_draft.name.trim().to_owned();
        let target = state.agent.mcp_draft.target.trim().to_owned();
        if name.is_empty() || target.is_empty() {
            state.status_message = "Укажите имя и команду/URL MCP-сервера".into();
            return;
        }
        let transport = state.agent.mcp_draft.transport;
        let args = parse_args_text(&state.agent.mcp_draft.args_text);
        let env = parse_env_text(&state.agent.mcp_draft.env_text);
        let approval_mode = state.agent.mcp_draft.approval_mode;
        let args_json = serde_json::to_string(&args).unwrap_or_else(|_| "[]".into());
        let env_json = serde_json::to_string(&env).unwrap_or_else(|_| "[]".into());

        let id = if let Some(db) = &self.db {
            match db.upsert_mcp_server(
                &name,
                transport.as_str(),
                &target,
                &args_json,
                &env_json,
                true,
                approval_mode_to_db(approval_mode),
            ) {
                Ok(id) => id,
                Err(err) => {
                    state.status_message = format!("Ошибка SQLite MCP: {err:#}");
                    state.push_log(format!("[SQLite] error saving MCP `{name}`: {err:#}"));
                    return;
                }
            }
        } else {
            0
        };

        let view = McpServerView {
            id,
            name: name.clone(),
            transport,
            target: target.clone(),
            args_text: format_args_text(&args),
            env_text: format_env_text(&env),
            enabled: true,
            approval_mode,
            status: "подключение...".into(),
            tool_names: Vec::new(),
        };
        if let Some(existing) = state.agent.mcp_servers.iter_mut().find(|s| s.name == name) {
            *existing = view;
        } else {
            state.agent.mcp_servers.push(view);
        }
        state.agent.mcp_draft = crate::state::McpEditorDraft::default();
        self.spawn_mcp_connect(McpServerConfig {
            id,
            name,
            transport,
            target,
            args,
            env,
            enabled: true,
            approval_mode,
        });
    }

    pub fn reconnect_mcp(&mut self, state: &mut AppState, name: &str) {
        let Some(srv) = state.agent.mcp_servers.iter_mut().find(|s| s.name == name) else {
            return;
        };
        srv.enabled = true;
        srv.status = "подключение...".into();
        let cfg = McpServerConfig {
            id: srv.id,
            name: srv.name.clone(),
            transport: srv.transport,
            target: srv.target.clone(),
            args: parse_args_text(&srv.args_text),
            env: parse_env_text(&srv.env_text),
            enabled: true,
            approval_mode: srv.approval_mode,
        };
        self.persist_mcp_cfg(&cfg);
        self.spawn_mcp_connect(cfg);
    }

    pub fn toggle_mcp_enabled(&mut self, state: &mut AppState, name: &str) {
        let Some(pos) = state.agent.mcp_servers.iter().position(|s| s.name == name) else {
            return;
        };
        let next_enabled = !state.agent.mcp_servers[pos].enabled;
        state.agent.mcp_servers[pos].enabled = next_enabled;
        let cfg = {
            let srv = &mut state.agent.mcp_servers[pos];
            srv.status = if next_enabled {
                "подключение...".into()
            } else {
                srv.tool_names.clear();
                "отключён".into()
            };
            let args = parse_args_text(&srv.args_text);
            let env = parse_env_text(&srv.env_text);
            if let Some(db) = &self.db {
                let _ = db.upsert_mcp_server(
                    &srv.name,
                    srv.transport.as_str(),
                    &srv.target,
                    &serde_json::to_string(&args).unwrap_or_else(|_| "[]".into()),
                    &serde_json::to_string(&env).unwrap_or_else(|_| "[]".into()),
                    srv.enabled,
                    approval_mode_to_db(srv.approval_mode),
                );
            }
            McpServerConfig {
                id: srv.id,
                name: srv.name.clone(),
                transport: srv.transport,
                target: srv.target.clone(),
                args,
                env,
                enabled: srv.enabled,
                approval_mode: srv.approval_mode,
            }
        };
        if next_enabled {
            self.spawn_mcp_connect(cfg);
        } else {
            self.mcp_clients.remove(name);
            self.mcp_tools.retain(|t| t.server_name != name);
            state.push_log(format!("[MCP] disconnected `{name}`"));
        }
    }

    pub fn delete_mcp(&mut self, state: &mut AppState, name: &str) {
        state.agent.mcp_servers.retain(|s| s.name != name);
        self.mcp_clients.remove(name);
        self.mcp_tools.retain(|t| t.server_name != name);
        if let Some(db) = &self.db
            && let Err(err) = db.delete_mcp_server(name)
        {
            state.push_log(format!("[SQLite] error deleting MCP `{name}`: {err:#}"));
        }
        state.push_log(format!("[MCP] removed `{name}`"));
    }

    fn persist_mcp_cfg(&self, cfg: &McpServerConfig) {
        if let Some(db) = &self.db {
            let _ = db.upsert_mcp_server(
                &cfg.name,
                cfg.transport.as_str(),
                &cfg.target,
                &serde_json::to_string(&cfg.args).unwrap_or_else(|_| "[]".into()),
                &serde_json::to_string(&cfg.env).unwrap_or_else(|_| "[]".into()),
                cfg.enabled,
                approval_mode_to_db(cfg.approval_mode),
            );
        }
    }

    pub fn persist_mcp_mode(&self, state: &AppState, name: &str) {
        if let Some(srv) = state.agent.mcp_servers.iter().find(|s| s.name == name) {
            let cfg = McpServerConfig {
                id: srv.id,
                name: srv.name.clone(),
                transport: srv.transport,
                target: srv.target.clone(),
                args: parse_args_text(&srv.args_text),
                env: parse_env_text(&srv.env_text),
                enabled: srv.enabled,
                approval_mode: srv.approval_mode,
            };
            self.persist_mcp_cfg(&cfg);
        }
    }

    fn spawn_mcp_connect(&self, cfg: McpServerConfig) {
        let name = cfg.name.clone();
        let tx = self.events_tx.clone();
        let ctx = self.ctx.clone();
        let _ = thread::Builder::new()
            .name(format!("nyarness-mcp-connect-{}", name))
            .spawn(move || {
                let result = McpClient::connect(cfg)
                    .map(|client| {
                        let tools = client.tools().to_vec();
                        (client, tools)
                    })
                    .map_err(|err| format!("{err:#}"));
                let _ = tx.send(RuntimeEvent::McpConnected { name, result });
                ctx.request_repaint();
            });
    }

    pub fn add_attachments(&self, state: &mut AppState, paths: Vec<PathBuf>) {
        for path in paths {
            let Ok(meta) = std::fs::metadata(&path) else {
                state.push_log(format!("[Attach] skipped unreadable {}", path.display()));
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let path_str = path.to_string_lossy().into_owned();
            if state
                .agent
                .pending_attachments
                .iter()
                .any(|a| a.path == path_str)
            {
                continue;
            }
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("file")
                .to_owned();
            let mime_hint = guess_mime_hint(&path);
            state.agent.pending_attachments.push(AttachmentItem {
                path: path_str,
                name,
                size_bytes: meta.len(),
                mime_hint,
            });
        }
    }

    fn next_id(&mut self) -> u64 {
        let id = self.next_req_id;
        self.next_req_id = self.next_req_id.wrapping_add(1).max(1);
        id
    }

    fn load_initial_chats(&mut self, state: &mut AppState) {
        let Some(db) = &self.db else {
            return;
        };
        let conversations = match db.list_conversations() {
            Ok(list) => list,
            Err(err) => {
                state.push_log(format!("[SQLite] error loading conversations: {err:#}"));
                return;
            }
        };
        state.chats.clear();
        let mut next_id = 0usize;
        for conv in conversations {
            let id = next_id;
            next_id += 1;
            let thread = load_thread_from_db(db, id, &conv);
            state.chats.push(thread);
        }
        state.next_chat_id = next_id;
        state.active_chat = state.chats.first().map(|chat| chat.id);
    }

    fn queue_saved_models(&mut self, state: &mut AppState) {
        let Some(db) = &self.db else {
            return;
        };
        let presets = match db.list_model_presets() {
            Ok(list) => list,
            Err(err) => {
                state.push_log(format!("[SQLite] error loading presets: {err:#}"));
                return;
            }
        };
        for preset in presets {
            let path = PathBuf::from(&preset.last_path);
            if path.is_file() {
                self.inspect_model_path(state, path);
            }
        }
    }

    /// Always call from the UI (main) thread so Linux `PR_SET_PDEATHSIG` stays tied to it.
    pub fn connect_backend(&mut self, state: &mut AppState, backend_idx: usize) {
        let Some(backend_name) = state.backends.get(backend_idx).cloned() else {
            return;
        };

        // Drop previous driver cleanly (WorkerProcess::drop reaps on a background thread).
        self.driver = None;
        self.stderr_logs = None;
        self.stderr_seq = 0;
        self.active_load = None;
        self.active_unload_req = None;
        self.active_gen = None;
        if let Some(run) = self.active_run.take() {
            run.cancel.store(true, Ordering::Relaxed);
        }
        state.agent.pending_approval = None;
        state.agent.active_step_label.clear();
        self.driver_gen = self.driver_gen.wrapping_add(1);
        let driver_gen = self.driver_gen;

        state.backend_idx = backend_idx;
        state.model_loaded = false;
        state.remote_loaded_model = None;
        state.loading_progress = None;
        state.loading_stage.clear();
        state.generating = false;
        state.capabilities = None;
        state.active_placement = None;
        state.baseline_vram_used_gib = None;
        state.baseline_ram_used_gib = None;
        state.telemetry.gen_tps = 0.0;
        state.telemetry.prefill_tps = 0.0;
        state.telemetry.vram_worker_gib = None;
        state.telemetry.worker_rss_gib = None;
        state.status_message.clear();

        let _ = self.telemetry_tx.try_send(TelemetryCmd::SetWorkerPid(None));

        let spawned: Result<(Box<dyn BackendDriver>, Option<LogBuffer>), String> =
            if backend_name == BACKEND_OPENAI {
                let cfg = OpenAiConfig::new(
                    state.openai_settings.base_url.clone(),
                    state.openai_settings.model.clone(),
                );
                let cfg = if state.openai_settings.api_key.trim().is_empty() {
                    cfg
                } else {
                    cfg.with_api_key(state.openai_settings.api_key.clone())
                };
                OpenAiDriver::new(cfg)
                    .map(|driver| (Box::new(driver) as Box<dyn BackendDriver>, None))
                    .map_err(|err| format!("{err:#}"))
            } else if backend_name == BACKEND_LLAMA {
                let Some(program) = find_worker_binary("worker-llama") else {
                    let msg = "worker-llama не найден рядом с nyarness.exe";
                    state.status_message = msg.to_owned();
                    state.push_log(format!("[IPC] error: {msg}"));
                    return;
                };
                let spec = WorkerSpec::new("worker-llama", program);
                WorkerProcess::spawn(spec)
                    .map(|proc| {
                        let logs = proc.logs();
                        (Box::new(proc) as Box<dyn BackendDriver>, Some(logs))
                    })
                    .map_err(|err| format!("{err:#}"))
            } else {
                let Some(program) = find_worker_binary("worker-mock") else {
                    let msg = "worker-mock не найден (соберите: cargo build -p worker-mock)";
                    state.status_message = msg.to_owned();
                    state.push_log(format!("[IPC] error: {msg}"));
                    return;
                };
                let spec = WorkerSpec::new("worker-mock", program);
                WorkerProcess::spawn(spec)
                    .map(|proc| {
                        let logs = proc.logs();
                        (Box::new(proc) as Box<dyn BackendDriver>, Some(logs))
                    })
                    .map_err(|err| format!("{err:#}"))
            };

        match spawned {
            Ok((mut driver, stderr_logs)) => {
                let worker_pid = driver.worker_pid();
                let _ = self
                    .telemetry_tx
                    .try_send(TelemetryCmd::SetWorkerPid(worker_pid));
                spawn_event_pump(
                    self.ctx.clone(),
                    driver_gen,
                    driver.events().clone(),
                    self.events_tx.clone(),
                );
                state.push_log(format!("[IPC] connected backend -> {backend_name}"));
                state.push_log("[IPC] -> {\"type\":\"probe\"}");
                if let Err(err) = driver.send(UiCommand::Probe) {
                    state.push_log(format!("[IPC] error sending probe: {err:#}"));
                }
                self.driver = Some(driver);
                self.stderr_logs = stderr_logs;
            }
            Err(err) => {
                state.status_message = format!("Ошибка запуска {backend_name}: {err}");
                state.push_log(format!("[IPC] error starting {backend_name}: {err}"));
            }
        }
    }

    pub fn reconnect_openai(&mut self, state: &mut AppState) {
        if let Some(idx) = state.backends.iter().position(|b| b == BACKEND_OPENAI) {
            self.connect_backend(state, idx);
        }
    }

    pub fn inspect_model_path(&mut self, state: &mut AppState, path: PathBuf) {
        if !path.is_file() {
            let msg = format!("Файл не найден: {}", path.display());
            state.status_message = msg.clone();
            state.push_log(format!("[GGUF] error: {msg}"));
            return;
        }
        self.inspect_inflight += 1;
        state.inspect_busy = true;
        state.push_log(format!("[GGUF] inspecting {}", path.display()));

        let tx = self.events_tx.clone();
        let ctx = self.ctx.clone();
        let spawned = thread::Builder::new()
            .name("nyarness-gguf".into())
            .spawn(move || {
                let result = gguf_inspector::inspect_gguf(&path).map_err(|err| format!("{err:#}"));
                let _ = tx.send(RuntimeEvent::GgufInspected { path, result });
                ctx.request_repaint();
            });
        if let Err(err) = spawned {
            self.inspect_inflight = self.inspect_inflight.saturating_sub(1);
            state.inspect_busy = self.inspect_inflight > 0;
            state.push_log(format!("[GGUF] error spawning inspector thread: {err}"));
        }
    }

    pub fn load_model(&mut self, state: &mut AppState) {
        if state.loading_progress.is_some() {
            return;
        }
        let is_openai = state.current_backend() == Some(BACKEND_OPENAI);
        if is_openai {
            if state.openai_settings.model.trim().is_empty() {
                state.openai_settings.show_dialog = true;
                state.status_message = "Укажите model id для OpenAI-compat".into();
                return;
            }
            // Rebuild OpenAI driver with the latest dialog settings before loading.
            if self.driver.is_none() {
                self.reconnect_openai(state);
            }
        } else if state
            .current_model()
            .and_then(|m| m.path.as_ref())
            .is_none()
        {
            state.status_message = "Сначала откройте .gguf файл".into();
            return;
        }

        if self.driver.is_none() {
            self.connect_backend(state, state.backend_idx);
        }
        let Some(mut driver) = self.driver.take() else {
            return;
        };

        let model_path = state
            .current_model()
            .and_then(|m| m.path.as_ref())
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let supports_ot = state
            .capabilities
            .as_ref()
            .is_some_and(|caps| caps.supports_tensor_override);
        let tensor_overrides = if supports_ot && !is_openai {
            build_moe_overrides(&state.moe_cpu_layers)
        } else {
            Vec::new()
        };
        let kv_type = state.kv_quant.protocol_name().to_owned();
        let mut cfg = LoadConfig::new(model_path);
        cfg.n_ctx = state.n_ctx;
        cfg.n_gpu_layers = state.gpu_layers as i32;
        cfg.n_threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).max(4) as u32)
            .unwrap_or(4);
        cfg.kv_type_k = kv_type.clone();
        cfg.kv_type_v = kv_type.clone();
        // Quantized KV caches (q8_0 / q4_0) require flash_attn in llama.cpp.
        cfg.flash_attn = !matches!(kv_type.as_str(), "f16" | "bf16" | "f32");
        cfg.tensor_overrides = tensor_overrides;

        let req_id = self.next_id();
        let cmd = UiCommand::LoadModel {
            req_id,
            cfg: cfg.clone(),
        };

        let est = state.estimate_for(MemViewMode::Plan);
        let model_fingerprint = state
            .current_model()
            .and_then(|m| m.gguf.as_ref())
            .map(|g| g.fingerprint.clone())
            .unwrap_or_default();
        let backend = state.current_backend().unwrap_or("unknown").to_owned();
        let gpu_name = if state.live_hw_gpu_name.is_empty() {
            state.telemetry.gpu_label.clone()
        } else {
            state.live_hw_gpu_name.clone()
        };

        let meta = PendingLoadMeta {
            req_id,
            model_fingerprint: model_fingerprint.clone(),
            backend,
            gpu_name,
            n_ctx: cfg.n_ctx,
            n_gpu_layers: cfg.n_gpu_layers,
            kv_type_k: cfg.kv_type_k.clone(),
            kv_type_v: cfg.kv_type_v.clone(),
            overrides_hash: overrides_hash(&state.moe_cpu_layers),
            predicted_vram_bytes: (est.vram_total().max(0.0) as f64 * GIB) as u64,
            predicted_ram_bytes: (est.ram_total().max(0.0) as f64 * GIB) as u64,
        };

        state.push_log(format!(
            "[IPC] -> load_model {{ req_id: {req_id}, n_gpu_layers: {}, n_ctx: {}, kv: \"{kv_type}\", ot: {} }}",
            cfg.n_gpu_layers,
            cfg.n_ctx,
            cfg.tensor_overrides.len()
        ));

        let send_res = driver.send(cmd);
        self.driver = Some(driver);
        match send_res {
            Ok(()) => {
                self.active_load = Some(meta);
                state.baseline_vram_used_gib = state.telemetry.vram_used_gib;
                state.baseline_ram_used_gib = state
                    .telemetry
                    .has_live_hw
                    .then_some(state.telemetry.ram_used_gib);
                state.loading_progress = Some(0.0);
                state.loading_stage = "запрос загрузки...".into();
                state.model_loaded = false;
                state.active_placement = None;
                state.status_message.clear();
                state.telemetry.gen_tps = 0.0;
                state.telemetry.prefill_tps = 0.0;
                self.save_current_preset(state, cfg);
            }
            Err(err) => {
                state.status_message = format!("Ошибка отправки load_model: {err:#}");
                state.push_log(format!("[IPC] error sending load_model: {err:#}"));
            }
        }
        self.sync_telemetry_cadence(state);
    }

    pub fn unload_model(&mut self, state: &mut AppState) {
        if state.generating {
            self.cancel_generation(state);
        }
        if self.driver.is_none() {
            state.model_loaded = false;
            state.active_placement = None;
            state.remote_loaded_model = None;
            return;
        }
        let req_id = self.next_id();
        state.push_log(format!("[IPC] -> unload_model {{ req_id: {req_id} }}"));
        let send_res = self
            .driver
            .as_mut()
            .expect("driver checked above")
            .send(UiCommand::UnloadModel { req_id });
        match send_res {
            Ok(()) => {
                self.active_unload_req = Some(req_id);
                state.loading_progress = None;
                state.loading_stage.clear();
            }
            Err(err) => {
                state.push_log(format!("[IPC] error sending unload_model: {err:#}"));
                state.model_loaded = false;
                state.active_placement = None;
            }
        }
    }

    pub fn new_chat(&mut self, state: &mut AppState) {
        if state.generating {
            self.cancel_generation(state);
        }
        let db_id = if let Some(db) = &self.db {
            match db.create_conversation("Новый чат", "", now_unix()) {
                Ok(conv) => Some(conv.id),
                Err(err) => {
                    state.push_log(format!("[SQLite] error creating chat: {err:#}"));
                    None
                }
            }
        } else {
            None
        };
        let id = state.next_chat_id;
        state.next_chat_id += 1;
        let mut thread = ChatThread::new(id, "Новый чат", "сейчас");
        thread.db_id = db_id;
        state.chats.insert(0, thread);
        state.active_chat = Some(id);
        state.sidebar_tab = crate::state::SidebarTab::Chats;
        state.draft.clear();
        state.agent.pending_attachments.clear();
        state.agent.approved_tools_in_chat.clear();
        state.push_log("[UI] new chat");
    }

    pub fn delete_chat(&mut self, state: &mut AppState, chat_id: usize) {
        if state.active_chat == Some(chat_id) && state.generating {
            self.cancel_generation(state);
        }
        let Some(pos) = state.chats.iter().position(|c| c.id == chat_id) else {
            return;
        };
        let removed = state.chats.remove(pos);
        if let Some(conv_id) = removed.db_id
            && let Some(db) = &self.db
            && let Err(err) = db.delete_conversation(conv_id)
        {
            state.push_log(format!("[SQLite] error deleting chat {conv_id}: {err:#}"));
        }
        if state.active_chat == Some(chat_id) {
            state.active_chat = state.chats.first().map(|c| c.id);
        }
        state.last_fts_query.clear();
        self.update_fts_search(state);
    }

    pub fn select_chat_by_db_id(&mut self, state: &mut AppState, conv_id: i64) {
        if let Some(id) = state
            .chats
            .iter()
            .find(|c| c.db_id == Some(conv_id))
            .map(|c| c.id)
        {
            state.select_chat(id);
        }
    }

    pub fn switch_branch(&mut self, state: &mut AppState, msg_idx: usize, delta: i32) {
        if state.generating {
            return;
        }
        let Some(chat) = state.active_chat_mut() else {
            return;
        };
        let Some(msg) = chat.messages.get(msg_idx) else {
            return;
        };
        let len = msg.branches.len() as i32;
        if len <= 1 {
            return;
        }
        let next_branch = ((msg.active_branch as i32 + delta).rem_euclid(len)) as usize;
        let next_db_id = msg.branch_ids.get(next_branch).copied();

        if let Some(db) = &self.db
            && let Some(conv_id) = chat.db_id
            && let Some(sibling_id) = next_db_id
        {
            if let Some(msg) = chat.messages.get_mut(msg_idx) {
                msg.active_branch = next_branch;
                msg.db_id = Some(sibling_id);
                if let Some(&(tps, prefill_tps, tokens)) = msg.branch_stats.get(next_branch) {
                    msg.tps = tps;
                    msg.prefill_tps = prefill_tps;
                    msg.tokens = tokens;
                }
            }
            // Truncate descendants after the switched fork and reload the selected subtree.
            chat.messages.truncate(msg_idx + 1);
            append_descendants_from_db(db, conv_id, Some(sibling_id), &mut chat.messages);
        } else if let Some(msg) = chat.messages.get_mut(msg_idx) {
            msg.active_branch = next_branch;
            if let Some(&(tps, prefill_tps, tokens)) = msg.branch_stats.get(next_branch) {
                msg.tps = tps;
                msg.prefill_tps = prefill_tps;
                msg.tokens = tokens;
            }
        }
    }

    pub fn send_draft(&mut self, state: &mut AppState) {
        if state.generating
            || state.loading_progress.is_some()
            || (state.draft.trim().is_empty() && state.agent.pending_attachments.is_empty())
        {
            return;
        }
        if !state.model_loaded {
            state.status_message = "Сначала загрузите модель кнопкой «Загрузить»".into();
            return;
        }
        if self.driver.is_none() {
            state.status_message = "Бэкенд не подключён".into();
            return;
        }
        if state.active_chat.is_none() {
            self.new_chat(state);
        }

        let attachments = std::mem::take(&mut state.agent.pending_attachments);
        let raw_text = std::mem::take(&mut state.draft).trim().to_owned();
        let text = if raw_text.is_empty() && !attachments.is_empty() {
            "Изучи прикреплённые файлы.".to_owned()
        } else {
            raw_text
        };
        let Some(chat_id) = state.active_chat else {
            return;
        };

        let (parent_db_id, conv_db_id, should_rename) = {
            let Some(chat) = state.chats.iter().find(|c| c.id == chat_id) else {
                return;
            };
            (
                chat.messages.last().and_then(|m| m.db_id),
                chat.db_id,
                chat.title == "Новый чат" && chat.messages.is_empty(),
            )
        };

        let user_db_id = if let (Some(db), Some(conv_id)) = (&self.db, conv_db_id) {
            if should_rename {
                let title = auto_title(&text);
                let _ = db.rename_conversation(conv_id, &title, now_unix());
                if let Some(chat) = state.chats.iter_mut().find(|c| c.id == chat_id) {
                    chat.title = title;
                }
            }
            match db.add_message(&NewMessage::new(conv_id, parent_db_id, Role::User, &text)) {
                Ok(saved) => {
                    for att in &attachments {
                        if let Err(err) = db.add_attachment(
                            conv_id,
                            Some(saved.id),
                            &att.path,
                            &att.name,
                            att.size_bytes,
                            &att.mime_hint,
                        ) {
                            state.push_log(format!(
                                "[SQLite] error saving attachment `{}`: {err:#}",
                                att.name
                            ));
                        }
                    }
                    Some(saved.id)
                }
                Err(err) => {
                    state.push_log(format!("[SQLite] error saving user message: {err:#}"));
                    None
                }
            }
        } else {
            None
        };

        let target_idx = {
            let Some(chat) = state.chats.iter_mut().find(|c| c.id == chat_id) else {
                return;
            };
            let mut user_msg = ChatMessage::user(text);
            user_msg.db_id = user_db_id;
            user_msg.parent_db_id = parent_db_id;
            user_msg.attachments = attachments;
            if let Some(id) = user_db_id {
                user_msg.branch_ids = vec![id];
            }
            chat.messages.push(user_msg);

            let mut pending = ChatMessage::assistant_pending();
            pending.parent_db_id = user_db_id;
            chat.messages.push(pending);
            chat.updated_label = "сейчас".into();
            chat.messages.len() - 1
        };

        self.start_generation(state, chat_id, target_idx, user_db_id);
    }

    pub fn regenerate_message(&mut self, state: &mut AppState, msg_idx: usize) {
        if state.generating || state.loading_progress.is_some() {
            return;
        }
        if !state.model_loaded {
            state.status_message = "Сначала загрузите модель кнопкой «Загрузить»".into();
            return;
        }
        let Some(chat_id) = state.active_chat else {
            return;
        };

        let parent_db_id = {
            let Some(chat) = state.chats.iter_mut().find(|c| c.id == chat_id) else {
                return;
            };
            let Some(message) = chat.messages.get(msg_idx) else {
                return;
            };
            if message.is_user {
                return;
            }
            let parent = message.parent_db_id.or_else(|| {
                msg_idx
                    .checked_sub(1)
                    .and_then(|prev| chat.messages.get(prev))
                    .and_then(|m| m.db_id)
            });
            let message = &mut chat.messages[msg_idx];
            message.branches.push(String::new());
            message.reasoning_branches.push(String::new());
            message.step_branches.push(Vec::new());
            message.branch_stats.push((0.0, 0.0, 0));
            message.active_branch = message.branches.len() - 1;
            message.db_id = None;
            message.tps = 0.0;
            message.prefill_tps = 0.0;
            message.tokens = 0;
            // Regenerating forks a new leaf; clear old descendants below this message.
            chat.messages.truncate(msg_idx + 1);
            chat.updated_label = "сейчас".into();
            parent
        };

        self.start_generation(state, chat_id, msg_idx, parent_db_id);
    }

    fn collect_active_tools(&self, state: &AppState) -> Vec<ToolDef> {
        let supports_tools = state
            .capabilities
            .as_ref()
            .is_some_and(|c| c.supports_tools);
        if !state.agent.settings.agent_enabled || !supports_tools {
            return Vec::new();
        }
        let mut defs = builtin_tool_defs(&state.agent.settings, self.skill_catalog.has_enabled());
        for tool in &self.mcp_tools {
            let server_ok = state.agent.mcp_servers.iter().any(|s| {
                s.name == tool.server_name && s.enabled && s.approval_mode != ApprovalMode::Off
            });
            if server_ok {
                defs.push(tool.definition.clone());
            }
        }
        defs
    }

    fn start_generation(
        &mut self,
        state: &mut AppState,
        chat_id: usize,
        target_idx: usize,
        parent_db_id: Option<i64>,
    ) {
        let tools_snapshot = self.collect_active_tools(state);
        let has_tools = !tools_snapshot.is_empty();
        let skill_manifest = if has_tools {
            self.skill_catalog.prompt_manifest()
        } else {
            None
        };
        let env_info = if has_tools {
            let ws = state.agent.settings.effective_workspace();
            Some(describe_runtime_env(
                &ws.to_string_lossy(),
                &state.agent.settings.shell_path,
            ))
        } else {
            None
        };
        let inline_limit = state.agent.settings.inline_attach_max_bytes;
        let max_steps = state.agent.settings.max_steps.clamp(1, 50);

        let Some(chat) = state.chats.iter().find(|c| c.id == chat_id) else {
            return;
        };
        let system_prompt = build_static_system_prompt(
            &chat.system_prompt,
            skill_manifest.as_deref(),
            env_info.as_deref(),
            has_tools,
        );
        let (_prompt, messages_wire) =
            build_prompt_and_messages(chat, &system_prompt, target_idx, inline_limit);
        let model_name = if state.current_backend() == Some(BACKEND_OPENAI) {
            state
                .remote_loaded_model
                .clone()
                .unwrap_or_else(|| state.openai_settings.model.clone())
        } else {
            state
                .current_model()
                .map(|m| m.name.clone())
                .unwrap_or_else(|| "unknown".into())
        };

        let run_id = self.next_run();
        self.active_run = Some(ActiveAgentRun {
            run_id,
            chat_id,
            msg_idx: target_idx,
            parent_db_id,
            model_name,
            messages_wire,
            tools_snapshot,
            step_index: 0,
            max_steps,
            started_at: Instant::now(),
            step_text: String::new(),
            step_has_text: false,
            step_calls: Vec::new(),
            pending_calls: VecDeque::new(),
            paused_call: None,
            cancel: Arc::new(AtomicBool::new(false)),
            tool_inflight: false,
            final_step_forced: false,
            consecutive_errors: 0,
            last_error_sig: String::new(),
            step_records: Vec::new(),
            total_prompt_tokens: 0,
            total_eval_tokens: 0,
            last_eval_tps: 0.0,
            last_prefill_tps: 0.0,
        });
        state.generating = true;
        state.agent.pending_approval = None;
        state.agent.active_step_label.clear();
        state.status_message.clear();
        self.dispatch_next_llm_turn(state, true);
    }

    fn dispatch_next_llm_turn(&mut self, state: &mut AppState, allow_tools: bool) {
        let sampling = state.active_sampling_params();
        let req_id = self.next_id();
        let n_ctx = state.n_ctx;
        let compact_pct = state.agent.settings.compact_threshold_pct;

        let (messages_to_send, tools_to_send, prompt, step_num, max_steps, tool_count) = {
            let Some(run) = self.active_run.as_mut() else {
                return;
            };
            let compacted = compact_tool_messages(&mut run.messages_wire, n_ctx, compact_pct);
            if compacted > 0 {
                state.push_log(format!(
                    "[Agent] compacted {compacted} older tool outputs (n_ctx={n_ctx})"
                ));
            }
            let has_tools = allow_tools && !run.tools_snapshot.is_empty();
            let step_num = run.step_index + 1;
            let max_steps = run.max_steps;
            let wire = if has_tools || run.step_index > 0 {
                with_volatile_marker(
                    &run.messages_wire,
                    step_num,
                    max_steps,
                    run.started_at.elapsed().as_secs(),
                    &utc_timestamp_now(),
                )
            } else {
                run.messages_wire.clone()
            };
            let prompt = flatten_wire_to_prompt(&wire);
            let tools = has_tools.then(|| run.tools_snapshot.clone());
            let count = tools.as_ref().map_or(0, Vec::len);
            run.step_text.clear();
            run.step_calls.clear();
            run.step_has_text = false;
            (wire, tools, prompt, step_num, max_steps, count)
        };

        state.agent.active_step_label = if tool_count > 0 || step_num > 1 {
            format!("Шаг {step_num}/{max_steps}")
        } else {
            String::new()
        };
        state.push_log(format!(
            "[IPC] -> generate {{ req_id: {req_id}, step: {step_num}/{max_steps}, msgs: {}, tools: {tool_count}, max_tokens: {} }}",
            messages_to_send.len(),
            sampling.max_tokens
        ));

        let cmd = UiCommand::Generate {
            req_id,
            prompt,
            messages: Some(messages_to_send),
            tools: tools_to_send,
            sampling,
        };
        let Some(driver) = self.driver.as_mut() else {
            self.finish_agent_run(state);
            return;
        };
        match driver.send(cmd) {
            Ok(()) => {
                let now = Instant::now();
                self.active_gen = Some(ActiveGen {
                    req_id,
                    first_token_at: None,
                    chunks: 0,
                    last_rate_at: now,
                    chunks_since_rate: 0,
                });
                state.generating = true;
                state.current_tps = 0.0;
                state.telemetry.gen_tps = 0.0;
                state.telemetry.prefill_tps = 0.0;
            }
            Err(err) => {
                state.status_message = format!("Ошибка generate: {err:#}");
                state.push_log(format!("[IPC] error sending generate: {err:#}"));
                self.finish_agent_run(state);
            }
        }
        self.sync_telemetry_cadence(state);
    }

    pub fn cancel_generation(&mut self, state: &mut AppState) {
        if let Some(run) = self.active_run.as_ref() {
            run.cancel.store(true, Ordering::Relaxed);
        }
        state.agent.pending_approval = None;
        if let Some(active) = self.active_gen.as_ref() {
            let req_id = active.req_id;
            if let Some(driver) = self.driver.as_mut() {
                state.push_log(format!("[IPC] -> cancel {{ req_id: {req_id} }}"));
                if let Err(err) = driver.send(UiCommand::Cancel { req_id }) {
                    state.push_log(format!("[IPC] error sending cancel: {err:#}"));
                }
            }
        } else if self.active_run.is_some() {
            // Paused at approval bar or waiting on cancel of a tool call.
            let inflight = self.active_run.as_ref().is_some_and(|r| r.tool_inflight);
            if !inflight {
                self.finish_agent_run(state);
            }
        } else {
            state.generating = false;
        }
        state.telemetry.gen_tps = 0.0;
        state.telemetry.prefill_tps = 0.0;
    }

    pub fn resolve_approval(&mut self, state: &mut AppState, decision: ApprovalDecision) {
        let Some(paused) = self.active_run.as_mut().and_then(|r| r.paused_call.take()) else {
            state.agent.pending_approval = None;
            return;
        };
        state.agent.pending_approval = None;
        match decision {
            ApprovalDecision::AllowOnce => {
                self.spawn_tool_execution(state, paused.call, paused.outside_root);
            }
            ApprovalDecision::AllowInChat => {
                let key = if paused.outside_root {
                    format!("{}:outside_root", paused.call.name)
                } else {
                    paused.call.name.clone()
                };
                state.agent.approved_tools_in_chat.insert(key);
                self.spawn_tool_execution(state, paused.call, paused.outside_root);
            }
            ApprovalDecision::Deny => {
                let step_index = self.active_run.as_ref().map_or(0, |r| r.step_index);
                let msg = if paused.outside_root {
                    "Access outside workspace root was rejected by the user."
                } else {
                    "Tool call rejected by the user."
                };
                let outcome = ToolOutcome {
                    output: msg.into(),
                    is_error: true,
                    duration_ms: 0,
                };
                self.record_tool_outcome(state, step_index, paused.call, outcome);
                self.advance_agent_queue(state);
            }
        }
    }

    fn approval_mode_for_call(&self, state: &AppState, name: &str) -> ApprovalMode {
        if let Some(info) = self.mcp_tools.iter().find(|t| t.qualified_name == name) {
            return state
                .agent
                .mcp_servers
                .iter()
                .find(|s| s.name == info.server_name && s.enabled)
                .map(|s| s.approval_mode)
                .unwrap_or(ApprovalMode::Off);
        }
        state.agent.settings.mode_for_builtin(name)
    }

    fn advance_agent_queue(&mut self, state: &mut AppState) {
        loop {
            let cancelled = self
                .active_run
                .as_ref()
                .is_some_and(|r| r.cancel.load(Ordering::Relaxed));
            if cancelled {
                self.finish_agent_run(state);
                return;
            }
            let next_call = self
                .active_run
                .as_mut()
                .and_then(|r| r.pending_calls.pop_front());
            let Some(call) = next_call else {
                break;
            };
            let mode = self.approval_mode_for_call(state, &call.name);
            let outside_path = call_outside_workspace_path(&call, &state.agent.settings);
            let is_outside = outside_path.is_some();
            let approval_key = if is_outside {
                format!("{}:outside_root", call.name)
            } else {
                call.name.clone()
            };
            let approved_in_chat = state.agent.approved_tools_in_chat.contains(&approval_key);
            match mode {
                ApprovalMode::Off => {
                    let step_index = self.active_run.as_ref().map_or(0, |r| r.step_index);
                    let outcome = ToolOutcome {
                        output: format!("Tool `{}` is disabled by policy.", call.name),
                        is_error: true,
                        duration_ms: 0,
                    };
                    self.record_tool_outcome(state, step_index, call, outcome);
                }
                _ if is_outside && !approved_in_chat => {
                    let target_path = outside_path.unwrap_or_default();
                    state.agent.pending_approval = Some(PendingApprovalView {
                        tool_name: call.name.clone(),
                        args_json: call.arguments.clone(),
                        reason: Some(format!("Путь вне workspace: {target_path}")),
                    });
                    state.agent.active_step_label =
                        format!("Подтверждение вне root: {}", call.name);
                    if let Some(run) = self.active_run.as_mut() {
                        run.paused_call = Some(PausedApproval {
                            call,
                            outside_root: true,
                        });
                    }
                    return;
                }
                ApprovalMode::Ask if !approved_in_chat => {
                    state.agent.pending_approval = Some(PendingApprovalView {
                        tool_name: call.name.clone(),
                        args_json: call.arguments.clone(),
                        reason: None,
                    });
                    state.agent.active_step_label = format!("Ожидает подтверждения: {}", call.name);
                    if let Some(run) = self.active_run.as_mut() {
                        run.paused_call = Some(PausedApproval {
                            call,
                            outside_root: false,
                        });
                    }
                    return;
                }
                ApprovalMode::Auto | ApprovalMode::Ask => {
                    self.spawn_tool_execution(state, call, is_outside);
                    return;
                }
            }
        }

        // All tool calls for this step finished — decide whether to continue or force wrap-up.
        let (should_finish, force_final) = {
            let Some(run) = self.active_run.as_mut() else {
                return;
            };
            if run.final_step_forced {
                (true, false)
            } else if run.step_index + 1 >= run.max_steps
                || run.consecutive_errors >= MAX_CONSECUTIVE_IDENTICAL_ERRORS
            {
                let reason = if run.consecutive_errors >= MAX_CONSECUTIVE_IDENTICAL_ERRORS {
                    "Repeated identical tool errors detected. Do not call more tools; summarize what failed and give your best final answer."
                } else {
                    "Maximum tool step limit reached. Do not call more tools; provide the final answer based on gathered results."
                };
                run.messages_wire.push(WireChatMessage::new("user", reason));
                run.final_step_forced = true;
                run.step_index += 1;
                (false, true)
            } else {
                run.step_index += 1;
                (false, false)
            }
        };

        if should_finish {
            self.finish_agent_run(state);
        } else {
            if force_final {
                state.push_log("[Agent] forcing final answer without tools (step/error limit)");
            }
            self.dispatch_next_llm_turn(state, !force_final);
        }
    }

    fn spawn_tool_execution(
        &mut self,
        state: &mut AppState,
        call: ToolCall,
        allow_outside_root: bool,
    ) {
        let Some(run) = self.active_run.as_mut() else {
            return;
        };
        run.tool_inflight = true;
        let run_id = run.run_id;
        let step_index = run.step_index;
        let cancel = Arc::clone(&run.cancel);
        let settings = state.agent.settings.clone();
        let skills = self.skill_catalog.clone();
        let mcp_target = self
            .mcp_tools
            .iter()
            .find(|t| t.qualified_name == call.name)
            .and_then(|info| {
                self.mcp_clients
                    .get(&info.server_name)
                    .map(|client| (Arc::clone(client), info.remote_name.clone()))
            });

        state.agent.active_step_label = format!("Выполняется {}...", call.name);
        state.push_log(format!(
            "[Agent] executing `{}` (step {})",
            call.name,
            step_index + 1
        ));

        let tx = self.events_tx.clone();
        let ctx = self.ctx.clone();
        let _ = thread::Builder::new()
            .name("nyarness-tool".into())
            .spawn(move || {
                let outcome = if let Some((client, remote_name)) = mcp_target {
                    let started = Instant::now();
                    let args: serde_json::Value = match serde_json::from_str(&call.arguments) {
                        Ok(v) => v,
                        Err(err) => {
                            let _ = tx.send(RuntimeEvent::ToolFinished {
                                run_id,
                                step_index,
                                call,
                                outcome: ToolOutcome {
                                    output: format!("Invalid JSON arguments: {err}"),
                                    is_error: true,
                                    duration_ms: started.elapsed().as_millis() as u64,
                                },
                            });
                            ctx.request_repaint();
                            return;
                        }
                    };
                    let res = match client.lock() {
                        Ok(mut c) => c
                            .call_tool(&remote_name, args, settings.max_output_bytes.max(512))
                            .map_err(|err| format!("{err:#}")),
                        Err(_) => Err("MCP client lock poisoned".into()),
                    };
                    let duration_ms = started.elapsed().as_millis() as u64;
                    match res {
                        Ok(output) => ToolOutcome {
                            output,
                            is_error: false,
                            duration_ms,
                        },
                        Err(err) => ToolOutcome {
                            output: format!("MCP Error: {err}"),
                            is_error: true,
                            duration_ms,
                        },
                    }
                } else {
                    let tag = format!("run{run_id}_step{}", step_index + 1);
                    execute_builtin_with_options(
                        &call,
                        &settings,
                        &skills,
                        &cancel,
                        &tag,
                        allow_outside_root,
                    )
                };
                let _ = tx.send(RuntimeEvent::ToolFinished {
                    run_id,
                    step_index,
                    call,
                    outcome,
                });
                ctx.request_repaint();
            });
    }

    fn record_tool_outcome(
        &mut self,
        state: &mut AppState,
        step_index: usize,
        call: ToolCall,
        outcome: ToolOutcome,
    ) {
        state.push_log(format!(
            "[Agent] `{}` finished (err={}, {} ms, {} bytes)",
            call.name,
            outcome.is_error,
            outcome.duration_ms,
            outcome.output.len()
        ));
        let Some(run) = self.active_run.as_mut() else {
            return;
        };
        if outcome.is_error {
            let preview: String = outcome.output.chars().take(120).collect();
            let sig = format!("{}:{preview}", call.name);
            if sig == run.last_error_sig {
                run.consecutive_errors += 1;
            } else {
                run.last_error_sig = sig;
                run.consecutive_errors = 1;
            }
        } else {
            run.consecutive_errors = 0;
            run.last_error_sig.clear();
        }
        let view = AgentStepView {
            step_index,
            tool_call_id: call.id.clone(),
            tool_name: call.name.clone(),
            args_json: call.arguments.clone(),
            output_text: outcome.output.clone(),
            is_error: outcome.is_error,
            duration_ms: outcome.duration_ms,
            expanded: outcome.is_error,
        };
        run.step_records.push(view.clone());
        if let Some(chat) = state.chats.iter_mut().find(|c| c.id == run.chat_id)
            && let Some(msg) = chat.messages.get_mut(run.msg_idx)
        {
            msg.active_steps_mut().push(view);
        }
        run.messages_wire.push(WireChatMessage::tool_result(
            call.id,
            call.name,
            outcome.output,
        ));
    }

    fn finish_agent_run(&mut self, state: &mut AppState) {
        state.generating = false;
        state.telemetry.gen_tps = 0.0;
        state.telemetry.prefill_tps = 0.0;
        state.agent.pending_approval = None;
        state.agent.active_step_label.clear();
        if let Some(run) = self.active_run.take() {
            self.persist_assistant_message(state, &run);
        }
        self.sync_telemetry_cadence(state);
    }

    pub fn update_fts_search(&mut self, state: &mut AppState) {
        let query = state.chat_search.trim().to_owned();
        if query == state.last_fts_query {
            return;
        }
        state.last_fts_query = query.clone();
        state.fts_hits.clear();
        if query.is_empty() {
            return;
        }
        let Some(db) = &self.db else {
            return;
        };
        match db.search_messages(&query, 30) {
            Ok(hits) => {
                state.fts_hits = hits
                    .into_iter()
                    .map(|hit| FtsHitView {
                        conversation_id: hit.message.conversation_id,
                        snippet: hit.snippet,
                    })
                    .collect();
            }
            Err(err) => {
                state.push_log(format!("[SQLite] FTS search error: {err:#}"));
            }
        }
    }

    pub fn poll(&mut self, state: &mut AppState) {
        // 1. Drain latest hardware telemetry snapshots.
        while let Ok(snapshot) = self.telemetry_rx.try_recv() {
            apply_hardware_snapshot(state, snapshot);
        }

        // 2. Pull any new worker stderr lines into the IPC console.
        if let Some(buffer) = &self.stderr_logs {
            let lines = buffer.since(self.stderr_seq);
            for line in lines {
                self.stderr_seq = line.seq.wrapping_add(1);
                state.push_log(format!("[{}] {}", line.level, line.text));
            }
        }

        // 3. Drain all pending runtime events (worker IPC + GGUF inspections).
        loop {
            match self.events_rx.try_recv() {
                Ok(RuntimeEvent::Worker { driver_gen, event }) => {
                    if driver_gen == self.driver_gen {
                        self.handle_worker_event(state, event);
                    }
                }
                Ok(RuntimeEvent::GgufInspected { path, result }) => {
                    self.handle_gguf_inspected(state, path, result);
                }
                Ok(RuntimeEvent::McpConnected { name, result }) => {
                    self.handle_mcp_connected(state, name, result);
                }
                Ok(RuntimeEvent::ToolFinished {
                    run_id,
                    step_index,
                    call,
                    outcome,
                }) => {
                    if self.active_run.as_ref().map(|r| r.run_id) == Some(run_id) {
                        if let Some(run) = self.active_run.as_mut() {
                            run.tool_inflight = false;
                        }
                        self.record_tool_outcome(state, step_index, call, outcome);
                        self.advance_agent_queue(state);
                    }
                }
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
            }
        }

        // 4. Refresh FTS5 search if query text changed.
        self.update_fts_search(state);
        self.sync_telemetry_cadence(state);
    }

    fn handle_mcp_connected(
        &mut self,
        state: &mut AppState,
        name: String,
        result: Result<(McpClient, Vec<McpToolInfo>), String>,
    ) {
        self.mcp_tools.retain(|t| t.server_name != name);
        match result {
            Ok((client, tools)) => {
                let tool_names: Vec<String> =
                    tools.iter().map(|t| t.qualified_name.clone()).collect();
                let count = tool_names.len();
                self.mcp_clients
                    .insert(name.clone(), Arc::new(Mutex::new(client)));
                self.mcp_tools.extend(tools);
                if let Some(srv) = state.agent.mcp_servers.iter_mut().find(|s| s.name == name) {
                    srv.status = format!("подключён · {count} инстр.");
                    srv.tool_names = tool_names;
                }
                state.push_log(format!("[MCP] connected `{name}` ({count} tools)"));
            }
            Err(err) => {
                self.mcp_clients.remove(&name);
                if let Some(srv) = state.agent.mcp_servers.iter_mut().find(|s| s.name == name) {
                    srv.status = format!("ошибка: {err}");
                    srv.tool_names.clear();
                }
                state.push_log(format!("[MCP] error connecting `{name}`: {err}"));
            }
        }
    }

    fn sync_telemetry_cadence(&self, state: &AppState) {
        let fast = state.loading_progress.is_some() || state.generating;
        self.telemetry_fast.store(fast, Ordering::Relaxed);
    }

    fn handle_gguf_inspected(
        &mut self,
        state: &mut AppState,
        path: PathBuf,
        result: Result<gguf_inspector::GgufSummary, String>,
    ) {
        self.inspect_inflight = self.inspect_inflight.saturating_sub(1);
        state.inspect_busy = self.inspect_inflight > 0;

        let summary = match result {
            Ok(summary) => summary,
            Err(err) => {
                state.status_message = format!("Ошибка GGUF: {err}");
                state.push_log(format!("[GGUF] error parsing {}: {err}", path.display()));
                return;
            }
        };

        let gguf = GgufModelData::from_summary(path.clone(), summary);
        let fingerprint = gguf.fingerprint.clone();
        let display_name = gguf.display_name();
        let layers = gguf.layers.len();
        let is_moe = gguf.is_moe();
        let split_info = match (gguf.summary.split_no, gguf.summary.split_count) {
            (Some(no), Some(count)) if count > 1 => {
                format!(", shard {no}/{count} (partial weights)")
            }
            _ => String::new(),
        };
        state.push_log(format!(
            "[GGUF] parsed {display_name}: {layers} blocks, arch={}, kv_heads={}, moe={is_moe}, fp={fingerprint}{split_info}",
            gguf.summary.architecture, gguf.summary.head_count_kv
        ));
        if let Some(caveat) = gguf.kv_caveat {
            state.push_log(format!("[GGUF] caveat: {caveat}"));
        }

        let spec = ModelSpec::from_gguf(gguf);
        let idx = if let Some(existing) = state
            .models
            .iter()
            .position(|m| m.path.as_deref() == Some(path.as_path()))
        {
            state.models[existing] = spec;
            existing
        } else {
            state.models.push(spec);
            state.models.len() - 1
        };

        state.model_idx = idx;
        state.gpu_layers = state.gpu_layers.min(layers);
        state.moe_cpu_layers.clear();
        state.status_message.clear();

        // Restore saved preset keyed by content fingerprint if present.
        if let Some(db) = &self.db {
            match db.get_model_preset(&fingerprint) {
                Ok(Some(preset)) => {
                    state.n_ctx = preset.load_config.n_ctx.clamp(512, 131_072);
                    state.gpu_layers =
                        (preset.load_config.n_gpu_layers.max(0) as usize).min(layers);
                    state.kv_quant = KvQuant::from_protocol_name(&preset.load_config.kv_type_k);
                    state.moe_cpu_layers =
                        parse_moe_overrides(&preset.load_config.tensor_overrides);
                    if preset.sampling.max_tokens > 0 {
                        state.max_tokens = preset.sampling.max_tokens;
                    }
                    state.reasoning_effort =
                        ReasoningEffort::from_protocol(preset.sampling.reasoning_effort.as_deref());
                    state.push_log(format!(
                        "[SQLite] restored preset for fp={fingerprint} (ngl={}, ctx={}, kv={})",
                        state.gpu_layers,
                        state.n_ctx,
                        state.kv_quant.label()
                    ));
                    // Update last_path if file moved.
                    if preset.last_path != path.to_string_lossy() {
                        let mut updated = preset;
                        updated.last_path = path.to_string_lossy().into_owned();
                        let _ = db.save_model_preset(&updated);
                    }
                }
                Ok(None) => {
                    let mut cfg = LoadConfig::new(path.to_string_lossy().into_owned());
                    cfg.n_ctx = state.n_ctx;
                    cfg.n_gpu_layers = state.gpu_layers as i32;
                    let kv = state.kv_quant.protocol_name().to_owned();
                    cfg.kv_type_k = kv.clone();
                    cfg.kv_type_v = kv;
                    self.save_current_preset(state, cfg);
                }
                Err(err) => {
                    state.push_log(format!("[SQLite] error loading preset: {err:#}"));
                }
            }
            self.refresh_calibrations(state, &fingerprint);
        }
    }

    fn save_current_preset(&self, state: &mut AppState, cfg: LoadConfig) {
        let Some(db) = &self.db else {
            return;
        };
        let Some(model) = state.current_model() else {
            return;
        };
        let Some(gguf) = &model.gguf else {
            return;
        };
        let preset = ModelPreset {
            model_fingerprint: gguf.fingerprint.clone(),
            display_name: model.name.clone(),
            last_path: gguf.path.to_string_lossy().into_owned(),
            load_config: cfg,
            sampling: state.active_sampling_params(),
        };
        if let Err(err) = db.save_model_preset(&preset) {
            state.push_log(format!("[SQLite] error saving preset: {err:#}"));
        }
    }

    fn refresh_calibrations(&self, state: &mut AppState, fingerprint: &str) {
        let Some(db) = &self.db else {
            return;
        };
        match db.recent_calibrations(fingerprint, 3) {
            Ok(rows) => {
                let model_label = state
                    .current_model()
                    .map(|m| m.name.clone())
                    .unwrap_or_else(|| fingerprint.to_owned());
                state.telemetry.calibrations = rows
                    .into_iter()
                    .map(|row| calibration_to_entry(&model_label, row))
                    .collect();
            }
            Err(err) => {
                state.push_log(format!("[SQLite] error loading calibrations: {err:#}"));
            }
        }
    }

    fn handle_worker_event(&mut self, state: &mut AppState, event: WorkerEvent) {
        match event {
            WorkerEvent::Capabilities {
                backend,
                version,
                devices,
                supports_tensor_override,
                supports_kv_quant,
                supports_tools,
            } => {
                state.push_log(format!(
                    "[IPC] <- capabilities: backend={backend} v{version}, devices={}, -ot={supports_tensor_override}, kv_quant={supports_kv_quant}, tools={supports_tools}",
                    devices.len()
                ));
                state.capabilities = Some(CapabilitiesView {
                    backend,
                    version,
                    device_names: devices.into_iter().map(|d| d.name).collect(),
                    supports_tensor_override,
                    supports_kv_quant,
                    supports_tools,
                });
            }
            WorkerEvent::LoadProgress {
                req_id,
                progress,
                stage,
            } => {
                if self
                    .active_load
                    .as_ref()
                    .is_some_and(|m| m.req_id == req_id)
                {
                    state.loading_progress = Some(progress.clamp(0.0, 1.0));
                    state.loading_stage = stage;
                }
            }
            WorkerEvent::Loaded {
                req_id,
                placement,
                load_ms,
            } => {
                let meta = self.active_load.take().filter(|m| m.req_id == req_id);
                if meta.is_none() && state.loading_progress.is_none() {
                    return;
                }
                let view = PlacementView::from_protocol(&placement);
                let exact = placement.exact_from_backend;
                state.push_log(format!(
                    "[IPC] <- loaded ({load_ms} ms): offloaded {}/{}, vram={:.2}G, ram={:.2}G, exact={exact}",
                    placement.offloaded_layers,
                    placement.total_layers,
                    view.vram_total(),
                    view.ram_total()
                ));
                state.loading_progress = None;
                state.loading_stage.clear();
                state.model_loaded = true;
                if state.current_backend() == Some(BACKEND_OPENAI) {
                    state.remote_loaded_model = Some(state.openai_settings.model.clone());
                } else {
                    state.remote_loaded_model = None;
                }

                // Record real memory calibrations only when the backend reported exact figures.
                if let Some(meta) = meta
                    && exact
                    && !meta.model_fingerprint.is_empty()
                    && let Some(db) = &self.db
                {
                    let actual_vram = (view.vram_total() as f64 * GIB) as u64;
                    let actual_ram = (view.ram_total() as f64 * GIB) as u64;
                    let compute_vram = (view.vram_compute_gib as f64 * GIB) as u64;
                    let row = NewMemoryCalibration {
                        model_fingerprint: meta.model_fingerprint.clone(),
                        backend: meta.backend,
                        gpu_name: meta.gpu_name,
                        n_ctx: meta.n_ctx,
                        n_gpu_layers: meta.n_gpu_layers,
                        kv_type_k: meta.kv_type_k,
                        kv_type_v: meta.kv_type_v,
                        overrides_hash: meta.overrides_hash,
                        predicted_vram_bytes: meta.predicted_vram_bytes,
                        actual_vram_bytes: actual_vram,
                        predicted_ram_bytes: meta.predicted_ram_bytes,
                        actual_ram_bytes: actual_ram,
                        compute_vram_bytes: compute_vram,
                        measured_at: now_unix(),
                    };
                    match db.insert_memory_calibration(&row) {
                        Ok(_) => self.refresh_calibrations(state, &meta.model_fingerprint),
                        Err(err) => {
                            state.push_log(format!("[SQLite] error saving calibration: {err:#}"));
                        }
                    }
                }
                state.active_placement = Some(view);
            }
            WorkerEvent::Unloaded { req_id } => {
                if self.active_unload_req == Some(req_id) {
                    self.active_unload_req = None;
                }
                state.model_loaded = false;
                state.active_placement = None;
                state.baseline_vram_used_gib = None;
                state.baseline_ram_used_gib = None;
                state.remote_loaded_model = None;
                state.loading_progress = None;
                state.loading_stage.clear();
                state.push_log(format!("[IPC] <- unloaded (req_id={req_id})"));
            }
            WorkerEvent::ReasoningToken { req_id, text } => {
                self.append_stream_piece(state, req_id, &text, true);
            }
            WorkerEvent::Token { req_id, text } => {
                self.append_stream_piece(state, req_id, &text, false);
            }
            WorkerEvent::ToolCalls { req_id, calls } => {
                if self.active_gen.as_ref().map(|a| a.req_id) != Some(req_id) {
                    return;
                }
                state.push_log(format!(
                    "[IPC] <- tool_calls (req_id={req_id}, count={})",
                    calls.len()
                ));
                if let Some(run) = self.active_run.as_mut() {
                    run.step_calls.extend(calls);
                }
            }
            WorkerEvent::GenerationStats {
                req_id,
                prompt_tokens,
                prompt_ms,
                eval_tokens,
                eval_ms,
                kv_used_tokens,
                stop_reason,
            } => {
                // Ignore stale cancelled stats delivered after UnloadModel or a new request.
                if self.active_gen.as_ref().map(|a| a.req_id) != Some(req_id) {
                    state.push_log(format!(
                        "[IPC] <- generation_stats (late req_id={req_id}, reason={stop_reason})"
                    ));
                    return;
                }
                let _ = self.active_gen.take();
                state.telemetry.gen_tps = 0.0;
                state.telemetry.prefill_tps = 0.0;

                // Protect against eval_ms == 0.0 (e.g. non-streaming JSON fallback from OpenAI).
                let eval_tps = if eval_ms > 0.0 && eval_tokens > 0 {
                    (eval_tokens as f64 / (eval_ms / 1000.0)) as f32
                } else {
                    0.0
                };
                let prefill_tps = if prompt_ms > 0.0 && prompt_tokens > 0 {
                    (prompt_tokens as f64 / (prompt_ms / 1000.0)) as f32
                } else {
                    0.0
                };
                if eval_tps > 0.0 {
                    state.current_tps = eval_tps;
                    state.telemetry.push_gen(eval_tps);
                }
                state.telemetry.push_gen(0.0);
                if prefill_tps > 0.0 {
                    state.telemetry.last_prefill_tps = prefill_tps;
                    state.telemetry.push_prefill(prefill_tps);
                }
                state.telemetry.push_prefill(0.0);

                state.push_log(format!(
                    "[IPC] <- generation_stats: reason={stop_reason}, prompt={prompt_tokens} ({prompt_ms:.1}ms), eval={eval_tokens} ({eval_ms:.1}ms), kv={kv_used_tokens}"
                ));

                let mut continue_with_tools = false;
                if let Some(run) = self.active_run.as_mut() {
                    run.total_prompt_tokens = run.total_prompt_tokens.saturating_add(prompt_tokens);
                    run.total_eval_tokens = run.total_eval_tokens.saturating_add(eval_tokens);
                    if eval_tps > 0.0 {
                        run.last_eval_tps = eval_tps;
                    }
                    if prefill_tps > 0.0 {
                        run.last_prefill_tps = prefill_tps;
                    }
                    let cancelled =
                        stop_reason == "cancelled" || run.cancel.load(Ordering::Relaxed);
                    if !cancelled
                        && (stop_reason == "tool_calls" || !run.step_calls.is_empty())
                        && !run.step_calls.is_empty()
                    {
                        let calls = std::mem::take(&mut run.step_calls);
                        let step_text = std::mem::take(&mut run.step_text);
                        run.messages_wire
                            .push(WireChatMessage::assistant_tool_calls(
                                step_text,
                                calls.clone(),
                            ));
                        run.pending_calls.extend(calls);
                        continue_with_tools = true;
                    }
                }

                if continue_with_tools {
                    self.advance_agent_queue(state);
                } else {
                    self.finish_agent_run(state);
                }
            }
            WorkerEvent::Log { level, text } => {
                state.push_log(format!("[worker:{level}] {text}"));
            }
            WorkerEvent::Error {
                req_id,
                code,
                message,
            } => {
                state.push_log(format!(
                    "[IPC] error (req_id={req_id:?}, code={code}): {message}"
                ));
                state.status_message = format!("Ошибка [{code}]: {message}");

                if let Some(id) = req_id {
                    if self.active_load.as_ref().is_some_and(|m| m.req_id == id) {
                        self.active_load = None;
                        state.loading_progress = None;
                        state.loading_stage.clear();
                        state.baseline_vram_used_gib = None;
                        state.baseline_ram_used_gib = None;
                        state.show_logs = true;
                    }
                    if self.active_unload_req == Some(id) {
                        self.active_unload_req = None;
                    }
                    if self.active_gen.as_ref().is_some_and(|a| a.req_id == id) {
                        let active = self.active_gen.take().unwrap();
                        if let Some(run) = self.active_run.as_mut() {
                            run.total_eval_tokens =
                                run.total_eval_tokens.saturating_add(active.chunks);
                        }
                        self.finish_agent_run(state);
                    }
                } else if code == "worker_exited" {
                    self.active_load = None;
                    self.active_unload_req = None;
                    if let Some(active) = self.active_gen.take()
                        && let Some(run) = self.active_run.as_mut()
                    {
                        run.total_eval_tokens = run.total_eval_tokens.saturating_add(active.chunks);
                    }
                    self.finish_agent_run(state);
                    state.loading_progress = None;
                    state.loading_stage.clear();
                    state.model_loaded = false;
                    state.active_placement = None;
                    state.baseline_vram_used_gib = None;
                    state.baseline_ram_used_gib = None;
                    state.telemetry.gen_tps = 0.0;
                    state.telemetry.prefill_tps = 0.0;
                    let _ = self.telemetry_tx.try_send(TelemetryCmd::SetWorkerPid(None));
                }
            }
        }
    }

    fn append_stream_piece(
        &mut self,
        state: &mut AppState,
        req_id: u64,
        text: &str,
        is_reasoning: bool,
    ) {
        let Some(active) = self.active_gen.as_mut() else {
            return;
        };
        if active.req_id != req_id {
            return;
        }
        let now = Instant::now();
        if active.first_token_at.is_none() {
            active.first_token_at = Some(now);
            active.last_rate_at = now;
        }
        active.chunks = active.chunks.saturating_add(1);
        active.chunks_since_rate = active.chunks_since_rate.saturating_add(1);

        let elapsed_since_rate = now.duration_since(active.last_rate_at).as_secs_f64();
        let mut pushed_rate = None;
        if elapsed_since_rate * 1000.0 >= RATE_UPDATE_INTERVAL_MS as f64 {
            let tps = (active.chunks_since_rate as f64 / elapsed_since_rate) as f32;
            active.last_rate_at = now;
            active.chunks_since_rate = 0;
            pushed_rate = Some(tps);
        }

        let chunks = active.chunks;
        let (chat_id, msg_idx, need_sep) = {
            let Some(run) = self.active_run.as_mut() else {
                return;
            };
            let need_sep = !is_reasoning && !run.step_has_text && run.step_index > 0;
            if !is_reasoning && !text.is_empty() {
                run.step_text.push_str(text);
                run.step_has_text = true;
            }
            (run.chat_id, run.msg_idx, need_sep)
        };
        if let Some(chat) = state.chats.iter_mut().find(|c| c.id == chat_id)
            && let Some(msg) = chat.messages.get_mut(msg_idx)
        {
            if is_reasoning {
                while msg.reasoning_branches.len() <= msg.active_branch {
                    msg.reasoning_branches.push(String::new());
                }
                msg.reasoning_branches[msg.active_branch].push_str(text);
                if msg.active_text().is_empty() {
                    msg.show_reasoning = true;
                }
            } else if let Some(branch) = msg.branches.get_mut(msg.active_branch) {
                if need_sep && !branch.is_empty() && !branch.ends_with('\n') {
                    branch.push_str("\n\n");
                }
                branch.push_str(text);
            }
            msg.tokens = chunks;
        }
        if let Some(tps) = pushed_rate {
            state.current_tps = tps;
            state.telemetry.gen_tps = tps;
            state.telemetry.push_gen(tps);
        }
    }

    fn persist_assistant_message(&self, state: &mut AppState, run: &ActiveAgentRun) {
        let Some(chat) = state.chats.iter_mut().find(|c| c.id == run.chat_id) else {
            return;
        };
        let conv_db_id = chat.db_id;
        let Some(msg) = chat.messages.get_mut(run.msg_idx) else {
            return;
        };
        let eval_tps = run.last_eval_tps;
        let prefill_tps = run.last_prefill_tps;
        let prompt_tokens = run.total_prompt_tokens;
        let eval_tokens = run.total_eval_tokens;
        msg.tps = eval_tps;
        msg.prefill_tps = prefill_tps;
        msg.tokens = eval_tokens;
        let answer = msg.active_text().to_owned();
        let reasoning = msg.active_reasoning().to_owned();
        let content = if reasoning.trim().is_empty() {
            answer
        } else if answer.is_empty() {
            format!("<think>\n{reasoning}\n</think>")
        } else {
            format!("<think>\n{reasoning}\n</think>\n{answer}")
        };
        if let Some(slot) = msg.branch_stats.get_mut(msg.active_branch) {
            *slot = (eval_tps, prefill_tps, eval_tokens);
        }

        if content.is_empty() && run.step_records.is_empty() {
            return;
        }
        let Some(db) = &self.db else {
            return;
        };
        let Some(conv_id) = conv_db_id else {
            return;
        };
        let new_msg = NewMessage::new(conv_id, run.parent_db_id, Role::Assistant, content)
            .with_stats(
                run.model_name.clone(),
                prompt_tokens,
                eval_tokens,
                f64::from(eval_tps),
            );
        match db.add_message(&new_msg) {
            Ok(saved) => {
                msg.db_id = Some(saved.id);
                if msg.branch_ids.len() == msg.active_branch {
                    msg.branch_ids.push(saved.id);
                } else if let Some(slot) = msg.branch_ids.get_mut(msg.active_branch) {
                    *slot = saved.id;
                }
                for step in &run.step_records {
                    if let Err(err) = db.add_agent_step(
                        saved.id,
                        step.step_index,
                        &step.tool_call_id,
                        &step.tool_name,
                        &step.args_json,
                        &step.output_text,
                        step.is_error,
                        step.duration_ms,
                    ) {
                        state.push_log(format!("[SQLite] error saving agent step: {err:#}"));
                    }
                }
            }
            Err(err) => {
                state.push_log(format!("[SQLite] error saving assistant message: {err:#}"));
            }
        }
    }
}

impl Drop for LiveRuntime {
    fn drop(&mut self) {
        let _ = self.telemetry_tx.try_send(TelemetryCmd::Shutdown);
        if let Some(handle) = self.telemetry_thread.take() {
            let _ = handle.join();
        }
        // `self.driver` drops here; `WorkerProcess::drop` reaps off-thread without stalling UI.
    }
}

fn spawn_telemetry_thread(
    ctx: Context,
    cmd_rx: Receiver<TelemetryCmd>,
    hw_tx: Sender<HardwareSnapshot>,
    fast: Arc<AtomicBool>,
) -> Option<JoinHandle<()>> {
    thread::Builder::new()
        .name("nyarness-telemetry".into())
        .spawn(move || {
            let Ok(mut sampler) = TelemetrySampler::new() else {
                return;
            };
            // Send an initial sample right away so RAM/VRAM capacities are populated at startup.
            let _ = hw_tx.try_send(sampler.sample());
            ctx.request_repaint();

            loop {
                let wait_ms = if fast.load(Ordering::Relaxed) {
                    TELEMETRY_FAST_MS
                } else {
                    TELEMETRY_IDLE_MS
                };
                match cmd_rx.recv_timeout(Duration::from_millis(wait_ms)) {
                    Ok(TelemetryCmd::SetWorkerPid(pid)) => {
                        sampler.set_worker_pid(pid);
                        continue;
                    }
                    Ok(TelemetryCmd::Shutdown)
                    | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                        break;
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                }
                let snapshot = sampler.sample();
                let _ = hw_tx.try_send(snapshot);
                ctx.request_repaint();
            }
        })
        .ok()
}

fn spawn_event_pump(
    ctx: Context,
    driver_gen: u64,
    rx: Receiver<WorkerEvent>,
    tx: Sender<RuntimeEvent>,
) {
    let _ = thread::Builder::new()
        .name(format!("nyarness-ipc-{driver_gen}"))
        .spawn(move || {
            while let Ok(event) = rx.recv() {
                if tx.send(RuntimeEvent::Worker { driver_gen, event }).is_err() {
                    break;
                }
                ctx.request_repaint();
            }
        });
}

fn apply_hardware_snapshot(state: &mut AppState, snap: HardwareSnapshot) {
    let t = &mut state.telemetry;
    t.has_live_hw = true;
    t.cpu_util_pct = snap.cpu_util_pct;
    t.ram_total_gib = (snap.ram_total as f64 / GIB) as f32;
    t.ram_used_gib = (snap.ram_used as f64 / GIB) as f32;
    t.ram_available_gib = (snap.ram_available as f64 / GIB) as f32;
    t.worker_rss_gib = snap.worker_rss.map(|b| (b as f64 / GIB) as f32);
    state.ram_cap_gib = t.ram_total_gib;

    // Prefer a discrete GPU; otherwise fall back to the first reported adapter.
    let gpu = snap
        .gpus
        .iter()
        .find(|g| !g.is_unified)
        .or_else(|| snap.gpus.first());
    if let Some(gpu) = gpu {
        t.has_live_gpu = true;
        t.gpu_is_unified = gpu.is_unified;
        t.gpu_label = gpu.name.clone();
        state.live_hw_gpu_name = gpu.name.clone();
        t.vram_total_gib = (gpu.vram_total > 0).then(|| (gpu.vram_total as f64 / GIB) as f32);
        t.vram_used_gib = gpu.vram_used.map(|b| (b as f64 / GIB) as f32);
        t.vram_worker_gib = gpu.vram_worker_used.map(|b| (b as f64 / GIB) as f32);
        t.shared_total_gib = (gpu.shared_total > 0).then(|| (gpu.shared_total as f64 / GIB) as f32);
        t.shared_used_gib = gpu.shared_used.map(|b| (b as f64 / GIB) as f32);
        t.gpu_util_opt = gpu.util_pct;
        t.temp_c_opt = gpu.temp_c;
        t.power_w_opt = gpu.power_w;
        t.gpu_util_pct = gpu.util_pct.unwrap_or(0) as f32;
        t.temp_c = gpu.temp_c.unwrap_or(0) as f32;
        t.power_w = gpu.power_w.unwrap_or(0.0);
        // Never treat unified GPU carve-out as separate VRAM added to RAM.
        state.vram_cap_gib = if gpu.is_unified {
            0.0
        } else {
            (gpu.vram_total as f64 / GIB) as f32
        };
    } else {
        t.has_live_gpu = false;
        t.gpu_is_unified = false;
        t.gpu_label = "CPU only".into();
        state.live_hw_gpu_name.clear();
        t.vram_total_gib = None;
        t.vram_used_gib = None;
        t.vram_worker_gib = None;
        t.shared_total_gib = None;
        t.shared_used_gib = None;
        t.gpu_util_opt = None;
        t.temp_c_opt = None;
        t.power_w_opt = None;
        state.vram_cap_gib = 0.0;
    }
}

fn default_db_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    if let Some(appdata) = std::env::var_os("APPDATA") {
        return PathBuf::from(appdata).join("NyArness").join("nyarness.db");
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
            return PathBuf::from(xdg).join("nyarness").join("nyarness.db");
        }
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("nyarness")
                .join("nyarness.db");
        }
    }
    PathBuf::from("nyarness.db")
}

fn find_worker_binary(name: &str) -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_owned()
    };
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(&exe_name);
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(&exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn parse_moe_overrides(overrides: &[TensorOverride]) -> HashSet<usize> {
    let mut out = HashSet::new();
    for ov in overrides {
        if !ov.device.eq_ignore_ascii_case("CPU") {
            continue;
        }
        if let Some(rest) = ov.pattern.strip_prefix(r"blk\.")
            && let Some((num, tail)) = rest.split_once(r"\.")
            && tail.contains("_exps")
            && let Ok(idx) = num.parse::<usize>()
        {
            out.insert(idx);
        }
    }
    out
}

fn flatten_wire_to_prompt(wire: &[WireChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in wire {
        let label = match msg.role.as_str() {
            "system" => "System",
            "assistant" => "Assistant",
            "tool" => "Tool",
            _ => "User",
        };
        prompt.push_str(label);
        prompt.push_str(": ");
        prompt.push_str(&msg.content);
        prompt.push_str("\n\n");
    }
    prompt.push_str("Assistant:");
    prompt
}

fn build_prompt_and_messages(
    chat: &ChatThread,
    system_prompt: &str,
    up_to_exclusive: usize,
    inline_max_bytes: usize,
) -> (String, Vec<WireChatMessage>) {
    let mut wire = Vec::new();
    if !system_prompt.trim().is_empty() {
        wire.push(WireChatMessage::new("system", system_prompt.trim()));
    }
    for msg in chat.messages.iter().take(up_to_exclusive) {
        let mut content = msg.active_text().to_owned();
        if msg.is_user && !msg.attachments.is_empty() {
            for att in &msg.attachments {
                let encoded = format_attachment_context(
                    &att.path,
                    &att.name,
                    att.size_bytes,
                    inline_max_bytes,
                );
                if !content.is_empty() {
                    content.push_str("\n\n");
                }
                content.push_str(&encoded);
            }
        }
        if content.is_empty() {
            continue;
        }
        let role = if msg.is_user { "user" } else { "assistant" };
        wire.push(WireChatMessage::new(role, content));
    }
    let prompt = flatten_wire_to_prompt(&wire);
    (prompt, wire)
}

fn load_thread_from_db(db: &Storage, ui_id: usize, conv: &Conversation) -> ChatThread {
    let mut thread = ChatThread::new(ui_id, &conv.title, format_unix_short(conv.updated_at));
    thread.db_id = Some(conv.id);
    thread.system_prompt = conv.system_prompt.clone();
    append_descendants_from_db(db, conv.id, None, &mut thread.messages);
    thread
}

fn append_descendants_from_db(
    db: &Storage,
    conv_id: i64,
    mut parent_id: Option<i64>,
    out: &mut Vec<ChatMessage>,
) {
    let mut attach_by_msg: HashMap<i64, Vec<AttachmentItem>> = HashMap::new();
    if let Ok(rows) = db.list_attachments(conv_id) {
        for row in rows {
            if let Some(mid) = row.message_id {
                attach_by_msg
                    .entry(mid)
                    .or_default()
                    .push(attachment_from_row(row));
            }
        }
    }
    loop {
        let Ok(children) = db.children_of(conv_id, parent_id) else {
            break;
        };
        if children.is_empty() {
            break;
        }
        let active_idx = children.len() - 1;
        let active = &children[active_idx];
        let is_user = active.role == Role::User;
        let mut branches = Vec::with_capacity(children.len());
        let mut reasoning_branches = Vec::with_capacity(children.len());
        let mut step_branches = Vec::with_capacity(children.len());
        for m in &children {
            if is_user {
                branches.push(m.content.clone());
                reasoning_branches.push(String::new());
                step_branches.push(Vec::new());
            } else {
                let (thought, answer) = split_think_tags(&m.content);
                reasoning_branches.push(thought);
                branches.push(answer);
                let steps = db
                    .list_agent_steps(m.id)
                    .unwrap_or_default()
                    .into_iter()
                    .map(step_from_row)
                    .collect();
                step_branches.push(steps);
            }
        }
        let attachments = if is_user {
            attach_by_msg.remove(&active.id).unwrap_or_default()
        } else {
            Vec::new()
        };
        let branch_ids: Vec<i64> = children.iter().map(|m| m.id).collect();
        let branch_stats: Vec<(f32, f32, u32)> = children
            .iter()
            .map(|m| {
                (
                    m.eval_tps.unwrap_or(0.0) as f32,
                    0.0,
                    m.eval_tokens.unwrap_or(0),
                )
            })
            .collect();
        let (tps, prefill_tps, tokens) = branch_stats[active_idx];
        out.push(ChatMessage {
            is_user,
            branches,
            reasoning_branches,
            step_branches,
            attachments,
            show_reasoning: false,
            active_branch: active_idx,
            tps,
            prefill_tps,
            tokens,
            db_id: Some(active.id),
            parent_db_id: parent_id,
            branch_ids,
            branch_stats,
        });
        parent_id = Some(active.id);
    }
}

fn attachment_from_row(row: AttachmentRow) -> AttachmentItem {
    AttachmentItem {
        path: row.path,
        name: row.name,
        size_bytes: row.size_bytes,
        mime_hint: row.mime_hint,
    }
}

fn step_from_row(row: AgentStepRow) -> AgentStepView {
    AgentStepView {
        step_index: row.step_index.max(0) as usize,
        tool_call_id: row.tool_call_id,
        tool_name: row.tool_name,
        args_json: row.args_json,
        output_text: row.output_text,
        is_error: row.is_error,
        duration_ms: row.duration_ms,
        expanded: false,
    }
}

fn calibration_to_entry(model_label: &str, row: MemoryCalibration) -> CalibrationEntry {
    CalibrationEntry {
        model: model_label.to_owned(),
        ctx: row.n_ctx,
        ngl: row.n_gpu_layers.max(0) as usize,
        delta_compute_mib: (row.compute_vram_bytes as f64 / MIB).round() as i32,
    }
}

fn auto_title(text: &str) -> String {
    let single = text.lines().next().unwrap_or("").trim();
    let mut chars = single.chars();
    let short: String = chars.by_ref().take(42).collect();
    if chars.next().is_some() {
        format!("{short}...")
    } else if short.is_empty() {
        "Новый чат".into()
    } else {
        short
    }
}

fn format_unix_short(ts: i64) -> String {
    if ts <= 0 {
        return "—".into();
    }
    let secs_in_day = ts.rem_euclid(86_400);
    let h = secs_in_day / 3600;
    let m = (secs_in_day % 3600) / 60;
    format!("{h:02}:{m:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_moe_overrides_back_to_layer_indices() {
        let overrides = build_moe_overrides(&HashSet::from([0, 7, 23]));
        let parsed = parse_moe_overrides(&overrides);
        assert_eq!(parsed, HashSet::from([0, 7, 23]));
    }

    #[test]
    fn builds_structured_messages_with_system_role() {
        let mut chat = ChatThread::new(0, "Test", "now");
        chat.messages.push(ChatMessage::user("hello"));
        chat.messages
            .push(ChatMessage::assistant("hi", 10.0, 20.0, 1));
        chat.messages.push(ChatMessage::user("next"));
        chat.messages.push(ChatMessage::assistant_pending());

        let (prompt, messages) = build_prompt_and_messages(&chat, "Be concise.", 3, 8192);
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[0].content, "Be concise.");
        assert_eq!(messages[1].role, "user");
        assert_eq!(messages[2].role, "assistant");
        assert_eq!(messages[3].role, "user");
        assert!(prompt.contains("System: Be concise."));
        assert!(prompt.ends_with("Assistant:"));
    }

    #[test]
    fn sql_branch_reload_restores_siblings_and_descendants() {
        let db = Storage::open_in_memory().unwrap();
        let conv = db.create_conversation("Branch test", "", 100).unwrap();
        let u1 = db
            .add_message(&NewMessage::new(conv.id, None, Role::User, "q1"))
            .unwrap();
        let a1 = db
            .add_message(&NewMessage::new(
                conv.id,
                Some(u1.id),
                Role::Assistant,
                "old",
            ))
            .unwrap();
        let _u2_old = db
            .add_message(&NewMessage::new(
                conv.id,
                Some(a1.id),
                Role::User,
                "followup-old",
            ))
            .unwrap();
        let a2 = db
            .add_message(&NewMessage::new(
                conv.id,
                Some(u1.id),
                Role::Assistant,
                "new",
            ))
            .unwrap();

        let thread = load_thread_from_db(&db, 0, &conv);
        assert_eq!(thread.messages.len(), 2);
        assert_eq!(thread.messages[1].branches, vec!["old", "new"]);
        assert_eq!(thread.messages[1].active_branch, 1);
        assert_eq!(thread.messages[1].db_id, Some(a2.id));
    }

    #[test]
    fn auto_title_truncates_cleanly() {
        assert_eq!(auto_title("Short title"), "Short title");
        let long = "a".repeat(60);
        let titled = auto_title(&long);
        assert!(titled.ends_with("..."));
        assert!(titled.chars().count() == 45);
    }
}
