//! NyArness desktop GUI: eframe/egui client with a custom Windows 98 window chrome.
//!
//! Normal builds wire real `gguf-inspector`, `hw-telemetry`, `storage-sqlite`,
//! `worker-host` (`worker-mock`) and `backend-openai`, with no canned demo content.
//! The self-contained mock workspace used for UI review lives behind the non-default
//! `demo` feature (`cargo run -p app-gui --features demo`).
//!
//! The OS window decorations are disabled (`with_decorations(false)`); the title bar,
//! caption buttons, 2px bevel frame and 8-way resize handles are drawn by `window_chrome`.
//! On Windows 11, DWM corner rounding is disabled at startup with `DWMWCP_DONOTROUND`.

#[cfg(not(feature = "demo"))]
mod agent_helpers;
mod model_meta;
mod panels;
#[cfg(not(feature = "demo"))]
mod runtime;
mod state;
mod win98;
mod window_chrome;

#[cfg(feature = "demo")]
mod demo;

use egui::{CornerRadius, FontId, Frame, Margin, Rect, Sense, vec2, viewport::ViewportBuilder};
use panels::UiAction;
use state::AppState;
#[cfg(feature = "demo")]
use std::time::Instant;

/// On Windows 11, borderless windows still get DWM-rounded corners by default.
/// `DWMWCP_DONOTROUND` forces strict 90° corners. The call is a no-op on older Windows.
#[cfg(target_os = "windows")]
fn disable_win11_rounding(cc: &eframe::CreationContext<'_>) {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use windows_sys::Win32::Graphics::Dwm::{
        DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_DONOTROUND, DwmSetWindowAttribute,
    };

    let Ok(handle) = cc.window_handle() else {
        return;
    };
    if let RawWindowHandle::Win32(win32) = handle.as_raw() {
        let hwnd = win32.hwnd.get() as *mut core::ffi::c_void;
        let preference: i32 = DWMWCP_DONOTROUND;
        // SAFETY: `hwnd` is the live top-level window created by eframe, and `preference`
        // lives for the duration of the call. Unsupported attributes simply return an error.
        let _ = unsafe {
            DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE as u32,
                &preference as *const i32 as *const core::ffi::c_void,
                core::mem::size_of::<i32>() as u32,
            )
        };
    }
}

fn initial_state() -> AppState {
    #[cfg(feature = "demo")]
    {
        AppState::demo()
    }
    #[cfg(not(feature = "demo"))]
    {
        AppState::empty()
    }
}

struct NyarnessApp {
    state: AppState,
    #[cfg(not(feature = "demo"))]
    runtime: runtime::LiveRuntime,
}

impl NyarnessApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        #[cfg(target_os = "windows")]
        disable_win11_rounding(cc);

        win98::apply_win98_theme(&cc.egui_ctx);
        #[cfg_attr(feature = "demo", allow(unused_mut))]
        let mut state = initial_state();
        #[cfg(not(feature = "demo"))]
        let runtime = runtime::LiveRuntime::new(cc.egui_ctx.clone(), &mut state);
        Self {
            state,
            #[cfg(not(feature = "demo"))]
            runtime,
        }
    }

    fn handle_actions(&mut self, actions: Vec<UiAction>) {
        for action in actions {
            #[cfg(not(feature = "demo"))]
            match action {
                UiAction::SwitchBackend(idx) => {
                    self.runtime.connect_backend(&mut self.state, idx);
                }
                UiAction::SelectModel(idx) => {
                    if self.state.model_idx != idx
                        && let Some(layers) = self.state.models.get(idx).map(|m| m.layers)
                    {
                        if self.state.generating {
                            self.runtime.cancel_generation(&mut self.state);
                        }
                        if self.state.model_loaded && !self.state.is_openai_backend() {
                            self.runtime.unload_model(&mut self.state);
                        }
                        self.state.model_idx = idx;
                        self.state.gpu_layers = self.state.gpu_layers.min(layers);
                        self.state.moe_cpu_layers.clear();
                        self.state.active_placement = None;
                        self.state.telemetry.gen_tps = 0.0;
                        self.state.telemetry.prefill_tps = 0.0;
                    }
                }
                UiAction::LoadModel => self.runtime.load_model(&mut self.state),
                UiAction::UnloadModel => self.runtime.unload_model(&mut self.state),
                UiAction::OpenGgufDialog => {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("GGUF", &["gguf"])
                        .pick_file()
                    {
                        self.state.model_path_input = path.to_string_lossy().into_owned();
                        self.runtime.inspect_model_path(&mut self.state, path);
                    }
                }
                UiAction::OpenGgufPath(path) => {
                    self.runtime.inspect_model_path(&mut self.state, path);
                }
                UiAction::ApplyOpenAiSettings => self.runtime.reconnect_openai(&mut self.state),
                UiAction::NewChat => self.runtime.new_chat(&mut self.state),
                UiAction::DeleteChat(id) => self.runtime.delete_chat(&mut self.state, id),
                UiAction::OpenChatByDbId(conv_id) => {
                    self.runtime.select_chat_by_db_id(&mut self.state, conv_id);
                }
                UiAction::SwitchBranch { msg_idx, delta } => {
                    self.runtime.switch_branch(&mut self.state, msg_idx, delta);
                }
                UiAction::Regenerate(idx) => {
                    self.runtime.regenerate_message(&mut self.state, idx);
                }
                UiAction::SendDraft => self.runtime.send_draft(&mut self.state),
                UiAction::CancelGeneration => self.runtime.cancel_generation(&mut self.state),
                UiAction::PickAttachments => {
                    if let Some(paths) = rfd::FileDialog::new().pick_files() {
                        self.runtime.add_attachments(&mut self.state, paths);
                    }
                }
                UiAction::PickWorkspaceDir => {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        self.state.agent.settings.workspace_root =
                            dir.to_string_lossy().into_owned();
                    }
                }
                UiAction::PickSkillRoot => {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        self.state.agent.new_skill_root = dir.to_string_lossy().into_owned();
                    }
                }
                UiAction::SaveAgentSettings => {
                    self.runtime.save_agent_settings(&mut self.state);
                }
                UiAction::RefreshSkills => {
                    self.runtime.refresh_skills(&mut self.state);
                }
                UiAction::AddSkillRoot(path) => {
                    self.runtime.add_skill_root(&mut self.state, path);
                }
                UiAction::ToggleSkillRoot(idx) => {
                    self.runtime.toggle_skill_root(&mut self.state, idx);
                }
                UiAction::DeleteSkillRoot(idx) => {
                    self.runtime.delete_skill_root(&mut self.state, idx);
                }
                UiAction::SaveMcpServer => {
                    self.runtime.save_mcp_from_draft(&mut self.state);
                }
                UiAction::ReconnectMcp(name) => {
                    self.runtime.reconnect_mcp(&mut self.state, &name);
                }
                UiAction::ToggleMcpEnabled(name) => {
                    self.runtime.toggle_mcp_enabled(&mut self.state, &name);
                }
                UiAction::DeleteMcp(name) => {
                    self.runtime.delete_mcp(&mut self.state, &name);
                }
                UiAction::PersistMcpMode(name) => {
                    self.runtime.persist_mcp_mode(&self.state, &name);
                }
                UiAction::ApproveToolOnce => {
                    self.runtime
                        .resolve_approval(&mut self.state, runtime::ApprovalDecision::AllowOnce);
                }
                UiAction::ApproveToolInChat => {
                    self.runtime
                        .resolve_approval(&mut self.state, runtime::ApprovalDecision::AllowInChat);
                }
                UiAction::DenyTool => {
                    self.runtime
                        .resolve_approval(&mut self.state, runtime::ApprovalDecision::Deny);
                }
            }

            #[cfg(feature = "demo")]
            match action {
                UiAction::SwitchBackend(idx) => {
                    if self.state.backend_idx != idx
                        && let Some(name) = self.state.backends.get(idx).cloned()
                    {
                        if self.state.generating {
                            self.state.cancel_generation();
                        }
                        self.state.backend_idx = idx;
                        self.state.model_loaded = false;
                        self.state.loading_progress = None;
                        self.state.telemetry.gen_tps = 0.0;
                        self.state.telemetry.prefill_tps = 0.0;
                        self.state
                            .push_log(format!("[IPC] switch backend -> {name}"));
                    }
                }
                UiAction::SelectModel(idx) => {
                    if self.state.model_idx != idx
                        && let Some((name, layers)) = self
                            .state
                            .models
                            .get(idx)
                            .map(|m| (m.name.clone(), m.layers))
                    {
                        if self.state.generating {
                            self.state.cancel_generation();
                        }
                        self.state.model_idx = idx;
                        self.state.gpu_layers = self.state.gpu_layers.min(layers);
                        self.state.model_loaded = false;
                        self.state.loading_progress = None;
                        self.state.moe_cpu_layers.clear();
                        self.state.telemetry.gen_tps = 0.0;
                        self.state.telemetry.prefill_tps = 0.0;
                        self.state
                            .push_log(format!("[GGUF] inspect -> {name} ({layers} blocks)"));
                    }
                }
                UiAction::LoadModel => {
                    self.state.loading_progress = Some(0.0);
                    self.state.last_tick = Instant::now();
                    self.state.model_loaded = false;
                    self.state.telemetry.gen_tps = 0.0;
                    self.state.telemetry.prefill_tps = 0.0;
                    self.state.push_log(format!(
                        "[IPC] -> load_model {{ n_gpu_layers: {}, n_ctx: {}, kv: \"{}\" }}",
                        self.state.gpu_layers,
                        self.state.n_ctx,
                        self.state.kv_quant.label()
                    ));
                }
                UiAction::UnloadModel => {
                    if self.state.generating {
                        self.state.push_log("[IPC] -> {\"type\":\"cancel\"}");
                        self.state.cancel_generation();
                    }
                    self.state.model_loaded = false;
                    self.state.push_log("[IPC] -> {\"type\":\"unload_model\"}");
                }
                UiAction::NewChat => self.state.new_chat(),
                UiAction::DeleteChat(id) => {
                    if let Some(pos) = self.state.chats.iter().position(|c| c.id == id) {
                        self.state.chats.remove(pos);
                        if self.state.active_chat == Some(id) {
                            self.state.active_chat = self.state.chats.first().map(|c| c.id);
                        }
                    }
                }
                UiAction::SwitchBranch { msg_idx, delta } => {
                    if let Some(chat) = self.state.active_chat_mut()
                        && let Some(message) = chat.messages.get_mut(msg_idx)
                    {
                        let len = message.branches.len() as i32;
                        if len > 0 {
                            message.active_branch =
                                ((message.active_branch as i32 + delta).rem_euclid(len)) as usize;
                        }
                    }
                }
                UiAction::Regenerate(idx) => self.state.regenerate_message(idx),
                UiAction::SendDraft => self.state.send_draft(),
                UiAction::CancelGeneration => {
                    self.state.push_log("[IPC] -> {\"type\":\"cancel\"}");
                    self.state.cancel_generation();
                }
                UiAction::OpenGgufDialog
                | UiAction::OpenGgufPath(_)
                | UiAction::ApplyOpenAiSettings
                | UiAction::OpenChatByDbId(_)
                | UiAction::PickAttachments
                | UiAction::PickWorkspaceDir
                | UiAction::PickSkillRoot
                | UiAction::SaveAgentSettings
                | UiAction::RefreshSkills
                | UiAction::AddSkillRoot(_)
                | UiAction::ToggleSkillRoot(_)
                | UiAction::DeleteSkillRoot(_)
                | UiAction::SaveMcpServer
                | UiAction::ReconnectMcp(_)
                | UiAction::ToggleMcpEnabled(_)
                | UiAction::DeleteMcp(_)
                | UiAction::PersistMcpMode(_)
                | UiAction::ApproveToolOnce
                | UiAction::ApproveToolInChat
                | UiAction::DenyTool => {}
            }
        }
    }
}

impl eframe::App for NyarnessApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        #[cfg(not(feature = "demo"))]
        self.runtime.poll(&mut self.state);
        #[cfg(feature = "demo")]
        crate::demo::tick(&mut self.state, &ctx);

        let mut actions = Vec::new();

        // 1. Title bar + menu + toolbar.
        egui::Panel::top("win98_top")
            .resizable(false)
            .show_separator_line(false)
            .frame(Frame::NONE.fill(win98::FACE).inner_margin(Margin {
                left: 3,
                right: 3,
                top: 3,
                bottom: 2,
            }))
            .show(ui, |ui| {
                let backend = self.state.current_backend().unwrap_or("—");
                let model = if self.state.is_openai_backend() && !cfg!(feature = "demo") {
                    let remote = self.state.openai_settings.model.trim();
                    if remote.is_empty() {
                        "API не настроен"
                    } else {
                        remote
                    }
                } else {
                    self.state
                        .current_model()
                        .map(|model| model.name.as_str())
                        .unwrap_or("модель не выбрана")
                };
                let title = format!("NyArness — [{backend}] — {model}");
                window_chrome::draw_titlebar(ui, &title);
                ui.add_space(2.0);
                panels::draw_menu_and_toolbar(ui, &mut self.state, &mut actions);
            });

        // 2. Win98 status bar with sunken cells.
        egui::Panel::bottom("win98_status")
            .exact_size(22.0)
            .show_separator_line(false)
            .frame(Frame::NONE.fill(win98::FACE).inner_margin(Margin {
                left: 3,
                right: 3,
                top: 2,
                bottom: 3,
            }))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let status_text = if let Some(progress) = self.state.loading_progress {
                        if self.state.loading_stage.is_empty() {
                            format!("Загрузка модели... {:.0}%", progress * 100.0)
                        } else {
                            format!(
                                "Загрузка ({})... {:.0}%",
                                self.state.loading_stage,
                                progress * 100.0
                            )
                        }
                    } else if self.state.generating {
                        if !self.state.agent.active_step_label.is_empty() {
                            self.state.agent.active_step_label.clone()
                        } else {
                            "Генерация...".to_owned()
                        }
                    } else if !self.state.status_message.is_empty() {
                        self.state.status_message.clone()
                    } else if self.state.model_loaded {
                        "Готово (модель загружена)".to_owned()
                    } else if self.state.current_model().is_some()
                        || (!cfg!(feature = "demo") && self.state.is_openai_backend())
                    {
                        "Ожидание загрузки модели".to_owned()
                    } else {
                        "Модель не выбрана".to_owned()
                    };
                    let (r1, r1_resp) = ui.allocate_exact_size(
                        vec2((ui.available_width() - 250.0).max(120.0), 17.0),
                        Sense::hover(),
                    );
                    win98::bevel_status(ui.painter(), r1);
                    ui.painter().text(
                        egui::pos2(r1.min.x + 5.0, r1.center().y),
                        egui::Align2::LEFT_CENTER,
                        &status_text,
                        FontId::proportional(11.0),
                        win98::DARK,
                    );
                    r1_resp.on_hover_text(&status_text);

                    // Segmented loading indicator inside the status bar.
                    if let Some(progress) = self.state.loading_progress {
                        let (rp, _) = ui.allocate_exact_size(vec2(120.0, 17.0), Sense::hover());
                        win98::bevel_status(ui.painter(), rp);
                        let inner = rp.shrink(2.0);
                        let blocks = ((inner.width() / 8.0) * progress) as usize;
                        for block in 0..blocks {
                            let x = inner.min.x + block as f32 * 8.0;
                            ui.painter().rect_filled(
                                Rect::from_min_size(
                                    egui::pos2(x, inner.min.y),
                                    vec2(6.0, inner.height()),
                                ),
                                CornerRadius::ZERO,
                                win98::NAVY,
                            );
                        }
                    } else {
                        let (r2, _) = ui.allocate_exact_size(vec2(120.0, 17.0), Sense::hover());
                        win98::bevel_status(ui.painter(), r2);
                        let mode_text = if cfg!(feature = "demo") {
                            "Win98 UI · demo"
                        } else if self.state.db_status.starts_with("SQLite:") {
                            "SQLite WAL"
                        } else {
                            "Win98 UI"
                        };
                        ui.painter().text(
                            r2.center(),
                            egui::Align2::CENTER_CENTER,
                            mode_text,
                            FontId::proportional(10.5),
                            win98::DARK,
                        );
                    }

                    let (r3, _) = ui.allocate_exact_size(vec2(118.0, 17.0), Sense::hover());
                    win98::bevel_status(ui.painter(), r3);
                    let layers_text = self
                        .state
                        .current_model()
                        .map(|model| {
                            format!(
                                "{} / {} слоёв",
                                self.state.gpu_layers.min(model.layers),
                                model.layers
                            )
                        })
                        .unwrap_or_else(|| "—".to_owned());
                    ui.painter().text(
                        r3.center(),
                        egui::Align2::CENTER_CENTER,
                        layers_text,
                        FontId::monospace(10.5),
                        win98::DARK,
                    );
                });
            });

        // 3. Collapsible bottom IPC log console (hidden by default).
        if self.state.show_logs {
            egui::Panel::bottom("win98_logs")
                .resizable(true)
                .default_size(104.0)
                .min_size(68.0)
                .show_separator_line(false)
                .frame(Frame::NONE.fill(win98::FACE).inner_margin(Margin {
                    left: 6,
                    right: 6,
                    top: 2,
                    bottom: 2,
                }))
                .show(ui, |ui| panels::draw_bottom_logs(ui, &mut self.state));
        }

        // 4. Left sidebar: tabbed chats / models list.
        if self.state.show_left {
            egui::Panel::left("win98_left")
                .resizable(true)
                .default_size(216.0)
                .min_size(190.0)
                .show_separator_line(false)
                .frame(Frame::NONE.fill(win98::FACE).inner_margin(Margin {
                    left: 6,
                    right: 4,
                    top: 2,
                    bottom: 4,
                }))
                .show(ui, |ui| {
                    panels::draw_left_sidebar(ui, &mut self.state, &mut actions);
                });
        }

        // 5. Right panel: memory map, placement, layer stack, telemetry, calibrations.
        egui::Panel::right("win98_right")
            .resizable(true)
            .default_size(342.0)
            .min_size(300.0)
            .show_separator_line(false)
            .frame(Frame::NONE.fill(win98::FACE).inner_margin(Margin {
                left: 4,
                right: 6,
                top: 2,
                bottom: 4,
            }))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("right_panel_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        panels::draw_right_memory_panel(ui, &mut self.state, &mut actions);
                    });
            });

        // 6. Central chat.
        egui::CentralPanel::default()
            .frame(
                Frame::NONE
                    .fill(win98::FACE)
                    .inner_margin(Margin::symmetric(5, 3)),
            )
            .show(ui, |ui| {
                panels::draw_center_chat(ui, &mut self.state, &mut actions);
            });

        // 7. OpenAI-compat and Agent / Skills / MCP dialogs (when requested).
        if !cfg!(feature = "demo") {
            panels::draw_openai_dialog(&ctx, &mut self.state, &mut actions);
            panels::draw_agent_dialog(&ctx, &mut self.state, &mut actions);
        }

        // 8. Outer 2px Win98 frame on top of everything + 8-way resize hit zones.
        window_chrome::draw_outer_frame_and_resize(&ctx);

        if !actions.is_empty() {
            self.handle_actions(actions);
            ctx.request_repaint();
        }
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_title("NyArness")
            .with_decorations(false) // disable the OS title bar and borders
            .with_resizable(true)
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([980.0, 620.0]),
        centered: true,
        ..Default::default()
    };
    eframe::run_native(
        "NyArness",
        options,
        Box::new(|cc| Ok(Box::new(NyarnessApp::new(cc)))),
    )
}
