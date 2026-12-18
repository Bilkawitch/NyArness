//! Win98-style UI: menu/toolbar, chats/models sidebar, branched chat, memory and layer
//! telemetry panel, and the bottom JSON-lines IPC log.
//!
//! The layout follows the reference mock: a tabbed left sidebar, a chat column with a
//! title/template/sampling header, and a dense right panel containing memory bars,
//! placement controls, a labeled layer stack, throughput graphs and calibration rows.

use crate::state::{
    AgentTab, AppState, CalibrationEntry, ChatMessage, KvQuant, MemViewMode, ReasoningEffort,
    SidebarTab, format_bytes,
};
use crate::win98;
use agent_tools::{ApprovalMode, McpTransport, isolation_label};
use egui::text::LayoutJob;
use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Layout, Margin, Pos2, Rect, Response, RichText,
    Sense, Stroke, TextFormat, Ui, pos2, vec2,
};
use std::collections::VecDeque;
use std::path::PathBuf;

const MUTED_TEXT: Color32 = Color32::from_rgb(0x30, 0x30, 0x30);

/// High-level actions emitted by UI widgets so `main.rs` can route them to
/// `LiveRuntime` (normal builds) or the local demo state (`--features demo`).
#[derive(Debug, Clone)]
pub enum UiAction {
    SwitchBackend(usize),
    SelectModel(usize),
    LoadModel,
    UnloadModel,
    OpenGgufDialog,
    OpenGgufPath(#[cfg_attr(feature = "demo", allow(dead_code))] PathBuf),
    ApplyOpenAiSettings,
    NewChat,
    DeleteChat(usize),
    OpenChatByDbId(#[cfg_attr(feature = "demo", allow(dead_code))] i64),
    SwitchBranch { msg_idx: usize, delta: i32 },
    Regenerate(usize),
    SendDraft,
    CancelGeneration,
    PickAttachments,
    PickWorkspaceDir,
    PickSkillRoot,
    SaveAgentSettings,
    RefreshSkills,
    AddSkillRoot(#[cfg_attr(feature = "demo", allow(dead_code))] String),
    ToggleSkillRoot(#[cfg_attr(feature = "demo", allow(dead_code))] usize),
    DeleteSkillRoot(#[cfg_attr(feature = "demo", allow(dead_code))] usize),
    SaveMcpServer,
    ReconnectMcp(#[cfg_attr(feature = "demo", allow(dead_code))] String),
    ToggleMcpEnabled(#[cfg_attr(feature = "demo", allow(dead_code))] String),
    DeleteMcp(#[cfg_attr(feature = "demo", allow(dead_code))] String),
    PersistMcpMode(#[cfg_attr(feature = "demo", allow(dead_code))] String),
    ApproveToolOnce,
    ApproveToolInChat,
    DenyTool,
}

fn short_gpu_name(name: &str) -> String {
    let trimmed = name
        .replace("NVIDIA GeForce ", "")
        .replace("NVIDIA ", "")
        .replace("Intel(R) ", "")
        .replace("AMD Radeon ", "Radeon ");
    let chars: String = trimmed.chars().take(20).collect();
    if trimmed.chars().count() > 20 {
        format!("{chars}…")
    } else {
        chars
    }
}

fn format_opt_u32(val: Option<u32>, suffix: &str) -> String {
    match val {
        Some(v) => format!("{v}{suffix}"),
        None => "—".into(),
    }
}

fn format_opt_f32(val: Option<f32>, suffix: &str) -> String {
    match val {
        Some(v) => format!("{v:.0}{suffix}"),
        None => "—".into(),
    }
}

pub fn draw_menu_and_toolbar(ui: &mut Ui, state: &mut AppState, actions: &mut Vec<UiAction>) {
    // Win98 menu bar.
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        ui.menu_button("Файл", |ui| {
            if !cfg!(feature = "demo") && ui.button("Открыть .gguf...").clicked() {
                actions.push(UiAction::OpenGgufDialog);
                ui.close();
            }
            if ui.button("Новый чат").clicked() {
                actions.push(UiAction::NewChat);
                ui.close();
            }
            if !cfg!(feature = "demo") && ui.button("Настройки API...").clicked() {
                state.openai_settings.show_dialog = true;
                ui.close();
            }
            if !cfg!(feature = "demo") && ui.button("Агент / Скилы / MCP...").clicked() {
                state.agent.show_dialog = true;
                ui.close();
            }
            if ui.button("Выход").clicked() {
                ui.ctx()
                    .send_viewport_cmd(egui::viewport::ViewportCommand::Close);
                ui.close();
            }
        });
        ui.menu_button("Вид", |ui| {
            ui.checkbox(&mut state.show_left, "Левая панель (чаты/модели)");
            ui.checkbox(&mut state.show_logs, "Нижний лог IPC");
        });
        ui.menu_button("Справка", |ui| {
            ui.label("NyArness — Windows 98 chrome");
            ui.label("Rust + egui, без WebView");
            if cfg!(feature = "demo") {
                ui.label("Демо-режим: мок-данные (--features demo)");
            } else {
                ui.label("Рабочая сборка: реальные GGUF/SQLite/телеметрия");
            }
        });
    });

    // Etched separator.
    let sep = ui
        .allocate_exact_size(vec2(ui.available_width(), 2.0), Sense::hover())
        .0;
    ui.painter().rect_filled(
        Rect::from_min_size(sep.min, vec2(sep.width(), 1.0)),
        CornerRadius::ZERO,
        win98::SHADOW,
    );
    ui.painter().rect_filled(
        Rect::from_min_size(pos2(sep.min.x, sep.min.y + 1.0), vec2(sep.width(), 1.0)),
        CornerRadius::ZERO,
        win98::WHITE,
    );

    // Toolbar: backend, model, Load/Unload, panel toggles and mini telemetry.
    ui.horizontal_wrapped(|ui| {
        ui.label("Бэкенд:");
        let backend_text = state.current_backend().unwrap_or("—").to_owned();
        let backend_names = state.backends.clone();
        let backend_resp = egui::ComboBox::from_id_salt("backend_combo")
            .selected_text(backend_text)
            .width(114.0)
            .show_ui(ui, |ui| {
                for (i, label) in backend_names.iter().enumerate() {
                    // Use `selectable_label` instead of `selectable_value` so the index is not
                    // overwritten before the backend switch action runs.
                    if ui.selectable_label(state.backend_idx == i, label).clicked() {
                        if state.backend_idx != i {
                            actions.push(UiAction::SwitchBackend(i));
                        }
                        ui.close();
                    }
                }
            })
            .response;
        if let Some(caps) = &state.capabilities {
            let devices = if caps.device_names.is_empty() {
                "—".to_owned()
            } else {
                caps.device_names.join(", ")
            };
            backend_resp.on_hover_text(format!(
                "{} v{}\nУстройства: {devices}\n-ot: {} | kv_quant: {} | tools: {}",
                caps.backend,
                caps.version,
                caps.supports_tensor_override,
                caps.supports_kv_quant,
                caps.supports_tools
            ));
        }

        if !cfg!(feature = "demo")
            && state.is_openai_backend()
            && win98::button(ui, "API...", vec2(44.0, 22.0)).clicked()
        {
            state.openai_settings.show_dialog = true;
        }

        ui.label("Модель:");
        let model_text = if state.is_openai_backend() && !cfg!(feature = "demo") {
            let remote = state.openai_settings.model.trim();
            if remote.is_empty() {
                "не указана (API...)".to_owned()
            } else {
                remote.to_owned()
            }
        } else {
            state
                .current_model()
                .map(|model| model.name.clone())
                .unwrap_or_else(|| "нет модели".to_owned())
        };
        let model_names: Vec<String> = state
            .models
            .iter()
            .map(|model| model.name.clone())
            .collect();
        egui::ComboBox::from_id_salt("model_combo")
            .selected_text(model_text)
            .width(195.0)
            .show_ui(ui, |ui| {
                for (i, label) in model_names.iter().enumerate() {
                    if ui.selectable_label(state.model_idx == i, label).clicked() {
                        actions.push(UiAction::SelectModel(i));
                        ui.close();
                    }
                }
            });

        let can_load = state.current_model().is_some()
            || (!cfg!(feature = "demo") && state.is_openai_backend());
        if can_load {
            if state.loading_progress.is_some() {
                ui.add_enabled_ui(false, |ui| {
                    win98::button(ui, "Загрузка...", vec2(78.0, 22.0));
                });
            } else if state.model_loaded {
                if win98::button(ui, "Выгрузить", vec2(76.0, 22.0)).clicked() {
                    actions.push(UiAction::UnloadModel);
                }
            } else if win98::button(ui, "Загрузить", vec2(76.0, 22.0)).clicked() {
                actions.push(UiAction::LoadModel);
            }
        }

        if win98::toggle_button(ui, "Чаты", state.show_left).clicked() {
            state.show_left = !state.show_left;
        }
        if win98::toggle_button(ui, "Лог", state.show_logs).clicked() {
            state.show_logs = !state.show_logs;
        }
        if !cfg!(feature = "demo") {
            let label = if state.agent.pending_approval.is_some() {
                "Агент!"
            } else {
                "Агент..."
            };
            if win98::toggle_button(ui, label, state.agent.show_dialog).clicked() {
                state.agent.show_dialog = !state.agent.show_dialog;
            }
        }

        ui.separator();
        if !cfg!(feature = "demo") && state.telemetry.has_live_hw {
            // Toolbar always shows live OS counters (never projected plan totals that can exceed
            // physical RAM/VRAM before launch).
            let vram = match (
                state.telemetry.vram_used_gib,
                state.telemetry.vram_total_gib,
            ) {
                (Some(u), Some(t)) if !state.telemetry.gpu_is_unified => {
                    format!("VRAM {u:.1}/{t:.1} | ")
                }
                (None, Some(t)) if !state.telemetry.gpu_is_unified => {
                    format!("VRAM н/д/{t:.1} | ")
                }
                _ => String::new(),
            };
            let ram_suffix = if state.telemetry.gpu_is_unified {
                " (общ.)"
            } else {
                ""
            };
            ui.label(
                RichText::new(format!(
                    "{vram}RAM {:.1}/{:.1}{ram_suffix} | {:.1} t/s",
                    state.telemetry.ram_used_gib, state.telemetry.ram_total_gib, state.current_tps
                ))
                .font(FontId::monospace(10.5)),
            );
        } else if state.current_model().is_some() {
            let est = state.estimate();
            ui.label(
                RichText::new(format!(
                    "VRAM {:.1}/{:.1} | RAM {:.1}/{:.1} | {:.1} t/s",
                    est.vram_total(),
                    state.vram_cap_gib,
                    est.ram_total(),
                    state.ram_cap_gib,
                    state.current_tps
                ))
                .font(FontId::monospace(10.5)),
            );
        } else {
            ui.label(
                RichText::new("Модель не выбрана")
                    .font(FontId::monospace(10.5))
                    .color(win98::SHADOW),
            );
        }
    });
}

pub fn draw_openai_dialog(ctx: &egui::Context, state: &mut AppState, actions: &mut Vec<UiAction>) {
    if !state.openai_settings.show_dialog {
        return;
    }
    let mut open = true;
    egui::Window::new("Настройки OpenAI-compat")
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .default_width(360.0)
        .show(ctx, |ui| {
            ui.label("Base URL (например http://localhost:8080/v1):");
            ui.add_sized(
                [ui.available_width(), 20.0],
                egui::TextEdit::singleline(&mut state.openai_settings.base_url),
            );
            ui.add_space(4.0);
            ui.label("Model id:");
            ui.add_sized(
                [ui.available_width(), 20.0],
                egui::TextEdit::singleline(&mut state.openai_settings.model)
                    .hint_text("qwen3-moe-30b-a3b / llama-3.1-8b"),
            );
            ui.add_space(4.0);
            ui.label("API key (необязательно для локального сервера):");
            ui.add_sized(
                [ui.available_width(), 20.0],
                egui::TextEdit::singleline(&mut state.openai_settings.api_key).password(true),
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if win98::button(ui, "Подключить", vec2(96.0, 22.0)).clicked() {
                    actions.push(UiAction::ApplyOpenAiSettings);
                    state.openai_settings.show_dialog = false;
                }
                if win98::button(ui, "Закрыть", vec2(74.0, 22.0)).clicked() {
                    state.openai_settings.show_dialog = false;
                }
            });
        });
    if !open {
        state.openai_settings.show_dialog = false;
    }
}

pub fn draw_agent_dialog(ctx: &egui::Context, state: &mut AppState, actions: &mut Vec<UiAction>) {
    if !state.agent.show_dialog {
        return;
    }
    let mut open = true;
    egui::Window::new("Агент, скилы и MCP")
        .open(&mut open)
        .collapsible(false)
        .resizable(true)
        .default_size([560.0, 470.0])
        .min_size([460.0, 360.0])
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                if win98::tab_button(
                    ui,
                    "Инструменты / Sandbox",
                    state.agent.active_tab == AgentTab::Tools,
                    150.0,
                )
                .clicked()
                {
                    state.agent.active_tab = AgentTab::Tools;
                }
                if win98::tab_button(
                    ui,
                    "Скилы (SKILL.md)",
                    state.agent.active_tab == AgentTab::Skills,
                    124.0,
                )
                .clicked()
                {
                    state.agent.active_tab = AgentTab::Skills;
                }
                if win98::tab_button(ui, "MCP", state.agent.active_tab == AgentTab::Mcp, 68.0)
                    .clicked()
                {
                    state.agent.active_tab = AgentTab::Mcp;
                }
            });
            ui.add_space(4.0);
            egui::ScrollArea::vertical()
                .id_salt("agent_dialog_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| match state.agent.active_tab {
                    AgentTab::Tools => draw_agent_tools_tab(ui, state, actions),
                    AgentTab::Skills => draw_agent_skills_tab(ui, state, actions),
                    AgentTab::Mcp => draw_agent_mcp_tab(ui, state, actions),
                });
        });
    if !open {
        state.agent.show_dialog = false;
    }
}

fn approval_combo(ui: &mut Ui, id: &str, mode: &mut ApprovalMode) {
    egui::ComboBox::from_id_salt(id)
        .selected_text(mode.label())
        .width(106.0)
        .show_ui(ui, |ui| {
            for variant in [ApprovalMode::Off, ApprovalMode::Ask, ApprovalMode::Auto] {
                ui.selectable_value(mode, variant, variant.label());
            }
        });
}

fn draw_agent_tools_tab(ui: &mut Ui, state: &mut AppState, actions: &mut Vec<UiAction>) {
    let s = &mut state.agent.settings;
    ui.checkbox(
        &mut s.agent_enabled,
        "Включить встроенные инструменты (tool calling)",
    );
    ui.label(
        RichText::new(format!("Изоляция sandbox: {}", isolation_label()))
            .font(FontId::monospace(9.5))
            .color(MUTED_TEXT),
    );
    ui.add_space(4.0);
    win98::group_box(ui, "Политика разрешений", |ui| {
        egui::Grid::new("agent_policy_grid")
            .num_columns(2)
            .spacing([12.0, 4.0])
            .show(ui, |ui| {
                ui.label("Файлы: чтение / список / grep / скилы:");
                approval_combo(ui, "pol_fs_read", &mut s.fs_read_mode);
                ui.end_row();
                ui.label("Файлы: запись / правка:");
                approval_combo(ui, "pol_fs_write", &mut s.fs_write_mode);
                ui.end_row();
                ui.label("Shell (sandboxed):");
                approval_combo(ui, "pol_shell", &mut s.shell_mode);
                ui.end_row();
                ui.label("Python (python -I):");
                approval_combo(ui, "pol_python", &mut s.python_mode);
                ui.end_row();
            });
    });
    ui.add_space(4.0);
    win98::group_box(ui, "Рабочая папка и рантаймы", |ui| {
        ui.label("Workspace (граница доступа для файлов и cwd команд):");
        ui.horizontal(|ui| {
            ui.add_sized(
                [(ui.available_width() - 86.0).max(120.0), 20.0],
                egui::TextEdit::singleline(&mut s.workspace_root),
            );
            if win98::button(ui, "Обзор...", vec2(78.0, 20.0)).clicked() {
                actions.push(UiAction::PickWorkspaceDir);
            }
        });
        ui.add_space(3.0);
        ui.label("Scratch-папка для полных логов (пусто = temp):");
        ui.add_sized(
            [ui.available_width(), 20.0],
            egui::TextEdit::singleline(&mut s.scratch_dir),
        );
        ui.add_space(3.0);
        ui.label("Shell (пусто = авто PowerShell / sh):");
        ui.add_sized(
            [ui.available_width(), 20.0],
            egui::TextEdit::singleline(&mut s.shell_path),
        );
        ui.add_space(3.0);
        ui.label("Python (пусто = python / python3):");
        ui.add_sized(
            [ui.available_width(), 20.0],
            egui::TextEdit::singleline(&mut s.python_path),
        );
    });
    ui.add_space(4.0);
    win98::group_box(ui, "Лимиты и контекст", |ui| {
        egui::Grid::new("agent_limits_grid")
            .num_columns(2)
            .spacing([12.0, 4.0])
            .show(ui, |ui| {
                ui.label("Timeout команды (с):");
                ui.add(egui::DragValue::new(&mut s.timeout_secs).range(1..=600));
                ui.end_row();
                ui.label("Лимит RAM (MiB):");
                ui.add(egui::DragValue::new(&mut s.memory_limit_mib).range(64..=16_384));
                ui.end_row();
                ui.label("Макс. вывод в контекст (байт):");
                ui.add(egui::DragValue::new(&mut s.max_output_bytes).range(512..=262_144));
                ui.end_row();
                ui.label("Макс. шагов агента:");
                ui.add(egui::DragValue::new(&mut s.max_steps).range(1..=50));
                ui.end_row();
                ui.label("Порог сжатия tool-выводов (% n_ctx):");
                ui.add(egui::DragValue::new(&mut s.compact_threshold_pct).range(20..=95));
                ui.end_row();
                ui.label("Инлайн текстовых вложений (байт):");
                ui.add(egui::DragValue::new(&mut s.inline_attach_max_bytes).range(512..=131_072));
                ui.end_row();
            });
        ui.checkbox(
            &mut s.allow_network,
            "Разрешить сеть (только Linux Landlock; на Windows сеть не изолируется Job Object)",
        );
    });
    ui.add_space(6.0);
    if win98::button(ui, "Сохранить настройки", vec2(150.0, 22.0)).clicked() {
        actions.push(UiAction::SaveAgentSettings);
    }
}

fn draw_agent_skills_tab(ui: &mut Ui, state: &mut AppState, actions: &mut Vec<UiAction>) {
    ui.horizontal(|ui| {
        ui.add_sized(
            [(ui.available_width() - 180.0).max(120.0), 20.0],
            egui::TextEdit::singleline(&mut state.agent.new_skill_root)
                .hint_text("Путь к папке со скилами (*/SKILL.md)"),
        );
        if win98::button(ui, "Обзор...", vec2(74.0, 20.0)).clicked() {
            actions.push(UiAction::PickSkillRoot);
        }
        if win98::button(ui, "Добавить", vec2(72.0, 20.0)).clicked() {
            let p = state.agent.new_skill_root.trim().to_owned();
            if !p.is_empty() {
                actions.push(UiAction::AddSkillRoot(p));
            }
        }
    });
    ui.add_space(4.0);
    win98::group_box(ui, "Каталоги поиска", |ui| {
        let mut toggle_idx = None;
        let mut delete_idx = None;
        if state.agent.skill_roots.is_empty() {
            ui.label(RichText::new("Каталоги не добавлены").color(win98::SHADOW));
        }
        for (i, root) in state.agent.skill_roots.iter().enumerate() {
            ui.horizontal(|ui| {
                let mut enabled = root.enabled;
                if ui.checkbox(&mut enabled, &root.path).changed() {
                    toggle_idx = Some(i);
                }
                ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
                    if win98::small_button(ui, "×", vec2(20.0, 17.0)).clicked() {
                        delete_idx = Some(i);
                    }
                });
            });
        }
        if let Some(i) = toggle_idx {
            actions.push(UiAction::ToggleSkillRoot(i));
        }
        if let Some(i) = delete_idx {
            actions.push(UiAction::DeleteSkillRoot(i));
        }
        ui.add_space(2.0);
        if win98::small_button(ui, "Обновить список", vec2(120.0, 19.0)).clicked() {
            actions.push(UiAction::RefreshSkills);
        }
    });
    ui.add_space(4.0);
    win98::group_box(
        ui,
        &format!("Обнаруженные скилы ({})", state.agent.skills.len()),
        |ui| {
            if state.agent.skills.is_empty() {
                ui.label(
                    RichText::new("Файлы SKILL.md с валидным YAML frontmatter не найдены.")
                        .color(win98::SHADOW),
                );
                return;
            }
            for skill in &state.agent.skills {
                Frame::NONE
                    .fill(win98::FACE_LIGHT)
                    .stroke(Stroke::new(1.0, win98::SHADOW))
                    .inner_margin(Margin::symmetric(6, 4))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        let header = match &skill.license {
                            Some(lic) => format!("{}  [{}]", skill.name, lic),
                            None => skill.name.clone(),
                        };
                        ui.label(
                            RichText::new(header)
                                .font(FontId::monospace(10.5))
                                .color(win98::NAVY),
                        )
                        .on_hover_text(&skill.skill_file);
                        ui.label(
                            RichText::new(&skill.description)
                                .font(FontId::proportional(10.5))
                                .color(win98::DARK),
                        );
                    });
                ui.add_space(2.0);
            }
        },
    );
}

fn draw_agent_mcp_tab(ui: &mut Ui, state: &mut AppState, actions: &mut Vec<UiAction>) {
    win98::group_box(
        ui,
        &format!("Подключённые серверы ({})", state.agent.mcp_servers.len()),
        |ui| {
            let mut toggle_name = None;
            let mut reconnect_name = None;
            let mut delete_name = None;
            let mut mode_changed_name = None;
            if state.agent.mcp_servers.is_empty() {
                ui.label(RichText::new("MCP-серверы не настроены").color(win98::SHADOW));
            }
            for srv in &mut state.agent.mcp_servers {
                Frame::NONE
                    .fill(win98::FACE_LIGHT)
                    .stroke(Stroke::new(1.0, win98::SHADOW))
                    .inner_margin(Margin::symmetric(6, 4))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            let mut enabled = srv.enabled;
                            if ui
                                .checkbox(
                                    &mut enabled,
                                    format!("{} [{}]", srv.name, srv.transport.as_str()),
                                )
                                .changed()
                            {
                                toggle_name = Some(srv.name.clone());
                            }
                            ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
                                if win98::small_button(ui, "Удалить", vec2(58.0, 18.0)).clicked()
                                {
                                    delete_name = Some(srv.name.clone());
                                }
                                if win98::small_button(ui, "Тест", vec2(44.0, 18.0)).clicked() {
                                    reconnect_name = Some(srv.name.clone());
                                }
                                let prev = srv.approval_mode;
                                approval_combo(
                                    ui,
                                    &format!("mcp_mode_{}", srv.name),
                                    &mut srv.approval_mode,
                                );
                                if srv.approval_mode != prev {
                                    mode_changed_name = Some(srv.name.clone());
                                }
                            });
                        });
                        ui.label(
                            RichText::new(format!("{}  |  {}", srv.target, srv.status))
                                .font(FontId::monospace(9.5))
                                .color(MUTED_TEXT),
                        );
                        if !srv.tool_names.is_empty() {
                            ui.label(
                                RichText::new(srv.tool_names.join(", "))
                                    .font(FontId::monospace(9.0))
                                    .color(win98::NAVY),
                            );
                        }
                    });
                ui.add_space(2.0);
            }
            if let Some(name) = toggle_name {
                actions.push(UiAction::ToggleMcpEnabled(name));
            }
            if let Some(name) = reconnect_name {
                actions.push(UiAction::ReconnectMcp(name));
            }
            if let Some(name) = delete_name {
                actions.push(UiAction::DeleteMcp(name));
            }
            if let Some(name) = mode_changed_name {
                actions.push(UiAction::PersistMcpMode(name));
            }
        },
    );
    ui.add_space(4.0);
    win98::group_box(
        ui,
        "Добавить / обновить MCP-сервер",
        |ui| {
            let d = &mut state.agent.mcp_draft;
            egui::Grid::new("mcp_add_grid")
                .num_columns(2)
                .spacing([10.0, 4.0])
                .show(ui, |ui| {
                    ui.label("Имя:");
                    ui.add_sized(
                        [260.0, 20.0],
                        egui::TextEdit::singleline(&mut d.name).hint_text("filesystem / github"),
                    );
                    ui.end_row();
                    ui.label("Транспорт:");
                    egui::ComboBox::from_id_salt("mcp_transport_combo")
                        .selected_text(d.transport.as_str())
                        .width(106.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut d.transport, McpTransport::Stdio, "stdio");
                            ui.selectable_value(&mut d.transport, McpTransport::Http, "http");
                        });
                    ui.end_row();
                    ui.label(if d.transport == McpTransport::Stdio {
                        "Команда:"
                    } else {
                        "URL:"
                    });
                    ui.add_sized(
                        [320.0, 20.0],
                        egui::TextEdit::singleline(&mut d.target).hint_text(
                            if d.transport == McpTransport::Stdio {
                                "npx / python"
                            } else {
                                "http://127.0.0.1:8000/mcp"
                            },
                        ),
                    );
                    ui.end_row();
                    if d.transport == McpTransport::Stdio {
                        ui.label("Аргументы:");
                        ui.add_sized(
                            [320.0, 20.0],
                            egui::TextEdit::singleline(&mut d.args_text)
                                .hint_text("-y @modelcontextprotocol/server-filesystem C:/work"),
                        );
                        ui.end_row();
                    }
                    ui.label(if d.transport == McpTransport::Stdio {
                        "Env (KEY=VAL):"
                    } else {
                        "Headers (K=V):"
                    });
                    ui.add_sized(
                        [320.0, 40.0],
                        egui::TextEdit::multiline(&mut d.env_text).desired_rows(2),
                    );
                    ui.end_row();
                    ui.label("Подтверждение:");
                    approval_combo(ui, "mcp_draft_mode", &mut d.approval_mode);
                    ui.end_row();
                });
            ui.add_space(4.0);
            if win98::button(ui, "Сохранить и подключить", vec2(168.0, 22.0)).clicked()
            {
                actions.push(UiAction::SaveMcpServer);
            }
        },
    );
}

pub fn draw_left_sidebar(ui: &mut Ui, state: &mut AppState, actions: &mut Vec<UiAction>) {
    // Property-sheet tabs at the top of the sidebar.
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        if win98::tab_button(ui, "Чаты", state.sidebar_tab == SidebarTab::Chats, 62.0).clicked()
        {
            state.sidebar_tab = SidebarTab::Chats;
        }
        if win98::tab_button(
            ui,
            "Модели (.gguf)",
            state.sidebar_tab == SidebarTab::Models,
            106.0,
        )
        .clicked()
        {
            state.sidebar_tab = SidebarTab::Models;
        }
    });
    ui.add_space(3.0);

    match state.sidebar_tab {
        SidebarTab::Chats => draw_chat_sidebar(ui, state, actions),
        SidebarTab::Models => draw_models_sidebar(ui, state, actions),
    }
}

fn draw_chat_sidebar(ui: &mut Ui, state: &mut AppState, actions: &mut Vec<UiAction>) {
    // FTS5 search field.
    let (search_rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 22.0), Sense::hover());
    ui.painter()
        .rect_filled(search_rect, CornerRadius::ZERO, win98::WHITE);
    win98::bevel_sunken(ui.painter(), search_rect);
    ui.scope_builder(
        egui::UiBuilder::new().max_rect(search_rect.shrink(3.0)),
        |ui| {
            ui.add_sized(
                ui.available_size(),
                egui::TextEdit::singleline(&mut state.chat_search)
                    .id_salt("chat_search")
                    .frame(Frame::NONE)
                    .margin(Margin::same(0))
                    .hint_text("Поиск FTS5..."),
            );
        },
    );
    ui.add_space(4.0);

    if win98::button(ui, "+ Новый чат", vec2(ui.available_width(), 22.0)).clicked() {
        actions.push(UiAction::NewChat);
    }
    ui.add_space(4.0);

    let query = state.chat_search.trim().to_lowercase();
    let use_fts = !cfg!(feature = "demo") && !query.is_empty();
    let mut picked_chat: Option<usize> = None;
    let mut picked_db_chat: Option<i64> = None;
    let mut deleted_chat: Option<usize> = None;

    egui::ScrollArea::vertical()
        .id_salt("chat_list_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            if use_fts {
                if state.fts_hits.is_empty() {
                    ui.add_space(18.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new("Ничего не найдено (FTS5)")
                                .font(FontId::proportional(11.0))
                                .color(win98::SHADOW),
                        );
                    });
                } else {
                    for hit in &state.fts_hits {
                        let title = state
                            .chats
                            .iter()
                            .find(|c| c.db_id == Some(hit.conversation_id))
                            .map(|c| c.title.as_str())
                            .unwrap_or("Чат");
                        let (rect, resp) = ui
                            .allocate_exact_size(vec2(ui.available_width(), 44.0), Sense::click());
                        let p = ui.painter();
                        p.rect_filled(
                            rect,
                            CornerRadius::ZERO,
                            if resp.hovered() {
                                win98::FACE_LIGHT
                            } else {
                                win98::FACE
                            },
                        );
                        p.text(
                            pos2(rect.min.x + 7.0, rect.min.y + 12.0),
                            Align2::LEFT_CENTER,
                            title,
                            FontId::proportional(11.5),
                            win98::NAVY,
                        );
                        p.text(
                            pos2(rect.min.x + 7.0, rect.min.y + 29.0),
                            Align2::LEFT_CENTER,
                            &hit.snippet,
                            FontId::proportional(9.5),
                            MUTED_TEXT,
                        );
                        if resp.clicked() {
                            picked_db_chat = Some(hit.conversation_id);
                        }
                    }
                }
                return;
            }

            let mut shown = 0usize;
            for chat in &state.chats {
                let matches = query.is_empty()
                    || chat.title.to_lowercase().contains(&query)
                    || chat
                        .messages
                        .iter()
                        .any(|message| message.active_text().to_lowercase().contains(&query));
                if !matches {
                    continue;
                }
                shown += 1;
                let active = state.active_chat == Some(chat.id);
                let (rect, resp) =
                    ui.allocate_exact_size(vec2(ui.available_width(), 40.0), Sense::click());
                let p = ui.painter();
                let bg = if active {
                    win98::NAVY
                } else if resp.hovered() {
                    win98::FACE_LIGHT
                } else {
                    win98::FACE
                };
                p.rect_filled(rect, CornerRadius::ZERO, bg);
                p.text(
                    pos2(rect.min.x + 7.0, rect.min.y + 12.0),
                    Align2::LEFT_CENTER,
                    &chat.title,
                    FontId::proportional(12.0),
                    if active { win98::WHITE } else { win98::DARK },
                );
                p.text(
                    pos2(rect.min.x + 7.0, rect.min.y + 27.0),
                    Align2::LEFT_CENTER,
                    chat.subtitle(),
                    FontId::proportional(9.5),
                    if active {
                        win98::FACE_LIGHT
                    } else {
                        Color32::from_rgb(0x40, 0x40, 0x40)
                    },
                );
                resp.context_menu(|ui| {
                    if ui.button("Удалить чат").clicked() {
                        deleted_chat = Some(chat.id);
                        ui.close();
                    }
                });
                if resp.clicked() {
                    picked_chat = Some(chat.id);
                }
            }
            if shown == 0 {
                ui.add_space(18.0);
                ui.vertical_centered(|ui| {
                    let text = if query.is_empty() {
                        "Нет чатов"
                    } else {
                        "Ничего не найдено"
                    };
                    ui.label(
                        RichText::new(text)
                            .font(FontId::proportional(11.0))
                            .color(win98::SHADOW),
                    );
                });
            }
        });

    if let Some(id) = picked_chat {
        state.select_chat(id);
    }
    if let Some(conv_id) = picked_db_chat {
        actions.push(UiAction::OpenChatByDbId(conv_id));
    }
    if let Some(id) = deleted_chat {
        actions.push(UiAction::DeleteChat(id));
    }
}

fn draw_models_sidebar(ui: &mut Ui, state: &mut AppState, actions: &mut Vec<UiAction>) {
    if !cfg!(feature = "demo") {
        if win98::button(ui, "Открыть .gguf...", vec2(ui.available_width(), 22.0)).clicked()
        {
            actions.push(UiAction::OpenGgufDialog);
        }
        ui.add_space(3.0);
        ui.horizontal(|ui| {
            let (rect, _) = ui.allocate_exact_size(
                vec2((ui.available_width() - 48.0).max(60.0), 21.0),
                Sense::hover(),
            );
            ui.painter()
                .rect_filled(rect, CornerRadius::ZERO, win98::WHITE);
            win98::bevel_sunken(ui.painter(), rect);
            ui.scope_builder(egui::UiBuilder::new().max_rect(rect.shrink(3.0)), |ui| {
                ui.add_sized(
                    ui.available_size(),
                    egui::TextEdit::singleline(&mut state.model_path_input)
                        .id_salt("gguf_path_input")
                        .frame(Frame::NONE)
                        .margin(Margin::same(0))
                        .hint_text("Путь к .gguf"),
                );
            });
            if win98::small_button(ui, "Ок", vec2(40.0, 21.0)).clicked() {
                let path = state.model_path_input.trim().trim_matches('"').to_owned();
                if !path.is_empty() {
                    actions.push(UiAction::OpenGgufPath(PathBuf::from(path)));
                }
            }
        });
        if state.inspect_busy {
            ui.label(
                RichText::new("Инспекция заголовка GGUF...")
                    .font(FontId::proportional(10.0))
                    .color(win98::NAVY),
            );
        }
        ui.add_space(4.0);
    }

    let mut picked_model: Option<usize> = None;
    egui::ScrollArea::vertical()
        .id_salt("model_list_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            if state.models.is_empty() {
                ui.add_space(18.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("Модели не добавлены")
                            .font(FontId::proportional(11.0))
                            .color(win98::SHADOW),
                    );
                });
                return;
            }
            for (index, model) in state.models.iter().enumerate() {
                let active = state.current_model().is_some() && state.model_idx == index;
                let (rect, resp) =
                    ui.allocate_exact_size(vec2(ui.available_width(), 44.0), Sense::click());
                let p = ui.painter();
                let bg = if active {
                    win98::NAVY
                } else if resp.hovered() {
                    win98::FACE_LIGHT
                } else {
                    win98::FACE
                };
                p.rect_filled(rect, CornerRadius::ZERO, bg);
                p.text(
                    pos2(rect.min.x + 7.0, rect.min.y + 13.0),
                    Align2::LEFT_CENTER,
                    &model.name,
                    FontId::proportional(11.5),
                    if active { win98::WHITE } else { win98::DARK },
                );
                let mut meta = format!(
                    "{} сл. · {:.2} GiB · {} KV",
                    model.layers, model.weights_gib, model.kv_heads
                );
                if model.is_moe {
                    meta.push_str(" · MoE");
                }
                if let Some(gguf) = &model.gguf
                    && let (Some(no), Some(count)) =
                        (gguf.summary.split_no, gguf.summary.split_count)
                    && count > 1
                {
                    meta.push_str(&format!(" · {no}/{count}"));
                }
                p.text(
                    pos2(rect.min.x + 7.0, rect.min.y + 30.0),
                    Align2::LEFT_CENTER,
                    meta,
                    FontId::proportional(9.5),
                    if active {
                        win98::FACE_LIGHT
                    } else {
                        Color32::from_rgb(0x40, 0x40, 0x40)
                    },
                );
                if let Some(path) = &model.path {
                    resp.clone().on_hover_text(path.display().to_string());
                }
                if resp.clicked() {
                    picked_model = Some(index);
                }
            }
        });
    if let Some(index) = picked_model {
        actions.push(UiAction::SelectModel(index));
    }
}

pub fn draw_center_chat(ui: &mut Ui, state: &mut AppState, actions: &mut Vec<UiAction>) {
    // Header: chat title, template tag, sampling dropdown, live KV occupancy.
    let title = state
        .active_chat()
        .map(|chat| chat.title.clone())
        .unwrap_or_else(|| "Нет чата".into());
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(title)
                .font(FontId::proportional(13.0))
                .color(win98::DARK),
        );
        let has_template = state
            .current_model()
            .and_then(|m| m.gguf.as_ref())
            .is_some_and(|g| g.summary.chat_template.is_some());
        if cfg!(feature = "demo") || has_template {
            win98::tag(ui, "chat_template")
                .on_hover_text("Шаблон чата обнаружен в tokenizer.chat_template");
        } else if state.is_openai_backend() {
            win98::tag(ui, "messages[]").on_hover_text("Роли system/user/assistant через API");
        } else {
            win98::tag(ui, "plain prompt").on_hover_text("В GGUF нет tokenizer.chat_template");
        }
        if !cfg!(feature = "demo")
            && state.agent.settings.agent_enabled
            && state
                .capabilities
                .as_ref()
                .is_some_and(|c| c.supports_tools)
        {
            win98::tag(ui, "tools").on_hover_text("Multi-step agent / MCP / SKILL.md включены");
        }
        egui::ComboBox::from_id_salt("sampling_combo")
            .selected_text("Сэмплинг")
            .width(86.0)
            .show_ui(ui, |ui| {
                let presets = ["Balanced · T 0.8", "Precise · T 0.2", "Creative · T 1.0"];
                for (index, label) in presets.iter().enumerate() {
                    ui.selectable_value(&mut state.sampling_preset, index, *label);
                }
            });
        egui::ComboBox::from_id_salt("max_tokens_combo")
            .selected_text(format!("max {}", state.max_tokens))
            .width(82.0)
            .show_ui(ui, |ui| {
                for preset in [512u32, 1024, 2048, 4096, 8192, 16384] {
                    ui.selectable_value(&mut state.max_tokens, preset, format!("{preset} ток."));
                }
                if ui
                    .selectable_label(
                        state.max_tokens == state.n_ctx,
                        format!("Весь ctx ({})", state.n_ctx),
                    )
                    .clicked()
                {
                    state.max_tokens = state.n_ctx;
                    ui.close();
                }
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Точно:");
                    ui.add(
                        egui::DragValue::new(&mut state.max_tokens)
                            .range(16..=131_072)
                            .speed(64.0),
                    );
                });
            });
        egui::ComboBox::from_id_salt("reasoning_effort_combo")
            .selected_text(format!("think: {}", state.reasoning_effort.label()))
            .width(88.0)
            .show_ui(ui, |ui| {
                for effort in ReasoningEffort::ALL {
                    ui.selectable_value(&mut state.reasoning_effort, effort, effort.label());
                }
            });
        ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new(format!("KV: {} / {}", state.kv_used_tokens(), state.n_ctx))
                    .font(FontId::monospace(10.5))
                    .color(win98::DARK),
            );
        });
    });
    ui.add_space(2.0);

    // Split the remaining area explicitly: the input row (plus optional attachment chips
    // and inline tool approval bar) must stay visible below the chat viewport.
    let chips_h = if !state.agent.pending_attachments.is_empty() {
        24.0
    } else {
        0.0
    };
    let approval_h = if let Some(approval) = &state.agent.pending_approval {
        if approval.reason.is_some() {
            94.0
        } else {
            76.0
        }
    } else {
        0.0
    };
    let input_area_h: f32 = 70.0 + chips_h + approval_h;
    let remaining = ui.available_rect_before_wrap();
    let bottom = remaining.max.y.min(ui.clip_rect().max.y);
    let input_height = input_area_h.min((bottom - remaining.min.y).max(0.0));
    let input_rect = Rect::from_min_max(
        pos2(remaining.min.x, bottom - input_height),
        pos2(remaining.max.x, bottom),
    );
    let chat_rect = Rect::from_min_max(
        remaining.min,
        pos2(
            remaining.max.x,
            (input_rect.min.y - 3.0).max(remaining.min.y),
        ),
    );

    let mut picked_branch: Option<(usize, i32)> = None;
    let mut regen_idx: Option<usize> = None;
    let mut toggle_reasoning_idx: Option<usize> = None;
    let mut toggle_step_idx: Option<(usize, usize)> = None;

    ui.scope_builder(egui::UiBuilder::new().max_rect(chat_rect), |ui| {
        egui::ScrollArea::vertical()
            .id_salt("chat_scroll")
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                let Some(chat) = state.active_chat() else {
                    empty_chat_message(
                        ui,
                        "Нет активного чата",
                        "Создайте чат в боковой панели слева.",
                    );
                    return;
                };
                if chat.messages.is_empty() {
                    empty_chat_message(ui, "Нет сообщений", "Напишите сообщение ниже.");
                    return;
                }
                let can_act = state.can_send_message();
                for (idx, message) in chat.messages.iter().enumerate() {
                    draw_message_card(
                        ui,
                        idx,
                        message,
                        can_act,
                        &mut picked_branch,
                        &mut regen_idx,
                        &mut toggle_reasoning_idx,
                        &mut toggle_step_idx,
                    );
                    ui.add_space(5.0);
                }
            });
    });

    if let Some(idx) = toggle_reasoning_idx
        && let Some(chat) = state.active_chat_mut()
        && let Some(message) = chat.messages.get_mut(idx)
    {
        message.show_reasoning = !message.show_reasoning;
    }
    if let Some((msg_idx, step_idx)) = toggle_step_idx
        && let Some(chat) = state.active_chat_mut()
        && let Some(message) = chat.messages.get_mut(msg_idx)
        && let Some(step) = message.active_steps_mut().get_mut(step_idx)
    {
        step.expanded = !step.expanded;
    }

    if let Some((idx, delta)) = picked_branch {
        actions.push(UiAction::SwitchBranch {
            msg_idx: idx,
            delta,
        });
    }
    if let Some(idx) = regen_idx {
        actions.push(UiAction::Regenerate(idx));
    }

    // Input area: optional approval bar, optional attachment chips, edit box, action row.
    let mut remove_attach_idx: Option<usize> = None;
    ui.scope_builder(egui::UiBuilder::new().max_rect(input_rect), |ui| {
        if let Some(approval) = state.agent.pending_approval.clone() {
            Frame::NONE
                .fill(Color32::from_rgb(0xFF, 0xF5, 0xD6))
                .stroke(Stroke::new(1.0, win98::BAR_KV))
                .inner_margin(Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "Подтверждение инструмента: {}",
                                approval.tool_name
                            ))
                            .font(FontId::proportional(11.0))
                            .color(win98::DARK),
                        );
                        ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
                            if win98::small_button(ui, "Отклонить", vec2(74.0, 19.0)).clicked()
                            {
                                actions.push(UiAction::DenyTool);
                            }
                            if win98::small_button(ui, "Всегда в чате", vec2(92.0, 19.0)).clicked()
                            {
                                actions.push(UiAction::ApproveToolInChat);
                            }
                            if win98::small_button(ui, "Разрешить раз", vec2(94.0, 19.0)).clicked()
                            {
                                actions.push(UiAction::ApproveToolOnce);
                            }
                        });
                    });
                    if let Some(reason) = &approval.reason {
                        ui.label(
                            RichText::new(reason)
                                .font(FontId::proportional(10.5))
                                .color(win98::BAR_OOM),
                        );
                    }
                    let preview: String = approval.args_json.chars().take(180).collect();
                    ui.label(
                        RichText::new(preview)
                            .font(FontId::monospace(9.5))
                            .color(MUTED_TEXT),
                    );
                });
            ui.add_space(3.0);
        }

        if !state.agent.pending_attachments.is_empty() {
            ui.horizontal_wrapped(|ui| {
                for (i, att) in state.agent.pending_attachments.iter().enumerate() {
                    Frame::NONE
                        .fill(win98::FACE_LIGHT)
                        .stroke(Stroke::new(1.0, win98::SHADOW))
                        .inner_margin(Margin::symmetric(5, 1))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                ui.label(
                                    RichText::new(format!(
                                        "{} ({})",
                                        att.name,
                                        format_bytes(att.size_bytes)
                                    ))
                                    .font(FontId::monospace(9.5))
                                    .color(win98::DARK),
                                );
                                if ui.small_button("×").clicked() {
                                    remove_attach_idx = Some(i);
                                }
                            });
                        });
                }
            });
            ui.add_space(2.0);
        }

        let (edit_outer, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), 40.0), Sense::hover());
        ui.painter()
            .rect_filled(edit_outer, CornerRadius::ZERO, win98::WHITE);
        win98::bevel_sunken(ui.painter(), edit_outer);

        let can_send = state.can_send_message();
        let mut submitted_by_enter = false;
        ui.scope_builder(
            egui::UiBuilder::new().max_rect(edit_outer.shrink(4.0)),
            |ui| {
                let hint = if can_send || cfg!(feature = "demo") {
                    "Напиши сообщение... (Enter — отправить, Shift+Enter — новая строка)"
                } else {
                    "Сначала загрузите модель кнопкой «Загрузить»"
                };
                let response = ui.add_sized(
                    ui.available_size(),
                    egui::TextEdit::multiline(&mut state.draft)
                        .id_salt("chat_input")
                        .frame(Frame::NONE)
                        .margin(Margin::same(0))
                        .return_key(egui::KeyboardShortcut::new(
                            egui::Modifiers::SHIFT,
                            egui::Key::Enter,
                        ))
                        .hint_text(hint),
                );
                let enter_pressed =
                    ui.input(|input| input.key_pressed(egui::Key::Enter) && !input.modifiers.shift);
                if enter_pressed && can_send && (response.has_focus() || response.lost_focus()) {
                    submitted_by_enter = true;
                    response.request_focus();
                }
            },
        );

        let action_row = Rect::from_min_size(
            pos2(edit_outer.min.x, edit_outer.max.y + 3.0),
            vec2(edit_outer.width(), 22.0),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(action_row), |ui| {
            ui.horizontal(|ui| {
                if !cfg!(feature = "demo")
                    && win98::button(ui, "+ Файл", vec2(62.0, 22.0)).clicked()
                {
                    actions.push(UiAction::PickAttachments);
                }
                let token_estimate = state.draft.chars().count() / 4;
                ui.label(
                    RichText::new(format!("~{token_estimate} ток."))
                        .font(FontId::monospace(9.5))
                        .color(win98::SHADOW),
                );
                if !state.agent.active_step_label.is_empty() {
                    ui.label(
                        RichText::new(&state.agent.active_step_label)
                            .font(FontId::monospace(9.5))
                            .color(win98::NAVY),
                    );
                }
                ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
                    if state.generating {
                        if win98::button(ui, "Стоп", vec2(84.0, 22.0)).clicked() {
                            actions.push(UiAction::CancelGeneration);
                        }
                    } else {
                        let clicked = ui
                            .add_enabled_ui(can_send, |ui| {
                                win98::button(ui, "Отправить", vec2(88.0, 22.0))
                            })
                            .inner
                            .clicked();
                        if can_send && (clicked || submitted_by_enter) {
                            actions.push(UiAction::SendDraft);
                        }
                    }
                });
            });
        });
    });
    if let Some(i) = remove_attach_idx {
        state.agent.pending_attachments.remove(i);
    }
}

fn empty_chat_message(ui: &mut Ui, title: &str, hint: &str) {
    ui.add_space(24.0);
    ui.vertical_centered(|ui| {
        ui.label(
            RichText::new(title)
                .font(FontId::proportional(12.0))
                .color(win98::SHADOW),
        );
        ui.label(
            RichText::new(hint)
                .font(FontId::proportional(11.0))
                .color(win98::SHADOW),
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_message_card(
    ui: &mut Ui,
    idx: usize,
    message: &ChatMessage,
    can_act: bool,
    picked_branch: &mut Option<(usize, i32)>,
    regen_idx: &mut Option<usize>,
    toggle_reasoning_idx: &mut Option<usize>,
    toggle_step_idx: &mut Option<(usize, usize)>,
) {
    let (bg, border, accent) = if message.is_user {
        (
            Color32::from_rgb(0xE2, 0xE8, 0xF1),
            Color32::from_rgb(0x9A, 0x9F, 0xAB),
            win98::NAVY,
        )
    } else {
        (
            Color32::from_rgb(0xF3, 0xF0, 0xE3),
            Color32::from_rgb(0x9C, 0x9A, 0x8A),
            win98::LAYER_GPU,
        )
    };

    let card = Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .inner_margin(Margin {
            left: 10,
            right: 8,
            top: 4,
            bottom: 6,
        })
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                if message.is_user {
                    ui.label(
                        RichText::new("USER")
                            .font(FontId::monospace(10.5))
                            .color(win98::NAVY),
                    );
                } else {
                    let reasoning = message.active_reasoning();
                    let body = message.active_text();
                    let header = if message.tokens > 0 && message.tps > 0.0 {
                        format!(
                            "ASSISTANT  ·  {:.1} t/s  ·  prefill {:.0} t/s  ·  {} tok",
                            message.tps, message.prefill_tps, message.tokens
                        )
                    } else if message.tokens > 0 {
                        format!("ASSISTANT  ·  — t/s  ·  {} tok", message.tokens)
                    } else if !reasoning.is_empty() && body.is_empty() {
                        "ASSISTANT  ·  размышление...".to_owned()
                    } else {
                        "ASSISTANT  ·  генерация...".to_owned()
                    };
                    ui.label(
                        RichText::new(header)
                            .font(FontId::monospace(10.0))
                            .color(win98::DARK),
                    );
                    if can_act {
                        ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
                            if win98::small_button(ui, "Регенерировать", vec2(88.0, 17.0)).clicked()
                            {
                                *regen_idx = Some(idx);
                            }
                            if message.branches.len() > 1 {
                                if win98::small_button(ui, ">", vec2(16.0, 17.0)).clicked() {
                                    *picked_branch = Some((idx, 1));
                                }
                                ui.label(
                                    RichText::new(format!(
                                        "{}/{}",
                                        message.active_branch + 1,
                                        message.branches.len()
                                    ))
                                    .font(FontId::monospace(9.5))
                                    .color(win98::DARK),
                                );
                                if win98::small_button(ui, "<", vec2(16.0, 17.0)).clicked() {
                                    *picked_branch = Some((idx, -1));
                                }
                            }
                        });
                    }
                }
            });
            ui.add_space(2.0);
            let reasoning = message.active_reasoning();
            if !message.is_user && !reasoning.is_empty() {
                let arrow = if message.show_reasoning { "▼" } else { "▶" };
                let label = format!("{arrow} Мысли ({} симв.)", reasoning.chars().count());
                if win98::small_button(ui, &label, vec2(120.0, 17.0)).clicked() {
                    *toggle_reasoning_idx = Some(idx);
                }
                if message.show_reasoning {
                    Frame::NONE
                        .fill(Color32::from_rgb(0xE8, 0xE4, 0xD6))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(0xA8, 0xA4, 0x94)))
                        .inner_margin(Margin::symmetric(7, 4))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                RichText::new(reasoning)
                                    .font(FontId::monospace(10.0))
                                    .color(MUTED_TEXT),
                            );
                        });
                }
                ui.add_space(3.0);
            }
            let steps = message.active_steps();
            if !message.is_user && !steps.is_empty() {
                for (step_i, step) in steps.iter().enumerate() {
                    let arrow = if step.expanded { "▼" } else { "▶" };
                    let marker = if step.is_error { "!" } else { "*" };
                    let label = format!(
                        "{arrow} [{marker}] шаг #{} · {} · {} ms",
                        step.step_index + 1,
                        step.tool_name,
                        step.duration_ms
                    );
                    let resp = win98::small_button(
                        ui,
                        &label,
                        vec2(ui.available_width().min(320.0), 17.0),
                    );
                    if resp.clicked() {
                        *toggle_step_idx = Some((idx, step_i));
                    }
                    if step.expanded {
                        let bg_step = if step.is_error {
                            Color32::from_rgb(0xF6, 0xDF, 0xDC)
                        } else {
                            Color32::from_rgb(0xE6, 0xEB, 0xE2)
                        };
                        let border_step = if step.is_error {
                            win98::BAR_OOM
                        } else {
                            Color32::from_rgb(0x90, 0xA0, 0x90)
                        };
                        Frame::NONE
                            .fill(bg_step)
                            .stroke(Stroke::new(1.0, border_step))
                            .inner_margin(Margin::symmetric(6, 3))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(
                                    RichText::new(format!("args: {}", step.args_json))
                                        .font(FontId::monospace(9.5))
                                        .color(MUTED_TEXT),
                                );
                                let preview: String = step.output_text.chars().take(4000).collect();
                                ui.label(
                                    RichText::new(preview)
                                        .font(FontId::monospace(9.5))
                                        .color(win98::DARK),
                                );
                            });
                    }
                }
                ui.add_space(3.0);
            }
            if message.is_user && !message.attachments.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    for att in &message.attachments {
                        win98::tag(
                            ui,
                            &format!("{} ({})", att.name, format_bytes(att.size_bytes)),
                        )
                        .on_hover_text(&att.path);
                    }
                });
                ui.add_space(2.0);
            }
            let body = message.active_text();
            if !body.is_empty() {
                let width = ui.available_width();
                draw_inline_markdown(ui, body, width);
            }
        });

    // Colored vertical accent stripe, like the reference cards.
    let rect = card.response.rect;
    ui.painter().rect_filled(
        Rect::from_min_max(rect.min, pos2(rect.min.x + 3.0, rect.max.y)),
        CornerRadius::ZERO,
        accent,
    );
}

pub fn draw_right_memory_panel(ui: &mut Ui, state: &mut AppState, actions: &mut Vec<UiAction>) {
    let Some(model) = state.current_model().cloned() else {
        win98::group_box(ui, "ПАМЯТЬ", |ui| {
            ui.label(RichText::new("Модель не выбрана").font(FontId::proportional(11.5)));
            if state.telemetry.has_live_hw {
                ui.add_space(4.0);
                let t = &state.telemetry;
                if t.gpu_is_unified {
                    draw_segmented_bar(
                        ui,
                        "RAM + iGPU (общий пул)",
                        t.ram_total_gib,
                        &[(t.ram_used_gib, win98::BAR_OTHER, "ОС/программы")],
                        false,
                    );
                } else {
                    if let Some(vram_total) = t.vram_total_gib {
                        let used = t.vram_used_gib.unwrap_or(0.0);
                        draw_segmented_bar(
                            ui,
                            &format!("VRAM  {}", short_gpu_name(&t.gpu_label)),
                            vram_total,
                            &[(used, win98::BAR_OTHER, "Система")],
                            false,
                        );
                        if t.vram_used_gib.is_none() {
                            ui.label(
                                RichText::new("Системный счётчик VRAM недоступен (н/д)")
                                    .font(FontId::proportional(9.5))
                                    .color(win98::SHADOW),
                            );
                        }
                    }
                    draw_segmented_bar(
                        ui,
                        "RAM  (ОЗУ)",
                        t.ram_total_gib,
                        &[(t.ram_used_gib, win98::BAR_OTHER, "ОС/программы")],
                        false,
                    );
                }
            }
            ui.add_space(4.0);
            if cfg!(feature = "demo") {
                ui.label(
                    RichText::new("Демо-прототип: cargo run -p app-gui --features demo")
                        .font(FontId::monospace(9.0))
                        .color(win98::SHADOW),
                );
            } else if win98::button(ui, "Открыть .gguf...", vec2(128.0, 22.0)).clicked() {
                actions.push(UiAction::OpenGgufDialog);
            }
        });
        ui.add_space(3.0);
        draw_telemetry_group(ui, state);
        return;
    };

    let layers = model.layers;
    let is_moe = model.is_moe;
    let moe_frac = model.moe_exps_frac;
    let gpu_layers = state.gpu_layers.min(layers);
    let vram_cap = state.vram_cap_gib;
    let ram_cap = state.ram_cap_gib;
    let plan_est = state.estimate_for(MemViewMode::Plan);
    let fact_est = state.estimate_for(MemViewMode::Fact);
    let shown_est = match state.mem_mode {
        MemViewMode::Plan => &plan_est,
        MemViewMode::Fact | MemViewMode::Diff => &fact_est,
    };
    let delta_compute_mib =
        ((fact_est.vram_compute - plan_est.vram_compute) * 1024.0).round() as i32;
    let unified = !cfg!(feature = "demo") && state.telemetry.gpu_is_unified;

    // Header with Plan / Fact / Diff toggle.
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("ПАМЯТЬ")
                .font(FontId::proportional(12.0))
                .color(win98::DARK),
        );
        ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
            if win98::toggle_button(ui, "Сверка", state.mem_mode == MemViewMode::Diff).clicked()
            {
                state.mem_mode = MemViewMode::Diff;
            }
            if win98::toggle_button(ui, "Факт", state.mem_mode == MemViewMode::Fact).clicked() {
                state.mem_mode = MemViewMode::Fact;
            }
            if win98::toggle_button(ui, "План", state.mem_mode == MemViewMode::Plan).clicked() {
                state.mem_mode = MemViewMode::Plan;
            }
        });
    });
    ui.add_space(3.0);

    let (group_title, group_badge) = if cfg!(feature = "demo") {
        ("план + NVML Δ", format!("+{delta_compute_mib} MiB compute"))
    } else if state.mem_mode != MemViewMode::Plan
        && let Some(placement) = &state.active_placement
    {
        if placement.exact_from_backend {
            (
                "факт бэкенда",
                format!(
                    "{}/{} · {delta_compute_mib:+} MiB",
                    placement.offloaded_layers, placement.total_layers
                ),
            )
        } else {
            (
                "оценка воркера (не точно)",
                format!(
                    "{}/{} · exact=false",
                    placement.offloaded_layers, placement.total_layers
                ),
            )
        }
    } else {
        ("план GGUF (без весов)", "по заголовку".into())
    };

    let vram_overflow = !unified && vram_cap > 0.0 && shown_est.vram_total() > vram_cap;
    let ram_total_display = if unified {
        shown_est.ram_total() + shown_est.vram_weights + shown_est.vram_kv + shown_est.vram_compute
    } else {
        shown_est.ram_total()
    };
    let ram_overflow = ram_cap > 0.0 && ram_total_display > ram_cap;

    win98::group_box_badge(ui, group_title, &group_badge, |ui| {
        if unified {
            draw_segmented_bar(
                ui,
                "Общий пул RAM + iGPU",
                ram_cap,
                &[
                    (shown_est.vram_weights, win98::BAR_WEIGHTS_GPU, "Веса GPU"),
                    (shown_est.ram_weights, win98::BAR_WEIGHTS_CPU, "Веса CPU"),
                    (shown_est.vram_kv + shown_est.ram_kv, win98::BAR_KV, "KV"),
                    (
                        shown_est.vram_compute + shown_est.ram_compute,
                        win98::BAR_COMPUTE,
                        "Compute",
                    ),
                    (shown_est.ram_other, win98::BAR_OTHER, "ОС/UI"),
                ],
                ram_overflow,
            );
            split_row(
                ui,
                &format!(
                    "{gpu_layers} GPU / {} CPU",
                    layers.saturating_sub(gpu_layers)
                ),
                "единая память (не складывается с VRAM)",
                FontId::monospace(8.5),
                if ram_overflow {
                    win98::BAR_OOM
                } else {
                    MUTED_TEXT
                },
            );
        } else {
            let vram_label = if state.telemetry.has_live_gpu {
                format!("VRAM  {}", short_gpu_name(&state.telemetry.gpu_label))
            } else {
                "VRAM  CUDA0".into()
            };
            draw_segmented_bar(
                ui,
                &vram_label,
                vram_cap,
                &[
                    (shown_est.vram_weights, win98::BAR_WEIGHTS_GPU, "Веса GPU"),
                    (shown_est.vram_kv, win98::BAR_KV, "KV"),
                    (shown_est.vram_compute, win98::BAR_COMPUTE, "Compute"),
                    (shown_est.vram_other, win98::BAR_OTHER, "ОС"),
                ],
                vram_overflow,
            );
            let vram_info = match state.mem_mode {
                MemViewMode::Plan => format!("план {:.2} GiB", plan_est.vram_total()),
                MemViewMode::Fact => format!("факт {:.2} GiB", fact_est.vram_total()),
                MemViewMode::Diff => format!(
                    "план {:.2} vs факт {:.2}",
                    plan_est.vram_total(),
                    fact_est.vram_total()
                ),
            };
            split_row(
                ui,
                &format!("{gpu_layers} слоёв GPU"),
                &vram_info,
                FontId::monospace(9.0),
                if vram_overflow {
                    win98::BAR_OOM
                } else {
                    MUTED_TEXT
                },
            );
            ui.add_space(3.0);

            draw_segmented_bar(
                ui,
                "RAM  (ОЗУ)",
                ram_cap,
                &[
                    (shown_est.ram_weights, win98::BAR_WEIGHTS_CPU, "Веса CPU"),
                    (shown_est.ram_kv, win98::BAR_KV, "KV"),
                    (shown_est.ram_compute, win98::BAR_COMPUTE, "Compute"),
                    (shown_est.ram_other, win98::BAR_OTHER, "ОС/UI"),
                ],
                ram_overflow,
            );
            let free_ram = (ram_cap - shown_est.ram_total()).max(0.0);
            split_row(
                ui,
                &format!("{} слоёв CPU", layers.saturating_sub(gpu_layers)),
                &format!("своб. {free_ram:.2} GiB"),
                FontId::monospace(9.0),
                if ram_overflow {
                    win98::BAR_OOM
                } else {
                    MUTED_TEXT
                },
            );
        }

        ui.add_space(3.0);
        draw_legend(
            ui,
            &[
                ("Веса GPU", win98::BAR_WEIGHTS_GPU),
                ("Веса CPU", win98::BAR_WEIGHTS_CPU),
                ("KV", win98::BAR_KV),
                ("Compute", win98::BAR_COMPUTE),
                ("ОС/UI", win98::BAR_OTHER),
            ],
        );
        if !cfg!(feature = "demo") && state.telemetry.has_live_hw {
            let live_vram = match (
                state.telemetry.vram_used_gib,
                state.telemetry.vram_total_gib,
            ) {
                (Some(u), Some(t)) if !state.telemetry.gpu_is_unified => {
                    format!("VRAM {u:.2}/{t:.2} · ")
                }
                (None, Some(t)) if !state.telemetry.gpu_is_unified => {
                    format!("VRAM н/д/{t:.2} · ")
                }
                _ => String::new(),
            };
            ui.label(
                RichText::new(format!(
                    "Сейчас в системе: {live_vram}RAM {:.2}/{:.2} GiB",
                    state.telemetry.ram_used_gib, state.telemetry.ram_total_gib
                ))
                .font(FontId::monospace(8.5))
                .color(MUTED_TEXT),
            );
        }
        if let Some(gguf) = &model.gguf
            && let (Some(no), Some(count)) = (gguf.summary.split_no, gguf.summary.split_count)
            && count > 1
        {
            ui.label(
                RichText::new(format!(
                    "⚠ Мульти-шард GGUF ({no}/{count}): веса показаны только для этого файла"
                ))
                .font(FontId::proportional(9.5))
                .color(win98::BAR_COMPUTE),
            );
        }
        if let Some(caveat) = shown_est.kv_caveat {
            ui.label(
                RichText::new(format!("⚠ KV: {caveat}"))
                    .font(FontId::proportional(9.5))
                    .color(win98::BAR_COMPUTE),
            );
        }
        if vram_overflow {
            ui.label(
                RichText::new("⚠ Расчёт превышает VRAM: уменьши слои, KV или n_ctx")
                    .font(FontId::proportional(10.0))
                    .color(win98::BAR_OOM),
            );
        }
        if ram_overflow {
            ui.label(
                RichText::new("⚠ Расчёт превышает RAM: уменьши число слоёв CPU или n_ctx")
                    .font(FontId::proportional(10.0))
                    .color(win98::BAR_OOM),
            );
        }
    });

    ui.add_space(3.0);
    let supports_kv_quant = state
        .capabilities
        .as_ref()
        .is_none_or(|caps| caps.supports_kv_quant);
    let supports_ot = state
        .capabilities
        .as_ref()
        .is_none_or(|caps| caps.supports_tensor_override);
    let kv_label = if (shown_est.kv_total_max_gib - shown_est.kv_total_min_gib).abs() > 0.005 {
        format!(
            "{:.2}–{:.2} GiB",
            shown_est.kv_total_min_gib, shown_est.kv_total_max_gib
        )
    } else {
        format!("{:.2} GiB", shown_est.kv_total_max_gib)
    };

    win98::group_box(ui, "РАЗМЕЩЕНИЕ И КОНТЕКСТ", |ui| {
        const LABEL_W: f32 = 78.0;
        const VALUE_W: f32 = 48.0;

        ui.horizontal(|ui| {
            ui.add_sized(
                [LABEL_W, 16.0],
                egui::Label::new(RichText::new("n_gpu_layers").font(FontId::monospace(9.5)))
                    .halign(egui::Align::LEFT),
            );
            let slider_w = (ui.available_width() - VALUE_W - 4.0).max(40.0);
            ui.add_sized(
                [slider_w, 18.0],
                egui::Slider::new(&mut state.gpu_layers, 0..=layers).show_value(false),
            );
            ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{} / {}", state.gpu_layers.min(layers), layers))
                        .font(FontId::monospace(9.5)),
                );
            });
        });

        ui.horizontal(|ui| {
            ui.add_sized(
                [LABEL_W, 16.0],
                egui::Label::new(RichText::new("Контекст n_ctx").font(FontId::monospace(9.5)))
                    .halign(egui::Align::LEFT),
            );
            let slider_w = (ui.available_width() - VALUE_W - 4.0).max(40.0);
            ui.add_sized(
                [slider_w, 18.0],
                egui::Slider::new(&mut state.n_ctx, 2048..=32768)
                    .step_by(2048.0)
                    .show_value(false),
            );
            ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(state.n_ctx.to_string()).font(FontId::monospace(9.5)));
            });
        });

        ui.horizontal(|ui| {
            ui.add_sized(
                [LABEL_W, 16.0],
                egui::Label::new(RichText::new("KV-кэш").font(FontId::monospace(9.5)))
                    .halign(egui::Align::LEFT),
            );
            ui.add_enabled_ui(supports_kv_quant, |ui| {
                for quant in [KvQuant::F16, KvQuant::Q8_0, KvQuant::Q4_0] {
                    if win98::toggle_button(ui, quant.label(), state.kv_quant == quant).clicked() {
                        state.kv_quant = quant;
                    }
                }
            })
            .response
            .on_disabled_hover_text("Текущий бэкенд не поддерживает квантование KV-кэша");
            ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(kv_label).font(FontId::monospace(9.5)));
            });
        });
    });

    ui.add_space(3.0);
    let has_real_gguf = model.gguf.is_some();
    win98::group_box(
        ui,
        "СТЕК СЛОЁВ (EMBED · BLK.0..N · OUTPUT)",
        |ui| {
            split_row(
                ui,
                &format!("GPU: {gpu_layers}/{layers}"),
                &format!("CPU: {}/{layers}", layers.saturating_sub(gpu_layers)),
                FontId::proportional(10.5),
                win98::DARK,
            );
            if is_moe && supports_ot {
                ui.label(
                    RichText::new("ЛКМ — граница GPU, ПКМ по MoE-слою — -ot экспертов на CPU")
                        .font(FontId::proportional(9.0))
                        .color(win98::SHADOW),
                );
            }
            ui.add_space(2.0);
            let white_rect = Frame::NONE
                .fill(win98::WHITE)
                .inner_margin(Margin::same(3))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    egui::ScrollArea::vertical()
                        .id_salt("layer_stack_scroll")
                        .max_height(243.0)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 0.0;
                            draw_layer_rows(
                                ui,
                                state,
                                shown_est,
                                layers,
                                is_moe,
                                moe_frac,
                                gpu_layers,
                                has_real_gguf,
                                supports_ot,
                            );
                        });
                })
                .response
                .rect;
            win98::bevel_sunken(ui.painter(), white_rect);
        },
    );

    ui.add_space(3.0);
    draw_telemetry_group(ui, state);

    ui.add_space(3.0);
    win98::group_box(ui, "MEMORY_CALIBRATIONS (ПОСЛЕДНИЕ 3)", |ui| {
        draw_calibrations_table(ui, &state.telemetry.calibrations);
    });
}

fn draw_telemetry_group(ui: &mut Ui, state: &AppState) {
    let telemetry = &state.telemetry;
    let telemetry_badge = if cfg!(feature = "demo") {
        format!(
            "{} {:.0}% · {:.0}°C · {:.0}W · CPU {:.0}%",
            telemetry.gpu_label,
            telemetry.gpu_util_pct,
            telemetry.temp_c,
            telemetry.power_w,
            telemetry.cpu_util_pct
        )
    } else if telemetry.has_live_hw {
        format!(
            "{} {} · {} · {} · CPU {:.0}%",
            short_gpu_name(&telemetry.gpu_label),
            format_opt_u32(telemetry.gpu_util_opt, "%"),
            format_opt_u32(telemetry.temp_c_opt, "°C"),
            format_opt_f32(telemetry.power_w_opt, "W"),
            telemetry.cpu_util_pct
        )
    } else {
        "ожидание hw-telemetry...".into()
    };
    win98::group_box_badge(ui, "ТЕЛЕМЕТРИЯ", &telemetry_badge, |ui| {
        ui.columns(2, |columns| {
            draw_telemetry_graph(
                &mut columns[0],
                "gen t/s",
                &format!("{:.1}", telemetry.gen_tps),
                &telemetry.gen_history,
                win98::CRT_LIME,
            );
            draw_telemetry_graph(
                &mut columns[1],
                "prefill t/s",
                &format!("{:.0}", telemetry.prefill_tps),
                &telemetry.prefill_history,
                win98::CRT_AMBER,
            );
        });
        if !cfg!(feature = "demo") && telemetry.has_live_hw {
            let rss = telemetry
                .worker_rss_gib
                .map(|v| format!("{v:.2} GiB"))
                .unwrap_or_else(|| "—".into());
            let w_vram = telemetry
                .vram_worker_gib
                .map(|v| format!("{v:.2} GiB"))
                .unwrap_or_else(|| "н/д".into());
            let shared = match (telemetry.shared_used_gib, telemetry.shared_total_gib) {
                (Some(used), Some(total)) => format!("{used:.2}/{total:.1} GiB"),
                (Some(used), None) => format!("{used:.2} GiB"),
                (None, Some(total)) => format!("н/д/{total:.1} GiB"),
                (None, None) => "н/д".into(),
            };
            ui.label(
                RichText::new(format!(
                    "воркер RSS: {rss} · VRAM: {w_vram} · shared: {shared}"
                ))
                .font(FontId::monospace(8.5))
                .color(MUTED_TEXT),
            );
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_layer_rows(
    ui: &mut Ui,
    state: &mut AppState,
    est: &crate::state::MemoryEstimate,
    layers: usize,
    is_moe: bool,
    moe_frac: f32,
    gpu_layers: usize,
    has_real_gguf: bool,
    supports_ot: bool,
) {
    let max_weight = est
        .layer_weights_gib
        .iter()
        .copied()
        .chain([est.embed_gib, est.output_gib])
        .fold(0.01_f32, f32::max);
    let max_total = (0..layers)
        .map(|i| {
            est.layer_weights_gib.get(i).copied().unwrap_or(0.0)
                + est
                    .layer_kv_gib
                    .get(i)
                    .copied()
                    .unwrap_or(est.kv_per_layer_gib)
        })
        .fold(max_weight, f32::max);

    let embed_frac = (est.embed_gib / max_total).clamp(0.0, 1.0);
    stack_row(
        ui,
        "Embed",
        &[(embed_frac, win98::LAYER_CPU)],
        format!("Embed — CPU ({:.1} MiB)", est.embed_gib * 1024.0),
        false,
    );

    let mut clicked_gpu: Option<usize> = None;
    let mut toggled_moe: Option<usize> = None;

    for layer in 0..layers {
        let weight = est.layer_weights_gib.get(layer).copied().unwrap_or(0.0);
        let moe_w = if has_real_gguf {
            est.layer_moe_gib.get(layer).copied().unwrap_or(0.0)
        } else if is_moe {
            weight * moe_frac
        } else {
            0.0
        };
        let layer_is_moe = moe_w > 0.0;
        let kv = est
            .layer_kv_gib
            .get(layer)
            .copied()
            .unwrap_or(est.kv_per_layer_gib);
        let on_gpu = layer < gpu_layers;
        let moe_off =
            layer_is_moe && on_gpu && supports_ot && state.moe_cpu_layers.contains(&layer);

        let mut segments: Vec<(f32, Color32)> = Vec::with_capacity(4);
        if moe_off {
            let gpu_share = (weight - moe_w).max(0.0);
            if gpu_share > 0.0 {
                segments.push((gpu_share / max_total, win98::LAYER_GPU));
            }
            if moe_w > 0.0 {
                segments.push((moe_w / max_total, win98::LAYER_MOE_CPU));
            }
        } else if on_gpu {
            segments.push((weight / max_total, win98::LAYER_GPU));
        } else {
            segments.push((weight / max_total, win98::LAYER_CPU));
        }
        if kv > 0.0 {
            segments.push((kv / max_total, win98::LAYER_KV));
        }

        let place = if moe_off {
            "GPU attn + CPU MoE (-ot)"
        } else if on_gpu {
            "GPU"
        } else {
            "CPU"
        };
        let hover = if layer_is_moe {
            format!(
                "blk.{layer} [{place}]\nВеса: {:.1} MiB (MoE: {:.1} MiB) | KV: {:.1} MiB",
                weight * 1024.0,
                moe_w * 1024.0,
                kv * 1024.0
            )
        } else {
            format!(
                "blk.{layer} [{place}]\nВеса: {:.1} MiB | KV: {:.1} MiB",
                weight * 1024.0,
                kv * 1024.0
            )
        };
        if let Some(resp) = stack_row(ui, &format!("blk.{layer}"), &segments, hover, true) {
            if resp.clicked() {
                clicked_gpu = Some(layer + 1);
            }
            if resp.secondary_clicked() && layer_is_moe && on_gpu && supports_ot {
                toggled_moe = Some(layer);
            }
        }
    }

    let output_frac = (est.output_gib / max_total).clamp(0.0, 1.0);
    stack_row(
        ui,
        "Output",
        &[(output_frac, win98::LAYER_CPU)],
        format!("Output — CPU ({:.1} MiB)", est.output_gib * 1024.0),
        false,
    );

    if let Some(next_gpu) = clicked_gpu {
        state.gpu_layers = next_gpu.min(layers);
    }
    if let Some(layer) = toggled_moe
        && !state.moe_cpu_layers.remove(&layer)
    {
        state.moe_cpu_layers.insert(layer);
        state.push_log(format!("[OT] -ot \"blk.{layer}.ffn_.*_exps\"=CPU"));
    }
}

fn stack_row(
    ui: &mut Ui,
    label: &str,
    segments: &[(f32, Color32)],
    hover: String,
    interactive: bool,
) -> Option<Response> {
    let sense = if interactive {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (row, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 13.5), sense);
    let p = ui.painter();
    p.text(
        pos2(row.min.x + 2.0, row.center().y.floor()),
        Align2::LEFT_CENTER,
        label,
        FontId::monospace(9.5),
        win98::DARK,
    );
    let bar_area_x = row.min.x + 45.0;
    let bar_width = (row.max.x - bar_area_x - 2.0).max(10.0);
    let bar_y = (row.center().y - 3.5).floor();
    let mut x = bar_area_x;
    for &(fraction, color) in segments {
        let width = (bar_width * fraction.clamp(0.0, 1.0)).round();
        if width > 0.0 {
            p.rect_filled(
                Rect::from_min_size(pos2(x, bar_y), vec2(width, 7.0)),
                CornerRadius::ZERO,
                color,
            );
            x += width;
        }
    }
    let resp = resp.on_hover_text(hover);
    interactive.then_some(resp)
}

fn draw_telemetry_graph(
    ui: &mut Ui,
    title: &str,
    current: &str,
    history: &VecDeque<f32>,
    color: Color32,
) {
    let (outer, _) = ui.allocate_exact_size(vec2(ui.available_width(), 68.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(outer, CornerRadius::ZERO, win98::WHITE);
    win98::bevel_sunken(p, outer);

    let inner = outer.shrink(4.0);
    let header_font = FontId::monospace(9.0);
    p.text(
        pos2(inner.min.x + 1.0, inner.min.y),
        Align2::LEFT_TOP,
        title,
        header_font.clone(),
        win98::DARK,
    );
    p.text(
        pos2(inner.max.x - 1.0, inner.min.y),
        Align2::RIGHT_TOP,
        current,
        header_font,
        win98::DARK,
    );

    let plot = Rect::from_min_max(pos2(inner.min.x, inner.min.y + 12.0), inner.max);
    let grid = Color32::from_rgb(0xD6, 0xD6, 0xD6);
    for step in 1..4 {
        let y = plot.min.y + plot.height() * step as f32 / 4.0;
        p.line_segment(
            [pos2(plot.min.x, y), pos2(plot.max.x, y)],
            Stroke::new(1.0, grid),
        );
    }
    for step in 1..5 {
        let x = plot.min.x + plot.width() * step as f32 / 5.0;
        p.line_segment(
            [pos2(x, plot.min.y), pos2(x, plot.max.y)],
            Stroke::new(1.0, grid),
        );
    }

    if history.len() >= 2 {
        let max_value = history.iter().copied().fold(20.0_f32, f32::max);
        let mut previous: Option<Pos2> = None;
        for (index, &value) in history.iter().enumerate() {
            let t = index as f32 / (history.len() - 1) as f32;
            let point = pos2(
                plot.min.x + t * plot.width(),
                plot.max.y - (value / max_value).clamp(0.0, 1.0) * plot.height(),
            );
            if let Some(prev) = previous {
                p.line_segment([prev, point], Stroke::new(1.5, color));
            }
            previous = Some(point);
        }
    } else if history.len() == 1 {
        let max_value = history[0].max(20.0);
        let y = plot.max.y - (history[0] / max_value).clamp(0.0, 1.0) * plot.height();
        p.line_segment(
            [pos2(plot.min.x, y), pos2(plot.max.x, y)],
            Stroke::new(1.5, color),
        );
    }
}

fn draw_calibrations_table(ui: &mut Ui, rows: &[CalibrationEntry]) {
    if rows.is_empty() {
        ui.label(
            RichText::new("Нет замеров")
                .font(FontId::proportional(10.5))
                .color(win98::SHADOW),
        );
        return;
    }

    let width = ui.available_width();
    const ROW_H: f32 = 15.0;
    let total_height = ROW_H * (rows.len() + 1) as f32;
    let (area, _) = ui.allocate_exact_size(vec2(width, total_height), Sense::hover());
    let p = ui.painter();
    let row_font = FontId::monospace(9.5);
    let header_font = FontId::monospace(9.0);

    let model_x = area.min.x + 1.0;
    let ctx_right = area.min.x + width * 0.37;
    let ngl_right = area.min.x + width * 0.52;
    let delta_right = area.max.x - 2.0;

    let header_y = area.min.y + ROW_H * 0.5;
    p.text(
        pos2(model_x, header_y),
        Align2::LEFT_CENTER,
        "Модель",
        header_font.clone(),
        win98::DARK,
    );
    p.text(
        pos2(ctx_right, header_y),
        Align2::RIGHT_CENTER,
        "ctx",
        header_font.clone(),
        win98::DARK,
    );
    p.text(
        pos2(ngl_right, header_y),
        Align2::RIGHT_CENTER,
        "ngl",
        header_font.clone(),
        win98::DARK,
    );
    p.text(
        pos2(delta_right, header_y),
        Align2::RIGHT_CENTER,
        "Δcompute",
        header_font,
        win98::DARK,
    );

    for (index, row) in rows.iter().enumerate() {
        let y = area.min.y + ROW_H * (index + 2) as f32 - ROW_H * 0.5;
        p.text(
            pos2(model_x, y),
            Align2::LEFT_CENTER,
            &row.model,
            row_font.clone(),
            win98::DARK,
        );
        p.text(
            pos2(ctx_right, y),
            Align2::RIGHT_CENTER,
            row.ctx.to_string(),
            row_font.clone(),
            win98::DARK,
        );
        p.text(
            pos2(ngl_right, y),
            Align2::RIGHT_CENTER,
            row.ngl.to_string(),
            row_font.clone(),
            win98::DARK,
        );
        p.text(
            pos2(delta_right, y),
            Align2::RIGHT_CENTER,
            format!("{:+} MiB", row.delta_compute_mib),
            row_font.clone(),
            win98::DARK,
        );
    }
}

pub fn draw_bottom_logs(ui: &mut Ui, state: &mut AppState) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Лог воркера / JSON-lines IPC").font(FontId::proportional(11.0)));
        if win98::button(ui, "Очистить", vec2(62.0, 18.0)).clicked() {
            state.logs.clear();
        }
    });
    let (outer, _) = ui.allocate_exact_size(
        vec2(ui.available_width(), ui.available_height().max(52.0)),
        Sense::hover(),
    );
    ui.painter()
        .rect_filled(outer, CornerRadius::ZERO, win98::CRT_BG);
    win98::bevel_sunken(ui.painter(), outer);

    ui.scope_builder(egui::UiBuilder::new().max_rect(outer.shrink(4.0)), |ui| {
        egui::ScrollArea::vertical()
            .id_salt("log_scroll")
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                if state.logs.is_empty() {
                    ui.label(
                        RichText::new("— лог пуст —")
                            .font(FontId::monospace(10.0))
                            .color(win98::CRT_GRID),
                    );
                    return;
                }
                for line in &state.logs {
                    let col = if line.contains("->") {
                        win98::CRT_AMBER
                    } else if line.to_ascii_lowercase().contains("error") {
                        win98::BAR_OOM
                    } else {
                        win98::CRT_LIME
                    };
                    ui.label(RichText::new(line).font(FontId::monospace(10.0)).color(col));
                }
            });
    });
}

fn split_row(ui: &mut Ui, left: &str, right: &str, font: FontId, color: Color32) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(left).font(font.clone()).color(color));
        ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(right).font(font).color(color));
        });
    });
}

fn draw_segmented_bar(
    ui: &mut Ui,
    label: &str,
    cap: f32,
    parts: &[(f32, Color32, &str)],
    overflow: bool,
) {
    let total: f32 = parts.iter().map(|part| part.0).sum();
    split_row(
        ui,
        label,
        &format!("{total:.2} GiB / {cap:.1} GiB"),
        FontId::proportional(10.5),
        if overflow {
            win98::BAR_OOM
        } else {
            win98::DARK
        },
    );

    let (outer, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 15.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(outer, CornerRadius::ZERO, win98::WHITE);
    win98::bevel_sunken(p, outer);

    let inner = outer.shrink(2.0);
    let scale = cap.max(total).max(0.1);
    let mut x = inner.min.x;
    for &(value, color, _) in parts {
        let width = (value / scale) * inner.width();
        if width > 0.25 {
            p.rect_filled(
                Rect::from_min_size(pos2(x, inner.min.y), vec2(width, inner.height())),
                CornerRadius::ZERO,
                color,
            );
            x += width;
        }
    }
    if overflow {
        let cap_x = inner.min.x + (cap / scale) * inner.width();
        p.line_segment(
            [pos2(cap_x, inner.min.y), pos2(cap_x, inner.max.y)],
            Stroke::new(2.0, win98::BAR_OOM),
        );
    }

    let tip = parts
        .iter()
        .map(|(value, _, name)| format!("{name}: {value:.2} GiB"))
        .collect::<Vec<_>>()
        .join(" | ");
    resp.on_hover_text(tip);
}

fn draw_legend(ui: &mut Ui, entries: &[(&str, Color32)]) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        for &(name, color) in entries {
            let (swatch, _) = ui.allocate_exact_size(vec2(7.0, 7.0), Sense::hover());
            ui.painter().rect_filled(swatch, CornerRadius::ZERO, color);
            ui.label(
                RichText::new(name)
                    .font(FontId::proportional(9.0))
                    .color(win98::DARK),
            );
        }
    });
}

fn draw_inline_markdown(ui: &mut Ui, text: &str, wrap_width: f32) {
    let job = parse_inline_markdown(text, wrap_width.max(40.0));
    ui.label(job);
}

/// Minimal inline Markdown used by chat bubbles: `code` spans with a gray etched
/// background, **bold** spans (emphasized with slightly wider tracking; egui ships no
/// bold proportional face by default), and unclosed markers left as normal text.
fn parse_inline_markdown(text: &str, wrap_width: f32) -> LayoutJob {
    let normal = TextFormat {
        font_id: FontId::proportional(12.0),
        color: win98::DARK,
        ..Default::default()
    };
    let bold = TextFormat {
        font_id: FontId::proportional(12.0),
        color: Color32::from_rgb(0x00, 0x00, 0x00),
        extra_letter_spacing: 0.2,
        ..Default::default()
    };
    let code = TextFormat {
        font_id: FontId::monospace(10.5),
        color: Color32::from_rgb(0x10, 0x10, 0x10),
        background: Color32::from_rgb(0xDD, 0xDD, 0xDD),
        background_margin: Margin {
            left: 3,
            right: 3,
            top: 1,
            bottom: 1,
        },
        background_stroke: Stroke::new(1.0, Color32::from_rgb(0xA8, 0xA8, 0xA8)),
        expand_bg: 0.0,
        ..Default::default()
    };

    let mut job = LayoutJob::default();
    job.wrap.max_width = wrap_width;
    let mut rest = text;

    while !rest.is_empty() {
        let code_pos = rest.find('`');
        let bold_pos = rest.find("**");
        let next = match (code_pos, bold_pos) {
            (Some(code), Some(bold)) => Some((code.min(bold), code < bold)),
            (Some(code), None) => Some((code, true)),
            (None, Some(bold)) => Some((bold, false)),
            (None, None) => None,
        };
        let Some((position, is_code)) = next else {
            job.append(rest, 0.0, normal.clone());
            break;
        };
        if position > 0 {
            job.append(&rest[..position], 0.0, normal.clone());
        }
        if is_code {
            let after = &rest[position + 1..];
            match after.find('`') {
                Some(end) => {
                    job.append(&after[..end], 0.0, code.clone());
                    rest = &after[end + 1..];
                }
                None => {
                    job.append(&rest[position..], 0.0, normal.clone());
                    break;
                }
            }
        } else {
            let after = &rest[position + 2..];
            match after.find("**") {
                Some(end) => {
                    job.append(&after[..end], 0.0, bold.clone());
                    rest = &after[end + 2..];
                }
                None => {
                    job.append(&rest[position..], 0.0, normal.clone());
                    break;
                }
            }
        }
    }
    job
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_markdown_strips_code_and_bold_markers() {
        let job = parse_inline_markdown("A `code` and **bold** end", 200.0);
        assert_eq!(job.text, "A code and bold end");
        assert!(
            job.sections
                .iter()
                .any(|section| section.format.font_id == FontId::monospace(10.5))
        );
        assert!(
            job.sections
                .iter()
                .any(|section| section.format.extra_letter_spacing > 0.0)
        );
        assert_eq!(job.wrap.max_width, 200.0);
    }

    #[test]
    fn inline_markdown_keeps_unclosed_markers_literal() {
        let job = parse_inline_markdown("unclosed `code", 180.0);
        assert_eq!(job.text, "unclosed `code");
        let job = parse_inline_markdown("a ** b", 180.0);
        assert_eq!(job.text, "a ** b");
        let job = parse_inline_markdown("", 180.0);
        assert_eq!(job.text, "");
        assert!(job.sections.is_empty());
    }

    #[test]
    fn inline_markdown_handles_stars_inside_code_spans() {
        let job = parse_inline_markdown("formula `2 * n_ctx ** 2` end", 200.0);
        assert_eq!(job.text, "formula 2 * n_ctx ** 2 end");
        assert!(
            job.sections
                .iter()
                .any(|section| section.format.font_id.size == 10.5)
        );
    }
}
