//! Win98-style UI: menu/toolbar, chats/models sidebar, branched chat, memory and layer
//! telemetry panel, and the bottom JSON-lines IPC log.
//!
//! The layout follows the reference mock: a tabbed left sidebar, a chat column with a
//! title/template/sampling header, and a dense right panel containing memory bars,
//! placement controls, a labeled layer stack, throughput graphs and calibration rows.

use crate::state::{AppState, CalibrationEntry, ChatMessage, KvQuant, MemViewMode, SidebarTab};
use crate::win98;
use egui::text::LayoutJob;
use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Layout, Margin, Pos2, Rect, Response, RichText,
    Sense, Stroke, TextFormat, Ui, pos2, vec2,
};
use std::collections::VecDeque;
use std::time::Instant;

const MUTED_TEXT: Color32 = Color32::from_rgb(0x30, 0x30, 0x30);

fn select_backend(state: &mut AppState, index: usize) {
    if state.backend_idx == index && state.current_backend().is_some() {
        return;
    }
    let Some(name) = state.backends.get(index).cloned() else {
        return;
    };
    if state.generating {
        state.cancel_generation();
    }
    state.backend_idx = index;
    state.model_loaded = false;
    state.loading_progress = None;
    state.telemetry.gen_tps = 0.0;
    state.telemetry.prefill_tps = 0.0;
    state.push_log(format!("[IPC] switch backend -> {name}"));
}

fn select_model(state: &mut AppState, index: usize) {
    if state.model_idx == index && state.current_model().is_some() {
        return;
    }
    let Some((name, layers)) = state
        .models
        .get(index)
        .map(|model| (model.name.clone(), model.layers))
    else {
        return;
    };
    if state.generating {
        state.cancel_generation();
    }
    state.model_idx = index;
    state.gpu_layers = state.gpu_layers.min(layers);
    state.model_loaded = false;
    state.loading_progress = None;
    state.moe_cpu_layers.clear();
    state.telemetry.gen_tps = 0.0;
    state.telemetry.prefill_tps = 0.0;
    state.push_log(format!("[GGUF] inspect -> {name} ({layers} blocks)"));
}

pub fn draw_menu_and_toolbar(ui: &mut Ui, state: &mut AppState) {
    // Win98 menu bar.
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        ui.menu_button("Файл", |ui| {
            if ui.button("Новый чат").clicked() {
                state.new_chat();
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
                ui.label("Чистая сборка без мок-данных");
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
        egui::ComboBox::from_id_salt("backend_combo")
            .selected_text(backend_text)
            .width(110.0)
            .show_ui(ui, |ui| {
                for (i, label) in backend_names.iter().enumerate() {
                    if ui
                        .selectable_value(&mut state.backend_idx, i, label)
                        .clicked()
                    {
                        select_backend(state, i);
                        ui.close();
                    }
                }
            });

        ui.label("Модель:");
        let model_text = state
            .current_model()
            .map(|model| model.name.clone())
            .unwrap_or_else(|| "нет модели".to_owned());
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
                        select_model(state, i);
                        ui.close();
                    }
                }
            });

        if state.current_model().is_some() {
            if state.loading_progress.is_some() {
                win98::button(ui, "Загрузка...", vec2(78.0, 22.0));
            } else if state.model_loaded {
                if win98::button(ui, "Выгрузить", vec2(76.0, 22.0)).clicked() {
                    if state.generating {
                        state.push_log("[IPC] -> {\"type\":\"cancel\"}");
                        state.cancel_generation();
                    }
                    state.model_loaded = false;
                    state.push_log("[IPC] -> {\"type\":\"unload_model\"}");
                }
            } else if win98::button(ui, "Загрузить", vec2(76.0, 22.0)).clicked() {
                state.loading_progress = Some(0.0);
                state.last_tick = Instant::now();
                state.model_loaded = false;
                state.telemetry.gen_tps = 0.0;
                state.telemetry.prefill_tps = 0.0;
                state.push_log(format!(
                    "[IPC] -> load_model {{ n_gpu_layers: {}, n_ctx: {}, kv: \"{}\" }}",
                    state.gpu_layers,
                    state.n_ctx,
                    state.kv_quant.label()
                ));
            }
        }

        if win98::toggle_button(ui, "Чаты", state.show_left).clicked() {
            state.show_left = !state.show_left;
        }
        if win98::toggle_button(ui, "Лог", state.show_logs).clicked() {
            state.show_logs = !state.show_logs;
        }

        ui.separator();
        if state.current_model().is_some() {
            let est = state.estimate();
            ui.label(
                RichText::new(format!(
                    "VRAM {:.1}/{:.0} | RAM {:.1}/{:.0} | {:.1} t/s",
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

pub fn draw_left_sidebar(ui: &mut Ui, state: &mut AppState) {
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
        SidebarTab::Chats => draw_chat_sidebar(ui, state),
        SidebarTab::Models => draw_models_sidebar(ui, state),
    }
}

fn draw_chat_sidebar(ui: &mut Ui, state: &mut AppState) {
    // FTS-like search field (demo filters titles and message text in memory).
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
        state.new_chat();
    }
    ui.add_space(4.0);

    let query = state.chat_search.trim().to_lowercase();
    let mut picked_chat: Option<usize> = None;
    egui::ScrollArea::vertical()
        .id_salt("chat_list_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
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
}

fn draw_models_sidebar(ui: &mut Ui, state: &mut AppState) {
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
                        RichText::new("Модели не найдены")
                            .font(FontId::proportional(11.0))
                            .color(win98::SHADOW),
                    );
                });
                return;
            }
            for (index, model) in state.models.iter().enumerate() {
                let active = state.current_model().is_some() && state.model_idx == index;
                let (rect, resp) =
                    ui.allocate_exact_size(vec2(ui.available_width(), 42.0), Sense::click());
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
                    "{} слоёв · {:.1} GiB · {} KV-голов",
                    model.layers, model.weights_gib, model.kv_heads
                );
                if model.is_moe {
                    meta.push_str(" · MoE");
                }
                p.text(
                    pos2(rect.min.x + 7.0, rect.min.y + 29.0),
                    Align2::LEFT_CENTER,
                    meta,
                    FontId::proportional(9.5),
                    if active {
                        win98::FACE_LIGHT
                    } else {
                        Color32::from_rgb(0x40, 0x40, 0x40)
                    },
                );
                if resp.clicked() {
                    picked_model = Some(index);
                }
            }
        });
    if let Some(index) = picked_model {
        select_model(state, index);
    }
}

pub fn draw_center_chat(ui: &mut Ui, state: &mut AppState) {
    // Header: chat title, template tag, sampling dropdown, live KV occupancy.
    let title = state
        .active_chat()
        .map(|chat| chat.title.clone())
        .unwrap_or_else(|| "Нет чата".into());
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(title)
                .font(FontId::proportional(13.0))
                .color(win98::DARK),
        );
        win98::tag(ui, "minijinja: chat_template")
            .on_hover_text("Шаблон чата из tokenizer.chat_template");
        egui::ComboBox::from_id_salt("sampling_combo")
            .selected_text("Сэмплинг")
            .width(92.0)
            .show_ui(ui, |ui| {
                let presets = ["Balanced · T 0.8", "Precise · T 0.2", "Creative · T 1.0"];
                for (index, label) in presets.iter().enumerate() {
                    ui.selectable_value(&mut state.sampling_preset, index, *label);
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

    // Split the remaining area explicitly: the input row must always stay visible
    // below the chat viewport, regardless of item spacing or window height.
    const INPUT_AREA_H: f32 = 70.0;
    let remaining = ui.available_rect_before_wrap();
    // `clip_rect()` is the panel's real visible bottom; using it as a cap keeps the action
    // row above the status bar even when `available_rect_before_wrap` extends a bit lower.
    let bottom = remaining.max.y.min(ui.clip_rect().max.y);
    let input_height = INPUT_AREA_H.min((bottom - remaining.min.y).max(0.0));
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
                let can_act = !state.generating && state.current_model().is_some();
                for (idx, message) in chat.messages.iter().enumerate() {
                    draw_message_card(
                        ui,
                        idx,
                        message,
                        can_act,
                        &mut picked_branch,
                        &mut regen_idx,
                    );
                    ui.add_space(5.0);
                }
            });
    });

    if let Some((idx, delta)) = picked_branch
        && let Some(chat) = state.active_chat_mut()
        && let Some(message) = chat.messages.get_mut(idx)
    {
        let len = message.branches.len() as i32;
        if len > 0 {
            message.active_branch =
                ((message.active_branch as i32 + delta).rem_euclid(len)) as usize;
        }
    }
    if let Some(idx) = regen_idx {
        state.regenerate_message(idx);
    }

    // Input area: full-width sunken field, then the token estimate / action row.
    ui.scope_builder(egui::UiBuilder::new().max_rect(input_rect), |ui| {
        let (edit_outer, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), 40.0), Sense::hover());
        ui.painter()
            .rect_filled(edit_outer, CornerRadius::ZERO, win98::WHITE);
        win98::bevel_sunken(ui.painter(), edit_outer);

        let mut submitted_by_enter = false;
        ui.scope_builder(
            egui::UiBuilder::new().max_rect(edit_outer.shrink(4.0)),
            |ui| {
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
                        .hint_text(
                            "Напиши сообщение... (Enter — отправить, Shift+Enter — новая строка)",
                        ),
                );
                let enter_pressed =
                    ui.input(|input| input.key_pressed(egui::Key::Enter) && !input.modifiers.shift);
                let can_send = state.current_model().is_some()
                    && !state.generating
                    && state.loading_progress.is_none();
                if enter_pressed && can_send && (response.has_focus() || response.lost_focus()) {
                    submitted_by_enter = true;
                    response.request_focus();
                }
            },
        );

        // Pin the action row to an explicit 22px strip: nested right-to-left layouts
        // otherwise vertically center buttons inside all remaining panel height.
        let action_row = Rect::from_min_size(
            pos2(edit_outer.min.x, edit_outer.max.y + 3.0),
            vec2(edit_outer.width(), 22.0),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(action_row), |ui| {
            ui.horizontal(|ui| {
                let token_estimate = state.draft.chars().count() / 4;
                ui.label(
                    RichText::new(format!("~{token_estimate} ток."))
                        .font(FontId::monospace(9.5))
                        .color(win98::SHADOW),
                );
                ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
                    if state.generating {
                        if win98::button(ui, "Стоп", vec2(84.0, 22.0)).clicked() {
                            state.push_log("[IPC] -> {\"type\":\"cancel\"}");
                            state.cancel_generation();
                        }
                    } else {
                        let can_send =
                            state.current_model().is_some() && state.loading_progress.is_none();
                        let clicked = ui
                            .add_enabled_ui(can_send, |ui| {
                                win98::button(ui, "Отправить", vec2(88.0, 22.0))
                            })
                            .inner
                            .clicked();
                        if can_send && (clicked || submitted_by_enter) {
                            state.send_draft();
                        }
                    }
                });
            });
        });
    });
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

fn draw_message_card(
    ui: &mut Ui,
    idx: usize,
    message: &ChatMessage,
    can_act: bool,
    picked_branch: &mut Option<(usize, i32)>,
    regen_idx: &mut Option<usize>,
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
                    let header = if message.tokens > 0 || message.tps > 0.0 {
                        format!(
                            "ASSISTANT  ·  {:.1} t/s  ·  prefill {:.0} t/s  ·  {} tok",
                            message.tps, message.prefill_tps, message.tokens
                        )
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

pub fn draw_right_memory_panel(ui: &mut Ui, state: &mut AppState) {
    let Some(model) = state.current_model().cloned() else {
        win98::group_box(ui, "ПАМЯТЬ", |ui| {
            ui.label(RichText::new("Модель не выбрана").font(FontId::proportional(11.5)));
            ui.add_space(2.0);
            ui.label(
                RichText::new("Демо-прототип: cargo run -p app-gui --features demo")
                    .font(FontId::monospace(9.0))
                    .color(win98::SHADOW),
            );
        });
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
    let kv_total_gib = shown_est.kv_per_layer_gib * layers as f32;
    let delta_compute_mib =
        ((fact_est.vram_compute - plan_est.vram_compute) * 1024.0).round() as i32;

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

    let vram_overflow = shown_est.vram_total() > vram_cap;
    let ram_overflow = shown_est.ram_total() > ram_cap;
    win98::group_box_badge(
        ui,
        "план + NVML Δ",
        &format!("+{delta_compute_mib} MiB compute"),
        |ui| {
            draw_segmented_bar(
                ui,
                "VRAM  CUDA0",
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
            if vram_overflow {
                ui.label(
                    RichText::new("⚠ Переполнение VRAM: уменьши слои, KV или n_ctx")
                        .font(FontId::proportional(10.0))
                        .color(win98::BAR_OOM),
                );
            }
            if ram_overflow {
                ui.label(
                    RichText::new("⚠ Переполнение RAM: уменьши число слоёв CPU или n_ctx")
                        .font(FontId::proportional(10.0))
                        .color(win98::BAR_OOM),
                );
            }
        },
    );

    ui.add_space(3.0);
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
            for quant in [KvQuant::F16, KvQuant::Q8_0, KvQuant::Q4_0] {
                if win98::toggle_button(ui, quant.label(), state.kv_quant == quant).clicked() {
                    state.kv_quant = quant;
                }
            }
            ui.with_layout(Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{kv_total_gib:.2} GiB")).font(FontId::monospace(9.5)),
                );
            });
        });
    });

    ui.add_space(3.0);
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
                                ui, state, shown_est, layers, is_moe, moe_frac, gpu_layers,
                            );
                        });
                })
                .response
                .rect;
            win98::bevel_sunken(ui.painter(), white_rect);
        },
    );

    ui.add_space(3.0);
    let telemetry = &state.telemetry;
    let telemetry_badge = format!(
        "{} {:.0}% · {:.0}°C · {:.0}W · CPU {:.0}%",
        telemetry.gpu_label,
        telemetry.gpu_util_pct,
        telemetry.temp_c,
        telemetry.power_w,
        telemetry.cpu_util_pct
    );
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
    });

    ui.add_space(3.0);
    win98::group_box(ui, "MEMORY_CALIBRATIONS (ПОСЛЕДНИЕ 3)", |ui| {
        draw_calibrations_table(ui, &state.telemetry.calibrations);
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
) {
    let per_layer = est.layer_weights_gib.first().copied().unwrap_or(0.0);
    let max_total = est
        .layer_weights_gib
        .iter()
        .copied()
        .fold(0.01_f32, f32::max)
        + est.kv_per_layer_gib;

    let embed_frac = (per_layer * 0.5 / max_total).clamp(0.0, 1.0);
    stack_row(
        ui,
        "Embed",
        &[(embed_frac, win98::LAYER_CPU)],
        "Embed — на CPU".into(),
        false,
    );

    let mut clicked_gpu: Option<usize> = None;
    let mut toggled_moe: Option<usize> = None;

    for layer in 0..layers {
        let weight = est.layer_weights_gib.get(layer).copied().unwrap_or(0.0);
        let kv = est.kv_per_layer_gib;
        let on_gpu = layer < gpu_layers;
        let moe_off = is_moe && on_gpu && state.moe_cpu_layers.contains(&layer);

        let mut segments: Vec<(f32, Color32)> = Vec::with_capacity(4);
        if moe_off {
            let gpu_share = weight * (1.0 - moe_frac);
            let cpu_share = weight * moe_frac;
            if gpu_share > 0.0 {
                segments.push((gpu_share / max_total, win98::LAYER_GPU));
            }
            if cpu_share > 0.0 {
                segments.push((cpu_share / max_total, win98::LAYER_MOE_CPU));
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
        let hover = format!(
            "blk.{layer} [{place}]\nВеса: {:.1} MiB | KV: {:.1} MiB",
            weight * 1024.0,
            kv * 1024.0
        );
        if let Some(resp) = stack_row(ui, &format!("blk.{layer}"), &segments, hover, true) {
            if resp.clicked() {
                clicked_gpu = Some(layer + 1);
            }
            if resp.secondary_clicked() && is_moe && on_gpu {
                toggled_moe = Some(layer);
            }
        }
    }

    let output_frac = (per_layer * 0.62 / max_total).clamp(0.0, 1.0);
    stack_row(
        ui,
        "Output",
        &[(output_frac, win98::LAYER_CPU)],
        "Output — на CPU".into(),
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
