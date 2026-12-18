//! NyArness desktop GUI: eframe/egui client with a custom Windows 98 window chrome.
//!
//! Normal builds start with an empty, honest state: no canned chats, replies, logs or
//! telemetry are compiled in. The self-contained mock workspace used for UI review lives
//! behind the non-default `demo` feature (`cargo run -p app-gui --features demo`).
//!
//! The OS window decorations are disabled (`with_decorations(false)`); the title bar,
//! caption buttons, 2px bevel frame and 8-way resize handles are drawn by `window_chrome`.
//! On Windows 11, DWM corner rounding is disabled at startup with `DWMWCP_DONOTROUND`.

mod panels;
mod state;
mod win98;
mod window_chrome;

#[cfg(feature = "demo")]
mod demo;

use egui::{CornerRadius, FontId, Frame, Margin, Rect, Sense, vec2, viewport::ViewportBuilder};
use state::AppState;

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
}

impl NyarnessApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        #[cfg(target_os = "windows")]
        disable_win11_rounding(cc);

        win98::apply_win98_theme(&cc.egui_ctx);
        Self {
            state: initial_state(),
        }
    }
}

impl eframe::App for NyarnessApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        // Scripted loading/prefill/decode telemetry exists only in demo builds.
        #[cfg(feature = "demo")]
        crate::demo::tick(&mut self.state, &ctx);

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
                let model = self
                    .state
                    .current_model()
                    .map(|model| model.name.as_str())
                    .unwrap_or("модель не выбрана");
                let title = format!("NyArness — [{backend}] — {model}");
                window_chrome::draw_titlebar(ui, &title);
                ui.add_space(2.0);
                panels::draw_menu_and_toolbar(ui, &mut self.state);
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
                        format!("Загрузка модели... {:.0}%", progress * 100.0)
                    } else if self.state.generating {
                        "Генерация...".to_owned()
                    } else if self.state.model_loaded {
                        "Готово (модель в памяти)".to_owned()
                    } else if self.state.current_model().is_some() {
                        "Ожидание загрузки модели".to_owned()
                    } else {
                        "Модель не выбрана".to_owned()
                    };
                    let (r1, _) = ui.allocate_exact_size(
                        vec2((ui.available_width() - 250.0).max(120.0), 17.0),
                        Sense::hover(),
                    );
                    win98::bevel_status(ui.painter(), r1);
                    ui.painter().text(
                        egui::pos2(r1.min.x + 5.0, r1.center().y),
                        egui::Align2::LEFT_CENTER,
                        status_text,
                        FontId::proportional(11.0),
                        win98::DARK,
                    );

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
                .show(ui, |ui| panels::draw_left_sidebar(ui, &mut self.state));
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
                        panels::draw_right_memory_panel(ui, &mut self.state);
                    });
            });

        // 6. Central chat.
        egui::CentralPanel::default()
            .frame(
                Frame::NONE
                    .fill(win98::FACE)
                    .inner_margin(Margin::symmetric(5, 3)),
            )
            .show(ui, |ui| panels::draw_center_chat(ui, &mut self.state));

        // 7. Outer 2px Win98 frame on top of everything + 8-way resize hit zones.
        window_chrome::draw_outer_frame_and_resize(&ctx);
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
