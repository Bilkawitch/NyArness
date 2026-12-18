//! Custom Windows 98 window chrome: gradient title bar, caption buttons, 8-way resize.
//!
//! The OS decorations are disabled in `main.rs`; everything visible around the content
//! is drawn here. The outer 2px frame is painted on the foreground layer after all panels.

use crate::win98::{self, CaptionIcon};
use egui::{
    Align2, Color32, CursorIcon, FontId, Id, LayerId, Order, PointerButton, Rect, Sense, pos2,
    vec2,
    viewport::{ResizeDirection, ViewportCommand},
};

const BTN_W: f32 = 16.0;
const BTN_H: f32 = 14.0;

pub fn draw_titlebar(ui: &mut egui::Ui, title: &str) {
    let ctx = ui.ctx().clone();
    let focused = ctx.input(|i| i.focused);
    let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));

    let (bar_rect, _) = ui.allocate_exact_size(
        vec2(ui.available_width(), win98::TITLEBAR_H),
        Sense::hover(),
    );

    let (l_col, r_col) = if focused {
        (win98::NAVY, win98::BLUE_END)
    } else {
        (win98::INACTIVE_L, win98::INACTIVE_R)
    };
    win98::draw_h_gradient(ui.painter(), bar_rect, l_col, r_col);

    // Button geometry on the right: [_][□]  [×] (flush minimize/maximize, 2px gap before close).
    let btn_y = (bar_rect.center().y - BTN_H * 0.5).floor();
    let close_rect = Rect::from_min_size(
        pos2(bar_rect.max.x - 3.0 - BTN_W, btn_y),
        vec2(BTN_W, BTN_H),
    );
    let max_rect = Rect::from_min_size(
        pos2(close_rect.min.x - 2.0 - BTN_W, btn_y),
        vec2(BTN_W, BTN_H),
    );
    let min_rect = Rect::from_min_size(pos2(max_rect.min.x - BTN_W, btn_y), vec2(BTN_W, BTN_H));

    // Drag area: title bar minus the caption buttons.
    let drag_rect = Rect::from_min_max(bar_rect.min, pos2(min_rect.min.x - 2.0, bar_rect.max.y));
    let drag_resp = ui.interact(
        drag_rect,
        ui.scope_id().with("titlebar_drag"),
        Sense::click_and_drag(),
    );

    let p = ui.painter();
    win98::draw_app_icon(p, pos2(bar_rect.min.x + 3.0, bar_rect.center().y - 7.0));
    p.text(
        pos2(bar_rect.min.x + 21.0, bar_rect.center().y),
        Align2::LEFT_CENTER,
        title,
        FontId::proportional(12.0),
        if focused {
            win98::WHITE
        } else {
            win98::FACE_LIGHT
        },
    );

    if drag_resp.double_clicked() {
        ctx.send_viewport_cmd(ViewportCommand::Maximized(!maximized));
    } else if drag_resp.drag_started_by(PointerButton::Primary) {
        ctx.send_viewport_cmd(ViewportCommand::StartDrag);
    }

    let min_r = ui.interact(min_rect, ui.scope_id().with("btn_min"), Sense::click());
    let max_r = ui.interact(max_rect, ui.scope_id().with("btn_max"), Sense::click());
    let close_r = ui.interact(close_rect, ui.scope_id().with("btn_close"), Sense::click());

    win98::caption_button(
        p,
        min_rect,
        CaptionIcon::Minimize,
        min_r.is_pointer_button_down_on(),
    );
    win98::caption_button(
        p,
        max_rect,
        if maximized {
            CaptionIcon::Restore
        } else {
            CaptionIcon::Maximize
        },
        max_r.is_pointer_button_down_on(),
    );
    win98::caption_button(
        p,
        close_rect,
        CaptionIcon::Close,
        close_r.is_pointer_button_down_on(),
    );

    if min_r.clicked() {
        ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
    }
    if max_r.clicked() {
        ctx.send_viewport_cmd(ViewportCommand::Maximized(!maximized));
    }
    if close_r.clicked() {
        ctx.send_viewport_cmd(ViewportCommand::Close);
    }
}

/// Draws the 2px foreground frame, the bottom-right pixel grip and handles 8-way resizing.
pub fn draw_outer_frame_and_resize(ctx: &egui::Context) {
    let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
    if maximized {
        return;
    }

    let screen = ctx.viewport_rect();
    let painter = ctx.layer_painter(LayerId::new(
        Order::Foreground,
        Id::unique("win98_outer_border"),
    ));
    win98::bevel_window_frame(&painter, screen);

    // Pixel resize grip in the bottom-right corner, like a classic Win98 window.
    let gx = screen.max.x - 4.0;
    let gy = screen.max.y - 4.0;
    for k in 0..3 {
        let d = k as f32 * 3.0;
        painter.rect_filled(
            Rect::from_min_size(pos2(gx - 2.0 - d, gy - 2.0), vec2(2.0, 2.0)),
            egui::CornerRadius::ZERO,
            Color32::from_rgb(0x80, 0x80, 0x80),
        );
        painter.rect_filled(
            Rect::from_min_size(pos2(gx - 2.0, gy - 2.0 - d), vec2(2.0, 2.0)),
            egui::CornerRadius::ZERO,
            Color32::from_rgb(0x80, 0x80, 0x80),
        );
    }

    let (hover, pressed) = ctx.input(|i| (i.pointer.hover_pos(), i.pointer.primary_pressed()));
    let Some(pos) = hover else {
        return;
    };

    let left = pos.x - screen.min.x <= win98::RESIZE_MARGIN;
    let right = screen.max.x - pos.x <= win98::RESIZE_MARGIN;
    let top = pos.y - screen.min.y <= win98::RESIZE_MARGIN;
    let bottom = screen.max.y - pos.y <= win98::RESIZE_MARGIN;

    let hit = match (left, right, top, bottom) {
        (true, _, true, _) => Some((ResizeDirection::NorthWest, CursorIcon::ResizeNorthWest)),
        (_, true, true, _) => Some((ResizeDirection::NorthEast, CursorIcon::ResizeNorthEast)),
        (true, _, _, true) => Some((ResizeDirection::SouthWest, CursorIcon::ResizeSouthWest)),
        (_, true, _, true) => Some((ResizeDirection::SouthEast, CursorIcon::ResizeSouthEast)),
        (true, _, _, _) => Some((ResizeDirection::West, CursorIcon::ResizeWest)),
        (_, true, _, _) => Some((ResizeDirection::East, CursorIcon::ResizeEast)),
        (_, _, true, _) => Some((ResizeDirection::North, CursorIcon::ResizeNorth)),
        (_, _, _, true) => Some((ResizeDirection::South, CursorIcon::ResizeSouth)),
        _ => None,
    };

    if let Some((dir, icon)) = hit {
        ctx.set_cursor_icon(icon);
        if pressed {
            ctx.send_viewport_cmd(ViewportCommand::BeginResize(dir));
        }
    }
}
