//! Windows 98 palette, theme and pixel-sharp drawing helpers.
//!
//! All bevels are painted as 1px-aligned filled rectangles instead of anti-aliased
//! strokes, so the classic 3D borders stay crisp at any DPI.

use egui::{
    Align2, Color32, CornerRadius, FontId, Margin, Painter, Rect, Response, Sense, Stroke,
    TextStyle, Ui, pos2, vec2,
};

// Classic Windows 98 palette.
pub const FACE: Color32 = Color32::from_rgb(0xC0, 0xC0, 0xC0);
pub const FACE_LIGHT: Color32 = Color32::from_rgb(0xDF, 0xDF, 0xDF);
pub const WHITE: Color32 = Color32::from_rgb(0xFF, 0xFF, 0xFF);
pub const SHADOW: Color32 = Color32::from_rgb(0x80, 0x80, 0x80);
pub const DARK: Color32 = Color32::from_rgb(0x00, 0x00, 0x00);
pub const DESKTOP: Color32 = Color32::from_rgb(0x00, 0x80, 0x80);
pub const NAVY: Color32 = Color32::from_rgb(0x00, 0x00, 0x80);
pub const BLUE_END: Color32 = Color32::from_rgb(0x10, 0x84, 0xD0);
pub const INACTIVE_L: Color32 = Color32::from_rgb(0x80, 0x80, 0x80);
pub const INACTIVE_R: Color32 = Color32::from_rgb(0xB5, 0xB5, 0xB5);

// CRT / console palette.
pub const CRT_BG: Color32 = Color32::from_rgb(0x00, 0x00, 0x00);
pub const CRT_GRID: Color32 = Color32::from_rgb(0x00, 0x55, 0x00);
pub const CRT_LIME: Color32 = Color32::from_rgb(0x00, 0xEE, 0x00);
pub const CRT_AMBER: Color32 = Color32::from_rgb(0xFF, 0xAA, 0x00);

// Memory bar palette.
pub const BAR_WEIGHTS_GPU: Color32 = Color32::from_rgb(0x00, 0x80, 0x00);
pub const BAR_WEIGHTS_CPU: Color32 = Color32::from_rgb(0x00, 0x00, 0xA8);
pub const BAR_KV: Color32 = Color32::from_rgb(0x00, 0x80, 0x80);
pub const BAR_COMPUTE: Color32 = Color32::from_rgb(0xC0, 0x60, 0x00);
pub const BAR_OTHER: Color32 = Color32::from_rgb(0x80, 0x80, 0x80);
pub const BAR_OOM: Color32 = Color32::from_rgb(0xC0, 0x00, 0x00);

// Layer-stack palette (matches the reference: GPU = green, CPU = blue, KV = amber).
pub const LAYER_GPU: Color32 = Color32::from_rgb(0x00, 0x80, 0x00);
pub const LAYER_CPU: Color32 = Color32::from_rgb(0x18, 0x24, 0xA8);
pub const LAYER_KV: Color32 = Color32::from_rgb(0xD0, 0x8C, 0x00);
pub const LAYER_MOE_CPU: Color32 = Color32::from_rgb(0xB0, 0x70, 0x00);

pub const TITLEBAR_H: f32 = 20.0;
pub const RESIZE_MARGIN: f32 = 5.0;

#[inline]
fn hline(p: &Painter, x0: f32, x1: f32, y: f32, color: Color32) {
    if x1 > x0 {
        p.rect_filled(
            Rect::from_min_max(pos2(x0, y), pos2(x1, y + 1.0)),
            CornerRadius::ZERO,
            color,
        );
    }
}

#[inline]
fn vline(p: &Painter, x: f32, y0: f32, y1: f32, color: Color32) {
    if y1 > y0 {
        p.rect_filled(
            Rect::from_min_max(pos2(x, y0), pos2(x + 1.0, y1)),
            CornerRadius::ZERO,
            color,
        );
    }
}

/// Two-pixel Win98 bevel: outer and inner colors for the top-left and bottom-right pairs.
pub fn bevel_2px(
    p: &Painter,
    r: Rect,
    tl_outer: Color32,
    tl_inner: Color32,
    br_inner: Color32,
    br_outer: Color32,
) {
    let x0 = r.min.x.floor();
    let y0 = r.min.y.floor();
    let x1 = r.max.x.floor();
    let y1 = r.max.y.floor();
    hline(p, x0, x1 - 1.0, y0, tl_outer);
    vline(p, x0, y0, y1 - 1.0, tl_outer);
    hline(p, x0, x1, y1 - 1.0, br_outer);
    vline(p, x1 - 1.0, y0, y1, br_outer);

    hline(p, x0 + 1.0, x1 - 2.0, y0 + 1.0, tl_inner);
    vline(p, x0 + 1.0, y0 + 1.0, y1 - 2.0, tl_inner);
    hline(p, x0 + 1.0, x1 - 1.0, y1 - 2.0, br_inner);
    vline(p, x1 - 2.0, y0 + 1.0, y1 - 1.0, br_inner);
}

/// Outer 2px window frame.
pub fn bevel_window_frame(p: &Painter, r: Rect) {
    bevel_2px(p, r, FACE_LIGHT, WHITE, SHADOW, DARK);
}

/// Raised bevel: buttons, toolbars, panels.
pub fn bevel_raised(p: &Painter, r: Rect) {
    bevel_2px(p, r, WHITE, FACE_LIGHT, SHADOW, DARK);
}

/// Sunken bevel: text fields, lists, plots.
pub fn bevel_sunken(p: &Painter, r: Rect) {
    bevel_2px(p, r, SHADOW, DARK, FACE_LIGHT, WHITE);
}

/// Thin 1px sunken cell used by the status bar.
pub fn bevel_status(p: &Painter, r: Rect) {
    let x0 = r.min.x.floor();
    let y0 = r.min.y.floor();
    let x1 = r.max.x.floor();
    let y1 = r.max.y.floor();
    hline(p, x0, x1 - 1.0, y0, SHADOW);
    vline(p, x0, y0, y1 - 1.0, SHADOW);
    hline(p, x0, x1, y1 - 1.0, WHITE);
    vline(p, x1 - 1.0, y0, y1, WHITE);
}

/// Horizontal title-bar gradient (navy → blue when active, gray when inactive).
pub fn draw_h_gradient(p: &Painter, rect: Rect, left: Color32, right: Color32) {
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(rect.left_top(), left);
    mesh.colored_vertex(rect.right_top(), right);
    mesh.colored_vertex(rect.right_bottom(), right);
    mesh.colored_vertex(rect.left_bottom(), left);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    p.add(egui::Shape::mesh(mesh));
}

/// Applies the global Win98 look: square corners, no shadows, classic palette and spacing.
pub fn apply_win98_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::light();
    visuals.panel_fill = FACE;
    visuals.window_fill = FACE;
    visuals.extreme_bg_color = WHITE;
    visuals.text_edit_bg_color = Some(WHITE);
    visuals.faint_bg_color = FACE_LIGHT;
    visuals.override_text_color = None;
    visuals.window_corner_radius = CornerRadius::ZERO;
    visuals.menu_corner_radius = CornerRadius::ZERO;
    visuals.window_shadow = egui::epaint::Shadow::NONE;
    visuals.popup_shadow = egui::epaint::Shadow::NONE;
    visuals.window_stroke = Stroke::new(1.0, DARK);
    visuals.selection.bg_fill = NAVY;
    visuals.selection.stroke = Stroke::new(1.0, WHITE);
    visuals.hyperlink_color = NAVY;
    visuals.slider_trailing_fill = true;

    // Remove rounding from every built-in widget state.
    for w in [
        &mut visuals.widgets.noninteractive,
        &mut visuals.widgets.inactive,
        &mut visuals.widgets.hovered,
        &mut visuals.widgets.active,
        &mut visuals.widgets.open,
    ] {
        w.corner_radius = CornerRadius::ZERO;
        w.bg_fill = FACE;
        w.weak_bg_fill = FACE;
        w.fg_stroke = Stroke::new(1.0, DARK);
        w.bg_stroke = Stroke::new(1.0, SHADOW);
        w.expansion = 0.0;
    }
    visuals.widgets.active.bg_fill = NAVY;
    visuals.widgets.active.weak_bg_fill = NAVY;
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, WHITE);

    // Force the light theme even if the OS prefers dark mode: Win98 has no dark mode.
    ctx.set_theme(egui::Theme::Light);
    ctx.set_visuals_of(egui::Theme::Light, visuals);

    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = vec2(4.0, 4.0);
        style.spacing.button_padding = vec2(6.0, 2.0);
        style.spacing.window_margin = Margin::same(4);
        style.spacing.menu_margin = Margin::same(2);
        style.spacing.interact_size = vec2(24.0, 18.0);
        style.spacing.scroll.bar_width = 14.0;
        style.spacing.scroll.floating = false;
        style.spacing.scroll.foreground_color = false;
        style.spacing.scroll.bar_inner_margin = 0.0;
        style.spacing.scroll.bar_outer_margin = 0.0;

        // Compact bitmap-era text sizes for built-in widgets (labels, sliders, menus).
        style
            .text_styles
            .insert(TextStyle::Body, FontId::proportional(12.0));
        style
            .text_styles
            .insert(TextStyle::Button, FontId::proportional(12.0));
        style
            .text_styles
            .insert(TextStyle::Small, FontId::proportional(9.5));
        style
            .text_styles
            .insert(TextStyle::Monospace, FontId::monospace(10.5));
        style
            .text_styles
            .insert(TextStyle::Heading, FontId::proportional(13.5));
    });
}

fn button_impl(
    ui: &mut Ui,
    label: &str,
    min_size: egui::Vec2,
    font: FontId,
    pad_w: f32,
    pad_h: f32,
) -> Response {
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font.clone(), DARK);
    let size = vec2(
        (galley.size().x + pad_w).max(min_size.x),
        (galley.size().y + pad_h).max(min_size.y),
    );
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let pressed = resp.is_pointer_button_down_on();
    let p = ui.painter();

    p.rect_filled(rect, CornerRadius::ZERO, FACE);
    if pressed {
        bevel_2px(p, rect, DARK, SHADOW, FACE_LIGHT, WHITE);
    } else {
        bevel_raised(p, rect);
    }

    let offset = if pressed {
        vec2(1.0, 1.0)
    } else {
        vec2(0.0, 0.0)
    };
    let text_color = if ui.is_enabled() { DARK } else { SHADOW };
    p.text(
        rect.center() + offset,
        Align2::CENTER_CENTER,
        label,
        font,
        text_color,
    );
    resp
}

/// Classic raised Win98 button with press-through and a (+1, +1) caption shift.
pub fn button(ui: &mut Ui, label: &str, min_size: egui::Vec2) -> Response {
    button_impl(ui, label, min_size, FontId::proportional(12.0), 16.0, 6.0)
}

/// Compact Win98 button for message headers and dense tool rows.
pub fn small_button(ui: &mut Ui, label: &str, min_size: egui::Vec2) -> Response {
    button_impl(ui, label, min_size, FontId::proportional(10.5), 10.0, 4.0)
}

/// Toggle button: active state is navy with white text; inactive state is raised gray.
pub fn toggle_button(ui: &mut Ui, label: &str, active: bool) -> Response {
    let font = FontId::proportional(11.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font.clone(), DARK);
    let size = vec2(galley.size().x + 9.0, 20.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let pressed = resp.is_pointer_button_down_on();
    let p = ui.painter();

    if active {
        p.rect_filled(rect, CornerRadius::ZERO, NAVY);
        bevel_2px(p, rect, DARK, SHADOW, FACE_LIGHT, WHITE);
        p.text(
            rect.center() + vec2(1.0, 1.0),
            Align2::CENTER_CENTER,
            label,
            font,
            WHITE,
        );
    } else if pressed {
        p.rect_filled(rect, CornerRadius::ZERO, FACE_LIGHT);
        bevel_2px(p, rect, DARK, SHADOW, FACE_LIGHT, WHITE);
        p.text(
            rect.center() + vec2(1.0, 1.0),
            Align2::CENTER_CENTER,
            label,
            font,
            DARK,
        );
    } else {
        p.rect_filled(rect, CornerRadius::ZERO, FACE);
        bevel_raised(p, rect);
        p.text(rect.center(), Align2::CENTER_CENTER, label, font, DARK);
    }
    resp
}

/// Property-sheet tab: the active tab is lighter and merges into the panel below.
pub fn tab_button(ui: &mut Ui, label: &str, active: bool, min_width: f32) -> Response {
    let font = FontId::proportional(12.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font.clone(), DARK);
    let size = vec2((galley.size().x + 16.0).max(min_width), 22.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let p = ui.painter();

    let x0 = rect.min.x.floor();
    let y0 = rect.min.y.floor();
    let x1 = rect.max.x.floor();
    let y1 = rect.max.y.floor();

    if active {
        p.rect_filled(rect, CornerRadius::ZERO, FACE_LIGHT);
        hline(p, x0, x1 - 1.0, y0, WHITE);
        vline(p, x0, y0, y1 - 1.0, WHITE);
        vline(p, x1 - 1.0, y0, y1, SHADOW);
        hline(p, x0 + 1.0, x1 - 1.0, y0 + 1.0, FACE_LIGHT);
        hline(p, x0 + 1.0, x1 - 1.0, y1 - 1.0, FACE_LIGHT);
        p.text(
            pos2(rect.center().x.floor(), rect.center().y.floor()),
            Align2::CENTER_CENTER,
            label,
            font,
            DARK,
        );
    } else {
        p.rect_filled(rect, CornerRadius::ZERO, FACE);
        bevel_raised(p, rect);
        p.text(rect.center(), Align2::CENTER_CENTER, label, font, DARK);
    }
    resp
}

/// Flat bordered tag (for example `minijinja: chat_template`).
pub fn tag(ui: &mut Ui, label: &str) -> Response {
    let font = FontId::monospace(9.5);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font.clone(), DARK);
    let size = vec2(galley.size().x + 10.0, 18.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::ZERO, FACE_LIGHT);
    let x0 = rect.min.x.floor();
    let y0 = rect.min.y.floor();
    let x1 = rect.max.x.floor();
    let y1 = rect.max.y.floor();
    hline(p, x0, x1, y0, SHADOW);
    hline(p, x0, x1, y1 - 1.0, WHITE);
    vline(p, x0, y0, y1, SHADOW);
    vline(p, x1 - 1.0, y0, y1, WHITE);
    p.text(
        pos2(rect.center().x.floor(), rect.center().y.floor()),
        Align2::CENTER_CENTER,
        label,
        font,
        DARK,
    );
    resp
}

/// Pixel caption button icon: minimize, maximize, restore or close.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptionIcon {
    Minimize,
    Maximize,
    Restore,
    Close,
}

pub fn caption_button(p: &Painter, rect: Rect, icon: CaptionIcon, pressed: bool) {
    p.rect_filled(rect, CornerRadius::ZERO, FACE);
    if pressed {
        bevel_2px(p, rect, DARK, SHADOW, FACE_LIGHT, WHITE);
    } else {
        bevel_raised(p, rect);
    }

    let c = rect.center();
    let ox = c.x.floor() + if pressed { 1.0 } else { 0.0 };
    let oy = c.y.floor() + if pressed { 1.0 } else { 0.0 };

    match icon {
        CaptionIcon::Minimize => {
            p.rect_filled(
                Rect::from_min_size(pos2(ox - 4.0, oy + 2.0), vec2(7.0, 2.0)),
                CornerRadius::ZERO,
                DARK,
            );
        }
        CaptionIcon::Maximize => {
            let r = Rect::from_min_size(pos2(ox - 4.0, oy - 4.0), vec2(9.0, 8.0));
            p.rect_filled(
                Rect::from_min_size(r.min, vec2(9.0, 2.0)),
                CornerRadius::ZERO,
                DARK,
            );
            hline(p, r.min.x, r.max.x, r.max.y - 1.0, DARK);
            vline(p, r.min.x, r.min.y, r.max.y, DARK);
            vline(p, r.max.x - 1.0, r.min.y, r.max.y, DARK);
        }
        CaptionIcon::Restore => {
            // Back square.
            let back = Rect::from_min_size(pos2(ox - 2.0, oy - 5.0), vec2(7.0, 6.0));
            p.rect_filled(
                Rect::from_min_size(back.min, vec2(7.0, 2.0)),
                CornerRadius::ZERO,
                DARK,
            );
            hline(p, back.min.x, back.max.x, back.max.y - 1.0, DARK);
            vline(p, back.min.x, back.min.y, back.max.y, DARK);
            vline(p, back.max.x - 1.0, back.min.y, back.max.y, DARK);
            // Front square.
            let front = Rect::from_min_size(pos2(ox - 5.0, oy - 2.0), vec2(7.0, 6.0));
            p.rect_filled(front, CornerRadius::ZERO, FACE);
            p.rect_filled(
                Rect::from_min_size(front.min, vec2(7.0, 2.0)),
                CornerRadius::ZERO,
                DARK,
            );
            hline(p, front.min.x, front.max.x, front.max.y - 1.0, DARK);
            vline(p, front.min.x, front.min.y, front.max.y, DARK);
            vline(p, front.max.x - 1.0, front.min.y, front.max.y, DARK);
        }
        CaptionIcon::Close => {
            // Crisp pixel cross, 2px thick.
            for i in 0..7 {
                let d = i as f32;
                p.rect_filled(
                    Rect::from_min_size(pos2(ox - 4.0 + d, oy - 3.0 + d), vec2(2.0, 1.0)),
                    CornerRadius::ZERO,
                    DARK,
                );
                p.rect_filled(
                    Rect::from_min_size(pos2(ox + 2.0 - d, oy - 3.0 + d), vec2(2.0, 1.0)),
                    CornerRadius::ZERO,
                    DARK,
                );
            }
        }
    }
}

/// Tiny 14×14 pixel chip/terminal icon for the title bar.
pub fn draw_app_icon(p: &Painter, origin: egui::Pos2) {
    let x = origin.x.floor();
    let y = origin.y.floor();
    p.rect_filled(
        Rect::from_min_size(pos2(x + 1.0, y + 1.0), vec2(12.0, 12.0)),
        CornerRadius::ZERO,
        DARK,
    );
    p.rect_filled(
        Rect::from_min_size(pos2(x + 2.0, y + 2.0), vec2(10.0, 10.0)),
        CornerRadius::ZERO,
        DESKTOP,
    );
    p.rect_filled(
        Rect::from_min_size(pos2(x + 4.0, y + 4.0), vec2(6.0, 6.0)),
        CornerRadius::ZERO,
        NAVY,
    );
    p.rect_filled(
        Rect::from_min_size(pos2(x + 5.0, y + 5.0), vec2(2.0, 2.0)),
        CornerRadius::ZERO,
        CRT_LIME,
    );
    p.rect_filled(
        Rect::from_min_size(pos2(x + 8.0, y + 8.0), vec2(1.0, 1.0)),
        CornerRadius::ZERO,
        WHITE,
    );
}

/// Win98 GroupBox frame around arbitrary contents.
pub fn group_box(ui: &mut Ui, title: &str, add_contents: impl FnOnce(&mut Ui)) {
    group_box_impl(ui, title, None, add_contents);
}

/// GroupBox with a right-aligned monospace badge etched into the top border.
pub fn group_box_badge(ui: &mut Ui, title: &str, badge: &str, add_contents: impl FnOnce(&mut Ui)) {
    group_box_impl(ui, title, Some(badge), add_contents);
}

fn group_box_impl(
    ui: &mut Ui,
    title: &str,
    badge: Option<&str>,
    add_contents: impl FnOnce(&mut Ui),
) {
    let p = ui.painter().clone();
    let title_font = FontId::proportional(11.0);
    let inner = egui::Frame::NONE
        .inner_margin(Margin {
            left: 7,
            right: 7,
            top: 10,
            bottom: 6,
        })
        .show(ui, add_contents);
    let r = inner.response.rect;
    let frame_r = Rect::from_min_max(pos2(r.min.x, r.min.y + 5.0), r.max);

    let x0 = frame_r.min.x.floor();
    let y0 = frame_r.min.y.floor();
    let x1 = frame_r.max.x.floor();
    let y1 = frame_r.max.y.floor();

    // Double etched GroupBox line (gray + white).
    hline(&p, x0, x1 - 1.0, y0, SHADOW);
    hline(&p, x0 + 1.0, x1 - 2.0, y0 + 1.0, WHITE);
    vline(&p, x0, y0, y1 - 1.0, SHADOW);
    vline(&p, x0 + 1.0, y0 + 1.0, y1 - 2.0, WHITE);
    hline(&p, x0, x1, y1 - 1.0, WHITE);
    hline(&p, x0 + 1.0, x1 - 1.0, y1 - 2.0, SHADOW);
    vline(&p, x1 - 1.0, y0, y1, WHITE);
    vline(&p, x1 - 2.0, y0 + 1.0, y1 - 1.0, SHADOW);

    // Caption plate over the top border.
    let title_galley = p.layout_no_wrap(title.to_owned(), title_font.clone(), DARK);
    let title_bg = Rect::from_min_size(
        pos2(x0 + 7.0, r.min.y - 1.0),
        vec2(title_galley.size().x + 6.0, title_galley.size().y + 2.0),
    );
    p.rect_filled(title_bg, CornerRadius::ZERO, FACE);
    p.text(
        pos2(title_bg.min.x + 3.0, title_bg.min.y + 1.0),
        Align2::LEFT_TOP,
        title,
        title_font,
        DARK,
    );

    // Optional right-aligned badge plate.
    if let Some(badge) = badge {
        let badge_font = FontId::monospace(9.5);
        let badge_galley = p.layout_no_wrap(badge.to_owned(), badge_font.clone(), DARK);
        let badge_bg = Rect::from_min_size(
            pos2(x1 - 7.0 - badge_galley.size().x - 8.0, r.min.y - 1.0),
            vec2(badge_galley.size().x + 8.0, badge_galley.size().y + 2.0),
        );
        // Do not draw the badge over the title if the panel is too narrow.
        if badge_bg.min.x > title_bg.max.x + 4.0 {
            p.rect_filled(badge_bg, CornerRadius::ZERO, FACE);
            p.text(
                pos2(badge_bg.min.x + 4.0, badge_bg.min.y + 1.0),
                Align2::LEFT_TOP,
                badge,
                badge_font,
                DARK,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn win98_palette_matches_classic_colors() {
        assert_eq!(FACE, Color32::from_rgb(0xC0, 0xC0, 0xC0));
        assert_eq!(NAVY, Color32::from_rgb(0x00, 0x00, 0x80));
        assert_eq!(BLUE_END, Color32::from_rgb(0x10, 0x84, 0xD0));
        assert_eq!(DESKTOP, Color32::from_rgb(0x00, 0x80, 0x80));
    }

    #[test]
    fn memory_and_layer_palettes_are_distinct() {
        let bars = [
            BAR_WEIGHTS_GPU,
            BAR_WEIGHTS_CPU,
            BAR_KV,
            BAR_COMPUTE,
            BAR_OTHER,
        ];
        for (i, a) in bars.iter().enumerate() {
            for b in &bars[i + 1..] {
                assert_ne!(a, b, "memory bar segments must stay distinguishable");
            }
        }
        let layers = [LAYER_GPU, LAYER_CPU, LAYER_KV, LAYER_MOE_CPU];
        for (i, a) in layers.iter().enumerate() {
            for b in &layers[i + 1..] {
                assert_ne!(a, b, "layer stack segments must stay distinguishable");
            }
        }
        // GPU weights intentionally share the layer-stack GPU green.
        assert_eq!(BAR_WEIGHTS_GPU, LAYER_GPU);
    }
}
