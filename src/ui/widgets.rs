//! Các hàm vẽ nút bấm và ngắt dòng văn bản dùng chung cho cửa sổ phụ & hộp thoại.

use super::layout::{px, Rect};
use crate::render::Canvas;

/// Vẽ nút bo góc đồng nhất theo bảng màu chuẩn của CMDView
/// (Active `#2563EB`, Hover `#DBEAFE`, Inactive `#F3F4F6`, Disabled `#F8FAFC`, Border `#CBD5E1`, góc bo 4 px).
pub(crate) fn draw_ui_button_state(
    canvas: &mut Canvas,
    r: Rect,
    label: &str,
    active: bool,
    hovered: bool,
    enabled: bool,
    left_align: bool,
    scale: f32,
) {
    let (bg, border, fg) = if !enabled {
        (0xf8fafc, 0xe2e8f0, 0x94a3b8)
    } else {
        match (active, hovered) {
            (true, true) => (0x1d4ed8, 0x1d4ed8, 0xffffff),
            (true, false) => (0x2563eb, 0x2563eb, 0xffffff),
            (false, true) => (0xdbeafe, 0x93c5fd, 0x1e40af),
            (false, false) => (0xf3f4f6, 0xcbd5e1, 0x1f2937),
        }
    };
    let radius = 4.0 * scale;
    canvas.rounded_rect(r.0, r.1, r.2, r.3, radius, bg, border, 1.0);
    let font_px = if left_align { 13.0 * scale } else { 12.0 * scale };
    if !label.is_empty() {
        let bold = left_align && active;
        let tx = if left_align {
            r.0 + px(10, scale)
        } else {
            let tw = Canvas::measure_text_ui(label, font_px, bold);
            r.0 + (r.2 - tw) / 2
        };
        canvas.text_ui(tx, r.1 + r.3 / 2, label, fg, font_px, bold, 1.0);
    }
}

/// Draw a crisp reusable Export icon (open tray with upward arrow) centered inside button `r`,
/// matching CMDView's standard button foreground colors for active/hover/default/disabled states.
pub(crate) fn draw_export_icon(
    canvas: &mut Canvas,
    r: Rect,
    active: bool,
    hovered: bool,
    enabled: bool,
    scale: f32,
) {
    let fg = if !enabled {
        0x94a3b8
    } else if active {
        0xffffff
    } else if hovered {
        0x1e40af
    } else {
        0x1f2937
    };
    let cx = r.0 as f32 + r.2 as f32 * 0.5;
    let cy = r.1 as f32 + r.3 as f32 * 0.5;
    let s = scale.max(1.0);
    let lw = (1.5 * s).max(1.25);

    // Tray (left wall, bottom bar, right wall)
    let tx0 = cx - 4.8 * s;
    let tx1 = cx + 4.8 * s;
    let ty_top = cy + 0.8 * s;
    let ty_bot = cy + 4.8 * s;
    canvas.line_2d((tx0, ty_top), (tx0, ty_bot), lw, fg);
    canvas.line_2d((tx0, ty_bot), (tx1, ty_bot), lw, fg);
    canvas.line_2d((tx1, ty_bot), (tx1, ty_top), lw, fg);

    // Upward export arrow
    let ay_bot = cy + 1.8 * s;
    let ay_top = cy - 4.8 * s;
    let ah = 3.0 * s;
    canvas.line_2d((cx, ay_bot), (cx, ay_top), lw, fg);
    canvas.line_2d((cx - ah, ay_top + ah), (cx, ay_top), lw, fg);
    canvas.line_2d((cx + ah, ay_top + ah), (cx, ay_top), lw, fg);
}

pub(crate) fn draw_ui_button(
    canvas: &mut Canvas,
    r: Rect,
    label: &str,
    active: bool,
    hovered: bool,
    left_align: bool,
    scale: f32,
) {
    draw_ui_button_state(canvas, r, label, active, hovered, true, left_align, scale);
}

/// Vẽ nút thanh công cụ / hộp thoại căn giữa chữ theo phong cách đồng nhất.
pub(crate) fn draw_button_ex(
    canvas: &mut Canvas,
    r: Rect,
    label: &str,
    active: bool,
    hovered: bool,
    scale: f32,
) {
    draw_ui_button_state(canvas, r, label, active, hovered, true, false, scale);
}

/// Vẽ nút thanh công cụ căn giữa chữ có hỗ trợ trạng thái vô hiệu hóa (`enabled = false`).
pub(crate) fn draw_button_state(
    canvas: &mut Canvas,
    r: Rect,
    label: &str,
    active: bool,
    hovered: bool,
    enabled: bool,
    scale: f32,
) {
    draw_ui_button_state(canvas, r, label, active, hovered, enabled, false, scale);
}

/// Vẽ nút menu bên trái căn lề trái chữ theo bảng màu chuẩn.
pub(crate) fn draw_menu_button(
    canvas: &mut Canvas,
    r: Rect,
    label: &str,
    active: bool,
    hovered: bool,
    scale: f32,
) {
    draw_ui_button(canvas, r, label, active, hovered, true, scale);
}

/// Horizontal slider with rounded track (`#CBD5E1`), active fill (`#2563EB`), and circular knob.
pub(crate) fn draw_slider(
    canvas: &mut Canvas,
    r: Rect,
    t: f32,
    hovered: bool,
    enabled: bool,
    scale: f32,
) {
    let frac = t.clamp(0.0, 1.0);
    let track_h = px(4, scale).max(2);
    let track_y = r.1 + (r.3 - track_h) / 2;
    let pad = px(6, scale);
    let tx0 = r.0 + pad;
    let tw = (r.2 - 2 * pad).max(4);
    let track_bg = if enabled { 0xcbd5e1 } else { 0xe2e8f0 };
    let fill_bg = if enabled { 0x2563eb } else { 0x94a3b8 };
    canvas.rounded_rect(tx0, track_y, tw, track_h, track_h as f32 * 0.5, track_bg, track_bg, 1.0);
    let fw = ((tw as f32 * frac).round() as i32).clamp(0, tw);
    if fw > 0 {
        canvas.rounded_rect(tx0, track_y, fw, track_h, track_h as f32 * 0.5, fill_bg, fill_bg, 1.0);
    }
    let kx = tx0 as f32 + tw as f32 * frac;
    let ky = (r.1 + r.3 / 2) as f32;
    let kr = 5.5 * scale;
    let knob_border = if !enabled {
        0xcbd5e1
    } else if hovered {
        0x1d4ed8
    } else {
        0x93c5fd
    };
    let knob_fill = if enabled { 0xffffff } else { 0xf8fafc };
    canvas.circle_2d(kx, ky, kr + 1.0 * scale, knob_border, knob_border);
    canvas.circle_2d(kx, ky, kr, knob_fill, knob_fill);
}

/// Rounded square color swatch (`16 * scale` px typical) with active blue selection ring.
pub(crate) fn draw_swatch(
    canvas: &mut Canvas,
    r: Rect,
    color: u32,
    selected: bool,
    hovered: bool,
    scale: f32,
) {
    let radius = 4.0 * scale;
    if selected {
        let b = px(2, scale).max(1);
        canvas.rounded_rect(
            r.0 - b,
            r.1 - b,
            r.2 + 2 * b,
            r.3 + 2 * b,
            radius + 1.5 * scale,
            0x2563eb,
            0x2563eb,
            1.0,
        );
    } else if hovered {
        let b = px(1, scale).max(1);
        canvas.rounded_rect(
            r.0 - b,
            r.1 - b,
            r.2 + 2 * b,
            r.3 + 2 * b,
            radius + 1.0 * scale,
            0x93c5fd,
            0x93c5fd,
            1.0,
        );
    }
    canvas.rounded_rect(r.0, r.1, r.2, r.3, radius, color, 0x64748b, 1.0);
}

/// Compact rounded progress bar (`frac` in `0.0..=1.0`).
#[allow(dead_code)]
pub(crate) fn draw_progress(canvas: &mut Canvas, r: Rect, frac: f32, scale: f32) {
    let f = frac.clamp(0.0, 1.0);
    let rad = (r.3 as f32 * 0.5).min(4.0 * scale);
    canvas.rounded_rect(r.0, r.1, r.2, r.3, rad, 0xe2e8f0, 0xcbd5e1, 1.0);
    let fw = ((r.2 as f32 * f).round() as i32).clamp(0, r.2);
    if fw > 0 {
        canvas.rounded_rect(r.0, r.1, fw, r.3, rad, 0x2563eb, 0x2563eb, 1.0);
    }
}

/// Mô tả một nút bấm trên thanh công cụ cửa sổ phụ (gồm hình chữ nhật, nhãn, trạng thái bật/vô hiệu hóa và tooltip).
pub(crate) struct ToolbarButton<'a> {
    pub(crate) rect: Rect,
    pub(crate) label: &'a str,
    pub(crate) active: bool,
    pub(crate) enabled: bool,
    pub(crate) tooltip: TooltipSpec<'a>,
}

/// Nội dung chú giải (tiêu đề, phím tắt nổi bật và mô tả ngắn).
pub(crate) struct TooltipSpec<'a> {
    pub(crate) title: &'a str,
    pub(crate) shortcut: &'a str,
    pub(crate) desc: &'a str,
}

/// Ngắt dòng theo chiều rộng pixel thực tế tại cỡ chữ `font_px`.
pub(crate) fn wrap_text_ui(msg: &str, max_width: i32, font_px: f32, bold: bool) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in msg.split('\n') {
        let mut cur = String::new();
        for word in paragraph.split_whitespace() {
            let candidate = if cur.is_empty() {
                word.to_string()
            } else {
                format!("{cur} {word}")
            };
            if !cur.is_empty() && Canvas::measure_text_ui(&candidate, font_px, bold) > max_width {
                lines.push(std::mem::take(&mut cur));
                cur.push_str(word);
            } else {
                cur = candidate;
            }
        }
        if !cur.is_empty() {
            lines.push(cur);
        }
    }
    lines
}

fn measure_tooltip_box(
    spec: &TooltipSpec<'_>,
    canvas_w: i32,
    scale: f32,
) -> (i32, i32, Vec<String>) {
    let margin = px(4, scale);
    let pad_x = px(9, scale);
    let pad_y = px(7, scale);
    let min_w = px(80, scale);
    let max_w = px(260, scale).min((canvas_w - 2 * margin).max(min_w));
    let max_content_w = (max_w - 2 * pad_x).max(px(40, scale));

    let title_px = 12.5 * scale;
    let desc_px = 11.5 * scale;
    let badge_px = 11.0 * scale;

    let title_w = Canvas::measure_text_ui(spec.title, title_px, true);
    let badge_w = if spec.shortcut.is_empty() {
        0
    } else {
        Canvas::measure_text_ui(spec.shortcut, badge_px, true) + px(9, scale)
    };
    let header_w = if badge_w > 0 {
        title_w + px(7, scale) + badge_w
    } else {
        title_w
    };

    let desc_lines = if spec.desc.is_empty() {
        Vec::new()
    } else {
        wrap_text_ui(spec.desc, max_content_w, desc_px, false)
    };
    let desc_max_w = desc_lines
        .iter()
        .map(|l| Canvas::measure_text_ui(l, desc_px, false))
        .max()
        .unwrap_or(0);

    let content_w = header_w.max(desc_max_w).min(max_content_w);
    let w = (content_w + 2 * pad_x).clamp(min_w, max_w);
    let title_h = px(15, scale);
    let line_step = px(14, scale);
    let h = if desc_lines.is_empty() {
        title_h + 2 * pad_y
    } else {
        pad_y + title_h + px(4, scale) + desc_lines.len() as i32 * line_step + pad_y - px(2, scale)
    };
    (w, h, desc_lines)
}

/// Tính vị trí và kích thước vừa khít nội dung cho tooltip menu dọc (`min 80px`, `max 260px`).
pub(crate) fn layout_tooltip(
    anchor: Rect,
    panel_right: i32,
    spec: &TooltipSpec<'_>,
    canvas_w: i32,
    canvas_h: i32,
    scale: f32,
) -> (Rect, Vec<String>) {
    let margin = px(4, scale);
    let (w, h, desc_lines) = measure_tooltip_box(spec, canvas_w, scale);
    let gap_x = px(9, scale);
    let right_x = panel_right + gap_x;
    let (raw_x, raw_y) = if right_x + w <= canvas_w - margin {
        (right_x, anchor.1 + (anchor.3 - h) / 2)
    } else {
        let below_y = anchor.1 + anchor.3 + px(6, scale);
        let y = if below_y + h <= canvas_h - margin {
            below_y
        } else {
            anchor.1 - h - px(6, scale)
        };
        (anchor.0, y)
    };
    let tx = raw_x.clamp(margin, (canvas_w - w - margin).max(margin));
    let ty = raw_y.clamp(margin, (canvas_h - h - margin).max(margin));
    ((tx, ty, w, h), desc_lines)
}

/// Tính vị trí tooltip cho nút trên thanh công cụ ngang (mặc định ngay phía dưới nút, căn giữa ngang và luôn trong cửa sổ).
pub(crate) fn layout_toolbar_tooltip(
    anchor: Rect,
    spec: &TooltipSpec<'_>,
    canvas_w: i32,
    canvas_h: i32,
    scale: f32,
) -> (Rect, Vec<String>) {
    let margin = px(4, scale);
    let (w, h, desc_lines) = measure_tooltip_box(spec, canvas_w, scale);
    let below_y = anchor.1 + anchor.3 + px(8, scale);
    let raw_y = if below_y + h <= canvas_h - margin {
        below_y
    } else {
        anchor.1 - h - px(8, scale)
    };
    let raw_x = anchor.0 + (anchor.2 - w) / 2;
    let tx = raw_x.clamp(margin, (canvas_w - w - margin).max(margin));
    let ty = raw_y.clamp(margin, (canvas_h - h - margin).max(margin));
    ((tx, ty, w, h), desc_lines)
}

/// Vẽ hộp chú giải (tooltip) màu than đậm `#1F2937`, bo góc 6 px, bóng đổ nhẹ và độ mờ fade `opacity`.
pub(crate) fn draw_tooltip_box(
    canvas: &mut Canvas,
    r: Rect,
    spec: &TooltipSpec<'_>,
    desc_lines: &[String],
    opacity: f32,
    scale: f32,
) {
    let op = opacity.clamp(0.0, 1.0);
    if op <= 0.001 {
        return;
    }
    let radius = 6.0 * scale;
    let s1 = px(1, scale).max(1);
    let s2 = px(2, scale).max(1);
    // Bóng đổ mềm nhẹ phía dưới tooltip
    canvas.rounded_rect(
        r.0 - s1,
        r.1 + s1,
        r.2 + 2 * s1,
        r.3 + 2 * s1,
        radius + scale,
        0x000000,
        0x000000,
        0.07 * op,
    );
    canvas.rounded_rect(
        r.0,
        r.1 + s2,
        r.2,
        r.3,
        radius,
        0x000000,
        0x000000,
        0.13 * op,
    );
    // Nền than đậm `#1F2937`, viền `#374151`
    canvas.rounded_rect(r.0, r.1, r.2, r.3, radius, 0x1f2937, 0x374151, op);

    let pad_x = px(9, scale);
    let pad_y = px(7, scale);
    let title_px = 12.5 * scale;
    let desc_px = 11.5 * scale;
    let badge_px = 11.0 * scale;
    let title_h = px(15, scale);
    let title_cy = r.1 + pad_y + title_h / 2;
    canvas.text_ui(r.0 + pad_x, title_cy, spec.title, 0xffffff, title_px, true, op);

    if !spec.shortcut.is_empty() {
        let title_w = Canvas::measure_text_ui(spec.title, title_px, true);
        let key_w = Canvas::measure_text_ui(spec.shortcut, badge_px, true);
        let bx = r.0 + pad_x + title_w + px(7, scale);
        let bw = key_w + px(9, scale);
        let bh = title_h;
        let by = r.1 + pad_y;
        canvas.rounded_rect(bx, by, bw, bh, 3.0 * scale, 0x374151, 0x4b5563, op);
        canvas.text_ui(
            bx + (bw - key_w) / 2,
            by + bh / 2,
            spec.shortcut,
            0xffffff,
            badge_px,
            true,
            op,
        );
    }

    let desc_y0 = r.1 + pad_y + title_h + px(4, scale);
    let line_step = px(14, scale);
    for (i, line) in desc_lines.iter().enumerate() {
        canvas.text_ui(
            r.0 + pad_x,
            desc_y0 + i as i32 * line_step + line_step / 2 - px(1, scale),
            line,
            0xcbd5e1,
            desc_px,
            false,
            op,
        );
    }
}

pub(crate) fn wrap_text(msg: &str, max_chars: usize) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in msg.split('\n') {
        let mut cur = String::new();
        for word in paragraph.split_whitespace() {
            if !cur.is_empty() && cur.chars().count() + 1 + word.chars().count() > max_chars {
                lines.push(std::mem::take(&mut cur));
            }
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(word);
        }
        if !cur.is_empty() {
            lines.push(cur);
        }
    }
    lines
}
