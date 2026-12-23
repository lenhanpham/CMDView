//! Các hàm vẽ nút bấm và ngắt dòng văn bản dùng chung cho cửa sổ phụ & hộp thoại.

use super::layout::Rect;
use crate::render::Canvas;

pub(crate) fn draw_button(canvas: &mut Canvas, r: Rect, label: &str, active: bool, scale: i32) {
    let (bg, border, fg) = if active {
        (0x2563eb, 0x1d4ed8, 0xffffff)
    } else {
        (0xe2e8f0, 0x94a3b8, 0x1e293b)
    };
    canvas.rect(r.0, r.1, r.2, r.3, bg, border, 1.0);
    let tw = label.chars().count() as i32 * 8 * scale;
    canvas.text(r.0 + (r.2 - tw) / 2, r.1 + (r.3 - 8 * scale) / 2, label, fg, scale);
}

/// Vẽ nút menu bo góc theo bảng màu chuẩn (Active `#2563EB`, Hover `#DBEAFE`, Inactive `#F3F4F6`, Border `#CBD5E1`).
pub(crate) fn draw_menu_button(
    canvas: &mut Canvas,
    r: Rect,
    label: &str,
    active: bool,
    hovered: bool,
    scale: i32,
) {
    let (bg, border, fg) = match (active, hovered) {
        (true, true) => (0x1d4ed8, 0x1d4ed8, 0xffffff),
        (true, false) => (0x2563eb, 0x2563eb, 0xffffff),
        (false, true) => (0xdbeafe, 0x93c5fd, 0x1e40af),
        (false, false) => (0xf3f4f6, 0xcbd5e1, 0x1f2937),
    };
    let radius = 4.0 * scale as f32;
    canvas.rounded_rect(r.0, r.1, r.2, r.3, radius, bg, border, 1.0);
    canvas.text_prop(r.0 + 10 * scale, r.1 + (r.3 - 8 * scale) / 2, label, fg, scale);
}

/// Nội dung chú giải (tiêu đề, phím tắt nổi bật và mô tả ngắn).
pub(crate) struct TooltipSpec<'a> {
    pub(crate) title: &'a str,
    pub(crate) shortcut: &'a str,
    pub(crate) desc: &'a str,
}

/// Ngắt dòng theo chiều rộng pixel thực tế của `text_prop`.
pub(crate) fn wrap_text_prop(msg: &str, max_width: i32, scale: i32) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in msg.split('\n') {
        let mut cur = String::new();
        for word in paragraph.split_whitespace() {
            let candidate = if cur.is_empty() {
                word.to_string()
            } else {
                format!("{cur} {word}")
            };
            if !cur.is_empty() && Canvas::measure_text_prop(&candidate, scale) > max_width {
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

/// Tính vị trí và kích thước vừa khít nội dung cho tooltip (`min 80px`, `max 260px`, tự động xuống dưới & sang trái nếu thiếu chỗ).
pub(crate) fn layout_tooltip(
    anchor: Rect,
    panel_right: i32,
    spec: &TooltipSpec<'_>,
    canvas_w: i32,
    canvas_h: i32,
    scale: i32,
) -> (Rect, Vec<String>) {
    let margin = 4 * scale;
    let pad_x = 8 * scale;
    let pad_y = 6 * scale;
    let min_w = 80 * scale;
    let max_w = (260 * scale).min((canvas_w - 2 * margin).max(min_w));
    let max_content_w = (max_w - 2 * pad_x).max(40 * scale);

    let title_w = Canvas::measure_text_prop(spec.title, scale);
    let badge_w = if spec.shortcut.is_empty() {
        0
    } else {
        Canvas::measure_text_prop(spec.shortcut, scale) + 8 * scale
    };
    let header_w = if badge_w > 0 {
        title_w + 6 * scale + badge_w
    } else {
        title_w
    };

    let desc_lines = if spec.desc.is_empty() {
        Vec::new()
    } else {
        wrap_text_prop(spec.desc, max_content_w, scale)
    };
    let desc_max_w = desc_lines
        .iter()
        .map(|l| Canvas::measure_text_prop(l, scale))
        .max()
        .unwrap_or(0);

    let content_w = header_w.max(desc_max_w).min(max_content_w);
    let w = (content_w + 2 * pad_x).clamp(min_w, max_w);
    let title_h = 12 * scale;
    let line_step = 11 * scale;
    let h = if desc_lines.is_empty() {
        title_h + 2 * pad_y
    } else {
        pad_y + title_h + 3 * scale + (desc_lines.len() as i32 - 1) * line_step + 8 * scale + pad_y
    };

    let gap_x = 9 * scale;
    let right_x = panel_right + gap_x;
    let (raw_x, raw_y) = if right_x + w <= canvas_w - margin {
        // Mặc định: bên phải nút và căn giữa theo chiều dọc so với nút
        (right_x, anchor.1 + (anchor.3 - h) / 2)
    } else {
        // Thiếu chỗ bên phải: chuyển xuống dưới và căn trái đè lên menu
        let below_y = anchor.1 + anchor.3 + 6 * scale;
        let y = if below_y + h <= canvas_h - margin {
            below_y
        } else {
            anchor.1 - h - 6 * scale
        };
        (anchor.0, y)
    };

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
    scale: i32,
) {
    let op = opacity.clamp(0.0, 1.0);
    if op <= 0.001 {
        return;
    }
    let radius = 6.0 * scale as f32;
    // Bóng đổ mềm nhẹ phía dưới tooltip
    canvas.rounded_rect(
        r.0 - scale,
        r.1 + scale,
        r.2 + 2 * scale,
        r.3 + 2 * scale,
        radius + scale as f32,
        0x000000,
        0x000000,
        0.07 * op,
    );
    canvas.rounded_rect(
        r.0,
        r.1 + 2 * scale,
        r.2,
        r.3,
        radius,
        0x000000,
        0x000000,
        0.13 * op,
    );
    // Nền than đậm `#1F2937`, viền `#374151`
    canvas.rounded_rect(r.0, r.1, r.2, r.3, radius, 0x1f2937, 0x374151, op);

    let pad_x = 8 * scale;
    let pad_y = 6 * scale;
    let title_y = r.1 + pad_y + 2 * scale;
    canvas.text_prop_alpha(r.0 + pad_x, title_y, spec.title, 0xffffff, op, scale);

    if !spec.shortcut.is_empty() {
        let title_w = Canvas::measure_text_prop(spec.title, scale);
        let key_w = Canvas::measure_text_prop(spec.shortcut, scale);
        let bx = r.0 + pad_x + title_w + 6 * scale;
        let bw = key_w + 8 * scale;
        let bh = 12 * scale;
        let by = r.1 + pad_y;
        canvas.rounded_rect(bx, by, bw, bh, 3.0 * scale as f32, 0x374151, 0x4b5563, op);
        canvas.text_prop_alpha(
            bx + (bw - key_w) / 2,
            by + (bh - 8 * scale) / 2,
            spec.shortcut,
            0xffffff,
            op,
            scale,
        );
    }

    let desc_y0 = r.1 + pad_y + 15 * scale;
    for (i, line) in desc_lines.iter().enumerate() {
        canvas.text_prop_alpha(
            r.0 + pad_x,
            desc_y0 + i as i32 * 11 * scale,
            line,
            0xcbd5e1,
            op,
            scale,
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
