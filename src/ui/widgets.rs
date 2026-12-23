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
