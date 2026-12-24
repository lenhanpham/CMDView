//! Ô nhập số tái sử dụng với con trỏ, bôi đen chuột/bàn phím, Ctrl+A, Backspace, Delete.

use crate::render::Canvas;
use std::time::{Duration, Instant};
use winit::keyboard::{Key, ModifiersState, NamedKey};

/// Ô nhập số hỗ trợ con trỏ trái/phải, bôi đen bằng chuột hoặc Shift+phím mũi tên, Ctrl+A, Backspace, Delete
pub(crate) struct TextInput {
    pub(crate) text: String,
    pub(crate) cursor: usize,
    pub(crate) anchor: usize,
    pub(crate) dragging: bool,
    select_all_on_up: bool,
    last_click: Option<(Instant, f32)>,
    allow_dot: bool,
    max_len: usize,
}

impl TextInput {
    pub(crate) fn new_selected(text: String, allow_dot: bool, max_len: usize) -> Self {
        let len = text.len();
        Self {
            text,
            cursor: len,
            anchor: 0,
            dragging: false,
            select_all_on_up: false,
            last_click: None,
            allow_dot,
            max_len,
        }
    }

    pub(crate) fn sel_range(&self) -> (usize, usize) {
        (self.anchor.min(self.cursor), self.anchor.max(self.cursor))
    }

    pub(crate) fn has_selection(&self) -> bool {
        self.anchor != self.cursor
    }

    pub(crate) fn select_all(&mut self) {
        self.anchor = 0;
        self.cursor = self.text.len();
    }

    pub(crate) fn delete_selection(&mut self) -> bool {
        let (s0, s1) = self.sel_range();
        if s0 < s1 {
            self.text.drain(s0..s1);
            self.cursor = s0;
            self.anchor = s0;
            true
        } else {
            false
        }
    }

    pub(crate) fn insert_str(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        let (s0, s1) = self.sel_range();
        let avail = self.max_len.saturating_sub(self.text.len() - (s1 - s0));
        if avail == 0 {
            return;
        }
        self.delete_selection();
        for ch in s.chars().take(avail) {
            if ch.is_ascii() {
                self.text.insert(self.cursor, ch);
                self.cursor += 1;
            }
        }
        self.anchor = self.cursor;
    }

    fn char_index_at(&self, mouse_x: f32, field_x: i32, scale: f32) -> usize {
        let tx = (field_x + crate::ui::px(6, scale)) as f32;
        let rel = mouse_x - tx;
        if rel <= 0.0 {
            return 0;
        }
        let mut best_i = 0usize;
        let mut best_d = rel.abs();
        for i in 1..=self.text.len() {
            let x = Canvas::measure_text(&self.text[..i], scale) as f32;
            let d = (rel - x).abs();
            if d <= best_d {
                best_d = d;
                best_i = i;
            }
        }
        best_i
    }

    pub(crate) fn mouse_down(&mut self, mouse_x: f32, field_x: i32, scale: f32, just_opened: bool) {
        let now = Instant::now();
        let is_double = !just_opened
            && self.last_click.is_some_and(|(t, px)| {
                now.duration_since(t) <= Duration::from_millis(400)
                    && (mouse_x - px).abs() <= 6.0 * scale
            });
        if is_double {
            self.select_all();
            self.dragging = false;
            self.select_all_on_up = false;
            self.last_click = None;
            return;
        }
        let idx = self.char_index_at(mouse_x, field_x, scale);
        self.anchor = idx;
        self.cursor = idx;
        self.dragging = true;
        self.select_all_on_up = just_opened;
        self.last_click = Some((now, mouse_x));
    }

    pub(crate) fn mouse_move(&mut self, mouse_x: f32, field_x: i32, scale: f32) -> bool {
        if !self.dragging {
            return false;
        }
        let idx = self.char_index_at(mouse_x, field_x, scale);
        if idx != self.cursor {
            self.cursor = idx;
            if idx != self.anchor {
                self.select_all_on_up = false;
            }
            true
        } else {
            false
        }
    }

    pub(crate) fn mouse_up(&mut self) {
        if self.dragging {
            self.dragging = false;
            if self.select_all_on_up && self.cursor == self.anchor {
                self.select_all();
            }
            self.select_all_on_up = false;
        }
    }

    pub(crate) fn handle_key(&mut self, key: &Key, mods: ModifiersState) -> bool {
        self.last_click = None;
        let shift = mods.shift_key();
        match key.as_ref() {
            Key::Named(NamedKey::ArrowLeft) => {
                if shift {
                    self.cursor = self.cursor.saturating_sub(1);
                } else if self.has_selection() {
                    let s = self.sel_range().0;
                    self.cursor = s;
                    self.anchor = s;
                } else {
                    self.cursor = self.cursor.saturating_sub(1);
                    self.anchor = self.cursor;
                }
                true
            }
            Key::Named(NamedKey::ArrowRight) => {
                if shift {
                    self.cursor = (self.cursor + 1).min(self.text.len());
                } else if self.has_selection() {
                    let e = self.sel_range().1;
                    self.cursor = e;
                    self.anchor = e;
                } else {
                    self.cursor = (self.cursor + 1).min(self.text.len());
                    self.anchor = self.cursor;
                }
                true
            }
            Key::Named(NamedKey::Home) => {
                self.cursor = 0;
                if !shift {
                    self.anchor = 0;
                }
                true
            }
            Key::Named(NamedKey::End) => {
                self.cursor = self.text.len();
                if !shift {
                    self.anchor = self.cursor;
                }
                true
            }
            Key::Character("\u{0001}") => {
                self.select_all();
                true
            }
            Key::Character("a" | "A") if mods.control_key() => {
                self.select_all();
                true
            }
            Key::Named(NamedKey::Backspace) => {
                if !self.delete_selection() && self.cursor > 0 {
                    self.text.remove(self.cursor - 1);
                    self.cursor -= 1;
                    self.anchor = self.cursor;
                }
                true
            }
            Key::Named(NamedKey::Delete) => {
                if !self.delete_selection() && self.cursor < self.text.len() {
                    self.text.remove(self.cursor);
                    self.anchor = self.cursor;
                }
                true
            }
            Key::Character(s) if s.len() == 1 => {
                let ch = s.as_bytes()[0];
                if ch.is_ascii_digit() || (self.allow_dot && ch == b'.') {
                    let (s0, s1) = self.sel_range();
                    if ch == b'.' && (self.text[..s0].contains('.') || self.text[s1..].contains('.')) {
                        return true;
                    }
                    let new_len = self.text.len() - (s1 - s0) + 1;
                    if new_len <= self.max_len {
                        self.delete_selection();
                        self.text.insert(self.cursor, ch as char);
                        self.cursor += 1;
                        self.anchor = self.cursor;
                    }
                    true
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    pub(crate) fn paint(&self, canvas: &mut Canvas, r: (i32, i32, i32, i32), scale: f32) {
        let p = |v: i32| crate::ui::px(v, scale);
        canvas.rect(r.0, r.1, r.2, r.3, 0xffffff, 0x2563eb, 1.0);
        let tx = r.0 + p(6);
        let ty = r.1 + (r.3 - p(8)) / 2;
        let (s0, s1) = self.sel_range();
        if s0 < s1 {
            let x0 = Canvas::measure_text(&self.text[..s0], scale);
            let x1 = Canvas::measure_text(&self.text[..s1], scale);
            let sx = tx + x0;
            let sw = (x1 - x0).max(p(2));
            let sy = (r.1 + p(2)).min(r.1 + r.3 - 2);
            let sh = (r.3 - p(4)).max(2);
            canvas.rect(sx, sy, sw, sh, 0x2563eb, 0x2563eb, 1.0);
            canvas.text(tx, ty, &self.text[..s0], 0x0f172a, scale);
            canvas.text(sx, ty, &self.text[s0..s1], 0xffffff, scale);
            canvas.text(sx + sw, ty, &self.text[s1..], 0x0f172a, scale);
        } else {
            canvas.text(tx, ty, &self.text, 0x0f172a, scale);
            let cw = Canvas::measure_text(&self.text[..self.cursor], scale);
            let cx = (tx + cw).clamp(r.0 + 2, r.0 + r.2 - 3);
            let cy = (r.1 + p(2)).min(r.1 + r.3 - 2);
            let ch = (r.3 - p(4)).max(2);
            canvas.rect(cx, cy, p(1).max(1), ch, 0x0f172a, 0x0f172a, 1.0);
        }
    }
}
