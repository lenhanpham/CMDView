//! Hộp thoại chọn độ phân giải DPI để xuất ảnh PNG.

use crate::app::{cell_corners, App, Style};
use crate::chem::{dot, element, len};
use crate::io::formats;
use crate::ui::{px, rect, ExportBoxLayout, TextInput};
use winit::keyboard::{Key, NamedKey};

impl App {
    /// Tính vùng bao khít các đối tượng đang hiển thị (nguyên tử, vector, ô mạng) theo pixel logic 96 DPI:
    /// trả về `(cx_rel, cy_rel, base_w, base_h, k_screen)`.
    pub(crate) fn export_bounds(&self) -> (f32, f32, i32, i32, f32) {
        let (lw, lh) = (self.view.last_size.0.max(300) as f32, self.view.last_size.1.max(200) as f32);
        let k = lw.min(lh) / 2.0 / self.view.size * self.view.zoom;
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
        let mut include = |x: f32, y: f32, r: f32| {
            min_x = min_x.min(x - r);
            max_x = max_x.max(x + r);
            min_y = min_y.min(y - r);
            max_y = max_y.max(y + r);
        };

        let scale = self.scale();
        for i in 0..self.mol.atoms.len() {
            if !self.visible(i) {
                continue;
            }
            let a = &self.mol.atoms[i];
            let v = self.view.rot.map(|row| dot(row, a.p));
            let (_, cov, vdw) = element(&a.s);
            let r = match self.view.style {
                Style::BallAndStick => k * cov * 0.4,
                Style::Sphere => k * vdw,
                Style::Stick => (k * 0.08).max(0.5),
            };
            let (px, py) = (v[0] * k, -v[1] * k);
            include(px, py, r + 2.0);
            if (self.view.symbols || self.view.numbers) && a.s != "H" {
                let sym = if self.view.symbols { a.s.as_str() } else { "" };
                let num = if self.view.numbers { (i + 1).to_string() } else { String::new() };
                let lbl_chars = sym.chars().count() + num.chars().count();
                let hw = (lbl_chars as f32 * 8.0 - 1.0).max(0.0) * scale * 0.5 + 2.0;
                let hh = 7.0 * scale * 0.5 + 2.0;
                include(px - hw, py - hh, 0.0);
                include(px + hw, py + hh, 0.0);
            }
        }

        if self.vib.vectors {
            if let (Some(vib), Some(idx)) = (&self.vib.vibrations, self.vib.mode) {
                if let Some(mode) = vib.modes.get(idx) {
                    let arrow_len = (0.55 + self.vib.amp * 1.4) * k;
                    for (i, d) in mode.disp.iter().enumerate() {
                        if i >= self.mol.atoms.len() || !self.visible(i) || len(*d) < 0.08 {
                            continue;
                        }
                        let vp = self.view.rot.map(|row| dot(row, self.mol.atoms[i].p));
                        let rv = self.view.rot.map(|row| dot(row, *d));
                        include(
                            (vp[0] + rv[0] * (0.55 + self.vib.amp * 1.4)) * k,
                            -(vp[1] + rv[1] * (0.55 + self.vib.amp * 1.4)) * k,
                            (k * 0.12).max(4.0) + arrow_len * 0.0,
                        );
                    }
                }
            }
        }

        if self.view.show_cell {
            if let Some(vecs) = self.mol.cell.and_then(formats::cell_vectors) {
                for c in cell_corners(vecs, self.mol.origin) {
                    let v = self.view.rot.map(|row| dot(row, c));
                    include(v[0] * k, -v[1] * k, 3.0);
                }
            }
        }

        if !self.surfaces_hidden_by_motion() {
            for surf in &self.fields.surfaces {
                if !surf.visible {
                    continue;
                }
                for mesh in &surf.meshes {
                    for p in &mesh.pos {
                        let v = self.view.rot.map(|row| dot(row, *p));
                        include(v[0] * k, -v[1] * k, 2.0);
                    }
                }
            }
        }

        if !min_x.is_finite() {
            return (0.0, 0.0, lw as i32, lh as i32, k);
        }
        let pad = 12.0;
        min_x -= pad;
        max_x += pad;
        min_y -= pad;
        max_y += pad;
        let min_dim = if self.view.axes { 130.0 } else { 64.0 };
        let base_w = (max_x - min_x).ceil().max(min_dim) as i32;
        let base_h = (max_y - min_y).ceil().max(min_dim) as i32;
        ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5, base_w, base_h, k)
    }

    pub(crate) fn export_dims(&self, dpi: u32) -> (i32, i32, f32) {
        let (_, _, base_w, base_h, _) = self.export_bounds();
        let dpi = dpi.clamp(36, 2400);
        let mut ratio = dpi as f32 / 96.0;
        let long = base_w.max(base_h) as f32;
        if long * ratio > 10_000.0 {
            ratio = 10_000.0 / long;
        }
        let out_w = (base_w as f32 * ratio).round().max(64.0) as i32;
        let out_h = (base_h as f32 * ratio).round().max(64.0) as i32;
        (out_w, out_h, ratio)
    }

    pub(crate) fn parsed_prompt_dpi(&self) -> u32 {
        self.dialogs.export_prompt
            .as_ref()
            .and_then(|inp| inp.text.trim().parse::<u32>().ok())
            .filter(|&d| d > 0)
            .unwrap_or(300)
            .clamp(36, 2400)
    }

    pub(crate) fn export_box(&self) -> ExportBoxLayout {
        let scale = self.scale();
        let box_w = px(340, scale);
        let box_h = px(114, scale);
        let bx = (self.view.last_size.0 - box_w) / 2;
        let by = (self.view.last_size.1 - box_h) / 2;
        let btn_w = px(88, scale);
        let btn_h = px(24, scale);
        let btn_y = by + box_h - btn_h - px(12, scale);
        let field_r = (bx + px(158, scale), by + px(29, scale), px(96, scale), px(20, scale));
        let ok_r = (bx + box_w - btn_w * 2 - px(22, scale), btn_y, btn_w, btn_h);
        let cancel_r = (bx + box_w - btn_w - px(12, scale), btn_y, btn_w, btn_h);
        ExportBoxLayout { box_r: (bx, by, box_w, box_h), field_r, ok_r, cancel_r }
    }

    pub(crate) fn open_export_prompt(&mut self) {
        if self.mol.atoms.is_empty() {
            self.message = "No structure loaded to export".into();
            return;
        }
        self.view.show_info = false;
        self.dialogs.traj_prompt = None;
        self.dialogs.export_prompt = Some(TextInput::new_selected(self.dialogs.export_dpi.to_string(), false, 4));
    }

    pub(crate) fn confirm_export_prompt(&mut self) {
        let dpi = self.parsed_prompt_dpi();
        self.dialogs.export_dpi = dpi;
        self.dialogs.export_prompt = None;
        self.export_image(dpi);
    }

    pub(crate) fn handle_export_prompt_key(&mut self, key: &Key) -> bool {
        let Some(input) = self.dialogs.export_prompt.as_mut() else { return false };
        match key.as_ref() {
            Key::Named(NamedKey::Enter) => self.confirm_export_prompt(),
            Key::Named(NamedKey::Escape) => {
                self.dialogs.export_prompt = None;
            }
            _ => {
                input.handle_key(key, self.input.mods);
            }
        }
        true
    }

    pub(crate) fn export_mouse_down(&mut self) -> bool {
        if self.dialogs.export_prompt.is_none() { return false; }
        let scale = self.scale();
        let lay = self.export_box();
        if rect::contains(lay.field_r, self.input.mouse) {
            if let Some(inp) = self.dialogs.export_prompt.as_mut() {
                inp.mouse_down(self.input.mouse.0, lay.field_r.0, scale, false);
            }
            return true;
        }
        false
    }

    pub(crate) fn export_mouse_move(&mut self) -> bool {
        let scale = self.scale();
        let lay = self.export_box();
        if let Some(inp) = self.dialogs.export_prompt.as_mut() {
            if inp.dragging {
                return inp.mouse_move(self.input.mouse.0, lay.field_r.0, scale);
            }
        }
        false
    }

    pub(crate) fn export_mouse_up(&mut self) -> bool {
        if let Some(inp) = self.dialogs.export_prompt.as_mut() {
            if inp.dragging {
                inp.mouse_up();
                return true;
            }
        }
        false
    }

}
