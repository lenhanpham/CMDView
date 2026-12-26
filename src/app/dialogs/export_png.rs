//! Hộp thoại chọn độ phân giải DPI để xuất ảnh PNG.

use crate::app::{cell_corners, App, Style};
use crate::chem::{dot, element, len};
use crate::io::formats;
use crate::render::raytrace::{PubRenderMode, PubSizePreset};
use crate::ui::{layout::Rect, px, rect, ExportBoxLayout, TextInput};
use winit::keyboard::{Key, NamedKey};

pub(crate) const EXPORT_SAMPLE_CHOICES: [u32; 4] = [16, 64, 128, 256];

impl App {
    /// Tính vùng bao khít các đối tượng đang hiển thị (nguyên tử, vector, ô mạng) theo pixel logic 96 DPI:
    /// trả về `(cx_rel, cy_rel, base_w, base_h, k_screen)`.
    pub(crate) fn export_bounds(&self) -> (f32, f32, i32, i32, f32) {
        let (lw, lh) = (self.view.last_size.0.max(300) as f32, self.view.last_size.1.max(200) as f32);
        let k = lw.min(lh) / 2.0 / self.view.size * self.view.zoom;
        let cam_dist_opt = match self.view.projection {
            crate::render::camera::Projection::Orthographic => None,
            crate::render::camera::Projection::Perspective { fov_y_deg } => {
                let half_fov = (fov_y_deg.clamp(5.0, 120.0) * 0.5).to_radians();
                let tan_h = half_fov.tan().max(1e-4);
                Some((self.view.size / self.view.zoom.max(1e-4)) / tan_h)
            }
        };
        let k_at = |vz: f32| -> f32 {
            if let Some(cd) = cam_dist_opt {
                k * (cd / (cd - vz).max(0.5))
            } else {
                k
            }
        };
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
            let ke = k_at(v[2]);
            let (_, cov, vdw) = element(&a.s);
            let r = match self.view.style {
                Style::BallAndStick => ke * cov * 0.4,
                Style::Sphere => ke * vdw,
                Style::Stick => (ke * 0.08).max(0.5),
            };
            let (px, py) = (v[0] * ke, -v[1] * ke);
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
                    let s_amp = 0.55 + self.vib.amp * 1.4;
                    for (i, d) in mode.disp.iter().enumerate() {
                        if i >= self.mol.atoms.len() || !self.visible(i) || len(*d) < 0.08 {
                            continue;
                        }
                        let vp = self.view.rot.map(|row| dot(row, self.mol.atoms[i].p));
                        let rv = self.view.rot.map(|row| dot(row, *d));
                        let vt = [vp[0] + rv[0] * s_amp, vp[1] + rv[1] * s_amp, vp[2] + rv[2] * s_amp];
                        let ke = k_at(vt[2]);
                        include(vt[0] * ke, -vt[1] * ke, (ke * 0.12).max(4.0));
                    }
                }
            }
        }

        if self.view.show_cell {
            if let Some(vecs) = self.mol.cell.and_then(formats::cell_vectors) {
                for c in cell_corners(vecs, self.mol.origin) {
                    let v = self.view.rot.map(|row| dot(row, c));
                    let ke = k_at(v[2]);
                    include(v[0] * ke, -v[1] * ke, 3.0);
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
                        let ke = k_at(v[2]);
                        include(v[0] * ke, -v[1] * ke, 2.0);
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

    /// Compute output `(w, h, ratio, (k_out, pan_x, pan_y))` for the selected size preset & DPI.
    pub(crate) fn export_dims_for_preset(&self, dpi: u32, preset: PubSizePreset) -> (i32, i32, f32, (f32, f32, f32)) {
        let (cx_rel, cy_rel, base_w, base_h, k_screen) = self.export_bounds();
        match preset {
            PubSizePreset::AutoDpi => {
                let (w, h, ratio) = self.export_dims(dpi);
                (w, h, ratio, (k_screen * ratio, -cx_rel * ratio, -cy_rel * ratio))
            }
            PubSizePreset::SingleCol | PubSizePreset::OneHalfCol | PubSizePreset::DoubleCol => {
                let target_w = match preset {
                    PubSizePreset::SingleCol => 1050.0,
                    PubSizePreset::OneHalfCol => 1650.0,
                    _ => 2100.0,
                };
                let ratio = (target_w / base_w.max(1) as f32).clamp(0.25, 40.0);
                let out_w = target_w.round() as i32;
                let out_h = (base_h as f32 * ratio).round().clamp(64.0, 10_000.0) as i32;
                (out_w, out_h, ratio, (k_screen * ratio, -cx_rel * ratio, -cy_rel * ratio))
            }
            PubSizePreset::Slide16x9 => {
                let (out_w, out_h) = (3840i32, 2160i32);
                let rw = (out_w as f32 * 0.90) / base_w.max(1) as f32;
                let rh = (out_h as f32 * 0.90) / base_h.max(1) as f32;
                let ratio = rw.min(rh).clamp(0.25, 40.0);
                (out_w, out_h, ratio, (k_screen * ratio, -cx_rel * ratio, -cy_rel * ratio))
            }
        }
    }

    pub(crate) fn export_box(&self) -> ExportBoxLayout {
        let scale = self.scale();
        let box_w = px(440, scale);
        let box_h = px(276, scale);
        let bx = (self.view.last_size.0 - box_w) / 2;
        let by = (self.view.last_size.1 - box_h) / 2;
        let pad = px(14, scale);
        let gap = px(6, scale);
        let bh = px(22, scale);
        let avail_w = box_w - pad * 2;

        // Row 1: Render Mode (3 buttons)
        let y_mode = by + px(48, scale);
        let mw = (avail_w - gap * 2) / 3;
        let mode_r = [
            (bx + pad, y_mode, mw, bh),
            (bx + pad + mw + gap, y_mode, mw, bh),
            (bx + pad + 2 * (mw + gap), y_mode, mw, bh),
        ];

        // Row 2: Size Preset (5 buttons)
        let y_size = by + px(92, scale);
        let sw = (avail_w - gap * 4) / 5;
        let size_r = [
            (bx + pad, y_size, sw, bh),
            (bx + pad + sw + gap, y_size, sw, bh),
            (bx + pad + 2 * (sw + gap), y_size, sw, bh),
            (bx + pad + 3 * (sw + gap), y_size, sw, bh),
            (bx + pad + 4 * (sw + gap), y_size, sw, bh),
        ];

        // Row 3: DPI input + Samples (4 buttons)
        let y_dpi = by + px(136, scale);
        let field_r = (bx + pad + px(54, scale), y_dpi, px(76, scale), bh);
        let samp_x0 = bx + pad + px(194, scale);
        let samp_avail = (bx + box_w - pad) - samp_x0;
        let sbw = (samp_avail - gap * 3) / 4;
        let samples_r = [
            (samp_x0, y_dpi, sbw, bh),
            (samp_x0 + sbw + gap, y_dpi, sbw, bh),
            (samp_x0 + 2 * (sbw + gap), y_dpi, sbw, bh),
            (samp_x0 + 3 * (sbw + gap), y_dpi, sbw, bh),
        ];

        // Row 4: Transparent BG + 16-bit PNG toggles
        let y_opts = by + px(176, scale);
        let ow = (avail_w - gap) / 2;
        let transparent_r = (bx + pad, y_opts, ow, bh);
        let bit16_r = (bx + pad + ow + gap, y_opts, ow, bh);

        // Footer: Export & Cancel
        let btn_w = px(92, scale);
        let btn_h = px(24, scale);
        let btn_y = by + box_h - btn_h - px(12, scale);
        let ok_r = (bx + box_w - btn_w * 2 - px(20, scale), btn_y, btn_w, btn_h);
        let cancel_r = (bx + box_w - btn_w - pad, btn_y, btn_w, btn_h);

        ExportBoxLayout {
            box_r: (bx, by, box_w, box_h),
            field_r,
            mode_r,
            size_r,
            samples_r,
            transparent_r,
            bit16_r,
            ok_r,
            cancel_r,
        }
    }

    /// Floating bottom-center progress bar card & cancel rect during async publication export.
    pub(crate) fn export_progress_card(&self) -> (Rect, Rect) {
        let scale = self.scale();
        let cw = px(360, scale);
        let ch = px(48, scale);
        let cx = (self.view.last_size.0 - cw) / 2;
        let cy = self.view.last_size.1 - ch - px(16, scale);
        let cancel_w = px(68, scale);
        let cancel_h = px(22, scale);
        let cancel_r = (cx + cw - cancel_w - px(10, scale), cy + (ch - cancel_h) / 2, cancel_w, cancel_h);
        ((cx, cy, cw, ch), cancel_r)
    }

    pub(crate) fn export_click_options(&mut self) -> bool {
        if self.dialogs.export_prompt.is_none() {
            return false;
        }
        let lay = self.export_box();
        let pt = self.input.mouse;
        for (i, &r) in lay.mode_r.iter().enumerate() {
            if rect::contains(r, pt) {
                self.dialogs.export_mode = PubRenderMode::ALL[i];
                return true;
            }
        }
        for (i, &r) in lay.size_r.iter().enumerate() {
            if rect::contains(r, pt) {
                self.dialogs.export_size_preset = PubSizePreset::ALL[i];
                return true;
            }
        }
        if self.dialogs.export_mode != PubRenderMode::FastRaster {
            for (i, &r) in lay.samples_r.iter().enumerate() {
                if rect::contains(r, pt) {
                    self.dialogs.export_samples = EXPORT_SAMPLE_CHOICES[i];
                    return true;
                }
            }
        }
        if rect::contains(lay.transparent_r, pt) {
            self.dialogs.export_transparent = !self.dialogs.export_transparent;
            return true;
        }
        if rect::contains(lay.bit16_r, pt) {
            self.dialogs.export_bit16 = !self.dialogs.export_bit16;
            return true;
        }
        false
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
