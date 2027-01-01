//! Cửa sổ tần số dao động, hoạt ảnh mode chuẩn, vector dịch chuyển 3D và hệ số hiệu chỉnh Scale.

use super::{App, SubWindow};
use crate::chem::{sub, Atom};
use crate::io::trajectory::Program;
use crate::io::vibrations::{SpectrumKind, Vibrations};
use crate::render::Canvas;
use crate::ui::{
    px, rect,
    widgets::{ToolbarButton, TooltipSpec},
    ScrollbarGeometry, TextInput, VerticalScrollbar, VibLayout,
};
use std::time::Instant;
use winit::keyboard::{Key, NamedKey};

impl App {
    pub(crate) fn ensure_vibrations_loaded(&mut self) -> bool {
        if self.vib.vibrations.is_some() {
            return true;
        }
        let primary = self
            .mol
            .analysis_path
            .as_deref()
            .or(self.mol.source_path.as_deref());
        let loaded = primary.and_then(Vibrations::from_file).or_else(|| {
            self.props_win
                .attached_wf_path
                .as_deref()
                .filter(|ap| Some(*ap) != primary)
                .and_then(Vibrations::from_file)
        });
        if let Some(vib) = loaded {
            self.vib.vibrations = Some(vib);
            self.vib_win.scroll = 0;
            true
        } else {
            false
        }
    }

    pub(crate) fn toggle_vibrations(&mut self) {
        if self.vib.vibrations.is_none() {
            if !self.ensure_vibrations_loaded() {
                self.message = "No vibrational frequency data found in this file".into();
                return;
            }
            self.vib_win.want = true;
            return;
        }
        self.vib_win.want = !self.vib_win.want;
        if !self.vib_win.want {
            self.stop_vibration_and_restore();
            self.spectra.want = false;
        }
    }

    pub(crate) fn restore_vib_equilibrium(&mut self) {
        if let Some(vib) = &self.vib.vibrations {
            self.mol.atoms = vib.base_atoms.iter().map(|a| Atom { s: a.s.clone(), p: sub(a.p, self.mol.origin) }).collect();
            self.mol.elem_cache_dirty = true;
            self.bump_geometry_rev();
            self.input.pick.retain(|&i| i < self.mol.atoms.len());
            self.rebuild_pairs();
            self.perceive();
        }
    }

    pub(crate) fn stop_vibration_and_restore(&mut self) {
        let was_active = self.vib.mode.is_some() || self.vib.playing;
        self.vib.playing = false;
        self.vib.mode = None;
        self.vib.phase = 0.0;
        self.vib.last_tick = None;
        self.vib.amp_input = None;
        self.vib.scale_input = None;
        if was_active {
            self.restore_vib_equilibrium();
        }
    }

    pub(crate) fn update_vib_message(&mut self) {
        let (Some(vib), Some(idx)) = (&self.vib.vibrations, self.vib.mode) else { return };
        let Some(m) = vib.modes.get(idx) else { return };
        let scaled = m.freq_cm1 * self.vib.scale_factor;
        let ir = m.ir_intensity.map(|v| format!(" | IR: {v:.1} km/mol")).unwrap_or_default();
        let raman = m.raman_activity.map(|v| format!(" | Raman: {v:.1} A^4/amu")).unwrap_or_default();
        let imag = if scaled < 0.0 { " [imag]" } else { "" };
        let sf = if (self.vib.scale_factor - 1.0).abs() > 1e-4 {
            format!(" [x{:.4}]", self.vib.scale_factor)
        } else {
            String::new()
        };
        self.message = format!("Mode #{}: {:.2} cm-1 ({}){}{}{}{}", m.index, scaled, m.symmetry, imag, sf, ir, raman);
    }

    pub(crate) fn commit_vib_amp(&mut self) {
        if let Some(inp) = self.vib.amp_input.take() {
            if let Ok(val) = inp.text.trim().parse::<f32>() {
                if val.is_finite() && val > 0.0 {
                    self.vib.amp = val.clamp(0.05, 2.50);
                    self.apply_vib_frame();
                }
            }
        }
    }

    pub(crate) fn handle_vib_amp_key(&mut self, key: &Key) -> bool {
        let Some(input) = self.vib.amp_input.as_mut() else { return false };
        match key.as_ref() {
            Key::Named(NamedKey::Enter) => self.commit_vib_amp(),
            Key::Named(NamedKey::Escape) => {
                self.vib.amp_input = None;
            }
            _ => {
                input.handle_key(key, self.input.mods);
            }
        }
        true
    }

    pub(crate) fn commit_vib_scale(&mut self) {
        if let Some(inp) = self.vib.scale_input.take() {
            if let Ok(val) = inp.text.trim().parse::<f32>() {
                if val.is_finite() && val > 0.0 {
                    self.vib.scale_factor = val.clamp(0.10, 5.00);
                }
            }
        }
        self.update_vib_message();
    }

    pub(crate) fn handle_vib_scale_key(&mut self, key: &Key) -> bool {
        let Some(input) = self.vib.scale_input.as_mut() else { return false };
        match key.as_ref() {
            Key::Named(NamedKey::Enter) => self.commit_vib_scale(),
            Key::Named(NamedKey::Escape) => {
                self.vib.scale_input = None;
            }
            _ => {
                input.handle_key(key, self.input.mods);
            }
        }
        true
    }

    pub(crate) fn select_vib_mode(&mut self, idx: usize) {
        let Some(vib) = &self.vib.vibrations else { return };
        if idx >= vib.modes.len() { return; }
        let mode_changed = self.vib.mode != Some(idx);
        self.traj.playing = false;
        self.vib.mode = Some(idx);
        self.vib.playing = true;
        self.vib.phase = 0.0;
        self.vib.last_tick = Some(Instant::now());

        self.update_vib_message();

        // Cuộn bảng để dòng đang chọn luôn nằm trong vùng nhìn thấy
        let visible = self.vib_visible_rows();
        if visible > 0 {
            if idx < self.vib_win.scroll {
                self.vib_win.scroll = idx;
            } else if idx >= self.vib_win.scroll + visible {
                self.vib_win.scroll = idx + 1 - visible;
            }
        }
        let need_restore = mode_changed || self.mol.atoms.len() != self.vib.vibrations.as_ref().map_or(0, |v| v.base_atoms.len());
        if need_restore {
            self.restore_vib_equilibrium();
        }
        self.apply_vib_frame();
    }

    pub(crate) fn toggle_vib_play(&mut self) {
        if self.vib.mode.is_none() {
            self.select_vib_mode(0);
        } else {
            self.vib.playing = !self.vib.playing;
            self.vib.last_tick = self.vib.playing.then(Instant::now);
        }
    }

    pub(crate) fn apply_vib_frame(&mut self) {
        let (Some(vib), Some(idx)) = (&self.vib.vibrations, self.vib.mode) else { return };
        let Some(mode) = vib.modes.get(idx) else { return };
        if self.mol.atoms.len() != vib.base_atoms.len() || mode.disp.len() != vib.base_atoms.len() {
            return;
        }
        let s = self.vib.phase.sin() * self.vib.amp;
        for i in 0..vib.base_atoms.len() {
            let b = sub(vib.base_atoms[i].p, self.mol.origin);
            let d = mode.disp[i];
            self.mol.atoms[i].p = [b[0] + s * d[0], b[1] + s * d[1], b[2] + s * d[2]];
        }
        self.bump_geometry_rev();
    }

    pub(crate) fn vib_scale(&self) -> f32 {
        self.vib_win.win.scale()
    }

    pub(crate) fn vib_visible_rows(&self) -> usize {
        let scale = self.vib_scale();
        let table_top = px(74, scale);
        let row_h = px(20, scale).max(1);
        ((self.vib_win.win.size.1 - table_top).max(0) / row_h) as usize
    }

    pub(crate) fn vib_layout(&self, _w: i32, _h: i32, scale: f32) -> VibLayout {
        let by = px(26, scale);
        let bh = px(22, scale);
        let gap = px(6, scale);
        let play_r = (px(10, scale), by, px(54, scale), bh);
        let minus_r = (play_r.0 + play_r.2 + gap, by, px(22, scale), bh);
        let amp_w = px(48, scale);
        let amp_r = (minus_r.0 + minus_r.2 + px(2, scale), by, amp_w, bh);
        let plus_r = (amp_r.0 + amp_r.2 + px(2, scale), by, px(22, scale), bh);
        let vec_r = (plus_r.0 + plus_r.2 + gap * 2, by, px(44, scale), bh);
        let spectra_r = (vec_r.0 + vec_r.2 + gap, by, px(54, scale), bh);
        let csv_r = (spectra_r.0 + spectra_r.2 + gap, by, px(42, scale), bh);
        let coords_r = (csv_r.0 + csv_r.2 + gap, by, px(54, scale), bh);
        let scale_lbl_x = coords_r.0 + coords_r.2 + px(8, scale);
        let scale_r = (scale_lbl_x + px(44, scale), by, px(76, scale), bh);
        VibLayout {
            play_r,
            minus_r,
            amp_r,
            plus_r,
            vec_r,
            spectra_r,
            csv_r,
            coords_r,
            scale_lbl_x,
            scale_r,
            table_top: px(74, scale),
            row_h: px(20, scale),
        }
    }

    pub(crate) fn paint_vib(&self, canvas: &mut Canvas, scale: f32) {
        let (w, h) = (canvas.w, canvas.h);
        let lay = self.vib_layout(w, h, scale);
        canvas.rect(0, 0, w, px(54, scale), 0xf8fafc, 0xcbd5e1, 1.0);

        let Some(vib) = &self.vib.vibrations else {
            canvas.text(px(12, scale), px(16, scale), "No vibrational data", 0x475569, scale);
            return;
        };
        let prog = match vib.program {
            Program::Gaussian => "Gaussian",
            Program::Orca => "ORCA",
            Program::Molden => "Molden",
            Program::Vasp => "VASP",
            _ => "",
        };
        let imag = vib.imaginary_count();
        let header = if imag > 0 {
            format!("{prog} Vibrations ({} modes, {imag} imag)", vib.modes.len())
        } else {
            format!("{prog} Vibrations ({} modes)", vib.modes.len())
        };
        canvas.text(px(10, scale), px(8, scale), &header, 0x0f172a, scale);

        let toolbar_btns = self.vib_toolbar_buttons(&lay);
        self.vib_win.win.paint_toolbar(canvas, &toolbar_btns, scale);
        if let Some(inp) = &self.vib.amp_input {
            inp.paint(canvas, lay.amp_r, scale);
        } else {
            canvas.rect(lay.amp_r.0, lay.amp_r.1, lay.amp_r.2, lay.amp_r.3, 0xffffff, 0x94a3b8, 1.0);
            let amp_txt = format!("{:.2}", self.vib.amp);
            canvas.text(lay.amp_r.0 + px(6, scale), lay.amp_r.1 + (lay.amp_r.3 - px(8, scale)) / 2, &amp_txt, 0x0f172a, scale);
        }

        // Ô nhập hệ số hiệu chỉnh tần số (Scale factor, mặc định 1.0000)
        canvas.text(lay.scale_lbl_x, lay.scale_r.1 + (lay.scale_r.3 - px(8, scale)) / 2, "Scale:", 0x334155, scale);
        if let Some(inp) = &self.vib.scale_input {
            inp.paint(canvas, lay.scale_r, scale);
        } else {
            canvas.rect(lay.scale_r.0, lay.scale_r.1, lay.scale_r.2, lay.scale_r.3, 0xffffff, 0x94a3b8, 1.0);
            let scale_txt = format!("{:.4}", self.vib.scale_factor);
            canvas.text(lay.scale_r.0 + px(6, scale), lay.scale_r.1 + (lay.scale_r.3 - px(8, scale)) / 2, &scale_txt, 0x0f172a, scale);
        }

        // Thanh tiêu đề cột bảng tần số (tự động thêm cột Raman khi tệp có dữ liệu Raman)
        let has_raman = vib.has_raman_activities();
        canvas.rect(0, px(54, scale), w, px(20, scale), 0xe2e8f0, 0xcbd5e1, 1.0);
        let (c_idx, c_freq, c_sym, c_ir, c_raman) = if has_raman {
            (px(10, scale), px(46, scale), px(152, scale), px(212, scale), px(326, scale))
        } else {
            (px(12, scale), px(64, scale), px(210, scale), px(300, scale), 0)
        };
        let hdr_y = px(60, scale);
        canvas.text(c_idx, hdr_y, "#", 0x1e293b, scale);
        canvas.text(c_freq, hdr_y, "Freq (cm-1)", 0x1e293b, scale);
        canvas.text(c_sym, hdr_y, "Sym", 0x1e293b, scale);
        canvas.text(c_ir, hdr_y, "IR (km/mol)", 0x1e293b, scale);
        if has_raman {
            canvas.text(c_raman, hdr_y, "Raman (A^4/amu)", 0x1e293b, scale);
        }

        let visible = ((h - lay.table_top).max(0) / lay.row_h.max(1)) as usize;
        let max_scroll = vib.modes.len().saturating_sub(visible);
        let scroll = self.vib_win.scroll.min(max_scroll);

        for slot in 0..visible {
            let idx = scroll + slot;
            if idx >= vib.modes.len() { break; }
            let m = &vib.modes[idx];
            let ry = lay.table_top + slot as i32 * lay.row_h;
            let selected = self.vib.mode == Some(idx);
            let hovered = self.vib_win.hover == Some(idx);
            let bg = if selected {
                0xdbeafe
            } else if hovered {
                0xe0f2fe
            } else if idx % 2 == 0 {
                0xffffff
            } else {
                0xf8fafc
            };
            canvas.rect(0, ry, w, lay.row_h, bg, 0xe2e8f0, 1.0);
            if selected {
                canvas.rect(0, ry, px(4, scale), lay.row_h, 0x2563eb, 0x2563eb, 1.0);
            }
            let ty = ry + (lay.row_h - px(8, scale)) / 2;
            let scaled_f = m.freq_cm1 * self.vib.scale_factor;
            let fg = if scaled_f < 0.0 { 0xdc2626 } else { 0x0f172a };
            canvas.text(c_idx, ty, &format!("{}", m.index), 0x475569, scale);
            let freq_s = if scaled_f < 0.0 {
                format!("{:8.2} i", scaled_f)
            } else {
                format!("{:8.2}", scaled_f)
            };
            canvas.text(c_freq, ty, &freq_s, fg, scale);
            canvas.text(c_sym, ty, &m.symmetry, 0x334155, scale);
            let ir_s = m.ir_intensity.map(|v| format!("{v:8.2}")).unwrap_or_else(|| "     -".into());
            canvas.text(c_ir, ty, &ir_s, 0x475569, scale);
            if has_raman {
                let raman_s = m.raman_activity.map(|v| format!("{v:8.2}")).unwrap_or_else(|| "     -".into());
                canvas.text(c_raman, ty, &raman_s, 0x475569, scale);
            }
        }

        // Reusable interactive vertical scrollbar when list exceeds visible rows
        if let Some(sb) = VerticalScrollbar::layout_edge(
            w,
            h,
            lay.table_top,
            scale,
            vib.modes.len(),
            visible,
            scroll,
        ) {
            VerticalScrollbar::paint(
                canvas,
                sb,
                self.vib_win.win.mouse,
                self.vib_win.scrollbar.dragging,
                scale,
            );
        }
        self.vib_win.win.paint_toolbar_tooltip(canvas, &toolbar_btns, scale);
    }

    fn build_vib_buttons<'a>(
        lay: &VibLayout,
        playing: bool,
        vectors: bool,
        spectra_open: bool,
    ) -> [ToolbarButton<'a>; 7] {
        [
            ToolbarButton {
                rect: lay.play_r,
                label: if playing { "Pause" } else { "Play" },
                active: playing,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Play / pause",
                    shortcut: "Space",
                    desc: "Animate or pause the selected normal mode.",
                },
            },
            ToolbarButton {
                rect: lay.minus_r,
                label: "-",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Decrease amplitude",
                    shortcut: "",
                    desc: "Reduce vibrational displacement amplitude.",
                },
            },
            ToolbarButton {
                rect: lay.plus_r,
                label: "+",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Increase amplitude",
                    shortcut: "",
                    desc: "Increase vibrational displacement amplitude.",
                },
            },
            ToolbarButton {
                rect: lay.vec_r,
                label: "Vec",
                active: vectors,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "3D vectors",
                    shortcut: "",
                    desc: "Show or hide 3D atomic displacement arrows.",
                },
            },
            ToolbarButton {
                rect: lay.spectra_r,
                label: "Spectra",
                active: spectra_open,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Spectra",
                    shortcut: "",
                    desc: "Open or close simulated IR / Raman spectra.",
                },
            },
            ToolbarButton {
                rect: lay.csv_r,
                label: "CSV",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Export CSV",
                    shortcut: "C",
                    desc: "Save frequencies and intensities to CSV.",
                },
            },
            ToolbarButton {
                rect: lay.coords_r,
                label: "Coords",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Save coordinates",
                    shortcut: "",
                    desc: "Export current displaced geometry to file.",
                },
            },
        ]
    }

    pub(crate) fn vib_toolbar_buttons(&self, lay: &VibLayout) -> [ToolbarButton<'_>; 7] {
        Self::build_vib_buttons(lay, self.vib.playing, self.vib.vectors, self.spectra.want)
    }

    pub(crate) fn trigger_vib_button(&mut self, idx: usize) -> bool {
        match idx {
            0 => {
                self.toggle_vib_play();
                true
            }
            1 => {
                self.vib.amp_input = None;
                self.vib.amp = (self.vib.amp - 0.10).clamp(0.05, 2.50);
                self.apply_vib_frame();
                true
            }
            2 => {
                self.vib.amp_input = None;
                self.vib.amp = (self.vib.amp + 0.10).clamp(0.05, 2.50);
                self.apply_vib_frame();
                true
            }
            3 => {
                self.vib.vectors = !self.vib.vectors;
                if self.vib.vectors && self.vib.mode.is_none() {
                    self.select_vib_mode(0);
                }
                true
            }
            4 => {
                self.spectra.want = !self.spectra.want;
                if self.spectra.want {
                    let default_kind = match &self.vib.vibrations {
                        Some(v) if !v.has_ir_intensities() && v.has_raman_activities() => SpectrumKind::Raman,
                        _ => SpectrumKind::Ir,
                    };
                    self.spectra.kind = default_kind;
                }
                true
            }
            5 => {
                self.export_vibrations_csv();
                true
            }
            6 => {
                self.export_vibrations_coordinates();
                self.vib_win.win
                    .set_title(&format!("CMDView — Vibrational Frequencies | {}", self.message));
                true
            }
            _ => false,
        }
    }

    pub(crate) fn vib_scrollbar(&self, w: i32, h: i32, scale: f32) -> Option<ScrollbarGeometry> {
        let total = self.vib.vibrations.as_ref()?.modes.len();
        let lay = self.vib_layout(w, h, scale);
        let visible = ((h - lay.table_top).max(0) / lay.row_h.max(1)) as usize;
        VerticalScrollbar::layout_edge(w, h, lay.table_top, scale, total, visible, self.vib_win.scroll)
    }

    pub(crate) fn vib_mouse_down(&mut self) -> bool {
        let (w, h) = self.vib_win.win.size;
        let scale = self.vib_scale();
        let lay = self.vib_layout(w, h, scale);
        if let Some(sb) = self.vib_scrollbar(w, h, scale) {
            if VerticalScrollbar::mouse_down(sb, self.vib_win.win.mouse, &mut self.vib_win.scrollbar, &mut self.vib_win.scroll) {
                return true;
            }
        }
        if rect::contains(lay.amp_r, self.vib_win.win.mouse) {
            if self.vib.scale_input.is_some() {
                self.commit_vib_scale();
            }
            let just_opened = self.vib.amp_input.is_none();
            let inp = self.vib.amp_input.get_or_insert_with(|| {
                TextInput::new_selected(format!("{:.2}", self.vib.amp), true, 6)
            });
            inp.mouse_down(self.vib_win.win.mouse.0, lay.amp_r.0, scale, just_opened);
            return true;
        }
        if rect::contains(lay.scale_r, self.vib_win.win.mouse) {
            if self.vib.amp_input.is_some() {
                self.commit_vib_amp();
            }
            let just_opened = self.vib.scale_input.is_none();
            let inp = self.vib.scale_input.get_or_insert_with(|| {
                TextInput::new_selected(format!("{:.4}", self.vib.scale_factor), true, 7)
            });
            inp.mouse_down(self.vib_win.win.mouse.0, lay.scale_r.0, scale, just_opened);
            return true;
        }
        false
    }

    pub(crate) fn vib_mouse_move(&mut self) -> bool {
        self.vib_mouse_move_at(Instant::now())
    }

    pub(crate) fn vib_mouse_move_at(&mut self, now: Instant) -> bool {
        let (w, h) = self.vib_win.win.size;
        let scale = self.vib_scale();
        let lay = self.vib_layout(w, h, scale);
        if self.vib_win.scrollbar.dragging {
            if let Some(sb) = self.vib_scrollbar(w, h, scale) {
                return VerticalScrollbar::mouse_move(
                    sb,
                    self.vib_win.win.mouse.1,
                    &self.vib_win.scrollbar,
                    &mut self.vib_win.scroll,
                );
            }
        }
        if let Some(inp) = self.vib.amp_input.as_mut() {
            if inp.dragging {
                return inp.mouse_move(self.vib_win.win.mouse.0, lay.amp_r.0, scale);
            }
        }
        if let Some(inp) = self.vib.scale_input.as_mut() {
            if inp.dragging {
                return inp.mouse_move(self.vib_win.win.mouse.0, lay.scale_r.0, scale);
            }
        }
        let btns = Self::build_vib_buttons(&lay, self.vib.playing, self.vib.vectors, self.spectra.want);
        let mut changed = self.vib_win.win.update_toolbar_hover_at(&btns, now);
        let over_sb = self.vib_scrollbar(w, h, scale).is_some_and(|sb| rect::contains(sb.track_r, self.vib_win.win.mouse));
        let hover = if !over_sb && self.vib_win.win.mouse.1 >= lay.table_top as f32 {
            let visible = ((h - lay.table_top).max(0) / lay.row_h.max(1)) as usize;
            let slot = ((self.vib_win.win.mouse.1 as i32 - lay.table_top) / lay.row_h.max(1)) as usize;
            self.vib.vibrations.as_ref().and_then(|v| {
                let scroll = self.vib_win.scroll.min(v.modes.len().saturating_sub(visible));
                let idx = scroll + slot;
                (slot < visible && idx < v.modes.len()).then_some(idx)
            })
        } else {
            None
        };
        if hover != self.vib_win.hover {
            self.vib_win.hover = hover;
            changed = true;
        }
        changed || over_sb
    }

    pub(crate) fn vib_mouse_up(&mut self) -> bool {
        if VerticalScrollbar::mouse_up(&mut self.vib_win.scrollbar) {
            return true;
        }
        if let Some(inp) = self.vib.amp_input.as_mut() {
            if inp.dragging {
                inp.mouse_up();
                return true;
            }
        }
        if let Some(inp) = self.vib.scale_input.as_mut() {
            if inp.dragging {
                inp.mouse_up();
                return true;
            }
        }
        self.click_vib()
    }

    pub(crate) fn click_vib(&mut self) -> bool {
        let scale = self.vib_scale();
        let lay = self.vib_layout(self.vib_win.win.size.0, self.vib_win.win.size.1, scale);
        let mouse = self.vib_win.win.mouse;
        if rect::contains(lay.amp_r, mouse) {
            if self.vib.scale_input.is_some() {
                self.commit_vib_scale();
            }
            if self.vib.amp_input.is_none() {
                self.vib.amp_input = Some(TextInput::new_selected(format!("{:.2}", self.vib.amp), true, 6));
            }
            return true;
        }
        if rect::contains(lay.scale_r, mouse) {
            if self.vib.amp_input.is_some() {
                self.commit_vib_amp();
            }
            if self.vib.scale_input.is_none() {
                self.vib.scale_input = Some(TextInput::new_selected(format!("{:.4}", self.vib.scale_factor), true, 7));
            }
            return true;
        }
        let mut changed = false;
        if self.vib.amp_input.is_some() {
            self.commit_vib_amp();
            changed = true;
        }
        if self.vib.scale_input.is_some() {
            self.commit_vib_scale();
            changed = true;
        }
        let btn_rects = [
            lay.play_r, lay.minus_r, lay.plus_r, lay.vec_r, lay.spectra_r, lay.csv_r, lay.coords_r,
        ];
        if let Some(idx) = btn_rects.iter().position(|&r| rect::contains(r, mouse)) {
            self.vib_win.win.btn_focus = None;
            return self.trigger_vib_button(idx);
        }
        if mouse.1 >= lay.table_top as f32 {
            let visible = ((self.vib_win.win.size.1 - lay.table_top).max(0) / lay.row_h.max(1)) as usize;
            let slot = ((mouse.1 as i32 - lay.table_top) / lay.row_h.max(1)) as usize;
            if let Some(n_modes) = self.vib.vibrations.as_ref().map(|v| v.modes.len()) {
                let max_scroll = n_modes.saturating_sub(visible);
                self.vib_win.scroll = self.vib_win.scroll.min(max_scroll);
                let idx = self.vib_win.scroll + slot;
                if slot < visible && idx < n_modes {
                    self.select_vib_mode(idx);
                    return true;
                }
            }
        }
        changed
    }

    pub(crate) fn draw_vib(&mut self) {
        let Some(mut surf) = self.vib_win.win.surface.take() else { return };
        if let Some(sz) = SubWindow::render_into(self.vib_win.win.window.as_ref(), &mut surf, |c, s| self.paint_vib(c, s)) {
            self.vib_win.win.size = sz;
        }
        self.vib_win.win.surface = Some(surf);
    }

    // ========================================================================
    // Cửa sổ Phổ IR (Lorentzian + vạch phổ, trục số sóng đảo ngược 4000 -> 0 cm⁻¹)
    // ========================================================================

}
