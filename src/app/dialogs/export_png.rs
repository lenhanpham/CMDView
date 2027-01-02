//! Dedicated `Render Publication Image` subwindow: render mode, size preset, DPI input,
//! sample count, transparent/16-bit PNG options, live output preview, and export launch.

use crate::app::{cell_corners, App, Style, SubWindow};
use crate::chem::{dot, element, len};
use crate::io::formats;
use crate::render::raytrace::{PubRenderMode, PubSizePreset};
use crate::render::Canvas;
use crate::ui::{
    layout::Rect,
    px, rect,
    widgets::{ToolbarButton, TooltipSpec},
    ExportBoxLayout, TextInput,
};
use std::time::Instant;
use winit::keyboard::{Key, NamedKey};

pub(crate) const EXPORT_SAMPLE_CHOICES: [u32; 4] = [16, 64, 128, 256];

impl App {
    /// Compute tight visible bounds (atoms, vectors, unit cell, surfaces) at 96 DPI logic pixels:
    /// returns `(cx_rel, cy_rel, base_w, base_h, k_screen)`.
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
            let (px_x, py_y) = (v[0] * ke, -v[1] * ke);
            include(px_x, py_y, r + 2.0);
            if (self.view.symbols || self.view.numbers) && a.s != "H" {
                let sym = if self.view.symbols { a.s.as_str() } else { "" };
                let num = if self.view.numbers { (i + 1).to_string() } else { String::new() };
                let lbl_chars = sym.chars().count() + num.chars().count();
                let hw = (lbl_chars as f32 * 8.0 - 1.0).max(0.0) * scale * 0.5 + 2.0;
                let hh = 7.0 * scale * 0.5 + 2.0;
                include(px_x - hw, py_y - hh, 0.0);
                include(px_x + hw, py_y + hh, 0.0);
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

    /// Return cached bounds when available so typing/hovering in the Render Publication Image window
    /// never rescans large structures or 3D surface meshes.
    fn cached_export_bounds(&self) -> (f32, f32, i32, i32, f32) {
        self.export_win.cached_bounds.unwrap_or_else(|| self.export_bounds())
    }

    pub(crate) fn export_dims(&self, dpi: u32) -> (i32, i32, f32) {
        let (_, _, base_w, base_h, _) = self.export_bounds();
        dims_for_dpi(base_w, base_h, dpi)
    }

    pub(crate) fn parsed_prompt_dpi(&self) -> u32 {
        self.dialogs
            .export_prompt
            .as_ref()
            .and_then(|inp| inp.text.trim().parse::<u32>().ok())
            .filter(|&d| d > 0)
            .unwrap_or(300)
            .clamp(36, 2400)
    }

    /// Compute output `(w, h, ratio, (k_out, pan_x, pan_y))` for the selected size preset & DPI.
    pub(crate) fn export_dims_for_preset(
        &self,
        dpi: u32,
        preset: PubSizePreset,
    ) -> (i32, i32, f32, (f32, f32, f32)) {
        dims_for_preset_from_bounds(self.export_bounds(), dpi, preset)
    }

    /// Fast cached preview dimensions for painting the subwindow without rescanning scene geometry.
    fn preview_dims_for_preset(&self, dpi: u32, preset: PubSizePreset) -> (i32, i32) {
        let (w, h, _, _) = dims_for_preset_from_bounds(self.cached_export_bounds(), dpi, preset);
        (w, h)
    }

    pub(crate) fn export_box(&self) -> ExportBoxLayout {
        let (w, h) = self.export_win.win.size;
        let scale = self.export_win.win.scale();
        self.export_box_for(w, h, scale)
    }

    pub(crate) fn export_box_for(&self, w: i32, h: i32, scale: f32) -> ExportBoxLayout {
        let box_w = w.max(px(360, scale));
        let box_h = h.max(px(260, scale));
        let bx = 0;
        let by = 0;
        let pad = px(14, scale);
        let gap = px(6, scale);
        let bh = px(22, scale);
        let avail_w = (box_w - pad * 2).max(px(200, scale));

        // Row 1: Render Mode (3 buttons)
        let y_mode = by + px(34, scale);
        let mw = (avail_w - gap * 2) / 3;
        let mode_r = [
            (bx + pad, y_mode, mw, bh),
            (bx + pad + mw + gap, y_mode, mw, bh),
            (bx + pad + 2 * (mw + gap), y_mode, avail_w - 2 * (mw + gap), bh),
        ];

        // Row 2: Size Preset (5 buttons)
        let y_size = by + px(80, scale);
        let sw = (avail_w - gap * 4) / 5;
        let size_r = [
            (bx + pad, y_size, sw, bh),
            (bx + pad + sw + gap, y_size, sw, bh),
            (bx + pad + 2 * (sw + gap), y_size, sw, bh),
            (bx + pad + 3 * (sw + gap), y_size, sw, bh),
            (bx + pad + 4 * (sw + gap), y_size, avail_w - 4 * (sw + gap), bh),
        ];

        // Row 3: DPI input + Samples (4 buttons)
        let y_dpi = by + px(124, scale);
        let field_r = (bx + pad + px(42, scale), y_dpi, px(78, scale), bh);
        let samp_x0 = bx + pad + px(188, scale);
        let samp_avail = (bx + box_w - pad - samp_x0).max(px(120, scale));
        let sbw = (samp_avail - gap * 3) / 4;
        let samples_r = [
            (samp_x0, y_dpi, sbw, bh),
            (samp_x0 + sbw + gap, y_dpi, sbw, bh),
            (samp_x0 + 2 * (sbw + gap), y_dpi, sbw, bh),
            (samp_x0 + 3 * (sbw + gap), y_dpi, samp_avail - 3 * (sbw + gap), bh),
        ];

        // Row 4: Transparent BG + 16-bit PNG toggles
        let y_opts = by + px(164, scale);
        let ow = (avail_w - gap) / 2;
        let transparent_r = (bx + pad, y_opts, ow, bh);
        let bit16_r = (bx + pad + ow + gap, y_opts, avail_w - ow - gap, bh);

        // Footer: Render & Cancel
        let btn_w = px(92, scale);
        let btn_h = px(24, scale);
        let btn_y = (by + box_h - btn_h - px(14, scale)).max(y_opts + bh + px(42, scale));
        let ok_r = (bx + box_w - btn_w * 2 - px(20, scale), btn_y, btn_w, btn_h);
        let cancel_r = (bx + box_w - btn_w - pad, btn_y, btn_w, btn_h);

        ExportBoxLayout {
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

    pub(crate) fn export_toolbar_buttons(&self, lay: &ExportBoxLayout) -> [ToolbarButton<'static>; 16] {
        let samp_enabled = self.dialogs.export_mode != PubRenderMode::FastRaster;
        [
            ToolbarButton {
                rect: lay.mode_r[0],
                label: PubRenderMode::FastRaster.label(),
                active: self.dialogs.export_mode == PubRenderMode::FastRaster,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Fast Raster",
                    shortcut: "",
                    desc: "Quick GPU-accelerated high-DPI raster export with active materials, lights, and effects.",
                },
            },
            ToolbarButton {
                rect: lay.mode_r[1],
                label: PubRenderMode::HqRaster.label(),
                active: self.dialogs.export_mode == PubRenderMode::HqRaster,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "HQ Raster",
                    shortcut: "",
                    desc: "Tiled multi-sample publication rasterization for ultra-sharp edges at high DPI.",
                },
            },
            ToolbarButton {
                rect: lay.mode_r[2],
                label: PubRenderMode::PathTraced.label(),
                active: self.dialogs.export_mode == PubRenderMode::PathTraced,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Path Traced",
                    shortcut: "",
                    desc: "Physically based ray-traced rendering with soft shadows, reflections, and ambient occlusion.",
                },
            },
            ToolbarButton {
                rect: lay.size_r[0],
                label: PubSizePreset::AutoDpi.label(),
                active: self.dialogs.export_size_preset == PubSizePreset::AutoDpi,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Auto DPI",
                    shortcut: "",
                    desc: "Scale tight-cropped figure dimensions directly from the DPI value below.",
                },
            },
            ToolbarButton {
                rect: lay.size_r[1],
                label: PubSizePreset::SingleCol.label(),
                active: self.dialogs.export_size_preset == PubSizePreset::SingleCol,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Journal 1-Column",
                    shortcut: "",
                    desc: "1050 px wide (3.5 in at 300 DPI) for single-column journal figures.",
                },
            },
            ToolbarButton {
                rect: lay.size_r[2],
                label: PubSizePreset::OneHalfCol.label(),
                active: self.dialogs.export_size_preset == PubSizePreset::OneHalfCol,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Journal 1.5-Column",
                    shortcut: "",
                    desc: "1650 px wide (5.5 in at 300 DPI) for medium-width figures.",
                },
            },
            ToolbarButton {
                rect: lay.size_r[3],
                label: PubSizePreset::DoubleCol.label(),
                active: self.dialogs.export_size_preset == PubSizePreset::DoubleCol,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Journal 2-Column",
                    shortcut: "",
                    desc: "2100 px wide (7.0 in at 300 DPI) for full-width journal figures.",
                },
            },
            ToolbarButton {
                rect: lay.size_r[4],
                label: PubSizePreset::Slide16x9.label(),
                active: self.dialogs.export_size_preset == PubSizePreset::Slide16x9,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "4K Slide (16:9)",
                    shortcut: "",
                    desc: "3840 x 2160 px widescreen canvas for presentations and posters.",
                },
            },
            ToolbarButton {
                rect: lay.samples_r[0],
                label: "16",
                active: self.dialogs.export_samples == EXPORT_SAMPLE_CHOICES[0],
                enabled: samp_enabled,
                tooltip: TooltipSpec {
                    title: "16 samples per pixel",
                    shortcut: "",
                    desc: if samp_enabled {
                        "Fast preview sample count for HQ Raster / Path Traced mode."
                    } else {
                        "Switch to HQ Raster or Path Traced mode to choose sample count."
                    },
                },
            },
            ToolbarButton {
                rect: lay.samples_r[1],
                label: "64",
                active: self.dialogs.export_samples == EXPORT_SAMPLE_CHOICES[1],
                enabled: samp_enabled,
                tooltip: TooltipSpec {
                    title: "64 samples per pixel",
                    shortcut: "",
                    desc: if samp_enabled {
                        "Balanced quality and render time for publication figures."
                    } else {
                        "Switch to HQ Raster or Path Traced mode to choose sample count."
                    },
                },
            },
            ToolbarButton {
                rect: lay.samples_r[2],
                label: "128",
                active: self.dialogs.export_samples == EXPORT_SAMPLE_CHOICES[2],
                enabled: samp_enabled,
                tooltip: TooltipSpec {
                    title: "128 samples per pixel",
                    shortcut: "",
                    desc: if samp_enabled {
                        "High quality with low path-tracing noise."
                    } else {
                        "Switch to HQ Raster or Path Traced mode to choose sample count."
                    },
                },
            },
            ToolbarButton {
                rect: lay.samples_r[3],
                label: "256",
                active: self.dialogs.export_samples == EXPORT_SAMPLE_CHOICES[3],
                enabled: samp_enabled,
                tooltip: TooltipSpec {
                    title: "256 samples per pixel",
                    shortcut: "",
                    desc: if samp_enabled {
                        "Ultra-clean noise-free publication render (slowest)."
                    } else {
                        "Switch to HQ Raster or Path Traced mode to choose sample count."
                    },
                },
            },
            ToolbarButton {
                rect: lay.transparent_r,
                label: "Transparent BG (RGBA)",
                active: self.dialogs.export_transparent,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Transparent background",
                    shortcut: "",
                    desc: "Export PNG with an alpha channel so the figure drops cleanly onto slides or manuscripts.",
                },
            },
            ToolbarButton {
                rect: lay.bit16_r,
                label: "16-bit Precision PNG",
                active: self.dialogs.export_bit16,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "16-bit PNG color depth",
                    shortcut: "",
                    desc: "Save 16-bit per channel PNG to prevent subtle gradient banding in publications.",
                },
            },
            ToolbarButton {
                rect: lay.ok_r,
                label: "Render",
                active: true,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Render and save PNG",
                    shortcut: "",
                    desc: "Choose output filename and render the publication image with the current settings.",
                },
            },
            ToolbarButton {
                rect: lay.cancel_r,
                label: "Cancel",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Close window",
                    shortcut: "Esc",
                    desc: "Close Render Publication Image without rendering.",
                },
            },
        ]
    }

    pub(crate) fn export_toolbar_enabled_mask(&self) -> [bool; 16] {
        let s = self.dialogs.export_mode != PubRenderMode::FastRaster;
        [
            true, true, true, true, true, true, true, true, s, s, s, s, true, true, true, true,
        ]
    }

    pub(crate) fn trigger_export_toolbar(&mut self, idx: usize) -> bool {
        match idx {
            0..=2 => {
                self.dialogs.export_mode = PubRenderMode::ALL[idx];
                true
            }
            3..=7 => {
                self.dialogs.export_size_preset = PubSizePreset::ALL[idx - 3];
                true
            }
            8..=11 => {
                if self.dialogs.export_mode != PubRenderMode::FastRaster {
                    self.dialogs.export_samples = EXPORT_SAMPLE_CHOICES[idx - 8];
                    return true;
                }
                false
            }
            12 => {
                self.dialogs.export_transparent = !self.dialogs.export_transparent;
                true
            }
            13 => {
                self.dialogs.export_bit16 = !self.dialogs.export_bit16;
                true
            }
            14 => {
                self.confirm_export_prompt();
                true
            }
            15 => {
                self.close_export_prompt();
                true
            }
            _ => false,
        }
    }

    pub(crate) fn draw_export_window(&mut self) {
        if self.export_win.cached_bounds.is_none() {
            self.export_win.cached_bounds = Some(self.export_bounds());
        }
        let Some(mut surf) = self.export_win.win.surface.take() else {
            return;
        };
        let win = self.export_win.win.window.clone();
        if let Some(sz) = SubWindow::render_into(win.as_ref(), &mut surf, |canvas, scale| {
            self.paint_export_window(canvas, scale);
        }) {
            self.export_win.win.size = sz;
        }
        self.export_win.win.surface = Some(surf);
    }

    pub(crate) fn paint_export_window(&self, canvas: &mut Canvas, scale: f32) {
        let lay = self.export_box_for(canvas.w, canvas.h, scale);
        let pad = px(14, scale);
        let dpi = self.parsed_prompt_dpi();
        let (pw, ph) = self.preview_dims_for_preset(dpi, self.dialogs.export_size_preset);
        let btns = self.export_toolbar_buttons(&lay);

        canvas.rect(0, 0, canvas.w, canvas.h, 0xf8fafc, 0xf8fafc, 1.0);

        // Row 1: Render Mode
        canvas.text_ui(pad, px(22, scale), "Render Mode", 0x334155, 11.5 * scale, true, 1.0);

        // Row 2: Size Preset
        canvas.text_ui(pad, px(68, scale), "Size Preset", 0x334155, 11.5 * scale, true, 1.0);

        // Row 3: DPI input + Samples
        canvas.text_ui(pad, lay.field_r.1 + lay.field_r.3 / 2, "DPI:", 0x334155, 11.5 * scale, true, 1.0);
        if let Some(input) = &self.dialogs.export_prompt {
            input.paint(canvas, lay.field_r, scale);
        }
        let samp_enabled = self.dialogs.export_mode != PubRenderMode::FastRaster;
        canvas.text_ui(
            pad + px(130, scale),
            lay.field_r.1 + lay.field_r.3 / 2,
            "Samples:",
            if samp_enabled { 0x334155 } else { 0x94a3b8 },
            11.5 * scale,
            true,
            1.0,
        );

        // Output summary & engine note
        let engine_note = match self.dialogs.export_mode {
            PubRenderMode::FastRaster => "Fast",
            PubRenderMode::HqRaster => {
                if self.backend.is_gpu() {
                    "GPU Tiled HQ"
                } else {
                    "CPU 2x SSAA"
                }
            }
            PubRenderMode::PathTraced => {
                if self.backend.is_tier_a() {
                    "GPU Compute Path Tracer"
                } else {
                    "CPU Path Tracer"
                }
            }
        };
        let size_text = format!("Output: {pw} x {ph} px ({dpi} DPI)  |  {engine_note}");
        canvas.text_ui(pad, px(208, scale), &size_text, 0x475569, 11.5 * scale, false, 1.0);

        self.export_win.win.paint_toolbar(canvas, &btns, scale);
        self.export_win.win.paint_toolbar_tooltip(canvas, &btns, scale);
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
        let pt = self.export_win.win.mouse;
        let btns = self.export_toolbar_buttons(&lay);
        for (i, b) in btns.iter().enumerate() {
            if rect::contains(b.rect, pt) {
                if b.enabled {
                    self.export_win.win.btn_focus = None;
                    return self.trigger_export_toolbar(i);
                }
                return false;
            }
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
        self.dialogs.save_warn_prompt = None;
        self.export_win.cached_bounds = Some(self.export_bounds());
        self.export_win.win.btn_focus = None;
        self.dialogs.export_prompt =
            Some(TextInput::new_selected(self.dialogs.export_dpi.to_string(), false, 4));
        if let Some(w) = &self.export_win.win.window {
            w.focus_window();
            w.request_redraw();
        }
    }

    pub(crate) fn close_export_prompt(&mut self) {
        self.dialogs.export_prompt = None;
        self.export_win.cached_bounds = None;
        self.export_win.win.close();
    }

    pub(crate) fn confirm_export_prompt(&mut self) {
        let dpi = self.parsed_prompt_dpi();
        self.dialogs.export_dpi = dpi;
        if let Some(inp) = self.dialogs.export_prompt.as_mut() {
            inp.text = dpi.to_string();
            inp.cursor = inp.text.len();
            inp.anchor = inp.cursor;
        }
        self.export_image(dpi);
    }

    /// Handle keyboard input for the Render Publication Image subwindow.
    /// Typing digits / Backspace / Delete edits the DPI field immediately; pressing Enter in the
    /// DPI field commits & clamps the DPI preview WITHOUT accidentally launching a render (only
    /// clicking `Render` or pressing Enter while `Render` has Tab focus starts rendering).
    pub(crate) fn handle_export_prompt_key(&mut self, key: &Key) -> bool {
        if self.dialogs.export_prompt.is_none() {
            return false;
        }
        match key.as_ref() {
            Key::Named(NamedKey::Tab) => {
                let delta = if self.input.mods.shift_key() { -1 } else { 1 };
                let mask = self.export_toolbar_enabled_mask();
                self.export_win.win.step_toolbar_focus_enabled(&mask, delta);
                return true;
            }
            Key::Named(NamedKey::Enter) => {
                if let Some(idx) = self.export_win.win.btn_focus {
                    self.export_win.win.btn_focus = None;
                    return self.trigger_export_toolbar(idx);
                }
                // Commit and normalize the typed DPI value without starting a render
                let dpi = self.parsed_prompt_dpi();
                self.dialogs.export_dpi = dpi;
                if let Some(inp) = self.dialogs.export_prompt.as_mut() {
                    inp.text = dpi.to_string();
                    inp.cursor = inp.text.len();
                    inp.anchor = inp.cursor;
                }
                return true;
            }
            Key::Named(NamedKey::Escape) => {
                if self.export_win.win.btn_focus.take().is_some() {
                    self.export_win.win.tooltip.clear();
                } else {
                    self.close_export_prompt();
                }
                return true;
            }
            _ => {
                if let Some(input) = self.dialogs.export_prompt.as_mut() {
                    if input.handle_key(key, self.input.mods) {
                        self.export_win.win.btn_focus = None;
                        return true;
                    }
                }
                false
            }
        }
    }

    pub(crate) fn export_mouse_down(&mut self) -> bool {
        if self.dialogs.export_prompt.is_none() {
            return false;
        }
        let scale = self.export_win.win.scale();
        let lay = self.export_box();
        let pt = self.export_win.win.mouse;
        if rect::contains(lay.field_r, pt) {
            self.export_win.win.btn_focus = None;
            if let Some(inp) = self.dialogs.export_prompt.as_mut() {
                inp.mouse_down(pt.0, lay.field_r.0, scale, false);
            }
            return true;
        }
        self.export_click_options()
    }

    pub(crate) fn export_mouse_move(&mut self) -> bool {
        if self.dialogs.export_prompt.is_none() {
            return false;
        }
        let scale = self.export_win.win.scale();
        let lay = self.export_box();
        let pt = self.export_win.win.mouse;
        if let Some(inp) = self.dialogs.export_prompt.as_mut() {
            if inp.dragging {
                return inp.mouse_move(pt.0, lay.field_r.0, scale);
            }
        }
        let btns = self.export_toolbar_buttons(&lay);
        self.export_win.win.update_toolbar_hover_at(&btns, Instant::now())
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

fn dims_for_dpi(base_w: i32, base_h: i32, dpi: u32) -> (i32, i32, f32) {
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

fn dims_for_preset_from_bounds(
    bounds: (f32, f32, i32, i32, f32),
    dpi: u32,
    preset: PubSizePreset,
) -> (i32, i32, f32, (f32, f32, f32)) {
    let (cx_rel, cy_rel, base_w, base_h, k_screen) = bounds;
    match preset {
        PubSizePreset::AutoDpi => {
            let (w, h, ratio) = dims_for_dpi(base_w, base_h, dpi);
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
