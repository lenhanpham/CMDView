//! Cửa sổ phổ dao động (IR & Raman, mở rộng Lorentzian, trục số sóng 0 -> 4000 cm⁻¹).

use super::{App, SubWindow};
use crate::io::export::{PlotDoc, PlotLine, PlotText, PlotTextAnchor};
use crate::io::trajectory::Program;
use crate::io::vibrations::SpectrumKind;
use crate::render::Canvas;
use crate::ui::{
    px, rect,
    widgets::{draw_export_icon, ToolbarButton, TooltipSpec},
    SpectraLayout,
};
use std::time::Instant;

impl App {
    pub(crate) fn spectra_scale(&self) -> f32 {
        self.spectra.win.scale()
    }

    pub(crate) fn spectra_window_title(&self) -> &'static str {
        match self.spectra.kind {
            SpectrumKind::Ir => "CMDView — Spectra (IR)",
            SpectrumKind::Raman => "CMDView — Spectra (Raman)",
        }
    }

    pub(crate) fn has_raman(&self) -> bool {
        self.vib.vibrations.as_ref().is_some_and(|v| v.has_raman_activities())
    }

    pub(crate) fn set_spectrum_kind(&mut self, kind: SpectrumKind) -> bool {
        let available = self.vib.vibrations.as_ref().is_some_and(|v| v.has_spectrum(kind));
        if !available || self.spectra.kind == kind {
            return false;
        }
        self.spectra.kind = kind;
        if kind == SpectrumKind::Raman && self.spectra.win.btn_focus == Some(4) {
            self.spectra.win.btn_focus = None;
        }
        self.spectra.win.set_title(self.spectra_window_title());
        true
    }

    pub(crate) fn spectra_layout(&self, w: i32, h: i32, scale: f32) -> SpectraLayout {
        let header_h = px(70, scale);
        let btn_h = px(22, scale);
        let btn_y = px(42, scale);
        let gap = px(6, scale);

        // Nhóm chuyển đổi loại phổ ở bên trái thanh công cụ
        let ir_r = (px(12, scale), btn_y, px(32, scale), btn_h);
        let raman_r = (ir_r.0 + ir_r.2 + px(4, scale), btn_y, px(54, scale), btn_h);

        // Nhóm tùy chọn hiển thị & xuất dữ liệu ở bên phải
        let csv_w = px(38, scale);
        let png_w = px(28, scale);
        let mode_w = px(68, scale);
        let sticks_w = px(56, scale);
        let grid_w = px(42, scale);
        let csv_r = (w - px(12, scale) - csv_w, btn_y, csv_w, btn_h);
        let png_r = (csv_r.0 - gap - png_w, btn_y, png_w, btn_h);
        let mode_r = (png_r.0 - gap - mode_w, btn_y, mode_w, btn_h);
        let sticks_r = (mode_r.0 - gap - sticks_w, btn_y, sticks_w, btn_h);
        let grid_r = (sticks_r.0 - gap - grid_w, btn_y, grid_w, btn_h);

        let left = px(72, scale);
        let right = px(24, scale);
        let top = header_h + px(24, scale);
        let bottom = px(42, scale);
        let plot_r = (left, top, (w - left - right).max(px(80, scale)), (h - top - bottom).max(px(80, scale)));
        SpectraLayout { plot_r, ir_r, raman_r, grid_r, sticks_r, mode_r, png_r, csv_r }
    }

    fn build_spectra_buttons<'a>(
        lay: &SpectraLayout,
        kind: SpectrumKind,
        has_raman: bool,
        show_grid: bool,
        show_sticks: bool,
        transmittance: bool,
    ) -> [ToolbarButton<'a>; 7] {
        let is_ir = kind == SpectrumKind::Ir;
        let raman_tooltip = if has_raman {
            TooltipSpec {
                title: "Raman spectrum",
                shortcut: "R",
                desc: "Plot simulated Raman scattering activity spectrum.",
            }
        } else {
            TooltipSpec {
                title: "Raman spectrum (unavailable)",
                shortcut: "",
                desc: "No Raman scattering activities found in this output file.",
            }
        };
        let mode_tooltip = if is_ir {
            TooltipSpec {
                title: "Spectrum mode",
                shortcut: "",
                desc: "Switch between Absorbance and Transmittance %.",
            }
        } else {
            TooltipSpec {
                title: "IR only",
                shortcut: "",
                desc: "Absorbance / Transmittance mode applies to IR spectra only.",
            }
        };
        let png_desc = if is_ir {
            "Export the IR spectrum chart to PNG, SVG, EPS, or glTF (.glb)."
        } else {
            "Export the Raman spectrum chart to PNG, SVG, EPS, or glTF (.glb)."
        };
        let csv_desc = if has_raman {
            "Save frequencies, IR intensities, and Raman activities to CSV."
        } else {
            "Save frequencies and IR intensities to CSV."
        };
        [
            ToolbarButton {
                rect: lay.ir_r,
                label: "IR",
                active: is_ir,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "IR spectrum",
                    shortcut: "I",
                    desc: "Plot simulated infrared (IR) spectrum.",
                },
            },
            ToolbarButton {
                rect: lay.raman_r,
                label: "Raman",
                active: kind == SpectrumKind::Raman,
                enabled: has_raman,
                tooltip: raman_tooltip,
            },
            ToolbarButton {
                rect: lay.grid_r,
                label: "Grid",
                active: show_grid,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Toggle grid",
                    shortcut: "G",
                    desc: "Show or hide background plot grid lines.",
                },
            },
            ToolbarButton {
                rect: lay.sticks_r,
                label: "Sticks",
                active: show_sticks,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Stick spectrum",
                    shortcut: "S",
                    desc: "Show or hide vertical peak intensity sticks.",
                },
            },
            ToolbarButton {
                rect: lay.mode_r,
                label: if transmittance { "Trans %" } else { "Absorb" },
                active: is_ir && transmittance,
                enabled: is_ir,
                tooltip: mode_tooltip,
            },
            ToolbarButton {
                rect: lay.png_r,
                label: "",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Export spectrum",
                    shortcut: "P",
                    desc: png_desc,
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
                    desc: csv_desc,
                },
            },
        ]
    }

    pub(crate) fn spectra_toolbar_buttons(&self, lay: &SpectraLayout) -> [ToolbarButton<'_>; 7] {
        Self::build_spectra_buttons(
            lay,
            self.spectra.kind,
            self.has_raman(),
            self.spectra.show_grid,
            self.spectra.show_sticks,
            self.spectra.transmittance,
        )
    }

    pub(crate) fn spectra_enabled_mask(&self) -> [bool; 7] {
        let is_ir = self.spectra.kind == SpectrumKind::Ir;
        [true, self.has_raman(), true, true, is_ir, true, true]
    }

    pub(crate) fn update_spectra_toolbar_hover(&mut self) -> bool {
        self.update_spectra_toolbar_hover_at(Instant::now())
    }

    pub(crate) fn update_spectra_toolbar_hover_at(&mut self, now: Instant) -> bool {
        let scale = self.spectra_scale();
        let lay = self.spectra_layout(self.spectra.win.size.0, self.spectra.win.size.1, scale);
        let btns = Self::build_spectra_buttons(
            &lay,
            self.spectra.kind,
            self.has_raman(),
            self.spectra.show_grid,
            self.spectra.show_sticks,
            self.spectra.transmittance,
        );
        self.spectra.win.update_toolbar_hover_at(&btns, now)
    }

    pub(crate) fn trigger_spectra_button(&mut self, idx: usize) -> bool {
        match idx {
            0 => self.set_spectrum_kind(SpectrumKind::Ir),
            1 => self.set_spectrum_kind(SpectrumKind::Raman),
            2 => {
                self.spectra.show_grid = !self.spectra.show_grid;
                true
            }
            3 => {
                self.spectra.show_sticks = !self.spectra.show_sticks;
                true
            }
            4 => {
                if self.spectra.kind != SpectrumKind::Ir {
                    return false;
                }
                self.spectra.transmittance = !self.spectra.transmittance;
                true
            }
            5 => {
                self.export_spectrum_png();
                true
            }
            6 => {
                self.export_vibrations_csv();
                true
            }
            _ => false,
        }
    }

    pub(crate) fn spectra_wavenumber_range(&self) -> (f32, f32) {
        let sf = if self.vib.scale_factor.is_finite() && self.vib.scale_factor > 0.0 {
            self.vib.scale_factor as f64
        } else {
            1.0
        };
        let max_f = self
            .vib
            .vibrations
            .as_ref()
            .map(|v| {
                v.modes
                    .iter()
                    .map(|m| (m.freq_cm1 as f64) * sf)
                    .filter(|f| f.is_finite() && *f > 0.0)
                    .fold(0.0_f64, f64::max)
            })
            .unwrap_or(4000.0);
        let hi_f64 = (((max_f + 200.0) / 500.0).ceil() * 500.0).max(4000.0);
        let hi = (hi_f64 as f32).min(f32::MAX / 4.0);
        (
            0.0,
            if hi.is_finite() && hi >= 4000.0 {
                hi
            } else {
                4000.0
            },
        )
    }

    pub(crate) fn spectra_x_ticks(nu_min: f32, nu_max: f32) -> Vec<f32> {
        if !nu_min.is_finite() || !nu_max.is_finite() || nu_max <= nu_min {
            return Vec::new();
        }
        let lo = nu_min as f64;
        let hi = nu_max as f64;
        let span = hi - lo;
        let step = if span <= 10_000.0 {
            500.0
        } else {
            let raw = (span / 8.0).max(500.0);
            let mag = 10.0_f64.powf(raw.log10().floor());
            let norm = raw / mag;
            let mult = if norm <= 1.5 {
                1.0
            } else if norm <= 3.5 {
                2.0
            } else if norm <= 7.5 {
                5.0
            } else {
                10.0
            };
            (mult * mag).max(500.0)
        };
        if !step.is_finite() || step <= 0.0 {
            return Vec::new();
        }
        let start = (lo / step).ceil() * step;
        let mut ticks = Vec::with_capacity(16);
        for idx in 0..=32 {
            let v = start + (idx as f64) * step;
            if v > hi + step * 1e-6 {
                break;
            }
            let vf = v as f32;
            if !vf.is_finite() {
                break;
            }
            if ticks.last().is_some_and(|&prev| vf <= prev) {
                break;
            }
            ticks.push(vf);
        }
        ticks
    }

    fn format_spectra_tick(nu: f32) -> String {
        if nu.abs() >= 1.0e6 {
            format!("{nu:.1e}")
        } else {
            format!("{nu:.0}")
        }
    }

    pub(crate) fn paint_spectra(&self, canvas: &mut Canvas, scale: f32) {
        self.paint_spectra_ex(canvas, scale, false);
    }

    pub(crate) fn paint_spectra_ex(&self, canvas: &mut Canvas, scale: f32, chart_only: bool) {
        let (w, h) = (canvas.w, canvas.h);
        let lay = self.spectra_layout(w, h, scale);
        let plot_r = if chart_only {
            let left = px(78, scale);
            let right = px(26, scale);
            let top = px(68, scale);
            let bottom = px(44, scale);
            (left, top, (w - left - right).max(px(80, scale)), (h - top - bottom).max(px(80, scale)))
        } else {
            lay.plot_r
        };
        if !chart_only {
            canvas.rect(0, 0, w, px(70, scale), 0xf8fafc, 0xcbd5e1, 1.0);
        }

        let Some(vib) = &self.vib.vibrations else {
            canvas.text(px(12, scale), px(16, scale), "No spectrum data", 0x475569, scale);
            return;
        };
        let kind = self.spectra.kind;
        let is_ir = kind == SpectrumKind::Ir;
        let use_trans = is_ir && self.spectra.transmittance;
        let sf = self.vib.scale_factor;
        let prog = match vib.program {
            Program::Gaussian => "Gaussian",
            Program::Orca => "ORCA",
            Program::Molden => "Molden",
            Program::Vasp => "VASP",
            _ => "",
        };
        let spec_name = kind.label();
        let title = if (sf - 1.0).abs() > 1e-4 {
            format!("{prog} {spec_name} Spectrum (x{sf:.4}, FWHM 24 cm-1)")
        } else {
            format!("{prog} {spec_name} Spectrum (FWHM 24 cm-1)")
        };
        canvas.text(px(12, scale), px(8, scale), &title, 0x0f172a, scale);
        let subtitle = if let Some(idx) = self.vib.mode {
            let m = &vib.modes[idx];
            let ir_s = m.ir_intensity.map(|v| format!(" | IR={v:.1} km/mol")).unwrap_or_default();
            let raman_s = m.raman_activity.map(|v| format!(" | Raman={v:.1} A^4/amu")).unwrap_or_default();
            format!("Mode #{}: {:.1} cm-1 ({}){}{}", m.index, m.freq_cm1 * sf, m.symmetry, ir_s, raman_s)
        } else {
            "Click any peak to animate mode".to_string()
        };
        canvas.text(px(12, scale), px(24, scale), &subtitle, 0x334155, scale);

        let toolbar_btns = self.spectra_toolbar_buttons(&lay);
        if !chart_only {
            self.spectra.win.paint_toolbar(canvas, &toolbar_btns, scale);
            let export_hov = self.spectra.win.btn_hover == Some(5) || self.spectra.win.btn_focus == Some(5);
            draw_export_icon(canvas, lay.png_r, false, export_hov, true, scale);
        }

        canvas.rect(plot_r.0, plot_r.1, plot_r.2, plot_r.3, 0xffffff, 0x94a3b8, 1.0);

        let (nu_min, nu_max) = self.spectra_wavenumber_range();
        let fwhm = 24.0f32;
        let samples = plot_r.2.max(200) as usize;
        let mut curve: Vec<(f32, f32)> = Vec::with_capacity(samples + 1);
        let mut y_max = vib.modes.iter()
            .filter(|m| m.freq_cm1 * sf > 0.0)
            .map(|m| vib.spectrum_intensity_at(kind, m.freq_cm1 * sf, fwhm, sf))
            .fold(0.0f32, f32::max);
        for s in 0..=samples {
            let frac = s as f64 / samples as f64;
            // Uniform ascending wavenumber axis 0 -> max cm-1
            let nu = (nu_min as f64 + frac * ((nu_max as f64) - (nu_min as f64))) as f32;
            let inten = vib.spectrum_intensity_at(kind, nu, fwhm, sf);
            y_max = y_max.max(inten);
            curve.push((nu, inten));
        }
        let y_scale_max = (y_max * 1.12).max(1.0);

        let span_d = ((nu_max as f64) - (nu_min as f64)).max(1.0);
        let nu_to_x = |nu: f32| -> f32 {
            let frac = (((nu as f64) - (nu_min as f64)) / span_d).clamp(0.0, 1.0) as f32;
            plot_r.0 as f32 + frac * plot_r.2 as f32
        };
        let val_to_y = |inten: f32| -> f32 {
            let frac = (inten / y_scale_max).clamp(0.0, 1.0);
            if use_trans {
                // Transmittance: nền 100% ở trên, đỉnh chỉa xuống dưới (tối đa 88% hấp thụ)
                plot_r.1 as f32 + (0.06 + frac * 0.88) * plot_r.3 as f32
            } else {
                // Absorption / Raman Activity: nền 0 ở dưới, đỉnh chỉa lên trên
                plot_r.1 as f32 + plot_r.3 as f32 - frac * plot_r.3 as f32
            }
        };

        // Lưới ngang (hoặc vạch chia ngắn khi ẩn lưới) + nhãn trục Y
        for k in 0..=4 {
            let frac = k as f32 / 4.0;
            let py = plot_r.1 + plot_r.3 - (frac * plot_r.3 as f32).round() as i32;
            if k > 0 && k < 4 {
                if self.spectra.show_grid {
                    canvas.line_2d(
                        ((plot_r.0 + 1) as f32, py as f32),
                        ((plot_r.0 + plot_r.2 - 1) as f32, py as f32),
                        scale,
                        0xe2e8f0,
                    );
                } else {
                    canvas.line_2d(
                        ((plot_r.0 - px(4, scale)) as f32, py as f32),
                        (plot_r.0 as f32, py as f32),
                        scale,
                        0x64748b,
                    );
                }
            }
            let lbl = if use_trans {
                format!("{:.0}%", frac * 100.0)
            } else {
                format!("{:.0}", frac * y_scale_max)
            };
            let tw = Canvas::measure_text(&lbl, scale);
            canvas.text((plot_r.0 - px(6, scale) - tw).max(4), py - px(4, scale), &lbl, 0x475569, scale);
        }

        // Nhãn trục X (bội của 500 cm⁻¹ hoặc bước thích ứng hữu hạn) + lưới dọc hoặc vạch chia ngắn
        for nu in Self::spectra_x_ticks(nu_min, nu_max) {
            let px_x = nu_to_x(nu) as i32;
            if nu > nu_min && nu < nu_max {
                if self.spectra.show_grid {
                    canvas.line_2d(
                        (px_x as f32, (plot_r.1 + 1) as f32),
                        (px_x as f32, (plot_r.1 + plot_r.3 - 1) as f32),
                        scale,
                        0xf1f5f9,
                    );
                } else {
                    canvas.line_2d(
                        (px_x as f32, (plot_r.1 + plot_r.3) as f32),
                        (px_x as f32, (plot_r.1 + plot_r.3 + px(4, scale)) as f32),
                        scale,
                        0x64748b,
                    );
                }
            }
            let lbl = Self::format_spectra_tick(nu);
            let tw = Canvas::measure_text(&lbl, scale);
            canvas.text(px_x - tw / 2, plot_r.1 + plot_r.3 + px(6, scale), &lbl, 0x475569, scale);
        }
        let x_title = match kind {
            SpectrumKind::Ir => "Wavenumber (cm-1)",
            SpectrumKind::Raman => "Raman Shift (cm-1)",
        };
        let x_tw = Canvas::measure_text(x_title, scale);
        canvas.text(plot_r.0 + (plot_r.2 - x_tw) / 2, h - px(14, scale), x_title, 0x334155, scale);
        let y_title = match kind {
            SpectrumKind::Raman => "Raman Activ (A^4/amu)",
            SpectrumKind::Ir if use_trans => "Transmittance (%)",
            SpectrumKind::Ir if vib.has_ir_intensities() => "IR Inten (km/mol)",
            SpectrumKind::Ir => "Rel. Intensity",
        };
        canvas.text(px(8, scale), plot_r.1 - px(18, scale), y_title, 0x334155, scale);

        // Vạch phổ dọc (stick spectrum) cho từng mode dương (có thể ẩn qua nút Sticks)
        if self.spectra.show_sticks {
            let base_y = val_to_y(0.0);
            for (i, m) in vib.modes.iter().enumerate() {
                let f = m.freq_cm1 * sf;
                if f <= 0.0 { continue; }
                let inten = vib.mode_intensity(m, kind);
                let x = nu_to_x(f);
                let y = val_to_y(inten);
                let selected = self.vib.mode == Some(i);
                let (col, lw) = if selected { (0xf59e0b, 2.5 * scale) } else { (0x94a3b8, scale) };
                canvas.line_2d((x, base_y), (x, y), lw, col);
            }
        }

        // Đường phổ Lorentzian liên tục (cùng màu xanh dương #2563EB cho cả IR và Raman)
        let pts: Vec<(f32, f32)> = curve.iter().map(|&(nu, inten)| (nu_to_x(nu), val_to_y(inten))).collect();
        for seg in pts.windows(2) {
            canvas.line_2d(seg[0], seg[1], 1.8 * scale, 0x2563eb);
        }

        // Chấm cam nổi bật tại mode đang chọn
        if let Some(idx) = self.vib.mode {
            let f = vib.modes[idx].freq_cm1 * sf;
            if f > 0.0 {
                let x = nu_to_x(f);
                let y = val_to_y(vib.spectrum_intensity_at(kind, f, fwhm, sf));
                canvas.circle_2d(x, y, 5.0 * scale, 0xf59e0b, 0x92400e);
            }
        }
        if !chart_only {
            self.spectra.win.paint_toolbar_tooltip(canvas, &toolbar_btns, scale);
        }
    }

    /// Build a scalable vector `PlotDoc` for the active IR or Raman spectrum (SVG / EPS / GLB).
    pub(crate) fn build_spectra_plot_doc(&self) -> Option<PlotDoc> {
        let vib = self.vib.vibrations.as_ref()?;
        let kind = self.spectra.kind;
        let is_ir = kind == SpectrumKind::Ir;
        let use_trans = is_ir && self.spectra.transmittance;
        let sf = self.vib.scale_factor;
        let prog = match vib.program {
            Program::Gaussian => "Gaussian",
            Program::Orca => "ORCA",
            Program::Molden => "Molden",
            Program::Vasp => "VASP",
            _ => "",
        };
        let spec_name = kind.label();
        let title = if (sf - 1.0).abs() > 1e-4 {
            format!("{prog} {spec_name} Spectrum (x{sf:.4}, FWHM 24 cm-1)")
        } else {
            format!("{prog} {spec_name} Spectrum (FWHM 24 cm-1)")
        };
        let subtitle = if let Some(idx) = self.vib.mode {
            let m = &vib.modes[idx];
            let ir_s = m.ir_intensity.map(|v| format!(" | IR={v:.1} km/mol")).unwrap_or_default();
            let raman_s = m.raman_activity.map(|v| format!(" | Raman={v:.1} A^4/amu")).unwrap_or_default();
            format!("Mode #{}: {:.1} cm-1 ({}){}{}", m.index, m.freq_cm1 * sf, m.symmetry, ir_s, raman_s)
        } else {
            String::new()
        };

        let (w, h) = (800.0f32, 480.0f32);
        let (px0, py0, pw, ph) = (78.0f32, 72.0f32, w - 104.0, h - 118.0);
        let (nu_min, nu_max) = self.spectra_wavenumber_range();
        let fwhm = 24.0f32;
        let samples = 480usize;
        let mut raw = Vec::with_capacity(samples + 1);
        let mut y_max = vib
            .modes
            .iter()
            .filter(|m| m.freq_cm1 * sf > 0.0)
            .map(|m| vib.spectrum_intensity_at(kind, m.freq_cm1 * sf, fwhm, sf))
            .fold(0.0f32, f32::max);
        for s in 0..=samples {
            let frac = s as f64 / samples as f64;
            let nu = (nu_min as f64 + frac * ((nu_max as f64) - (nu_min as f64))) as f32;
            let inten = vib.spectrum_intensity_at(kind, nu, fwhm, sf);
            y_max = y_max.max(inten);
            raw.push((nu, inten));
        }
        let y_scale_max = (y_max * 1.12).max(1.0);
        let span_d = ((nu_max as f64) - (nu_min as f64)).max(1.0);
        let nu_to_x =
            |nu: f32| px0 + ((((nu as f64) - (nu_min as f64)) / span_d).clamp(0.0, 1.0) as f32) * pw;
        let val_to_y = |inten: f32| {
            let frac = (inten / y_scale_max).clamp(0.0, 1.0);
            if use_trans {
                py0 + (0.06 + frac * 0.88) * ph
            } else {
                py0 + ph - frac * ph
            }
        };

        let mut grid_lines = Vec::new();
        let mut texts = Vec::new();
        for k in 0..=4 {
            let frac = k as f32 / 4.0;
            let py = py0 + ph - frac * ph;
            if k > 0 && k < 4 {
                if self.spectra.show_grid {
                    grid_lines.push(PlotLine { x0: px0, y0: py, x1: px0 + pw, y1: py, width: 0.8, color: 0xe2e8f0 });
                } else {
                    grid_lines.push(PlotLine { x0: px0 - 4.0, y0: py, x1: px0, y1: py, width: 1.0, color: 0x64748b });
                }
            }
            let lbl = if use_trans { format!("{:.0}%", frac * 100.0) } else { format!("{:.0}", frac * y_scale_max) };
            texts.push(PlotText { x: px0 - 8.0, y: py + 4.0, size: 10.5, bold: false, anchor: PlotTextAnchor::End, color: 0x475569, text: lbl });
        }

        for nu in Self::spectra_x_ticks(nu_min, nu_max) {
            let x = nu_to_x(nu);
            if nu > nu_min && nu < nu_max {
                if self.spectra.show_grid {
                    grid_lines.push(PlotLine { x0: x, y0: py0, x1: x, y1: py0 + ph, width: 0.8, color: 0xf1f5f9 });
                } else {
                    grid_lines.push(PlotLine { x0: x, y0: py0 + ph, x1: x, y1: py0 + ph + 4.0, width: 1.0, color: 0x64748b });
                }
            }
            texts.push(PlotText { x, y: py0 + ph + 16.0, size: 10.5, bold: false, anchor: PlotTextAnchor::Middle, color: 0x475569, text: Self::format_spectra_tick(nu) });
        }
        let x_title = match kind {
            SpectrumKind::Ir => "Wavenumber (cm-1)",
            SpectrumKind::Raman => "Raman Shift (cm-1)",
        };
        let y_title = match kind {
            SpectrumKind::Raman => "Raman Activ (A^4/amu)",
            SpectrumKind::Ir if use_trans => "Transmittance (%)",
            SpectrumKind::Ir if vib.has_ir_intensities() => "IR Inten (km/mol)",
            SpectrumKind::Ir => "Rel. Intensity",
        };
        texts.push(PlotText { x: px0 + pw * 0.5, y: h - 10.0, size: 11.5, bold: true, anchor: PlotTextAnchor::Middle, color: 0x334155, text: x_title.into() });
        texts.push(PlotText { x: 16.0, y: py0 - 10.0, size: 11.0, bold: true, anchor: PlotTextAnchor::Start, color: 0x334155, text: y_title.into() });

        let mut sticks = Vec::new();
        if self.spectra.show_sticks {
            let base_y = val_to_y(0.0);
            for (i, m) in vib.modes.iter().enumerate() {
                let f = m.freq_cm1 * sf;
                if f <= 0.0 { continue; }
                let x = nu_to_x(f);
                let y = val_to_y(vib.mode_intensity(m, kind));
                let sel = self.vib.mode == Some(i);
                sticks.push(PlotLine {
                    x0: x,
                    y0: base_y,
                    x1: x,
                    y1: y,
                    width: if sel { 2.2 } else { 1.0 },
                    color: if sel { 0xf59e0b } else { 0x94a3b8 },
                });
            }
        }

        let curve = raw.iter().map(|&(nu, inten)| (nu_to_x(nu), val_to_y(inten))).collect();
        let marker = self.vib.mode.and_then(|idx| {
            let f = vib.modes[idx].freq_cm1 * sf;
            (f > 0.0).then(|| (nu_to_x(f), val_to_y(vib.spectrum_intensity_at(kind, f, fwhm, sf)), 4.5, 0xf59e0b, 0x92400e))
        });

        Some(PlotDoc {
            width: w,
            height: h,
            plot_rect: (px0, py0, pw, ph),
            title,
            subtitle,
            grid_lines,
            sticks,
            color_strips: Vec::new(),
            curve,
            curve_color: 0x2563eb,
            curve_width: 1.8,
            marker,
            texts,
        })
    }

    pub(crate) fn click_spectra(&mut self) -> bool {
        let scale = self.spectra_scale();
        let lay = self.spectra_layout(self.spectra.win.size.0, self.spectra.win.size.1, scale);
        let mouse = self.spectra.win.mouse;
        let btn_rects = [
            lay.ir_r,
            lay.raman_r,
            lay.grid_r,
            lay.sticks_r,
            lay.mode_r,
            lay.png_r,
            lay.csv_r,
        ];
        if let Some(idx) = btn_rects.iter().position(|&r| rect::contains(r, mouse)) {
            if !self.spectra_enabled_mask()[idx] {
                return false;
            }
            self.spectra.win.btn_focus = None;
            return self.trigger_spectra_button(idx);
        }
        if rect::contains(lay.plot_r, mouse) {
            let (nu_min, nu_max) = self.spectra_wavenumber_range();
            let frac = ((mouse.0 - lay.plot_r.0 as f32) / lay.plot_r.2.max(1) as f32).clamp(0.0, 1.0);
            let clicked_nu = nu_min + frac * (nu_max - nu_min);
            let sf = self.vib.scale_factor;
            let best = self.vib.vibrations.as_ref().and_then(|v| {
                v.modes.iter().enumerate()
                    .filter(|(_, m)| m.freq_cm1 * sf > 0.0)
                    .min_by(|(_, a), (_, b)| (a.freq_cm1 * sf - clicked_nu).abs().total_cmp(&(b.freq_cm1 * sf - clicked_nu).abs()))
                    .map(|(i, _)| i)
            });
            if let Some(idx) = best {
                self.select_vib_mode(idx);
                return true;
            }
        }
        false
    }

    pub(crate) fn draw_spectra(&mut self) {
        let Some(mut surf) = self.spectra.win.surface.take() else { return };
        if let Some(sz) = SubWindow::render_into(self.spectra.win.window.as_ref(), &mut surf, |c, s| self.paint_spectra(c, s)) {
            self.spectra.win.size = sz;
        }
        self.spectra.win.surface = Some(surf);
    }
}
