//! Cửa sổ phổ hồng ngoại IR (Absorbance / Transmittance, mở rộng Lorentzian).

use super::{App, SubWindow};
use crate::io::trajectory::Program;
use crate::render::Canvas;
use crate::ui::{
    rect,
    widgets::{ToolbarButton, TooltipSpec},
    IrLayout,
};
use std::time::Instant;

impl App {
    pub(crate) fn ir_scale(&self) -> i32 {
        self.ir.win.scale()
    }

    pub(crate) fn ir_layout(&self, w: i32, h: i32, scale: i32) -> IrLayout {
        let header_h = 46 * scale;
        let btn_h = 22 * scale;
        let btn_y = 12 * scale;
        let gap = 6 * scale;
        let csv_w = 38 * scale;
        let png_w = 38 * scale;
        let mode_w = 68 * scale;
        let sticks_w = 56 * scale;
        let grid_w = 42 * scale;
        let csv_r = (w - 12 * scale - csv_w, btn_y, csv_w, btn_h);
        let png_r = (csv_r.0 - gap - png_w, btn_y, png_w, btn_h);
        let mode_r = (png_r.0 - gap - mode_w, btn_y, mode_w, btn_h);
        let sticks_r = (mode_r.0 - gap - sticks_w, btn_y, sticks_w, btn_h);
        let grid_r = (sticks_r.0 - gap - grid_w, btn_y, grid_w, btn_h);
        let left = 72 * scale;
        let right = 24 * scale;
        let top = header_h + 24 * scale;
        let bottom = 42 * scale;
        let plot_r = (left, top, (w - left - right).max(80 * scale), (h - top - bottom).max(80 * scale));
        IrLayout { plot_r, grid_r, sticks_r, mode_r, png_r, csv_r }
    }

    pub(crate) fn ir_toolbar_buttons(&self, lay: &IrLayout) -> [ToolbarButton<'_>; 5] {
        [
            ToolbarButton {
                rect: lay.grid_r,
                label: "Grid",
                active: self.ir.show_grid,
                tooltip: TooltipSpec {
                    title: "Toggle grid",
                    shortcut: "G",
                    desc: "Show or hide background plot grid lines.",
                },
            },
            ToolbarButton {
                rect: lay.sticks_r,
                label: "Sticks",
                active: self.ir.show_sticks,
                tooltip: TooltipSpec {
                    title: "Stick spectrum",
                    shortcut: "S",
                    desc: "Show or hide vertical peak intensity sticks.",
                },
            },
            ToolbarButton {
                rect: lay.mode_r,
                label: if self.ir.transmittance { "Trans %" } else { "Absorb" },
                active: self.ir.transmittance,
                tooltip: TooltipSpec {
                    title: "Spectrum mode",
                    shortcut: "",
                    desc: "Switch between Absorbance and Transmittance %.",
                },
            },
            ToolbarButton {
                rect: lay.png_r,
                label: "PNG",
                active: false,
                tooltip: TooltipSpec {
                    title: "Export PNG",
                    shortcut: "P",
                    desc: "Save the IR spectrum chart as a PNG image.",
                },
            },
            ToolbarButton {
                rect: lay.csv_r,
                label: "CSV",
                active: false,
                tooltip: TooltipSpec {
                    title: "Export CSV",
                    shortcut: "C",
                    desc: "Save frequencies and IR intensities to CSV.",
                },
            },
        ]
    }

    pub(crate) fn update_ir_toolbar_hover(&mut self) -> bool {
        self.update_ir_toolbar_hover_at(Instant::now())
    }

    pub(crate) fn update_ir_toolbar_hover_at(&mut self, now: Instant) -> bool {
        let scale = self.ir_scale();
        let lay = self.ir_layout(self.ir.win.size.0, self.ir.win.size.1, scale);
        let grid = self.ir.show_grid;
        let sticks = self.ir.show_sticks;
        let trans = self.ir.transmittance;
        let mode_lbl = if trans { "Trans %" } else { "Absorb" };
        let btns = [
            ToolbarButton { rect: lay.grid_r, label: "Grid", active: grid, tooltip: TooltipSpec { title: "Toggle grid", shortcut: "G", desc: "Show or hide background plot grid lines." } },
            ToolbarButton { rect: lay.sticks_r, label: "Sticks", active: sticks, tooltip: TooltipSpec { title: "Stick spectrum", shortcut: "S", desc: "Show or hide vertical peak intensity sticks." } },
            ToolbarButton { rect: lay.mode_r, label: mode_lbl, active: trans, tooltip: TooltipSpec { title: "Spectrum mode", shortcut: "", desc: "Switch between Absorbance and Transmittance %." } },
            ToolbarButton { rect: lay.png_r, label: "PNG", active: false, tooltip: TooltipSpec { title: "Export PNG", shortcut: "P", desc: "Save the IR spectrum chart as a PNG image." } },
            ToolbarButton { rect: lay.csv_r, label: "CSV", active: false, tooltip: TooltipSpec { title: "Export CSV", shortcut: "C", desc: "Save frequencies and IR intensities to CSV." } },
        ];
        self.ir.win.update_toolbar_hover_at(&btns, now)
    }

    pub(crate) fn trigger_ir_button(&mut self, idx: usize) -> bool {
        match idx {
            0 => {
                self.ir.show_grid = !self.ir.show_grid;
                true
            }
            1 => {
                self.ir.show_sticks = !self.ir.show_sticks;
                true
            }
            2 => {
                self.ir.transmittance = !self.ir.transmittance;
                true
            }
            3 => {
                self.export_ir_png();
                true
            }
            4 => {
                self.export_vibrations_csv();
                true
            }
            _ => false,
        }
    }

    pub(crate) fn ir_wavenumber_range(&self) -> (f32, f32) {
        let sf = self.vib.scale_factor;
        let max_f = self.vib.vibrations.as_ref()
            .map(|v| v.modes.iter().map(|m| m.freq_cm1 * sf).fold(0.0f32, f32::max))
            .unwrap_or(4000.0);
        let hi = (((max_f + 200.0) / 500.0).ceil() * 500.0).max(4000.0);
        (0.0, hi)
    }

    pub(crate) fn paint_ir(&self, canvas: &mut Canvas, scale: i32) {
        let (w, h) = (canvas.w, canvas.h);
        let lay = self.ir_layout(w, h, scale);
        let plot_r = lay.plot_r;
        canvas.rect(0, 0, w, 46 * scale, 0xf8fafc, 0xcbd5e1, 1.0);

        let Some(vib) = &self.vib.vibrations else {
            canvas.text(12 * scale, 16 * scale, "No IR spectrum data", 0x475569, scale);
            return;
        };
        let sf = self.vib.scale_factor;
        let prog = match vib.program { Program::Gaussian => "Gaussian", Program::Orca => "ORCA", _ => "" };
        let title = if (sf - 1.0).abs() > 1e-4 {
            format!("{prog} IR Spectrum (x{sf:.4}, FWHM 24 cm-1)")
        } else {
            format!("{prog} IR Spectrum (FWHM 24 cm-1)")
        };
        canvas.text(12 * scale, 8 * scale, &title, 0x0f172a, scale);
        let subtitle = if let Some(idx) = self.vib.mode {
            let m = &vib.modes[idx];
            let ir_s = m.ir_intensity.map(|v| format!(" | IR={v:.1} km/mol")).unwrap_or_default();
            format!("Mode #{}: {:.1} cm-1 ({}){}", m.index, m.freq_cm1 * sf, m.symmetry, ir_s)
        } else {
            "Click any peak to animate mode".to_string()
        };
        canvas.text(12 * scale, 26 * scale, &subtitle, 0x334155, scale);

        let toolbar_btns = self.ir_toolbar_buttons(&lay);
        self.ir.win.paint_toolbar(canvas, &toolbar_btns, scale);

        canvas.rect(plot_r.0, plot_r.1, plot_r.2, plot_r.3, 0xffffff, 0x94a3b8, 1.0);

        let (nu_min, nu_max) = self.ir_wavenumber_range();
        let fwhm = 24.0f32;
        let samples = plot_r.2.max(200) as usize;
        let mut curve: Vec<(f32, f32)> = Vec::with_capacity(samples + 1);
        let mut y_max = vib.modes.iter()
            .filter(|m| m.freq_cm1 * sf > 0.0)
            .map(|m| vib.ir_intensity_at(m.freq_cm1 * sf, fwhm, sf))
            .fold(0.0f32, f32::max);
        for s in 0..=samples {
            let frac = s as f32 / samples as f32;
            // Trục số sóng chuẩn hóa học: cao bên trái (4000) -> thấp bên phải (0)
            let nu = nu_max - frac * (nu_max - nu_min);
            let inten = vib.ir_intensity_at(nu, fwhm, sf);
            y_max = y_max.max(inten);
            curve.push((nu, inten));
        }
        let y_scale_max = (y_max * 1.12).max(1.0);

        let nu_to_x = |nu: f32| -> f32 {
            let frac = ((nu_max - nu) / (nu_max - nu_min)).clamp(0.0, 1.0);
            plot_r.0 as f32 + frac * plot_r.2 as f32
        };
        let val_to_y = |inten: f32| -> f32 {
            let frac = (inten / y_scale_max).clamp(0.0, 1.0);
            if self.ir.transmittance {
                // Transmittance: nền 100% ở trên, đỉnh chỉa xuống dưới (tối đa 88% hấp thụ)
                plot_r.1 as f32 + (0.06 + frac * 0.88) * plot_r.3 as f32
            } else {
                // Absorption: nền 0 ở dưới, đỉnh chỉa lên trên
                plot_r.1 as f32 + plot_r.3 as f32 - frac * plot_r.3 as f32
            }
        };

        // Lưới ngang (hoặc vạch chia ngắn khi ẩn lưới) + nhãn trục Y
        for k in 0..=4 {
            let frac = k as f32 / 4.0;
            let py = plot_r.1 + plot_r.3 - (frac * plot_r.3 as f32).round() as i32;
            if k > 0 && k < 4 {
                if self.ir.show_grid {
                    canvas.line_2d(
                        ((plot_r.0 + 1) as f32, py as f32),
                        ((plot_r.0 + plot_r.2 - 1) as f32, py as f32),
                        scale as f32,
                        0xe2e8f0,
                    );
                } else {
                    canvas.line_2d(
                        ((plot_r.0 - 4 * scale) as f32, py as f32),
                        (plot_r.0 as f32, py as f32),
                        scale as f32,
                        0x64748b,
                    );
                }
            }
            let lbl = if self.ir.transmittance {
                format!("{:.0}%", frac * 100.0)
            } else {
                format!("{:.0}", frac * y_scale_max)
            };
            let tw = lbl.chars().count() as i32 * 8 * scale;
            canvas.text((plot_r.0 - 6 * scale - tw).max(4), py - 4 * scale, &lbl, 0x475569, scale);
        }

        // Nhãn trục X (bội của 500 cm⁻¹) + lưới dọc hoặc vạch chia ngắn
        let mut nu = nu_min;
        while nu <= nu_max + 1.0 {
            let px = nu_to_x(nu) as i32;
            if nu > nu_min && nu < nu_max {
                if self.ir.show_grid {
                    canvas.line_2d(
                        (px as f32, (plot_r.1 + 1) as f32),
                        (px as f32, (plot_r.1 + plot_r.3 - 1) as f32),
                        scale as f32,
                        0xf1f5f9,
                    );
                } else {
                    canvas.line_2d(
                        (px as f32, (plot_r.1 + plot_r.3) as f32),
                        (px as f32, (plot_r.1 + plot_r.3 + 4 * scale) as f32),
                        scale as f32,
                        0x64748b,
                    );
                }
            }
            let lbl = format!("{:.0}", nu);
            let tw = lbl.chars().count() as i32 * 8 * scale;
            canvas.text(px - tw / 2, plot_r.1 + plot_r.3 + 6 * scale, &lbl, 0x475569, scale);
            nu += 500.0;
        }
        let x_title = "Wavenumber (cm-1)";
        let x_tw = x_title.len() as i32 * 8 * scale;
        canvas.text(plot_r.0 + (plot_r.2 - x_tw) / 2, h - 14 * scale, x_title, 0x334155, scale);
        let y_title = if self.ir.transmittance {
            "Transmittance (%)"
        } else if vib.has_ir_intensities() {
            "IR Inten (km/mol)"
        } else {
            "Rel. Intensity"
        };
        canvas.text(8 * scale, plot_r.1 - 18 * scale, y_title, 0x334155, scale);

        // Vạch phổ dọc (stick spectrum) cho từng mode dương (có thể ẩn qua nút Sticks)
        if self.ir.show_sticks {
            let base_y = val_to_y(0.0);
            for (i, m) in vib.modes.iter().enumerate() {
                let f = m.freq_cm1 * sf;
                if f <= 0.0 { continue; }
                let inten = m.ir_intensity.unwrap_or(1.0).max(0.0);
                let x = nu_to_x(f);
                let y = val_to_y(inten);
                let selected = self.vib.mode == Some(i);
                let (col, lw) = if selected { (0xf59e0b, 2.5 * scale as f32) } else { (0x94a3b8, scale as f32) };
                canvas.line_2d((x, base_y), (x, y), lw, col);
            }
        }

        // Đường phổ Lorentzian liên tục
        let pts: Vec<(f32, f32)> = curve.iter().map(|&(nu, inten)| (nu_to_x(nu), val_to_y(inten))).collect();
        for seg in pts.windows(2) {
            canvas.line_2d(seg[0], seg[1], 1.8 * scale as f32, 0x2563eb);
        }

        // Chấm cam nổi bật tại mode đang chọn
        if let Some(idx) = self.vib.mode {
            let f = vib.modes[idx].freq_cm1 * sf;
            if f > 0.0 {
                let x = nu_to_x(f);
                let y = val_to_y(vib.ir_intensity_at(f, fwhm, sf));
                canvas.circle_2d(x, y, 5.0 * scale as f32, 0xf59e0b, 0x92400e);
            }
        }
        self.ir.win.paint_toolbar_tooltip(canvas, &toolbar_btns, scale);
    }


    pub(crate) fn click_ir(&mut self) -> bool {
        let scale = self.ir_scale();
        let lay = self.ir_layout(self.ir.win.size.0, self.ir.win.size.1, scale);
        let mouse = self.ir.win.mouse;
        let btn_rects = [lay.grid_r, lay.sticks_r, lay.mode_r, lay.png_r, lay.csv_r];
        if let Some(idx) = btn_rects.iter().position(|&r| rect::contains(r, mouse)) {
            self.ir.win.btn_focus = None;
            return self.trigger_ir_button(idx);
        }
        if rect::contains(lay.plot_r, mouse) {
            let (nu_min, nu_max) = self.ir_wavenumber_range();
            let frac = ((mouse.0 - lay.plot_r.0 as f32) / lay.plot_r.2.max(1) as f32).clamp(0.0, 1.0);
            let clicked_nu = nu_max - frac * (nu_max - nu_min);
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

    pub(crate) fn draw_ir(&mut self) {
        let Some(mut surf) = self.ir.win.surface.take() else { return };
        if let Some(sz) = SubWindow::render_into(self.ir.win.window.as_ref(), &mut surf, |c, s| self.paint_ir(c, s)) {
            self.ir.win.size = sz;
        }
        self.ir.win.surface = Some(surf);
    }

}
