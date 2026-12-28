//! Split-pane UV-Vis / ECD spectrum chart and scrollable excited-state transitions window.

use super::{App, SubWindow};
use crate::io::export::{PlotDoc, PlotLine, PlotText, PlotTextAnchor};
use crate::io::trajectory::Program;
use crate::io::uvvis::{OpticalAxis, OpticalKind, SpinFilter, UvVisSpectrum, EV_TO_NM};
use crate::render::Canvas;
use crate::ui::{
    px, rect,
    widgets::{draw_export_icon, ToolbarButton, TooltipSpec},
    ScrollbarGeometry, TextInput, UvVisLayout, VerticalScrollbar,
};
use std::time::Instant;
use winit::keyboard::{Key, NamedKey};

impl App {
    pub(crate) fn toggle_uvvis(&mut self) {
        if self.uvvis.spectrum.is_none() {
            let loaded = self
                .mol
                .analysis_path
                .as_deref()
                .or(self.mol.source_path.as_deref())
                .and_then(UvVisSpectrum::from_file);
            let Some(spec) = loaded else {
                self.message = "No TD-DFT / UV-Vis optical data found in this file".into();
                return;
            };
            self.uvvis.kind = OpticalKind::UvVis;
            self.uvvis.axis = if spec.is_dielectric() {
                OpticalAxis::Ev
            } else {
                OpticalAxis::Nm
            };
            self.uvvis.spin = SpinFilter::All;
            self.uvvis.selected = None;
            self.uvvis.hover_row = None;
            self.uvvis.scroll = 0;
            self.uvvis.fwhm_input = None;
            self.uvvis.spectrum = Some(spec);
            self.uvvis.want = true;
            return;
        }
        self.uvvis.want = !self.uvvis.want;
    }

    pub(crate) fn uvvis_scale(&self) -> f32 {
        self.uvvis.win.scale()
    }

    pub(crate) fn uvvis_window_title(&self) -> String {
        let prog = match self.uvvis.spectrum.as_ref().map(|s| s.program) {
            Some(Program::Gaussian) => "Gaussian ",
            Some(Program::Orca) => "ORCA ",
            Some(Program::Vasp) => "VASP ",
            _ => "",
        };
        if self.uvvis.spectrum.as_ref().is_some_and(UvVisSpectrum::is_dielectric) {
            format!("CMDView — {prog}Optical Spectrum ({})", self.uvvis.vasp_mode.label())
        } else {
            format!("CMDView — {prog}{} Spectrum", self.uvvis.kind.label())
        }
    }

    pub(crate) fn has_ecd(&self) -> bool {
        self.uvvis.spectrum.as_ref().is_some_and(UvVisSpectrum::has_ecd)
    }

    pub(crate) fn set_optical_kind(&mut self, kind: OpticalKind) -> bool {
        if kind == OpticalKind::Ecd && !self.has_ecd() {
            return false;
        }
        if self.uvvis.kind == kind {
            return false;
        }
        self.uvvis.kind = kind;
        let title = self.uvvis_window_title();
        self.uvvis.win.set_title(&title);
        true
    }

    pub(crate) fn commit_uvvis_fwhm(&mut self) {
        if let Some(inp) = self.uvvis.fwhm_input.take() {
            if let Ok(v) = inp.text.trim().parse::<f32>() {
                if v.is_finite() && v > 0.0 {
                    self.uvvis.fwhm_ev = v.clamp(0.05, 2.00);
                }
            }
        }
    }

    pub(crate) fn handle_uvvis_fwhm_key(&mut self, key: &Key) -> bool {
        let Some(input) = self.uvvis.fwhm_input.as_mut() else {
            return false;
        };
        match key.as_ref() {
            Key::Named(NamedKey::Enter) => self.commit_uvvis_fwhm(),
            Key::Named(NamedKey::Escape) => {
                self.uvvis.fwhm_input = None;
            }
            _ => {
                input.handle_key(key, self.input.mods);
            }
        }
        true
    }

    pub(crate) fn uvvis_filtered_indices(&self) -> Vec<usize> {
        let Some(spec) = &self.uvvis.spectrum else {
            return vec![];
        };
        let states = spec.states();
        if spec.is_dielectric() {
            (0..states.len()).collect()
        } else {
            states
                .iter()
                .enumerate()
                .filter(|(_, s)| self.uvvis.spin.matches(s.multiplicity))
                .map(|(i, _)| i)
                .collect()
        }
    }

    pub(crate) fn uvvis_visible_rows(&self) -> usize {
        let scale = self.uvvis_scale();
        let lay = self.uvvis_layout(self.uvvis.win.size.0, self.uvvis.win.size.1, scale);
        ((self.uvvis.win.size.1 - lay.table_top).max(0) / lay.row_h.max(1)) as usize
    }

    pub(crate) fn uvvis_layout(&self, w: i32, h: i32, scale: f32) -> UvVisLayout {
        let header_h = px(68, scale);
        let btn_h = px(22, scale);
        let btn_y = px(40, scale);
        let gap = px(6, scale);

        // Left group: UV-Vis | ECD | Axis | Broadening/Mode | Spin/Pol | FWHM(-, box, +)
        let uv_r = (px(12, scale), btn_y, px(52, scale), btn_h);
        let ecd_r = (uv_r.0 + uv_r.2 + px(4, scale), btn_y, px(38, scale), btn_h);
        let axis_r = (ecd_r.0 + ecd_r.2 + px(8, scale), btn_y, px(32, scale), btn_h);
        let aux_a_r = (axis_r.0 + axis_r.2 + gap, btn_y, px(56, scale), btn_h);
        let aux_b_r = (aux_a_r.0 + aux_a_r.2 + gap, btn_y, px(54, scale), btn_h);
        let minus_r = (aux_b_r.0 + aux_b_r.2 + gap, btn_y, px(20, scale), btn_h);
        let fwhm_r = (minus_r.0 + minus_r.2 + px(2, scale), btn_y, px(44, scale), btn_h);
        let plus_r = (fwhm_r.0 + fwhm_r.2 + px(2, scale), btn_y, px(20, scale), btn_h);

        // Right group: Grid | Sticks | Export icon | CSV
        let csv_w = px(38, scale);
        let png_w = px(28, scale);
        let sticks_w = px(48, scale);
        let grid_w = px(42, scale);
        let csv_r = (w - px(12, scale) - csv_w, btn_y, csv_w, btn_h);
        let png_r = (csv_r.0 - gap - png_w, btn_y, png_w, btn_h);
        let sticks_r = (png_r.0 - gap - sticks_w, btn_y, sticks_w, btn_h);
        let grid_r = (sticks_r.0 - gap - grid_w, btn_y, grid_w, btn_h);

        // Split pane: ~56% spectrum plot on top, ~44% excited-state table below
        let body_h = (h - header_h).max(px(160, scale));
        let plot_area_h = ((body_h as f32 * 0.56).round() as i32).max(px(120, scale));
        let left = px(76, scale);
        let right = px(22, scale);
        let plot_top = header_h + px(22, scale);
        let plot_bottom = header_h + plot_area_h - px(36, scale);
        let plot_r = (
            left,
            plot_top,
            (w - left - right).max(px(80, scale)),
            (plot_bottom - plot_top).max(px(64, scale)),
        );
        let table_hdr_y = header_h + plot_area_h;
        let table_top = table_hdr_y + px(20, scale);
        let row_h = px(20, scale);

        UvVisLayout {
            plot_r,
            uv_r,
            ecd_r,
            axis_r,
            aux_a_r,
            aux_b_r,
            minus_r,
            fwhm_r,
            plus_r,
            grid_r,
            sticks_r,
            png_r,
            csv_r,
            table_hdr_y,
            table_top,
            row_h,
        }
    }

    pub(crate) fn uvvis_toolbar_buttons(&self, lay: &UvVisLayout) -> [ToolbarButton<'static>; 11] {
        let is_diel = self.uvvis.spectrum.as_ref().is_some_and(UvVisSpectrum::is_dielectric);
        let has_ecd = self.has_ecd();
        let has_mixed = self.uvvis.spectrum.as_ref().is_some_and(UvVisSpectrum::has_mixed_spin);
        let is_uv = self.uvvis.kind == OpticalKind::UvVis;

        let ecd_tip = if has_ecd {
            TooltipSpec {
                title: "ECD spectrum",
                shortcut: "D",
                desc: "Plot Electronic Circular Dichroism (rotatory strengths).",
            }
        } else {
            TooltipSpec {
                title: "ECD spectrum (unavailable)",
                shortcut: "",
                desc: "No CD rotatory strengths found in this output file.",
            }
        };

        let (aux_a_lbl, aux_a_tip) = if is_diel {
            (
                self.uvvis.vasp_mode.label(),
                TooltipSpec {
                    title: "Optical quantity",
                    shortcut: "Q",
                    desc: "Cycle Absorption coefficient, Imaginary eps2, and Real eps1.",
                },
            )
        } else {
            (
                self.uvvis.broadening.label(),
                TooltipSpec {
                    title: "Line shape",
                    shortcut: "L",
                    desc: "Switch between Gaussian and Lorentzian broadening.",
                },
            )
        };

        let (aux_b_lbl, aux_b_en, aux_b_tip) = if is_diel {
            (
                self.uvvis.pol.label(),
                true,
                TooltipSpec {
                    title: "Polarization",
                    shortcut: "R",
                    desc: "Cycle isotropic average and XX, YY, ZZ tensor components.",
                },
            )
        } else if has_mixed {
            (
                self.uvvis.spin.label(),
                true,
                TooltipSpec {
                    title: "Spin filter",
                    shortcut: "F",
                    desc: "Filter All, Singlet, or Triplet excited states.",
                },
            )
        } else {
            (
                self.uvvis.spin.label(),
                false,
                TooltipSpec {
                    title: "Spin filter (single spin)",
                    shortcut: "",
                    desc: "All excited states in this file have the same spin multiplicity.",
                },
            )
        };

        let fwhm_en = !is_diel;
        let fwhm_minus_tip = if fwhm_en {
            TooltipSpec {
                title: "Narrower FWHM",
                shortcut: "[",
                desc: "Decrease peak broadening width (eV).",
            }
        } else {
            TooltipSpec {
                title: "FWHM (discrete only)",
                shortcut: "",
                desc: "Broadening applies to discrete molecular transitions only.",
            }
        };
        let fwhm_plus_tip = if fwhm_en {
            TooltipSpec {
                title: "Wider FWHM",
                shortcut: "]",
                desc: "Increase peak broadening width (eV).",
            }
        } else {
            TooltipSpec {
                title: "FWHM (discrete only)",
                shortcut: "",
                desc: "Broadening applies to discrete molecular transitions only.",
            }
        };

        [
            ToolbarButton {
                rect: lay.uv_r,
                label: "UV-Vis",
                active: is_uv,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "UV-Vis spectrum",
                    shortcut: "U",
                    desc: "Plot electronic absorption spectrum.",
                },
            },
            ToolbarButton {
                rect: lay.ecd_r,
                label: "ECD",
                active: self.uvvis.kind == OpticalKind::Ecd,
                enabled: has_ecd,
                tooltip: ecd_tip,
            },
            ToolbarButton {
                rect: lay.axis_r,
                label: self.uvvis.axis.label(),
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "X-axis unit",
                    shortcut: "X",
                    desc: "Switch between wavelength (nm) and photon energy (eV).",
                },
            },
            ToolbarButton {
                rect: lay.aux_a_r,
                label: aux_a_lbl,
                active: false,
                enabled: true,
                tooltip: aux_a_tip,
            },
            ToolbarButton {
                rect: lay.aux_b_r,
                label: aux_b_lbl,
                active: is_diel && self.uvvis.pol != crate::io::uvvis::Polarization::Iso
                    || (!is_diel && self.uvvis.spin != SpinFilter::All),
                enabled: aux_b_en,
                tooltip: aux_b_tip,
            },
            ToolbarButton {
                rect: lay.minus_r,
                label: "-",
                active: false,
                enabled: fwhm_en,
                tooltip: fwhm_minus_tip,
            },
            ToolbarButton {
                rect: lay.plus_r,
                label: "+",
                active: false,
                enabled: fwhm_en,
                tooltip: fwhm_plus_tip,
            },
            ToolbarButton {
                rect: lay.grid_r,
                label: "Grid",
                active: self.uvvis.show_grid,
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
                active: self.uvvis.show_sticks,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Transition sticks",
                    shortcut: "S",
                    desc: "Show or hide vertical transition strength sticks.",
                },
            },
            ToolbarButton {
                rect: lay.png_r,
                label: "",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Export spectrum",
                    shortcut: "P",
                    desc: "Export the UV-Vis / ECD spectrum chart to PNG, SVG, EPS, or glTF (.glb).",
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
                    desc: "Save excited states or optical spectrum data to CSV.",
                },
            },
        ]
    }

    pub(crate) fn uvvis_enabled_mask(&self) -> [bool; 11] {
        let lay = self.uvvis_layout(self.uvvis.win.size.0, self.uvvis.win.size.1, self.uvvis_scale());
        let btns = self.uvvis_toolbar_buttons(&lay);
        std::array::from_fn(|i| btns[i].enabled)
    }

    pub(crate) fn update_uvvis_toolbar_hover(&mut self) -> bool {
        self.update_uvvis_toolbar_hover_at(Instant::now())
    }

    pub(crate) fn update_uvvis_toolbar_hover_at(&mut self, now: Instant) -> bool {
        let scale = self.uvvis_scale();
        let lay = self.uvvis_layout(self.uvvis.win.size.0, self.uvvis.win.size.1, scale);
        let btns = self.uvvis_toolbar_buttons(&lay);
        self.uvvis.win.update_toolbar_hover_at(&btns, now)
    }

    pub(crate) fn trigger_uvvis_button(&mut self, idx: usize) -> bool {
        let is_diel = self.uvvis.spectrum.as_ref().is_some_and(UvVisSpectrum::is_dielectric);
        match idx {
            0 => self.set_optical_kind(OpticalKind::UvVis),
            1 => self.set_optical_kind(OpticalKind::Ecd),
            2 => {
                self.uvvis.axis = self.uvvis.axis.next();
                true
            }
            3 => {
                if is_diel {
                    self.uvvis.vasp_mode = self.uvvis.vasp_mode.next();
                    let title = self.uvvis_window_title();
                    self.uvvis.win.set_title(&title);
                } else {
                    self.uvvis.broadening = self.uvvis.broadening.next();
                }
                true
            }
            4 => {
                if is_diel {
                    self.uvvis.pol = self.uvvis.pol.next();
                    true
                } else if self.uvvis.spectrum.as_ref().is_some_and(UvVisSpectrum::has_mixed_spin) {
                    self.uvvis.spin = self.uvvis.spin.next();
                    self.uvvis.scroll = 0;
                    self.uvvis.selected = None;
                    true
                } else {
                    false
                }
            }
            5 if !is_diel => {
                self.uvvis.fwhm_input = None;
                self.uvvis.fwhm_ev = (self.uvvis.fwhm_ev - 0.05).clamp(0.05, 2.00);
                true
            }
            6 if !is_diel => {
                self.uvvis.fwhm_input = None;
                self.uvvis.fwhm_ev = (self.uvvis.fwhm_ev + 0.05).clamp(0.05, 2.00);
                true
            }
            7 => {
                self.uvvis.show_grid = !self.uvvis.show_grid;
                true
            }
            8 => {
                self.uvvis.show_sticks = !self.uvvis.show_sticks;
                true
            }
            9 => {
                self.export_uvvis_png();
                true
            }
            10 => {
                self.export_uvvis_csv();
                true
            }
            _ => false,
        }
    }

    pub(crate) fn select_uvvis_row(&mut self, filtered_pos: usize) {
        let filtered = self.uvvis_filtered_indices();
        let Some(&state_idx) = filtered.get(filtered_pos) else {
            return;
        };
        self.uvvis.selected = Some(state_idx);
        let visible = self.uvvis_visible_rows();
        if visible > 0 {
            if filtered_pos < self.uvvis.scroll {
                self.uvvis.scroll = filtered_pos;
            } else if filtered_pos >= self.uvvis.scroll + visible {
                self.uvvis.scroll = filtered_pos + 1 - visible;
            }
        }
    }

    pub(crate) fn uvvis_scrollbar(&self, w: i32, h: i32, scale: f32) -> Option<ScrollbarGeometry> {
        let total = self.uvvis_filtered_indices().len();
        let lay = self.uvvis_layout(w, h, scale);
        let visible = ((h - lay.table_top).max(0) / lay.row_h.max(1)) as usize;
        VerticalScrollbar::layout_edge(w, h, lay.table_top, scale, total, visible, self.uvvis.scroll)
    }

    pub(crate) fn uvvis_mouse_down(&mut self) -> bool {
        let (w, h) = self.uvvis.win.size;
        let scale = self.uvvis_scale();
        let lay = self.uvvis_layout(w, h, scale);
        let mouse = self.uvvis.win.mouse;
        if let Some(sb) = self.uvvis_scrollbar(w, h, scale) {
            if VerticalScrollbar::mouse_down(sb, mouse, &mut self.uvvis.scrollbar, &mut self.uvvis.scroll) {
                return true;
            }
        }
        let is_diel = self.uvvis.spectrum.as_ref().is_some_and(UvVisSpectrum::is_dielectric);
        if !is_diel && rect::contains(lay.fwhm_r, mouse) {
            let just_opened = self.uvvis.fwhm_input.is_none();
            let cur = format!("{:.2}", self.uvvis.fwhm_ev);
            let inp = self.uvvis.fwhm_input.get_or_insert_with(|| TextInput::new_selected(cur, true, 6));
            inp.mouse_down(mouse.0, lay.fwhm_r.0, scale, just_opened);
            return true;
        }
        false
    }

    pub(crate) fn uvvis_mouse_move(&mut self) -> bool {
        let (w, h) = self.uvvis.win.size;
        let scale = self.uvvis_scale();
        let lay = self.uvvis_layout(w, h, scale);
        let mx = self.uvvis.win.mouse.0;
        if self.uvvis.scrollbar.dragging {
            if let Some(sb) = self.uvvis_scrollbar(w, h, scale) {
                return VerticalScrollbar::mouse_move(
                    sb,
                    self.uvvis.win.mouse.1,
                    &self.uvvis.scrollbar,
                    &mut self.uvvis.scroll,
                );
            }
        }
        if let Some(inp) = self.uvvis.fwhm_input.as_mut() {
            if inp.dragging {
                return inp.mouse_move(mx, lay.fwhm_r.0, scale);
            }
        }
        let mut redraw = self.update_uvvis_toolbar_hover();
        let my = self.uvvis.win.mouse.1 as i32;
        let over_sb = self.uvvis_scrollbar(w, h, scale).is_some_and(|sb| rect::contains(sb.track_r, self.uvvis.win.mouse));
        let filtered = self.uvvis_filtered_indices();
        let visible = ((h - lay.table_top).max(0) / lay.row_h.max(1)) as usize;
        let max_scroll = filtered.len().saturating_sub(visible);
        self.uvvis.scroll = self.uvvis.scroll.min(max_scroll);
        let new_hover = if !over_sb && my >= lay.table_top && !filtered.is_empty() {
            let slot = ((my - lay.table_top) / lay.row_h.max(1)) as usize;
            let idx = self.uvvis.scroll + slot;
            (slot < visible && idx < filtered.len()).then_some(idx)
        } else {
            None
        };
        if new_hover != self.uvvis.hover_row {
            self.uvvis.hover_row = new_hover;
            redraw = true;
        }
        redraw || over_sb
    }

    pub(crate) fn uvvis_mouse_up(&mut self) -> bool {
        if VerticalScrollbar::mouse_up(&mut self.uvvis.scrollbar) {
            return true;
        }
        if let Some(inp) = self.uvvis.fwhm_input.as_mut() {
            if inp.dragging {
                inp.mouse_up();
                return true;
            }
        }
        self.click_uvvis()
    }

    pub(crate) fn click_uvvis(&mut self) -> bool {
        let scale = self.uvvis_scale();
        let lay = self.uvvis_layout(self.uvvis.win.size.0, self.uvvis.win.size.1, scale);
        let mouse = self.uvvis.win.mouse;
        let is_diel = self.uvvis.spectrum.as_ref().is_some_and(UvVisSpectrum::is_dielectric);

        if !is_diel && rect::contains(lay.fwhm_r, mouse) {
            if self.uvvis.fwhm_input.is_none() {
                self.uvvis.fwhm_input = Some(TextInput::new_selected(format!("{:.2}", self.uvvis.fwhm_ev), true, 6));
            }
            return true;
        }
        let mut changed = false;
        if self.uvvis.fwhm_input.is_some() {
            self.commit_uvvis_fwhm();
            changed = true;
        }

        let btns = self.uvvis_toolbar_buttons(&lay);
        let hit_btn = btns.iter().enumerate().find(|(_, b)| rect::contains(b.rect, mouse)).map(|(i, b)| (i, b.enabled));
        if let Some((idx, enabled)) = hit_btn {
            self.uvvis.win.btn_focus = None;
            return if enabled { self.trigger_uvvis_button(idx) } else { changed };
        }

        // Click on table row selects that state
        let my = mouse.1 as i32;
        if my >= lay.table_top {
            let filtered = self.uvvis_filtered_indices();
            let visible = ((self.uvvis.win.size.1 - lay.table_top).max(0) / lay.row_h.max(1)) as usize;
            let max_scroll = filtered.len().saturating_sub(visible);
            self.uvvis.scroll = self.uvvis.scroll.min(max_scroll);
            let slot = ((my - lay.table_top) / lay.row_h.max(1)) as usize;
            let pos = self.uvvis.scroll + slot;
            if slot < visible && pos < filtered.len() {
                self.select_uvvis_row(pos);
                return true;
            }
        }

        // Click inside plot selects nearest state along X
        if rect::contains(lay.plot_r, mouse) {
            if let Some(spec) = &self.uvvis.spectrum {
                let (x_min, x_max) = spec.x_range(self.uvvis.axis, self.uvvis.spin);
                let x_span = (x_max - x_min).max(1e-6);
                let frac = ((mouse.0 as f64 - lay.plot_r.0 as f64) / lay.plot_r.2.max(1) as f64).clamp(0.0, 1.0);
                let click_x = x_min + frac * x_span;
                let filtered = self.uvvis_filtered_indices();
                let states = spec.states();
                let mut best: Option<(usize, f64)> = None;
                for (pos, &si) in filtered.iter().enumerate() {
                    let sx = match self.uvvis.axis {
                        OpticalAxis::Nm => states[si].wavelength_nm as f64,
                        OpticalAxis::Ev => states[si].energy_ev as f64,
                    };
                    let d = (sx - click_x).abs();
                    if best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((pos, d));
                    }
                }
                if let Some((pos, _)) = best {
                    self.select_uvvis_row(pos);
                    return true;
                }
            }
        }
        changed
    }

    pub(crate) fn paint_uvvis(&self, canvas: &mut Canvas, scale: f32) {
        self.paint_uvvis_ex(canvas, scale, false);
    }

    pub(crate) fn paint_uvvis_ex(&self, canvas: &mut Canvas, scale: f32, chart_only: bool) {
        let (w, h) = (canvas.w, canvas.h);
        let lay = self.uvvis_layout(w, h, scale);
        let header_h = px(68, scale);
        canvas.rect(0, 0, w, header_h, 0xf8fafc, 0xcbd5e1, 1.0);

        let Some(spec) = &self.uvvis.spectrum else {
            canvas.text(px(14, scale), px(24, scale), "No UV-Vis / ECD data loaded", 0x475569, scale);
            return;
        };

        let prog = match spec.program {
            Program::Gaussian => "Gaussian",
            Program::Orca => "ORCA",
            Program::Vasp => "VASP",
            _ => "",
        };
        let is_diel = spec.is_dielectric();
        let filtered = self.uvvis_filtered_indices();
        let states = spec.states();

        let title = if is_diel {
            format!(
                "{prog} Optical Spectrum — {} ({}, {} transitions)",
                self.uvvis.vasp_mode.y_title(),
                self.uvvis.pol.label(),
                states.len()
            )
        } else {
            format!(
                "{prog} {} Spectrum ({} states, {}, FWHM {:.2} eV)",
                self.uvvis.kind.label(),
                filtered.len(),
                self.uvvis.broadening.label(),
                self.uvvis.fwhm_ev
            )
        };
        canvas.text(px(12, scale), px(9, scale), &title, 0x0f172a, scale);

        let subtitle = if let Some(si) = self.uvvis.selected.filter(|&i| i < states.len()) {
            let st = &states[si];
            if is_diel {
                format!(
                    "Selected #{}: {:.3} eV ({:.1} nm) | Strength = {:.2}",
                    st.index, st.energy_ev, st.wavelength_nm, st.f_osc
                )
            } else if self.uvvis.kind == OpticalKind::Ecd {
                let r_s = st.rotatory.map(|r| format!("{r:+.2}")).unwrap_or_else(|| "-".into());
                format!(
                    "State #{} ({}-{}): {:.3} eV ({:.1} nm) | R = {r_s} | {}",
                    st.index, st.multiplicity.short(), st.symmetry, st.energy_ev, st.wavelength_nm, st.transition_summary()
                )
            } else {
                format!(
                    "State #{} ({}-{}): {:.3} eV ({:.1} nm) | f = {:.4} | {}",
                    st.index, st.multiplicity.short(), st.symmetry, st.energy_ev, st.wavelength_nm, st.f_osc, st.transition_summary()
                )
            }
        } else if is_diel {
            "Click a transition peak or row to inspect energy and wavelength".to_string()
        } else {
            "Click a stick or state row to inspect orbital transitions".to_string()
        };
        canvas.text(px(12, scale), px(24, scale), &subtitle, 0x334155, scale);

        // Toolbar buttons + editable FWHM box
        let toolbar_btns = self.uvvis_toolbar_buttons(&lay);
        if !chart_only {
            self.uvvis.win.paint_toolbar(canvas, &toolbar_btns, scale);
            let export_hov = self.uvvis.win.btn_hover == Some(9) || self.uvvis.win.btn_focus == Some(9);
            draw_export_icon(canvas, lay.png_r, false, export_hov, true, scale);
            if !is_diel {
                if let Some(inp) = &self.uvvis.fwhm_input {
                    inp.paint(canvas, lay.fwhm_r, scale);
                } else {
                    canvas.rect(
                        lay.fwhm_r.0, lay.fwhm_r.1, lay.fwhm_r.2, lay.fwhm_r.3,
                        0xffffff, 0x94a3b8, 1.0,
                    );
                    let ftxt = format!("{:.2}", self.uvvis.fwhm_ev);
                    canvas.text(
                        lay.fwhm_r.0 + px(5, scale),
                        lay.fwhm_r.1 + (lay.fwhm_r.3 - px(8, scale)) / 2,
                        &ftxt,
                        0x0f172a,
                        scale,
                    );
                }
            } else {
                canvas.rect(
                    lay.fwhm_r.0, lay.fwhm_r.1, lay.fwhm_r.2, lay.fwhm_r.3,
                    0xf8fafc, 0xe2e8f0, 1.0,
                );
                canvas.text(
                    lay.fwhm_r.0 + px(10, scale),
                    lay.fwhm_r.1 + (lay.fwhm_r.3 - px(8, scale)) / 2,
                    "---",
                    0x94a3b8,
                    scale,
                );
            }
        }

        // Plot rectangle (expand to full height when exporting publication chart PNG)
        let plot_r = if chart_only {
            let left = px(82, scale);
            let right = px(28, scale);
            let top = header_h + px(26, scale);
            let bottom = px(48, scale);
            (left, top, (w - left - right).max(px(80, scale)), (h - top - bottom).max(px(80, scale)))
        } else {
            lay.plot_r
        };
        canvas.rect(plot_r.0, plot_r.1, plot_r.2, plot_r.3, 0xffffff, 0x94a3b8, 1.0);

        let (x_min, x_max) = spec.x_range(self.uvvis.axis, self.uvvis.spin);
        let x_span = (x_max - x_min).max(1e-6);
        let samples = 360usize;
        let mut ys = Vec::with_capacity(samples + 1);
        let mut y_min = 0.0f64;
        let mut y_max = 0.0f64;
        for k in 0..=samples {
            let frac = k as f64 / samples as f64;
            let x = x_min + frac * x_span;
            let e_ev = match self.uvvis.axis {
                OpticalAxis::Ev => x,
                OpticalAxis::Nm => EV_TO_NM / x.max(1.0),
            };
            let y = if is_diel {
                spec.eval_dielectric(e_ev, self.uvvis.vasp_mode, self.uvvis.pol)
            } else {
                spec.eval_discrete(
                    e_ev,
                    self.uvvis.kind,
                    self.uvvis.broadening,
                    self.uvvis.fwhm_ev as f64,
                    self.uvvis.spin,
                )
            };
            if y < y_min { y_min = y; }
            if y > y_max { y_max = y; }
            ys.push(y);
        }

        let signed = (!is_diel && self.uvvis.kind == OpticalKind::Ecd)
            || (is_diel && self.uvvis.vasp_mode == crate::io::uvvis::VaspOpticalMode::EpsReal);
        if signed {
            let abs_max = y_max.abs().max(y_min.abs()).max(1e-3) * 1.12;
            y_min = -abs_max;
            y_max = abs_max;
        } else {
            y_min = 0.0;
            y_max = (y_max * 1.10).max(1e-3);
        }
        let y_span = (y_max - y_min).max(1e-9);
        let y_to_px = |y: f64| -> f32 {
            let frac = ((y - y_min) / y_span).clamp(0.0, 1.0);
            plot_r.1 as f32 + plot_r.3 as f32 - frac as f32 * plot_r.3 as f32
        };
        let x_to_px = |x: f64| -> f32 {
            let frac = ((x - x_min) / x_span).clamp(0.0, 1.0);
            plot_r.0 as f32 + frac as f32 * plot_r.2 as f32
        };

        // Horizontal grid & Y labels
        for k in 0..=4 {
            let frac = k as f64 / 4.0;
            let y_val = y_min + frac * y_span;
            let py = plot_r.1 + plot_r.3 - (frac * plot_r.3 as f64).round() as i32;
            if self.uvvis.show_grid && k > 0 && k < 4 {
                canvas.line_2d(
                    ((plot_r.0 + 1) as f32, py as f32),
                    ((plot_r.0 + plot_r.2 - 1) as f32, py as f32),
                    scale,
                    0xe2e8f0,
                );
            }
            let lbl = format_y_tick(y_val);
            let tw = Canvas::measure_text(&lbl, scale);
            canvas.text((plot_r.0 - px(6, scale) - tw).max(4), py - px(4, scale), &lbl, 0x475569, scale);
        }

        // X grid & ticks (6 ticks)
        for t in 0..=5 {
            let frac = t as f64 / 5.0;
            let x_val = x_min + frac * x_span;
            let gx = plot_r.0 + (frac * plot_r.2 as f64).round() as i32;
            if self.uvvis.show_grid && t > 0 && t < 5 {
                canvas.line_2d(
                    (gx as f32, (plot_r.1 + 1) as f32),
                    (gx as f32, (plot_r.1 + plot_r.3 - 1) as f32),
                    scale,
                    0xe2e8f0,
                );
            }
            let lbl = match self.uvvis.axis {
                OpticalAxis::Nm => format!("{x_val:.0}"),
                OpticalAxis::Ev => format!("{x_val:.1}"),
            };
            let tw = Canvas::measure_text(&lbl, scale);
            canvas.text(gx - tw / 2, plot_r.1 + plot_r.3 + px(6, scale), &lbl, 0x475569, scale);
        }

        // Visible-spectrum rainbow strip (380..750 nm) along the bottom edge of plot_r
        let strip_h = px(4, scale).max(3);
        let strip_y0 = plot_r.1 + plot_r.3 - strip_h - 1;
        for dx in 1..(plot_r.2 - 1) {
            let frac = dx as f64 / plot_r.2.max(1) as f64;
            let x = x_min + frac * x_span;
            let nm = match self.uvvis.axis {
                OpticalAxis::Nm => x,
                OpticalAxis::Ev => if x > 0.1 { EV_TO_NM / x } else { 0.0 },
            };
            if let Some(rgb) = visible_wavelength_rgb(nm) {
                let px_x = plot_r.0 + dx;
                for dy in 0..strip_h {
                    canvas.set(px_x, strip_y0 + dy, rgb);
                }
            }
        }

        // Crisp zero baseline for signed spectra (ECD / eps1)
        let zero_y = y_to_px(0.0);
        if signed {
            canvas.line_2d(
                ((plot_r.0 + 1) as f32, zero_y),
                ((plot_r.0 + plot_r.2 - 1) as f32, zero_y),
                scale,
                0x94a3b8,
            );
        }

        // Transition sticks
        if self.uvvis.show_sticks {
            let max_stick = filtered
                .iter()
                .map(|&si| match self.uvvis.kind {
                    OpticalKind::UvVis => states[si].f_osc.abs(),
                    OpticalKind::Ecd => states[si].rotatory.unwrap_or(0.0).abs(),
                })
                .fold(0.0f32, f32::max);
            if max_stick > 1e-9 {
                let stick_scale = if signed {
                    (y_max * 0.80) / max_stick as f64
                } else {
                    (y_max * 0.85) / max_stick as f64
                };
                for &si in &filtered {
                    let st = &states[si];
                    let sx_val = match self.uvvis.axis {
                        OpticalAxis::Nm => st.wavelength_nm as f64,
                        OpticalAxis::Ev => st.energy_ev as f64,
                    };
                    if sx_val < x_min || sx_val > x_max {
                        continue;
                    }
                    let val = match self.uvvis.kind {
                        OpticalKind::UvVis => st.f_osc as f64,
                        OpticalKind::Ecd => st.rotatory.unwrap_or(0.0) as f64,
                    };
                    if val.abs() < 1e-9 && self.uvvis.selected != Some(si) {
                        continue;
                    }
                    let px_x = x_to_px(sx_val);
                    let tip_y = y_to_px(val * stick_scale);
                    let is_sel = self.uvvis.selected == Some(si);
                    let col = if is_sel { 0xf59e0b } else { 0x93c5fd };
                    let thick = if is_sel { 2.2 * scale } else { 1.2 * scale };
                    canvas.line_2d((px_x, zero_y), (px_x, tip_y), thick, col);
                    if is_sel {
                        canvas.circle_2d(px_x, tip_y, 3.5 * scale, 0xf59e0b, 0xb45309);
                    }
                }
            }
        }

        // Highlight vertical guide on selected state (even for dark/triplet states with f = 0)
        if let Some(si) = self.uvvis.selected.filter(|&i| i < states.len()) {
            let sx_val = match self.uvvis.axis {
                OpticalAxis::Nm => states[si].wavelength_nm as f64,
                OpticalAxis::Ev => states[si].energy_ev as f64,
            };
            if sx_val >= x_min && sx_val <= x_max {
                let px_x = x_to_px(sx_val);
                canvas.line_2d(
                    (px_x, (plot_r.1 + 1) as f32),
                    (px_x, (plot_r.1 + plot_r.3 - 1) as f32),
                    scale,
                    0xf59e0b,
                );
            }
        }

        // Broadened / dielectric curve
        let curve_color = if !is_diel && self.uvvis.kind == OpticalKind::Ecd {
            0x7c3aed
        } else {
            0x2563eb
        };
        let mut prev: Option<(f32, f32)> = None;
        for (k, &y) in ys.iter().enumerate() {
            let frac = k as f64 / samples as f64;
            let px_x = plot_r.0 as f32 + frac as f32 * plot_r.2 as f32;
            let px_y = y_to_px(y);
            let cur = (px_x, px_y);
            if let Some(p0) = prev {
                canvas.line_2d(p0, cur, 1.8 * scale, curve_color);
            }
            prev = Some(cur);
        }

        // Axis titles
        let x_title = match self.uvvis.axis {
            OpticalAxis::Nm => "Wavelength (nm)",
            OpticalAxis::Ev => "Photon Energy (eV)",
        };
        let xw = Canvas::measure_text(x_title, scale);
        canvas.text(
            plot_r.0 + (plot_r.2 - xw) / 2,
            plot_r.1 + plot_r.3 + px(20, scale),
            x_title,
            0x334155,
            scale,
        );
        let y_title = if is_diel {
            self.uvvis.vasp_mode.y_title()
        } else if self.uvvis.kind == OpticalKind::Ecd {
            "Delta-eps (L mol-1 cm-1)"
        } else {
            "Molar Absorptivity eps (L mol-1 cm-1)"
        };
        canvas.text(px(10, scale), plot_r.1 - px(16, scale), y_title, 0x334155, scale);

        if chart_only {
            return;
        }

        // Scrollable excited states table (lower pane)
        let has_ecd = spec.has_ecd();
        canvas.rect(0, lay.table_hdr_y, w, px(20, scale), 0xe2e8f0, 0xcbd5e1, 1.0);
        let hy = lay.table_hdr_y + px(6, scale);
        if is_diel {
            canvas.text(px(12, scale), hy, "#", 0x1e293b, scale);
            canvas.text(px(56, scale), hy, "Type", 0x1e293b, scale);
            canvas.text(px(136, scale), hy, "Energy (eV)", 0x1e293b, scale);
            canvas.text(px(260, scale), hy, "Wavelength (nm)", 0x1e293b, scale);
            canvas.text(px(410, scale), hy, "Strength", 0x1e293b, scale);
        } else {
            canvas.text(px(12, scale), hy, "#", 0x1e293b, scale);
            canvas.text(px(46, scale), hy, "State", 0x1e293b, scale);
            canvas.text(px(114, scale), hy, "E (eV)", 0x1e293b, scale);
            canvas.text(px(184, scale), hy, "nm", 0x1e293b, scale);
            canvas.text(px(252, scale), hy, "f_osc", 0x1e293b, scale);
            if has_ecd {
                canvas.text(px(322, scale), hy, "R (cgs)", 0x1e293b, scale);
                canvas.text(px(406, scale), hy, "Major Transitions", 0x1e293b, scale);
            } else {
                canvas.text(px(330, scale), hy, "Major Transitions", 0x1e293b, scale);
            }
        }

        let visible = ((h - lay.table_top).max(0) / lay.row_h.max(1)) as usize;
        let max_scroll = filtered.len().saturating_sub(visible);
        let scroll = self.uvvis.scroll.min(max_scroll);

        for slot in 0..visible {
            let pos = scroll + slot;
            let Some(&si) = filtered.get(pos) else { break };
            let st = &states[si];
            let ry = lay.table_top + slot as i32 * lay.row_h;
            let selected = self.uvvis.selected == Some(si);
            let hovered = self.uvvis.hover_row == Some(pos);
            let bg = if selected {
                0xdbeafe
            } else if hovered {
                0xe0f2fe
            } else if pos % 2 == 0 {
                0xffffff
            } else {
                0xf8fafc
            };
            canvas.rect(0, ry, w, lay.row_h, bg, 0xe2e8f0, 1.0);
            if selected {
                canvas.rect(0, ry, px(4, scale), lay.row_h, 0x2563eb, 0x2563eb, 1.0);
            }
            let ty = ry + (lay.row_h - px(8, scale)) / 2;
            if is_diel {
                canvas.text(px(12, scale), ty, &format!("{}", st.index), 0x475569, scale);
                canvas.text(px(56, scale), ty, &st.symmetry, 0x334155, scale);
                canvas.text(px(136, scale), ty, &format!("{:8.4}", st.energy_ev), 0x0f172a, scale);
                canvas.text(px(260, scale), ty, &format!("{:8.2}", st.wavelength_nm), 0x334155, scale);
                canvas.text(px(410, scale), ty, &format!("{:10.3}", st.f_osc), 0x475569, scale);
            } else {
                let spin_lbl = format!("{}-{}", st.multiplicity.short(), st.symmetry);
                canvas.text(px(12, scale), ty, &format!("{}", st.index), 0x475569, scale);
                canvas.text(px(46, scale), ty, &spin_lbl, 0x334155, scale);
                canvas.text(px(114, scale), ty, &format!("{:6.3}", st.energy_ev), 0x0f172a, scale);
                canvas.text(px(184, scale), ty, &format!("{:6.1}", st.wavelength_nm), 0x334155, scale);
                let f_col = if st.f_osc > 0.01 { 0x1d4ed8 } else { 0x64748b };
                canvas.text(px(252, scale), ty, &format!("{:.4}", st.f_osc), f_col, scale);
                let tr_s = st.transition_summary();
                if has_ecd {
                    let r_val = st.rotatory.unwrap_or(0.0);
                    let r_col = if r_val > 0.5 { 0x2563eb } else if r_val < -0.5 { 0xdc2626 } else { 0x64748b };
                    canvas.text(px(322, scale), ty, &format!("{:+7.2}", r_val), r_col, scale);
                    canvas.text(px(406, scale), ty, &tr_s, 0x334155, scale);
                } else {
                    canvas.text(px(330, scale), ty, &tr_s, 0x334155, scale);
                }
            }
        }

        // Reusable interactive vertical scrollbar when needed
        if let Some(sb) = VerticalScrollbar::layout_edge(
            w,
            h,
            lay.table_top,
            scale,
            filtered.len(),
            visible,
            scroll,
        ) {
            VerticalScrollbar::paint(
                canvas,
                sb,
                self.uvvis.win.mouse,
                self.uvvis.scrollbar.dragging,
                scale,
            );
        }

        self.uvvis.win.paint_toolbar_tooltip(canvas, &toolbar_btns, scale);
    }

    pub(crate) fn draw_uvvis(&mut self) {
        let Some(mut surf) = self.uvvis.win.surface.take() else {
            return;
        };
        if let Some(sz) = SubWindow::render_into(self.uvvis.win.window.as_ref(), &mut surf, |c, s| {
            self.paint_uvvis(c, s)
        }) {
            self.uvvis.win.size = sz;
        }
        self.uvvis.win.surface = Some(surf);
    }

    /// Build a scalable vector `PlotDoc` for the active UV-Vis / ECD / Dielectric spectrum (SVG / EPS / GLB).
    pub(crate) fn build_uvvis_plot_doc(&self) -> Option<PlotDoc> {
        let spec = self.uvvis.spectrum.as_ref()?;
        let prog = match spec.program {
            Program::Gaussian => "Gaussian",
            Program::Orca => "ORCA",
            Program::Vasp => "VASP",
            _ => "",
        };
        let is_diel = spec.is_dielectric();
        let filtered = self.uvvis_filtered_indices();
        let states = spec.states();

        let title = if is_diel {
            format!(
                "{prog} Optical Spectrum - {} ({}, {} transitions)",
                self.uvvis.vasp_mode.y_title(),
                self.uvvis.pol.label(),
                states.len()
            )
        } else {
            format!(
                "{prog} {} Spectrum ({} states, {}, FWHM {:.2} eV)",
                self.uvvis.kind.label(),
                filtered.len(),
                self.uvvis.broadening.label(),
                self.uvvis.fwhm_ev
            )
        };
        let subtitle = if let Some(si) = self.uvvis.selected.filter(|&i| i < states.len()) {
            let st = &states[si];
            if is_diel {
                format!("Selected #{}: {:.3} eV ({:.1} nm) | Strength = {:.2}", st.index, st.energy_ev, st.wavelength_nm, st.f_osc)
            } else if self.uvvis.kind == OpticalKind::Ecd {
                let r_s = st.rotatory.map(|r| format!("{r:+.2}")).unwrap_or_else(|| "-".into());
                format!("State #{} ({}-{}): {:.3} eV ({:.1} nm) | R = {r_s} | {}", st.index, st.multiplicity.short(), st.symmetry, st.energy_ev, st.wavelength_nm, st.transition_summary())
            } else {
                format!("State #{} ({}-{}): {:.3} eV ({:.1} nm) | f = {:.4} | {}", st.index, st.multiplicity.short(), st.symmetry, st.energy_ev, st.wavelength_nm, st.f_osc, st.transition_summary())
            }
        } else {
            String::new()
        };

        let (w, h) = (800.0f32, 480.0f32);
        let (px0, py0, pw, ph) = (84.0f32, 72.0f32, w - 112.0, h - 118.0);
        let (x_min, x_max) = spec.x_range(self.uvvis.axis, self.uvvis.spin);
        let x_span = (x_max - x_min).max(1e-6);
        let samples = 360usize;
        let mut ys = Vec::with_capacity(samples + 1);
        let mut y_min = 0.0f64;
        let mut y_max = 0.0f64;
        for k in 0..=samples {
            let frac = k as f64 / samples as f64;
            let x = x_min + frac * x_span;
            let e_ev = match self.uvvis.axis {
                OpticalAxis::Ev => x,
                OpticalAxis::Nm => EV_TO_NM / x.max(1.0),
            };
            let y = if is_diel {
                spec.eval_dielectric(e_ev, self.uvvis.vasp_mode, self.uvvis.pol)
            } else {
                spec.eval_discrete(e_ev, self.uvvis.kind, self.uvvis.broadening, self.uvvis.fwhm_ev as f64, self.uvvis.spin)
            };
            if y < y_min { y_min = y; }
            if y > y_max { y_max = y; }
            ys.push(y);
        }

        let signed = (!is_diel && self.uvvis.kind == OpticalKind::Ecd)
            || (is_diel && self.uvvis.vasp_mode == crate::io::uvvis::VaspOpticalMode::EpsReal);
        if signed {
            let abs_max = y_max.abs().max(y_min.abs()).max(1e-3) * 1.12;
            y_min = -abs_max;
            y_max = abs_max;
        } else {
            y_min = 0.0;
            y_max = (y_max * 1.10).max(1e-3);
        }
        let y_span = (y_max - y_min).max(1e-9);
        let x_to_px = |x: f64| px0 + ((x - x_min) / x_span).clamp(0.0, 1.0) as f32 * pw;
        let y_to_px = |y: f64| py0 + ph - ((y - y_min) / y_span).clamp(0.0, 1.0) as f32 * ph;

        let mut grid_lines = Vec::new();
        let mut texts = Vec::new();
        for k in 0..=4 {
            let frac = k as f64 / 4.0;
            let y_val = y_min + frac * y_span;
            let py = py0 + ph - frac as f32 * ph;
            if self.uvvis.show_grid && k > 0 && k < 4 {
                grid_lines.push(PlotLine { x0: px0, y0: py, x1: px0 + pw, y1: py, width: 0.8, color: 0xe2e8f0 });
            }
            texts.push(PlotText { x: px0 - 8.0, y: py + 4.0, size: 10.5, bold: false, anchor: PlotTextAnchor::End, color: 0x475569, text: format_y_tick(y_val) });
        }
        for t in 0..=5 {
            let frac = t as f64 / 5.0;
            let x_val = x_min + frac * x_span;
            let gx = px0 + frac as f32 * pw;
            if self.uvvis.show_grid && t > 0 && t < 5 {
                grid_lines.push(PlotLine { x0: gx, y0: py0, x1: gx, y1: py0 + ph, width: 0.8, color: 0xe2e8f0 });
            }
            let lbl = match self.uvvis.axis {
                OpticalAxis::Nm => format!("{x_val:.0}"),
                OpticalAxis::Ev => format!("{x_val:.1}"),
            };
            texts.push(PlotText { x: gx, y: py0 + ph + 16.0, size: 10.5, bold: false, anchor: PlotTextAnchor::Middle, color: 0x475569, text: lbl });
        }

        let mut color_strips = Vec::new();
        let n_strip = 120usize;
        let sw = pw / n_strip as f32;
        for i in 0..n_strip {
            let frac = (i as f64 + 0.5) / n_strip as f64;
            let x = x_min + frac * x_span;
            let nm = match self.uvvis.axis {
                OpticalAxis::Nm => x,
                OpticalAxis::Ev => if x > 0.1 { EV_TO_NM / x } else { 0.0 },
            };
            if let Some(rgb) = visible_wavelength_rgb(nm) {
                color_strips.push((px0 + i as f32 * sw, py0 + ph - 5.0, sw + 0.4, 4.0, rgb));
            }
        }

        let zero_y = y_to_px(0.0);
        if signed {
            grid_lines.push(PlotLine { x0: px0, y0: zero_y, x1: px0 + pw, y1: zero_y, width: 1.0, color: 0x94a3b8 });
        }

        let mut sticks = Vec::new();
        let mut marker = None;
        if self.uvvis.show_sticks {
            let max_stick = filtered
                .iter()
                .map(|&si| match self.uvvis.kind {
                    OpticalKind::UvVis => states[si].f_osc.abs(),
                    OpticalKind::Ecd => states[si].rotatory.unwrap_or(0.0).abs(),
                })
                .fold(0.0f32, f32::max);
            if max_stick > 1e-9 {
                let stick_scale = if signed { (y_max * 0.80) / max_stick as f64 } else { (y_max * 0.85) / max_stick as f64 };
                for &si in &filtered {
                    let st = &states[si];
                    let sx_val = match self.uvvis.axis {
                        OpticalAxis::Nm => st.wavelength_nm as f64,
                        OpticalAxis::Ev => st.energy_ev as f64,
                    };
                    if sx_val < x_min || sx_val > x_max { continue; }
                    let val = match self.uvvis.kind {
                        OpticalKind::UvVis => st.f_osc as f64,
                        OpticalKind::Ecd => st.rotatory.unwrap_or(0.0) as f64,
                    };
                    let is_sel = self.uvvis.selected == Some(si);
                    if val.abs() < 1e-9 && !is_sel { continue; }
                    let px_x = x_to_px(sx_val);
                    let tip_y = y_to_px(val * stick_scale);
                    sticks.push(PlotLine {
                        x0: px_x,
                        y0: zero_y,
                        x1: px_x,
                        y1: tip_y,
                        width: if is_sel { 2.2 } else { 1.2 },
                        color: if is_sel { 0xf59e0b } else { 0x93c5fd },
                    });
                    if is_sel {
                        marker = Some((px_x, tip_y, 3.8, 0xf59e0b, 0xb45309));
                    }
                }
            }
        }
        if let Some(si) = self.uvvis.selected.filter(|&i| i < states.len()) {
            let sx_val = match self.uvvis.axis {
                OpticalAxis::Nm => states[si].wavelength_nm as f64,
                OpticalAxis::Ev => states[si].energy_ev as f64,
            };
            if sx_val >= x_min && sx_val <= x_max {
                let px_x = x_to_px(sx_val);
                grid_lines.push(PlotLine { x0: px_x, y0: py0, x1: px_x, y1: py0 + ph, width: 1.0, color: 0xf59e0b });
            }
        }

        let curve: Vec<(f32, f32)> = ys
            .iter()
            .enumerate()
            .map(|(k, &y)| (px0 + (k as f32 / samples as f32) * pw, y_to_px(y)))
            .collect();
        let curve_color = if !is_diel && self.uvvis.kind == OpticalKind::Ecd { 0x7c3aed } else { 0x2563eb };

        let x_title = match self.uvvis.axis {
            OpticalAxis::Nm => "Wavelength (nm)",
            OpticalAxis::Ev => "Photon Energy (eV)",
        };
        let y_title = if is_diel {
            self.uvvis.vasp_mode.y_title()
        } else if self.uvvis.kind == OpticalKind::Ecd {
            "Delta-eps (L mol-1 cm-1)"
        } else {
            "Molar Absorptivity eps (L mol-1 cm-1)"
        };
        texts.push(PlotText { x: px0 + pw * 0.5, y: h - 10.0, size: 11.5, bold: true, anchor: PlotTextAnchor::Middle, color: 0x334155, text: x_title.into() });
        texts.push(PlotText { x: 16.0, y: py0 - 10.0, size: 11.0, bold: true, anchor: PlotTextAnchor::Start, color: 0x334155, text: y_title.into() });

        Some(PlotDoc {
            width: w,
            height: h,
            plot_rect: (px0, py0, pw, ph),
            title,
            subtitle,
            grid_lines,
            sticks,
            color_strips,
            curve,
            curve_color,
            curve_width: 1.8,
            marker,
            texts,
        })
    }
}

fn format_y_tick(v: f64) -> String {
    let a = v.abs();
    if a >= 100_000.0 {
        format!("{:.1e}", v)
    } else if a >= 100.0 {
        format!("{v:.0}")
    } else if a >= 1.0 {
        format!("{v:.1}")
    } else if a < 1e-6 {
        "0".into()
    } else {
        format!("{v:.2}")
    }
}

/// Maps visible light wavelengths (380..750 nm) to approximate sRGB hex colors.
fn visible_wavelength_rgb(nm: f64) -> Option<u32> {
    if !(380.0..=750.0).contains(&nm) {
        return None;
    }
    let (r, g, b) = if nm < 440.0 {
        ((440.0 - nm) / 60.0, 0.0, 1.0)
    } else if nm < 490.0 {
        (0.0, (nm - 440.0) / 50.0, 1.0)
    } else if nm < 510.0 {
        (0.0, 1.0, (510.0 - nm) / 20.0)
    } else if nm < 580.0 {
        ((nm - 510.0) / 70.0, 1.0, 0.0)
    } else if nm < 645.0 {
        (1.0, (645.0 - nm) / 65.0, 0.0)
    } else {
        (1.0, 0.0, 0.0)
    };
    let factor = if nm < 420.0 {
        0.3 + 0.7 * (nm - 380.0) / 40.0
    } else if nm > 700.0 {
        0.3 + 0.7 * (750.0 - nm) / 50.0
    } else {
        1.0
    };
    let to_u8 = |c: f64| ((c * factor).clamp(0.0, 1.0).powf(0.8) * 255.0).round() as u32;
    Some((to_u8(r) << 16) | (to_u8(g) << 8) | to_u8(b))
}
