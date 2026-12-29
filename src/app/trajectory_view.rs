//! Cửa sổ biểu đồ năng lượng / điều khiển quỹ đạo (Opt, IRC, Scan, XYZ/PDB/DCD).

use super::{App, SubWindow, STRIDES};
use crate::chem::{sub, Atom};
use crate::io::trajectory::{CalcKind, EnergyUnit, Program, Trajectory};
use crate::render::Canvas;
use crate::ui::{
    px, rect,
    widgets::{ToolbarButton, TooltipSpec},
    PlotLayout, TextInput,
};
use std::time::{Duration, Instant};
use winit::keyboard::{Key, NamedKey};

impl App {
    pub(crate) fn stride(&self) -> usize {
        self.traj.stride.max(1)
    }
    pub(crate) fn change_stride(&mut self, delta: isize) {
        self.traj.stride_input = None;
        let cur = self.stride();
        self.traj.stride = if delta > 0 {
            STRIDES
                .iter()
                .copied()
                .find(|&s| s > cur)
                .unwrap_or(STRIDES[STRIDES.len() - 1].max(cur))
        } else if delta < 0 {
            STRIDES.iter().rev().copied().find(|&s| s < cur).unwrap_or(1)
        } else {
            cur
        };
    }

    pub(crate) fn commit_traj_stride(&mut self) {
        if let Some(inp) = self.traj.stride_input.take() {
            if let Ok(val) = inp.text.trim().parse::<usize>() {
                if val > 0 {
                    let max_s = self
                        .traj
                        .trajectory
                        .as_ref()
                        .map_or(100_000, |t| t.len().saturating_sub(1).max(1))
                        .min(100_000);
                    self.traj.stride = val.clamp(1, max_s);
                }
            }
        }
    }

    pub(crate) fn handle_plot_stride_key(&mut self, key: &Key) -> bool {
        let Some(input) = self.traj.stride_input.as_mut() else { return false };
        match key.as_ref() {
            Key::Named(NamedKey::Enter) => self.commit_traj_stride(),
            Key::Named(NamedKey::Escape) => {
                self.traj.stride_input = None;
            }
            _ => {
                input.handle_key(key, self.input.mods);
            }
        }
        true
    }

    pub(crate) fn toggle_energy_plot(&mut self) {
        if self.traj.trajectory.is_none() {
            let Some(src_path) = self
                .mol
                .analysis_path
                .clone()
                .or_else(|| self.mol.source_path.clone())
            else {
                self.message = "No multi-step trajectory found in this file".into();
                return;
            };
            let Some(traj) = Trajectory::from_file(&src_path) else {
                self.message = "No multi-step trajectory found in this file".into();
                return;
            };
            // Với quỹ đạo XYZ/PDB/GRO/XDATCAR nhiều khung hình, mở hộp thoại chọn khoảng khung hình (Start/Stop/Interval)
            if matches!(traj.program, Program::Xyz | Program::Pdb | Program::Gro | Program::Xdatcar) {
                self.open_traj_prompt_indexed(&src_path, traj);
                return;
            }
            if traj.program == Program::Vasp {
                self.traj.energy_unit = EnergyUnit::Ev;
            }
            // Gaussian/ORCA/VASP mở sẵn bước cuối (hoặc bước 0 với AIMD) trong cửa sổ Energy Evolution
            let start_idx = if traj.has_energy && traj.kind != CalcKind::Trajectory {
                traj.len() - 1
            } else {
                0
            };
            self.traj.trajectory = Some(traj);
            self.select_step(start_idx);
            self.plot.want = true;
            return;
        }
        self.plot.want = !self.plot.want;
        if !self.plot.want {
            self.traj.playing = false;
        }
    }

    pub(crate) fn select_step(&mut self, idx: usize) {
        let Some(traj) = self.traj.trajectory.as_mut() else { return };
        let total = traj.len();
        if idx >= total { return; }
        let natom = traj.natom;
        self.traj.frame_buf.resize(natom, [0.0; 3]);
        let extras = match traj.load_frame(idx, &mut self.traj.frame_buf) {
            Ok(ex) => ex,
            Err(e) => {
                self.message = e;
                self.traj.playing = false;
                return;
            }
        };
        let has_energy = traj.has_energy;
        let program = traj.program;
        let kind_title = traj.kind.title();
        let ref_e = traj.min_energy_eh();
        let energy_eh = traj.energy(idx);
        let conv_step = traj.opt_conv(idx).copied();
        let label = extras.label.or_else(|| traj.label(idx).map(String::from));
        let need_rebuild_atoms = self.mol.atoms.len() != natom;
        if need_rebuild_atoms {
            self.mol.atoms = traj.symbols.iter().map(|s| Atom { s: s.clone(), p: [0.0; 3] }).collect();
            self.mol.elem_cache_dirty = true;
        }
        let origin = self.mol.origin;
        for (a, &p) in self.mol.atoms.iter_mut().zip(&self.traj.frame_buf) {
            a.p = sub(p, origin);
        }
        self.bump_geometry_rev();
        if extras.cell.is_some() {
            self.mol.cell = extras.cell;
        }
        self.vib.playing = false;
        self.vib.mode = None;
        self.traj.current_step = idx;
        self.traj.step_label = label;
        let tag = self.traj.step_label.as_deref().map(|l| format!(" [{l}]")).unwrap_or_default();
        let stride = self.stride();
        let stride_tag = if stride > 1 { format!(" (x{stride})") } else { String::new() };
        let conv_tag = conv_step
            .and_then(|c| match (c.max_force, c.rms_force) {
                (Some(mf), Some(rf)) => Some(format!(" | maxF={mf:.2e} rmsF={rf:.2e}")),
                (Some(mf), None) => Some(format!(" | maxF={mf:.2e}")),
                (None, Some(rf)) => Some(format!(" | rmsF={rf:.2e}")),
                (None, None) => None,
            })
            .unwrap_or_default();
        self.message = if !has_energy {
            format!("{} {}/{}{}{}{}", kind_title, idx + 1, total, tag, stride_tag, conv_tag)
        } else {
            let rel = self.traj.energy_unit.convert(energy_eh, ref_e);
            match self.traj.energy_unit {
                EnergyUnit::Hartree => format!(
                    "{} {}/{}{} | E = {:.6} Eh{}",
                    kind_title, idx + 1, total, tag, energy_eh, conv_tag
                ),
                EnergyUnit::Ev => format!(
                    "{} {}/{}{} | E = {:.6} Eh | dE = {:+.4} {}{}",
                    kind_title, idx + 1, total, tag, energy_eh, rel, self.traj.energy_unit.label(), conv_tag
                ),
                _ => format!(
                    "{} {}/{}{} | E = {:.6} Eh | dE = {:+.2} {}{}",
                    kind_title, idx + 1, total, tag, energy_eh, rel, self.traj.energy_unit.label(), conv_tag
                ),
            }
        };
        self.input.pick.retain(|&i| i < self.mol.atoms.len());
        // Fixed-topology MD trajectories keep covalent bonds from topology; reactive/QM trajectories recompute per frame
        let fixed_topology = matches!(program, Program::Dcd | Program::Xtc | Program::Gro)
            && !need_rebuild_atoms
            && !self.mol.bonds.is_empty();
        if !fixed_topology {
            self.rebuild_pairs();
            self.perceive();
        }
    }

    pub(crate) fn step_by(&mut self, delta: isize) {
        let Some(traj) = &self.traj.trajectory else { return };
        let n = traj.len() as isize;
        if n == 0 { return; }
        let stride = self.stride() as isize;
        let next = (self.traj.current_step as isize + delta * stride).clamp(0, n - 1) as usize;
        self.select_step(next);
    }

    pub(crate) fn plot_scale(&self) -> f32 {
        self.plot.win.scale()
    }

    /// Bố cục cửa sổ biểu đồ năng lượng / quỹ đạo (gồm nút chọn bước nhảy stride và nút xuất tọa độ)
    pub(crate) fn plot_layout(&self, w: i32, h: i32, scale: f32) -> PlotLayout {
        let header_h = px(46, scale);
        let btn_h = px(22, scale);
        let btn_y = px(12, scale);
        let coords_w = px(54, scale);
        let csv_w = px(40, scale);
        let unit_w = px(74, scale);
        let stride_btn_w = px(20, scale);
        let stride_box_w = px(42, scale);
        let play_w = px(50, scale);
        let step_w = px(22, scale);
        let gap = px(4, scale);
        let coords_r = (w - px(10, scale) - coords_w, btn_y, coords_w, btn_h);
        let csv_r = (coords_r.0 - gap - csv_w, btn_y, csv_w, btn_h);
        let unit_r = (csv_r.0 - gap - unit_w, btn_y, unit_w, btn_h);
        let stride_plus_r = (unit_r.0 - gap - stride_btn_w, btn_y, stride_btn_w, btn_h);
        let stride_r = (stride_plus_r.0 - px(2, scale) - stride_box_w, btn_y, stride_box_w, btn_h);
        let stride_minus_r = (stride_r.0 - px(2, scale) - stride_btn_w, btn_y, stride_btn_w, btn_h);
        let next_r = (stride_minus_r.0 - gap - step_w, btn_y, step_w, btn_h);
        let play_r = (next_r.0 - gap - play_w, btn_y, play_w, btn_h);
        let prev_r = (play_r.0 - gap - step_w, btn_y, step_w, btn_h);

        let left = px(92, scale);
        let right = px(24, scale);
        let top = header_h + px(24, scale);
        let bottom = px(42, scale);
        let plot_r = (left, top, (w - left - right).max(px(60, scale)), (h - top - bottom).max(px(60, scale)));
        PlotLayout { plot_r, prev_r, play_r, next_r, stride_minus_r, stride_r, stride_plus_r, unit_r, csv_r, coords_r }
    }

    fn build_plot_buttons<'a>(
        lay: &PlotLayout,
        playing: bool,
        unit_label: &'a str,
    ) -> [ToolbarButton<'a>; 8] {
        [
            ToolbarButton {
                rect: lay.prev_r,
                label: "<",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Previous step",
                    shortcut: "Left",
                    desc: "Step backward by the current stride.",
                },
            },
            ToolbarButton {
                rect: lay.play_r,
                label: if playing { "Pause" } else { "Play" },
                active: playing,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Play / pause",
                    shortcut: "Space",
                    desc: "Start or pause trajectory playback.",
                },
            },
            ToolbarButton {
                rect: lay.next_r,
                label: ">",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Next step",
                    shortcut: "Right",
                    desc: "Step forward by the current stride.",
                },
            },
            ToolbarButton {
                rect: lay.stride_minus_r,
                label: "-",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Decrease stride",
                    shortcut: "[",
                    desc: "Use a smaller frame step interval.",
                },
            },
            ToolbarButton {
                rect: lay.stride_plus_r,
                label: "+",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Increase stride",
                    shortcut: "]",
                    desc: "Skip more frames per step for fast browsing.",
                },
            },
            ToolbarButton {
                rect: lay.unit_r,
                label: unit_label,
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Energy unit",
                    shortcut: "U",
                    desc: "Cycle kcal/mol, kJ/mol, eV, and Hartree.",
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
                    desc: "Save trajectory energies to a CSV file.",
                },
            },
            ToolbarButton {
                rect: lay.coords_r,
                label: "Coords",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Save coordinates",
                    shortcut: "S",
                    desc: "Export coordinates at the current trajectory frame.",
                },
            },
        ]
    }

    pub(crate) fn plot_toolbar_buttons(&self, lay: &PlotLayout) -> [ToolbarButton<'_>; 8] {
        Self::build_plot_buttons(lay, self.traj.playing, self.traj.energy_unit.label())
    }

    pub(crate) fn update_plot_toolbar_hover(&mut self) -> bool {
        self.update_plot_toolbar_hover_at(Instant::now())
    }

    pub(crate) fn update_plot_toolbar_hover_at(&mut self, now: Instant) -> bool {
        let scale = self.plot_scale();
        let lay = self.plot_layout(self.plot.win.size.0, self.plot.win.size.1, scale);
        let btns = Self::build_plot_buttons(&lay, self.traj.playing, self.traj.energy_unit.label());
        self.plot.win.update_toolbar_hover_at(&btns, now)
    }

    pub(crate) fn trigger_plot_button(&mut self, idx: usize) -> bool {
        match idx {
            0 => {
                self.traj.playing = false;
                self.step_by(-1);
                true
            }
            1 => {
                self.traj.playing = !self.traj.playing;
                self.traj.next_frame = self.traj.playing.then(|| Instant::now() + Duration::from_millis(65));
                true
            }
            2 => {
                self.traj.playing = false;
                self.step_by(1);
                true
            }
            3 => {
                self.change_stride(-1);
                true
            }
            4 => {
                self.change_stride(1);
                true
            }
            5 => {
                self.traj.energy_unit = self.traj.energy_unit.next();
                let idx = self.traj.current_step;
                self.select_step(idx);
                true
            }
            6 => {
                self.export_trajectory_csv();
                true
            }
            7 => {
                self.export_trajectory_coordinates();
                true
            }
            _ => false,
        }
    }


    pub(crate) fn plot_y_bounds(&self, traj: &Trajectory) -> (f64, f64) {
        let ref_e = traj.min_energy_eh();
        let y_a = self.traj.energy_unit.convert(traj.min_energy_eh(), ref_e);
        let y_b = self.traj.energy_unit.convert(traj.max_energy_eh(), ref_e);
        let (y_min, y_max) = (y_a.min(y_b), y_a.max(y_b));
        let y_span = (y_max - y_min).max(1e-9);
        let y_pad = y_span * 0.08;
        (y_min - y_pad, y_max + y_pad)
    }

    /// Tọa độ màn hình (px, py) O(1) cho điểm thứ `i` trên biểu đồ (không cấp phát bộ nhớ)
    pub(crate) fn plot_screen_pos(&self, traj: &Trajectory, plot_r: (i32, i32, i32, i32), i: usize) -> (f32, f32) {
        let n = traj.len();
        let (x_min, x_max) = traj.x_bounds();
        let x_span = (x_max - x_min).max(1e-9);
        let (y0, y1) = self.plot_y_bounds(traj);
        let (px0, py0, pw, ph) = (plot_r.0 as f64, plot_r.1 as f64, plot_r.2 as f64, plot_r.3 as f64);
        let margin_x = pw * 0.04;
        let inner_w = (pw - 2.0 * margin_x).max(1.0);
        let fx = if n <= 1 { 0.5 } else { (traj.x_val(i) - x_min) / x_span };
        let fy = if !traj.has_energy {
            0.5
        } else {
            let y = self.traj.energy_unit.convert(traj.energy(i), traj.min_energy_eh());
            (y - y0) / (y1 - y0)
        };
        ((px0 + margin_x + fx * inner_w) as f32, (py0 + ph - fy * ph) as f32)
    }

    /// Tọa độ màn hình (px, py) của từng điểm dữ liệu (dùng cho quỹ đạo vừa/nhỏ & kiểm thử)
    #[cfg(test)]
    pub(crate) fn plot_point_coords(&self, plot_r: (i32, i32, i32, i32)) -> Vec<(f32, f32)> {
        let Some(traj) = &self.traj.trajectory else { return vec![] };
        (0..traj.len()).map(|i| self.plot_screen_pos(traj, plot_r, i)).collect()
    }

    pub(crate) fn paint_plot(&self, canvas: &mut Canvas, scale: f32) {
        let (w, h) = (canvas.w, canvas.h);
        let lay = self.plot_layout(w, h, scale);
        let plot_r = lay.plot_r;
        let header_h = px(46, scale);
        canvas.rect(0, 0, w, header_h, 0xf8fafc, 0xcbd5e1, 1.0);

        let Some(traj) = &self.traj.trajectory else {
            canvas.text(px(16, scale), px(18, scale), "No trajectory loaded", 0x475569, scale);
            return;
        };
        let n = traj.len();
        if n == 0 { return; }
        let prog = match traj.program {
            Program::Gaussian => "Gaussian",
            Program::Orca => "ORCA",
            Program::Molden => "Molden",
            Program::Vasp => "VASP",
            Program::Xyz => "XYZ",
            Program::Pdb => "PDB",
            Program::Gro => "GRO",
            Program::Xdatcar => "XDATCAR",
            Program::Dcd => "DCD",
            Program::Xtc => "XTC",
        };
        let title = format!("{} {} ({n} pts)", prog, traj.kind.title());
        canvas.text(px(12, scale), px(8, scale), &title, 0x0f172a, scale);

        let idx = self.traj.current_step.min(n - 1);
        let ref_e = traj.min_energy_eh();
        let energy_eh = traj.energy(idx);
        let rel = self.traj.energy_unit.convert(energy_eh, ref_e);
        let lbl_ref = self.traj.step_label.as_deref().or_else(|| traj.label(idx));
        let tag = lbl_ref.map(|l| format!(" [{l}]")).unwrap_or_default();
        let stride = self.stride();
        let stride_tag = if stride > 1 { format!(" (stride x{stride})") } else { String::new() };
        let conv_tag = traj
            .opt_conv(idx)
            .and_then(|c| c.max_force.map(|mf| format!(" | maxF={mf:.1e}")))
            .unwrap_or_default();
        let status = if !traj.has_energy {
            format!("Frame {}/{}{}{}{}", idx + 1, n, tag, stride_tag, conv_tag)
        } else {
            match self.traj.energy_unit {
                EnergyUnit::Hartree => format!("Pt {}/{}{} | E={:.6} Eh{}", idx + 1, n, tag, energy_eh, conv_tag),
                EnergyUnit::Ev => format!("Pt {}/{}{} | dE={:+.4} {}{}", idx + 1, n, tag, rel, self.traj.energy_unit.label(), conv_tag),
                _ => format!("Pt {}/{}{} | dE={:+.2} {}{}", idx + 1, n, tag, rel, self.traj.energy_unit.label(), conv_tag),
            }
        };
        canvas.text(px(12, scale), px(26, scale), &status, 0x334155, scale);

        // Các nút điều khiển trên thanh tiêu đề (đồng bộ giao diện bo góc & tooltip với menu chính)
        let toolbar_btns = self.plot_toolbar_buttons(&lay);
        self.plot.win.paint_toolbar(canvas, &toolbar_btns, scale);
        if let Some(inp) = &self.traj.stride_input {
            inp.paint(canvas, lay.stride_r, scale);
        } else {
            canvas.rect(lay.stride_r.0, lay.stride_r.1, lay.stride_r.2, lay.stride_r.3, 0xffffff, 0x94a3b8, 1.0);
            let stride_txt = format!("{stride}");
            canvas.text(lay.stride_r.0 + px(6, scale), lay.stride_r.1 + (lay.stride_r.3 - px(8, scale)) / 2, &stride_txt, 0x0f172a, scale);
        }

        // Khung vùng vẽ biểu đồ
        canvas.rect(plot_r.0, plot_r.1, plot_r.2, plot_r.3, 0xffffff, 0x94a3b8, 1.0);

        let (y0, y1) = self.plot_y_bounds(traj);

        // Đường lưới ngang + nhãn trục Y (5 mức; với quỹ đạo không có năng lượng chỉ hiện đường thẳng ngang)
        for k in 0..=4 {
            let frac = k as f64 / 4.0;
            let py = plot_r.1 + plot_r.3 - (frac * plot_r.3 as f64).round() as i32;
            if k > 0 && k < 4 {
                canvas.line_2d(
                    ((plot_r.0 + 1) as f32, py as f32),
                    ((plot_r.0 + plot_r.2 - 1) as f32, py as f32),
                    scale,
                    0xe2e8f0,
                );
            }
            if traj.has_energy {
                let val = y0 + frac * (y1 - y0);
                let lbl = match self.traj.energy_unit {
                    EnergyUnit::Hartree => format!("{val:.4}"),
                    EnergyUnit::Ev => format!("{val:.3}"),
                    _ => format!("{val:.2}"),
                };
                let tw = Canvas::measure_text(&lbl, scale);
                canvas.text((plot_r.0 - px(6, scale) - tw).max(4), py - px(4, scale), &lbl, 0x475569, scale);
            } else if k == 2 {
                let lbl = "N/A";
                let tw = Canvas::measure_text(lbl, scale);
                canvas.text((plot_r.0 - px(6, scale) - tw).max(4), py - px(4, scale), lbl, 0x94a3b8, scale);
            }
        }

        // Nhãn trục X (tối đa 6 mốc)
        let ticks = n.min(6);
        for t in 0..ticks {
            let i = if ticks <= 1 { 0 } else { t * (n - 1) / (ticks - 1) };
            let px_x = self.plot_screen_pos(traj, plot_r, i).0 as i32;
            if t > 0 && t + 1 < ticks {
                canvas.line_2d(
                    (px_x as f32, (plot_r.1 + 1) as f32),
                    (px_x as f32, (plot_r.1 + plot_r.3 - 1) as f32),
                    scale,
                    0xf1f5f9,
                );
            }
            let xv = traj.x_val(i);
            let lbl = if traj.kind == CalcKind::Irc && xv.fract().abs() > 1e-4 {
                format!("{xv:.2}")
            } else {
                format!("{}", traj.step(i))
            };
            let tw = Canvas::measure_text(&lbl, scale);
            canvas.text(px_x - tw / 2, plot_r.1 + plot_r.3 + px(6, scale), &lbl, 0x475569, scale);
        }

        // Tiêu đề trục X và đơn vị trục Y
        let x_title_w = Canvas::measure_text(&traj.x_label, scale);
        canvas.text(
            plot_r.0 + (plot_r.2 - x_title_w) / 2,
            h - px(14, scale),
            &traj.x_label,
            0x334155,
            scale,
        );
        let y_title = if !traj.has_energy {
            "Energy (omitted)"
        } else {
            match self.traj.energy_unit {
                EnergyUnit::Hartree => "E (Eh)",
                EnergyUnit::Ev => "dE (eV)",
                EnergyUnit::KcalMol => "dE (kcal/mol)",
                EnergyUnit::KjMol => "dE (kJ/mol)",
            }
        };
        canvas.text(px(8, scale), plot_r.1 - px(18, scale), y_title, 0x334155, scale);

        // Đường gióng dọc tại điểm đang chọn
        let active_p = self.plot_screen_pos(traj, plot_r, idx);
        canvas.line_2d(
            (active_p.0, (plot_r.1 + 1) as f32),
            (active_p.0, (plot_r.1 + plot_r.3 - 1) as f32),
            scale,
            0xfde68a,
        );

        // Đường nối giữa các điểm năng lượng (rút gọn theo cột điểm ảnh khi số khung hình > chiều rộng vùng vẽ)
        let lw = 2.0 * scale;
        if !traj.has_energy {
            if n >= 2 {
                let p0 = self.plot_screen_pos(traj, plot_r, 0);
                let p1 = self.plot_screen_pos(traj, plot_r, n - 1);
                canvas.line_2d(p0, p1, lw, 0x2563eb);
            }
        } else if n <= (plot_r.2 as usize).max(1) {
            let mut prev = self.plot_screen_pos(traj, plot_r, 0);
            for i in 1..n {
                let cur = self.plot_screen_pos(traj, plot_r, i);
                canvas.line_2d(prev, cur, lw, 0x2563eb);
                prev = cur;
            }
        } else {
            let cols = (plot_r.2 as usize).max(1);
            let mut prev_out: Option<(f32, f32)> = None;
            for c in 0..cols {
                let i0 = c * n / cols;
                let i1 = (((c + 1) * n) / cols).max(i0 + 1).min(n);
                let p_first = self.plot_screen_pos(traj, plot_r, i0);
                let (mut y_lo, mut y_hi) = (p_first.1, p_first.1);
                let mut x_mid = p_first.0;
                for i in (i0 + 1)..i1 {
                    let p = self.plot_screen_pos(traj, plot_r, i);
                    y_lo = y_lo.min(p.1);
                    y_hi = y_hi.max(p.1);
                    x_mid = p.0;
                }
                if let Some(prev) = prev_out {
                    canvas.line_2d(prev, p_first, lw, 0x2563eb);
                }
                if (y_hi - y_lo) > 0.5 {
                    canvas.line_2d((x_mid, y_lo), (x_mid, y_hi), lw, 0x2563eb);
                }
                prev_out = Some(self.plot_screen_pos(traj, plot_r, i1 - 1));
            }
        }

        // Chỉ vẽ chấm cho từng điểm khi số khung hình <= 500
        if n <= 500 {
            for i in 0..n {
                if i == idx { continue; }
                let (cx, cy) = self.plot_screen_pos(traj, plot_r, i);
                let hovered = self.plot.hover == Some(i);
                let (r, fill, border) = if hovered {
                    (5.2 * scale, 0x0ea5e9, 0x0369a1)
                } else {
                    (3.8 * scale, 0x2563eb, 0xffffff)
                };
                canvas.circle_2d(cx, cy, r, fill, border);
            }
        } else if let Some(hi) = self.plot.hover.filter(|&h| h < n && h != idx) {
            let (cx, cy) = self.plot_screen_pos(traj, plot_r, hi);
            canvas.circle_2d(cx, cy, 5.2 * scale, 0x0ea5e9, 0x0369a1);
        }
        canvas.circle_2d(active_p.0, active_p.1, 6.0 * scale, 0xf59e0b, 0x92400e);
        self.plot.win.paint_toolbar_tooltip(canvas, &toolbar_btns, scale);
    }

    pub(crate) fn nearest_plot_point(&self, max_dist: f32, allow_x_fallback: bool) -> Option<usize> {
        let traj = self.traj.trajectory.as_ref()?;
        let n = traj.len();
        if n == 0 { return None; }
        let scale = self.plot_scale();
        let plot_r = self.plot_layout(self.plot.win.size.0, self.plot.win.size.1, scale).plot_r;
        let (mx, my) = self.plot.win.mouse;
        if mx < plot_r.0 as f32 || mx > (plot_r.0 + plot_r.2) as f32
            || my < plot_r.1 as f32 || my > (plot_r.1 + plot_r.3) as f32
        {
            return None;
        }
        if n == 1 {
            return Some(0);
        }
        let pw = plot_r.2 as f64;
        let margin_x = pw * 0.04;
        let inner_w = (pw - 2.0 * margin_x).max(1.0);
        let frac = ((mx as f64 - (plot_r.0 as f64 + margin_x)) / inner_w).clamp(0.0, 1.0);

        // Với quỹ đạo không có năng lượng hoặc rất dài: tính trực tiếp O(1) theo hoành độ chuột
        if !traj.has_energy || n > 2000 {
            let est = (frac * (n - 1) as f64).round() as usize;
            let (cx, cy) = self.plot_screen_pos(traj, plot_r, est);
            let d = (cx - mx).hypot(cy - my);
            if allow_x_fallback || d <= max_dist {
                return Some(est);
            }
            return None;
        }

        let mut best_i = 0usize;
        let mut best_d = f32::INFINITY;
        let mut best_x_i = 0usize;
        let mut best_dx = f32::INFINITY;
        for i in 0..n {
            let (cx, cy) = self.plot_screen_pos(traj, plot_r, i);
            let d = (cx - mx).hypot(cy - my);
            if d < best_d {
                best_d = d;
                best_i = i;
            }
            let dx = (cx - mx).abs();
            if dx < best_dx {
                best_dx = dx;
                best_x_i = i;
            }
        }
        if best_d <= max_dist {
            Some(best_i)
        } else if allow_x_fallback {
            Some(best_x_i)
        } else {
            None
        }
    }

    pub(crate) fn plot_mouse_down(&mut self) -> bool {
        let scale = self.plot_scale();
        let lay = self.plot_layout(self.plot.win.size.0, self.plot.win.size.1, scale);
        if rect::contains(lay.stride_r, self.plot.win.mouse) {
            let just_opened = self.traj.stride_input.is_none();
            let cur = self.stride().to_string();
            let inp = self.traj.stride_input.get_or_insert_with(|| {
                TextInput::new_selected(cur, false, 6)
            });
            inp.mouse_down(self.plot.win.mouse.0, lay.stride_r.0, scale, just_opened);
            return true;
        }
        false
    }

    pub(crate) fn plot_mouse_up(&mut self) -> bool {
        if let Some(inp) = self.traj.stride_input.as_mut() {
            if inp.dragging {
                inp.mouse_up();
                return true;
            }
        }
        self.click_plot()
    }

    pub(crate) fn click_plot(&mut self) -> bool {
        let scale = self.plot_scale();
        let lay = self.plot_layout(self.plot.win.size.0, self.plot.win.size.1, scale);
        let mouse = self.plot.win.mouse;
        if rect::contains(lay.stride_r, mouse) {
            if self.traj.stride_input.is_none() {
                self.traj.stride_input = Some(TextInput::new_selected(self.stride().to_string(), false, 6));
            }
            return true;
        }
        let mut changed = false;
        if self.traj.stride_input.is_some() {
            self.commit_traj_stride();
            changed = true;
        }
        let btn_rects = [
            lay.prev_r,
            lay.play_r,
            lay.next_r,
            lay.stride_minus_r,
            lay.stride_plus_r,
            lay.unit_r,
            lay.csv_r,
            lay.coords_r,
        ];
        if let Some(idx) = btn_rects.iter().position(|&r| rect::contains(r, mouse)) {
            self.plot.win.btn_focus = None;
            return self.trigger_plot_button(idx);
        }
        if rect::contains(lay.plot_r, mouse) {
            if let Some(i) = self.nearest_plot_point(18.0 * scale, true) {
                self.traj.playing = false;
                self.select_step(i);
                return true;
            }
        }
        changed
    }

    pub(crate) fn draw_plot(&mut self) {
        let Some(mut surf) = self.plot.win.surface.take() else { return };
        if let Some(sz) = SubWindow::render_into(self.plot.win.window.as_ref(), &mut surf, |c, s| self.paint_plot(c, s)) {
            self.plot.win.size = sz;
        }
        self.plot.win.surface = Some(surf);
    }

}
