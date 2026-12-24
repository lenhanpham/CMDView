//! Dựng cảnh 3D (nguyên tử, liên kết, vector dao động, ô mạng đơn vị, nhãn, trục, overlay) và chọn đối tượng.

use super::{App, Style};
use crate::chem::{dot, element, len, sub};
use crate::io::formats;
use crate::io::trajectory::Program;
use crate::render::mesh_raster::{MeshMaterial, OutlineSpec};
use crate::render::Canvas;
use crate::surface::TransparencyMode;
use crate::ui::px;

impl App {
    pub(crate) fn rotate(&mut self, ax: f32, ay: f32) {
        let (s, c) = ax.sin_cos();
        let (t, d) = ay.sin_cos();
        let m = [[d, t * s, t * c], [0.0, c, -s], [-t, d * s, d * c]];
        let old = self.view.rot;
        for i in 0..3 {
            for j in 0..3 {
                self.view.rot[i][j] = (0..3).map(|k| m[i][k] * old[k][j]).sum();
            }
        }
    }

    pub(crate) fn visible(&self, i: usize) -> bool { self.view.show_h || self.mol.atoms[i].s != "H" }


    pub(crate) fn paint(&mut self, canvas: &mut Canvas) {
        let scale = self.scale();
        self.paint_scene(canvas, scale, 1.0, false, None);
    }

    pub(crate) fn paint_scene(
        &mut self,
        canvas: &mut Canvas,
        scale: f32,
        ratio: f32,
        for_export: bool,
        export_cam: Option<(f32, f32, f32)>,
    ) {
        let (w, h) = (canvas.w as f32, canvas.h as f32);
        let (k, pan_x, pan_y) = if let Some((ek, ex, ey)) = export_cam {
            (ek, ex, ey)
        } else {
            (w.min(h) / 2.0 / self.view.size * self.view.zoom, self.view.pan.0 * ratio, self.view.pan.1 * ratio)
        };
        if !for_export {
            self.view.last_k = k;
            self.view.last_size = (canvas.w, canvas.h);
        }
        let mut atom_colors = Vec::with_capacity(self.mol.atoms.len());
        let mut atom_cov = Vec::with_capacity(self.mol.atoms.len());
        self.view.projected = self.mol.atoms.iter().map(|a| {
            let v = self.view.rot.map(|row| dot(row, a.p));
            let (color, cov, vdw) = element(&a.s);
            atom_colors.push(color);
            atom_cov.push(cov);
            let r = match self.view.style {
                Style::BallAndStick => k * cov * 0.4,
                Style::Sphere => k * vdw,
                Style::Stick => (k * 0.08).max(0.5 * ratio),
            };
            (w / 2.0 + pan_x + v[0] * k, h / 2.0 + pan_y - v[1] * k, v[2] * k, r)
        }).collect();
        // Vẽ tất cả nguyên tử trước (từ xa tới gần), sau đó vẽ các liên kết trụ 3D theo bộ đệm độ sâu
        let mut atoms: Vec<usize> = (0..self.view.projected.len()).filter(|&i| self.visible(i)).collect();
        atoms.sort_by(|&a, &b| self.view.projected[a].2.total_cmp(&self.view.projected[b].2));
        let outlined = self.view.style != Style::Stick;
        for &i in &atoms {
            let (x, y, z, r) = self.view.projected[i];
            let color = atom_colors[i];
            let picked = !for_export && self.input.pick.contains(&i);
            canvas.ball(x, y, z, r, color, picked, outlined, ratio);
        }
        if self.view.style != Style::Sphere {
            let clip_pbc = self.mol.cell.is_some()
                && self.traj.trajectory.as_ref().is_some_and(|t| {
                    matches!(t.program, Program::Dcd | Program::Xtc | Program::Gro)
                });
            let mut bond_order: Vec<usize> = (0..self.mol.bonds.len())
                .filter(|&n| {
                    let b = &self.mol.bonds[n];
                    if !(self.visible(b.a) && self.visible(b.b)) {
                        return false;
                    }
                    if clip_pbc {
                        let max_d = (atom_cov[b.a] + atom_cov[b.b] + 1.0).max(3.5);
                        if len(sub(self.mol.atoms[b.a].p, self.mol.atoms[b.b].p)) > max_d {
                            return false;
                        }
                    }
                    true
                })
                .collect();
            bond_order.sort_by(|&m, &n| {
                let zm = self.view.projected[self.mol.bonds[m].a].2 + self.view.projected[self.mol.bonds[m].b].2;
                let zn = self.view.projected[self.mol.bonds[n].a].2 + self.view.projected[self.mol.bonds[n].b].2;
                zm.total_cmp(&zn)
            });
            for n in bond_order {
                let bond = &self.mol.bonds[n];
                let (va, vb) = (self.view.projected[bond.a], self.view.projected[bond.b]);
                let (ca, cb) = (atom_colors[bond.a], atom_colors[bond.b]);
                let (dx, dy, dz) = (vb.0 - va.0, vb.1 - va.1, vb.2 - va.2);
                // Pháp tuyến trên màn hình vuông góc với trục liên kết, hướng về phía `side`
                let side = self.view.rot.map(|row| dot(row, bond.side));
                let l = dx.hypot(dy);
                let (mut nx, mut ny) = if l > 1e-3 {
                    (-dy / l, dx / l)
                } else {
                    let sl = side[0].hypot(side[1]);
                    if sl > 1e-3 { (side[0] / sl, -side[1] / sl) } else { (1.0, 0.0) }
                };
                if nx * side[0] - ny * side[1] < 0.0 { (nx, ny) = (-nx, -ny); }
                let mut stroke = |off: f32, width: f32, from: f32, to: f32, c0: u32, c1: u32| {
                    let p = |t: f32| [va.0 + dx * t + nx * off * k, va.1 + dy * t + ny * off * k, va.2 + dz * t];
                    canvas.cylinder(p(from), p(to), (k * width).max(1.0), c0, c1);
                };
                if bond.dative {
                    // Liên kết cho-nhận / trạng thái chuyển tiếp: dạng nét đứt dọc trục 3D
                    const DASHES: [(f32, f32); 7] = [
                        (0.03, 0.11), (0.17, 0.25), (0.31, 0.39), (0.46, 0.54),
                        (0.61, 0.69), (0.75, 0.83), (0.89, 0.97),
                    ];
                    for (from, to) in DASHES {
                        let (c0, c1) = if to <= 0.5 { (ca, ca) } else if from >= 0.5 { (cb, cb) } else { (ca, cb) };
                        stroke(0.0, 0.11, from, to, c0, c1);
                    }
                } else if bond.aromatic && !self.view.kekule {
                    stroke(0.0, 0.13, 0.0, 1.0, ca, cb);
                    stroke(0.2, 0.06, 0.125, 0.275, ca, ca);
                    stroke(0.2, 0.06, 0.4, 0.6, ca, cb);
                    stroke(0.2, 0.06, 0.725, 0.875, cb, cb);
                } else {
                    match bond.order {
                        // Hai nét bằng nhau, đối xứng qua trục, luôn vuông góc với hướng nhìn
                        2 => { for off in [-0.1, 0.1] { stroke(off, 0.085, 0.0, 1.0, ca, cb); } }
                        3 => { for off in [-0.15, 0.0, 0.15] { stroke(off, 0.075, 0.0, 1.0, ca, cb); } }
                        _ => stroke(0.0, 0.16, 0.0, 1.0, ca, cb),
                    }
                }
            }
        }
        // Mũi tên 3D biểu diễn vector dịch chuyển của mode dao động (tùy chọn [Vec], hỗ trợ xuất PNG)
        if self.vib.vectors {
            if let (Some(vib), Some(idx)) = (&self.vib.vibrations, self.vib.mode) {
                if let Some(mode) = vib.modes.get(idx) {
                    let arrow_color = if mode.freq_cm1 < 0.0 { 0xdc2626 } else { 0x2563eb };
                    let arrow_scale = 0.55 + self.vib.amp * 1.4;
                    let shaft_w = (k * 0.075).max(1.8 * ratio);
                    let head_w = (k * 0.065).max(1.5 * ratio);
                    for (i, d) in mode.disp.iter().enumerate() {
                        if i >= self.view.projected.len() || !self.visible(i) { continue; }
                        let mag = len(*d);
                        if mag < 0.08 { continue; }
                        let va = self.view.projected[i];
                        let rv = self.view.rot.map(|row| dot(row, *d));
                        let len_px = arrow_scale * k;
                        let (vx, vy, vz) = (rv[0] * len_px, -rv[1] * len_px, rv[2] * len_px);
                        let start = [va.0, va.1, va.2];
                        let tip = [va.0 + vx, va.1 + vy, va.2 + vz];
                        canvas.cylinder(start, tip, shaft_w, arrow_color, arrow_color);
                        // Đầu mũi tên 3D hai cánh vuông góc trục chiếu
                        let l2 = vx.hypot(vy);
                        if l2 > 1e-2 {
                            let (ux, uy) = (vx / l2, vy / l2);
                            let (px, py) = (-uy, ux);
                            let back_len = (0.22 * k).min(l2 * 0.45);
                            let side_len = back_len * 0.48;
                            let back_z = vz * (back_len / l2.max(1e-3)).min(0.45);
                            for sgn in [-1.0f32, 1.0] {
                                let barb = [
                                    tip[0] - ux * back_len + px * side_len * sgn,
                                    tip[1] - uy * back_len + py * side_len * sgn,
                                    tip[2] - back_z,
                                ];
                                canvas.cylinder(tip, barb, head_w, arrow_color, arrow_color);
                            }
                        }
                    }
                }
            }
        }
        if self.view.symbols || self.view.numbers {
            for &i in &atoms {
                let a = &self.mol.atoms[i];
                if a.s == "H" { continue; }
                let (vx, vy, vz, vr) = self.view.projected[i];
                let symbol = if self.view.symbols { a.s.as_str() } else { "" };
                let number = if self.view.numbers { (i + 1).to_string() } else { String::new() };
                let label = format!("{symbol}{number}");
                let c = atom_colors[i];
                let lum = 0.299 * (c >> 16 & 255) as f32 + 0.587 * (c >> 8 & 255) as f32 + 0.114 * (c & 255) as f32;
                let text_color = if lum < 110.0 { 0xffffff } else { 0x101418 };
                let label_r = match self.view.style {
                    Style::BallAndStick | Style::Sphere => vr,
                    Style::Stick => k * atom_cov[i] * 0.4,
                };
                canvas.text_on_ball(&label, text_color, label_r, vx, vy, vz, vr);
            }
        }
        // Vẽ khung ô mạng đơn vị (12 cạnh, kiểm tra độ sâu theo bộ đệm z và hỗ trợ xuất PNG)
        if self.view.show_cell {
            if let Some([va, vb, vc]) = self.mol.cell.and_then(formats::cell_vectors) {
                let mut corners = [[0.0f32; 3]; 8];
                for idx in 0..8usize {
                    let fa = (idx & 1) as f32;
                    let fb = ((idx >> 1) & 1) as f32;
                    let fc = ((idx >> 2) & 1) as f32;
                    let world = [
                        fa * va[0] + fb * vb[0] + fc * vc[0] - self.mol.origin[0],
                        fa * va[1] + fb * vb[1] + fc * vc[1] - self.mol.origin[1],
                        fa * va[2] + fb * vb[2] + fc * vc[2] - self.mol.origin[2],
                    ];
                    let v = self.view.rot.map(|row| dot(row, world));
                    corners[idx] = [w / 2.0 + pan_x + v[0] * k, h / 2.0 + pan_y - v[1] * k, v[2] * k];
                }
                const EDGES: [(usize, usize); 12] = [
                    (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
                    (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
                ];
                let edge_w = (1.5 * ratio).max(1.2);
                for (a, b) in EDGES {
                    canvas.line_3d(corners[a], corners[b], edge_w, 0x64748b);
                }
            }
        }
        let show_surfaces = self.fields.surfaces.iter().any(|s| s.visible && !s.meshes.is_empty())
            && !self.surfaces_hidden_by_motion();
        if show_surfaces {
            self.paint_surfaces_3d(canvas, w, h, k, pan_x, pan_y, ratio);
        } else {
            canvas.resolve();
        }
        // Trục tọa độ ở góc dưới trái, vẽ trước lớp menu để không đè lên nút menu
        let unit = scale;
        let origin = (60.0 * unit, h - 60.0 * unit);
        let mut triad: Vec<(f32, f32, f32, &str, u32)> = [("X", 0xd62728), ("Y", 0x2ca02c), ("Z", 0x1f4fd6)]
            .into_iter().enumerate()
            .map(|(n, (name, color))| (self.view.rot[0][n], -self.view.rot[1][n], self.view.rot[2][n], name, color))
            .collect();
        triad.sort_by(|a, b| a.2.total_cmp(&b.2));
        if self.view.axes {
            for &(dx, dy, _, _, color) in &triad {
                let tip = (origin.0 + dx * 40.0 * unit, origin.1 + dy * 40.0 * unit);
                canvas.line_2d(origin, tip, 3.0 * unit, color);
                for side in [-1.0, 1.0] {
                    let back = (tip.0 - (dx * 9.0 + side * dy * 5.0) * unit, tip.1 - (dy * 9.0 - side * dx * 5.0) * unit);
                    canvas.line_2d(tip, back, 2.5 * unit, color);
                }
            }
            let axis_px = 12.5 * unit;
            for &(dx, dy, _, name, color) in &triad {
                let (x, y) = (origin.0 + dx * 51.0 * unit, origin.1 + dy * 51.0 * unit);
                let tw = Canvas::measure_text_ui(name, axis_px, true);
                canvas.text_ui(x.round() as i32 - tw / 2, y.round() as i32, name, color, axis_px, true, 1.0);
            }
        }
        if show_surfaces {
            self.paint_surface_legend(canvas, scale);
        }
        if !for_export {
            // Bảng menu bo góc bên trái kèm tiêu đề `☰ CMDView` (nhấp tiêu đề hoặc phím M để ẩn/hiện)
            let panel = self.menu_panel_rect_at(scale);
            let hdr = self.menu_toggle_rect_at(scale);
            canvas.rounded_rect(
                panel.0,
                panel.1,
                panel.2,
                panel.3,
                8.0 * scale,
                0xffffff,
                0xe2e8f0,
                0.96,
            );
            let icon_x = hdr.0 + px(8, scale);
            let icon_cy = hdr.1 + hdr.3 / 2;
            let bar_h = (1.4 * scale).round().max(1.0) as i32;
            let bar_w = px(11, scale);
            let bar_step = px(3, scale).max(bar_h + 1);
            let icon_y0 = icon_cy - bar_step - bar_h / 2;
            let bar_color = 0x1f2937;
            for k in 0..3 {
                let by = icon_y0 + k * bar_step;
                for dy in 0..bar_h {
                    for dx in 0..bar_w {
                        canvas.set(icon_x + dx, by + dy, bar_color);
                    }
                }
            }
            canvas.text_ui(icon_x + px(16, scale), icon_cy, "CMDView", 0x1f2937, 13.5 * scale, true, 1.0);
            if self.view.show_menu {
                // Ba chấm nhỏ ở góc phải tiêu đề menu, căn thẳng mép phải các nút
                let dot_y = icon_cy;
                let dot_r = (1.1 * scale).max(1.0);
                let dot_x0 = (hdr.0 + hdr.2 - px(18, scale)) as f32;
                for k in 0..3 {
                    canvas.circle_2d(dot_x0 + k as f32 * 4.0 * scale, dot_y as f32, dot_r, 0x64748b, 0x64748b);
                }
                let items = self.menu_items();
                for (row, item) in items.iter().enumerate() {
                    let r = self.menu_item_rect_at(row, scale);
                    let is_active = item.active == Some(true);
                    let is_hovered = self.view.menu_hover == Some(row) || self.view.menu_focus == Some(row);
                    crate::ui::widgets::draw_menu_button(canvas, r, &item.label, is_active, is_hovered, scale);
                    // Right-pointing chevron indicator on flyout submenu rows (View, Properties)
                    if super::menu::OpenSubmenu::from_menu_row(row).is_some() {
                        let chev_color = if is_active {
                            0xffffff
                        } else if is_hovered {
                            0x1e40af
                        } else {
                            0x64748b
                        };
                        let cx = r.0 + r.2 - px(10, scale);
                        let cy = r.1 + r.3 / 2;
                        let half = px(3, scale).max(2);
                        for step in 0..=half {
                            let x = cx - half + step;
                            let span = half - step;
                            for dy in -span..=span {
                                canvas.set(x, cy + dy, chev_color);
                            }
                        }
                    }
                }
                let modal_clear = !self.view.show_info
                    && self.dialogs.export_prompt.is_none()
                    && self.dialogs.traj_prompt.is_none()
                    && self.dialogs.error_prompt.is_none();
                if modal_clear {
                    if let Some(kind) = self.view.open_submenu {
                        let sub = self.submenu_layout_at(kind, canvas.w, canvas.h, scale);
                        let sp = sub.panel_r;
                        // Subtle drop shadow + rounded flyout card matching main menu style
                        canvas.rounded_rect(
                            sp.0 + px(2, scale),
                            sp.1 + px(2, scale),
                            sp.2,
                            sp.3,
                            8.0 * scale,
                            0x0f172a,
                            0x0f172a,
                            0.12,
                        );
                        canvas.rounded_rect(sp.0, sp.1, sp.2, sp.3, 8.0 * scale, 0xffffff, 0xe2e8f0, 0.98);
                        let sub_items = self.submenu_items(kind);
                        for (idx, sitem) in sub_items.iter().enumerate() {
                            let r = sub.items[idx];
                            let is_hovered = self.view.sub_hover == Some(idx) || self.view.sub_focus == Some(idx);
                            crate::ui::widgets::draw_ui_button_state(
                                canvas,
                                r,
                                &sitem.label,
                                sitem.active,
                                is_hovered,
                                sitem.enabled,
                                true,
                                scale,
                            );
                        }
                        if let Some((row, opacity)) = self.view.sub_tooltip.render_state_at(std::time::Instant::now()) {
                            if let Some(sitem) = sub_items.get(row) {
                                let (tip_r, lines) =
                                    self.submenu_tooltip_layout_at(kind, row, canvas.w, canvas.h, scale);
                                crate::ui::widgets::draw_tooltip_box(
                                    canvas,
                                    tip_r,
                                    &sitem.tooltip_spec(),
                                    &lines,
                                    opacity,
                                    scale,
                                );
                            }
                        }
                    }
                    if let Some((row, opacity)) = self.view.tooltip.render_state_at(std::time::Instant::now()) {
                        let open_row = self.view.open_submenu.map(super::menu::OpenSubmenu::menu_row);
                        if open_row != Some(row) {
                            if let Some(item) = items.get(row) {
                                let (tip_r, lines) = self.menu_tooltip_layout_at(row, canvas.w, canvas.h, scale);
                                crate::ui::widgets::draw_tooltip_box(
                                    canvas,
                                    tip_r,
                                    &item.tooltip_spec(),
                                    &lines,
                                    opacity,
                                    scale,
                                );
                            }
                        }
                    }
                }
            }
        }
        if !for_export && self.view.show_info {
            let (bx, by, box_w, box_h, lines) = self.info_box();
            let pad_x = px(14, scale);
            let pad_y = px(12, scale);
            let line_h = px(15, scale);
            canvas.rect(bx, by, box_w, box_h, 0xf8fafc, 0x94a3b8, 0.94);
            for (idx, line) in lines.iter().enumerate() {
                let color = if idx == 0 { 0x0f172a } else if idx == lines.len() - 1 { 0x64748b } else { 0x334155 };
                canvas.text(bx + pad_x, by + pad_y + idx as i32 * line_h, line, color, scale);
            }
        }
        if !for_export {
            if let Some(input) = &self.dialogs.export_prompt {
                let lay = self.export_box();
                let (bx, by, box_w, box_h) = lay.box_r;
                let dpi = self.parsed_prompt_dpi();
                let (pw, ph, _) = self.export_dims(dpi);
                canvas.rect(bx, by, box_w, box_h, 0xf8fafc, 0x94a3b8, 0.96);
                canvas.text(bx + px(14, scale), by + px(12, scale), "Export Publication PNG", 0x0f172a, scale);
                canvas.text(bx + px(14, scale), by + px(34, scale), "Resolution (DPI):", 0x334155, scale);
                // Ô nhập giá trị DPI (hỗ trợ bôi đen, mũi tên trái/phải, Delete)
                input.paint(canvas, lay.field_r, scale);
                let size_text = format!("Output: {pw} x {ph} px ({dpi} DPI)");
                canvas.text(bx + px(14, scale), by + px(56, scale), &size_text, 0x64748b, scale);
                // Nút Export và Cancel đồng bộ giao diện nút bo góc
                let m = self.input.mouse;
                crate::ui::widgets::draw_button_ex(canvas, lay.ok_r, "Export", true, crate::ui::rect::contains(lay.ok_r, m), scale);
                crate::ui::widgets::draw_button_ex(canvas, lay.cancel_r, "Cancel", false, crate::ui::rect::contains(lay.cancel_r, m), scale);
            }
            if let Some(prompt) = &self.dialogs.traj_prompt {
                let lay = self.traj_box();
                let (bx, by, box_w, box_h) = lay.box_r;
                let (start, stop, interval, count) = self.parsed_traj_range();
                canvas.rect(bx, by, box_w, box_h, 0xf8fafc, 0x94a3b8, 0.96);
                let heading = match prompt.program {
                    Program::Dcd => "Load DCD Trajectory",
                    Program::Xtc => "Load XTC Trajectory",
                    Program::Xyz => "Load XYZ Trajectory",
                    Program::Pdb => "Load PDB Trajectory",
                    Program::Gro => "Load GRO Trajectory",
                    Program::Xdatcar => "Load XDATCAR Trajectory",
                    _ => "Load Trajectory",
                };
                canvas.text(bx + px(14, scale), by + px(12, scale), heading, 0x0f172a, scale);
                let fname = prompt.path.file_name().and_then(|s| s.to_str()).unwrap_or("trajectory");
                let subtitle = format!("{fname} ({} atoms, {} frames)", prompt.natom, prompt.total_frames);
                let sub_trim: String = subtitle.chars().take(46).collect();
                canvas.text(bx + px(14, scale), by + px(30, scale), &sub_trim, 0x64748b, scale);

                let labels = ["Start frame:", "Stop frame:", "Interval (step):"];
                for (i, label) in labels.iter().enumerate() {
                    let fr = lay.field_r[i];
                    canvas.text(bx + px(14, scale), fr.1 + (fr.3 - px(8, scale)) / 2, label, 0x334155, scale);
                    if i == prompt.focused {
                        prompt.fields[i].paint(canvas, fr, scale);
                    } else {
                        canvas.rect(fr.0, fr.1, fr.2, fr.3, 0xffffff, 0x94a3b8, 1.0);
                        canvas.text(fr.0 + px(6, scale), fr.1 + (fr.3 - px(8, scale)) / 2, &prompt.fields[i].text, 0x0f172a, scale);
                    }
                }
                let preview = if interval == 1 {
                    format!("Will load: {count} frames ({start}..={stop}, all)")
                } else {
                    format!("Will load: {count} frames ({start}..={stop}, step {interval})")
                };
                canvas.text(bx + px(14, scale), by + px(132, scale), &preview, 0x2563eb, scale);

                let m = self.input.mouse;
                crate::ui::widgets::draw_button_ex(canvas, lay.ok_r, "Load", true, crate::ui::rect::contains(lay.ok_r, m), scale);
                crate::ui::widgets::draw_button_ex(canvas, lay.cancel_r, "Cancel", false, crate::ui::rect::contains(lay.cancel_r, m), scale);
            }
            if let Some(lines) = &self.dialogs.error_prompt {
                let (bx, by, box_w, box_h, ok_r) = self.error_box(lines);
                canvas.rect(bx, by, box_w, box_h, 0xf8fafc, 0xdc2626, 1.0);
                canvas.text(bx + px(14, scale), by + px(12, scale), "Cannot Load DCD Trajectory", 0xb91c1c, scale);
                for (i, line) in lines.iter().enumerate() {
                    canvas.text(bx + px(14, scale), by + px(34, scale) + i as i32 * px(15, scale), line, 0x1e293b, scale);
                }
                crate::ui::widgets::draw_button_ex(canvas, ok_r, "OK", true, crate::ui::rect::contains(ok_r, self.input.mouse), scale);
            }
        }
    }

    pub(crate) fn surfaces_hidden_by_motion(&self) -> bool {
        self.vib.playing
            || (self.vib.mode.is_some() && self.vib.phase.sin().abs() > 1e-4)
            || self.traj.playing
            || (self.traj.trajectory.is_some() && self.traj.current_step > 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_surfaces_3d(
        &self,
        canvas: &mut Canvas,
        w: f32,
        h: f32,
        k: f32,
        pan_x: f32,
        pan_y: f32,
        ratio: f32,
    ) {
        struct PreparedMesh {
            pos_screen: Vec<[f32; 3]>,
            nrm_view: Vec<[f32; 3]>,
            vert_colors: Vec<u32>,
            surf_idx: usize,
            mesh_idx: usize,
        }

        let mut prepared = Vec::new();
        let mut has_opaque_tri = false;
        let mut has_trans_tri = false;

        for (si, surf) in self.fields.surfaces.iter().enumerate() {
            if !surf.visible {
                continue;
            }
            let app = &surf.appearance;
            let is_opaque = !app.wireframe && !app.dots && app.opacity >= 0.995;
            let is_trans = !app.wireframe && !app.dots && app.opacity < 0.995;
            for (mi, mesh) in surf.meshes.iter().enumerate() {
                if mesh.is_empty() {
                    continue;
                }
                if is_opaque {
                    has_opaque_tri = true;
                } else if is_trans {
                    has_trans_tri = true;
                }
                let mut pos_screen = Vec::with_capacity(mesh.pos.len());
                for p in &mesh.pos {
                    let v = self.view.rot.map(|row| dot(row, *p));
                    pos_screen.push([
                        w * 0.5 + pan_x + v[0] * k,
                        h * 0.5 + pan_y - v[1] * k,
                        v[2] * k,
                    ]);
                }
                let mut nrm_view = Vec::with_capacity(mesh.nrm.len());
                for n in &mesh.nrm {
                    let rv = self.view.rot.map(|row| dot(row, *n));
                    nrm_view.push(rv);
                }
                let vert_colors = if surf.is_mapped() && mesh.val.len() == mesh.pos.len() {
                    mesh.val
                        .iter()
                        .map(|&val| {
                            app.colormap.sample_value(
                                val,
                                app.map_min,
                                app.map_max,
                                app.colormap_reverse,
                            )
                        })
                        .collect()
                } else {
                    vec![if mesh.sign >= 0 {
                        app.pos_color
                    } else {
                        app.neg_color
                    }]
                };
                prepared.push(PreparedMesh {
                    pos_screen,
                    nrm_view,
                    vert_colors,
                    surf_idx: si,
                    mesh_idx: mi,
                });
            }
        }

        let make_mat = |app: &crate::surface::Appearance, surface_id: u16| MeshMaterial {
            opacity: app.opacity,
            ambient: app.ambient,
            diffuse: app.diffuse,
            specular: app.specular,
            shininess: app.shininess,
            rim_strength: app.rim_strength,
            cel_bands: app.cel_bands,
            mesh_overlay: app.mesh_overlay,
            flat_shading: app.flat_shading,
            all_layers: app.layer_mode == TransparencyMode::AllLayers,
            surface_id,
        };

        // Pass 1: opaque surfaces, wireframes, and dots (depth-tested with atoms & bonds)
        if has_opaque_tri {
            canvas.buf.reset_surface();
        }
        let mut opaque_outlines: Vec<OutlineSpec> = Vec::new();
        for pm in &prepared {
            let surf = &self.fields.surfaces[pm.surf_idx];
            let mesh = &surf.meshes[pm.mesh_idx];
            let app = &surf.appearance;
            if app.wireframe {
                canvas.draw_surface_wireframe(
                    &pm.pos_screen,
                    &pm.vert_colors,
                    &mesh.tri,
                    (1.1 * ratio).max(0.9),
                );
            } else if app.dots {
                let mat = make_mat(app, 0);
                canvas.draw_surface_dots(
                    &pm.pos_screen,
                    &pm.nrm_view,
                    &pm.vert_colors,
                    (1.4 * ratio).max(1.0),
                    &mat,
                );
            } else if app.opacity >= 0.995 {
                opaque_outlines.push(OutlineSpec {
                    enabled: app.outline,
                    width_px: app.outline_width * ratio,
                    color: app.outline_color,
                });
                let sid = opaque_outlines.len() as u16;
                let mat = make_mat(app, sid);
                canvas.draw_surface_mesh(
                    &pm.pos_screen,
                    &pm.nrm_view,
                    &pm.vert_colors,
                    &mesh.tri,
                    &mat,
                );
            }
        }

        // Resolve anti-aliased atom/bond edges before outlines & transparent overlay
        canvas.resolve();

        if has_opaque_tri {
            canvas.apply_surface_outlines(&opaque_outlines, (0.28 * k).max(6.0), false);
        }

        // Pass 2: transparent surfaces -> dedicated surface layer + outlines + composite
        if has_trans_tri {
            canvas.buf.reset_surface();
            let mut trans_outlines: Vec<OutlineSpec> = Vec::new();
            for pm in &prepared {
                let surf = &self.fields.surfaces[pm.surf_idx];
                let mesh = &surf.meshes[pm.mesh_idx];
                let app = &surf.appearance;
                if app.wireframe || app.dots || app.opacity >= 0.995 {
                    continue;
                }
                trans_outlines.push(OutlineSpec {
                    enabled: app.outline,
                    width_px: app.outline_width * ratio,
                    color: app.outline_color,
                });
                let sid = trans_outlines.len() as u16;
                let mat = make_mat(app, sid);
                canvas.draw_surface_mesh(
                    &pm.pos_screen,
                    &pm.nrm_view,
                    &pm.vert_colors,
                    &mesh.tri,
                    &mat,
                );
            }
            canvas.apply_surface_outlines(&trans_outlines, (0.28 * k).max(6.0), true);
            canvas.composite_surface_layer();
        }
    }

    /// Draw a clean colormap legend bar at the bottom-right when any visible surface is scalar-mapped.
    fn paint_surface_legend(&self, canvas: &mut Canvas, scale: f32) {
        let Some(surf) = self
            .fields
            .surfaces
            .iter()
            .find(|s| s.visible && s.is_mapped())
        else {
            return;
        };
        let (m_label, native_ev) = if surf.mapped_computed_esp {
            ("ESP", false)
        } else {
            surf.mapped_field
                .and_then(|m_idx| self.fields.grids.get(m_idx))
                .map_or(("Mapped", false), |g| (g.kind.label(), g.native_ev))
        };
        let app = &surf.appearance;
        let factor = app.map_units.factor_from_native(native_ev);
        let vmin = app.map_min * factor;
        let vmax = app.map_max * factor;
        let vmid = 0.5 * (vmin + vmax);

        let bar_w = px(180, scale).min((canvas.w - px(40, scale)).max(px(90, scale)));
        let bar_h = px(12, scale).max(6);
        let pad_x = px(10, scale);
        let pad_y = px(8, scale);
        let card_w = bar_w + 2 * pad_x;
        let card_h = px(52, scale);
        let margin = px(14, scale);
        let x0 = (canvas.w - card_w - margin).max(margin);
        let y0 = (canvas.h - card_h - margin).max(margin);

        canvas.rounded_rect(x0, y0, card_w, card_h, 6.0 * scale, 0xffffff, 0xcbd5e1, 0.94);

        let title = format!("{m_label} ({})", app.map_units.label());
        canvas.text_ui(
            x0 + pad_x,
            y0 + pad_y + px(5, scale),
            &title,
            0x1f2937,
            11.0 * scale,
            true,
            1.0,
        );

        let bx = x0 + pad_x;
        let by = y0 + pad_y + px(15, scale);
        for dx in 0..bar_w {
            let t = if bar_w > 1 {
                dx as f32 / (bar_w - 1) as f32
            } else {
                0.5
            };
            let col = app.colormap.sample(t, app.colormap_reverse);
            for dy in 0..bar_h {
                canvas.set(bx + dx, by + dy, col);
            }
        }
        canvas.rect(bx, by, bar_w, bar_h, 0x000000, 0x64748b, 0.0);

        let tick_y = by + bar_h + px(9, scale);
        let tick_px = 10.0 * scale;
        let s_min = fmt_legend_val(vmin);
        let s_mid = fmt_legend_val(vmid);
        let s_max = fmt_legend_val(vmax);
        canvas.text_ui(bx, tick_y, &s_min, 0x334155, tick_px, false, 1.0);
        let mw = Canvas::measure_text_ui(&s_mid, tick_px, false);
        canvas.text_ui(bx + (bar_w - mw) / 2, tick_y, &s_mid, 0x334155, tick_px, false, 1.0);
        let rw = Canvas::measure_text_ui(&s_max, tick_px, false);
        canvas.text_ui(bx + bar_w - rw, tick_y, &s_max, 0x334155, tick_px, false, 1.0);
    }

    pub(crate) fn hit_atom(&self) -> Option<(usize, f32)> {
        if self.view.projected.len() != self.mol.atoms.len() { return None; }
        (0..self.view.projected.len())
            .filter_map(|i| {
                let v = self.view.projected[i];
                if !self.visible(i) { return None; }
                let d = (v.0 - self.input.mouse.0).hypot(v.1 - self.input.mouse.1);
                if d < v.3.max(6.0) {
                    let z = v.2 + (v.3 * v.3 - d * d).max(0.0).sqrt();
                    Some((i, z))
                } else {
                    None
                }
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    pub(crate) fn hit_bond(&self) -> Option<(usize, f32)> {
        if self.view.style == Style::Sphere || self.view.projected.len() != self.mol.atoms.len() { return None; }
        let (mx, my) = self.input.mouse;
        let k = self.view.last_k;
        self.mol.bonds.iter().enumerate()
            .filter_map(|(n, bond)| {
                if !self.visible(bond.a) || !self.visible(bond.b) { return None; }
                let (va, vb) = (self.view.projected[bond.a], self.view.projected[bond.b]);
                let (dx, dy) = (vb.0 - va.0, vb.1 - va.1);
                let len2 = dx * dx + dy * dy;
                if len2 < 1e-4 { return None; }
                let t = (((mx - va.0) * dx + (my - va.1) * dy) / len2).clamp(0.0, 1.0);
                let dist = (mx - (va.0 + dx * t)).hypot(my - (va.1 + dy * t));
                let tol = if bond.dative {
                    (k * 0.08).max(6.0)
                } else if bond.aromatic && !self.view.kekule {
                    (k * 0.22).max(8.0)
                } else {
                    match bond.order {
                        2 => (k * 0.16).max(7.0),
                        3 => (k * 0.22).max(8.0),
                        _ => (k * 0.08).max(6.0),
                    }
                };
                if dist <= tol {
                    let z = va.2 + (vb.2 - va.2) * t;
                    Some((n, z))
                } else {
                    None
                }
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

}

fn fmt_legend_val(v: f32) -> String {
    let av = v.abs();
    if av == 0.0 || av < 1e-6 {
        "0".to_string()
    } else if av >= 100.0 {
        format!("{v:.0}")
    } else if av >= 10.0 {
        format!("{v:.1}")
    } else if av >= 1.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.3}")
    }
}
