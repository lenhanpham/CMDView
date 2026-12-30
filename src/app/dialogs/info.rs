//! Hộp thoại thông tin ứng dụng, cấu trúc, quỹ đạo và ô mạng đơn vị.

use crate::app::App;
use crate::io::trajectory::{Program, Trajectory};
use crate::render::Canvas;
use crate::ui::{px, rect};

impl App {
    pub(crate) fn info_box(&self) -> (i32, i32, i32, i32, Vec<String>) {
        let scale = self.scale();
        let mut lines = vec![
            format!("{} v{}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")),
            "Chemistry, Materials & Drug Discovery View".to_string(),
            "Developer: Le Nhan Pham".to_string(),
            "GitHub: github.com/lenhanpham/CMDView".to_string(),
            format!("Renderer: {}", self.renderer_status_line()),
            format!("Compute: {}", self.fields.compute.status_text()),
        ];
        if let Some(p) = &self.mol.source_path {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !name.is_empty() {
                lines.push(format!("Topology: {name} ({} atoms)", self.mol.atoms.len()));
            }
        }
        if let Some(p) = &self.traj.trajectory_path {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !name.is_empty() {
                let kind = match self.traj.trajectory.as_ref().map(|t| t.program) {
                    Some(Program::Xtc) => "XTC",
                    _ => "DCD",
                };
                let n = self.traj.trajectory.as_ref().map_or(0, Trajectory::len);
                let range_str = self
                    .traj
                    .trajectory
                    .as_ref()
                    .and_then(|t| t.range)
                    .filter(|r| r.is_sliced())
                    .map(|r| format!("/{} frames, {}..={} step {}", r.total_frames, r.start_frame, r.stop_frame, r.interval))
                    .unwrap_or_else(|| " frames".to_string());
                lines.push(format!("{kind}: {name} ({n}{range_str}, matched by atom order)"));
            }
        } else if let Some(traj) = &self.traj.trajectory {
            if let Some(r) = traj.range {
                let kind = match traj.program {
                    Program::Xyz => "XYZ",
                    Program::Pdb => "PDB",
                    Program::Gro => "GRO",
                    Program::Xdatcar => "XDATCAR",
                    _ => "Trajectory",
                };
                if r.is_sliced() {
                    lines.push(format!(
                        "{kind} Trajectory: {}/{} frames, {}..={} step {}",
                        traj.len(), r.total_frames, r.start_frame, r.stop_frame, r.interval
                    ));
                } else {
                    lines.push(format!("{kind} Trajectory: {} frames", traj.len()));
                }
            }
        }
        if let Some(traj) = &self.traj.trajectory {
            if let Some(info) = &traj.dcd_info {
                if !info.title.is_empty() {
                    let t: String = info.title.chars().take(68).collect();
                    lines.push(format!("DCD title: {t}"));
                }
                if info.delta > 0.0 {
                    lines.push(format!("DCD timestep: {:.4} AKMA (~{:.2} fs)", info.delta, info.delta * 48.88821));
                }
                if info.nset_mismatch {
                    lines.push(format!(
                        "Note: DCD header NSET={} differs from actual frames={}",
                        info.nset_header,
                        traj.len()
                    ));
                }
            }
            if let Some(info) = &traj.xtc_info {
                if info.precision > 0.0 {
                    lines.push(format!(
                        "XTC time: {:.2} .. {:.2} ps (precision {:.0})",
                        info.time_start_ps, info.time_end_ps, info.precision
                    ));
                } else {
                    lines.push(format!(
                        "XTC time: {:.2} .. {:.2} ps",
                        info.time_start_ps, info.time_end_ps
                    ));
                }
            }
            if let Some(note) = &traj.truncated_note {
                lines.push(format!("Note: {note}"));
            }
        }
        if let Some([a, b, c, al, be, ga]) = self.mol.cell {
            lines.push(format!("Unit Cell: a={a:.3} b={b:.3} c={c:.3} A | {al:.1} {be:.1} {ga:.1} deg"));
        }
        if self.fields.has_any() {
            let wf_tag = self
                .fields
                .wavefunction
                .as_ref()
                .map_or_else(String::new, |wf| format!("{} BF / {} MOs, ", wf.nbf, wf.orbitals.len()));
            lines.push(format!(
                "Volumetric: {wf_tag}{} field{}, {} active surface{} (Press F)",
                self.fields.grids.len(),
                if self.fields.grids.len() == 1 { "" } else { "s" },
                self.fields.surfaces.len(),
                if self.fields.surfaces.len() == 1 { "" } else { "s" },
            ));
        }
        lines.push("(Click outside or press I / Esc to close)".to_string());
        let max_tw = lines.iter().map(|s| Canvas::measure_text(s, scale)).max().unwrap_or(0);
        let pad_x = px(14, scale);
        let pad_y = px(12, scale);
        let line_h = px(15, scale);
        let box_w = max_tw + pad_x * 2;
        let box_h = lines.len() as i32 * line_h + pad_y * 2 - px(4, scale);
        let bx = (self.view.last_size.0 - box_w) / 2;
        let by = (self.view.last_size.1 - box_h) / 2;
        (bx, by, box_w, box_h, lines)
    }

    pub(crate) fn in_info_box(&self) -> bool {
        let (bx, by, box_w, box_h, _) = self.info_box();
        rect::contains((bx, by, box_w, box_h), self.input.mouse)
    }

}
