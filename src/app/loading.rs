//! Nạp file cấu trúc và gắn quỹ đạo DCD/XTC/XYZ/PDB/GRO vào `App`.

use super::{App, PendingTraj, TrajPrompt};
use crate::chem::bonds::Method;
use crate::chem::{len, sub};
use crate::io::{export, formats};
use crate::io::trajectory::{Program, Trajectory};
use crate::io::vibrations::SpectrumKind;
use crate::io::volumetric::FieldSource;
use crate::io::xtc::XtcReader;
use crate::ui::TextInput;
use std::fs::File;
use std::path::Path;

impl App {
    pub(crate) fn open(&mut self, path: &Path) {
        match formats::format_id(path).as_str() {
            "dcd" => {
                self.open_dcd(path);
                return;
            }
            "xtc" => {
                self.open_xtc(path);
                return;
            }
            _ => {}
        }
        let loader = formats::find_loader(path);
        let (formats::Structure { mut atoms, bonds: file_bonds, cell }, mut decoded_field) =
            if let Some(open_snap) = loader.and_then(|l| l.open_snapshot) {
                match open_snap(path) {
                    Ok((structure, src_opt)) => (structure, src_opt),
                    Err(Some(reason)) => {
                        self.show_open_error(&format!("Failed to read {}: {reason}", path.display()));
                        return;
                    }
                    Err(None) => {
                        self.message = format!("Failed to read file: {}", path.display());
                        return;
                    }
                }
            } else {
                let Some(structure) = formats::open(path) else {
                    if let Some(reason) = formats::diagnose_open_error(path) {
                        self.show_open_error(&format!("Failed to read {}: {reason}", path.display()));
                    } else {
                        self.message = format!("Failed to read file: {}", path.display());
                    }
                    return;
                };
                let field_src = loader.and_then(|l| l.field_source).and_then(|f| f(path));
                (structure, field_src)
            };

        // Attach rule: if a volumetric field or wavefunction file matches the already-loaded
        // molecule, attach the already-decoded snapshot without re-reading the file or resetting the scene.
        if super::fields::molecules_match(&self.mol.atoms, self.mol.origin, &atoms) {
            if let Some(src) = decoded_field.take() {
                let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("field");
                match src {
                    FieldSource::Grids(grids) => {
                        let count = grids.len();
                        let range = self.fields.add_grids(grids);
                        self.view.analyse_avail = None;
                        let added_first = range.start;
                        if self.fields.surfaces.is_empty() && !range.is_empty() {
                            let _ = self.fields.create_surface_for_field(added_first, self.mol.origin);
                        } else if !range.is_empty() {
                            self.fields.selected_field = Some(added_first);
                            if self.fields.diff_b.is_none() || self.fields.diff_b == self.fields.diff_a {
                                self.fields.diff_b = Some(added_first);
                            }
                        }
                        self.message = format!(
                            "Attached {count} field{} from {fname} ({} total)",
                            if count == 1 { "" } else { "s" },
                            self.fields.grids.len()
                        );
                        return;
                    }
                    FieldSource::Wavefunction(wf) => {
                        let nmo = wf.orbitals.len();
                        let nbf = wf.nbf;
                        let homo = wf.alpha_homo_index();
                        let unrestricted = wf.unrestricted;
                        self.surf_win.active_input = None;
                        self.surf_win.drag = None;
                        self.fields.set_wavefunction(wf);
                        self.refresh_compute_source();
                        self.view.analyse_avail = None;
                        self.props_win.attached_wf_path = Some(path.to_path_buf());
                        self.props_win.wf_format_id = Some(formats::format_id(path));
                        self.props_win.data = None;
                        if self.props_win.want {
                            self.refresh_properties_data();
                        }
                        self.surf_win.tab = super::SurfaceTab::Orbitals;
                        if !unrestricted {
                            self.surf_win.spin_filter = None;
                        }
                        self.surf_win.selected_mo = homo;
                        self.surf_win.hover_mo = None;
                        self.surf_win.dens_scroll = 0;
                        self.surf_win.hover_dens = None;
                        let vis_rows = self.surface_visible_list_rows();
                        self.surf_win.field_scroll = self
                            .surf_win
                            .field_scroll
                            .min(self.fields.grids.len().saturating_sub(vis_rows));
                        let max_scroll = nmo.saturating_sub(vis_rows);
                        self.surf_win.mo_scroll =
                            homo.map_or(0, |h| h.saturating_sub(4)).min(max_scroll);
                        if let Some(sid) = self.color_win.surface_id
                            && !self.fields.surfaces.iter().any(|s| s.id == sid)
                        {
                            self.close_color_picker();
                        }
                        self.message = format!("Attached wavefunction from {fname} ({nbf} BF, {nmo} MOs)");
                        return;
                    }
                }
            }
        }
        // Ưu tiên căn tâm theo ô mạng đơn vị nếu có; ngược lại dùng tâm hộp bao hệ phân tử
        let center = cell
            .and_then(formats::cell_vectors)
            .map(super::cell_center)
            .unwrap_or_else(|| super::bounding_center(atoms.iter().map(|a| a.p)));
        for a in &mut atoms { a.p = sub(a.p, center); }
        self.mol.origin = center;
        self.mol.source_path = Some(path.to_path_buf());
        self.mol.analysis_path = Some(path.to_path_buf());
        let initial_policy = if decoded_field.is_some() {
            export::SaveTargetPolicy::DirectSaveAs
        } else {
            export::classify_source_file(path, atoms.len())
        };
        self.mol.save_policy = initial_policy;
        self.mol.source_fingerprint =
            if initial_policy == export::SaveTargetPolicy::InPlaceSingleSet {
                export::fingerprint_file(path)
            } else {
                None
            };
        self.mol.source_record_count =
            if initial_policy == export::SaveTargetPolicy::MultiSetWarnSaveAs {
                2
            } else {
                1
            };
        self.mol.gaussian_template = if initial_policy == export::SaveTargetPolicy::InPlaceSingleSet
            && export::is_gaussian_input_path(path)
        {
            std::fs::read(path)
                .ok()
                .map(|b| String::from_utf8_lossy(&b).into_owned())
        } else {
            None
        };
        self.traj.trajectory = None;
        self.traj.trajectory_path = None;
        self.dialogs.traj_prompt = None;
        self.dialogs.error_prompt = None;
        self.dialogs.save_warn_prompt = None;
        self.traj.step_label = None;
        self.traj.current_step = 0;
        self.traj.stride = 1;
        self.traj.stride_input = None;
        self.traj.playing = false;
        self.plot.dragging = false;
        self.plot.want = false;
        self.plot.hover = None;
        self.vib.vibrations = None;
        self.vib.mode = None;
        self.vib.playing = false;
        self.vib_win.scroll = 0;
        self.vib_win.hover = None;
        self.vib.scale_factor = 1.0;
        self.vib.scale_input = None;
        self.vib.amp_input = None;
        self.vib_win.want = false;
        self.spectra.want = false;
        self.spectra.kind = SpectrumKind::Ir;
        self.uvvis.spectrum = None;
        self.uvvis.want = false;
        self.uvvis.selected = None;
        self.uvvis.hover_row = None;
        self.uvvis.scroll = 0;
        self.uvvis.fwhm_input = None;
        self.props_win.want = false;
        self.props_win.data = None;
        self.props_win.attached_wf_path = None;
        self.props_win.wf_format_id = matches!(&decoded_field, Some(FieldSource::Wavefunction(_)))
            .then(|| formats::format_id(path));
        self.props_win.tab = super::PropsTab::Summary;
        self.props_win.charge_scheme = 0;
        self.props_win.scroll = 0;
        self.props_win.hover_row = None;
        self.props_win.selected_atom = None;
        self.props_win.scrollbar = crate::ui::ScrollbarState::default();
        self.fields.clear();
        self.surf_win.want = false;
        self.surf_win.tab = super::SurfaceTab::Fields;
        self.surf_win.spin_filter = None;
        self.surf_win.selected_mo = None;
        self.surf_win.mo_scroll = 0;
        self.surf_win.hover_mo = None;
        self.surf_win.dens_scroll = 0;
        self.surf_win.hover_dens = None;
        self.surf_win.field_scroll = 0;
        self.surf_win.hover_field = None;
        self.surf_win.drag = None;
        self.surf_win.active_input = None;
        self.view.open_submenu = None;
        self.view.sub_hover = None;
        self.view.sub_focus = None;
        self.view.sub_tooltip.clear();
        self.view.analyse_avail = None;
        self.mol.cell = cell;
        self.view.size = atoms.iter().map(|a| len(a.p)).fold(1.0, f32::max) + 1.0;
        self.message = format!("{}: {} atoms", path.display(), atoms.len());
        self.mol.atoms = atoms;
        self.mol.elem_cache_dirty = true;
        self.bump_geometry_rev();
        self.rebuild_pairs();
        // Ưu tiên bậc liên kết có sẵn trong file; thiếu H thì dùng độ dài
        self.mol.method = if !file_bonds.is_empty() { Method::File }
            else if self.mol.atoms.iter().any(|a| a.s == "H") { Method::Valence }
            else { Method::Length };
        self.mol.file_bonds = file_bonds;
        self.perceive();
        self.reset();

        // Nếu định dạng đăng ký hỗ trợ quỹ đạo nhiều khung hình (>= 2 khung), mở hộp thoại chọn khoảng khung hình
        if let Some(load_traj) = loader.and_then(|l| l.range_trajectory) {
            if let Some(traj) = load_traj(path) {
                self.mol.source_record_count = self.mol.source_record_count.max(traj.len());
                self.mol.save_policy = export::SaveTargetPolicy::MultiSetWarnSaveAs;
                self.open_traj_prompt_indexed(path, traj);
            }
        }

        // Install volumetric fields (cube/cub/VASP grids) or wavefunctions (fchk/fch/molden/gbw)
        // already decoded in the single snapshot above.
        if let Some(src) = decoded_field {
            match src {
                FieldSource::Grids(grids) => {
                    let count = grids.len();
                    let range = self.fields.add_grids(grids);
                    if !range.is_empty() {
                        let _ = self.fields.create_surface_for_field(range.start, self.mol.origin);
                    }
                    self.surf_win.tab = super::SurfaceTab::Fields;
                    self.message = format!(
                        "{}: {} atoms, {} field{}",
                        path.display(),
                        self.mol.atoms.len(),
                        count,
                        if count == 1 { "" } else { "s" }
                    );
                }
                FieldSource::Wavefunction(wf) => {
                    let nmo = wf.orbitals.len();
                    let nbf = wf.nbf;
                    let homo = wf.alpha_homo_index();
                    self.fields.set_wavefunction(wf);
                    self.refresh_compute_source();
                    self.surf_win.tab = super::SurfaceTab::Orbitals;
                    self.surf_win.selected_mo = homo;
                    let max_scroll = nmo.saturating_sub(self.surface_visible_list_rows());
                    self.surf_win.mo_scroll =
                        homo.map_or(0, |h| h.saturating_sub(4)).min(max_scroll);
                    self.message = format!(
                        "{}: {} atoms, {} BF, {} MOs",
                        path.display(),
                        self.mol.atoms.len(),
                        nbf,
                        nmo
                    );
                }
            }
        }
    }
    pub(crate) fn open_traj_prompt_indexed(&mut self, path: &Path, traj: Trajectory) {
        let program = traj.program;
        let natom = traj.natom;
        let total = traj.len();
        let kind_name = match program {
            Program::Xyz => "XYZ",
            Program::Pdb => "PDB",
            Program::Gro => "GRO",
            Program::Xdatcar => "XDATCAR",
            _ => "Trajectory",
        };
        self.view.show_info = false;
        self.close_export_prompt();
        self.dialogs.save_warn_prompt = None;
        self.dialogs.traj_prompt = Some(TrajPrompt {
            program,
            path: path.to_path_buf(),
            natom,
            total_frames: total,
            pending: PendingTraj::Indexed(traj),
            fields: [
                TextInput::new_selected("1".into(), false, 9),
                TextInput::new_selected(total.to_string(), false, 9),
                TextInput::new_selected("1".into(), false, 9),
            ],
            focused: 0,
        });
        self.message = format!(
            "{kind_name} trajectory ready ({natom} atoms, {total} frames): set Start, Stop, Interval and press Enter or click Load"
        );
    }

    pub(crate) fn open_dcd(&mut self, path: &Path) {
        if self.mol.atoms.is_empty() {
            let fmts = formats::supported_formats_label();
            self.show_traj_error(
                "DCD",
                &format!(
                    "DCD files contain coordinates only. Please drag and drop a supported coordinate file ({fmts}) first, then drop the DCD."
                ),
            );
            return;
        }
        let hdr = match Trajectory::probe_dcd(path, self.mol.atoms.len()) {
            Ok(h) => h,
            Err(e) => {
                self.show_traj_error("DCD", &e);
                return;
            }
        };
        self.view.show_info = false;
        self.close_export_prompt();
        self.dialogs.save_warn_prompt = None;
        self.dialogs.traj_prompt = Some(TrajPrompt {
            program: Program::Dcd,
            path: path.to_path_buf(),
            natom: hdr.natom,
            total_frames: hdr.n_frames,
            pending: PendingTraj::Dcd(path.to_path_buf()),
            fields: [
                TextInput::new_selected("1".into(), false, 9),
                TextInput::new_selected(hdr.n_frames.to_string(), false, 9),
                TextInput::new_selected("1".into(), false, 9),
            ],
            focused: 0,
        });
        self.message = format!(
            "DCD ready ({} atoms, {} frames): set Start, Stop, Interval and press Enter or click Load",
            hdr.natom, hdr.n_frames
        );
    }

    pub(crate) fn open_xtc(&mut self, path: &Path) {
        if self.mol.atoms.is_empty() {
            let fmts = formats::supported_formats_label();
            self.show_traj_error(
                "XTC",
                &format!(
                    "XTC files contain coordinates only. Please drag and drop a supported coordinate file ({fmts}) first, then drop the XTC."
                ),
            );
            return;
        }
        let reader = match Trajectory::probe_xtc(path, self.mol.atoms.len()) {
            Ok(r) => r,
            Err(e) => {
                self.show_traj_error("XTC", &e);
                return;
            }
        };
        let natom = reader.hdr.natom;
        let total_frames = reader.hdr.n_frames;
        self.view.show_info = false;
        self.close_export_prompt();
        self.dialogs.save_warn_prompt = None;
        self.dialogs.traj_prompt = Some(TrajPrompt {
            program: Program::Xtc,
            path: path.to_path_buf(),
            natom,
            total_frames,
            pending: PendingTraj::Xtc(reader, path.to_path_buf()),
            fields: [
                TextInput::new_selected("1".into(), false, 9),
                TextInput::new_selected(total_frames.to_string(), false, 9),
                TextInput::new_selected("1".into(), false, 9),
            ],
            focused: 0,
        });
        self.message = format!(
            "XTC ready ({natom} atoms, {total_frames} frames): set Start, Stop, Interval and press Enter or click Load"
        );
    }

    pub(crate) fn attach_indexed_traj(&mut self, path: &Path, mut traj: Trajectory, start_frame: usize, stop_frame: usize, interval: usize) {
        traj.apply_range(start_frame, stop_frame, interval);
        let prog_name = match traj.program {
            Program::Xyz => "XYZ",
            Program::Pdb => "PDB",
            Program::Gro => "GRO",
            Program::Xdatcar => "XDATCAR",
            _ => "Trajectory",
        };
        let natom = traj.natom;
        let n_frames = traj.len();
        let range_tag = traj.range.filter(|r| r.is_sliced()).map_or_else(String::new, |r| {
            format!(" [{}..={}, step {}]", r.start_frame, r.stop_frame, r.interval)
        });
        self.traj.trajectory = Some(traj);
        self.traj.trajectory_path = None;
        self.traj.stride = 1;
        self.traj.stride_input = None;
        self.traj.playing = false;
        self.plot.dragging = false;
        self.plot.hover = None;
        self.select_step(0);
        self.plot.want = true;
        self.plot.win
            .set_title(&format!("CMDView — {prog_name} Trajectory ({natom} atoms, {n_frames} frames{range_tag})"));
        let _ = path;
    }

    pub(crate) fn attach_dcd(&mut self, path: &Path, start_frame: usize, stop_frame: usize, interval: usize) {
        let symbols: Vec<String> = self.mol.atoms.iter().map(|a| a.s.clone()).collect();
        let mut traj = match Trajectory::from_dcd_range(path, symbols, start_frame, stop_frame, interval) {
            Ok(t) => t,
            Err(e) => {
                self.message = e;
                self.plot.win.set_title(&format!("CMDView — DCD Trajectory | {}", self.message));
                return;
            }
        };
        let natom = traj.natom;
        let n_frames = traj.len();
        let range_tag = traj.range.filter(|r| r.is_sliced()).map_or_else(String::new, |r| {
            format!(" [{}..={}, step {}]", r.start_frame, r.stop_frame, r.interval)
        });
        self.traj.frame_buf.resize(natom, [0.0; 3]);
        let extras = match traj.load_frame(0, &mut self.traj.frame_buf) {
            Ok(ex) => ex,
            Err(e) => {
                self.message = e;
                return;
            }
        };
        // Dừng dao động nếu đang chạy; ưu tiên căn tâm theo ô mạng đơn vị nếu có
        self.vib.playing = false;
        self.vib.mode = None;
        let active_cell = extras.cell.or(self.mol.cell);
        let center = active_cell
            .and_then(formats::cell_vectors)
            .map(super::cell_center)
            .unwrap_or_else(|| super::bounding_center(self.traj.frame_buf.iter().copied()));
        self.mol.origin = center;
        for (a, &p) in self.mol.atoms.iter_mut().zip(&self.traj.frame_buf) {
            a.p = sub(p, center);
        }
        self.bump_geometry_rev();
        self.view.size = self.mol.atoms.iter().map(|a| len(a.p)).fold(1.0, f32::max) + 1.0;
        if extras.cell.is_some() {
            self.mol.cell = extras.cell;
        }
        self.traj.trajectory = Some(traj);
        self.traj.trajectory_path = Some(path.to_path_buf());
        self.traj.step_label = extras.label;
        self.traj.current_step = 0;
        self.traj.stride = 1;
        self.traj.stride_input = None;
        self.traj.playing = false;
        self.plot.dragging = false;
        self.plot.hover = None;
        self.plot.want = true;
        self.input.pick.retain(|&i| i < self.mol.atoms.len());
        self.rebuild_pairs();
        self.perceive();
        self.message = format!("DCD Trajectory 1/{n_frames}{range_tag} ({natom} atoms): {}", path.display());
        self.plot.win
            .set_title(&format!("CMDView — DCD Trajectory ({natom} atoms, {n_frames} frames{range_tag})"));
    }

    pub(crate) fn attach_xtc(
        &mut self,
        path: &Path,
        reader: XtcReader<File>,
        start_frame: usize,
        stop_frame: usize,
        interval: usize,
    ) {
        let symbols: Vec<String> = self.mol.atoms.iter().map(|a| a.s.clone()).collect();
        let mut traj = match Trajectory::from_xtc_range(reader, symbols, start_frame, stop_frame, interval) {
            Ok(t) => t,
            Err(e) => {
                self.message = e;
                self.plot.win.set_title(&format!("CMDView — XTC Trajectory | {}", self.message));
                return;
            }
        };
        let natom = traj.natom;
        let n_frames = traj.len();
        let range_tag = traj.range.filter(|r| r.is_sliced()).map_or_else(String::new, |r| {
            format!(" [{}..={}, step {}]", r.start_frame, r.stop_frame, r.interval)
        });
        self.traj.frame_buf.resize(natom, [0.0; 3]);
        let extras = match traj.load_frame(0, &mut self.traj.frame_buf) {
            Ok(ex) => ex,
            Err(e) => {
                self.message = e;
                return;
            }
        };
        self.vib.playing = false;
        self.vib.mode = None;
        let active_cell = extras.cell.or(self.mol.cell);
        let center = active_cell
            .and_then(formats::cell_vectors)
            .map(super::cell_center)
            .unwrap_or_else(|| super::bounding_center(self.traj.frame_buf.iter().copied()));
        self.mol.origin = center;
        for (a, &p) in self.mol.atoms.iter_mut().zip(&self.traj.frame_buf) {
            a.p = sub(p, center);
        }
        self.bump_geometry_rev();
        self.view.size = self.mol.atoms.iter().map(|a| len(a.p)).fold(1.0, f32::max) + 1.0;
        if extras.cell.is_some() {
            self.mol.cell = extras.cell;
        }
        self.traj.trajectory = Some(traj);
        self.traj.trajectory_path = Some(path.to_path_buf());
        self.traj.step_label = extras.label;
        self.traj.current_step = 0;
        self.traj.stride = 1;
        self.traj.stride_input = None;
        self.traj.playing = false;
        self.plot.dragging = false;
        self.plot.hover = None;
        self.plot.want = true;
        self.input.pick.retain(|&i| i < self.mol.atoms.len());
        self.rebuild_pairs();
        self.perceive();
        self.message = format!("XTC Trajectory 1/{n_frames}{range_tag} ({natom} atoms): {}", path.display());
        self.plot.win
            .set_title(&format!("CMDView — XTC Trajectory ({natom} atoms, {n_frames} frames{range_tag})"));
    }
}
