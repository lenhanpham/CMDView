//! Hành động xuất PNG độ phân giải cao, tọa độ cấu trúc, bảng CSV và ảnh phổ IR.

use super::App;
use crate::io::export;
use crate::render::{Buffers, Canvas};

impl App {
    pub(crate) fn open_file_dialog(&mut self) {
        let Some(path) = export::pick_open_file_path(self.mol.source_path.as_deref()) else {
            return;
        };
        self.open(&path);
    }

    pub(crate) fn export_trajectory_csv(&mut self) {
        let Some(traj) = &self.traj.trajectory else { return };
        let path_hint = self.traj.trajectory_path.as_deref().or(self.mol.source_path.as_deref());
        let Some(path) = export::pick_save_path(export::SaveDialog::Csv, path_hint) else {
            return;
        };
        let msg = match export::save_trajectory_csv(&path, traj) {
            Ok(()) => format!("Exported CSV: {}", path.display()),
            Err(e) => e,
        };
        self.plot.win.set_title(&format!("CMDView — Energy Evolution | {msg}"));
        self.message = msg;
    }

    pub(crate) fn export_trajectory_coordinates(&mut self) {
        if self.mol.atoms.is_empty() || self.traj.trajectory.is_none() {
            self.message = "No trajectory frame loaded to save".into();
            return;
        }
        self.traj.playing = false;
        let frame_1based = self.traj.current_step + 1;
        let path_hint = self.traj.trajectory_path.as_deref().or(self.mol.source_path.as_deref());
        let Some(path) = export::pick_save_path(export::SaveDialog::TrajectoryFrame(frame_1based), path_hint) else {
            return;
        };
        let msg = match export::save_structure(
            &path,
            &self.mol.atoms,
            &self.mol.bonds,
            self.mol.origin,
            self.mol.cell,
        ) {
            Ok(()) => format!("Saved frame {frame_1based} coordinates: {}", path.display()),
            Err(e) => e,
        };
        self.plot.win.set_title(&format!("CMDView — Trajectory | {msg}"));
        self.message = msg;
    }


    pub(crate) fn export_vibrations_csv(&mut self) {
        let Some(vib) = &self.vib.vibrations else { return };
        let Some(path) = export::pick_save_path(export::SaveDialog::VibCsv, self.mol.source_path.as_deref()) else {
            return;
        };
        let msg = match export::save_vibrations_csv(&path, vib, self.vib.scale_factor) {
            Ok(()) => format!("Exported CSV: {}", path.display()),
            Err(e) => e,
        };
        self.vib_win.win.set_title(&format!("CMDView — Vibrational Frequencies | {msg}"));
        self.message = msg;
    }


    pub(crate) fn export_spectrum_png(&mut self) {
        if self.vib.vibrations.is_none() { return; }
        let kind = self.spectra.kind;
        let Some(path) = export::pick_save_path(export::SaveDialog::SpectrumPng(kind), self.mol.source_path.as_deref()) else {
            return;
        };
        let (w, h) = (1600i32, 960i32);
        let mut px = vec![0xffffffu32; (w * h) as usize];
        let mut buf = Buffers::default();
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
        self.paint_spectra(&mut canvas, 2.0);
        let label = kind.label();
        let msg = match export::save_png(&path, w as u32, h as u32, &px, 300) {
            Ok(()) => format!("Exported {label} PNG: {}", path.display()),
            Err(e) => e,
        };
        let base_title = self.spectra_window_title();
        self.spectra.win.set_title(&format!("{base_title} | {msg}"));
        self.message = msg;
    }

    pub(crate) fn export_uvvis_csv(&mut self) {
        let Some(spec) = &self.uvvis.spectrum else { return };
        let kind = self.uvvis.kind;
        let Some(path) = export::pick_save_path(export::SaveDialog::UvVisCsv(kind), self.mol.source_path.as_deref()) else {
            return;
        };
        let msg = match export::save_uvvis_csv(&path, spec) {
            Ok(()) => format!("Exported CSV: {}", path.display()),
            Err(e) => e,
        };
        let base_title = self.uvvis_window_title();
        self.uvvis.win.set_title(&format!("{base_title} | {msg}"));
        self.message = msg;
    }

    pub(crate) fn export_uvvis_png(&mut self) {
        if self.uvvis.spectrum.is_none() { return; }
        let kind = self.uvvis.kind;
        let Some(path) = export::pick_save_path(export::SaveDialog::UvVisPng(kind), self.mol.source_path.as_deref()) else {
            return;
        };
        let (w, h) = (1600i32, 960i32);
        let mut px = vec![0xffffffu32; (w * h) as usize];
        let mut buf = Buffers::default();
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
        self.paint_uvvis_ex(&mut canvas, 2.0, true);
        let label = kind.label();
        let msg = match export::save_png(&path, w as u32, h as u32, &px, 300) {
            Ok(()) => format!("Exported {label} PNG: {}", path.display()),
            Err(e) => e,
        };
        let base_title = self.uvvis_window_title();
        self.uvvis.win.set_title(&format!("{base_title} | {msg}"));
        self.message = msg;
    }


    /// Kết xuất ảnh độ phân giải cao theo mật độ `dpi` (mặc định 300 DPI) chỉ cho vùng chứa đối tượng hiển thị
    pub(crate) fn render_publication(&mut self, dpi: u32) -> (u32, u32, Vec<u32>) {
        let (cx_rel, cy_rel, _, _, k_screen) = self.export_bounds();
        let (out_w, out_h, ratio) = self.export_dims(dpi);
        let pub_scale = (self.scale() * ratio).max(1.0);
        let export_cam = Some((k_screen * ratio, -cx_rel * ratio, -cy_rel * ratio));

        let mut px = vec![0xffffffu32; (out_w * out_h) as usize];
        let mut buf = Buffers::default();
        buf.reset(px.len());
        let saved_view = std::mem::take(&mut self.view.projected);
        {
            let mut canvas = Canvas { px: &mut px, buf: &mut buf, w: out_w, h: out_h };
            self.paint_scene(&mut canvas, pub_scale, ratio, true, export_cam);
        }
        self.view.projected = saved_view;
        (out_w as u32, out_h as u32, px)
    }

    pub(crate) fn export_image(&mut self, dpi: u32) {
        if self.mol.atoms.is_empty() {
            self.message = "No structure loaded to export".into();
            return;
        }
        let Some(path) = export::pick_save_path(export::SaveDialog::Png, self.mol.source_path.as_deref()) else {
            return;
        };
        let dpi = dpi.clamp(36, 2400);
        let (w, h, px) = self.render_publication(dpi);
        self.message = match export::save_png(&path, w, h, &px, dpi) {
            Ok(()) => format!("Exported PNG ({w}x{h}, {dpi} DPI): {}", path.display()),
            Err(e) => e,
        };
    }

    pub(crate) fn save_coordinates(&mut self) {
        if self.mol.atoms.is_empty() {
            self.message = "No structure loaded to save".into();
            return;
        }
        let Some(path) = export::pick_save_path(export::SaveDialog::Structure, self.mol.source_path.as_deref()) else {
            return;
        };
        self.message = match export::save_structure(
            &path,
            &self.mol.atoms,
            &self.mol.bonds,
            self.mol.origin,
            self.mol.cell,
        ) {
            Ok(()) => format!("Saved coordinates: {}", path.display()),
            Err(e) => e,
        };
    }

    pub(crate) fn export_active_cube(&mut self) {
        let Some(field_idx) = self.fields.selected_field.or_else(|| {
            self.fields.active_surface().map(|s| s.field_idx)
        }) else {
            self.message = "No volumetric field selected to export".into();
            return;
        };
        let Some(grid) = self.fields.grids.get(field_idx) else {
            return;
        };
        let Some(path) = export::pick_save_path(export::SaveDialog::Cube, self.mol.source_path.as_deref()) else {
            return;
        };
        let msg = match export::save_cube(&path, &self.mol.atoms, self.mol.origin, grid) {
            Ok(()) => format!("Exported Cube: {}", path.display()),
            Err(e) => e,
        };
        let title = self.surface_window_title();
        self.surf_win.win.set_title(&format!("{title} | {msg}"));
        self.message = msg;
    }

}
