//! Hành động xuất PNG độ phân giải cao, tọa độ cấu trúc, bảng CSV và ảnh phổ IR.

use super::{App, PubExportJob};
use crate::io::export;
use crate::render::raytrace::bvh::RtScene;
use crate::render::raytrace::cpu_tracer::trace_cpu;
use crate::render::raytrace::{PathTraceConfig, PubRenderMode};
use crate::render::{Buffers, Canvas};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

impl App {
    pub(crate) fn open_file_dialog(&mut self) {
        let picked = export::pick_open_file_path(self.mol.source_path.as_deref());
        self.note_native_dialog_closed();
        let Some(path) = picked else {
            return;
        };
        self.open(&path);
    }

    pub(crate) fn export_trajectory_csv(&mut self) {
        if self.traj.trajectory.is_none() {
            return;
        }
        let path_hint = self
            .traj
            .trajectory_path
            .clone()
            .or_else(|| self.mol.source_path.clone());
        let Some(path) = self.pick_save_dialog_path(export::SaveDialog::Csv, path_hint.as_deref())
        else {
            return;
        };
        let Some(traj) = &self.traj.trajectory else {
            return;
        };
        let msg = match export::save_trajectory_csv(&path, traj) {
            Ok(()) => format!("Exported CSV: {}", path.display()),
            Err(e) => e,
        };
        self.plot
            .win
            .set_title(&format!("CMDView — Energy Evolution | {msg}"));
        self.message = msg;
    }

    pub(crate) fn export_trajectory_coordinates(&mut self) {
        if self.mol.atoms.is_empty() || self.traj.trajectory.is_none() {
            self.message = "No trajectory frame loaded to save".into();
            return;
        }
        self.traj.playing = false;
        let frame_1based = self.traj.current_step + 1;
        let path_hint = self
            .traj
            .trajectory_path
            .clone()
            .or_else(|| self.mol.source_path.clone());
        let Some(path) = self.pick_save_dialog_path(
            export::SaveDialog::TrajectoryFrame(frame_1based),
            path_hint.as_deref(),
        ) else {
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
        self.plot
            .win
            .set_title(&format!("CMDView — Trajectory | {msg}"));
        self.message = msg;
    }


    pub(crate) fn export_vibrations_csv(&mut self) {
        if self.vib.vibrations.is_none() {
            return;
        }
        let hint = self.mol.source_path.clone();
        let Some(path) = self.pick_save_dialog_path(export::SaveDialog::VibCsv, hint.as_deref())
        else {
            return;
        };
        let Some(vib) = &self.vib.vibrations else {
            return;
        };
        let msg = match export::save_vibrations_csv(&path, vib, self.vib.scale_factor) {
            Ok(()) => format!("Exported CSV: {}", path.display()),
            Err(e) => e,
        };
        self.vib_win
            .win
            .set_title(&format!("CMDView — Vibrational Frequencies | {msg}"));
        self.message = msg;
    }


    pub(crate) fn export_spectrum_png(&mut self) {
        if self.vib.vibrations.is_none() {
            return;
        }
        let kind = self.spectra.kind;
        let hint = self.mol.source_path.clone();
        let Some(path) =
            self.pick_save_dialog_path(export::SaveDialog::SpectrumPng(kind), hint.as_deref())
        else {
            return;
        };
        let msg = match self.export_spectrum_to_path(&path) {
            Ok(ok) => ok,
            Err(e) => e,
        };
        let base_title = self.spectra_window_title();
        self.spectra.win.set_title(&format!("{base_title} | {msg}"));
        self.message = msg;
    }

    /// Export the active IR/Raman spectrum chart to `.png`, `.svg`, `.eps`, or `.glb` by file extension.
    pub(crate) fn export_spectrum_to_path(&self, path: &std::path::Path) -> Result<String, String> {
        let label = self.spectra.kind.label();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| !e.is_empty())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_else(|| "png".to_string());
        match ext.as_str() {
            "svg" => {
                let doc = self.build_spectra_plot_doc().ok_or_else(|| "No spectrum data".to_string())?;
                export::save_plot_svg(path, &doc)?;
                Ok(format!("Exported {label} SVG: {}", path.display()))
            }
            "eps" => {
                let doc = self.build_spectra_plot_doc().ok_or_else(|| "No spectrum data".to_string())?;
                export::save_plot_eps(path, &doc)?;
                Ok(format!("Exported {label} EPS: {}", path.display()))
            }
            "glb" => {
                let doc = self.build_spectra_plot_doc().ok_or_else(|| "No spectrum data".to_string())?;
                export::save_plot_glb(path, &doc)?;
                Ok(format!("Exported {label} glTF (.glb): {}", path.display()))
            }
            "png" => {
                let (w, h) = (1600i32, 960i32);
                let mut px = vec![0xffffffu32; (w * h) as usize];
                let mut buf = Buffers::default();
                let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
                self.paint_spectra_ex(&mut canvas, 2.0, true);
                export::save_png(path, w as u32, h as u32, &px, 300)?;
                Ok(format!("Exported {label} PNG: {}", path.display()))
            }
            other => Err(format!(
                "Unsupported spectrum export format '.{other}' (supported: .png, .svg, .eps, .glb)"
            )),
        }
    }

    pub(crate) fn export_uvvis_csv(&mut self) {
        if self.uvvis.spectrum.is_none() {
            return;
        }
        let kind = self.uvvis.kind;
        let hint = self.mol.source_path.clone();
        let Some(path) =
            self.pick_save_dialog_path(export::SaveDialog::UvVisCsv(kind), hint.as_deref())
        else {
            return;
        };
        let Some(spec) = &self.uvvis.spectrum else {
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

    pub(crate) fn export_properties_csv(&mut self) {
        if self.props_win.data.is_none() {
            return;
        }
        let csv_tab = match self.props_win.tab {
            super::PropsTab::Summary => export::PropsCsvTab::Summary,
            super::PropsTab::Charges => export::PropsCsvTab::Charges,
            super::PropsTab::Forces => export::PropsCsvTab::Forces,
        };
        let hint = self
            .mol
            .analysis_path
            .clone()
            .or_else(|| self.mol.source_path.clone())
            .or_else(|| self.props_win.attached_wf_path.clone());
        let Some(path) =
            self.pick_save_dialog_path(export::SaveDialog::PropsCsv(csv_tab), hint.as_deref())
        else {
            return;
        };
        let Some(data) = &self.props_win.data else {
            return;
        };
        let msg = match export::save_properties_csv(
            &path,
            data,
            csv_tab,
            self.props_win.charge_scheme,
        ) {
            Ok(()) => format!("Exported CSV: {}", path.display()),
            Err(e) => e,
        };
        let base_title = self.properties_window_title();
        self.props_win.win.set_title(&format!("{base_title} | {msg}"));
        self.message = msg;
    }

    pub(crate) fn export_uvvis_png(&mut self) {
        if self.uvvis.spectrum.is_none() {
            return;
        }
        let kind = self.uvvis.kind;
        let hint = self.mol.source_path.clone();
        let Some(path) =
            self.pick_save_dialog_path(export::SaveDialog::UvVisPng(kind), hint.as_deref())
        else {
            return;
        };
        let msg = match self.export_uvvis_to_path(&path) {
            Ok(ok) => ok,
            Err(e) => e,
        };
        let base_title = self.uvvis_window_title();
        self.uvvis.win.set_title(&format!("{base_title} | {msg}"));
        self.message = msg;
    }

    /// Export the active UV-Vis/ECD spectrum chart to `.png`, `.svg`, `.eps`, or `.glb` by file extension.
    pub(crate) fn export_uvvis_to_path(&self, path: &std::path::Path) -> Result<String, String> {
        let label = self.uvvis.kind.label();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| !e.is_empty())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_else(|| "png".to_string());
        match ext.as_str() {
            "svg" => {
                let doc = self.build_uvvis_plot_doc().ok_or_else(|| "No UV-Vis spectrum data".to_string())?;
                export::save_plot_svg(path, &doc)?;
                Ok(format!("Exported {label} SVG: {}", path.display()))
            }
            "eps" => {
                let doc = self.build_uvvis_plot_doc().ok_or_else(|| "No UV-Vis spectrum data".to_string())?;
                export::save_plot_eps(path, &doc)?;
                Ok(format!("Exported {label} EPS: {}", path.display()))
            }
            "glb" => {
                let doc = self.build_uvvis_plot_doc().ok_or_else(|| "No UV-Vis spectrum data".to_string())?;
                export::save_plot_glb(path, &doc)?;
                Ok(format!("Exported {label} glTF (.glb): {}", path.display()))
            }
            "png" => {
                let (w, h) = (1600i32, 960i32);
                let mut px = vec![0xffffffu32; (w * h) as usize];
                let mut buf = Buffers::default();
                let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
                self.paint_uvvis_ex(&mut canvas, 2.0, true);
                export::save_png(path, w as u32, h as u32, &px, 300)?;
                Ok(format!("Exported {label} PNG: {}", path.display()))
            }
            other => Err(format!(
                "Unsupported spectrum export format '.{other}' (supported: .png, .svg, .eps, .glb)"
            )),
        }
    }


    /// Kết xuất ảnh độ phân giải cao theo mật độ `dpi` (mặc định 300 DPI) chỉ cho vùng chứa đối tượng hiển thị
    #[allow(dead_code)]
    pub(crate) fn render_publication(&mut self, dpi: u32) -> (u32, u32, Vec<u32>) {
        let (cx_rel, cy_rel, _, _, k_screen) = self.export_bounds();
        let (out_w, out_h, ratio) = self.export_dims(dpi);
        let pub_scale = (self.scale() * ratio).max(1.0);
        let export_cam = Some((k_screen * ratio, -cx_rel * ratio, -cy_rel * ratio));
        let px = self.render_offscreen_via_backend(out_w, out_h, pub_scale, ratio, true, export_cam);
        (out_w as u32, out_h as u32, px)
    }

    pub(crate) fn export_image(&mut self, dpi: u32) {
        if self.mol.atoms.is_empty() {
            self.message = "No structure loaded to export".into();
            return;
        }
        let hint = self.mol.source_path.clone();
        let Some(path) = self.pick_save_dialog_path(export::SaveDialog::Png, hint.as_deref())
        else {
            return;
        };
        self.close_export_prompt();
        let dpi = dpi.clamp(36, 2400);
        self.start_publication_export(path, dpi);
    }

    /// Execute or launch the configured publication export (Fast Raster, Tiled HQ Raster, or GPU/CPU Path Traced).
    pub(crate) fn start_publication_export(&mut self, path: PathBuf, dpi: u32) {
        if let Some(ext) = path
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| !e.is_empty())
        {
            let low = ext.to_ascii_lowercase();
            if low != "png" {
                self.message = format!(
                    "Unsupported publication render format '.{low}' (supported: .png; use File -> Export for .svg, .eps, .glb)"
                );
                return;
            }
        }
        let preset = self.dialogs.export_size_preset;
        let mode = self.dialogs.export_mode;
        let samples = self.dialogs.export_samples;
        let transparent = self.dialogs.export_transparent;
        let bit16 = self.dialogs.export_bit16;
        let (out_w, out_h, ratio, cam_ov) = self.export_dims_for_preset(dpi, preset);
        let (w_u32, h_u32) = (out_w as u32, out_h as u32);
        let pub_scale = (self.scale() * ratio).max(1.0);

        match mode {
            PubRenderMode::FastRaster => {
                #[cfg(feature = "gpu")]
                let gpu_result = self.try_render_gpu_tiled_hq(out_w, out_h, ratio, cam_ov, 5, transparent, false);
                #[cfg(not(feature = "gpu"))]
                let gpu_result: Option<Result<Vec<[f32; 4]>, String>> = None;

                match gpu_result {
                    Some(Ok(srgb_rgba)) => {
                        self.message = match export::save_pub_png(&path, w_u32, h_u32, &srgb_rgba, dpi, transparent, bit16) {
                            Ok(()) => format!(
                                "Exported {} PNG ({w_u32}x{h_u32}, {dpi} DPI): {}",
                                pub_format_tag(transparent, bit16),
                                path.display()
                            ),
                            Err(e) => e,
                        };
                    }
                    Some(Err(err)) => {
                        crate::platform::log_error(&format!("GPU Fast Raster failed ({err}); falling back to CPU"));
                        let px = self.render_offscreen_via_backend(out_w, out_h, pub_scale, ratio, true, Some(cam_ov));
                        let srgb_rgba = rgb_u32_to_pub_rgba(&px, transparent);
                        self.message = match export::save_pub_png(&path, w_u32, h_u32, &srgb_rgba, dpi, transparent, bit16) {
                            Ok(()) => format!(
                                "Exported {} PNG ({w_u32}x{h_u32}, {dpi} DPI): {}",
                                pub_format_tag(transparent, bit16),
                                path.display()
                            ),
                            Err(e) => e,
                        };
                    }
                    None => {
                        if !transparent && !bit16 {
                            let px = self.render_offscreen_via_backend(out_w, out_h, pub_scale, ratio, true, Some(cam_ov));
                            self.message = match export::save_png(&path, w_u32, h_u32, &px, dpi) {
                                Ok(()) => format!("Exported PNG ({w_u32}x{h_u32}, {dpi} DPI): {}", path.display()),
                                Err(e) => e,
                            };
                        } else {
                            let px = self.render_offscreen_via_backend(out_w, out_h, pub_scale, ratio, true, Some(cam_ov));
                            let srgb_rgba = rgb_u32_to_pub_rgba(&px, transparent);
                            self.message = match export::save_pub_png(&path, w_u32, h_u32, &srgb_rgba, dpi, transparent, bit16) {
                                Ok(()) => format!(
                                    "Exported {} PNG ({w_u32}x{h_u32}, {dpi} DPI): {}",
                                    pub_format_tag(transparent, bit16),
                                    path.display()
                                ),
                                Err(e) => e,
                            };
                        }
                    }
                }
            }

            PubRenderMode::HqRaster => {
                #[cfg(feature = "gpu")]
                let gpu_result = self.try_render_gpu_tiled_hq(out_w, out_h, ratio, cam_ov, samples, transparent, true);
                #[cfg(not(feature = "gpu"))]
                let gpu_result: Option<Result<Vec<[f32; 4]>, String>> = None;

                let srgb_rgba = match gpu_result {
                    Some(Ok(img)) => img,
                    Some(Err(err)) => {
                        crate::platform::log_error(&format!("GPU Tiled HQ failed ({err}); falling back to CPU"));
                        self.render_cpu_supersampled(out_w, out_h, pub_scale, ratio, cam_ov, transparent)
                    }
                    None => self.render_cpu_supersampled(out_w, out_h, pub_scale, ratio, cam_ov, transparent),
                };
                self.message = match export::save_pub_png(&path, w_u32, h_u32, &srgb_rgba, dpi, transparent, bit16) {
                    Ok(()) => format!(
                        "Exported HQ {} PNG ({w_u32}x{h_u32}, {dpi} DPI): {}",
                        pub_format_tag(transparent, bit16),
                        path.display()
                    ),
                    Err(e) => e,
                };
            }

            PubRenderMode::PathTraced => {
                self.cancel_pub_export();
                self.sync_scene_cache(true);
                let camera = self.make_camera(out_w, out_h, ratio, Some(cam_ov));
                let show_surfaces = self
                    .fields
                    .surfaces
                    .iter()
                    .any(|s| s.visible && !s.meshes.is_empty());
                let rt_scene = {
                    let surface_draws = self.build_surface_draws(show_surfaces);
                    let frame = self.build_frame(camera, &surface_draws, None);
                    RtScene::from_frame(&frame)
                };
                let cfg = PathTraceConfig {
                    width: w_u32,
                    height: h_u32,
                    samples: samples.clamp(4, 1024),
                    max_bounces: 3,
                    transparent_bg: transparent,
                    dof_aperture: 0.0,
                    dof_focus_dist: 0.0,
                    camera,
                    look: self.render_settings,
                };

                // Prefer GPU compute path tracer on Tier A GPU; fall back seamlessly to identical multithreaded Rust CPU path tracer
                #[cfg(feature = "gpu")]
                if self.backend.is_tier_a() {
                    if let super::render_backend::RenderBackend::Gpu(gpu) = &self.backend {
                        match crate::render::gpu::pathtrace::GpuPathTraceJob::new(
                            &gpu.ctx.device,
                            &gpu.ctx.queue,
                            &rt_scene,
                            cfg,
                        ) {
                            Ok(job) => {
                                self.dialogs.pub_job = Some(PubExportJob::GpuPathTrace {
                                    path,
                                    w: w_u32,
                                    h: h_u32,
                                    dpi,
                                    transparent,
                                    bit16,
                                    job: Box::new(job),
                                });
                                self.message = format!("Path tracing on GPU ({w_u32}x{h_u32}, {samples} spp)...");
                                self.view.overlay_dirty = true;
                                return;
                            }
                            Err(err) => {
                                crate::platform::log_error(&format!("GPU path tracer init failed ({err}); using CPU path tracer"));
                            }
                        }
                    }
                }

                // CPU multithreaded path tracer (identical BVH, lighting, materials, glass refraction)
                let total_tiles = (w_u32 as usize).div_ceil(32) * (h_u32 as usize).div_ceil(32);
                let tiles_done = Arc::new(AtomicUsize::new(0));
                let cancel = Arc::new(AtomicBool::new(false));
                let td_bg = tiles_done.clone();
                let c_bg = cancel.clone();
                let (tx, rx) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let img = trace_cpu(&rt_scene, &cfg, &td_bg, &c_bg);
                    let _ = tx.send(img);
                });
                self.dialogs.pub_job = Some(PubExportJob::CpuPathTrace {
                    path,
                    w: w_u32,
                    h: h_u32,
                    dpi,
                    transparent,
                    bit16,
                    tiles_done,
                    total_tiles: total_tiles.max(1),
                    cancel,
                    rx,
                });
                self.message = format!("Path tracing on CPU ({w_u32}x{h_u32}, {samples} spp)...");
                self.view.overlay_dirty = true;
            }
        }
    }

    #[cfg(feature = "gpu")]
    #[allow(clippy::too_many_arguments)]
    fn try_render_gpu_tiled_hq(
        &mut self,
        out_w: i32,
        out_h: i32,
        ratio: f32,
        cam_ov: (f32, f32, f32),
        samples: u32,
        transparent: bool,
        force_ultra: bool,
    ) -> Option<Result<Vec<[f32; 4]>, String>> {
        if !self.backend.is_gpu() {
            return None;
        }
        self.sync_scene_cache(true);
        let camera = self.make_camera(out_w, out_h, ratio, Some(cam_ov));
        let show_surfaces = self
            .fields
            .surfaces
            .iter()
            .any(|s| s.visible && !s.meshes.is_empty());
        let backend = std::mem::take(&mut self.backend);
        let res = if let super::render_backend::RenderBackend::Gpu(gpu) = &backend {
            let surface_draws = self.build_surface_draws(show_surfaces);
            let frame = self.build_frame(camera, &surface_draws, None);
            Some(crate::render::gpu::tiled::render_tiled_hq(
                &gpu.ctx.device,
                &gpu.ctx.queue,
                gpu.ctx.tier,
                gpu.ctx.adapter.max_texture_dimension_2d,
                &frame,
                out_w as u32,
                out_h as u32,
                samples,
                transparent,
                force_ultra,
            ))
        } else {
            None
        };
        self.backend = backend;
        res
    }

    fn render_cpu_supersampled(
        &mut self,
        out_w: i32,
        out_h: i32,
        pub_scale: f32,
        ratio: f32,
        cam_ov: (f32, f32, f32),
        transparent: bool,
    ) -> Vec<[f32; 4]> {
        // 2x supersampling when image fits comfortably in memory (<= 3000 px), else direct
        if out_w <= 3000 && out_h <= 3000 {
            let (sw, sh) = (out_w * 2, out_h * 2);
            let ss_ov = (cam_ov.0 * 2.0, cam_ov.1 * 2.0, cam_ov.2 * 2.0);
            let hi = self.render_offscreen_via_backend(sw, sh, pub_scale * 2.0, ratio * 2.0, true, Some(ss_ov));
            let mut out = vec![[0.0f32; 4]; (out_w * out_h) as usize];
            for y in 0..out_h as usize {
                for x in 0..out_w as usize {
                    let mut acc = [0.0f32; 4];
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let c = hi[(y * 2 + dy) * sw as usize + (x * 2 + dx)];
                            let is_bg = transparent && c == 0xffffff;
                            if !is_bg {
                                acc[0] += ((c >> 16) & 255) as f32 / 255.0;
                                acc[1] += ((c >> 8) & 255) as f32 / 255.0;
                                acc[2] += (c & 255) as f32 / 255.0;
                                acc[3] += 1.0;
                            }
                        }
                    }
                    let a = acc[3] * 0.25;
                    if transparent {
                        if acc[3] > 0.0 {
                            out[y * out_w as usize + x] = [acc[0] / acc[3], acc[1] / acc[3], acc[2] / acc[3], a];
                        } else {
                            out[y * out_w as usize + x] = [0.0, 0.0, 0.0, 0.0];
                        }
                    } else {
                        out[y * out_w as usize + x] = [acc[0] * 0.25, acc[1] * 0.25, acc[2] * 0.25, 1.0];
                    }
                }
            }
            out
        } else {
            let px = self.render_offscreen_via_backend(out_w, out_h, pub_scale, ratio, true, Some(cam_ov));
            rgb_u32_to_pub_rgba(&px, transparent)
        }
    }

    /// Return `(done, total, label)` if an async publication export job is currently running.
    pub(crate) fn pub_export_progress(&self) -> Option<(usize, usize, &'static str)> {
        match self.dialogs.pub_job.as_ref()? {
            PubExportJob::CpuPathTrace { tiles_done, total_tiles, .. } => {
                Some((tiles_done.load(Ordering::Relaxed), *total_tiles, "Path Tracing (CPU)"))
            }
            #[cfg(feature = "gpu")]
            PubExportJob::GpuPathTrace { job, .. } => {
                let (d, t) = job.progress();
                Some((d, t, "Path Tracing (GPU)"))
            }
        }
    }

    pub(crate) fn cancel_pub_export(&mut self) -> bool {
        let Some(job) = self.dialogs.pub_job.take() else {
            return false;
        };
        match job {
            PubExportJob::CpuPathTrace { cancel, .. } => {
                cancel.store(true, Ordering::Relaxed);
            }
            #[cfg(feature = "gpu")]
            PubExportJob::GpuPathTrace { .. } => {}
        }
        self.message = "Cancelled publication export".into();
        self.view.overlay_dirty = true;
        true
    }

    /// Advance GPU batched path-trace or poll CPU path-trace background thread from `about_to_wait`.
    pub(crate) fn poll_pub_export(&mut self, now: Instant) -> Option<Instant> {
        let job = self.dialogs.pub_job.take()?;
        match job {
            PubExportJob::CpuPathTrace {
                path,
                w,
                h,
                dpi,
                transparent,
                bit16,
                tiles_done,
                total_tiles,
                cancel,
                rx,
            } => match rx.try_recv() {
                Ok(Some(img)) => {
                    self.message = match export::save_pub_png(&path, w, h, &img, dpi, transparent, bit16) {
                        Ok(()) => format!(
                            "Exported Path-Traced {} PNG ({w}x{h}, {dpi} DPI): {}",
                            pub_format_tag(transparent, bit16),
                            path.display()
                        ),
                        Err(e) => e,
                    };
                    self.request_main_redraw_immediate();
                    None
                }
                Ok(None) | Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.message = "Publication export cancelled".into();
                    self.request_main_redraw_immediate();
                    None
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.dialogs.pub_job = Some(PubExportJob::CpuPathTrace {
                        path,
                        w,
                        h,
                        dpi,
                        transparent,
                        bit16,
                        tiles_done,
                        total_tiles,
                        cancel,
                        rx,
                    });
                    self.view.overlay_dirty = true;
                    if let Some(win) = &self.window {
                        win.request_redraw();
                    }
                    Some(now + Duration::from_millis(50))
                }
            },
            #[cfg(feature = "gpu")]
            PubExportJob::GpuPathTrace {
                path,
                w,
                h,
                dpi,
                transparent,
                bit16,
                mut job,
            } => {
                let step_res = if let super::render_backend::RenderBackend::Gpu(gpu) = &self.backend {
                    job.step(&gpu.ctx.device, &gpu.ctx.queue)
                } else {
                    Err("GPU backend no longer active".into())
                };
                match step_res {
                    Err(err) => {
                        self.message = format!("GPU path trace failed: {err}");
                        self.request_main_redraw_immediate();
                        None
                    }
                    Ok(()) if job.is_done() => {
                        let img = job.take_output();
                        self.message = match export::save_pub_png(&path, w, h, &img, dpi, transparent, bit16) {
                            Ok(()) => format!(
                                "Exported Path-Traced {} PNG ({w}x{h}, {dpi} DPI): {}",
                                pub_format_tag(transparent, bit16),
                                path.display()
                            ),
                            Err(e) => e,
                        };
                        self.request_main_redraw_immediate();
                        None
                    }
                    Ok(()) => {
                        self.dialogs.pub_job = Some(PubExportJob::GpuPathTrace {
                            path,
                            w,
                            h,
                            dpi,
                            transparent,
                            bit16,
                            job,
                        });
                        self.view.overlay_dirty = true;
                        if let Some(win) = &self.window {
                            win.request_redraw();
                        }
                        Some(now + Duration::from_millis(16))
                    }
                }
            }
        }
    }

    pub(crate) fn save_target_policy(&self) -> export::SaveTargetPolicy {
        if self.mol.atoms.is_empty() || self.mol.source_path.is_none() {
            return export::SaveTargetPolicy::DirectSaveAs;
        }
        if self
            .traj
            .trajectory
            .as_ref()
            .is_some_and(|t| t.len() > 1)
            || self.mol.source_record_count > 1
        {
            return export::SaveTargetPolicy::MultiSetWarnSaveAs;
        }
        self.mol.save_policy
    }

    #[cfg(test)]
    pub(crate) fn is_multi_frame_source(&self) -> bool {
        !self.mol.atoms.is_empty()
            && self.save_target_policy() == export::SaveTargetPolicy::MultiSetWarnSaveAs
    }

    #[cfg(test)]
    pub(crate) fn can_save_current_file(&self) -> bool {
        !self.mol.atoms.is_empty()
            && self.save_target_policy() == export::SaveTargetPolicy::InPlaceSingleSet
    }

    pub(crate) fn pick_save_dialog_path(
        &mut self,
        kind: export::SaveDialog,
        source_hint: Option<&std::path::Path>,
    ) -> Option<PathBuf> {
        #[cfg(test)]
        {
            let _ = (kind, source_hint);
            let res = self.dialogs.test_next_save_path.take();
            if std::mem::take(&mut self.dialogs.test_simulate_native_dialog_close) {
                self.note_native_dialog_closed();
            }
            res
        }
        #[cfg(not(test))]
        {
            let res = export::pick_save_path(kind, source_hint);
            self.note_native_dialog_closed();
            res
        }
    }

    pub(crate) fn save_coordinates(&mut self) {
        if self.mol.atoms.is_empty() {
            self.show_save_error("No structure loaded to save");
            return;
        }
        match self.save_target_policy() {
            export::SaveTargetPolicy::MultiSetWarnSaveAs => {
                self.open_save_warn_prompt();
            }
            export::SaveTargetPolicy::DirectSaveAs => {
                self.save_coordinates_as();
            }
            export::SaveTargetPolicy::InPlaceSingleSet => {
                let Some(path) = self.mol.source_path.clone() else {
                    self.save_coordinates_as();
                    return;
                };
                match export::splice_coordinates_in_file(
                    &path,
                    self.mol.source_fingerprint,
                    &self.mol.atoms,
                    self.mol.origin,
                ) {
                    Ok(export::SpliceOutcome::Written(written)) => {
                        self.mol.source_fingerprint =
                            Some(export::fingerprint_bytes(written.as_bytes()));
                        if export::is_gaussian_input_path(&path) {
                            self.mol.gaussian_template = Some(written);
                        }
                        self.show_inplace_save_notice(&path);
                    }
                    Ok(export::SpliceOutcome::FallbackSaveAs) => {
                        self.save_coordinates_as();
                    }
                    Ok(export::SpliceOutcome::ExternalConflict) => {
                        self.open_external_change_warn_prompt();
                    }
                    Err(e) => {
                        self.show_save_error(&e);
                    }
                }
            }
        }
    }

    pub(crate) fn complete_multi_frame_save_as(&mut self, path: PathBuf) {
        self.dialogs.save_warn_prompt = None;
        self.view.overlay_dirty = true;
        if self
            .mol
            .source_path
            .as_deref()
            .is_some_and(|src| paths_refer_to_same_file(src, &path))
        {
            self.show_save_error(
                "Refused to overwrite multi-frame file; choose a different filename",
            );
            return;
        }
        self.save_coordinates_to_new_path(path, false);
    }

    pub(crate) fn complete_external_conflict_save_as(&mut self, path: PathBuf) {
        self.dialogs.save_warn_prompt = None;
        self.view.overlay_dirty = true;
        if self
            .mol
            .source_path
            .as_deref()
            .is_some_and(|src| paths_refer_to_same_file(src, &path))
        {
            self.show_save_error(
                "Refused to overwrite externally modified file; choose a different filename",
            );
            return;
        }
        let update_source = self.traj.trajectory.is_none();
        self.save_coordinates_to_new_path(path, update_source);
    }

    pub(crate) fn save_coordinates_as(&mut self) {
        if self.mol.atoms.is_empty() {
            self.show_save_error("No structure loaded to save");
            return;
        }
        let hint = self.mol.source_path.clone();
        let Some(path) = self.pick_save_dialog_path(export::SaveDialog::Structure, hint.as_deref())
        else {
            return;
        };
        let update_source = self.traj.trajectory.is_none();
        self.save_coordinates_to_new_path(path, update_source);
    }

    pub(crate) fn save_coordinates_to_new_path(&mut self, path: PathBuf, update_source: bool) {
        let policy = self.save_target_policy();
        if policy != export::SaveTargetPolicy::InPlaceSingleSet
            && self
                .mol
                .source_path
                .as_deref()
                .is_some_and(|src| paths_refer_to_same_file(src, &path))
        {
            let msg = if policy == export::SaveTargetPolicy::MultiSetWarnSaveAs {
                "Refused to overwrite multi-frame file; choose a different filename"
            } else {
                "Refused to overwrite non-coordinate source file; choose a different filename"
            };
            self.show_save_error(msg);
            return;
        }
        if let Some(ap) = self.mol.analysis_path.as_deref()
            && paths_refer_to_same_file(ap, &path)
        {
            let ap_policy = export::classify_source_file(ap, self.mol.atoms.len());
            if ap_policy != export::SaveTargetPolicy::InPlaceSingleSet {
                self.show_save_error(
                    "Refused to overwrite original analysis file; choose a different filename",
                );
                return;
            }
        }
        if let Some(wf_path) = self.props_win.attached_wf_path.as_deref()
            && paths_refer_to_same_file(wf_path, &path)
        {
            let wf_policy = export::classify_source_file(wf_path, self.mol.atoms.len());
            if wf_policy != export::SaveTargetPolicy::InPlaceSingleSet {
                self.show_save_error(
                    "Refused to overwrite attached wavefunction file; choose a different filename",
                );
                return;
            }
        }
        let out_id = crate::io::formats::output_format_id(&path);
        let matches_protected_gau = self
            .mol
            .source_path
            .as_deref()
            .is_some_and(|src| paths_refer_to_same_file(src, &path))
            || self
                .mol
                .analysis_path
                .as_deref()
                .is_some_and(|ap| paths_refer_to_same_file(ap, &path));
        if matches_protected_gau
            && crate::io::formats::format_id(&path) == "inp"
            && out_id == "molden"
        {
            self.show_save_error(
                "Refused to overwrite Gaussian input source file with Molden format; choose a different filename",
            );
            return;
        }
        if matches!(out_id.as_str(), "fchk" | "fch") {
            match export::save_fchk(
                &path,
                &self.mol.atoms,
                self.mol.origin,
                self.mol.cell,
                self.fields.wavefunction.as_deref(),
            ) {
                Ok(()) => {
                    self.dialogs.error_prompt = None;
                    self.view.overlay_dirty = true;
                    if update_source {
                        self.mol.source_fingerprint = None;
                        self.mol.source_path = Some(path.clone());
                        self.mol.source_record_count = 1;
                        self.mol.save_policy = export::SaveTargetPolicy::DirectSaveAs;
                        self.mol.gaussian_template = None;
                    }
                    self.message = format!("Saved Formatted Checkpoint: {}", path.display());
                }
                Err(e) => {
                    self.show_save_error(&e);
                }
            }
            return;
        }
        if matches!(out_id.as_str(), "molden" | "molf" | "mold") {
            let _ = self.ensure_vibrations_loaded();
            match export::save_molden(
                &path,
                &self.mol.atoms,
                self.mol.origin,
                self.mol.cell,
                self.fields.wavefunction.as_deref(),
                self.vib.vibrations.as_ref(),
            ) {
                Ok(outcome) => {
                    self.dialogs.error_prompt = None;
                    self.view.overlay_dirty = true;
                    if update_source {
                        self.mol.source_fingerprint = None;
                        self.mol.source_path = Some(path.clone());
                        self.mol.source_record_count = 1;
                        self.mol.save_policy = export::SaveTargetPolicy::DirectSaveAs;
                        self.mol.gaussian_template = None;
                    }
                    self.message = match outcome {
                        export::MoldenExportOutcome::Wavefunction {
                            with_vibrations: true,
                        } => format!("Saved Molden wavefunction & vibrations: {}", path.display()),
                        export::MoldenExportOutcome::Wavefunction {
                            with_vibrations: false,
                        } => format!("Saved Molden wavefunction: {}", path.display()),
                        export::MoldenExportOutcome::GeometryAndVibrations => format!(
                            "Saved Molden geometry & vibrations: {} (no wavefunction loaded)",
                            path.display()
                        ),
                        export::MoldenExportOutcome::GeometryOnly {
                            topology_changed: true,
                        } => format!(
                            "Saved Molden geometry: {} (scene atoms changed since wavefunction load)",
                            path.display()
                        ),
                        export::MoldenExportOutcome::GeometryOnly {
                            topology_changed: false,
                        } => format!(
                            "Saved Molden geometry: {} (no wavefunction loaded)",
                            path.display()
                        ),
                    };
                }
                Err(e) => {
                    self.show_save_error(&e);
                }
            }
            return;
        }
        if export::is_gaussian_input_path(&path) {
            match export::save_gaussian_with_template(
                &path,
                &self.mol.atoms,
                self.mol.origin,
                self.mol.cell,
                self.mol.gaussian_template.as_deref(),
            ) {
                Ok(written) => {
                    self.dialogs.error_prompt = None;
                    self.view.overlay_dirty = true;
                    if update_source {
                        self.mol.source_fingerprint =
                            Some(export::fingerprint_bytes(written.as_bytes()));
                        self.mol.source_path = Some(path.clone());
                        self.mol.source_record_count = 1;
                        self.mol.save_policy = export::SaveTargetPolicy::InPlaceSingleSet;
                        self.mol.gaussian_template = Some(written);
                    }
                    self.message = format!("Saved coordinates: {}", path.display());
                }
                Err(e) => {
                    self.show_save_error(&e);
                }
            }
            return;
        }
        match export::save_structure(
            &path,
            &self.mol.atoms,
            &self.mol.bonds,
            self.mol.origin,
            self.mol.cell,
        ) {
            Ok(()) => {
                self.dialogs.error_prompt = None;
                self.view.overlay_dirty = true;
                if update_source {
                    let new_policy = export::classify_source_file(&path, self.mol.atoms.len());
                    self.mol.source_fingerprint = (new_policy
                        == export::SaveTargetPolicy::InPlaceSingleSet)
                        .then(|| export::fingerprint_file(&path))
                        .flatten();
                    self.mol.source_path = Some(path.clone());
                    self.mol.source_record_count = 1;
                    self.mol.save_policy = new_policy;
                    self.mol.gaussian_template = None;
                }
                self.message = format!("Saved coordinates: {}", path.display());
            }
            Err(e) => {
                self.show_save_error(&e);
            }
        }
    }

    pub(crate) fn export_vibrations_coordinates(&mut self) {
        if self.mol.atoms.is_empty() {
            self.show_save_error("No structure loaded to save");
            return;
        }
        let hint = self.mol.source_path.clone();
        let Some(path) = self.pick_save_dialog_path(export::SaveDialog::Structure, hint.as_deref())
        else {
            return;
        };
        self.save_coordinates_to_new_path(path, false);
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
        if !self.fields.is_grid_current(grid) {
            let msg = "Selected field belongs to a previous wavefunction; recompute before exporting Cube";
            let title = self.surface_window_title();
            self.surf_win.win.set_title(&format!("{title} | {msg}"));
            self.message = msg.into();
            return;
        }
        let hint = self.mol.source_path.clone();
        let Some(path) = self.pick_save_dialog_path(export::SaveDialog::Cube, hint.as_deref()) else {
            return;
        };
        let Some(grid) = self.fields.grids.get(field_idx) else {
            return;
        };
        if !self.fields.is_grid_current(grid) {
            let msg = "Selected field belongs to a previous wavefunction; recompute before exporting Cube";
            let title = self.surface_window_title();
            self.surf_win.win.set_title(&format!("{title} | {msg}"));
            self.message = msg.into();
            return;
        }
        let msg = match export::save_cube(&path, &self.mol.atoms, self.mol.origin, grid) {
            Ok(()) => format!("Exported Cube: {}", path.display()),
            Err(e) => e,
        };
        let title = self.surface_window_title();
        self.surf_win.win.set_title(&format!("{title} | {msg}"));
        self.message = msg;
    }

    /// Compute the tight crop rectangle `(x0, y0, crop_w, crop_h)` inside the live `(w_win, h_win)`
    /// main viewport covering all visible objects — including the axes triad at its exact live
    /// main-window position when `self.view.axes` is enabled — without moving any object.
    pub(crate) fn live_crop_rect(&self, w_win: i32, h_win: i32, scale: f32) -> (i32, i32, i32, i32) {
        use crate::chem::{dot, element, len};
        use crate::io::formats;
        use crate::render::camera::Projection;

        let cam = self.make_camera(w_win, h_win, 1.0, None);
        let (k, pan_x, pan_y) = cam.ortho_params();
        let half_w = w_win as f32 * 0.5 + pan_x;
        let half_h = h_win as f32 * 0.5 + pan_y;
        let cam_dist_opt = match cam.projection {
            Projection::Orthographic => None,
            Projection::Perspective { fov_y_deg } => {
                let half_fov = (fov_y_deg.clamp(5.0, 120.0) * 0.5).to_radians();
                let tan_h = half_fov.tan().max(1e-4);
                Some((cam.size / cam.zoom.max(1e-4)) / tan_h)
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
        let mut include = |sx: f32, sy: f32, r: f32| {
            min_x = min_x.min(sx - r);
            max_x = max_x.max(sx + r);
            min_y = min_y.min(sy - r);
            max_y = max_y.max(sy + r);
        };

        for i in 0..self.mol.atoms.len() {
            if !self.visible(i) {
                continue;
            }
            let a = &self.mol.atoms[i];
            let v = self.view.rot.map(|row| dot(row, a.p));
            let ke = k_at(v[2]);
            let (_, cov, vdw) = element(&a.s);
            let r = match self.view.style {
                super::Style::BallAndStick => ke * cov * 0.4,
                super::Style::Sphere => ke * vdw,
                super::Style::Stick => (ke * 0.08).max(0.5),
            };
            let (sx, sy) = (half_w + v[0] * ke, half_h - v[1] * ke);
            include(sx, sy, r + 2.0);
            if (self.view.symbols || self.view.numbers) && a.s != "H" {
                let sym = if self.view.symbols { a.s.as_str() } else { "" };
                let num = if self.view.numbers { (i + 1).to_string() } else { String::new() };
                let lbl_chars = sym.chars().count() + num.chars().count();
                let hw = (lbl_chars as f32 * 8.0 - 1.0).max(0.0) * scale * 0.5 + 2.0;
                let hh = 7.0 * scale * 0.5 + 2.0;
                include(sx - hw, sy - hh, 0.0);
                include(sx + hw, sy + hh, 0.0);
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
                        include(half_w + vt[0] * ke, half_h - vt[1] * ke, (ke * 0.12).max(4.0));
                    }
                }
            }
        }

        if self.view.show_cell {
            if let Some(vecs) = self.mol.cell.and_then(formats::cell_vectors) {
                for c in super::cell_corners(vecs, self.mol.origin) {
                    let v = self.view.rot.map(|row| dot(row, c));
                    let ke = k_at(v[2]);
                    include(half_w + v[0] * ke, half_h - v[1] * ke, 3.0);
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
                        include(half_w + v[0] * ke, half_h - v[1] * ke, 2.0);
                    }
                }
            }
        }

        // Include axes triad at its exact live main-window position when visible
        if self.view.axes {
            let u = scale.max(1.0);
            let ox = 60.0 * u;
            let oy = h_win as f32 - 60.0 * u;
            include(ox, oy, 4.0 * u);
            for col in 0..3 {
                let dx = self.view.rot[0][col];
                let dy = -self.view.rot[1][col];
                include(ox + dx * 51.0 * u, oy + dy * 51.0 * u, 9.0 * u);
            }
        }

        if !min_x.is_finite() {
            return (0, 0, w_win, h_win);
        }
        let pad = 12.0 * scale.max(1.0);
        let x0 = (min_x - pad).floor().clamp(0.0, (w_win - 1).max(0) as f32) as i32;
        let y0 = (min_y - pad).floor().clamp(0.0, (h_win - 1).max(0) as f32) as i32;
        let x1 = (max_x + pad).ceil().clamp((x0 + 1) as f32, w_win as f32) as i32;
        let y1 = (max_y + pad).ceil().clamp((y0 + 1) as f32, h_win as f32) as i32;
        (x0, y0, (x1 - x0).max(1), (y1 - y0).max(1))
    }

    /// Build a backend-agnostic `ExportScene` snapshot of the current live visualization (for SVG, EPS, GLB).
    pub(crate) fn build_export_scene(&mut self) -> export::ExportScene {
        use crate::chem::{len, sub};
        use crate::render::camera::Projection;
        use crate::render::material::{BackgroundStyle, MaterialPreset};
        use crate::render::scene::{AtomRadiusStyle, BondKind};

        self.sync_scene_cache(true);
        let (w_win, h_win) = (self.view.last_size.0.max(300), self.view.last_size.1.max(200));
        let scale = self.scale();
        let (x0, y0, crop_w, crop_h) = self.live_crop_rect(w_win, h_win, scale);
        let live_cam = self.make_camera(w_win, h_win, 1.0, None);
        let (k, live_pan_x, live_pan_y) = live_cam.ortho_params();
        // Shift origin by (-x0, -y0) so every object & the axes stay in their exact main-window relative positions
        let pan_x = live_pan_x + (w_win as f32 - crop_w as f32) * 0.5 - x0 as f32;
        let pan_y = live_pan_y + (h_win as f32 - crop_h as f32) * 0.5 - y0 as f32;
        let cam = self.make_camera(crop_w, crop_h, 1.0, Some((k, pan_x, pan_y)));
        let perspective = match cam.projection {
            Projection::Orthographic => None,
            Projection::Perspective { fov_y_deg } => {
                let half_fov = (fov_y_deg.clamp(5.0, 120.0) * 0.5).to_radians();
                let tan_h = half_fov.tan().max(1e-4);
                Some((cam.size / cam.zoom.max(1e-4)) / tan_h)
            }
        };
        let show_surfaces = self
            .fields
            .surfaces
            .iter()
            .any(|s| s.visible && !s.meshes.is_empty());
        let surface_draws = self.build_surface_draws(show_surfaces);
        let frame = self.build_frame(cam, &surface_draws, None);

        let mat_table: Vec<_> = MaterialPreset::ALL.iter().map(|m| m.params()).collect();
        let bond_p = frame.look.bond_material.params();
        let outlined = frame.look.outlines;
        let atom_radius = |a: &crate::render::scene::AtomInstance| -> f32 {
            match frame.atom_style {
                AtomRadiusStyle::BallAndStick => a.cov * 0.4,
                AtomRadiusStyle::Sphere => a.vdw,
                AtomRadiusStyle::Stick => 0.08,
            }
        };

        let mut atoms = Vec::with_capacity(frame.atoms.len());
        for (i, a) in frame.atoms.iter().enumerate() {
            if !a.visible {
                continue;
            }
            let radius = atom_radius(a);
            let mp = mat_table
                .get(a.material_id as usize)
                .copied()
                .unwrap_or_else(|| frame.look.atom_material.params());
            let color = if mp.use_tint != 0 {
                let r = (mp.tint_rgb[0].clamp(0.0, 1.0) * 255.0).round() as u32;
                let g = (mp.tint_rgb[1].clamp(0.0, 1.0) * 255.0).round() as u32;
                let b = (mp.tint_rgb[2].clamp(0.0, 1.0) * 255.0).round() as u32;
                (r << 16) | (g << 8) | b
            } else {
                a.color
            };
            let label = if !a.is_h {
                frame
                    .labels
                    .and_then(|ls| ls.texts.get(i))
                    .cloned()
                    .unwrap_or_default()
            } else {
                String::new()
            };
            atoms.push(export::ExportAtom {
                pos: a.pos,
                radius,
                color,
                text_color: a.text_color,
                label,
                metallic: mp.metallic,
                roughness: mp.roughness,
                outlined,
                picked: a.picked,
                cel_bands: mp.cel_bands as u8,
                unlit: mp.unlit != 0,
            });
        }

        let mut bonds = Vec::new();
        if frame.atom_style != AtomRadiusStyle::Sphere {
            for b in frame.bonds {
                let (ia, ib) = (b.a as usize, b.b as usize);
                if ia >= frame.atoms.len() || ib >= frame.atoms.len() {
                    continue;
                }
                let (aa, ab) = (&frame.atoms[ia], &frame.atoms[ib]);
                if !aa.visible || !ab.visible {
                    continue;
                }
                if b.max_pbc_dist > 0.0 && len(sub(aa.pos, ab.pos)) > b.max_pbc_dist {
                    continue;
                }
                let kind = match b.kind {
                    BondKind::Solid(n) => export::ExportBondKind::Solid(n),
                    BondKind::Aromatic => export::ExportBondKind::Aromatic,
                    BondKind::Dative => export::ExportBondKind::Dative,
                };
                let (ca, cb) = if bond_p.use_tint != 0 {
                    let r = (bond_p.tint_rgb[0].clamp(0.0, 1.0) * 255.0).round() as u32;
                    let g = (bond_p.tint_rgb[1].clamp(0.0, 1.0) * 255.0).round() as u32;
                    let bl = (bond_p.tint_rgb[2].clamp(0.0, 1.0) * 255.0).round() as u32;
                    let tc = (r << 16) | (g << 8) | bl;
                    (tc, tc)
                } else {
                    (aa.color, ab.color)
                };
                bonds.push(export::ExportBond {
                    a: aa.pos,
                    b: ab.pos,
                    side: b.side,
                    radius_a: atom_radius(aa),
                    radius_b: atom_radius(ab),
                    color_a: ca,
                    color_b: cb,
                    kind,
                    metallic: bond_p.metallic,
                    roughness: bond_p.roughness,
                    cel_bands: bond_p.cel_bands as u8,
                    unlit: bond_p.unlit != 0,
                });
            }
        }

        let mut arrows = Vec::new();
        if let Some(arr) = frame.arrows {
            for (i, d) in arr.disp.iter().enumerate() {
                if i >= frame.atoms.len() || !frame.atoms[i].visible || len(*d) < 0.08 {
                    continue;
                }
                let s = frame.atoms[i].pos;
                let tip = [s[0] + d[0] * arr.scale, s[1] + d[1] * arr.scale, s[2] + d[2] * arr.scale];
                arrows.push(export::ExportArrow {
                    start: s,
                    tip,
                    start_radius: atom_radius(&frame.atoms[i]),
                    color: arr.color,
                });
            }
        }

        let dragging_iso_surf = if self.backend.is_gpu()
            && self.surf_win.drag == Some(super::SurfaceDrag::Iso)
        {
            self.fields.selected_surface
        } else {
            None
        };
        let mut draw_group_ids = Vec::with_capacity(frame.surfaces.len());
        if show_surfaces {
            for (surf_idx, surf) in self.fields.surfaces.iter().enumerate() {
                if !surf.visible {
                    continue;
                }
                for mesh in &surf.meshes {
                    if mesh.is_empty() || dragging_iso_surf == Some(surf_idx) {
                        continue;
                    }
                    draw_group_ids.push(surf_idx);
                }
            }
        }

        let surfaces = frame
            .surfaces
            .iter()
            .enumerate()
            .filter(|(_, sd)| !sd.pos.is_empty() && (!sd.tri.is_empty() || sd.dots))
            .map(|(draw_idx, sd)| export::ExportSurface {
                group_id: draw_group_ids.get(draw_idx).copied().unwrap_or(draw_idx),
                pos: sd.pos.to_vec(),
                nrm: sd.nrm.to_vec(),
                tri: sd.tri.to_vec(),
                colors: sd.colors.to_vec(),
                opacity: sd.material.opacity,
                wireframe: sd.wireframe,
                mesh_overlay: sd.material.mesh_overlay,
                dots: sd.dots,
                flat_shading: sd.material.flat_shading,
                all_layers: sd.material.all_layers,
                ambient: sd.material.ambient,
                diffuse: sd.material.diffuse,
                specular: sd.material.specular,
                shininess: sd.material.shininess,
                rim_strength: sd.material.rim_strength,
                cel_bands: sd.material.cel_bands,
                outline: sd.outline.enabled,
                outline_width: sd.outline.width_px,
                outline_color: sd.outline.color,
            })
            .collect();

        let background = match frame.look.background {
            BackgroundStyle::Solid(c) => export::ExportBg::Solid(c),
            BackgroundStyle::VerticalGradient { top, bottom } => export::ExportBg::VerticalGradient { top, bottom },
            BackgroundStyle::RadialVignette { center, edge } => export::ExportBg::RadialVignette { center, edge },
            BackgroundStyle::Transparent => export::ExportBg::Transparent,
        };

        let to_view_dir = |raw_dir: [f32; 3]| -> [f32; 3] {
            let v = if frame.look.camera_fixed_lights {
                raw_dir
            } else {
                [
                    crate::chem::dot(cam.rot[0], raw_dir),
                    crate::chem::dot(cam.rot[1], raw_dir),
                    crate::chem::dot(cam.rot[2], raw_dir),
                ]
            };
            let l = len(v);
            if l > 1e-6 {
                [v[0] / l, v[1] / l, v[2] / l]
            } else {
                [0.0, 0.0, 1.0]
            }
        };
        let key_light = to_view_dir(frame.look.key_light_dir());
        let surface_rig = frame.look.surface_uses_pbr_lighting().then(|| {
            let rig = frame.look.build_light_rig();
            export::vector::ExportSurfaceRig {
                lights: rig.lights.map(|l| export::vector::ExportLight {
                    dir: to_view_dir(l.dir),
                    color: l.color,
                    intensity: l.intensity,
                }),
                ambient_sky: rig.ambient_sky,
                ambient_ground: rig.ambient_ground,
                ambient_strength: rig.ambient_strength,
                env_strength: rig.env_strength,
                exposure: frame.look.exposure,
            }
        });

        let axes_origin = frame.show_axes.then(|| {
            let u = scale.max(1.0);
            (60.0 * u - x0 as f32, (h_win as f32 - 60.0 * u) - y0 as f32)
        });

        export::ExportScene {
            width: crop_w,
            height: crop_h,
            rot: cam.rot,
            k,
            pan_x,
            pan_y,
            perspective,
            background,
            key_light,
            surface_rig,
            depth_cue: frame.look.depth_cue,
            depth_cue_strength: frame.look.depth_cue_strength,
            outline_color: frame.look.outline_color,
            outline_width: frame.look.outline_width,
            show_axes: frame.show_axes,
            axes_origin,
            axes_scale: scale,
            atoms,
            bonds,
            arrows,
            cell_corners: frame.cell_corners,
            surfaces,
        }
    }

    /// Capture the exact live main-window view and crop away only the blank outer margins
    /// (keeping all visible objects and the axes triad in their exact main-window positions).
    pub(crate) fn capture_live_png_pixels(&mut self) -> (u32, u32, Vec<u32>) {
        use crate::render::material::BackgroundStyle;

        self.sync_scene_cache(true);
        let (w_win, h_win) = (self.view.last_size.0.max(300), self.view.last_size.1.max(200));
        let scale = self.scale();
        let camera = self.make_camera(w_win, h_win, 1.0, None);
        let show_surfaces = self
            .fields
            .surfaces
            .iter()
            .any(|s| s.visible && !s.meshes.is_empty());
        let mut backend = std::mem::take(&mut self.backend);
        let full_px = {
            let surface_draws = self.build_surface_draws(show_surfaces);
            let frame = self.build_frame(camera, &surface_draws, None);
            backend.capture_live_rgb(w_win, h_win, &frame, |canvas| {
                self.paint_scene_overlay(canvas, scale, true, show_surfaces, true);
            })
        };
        self.backend = backend;

        let pad = (12.0 * scale.max(1.0)).round() as i32;
        let (x0, y0, cw, ch) = match self.render_settings.background {
            BackgroundStyle::Solid(bg_rgb) => {
                // Pixel-exact tight crop around every visible object (atoms, bonds, shadows, outlines, surfaces, axes)
                let (br, bg, bb) = (
                    ((bg_rgb >> 16) & 255) as i32,
                    ((bg_rgb >> 8) & 255) as i32,
                    (bg_rgb & 255) as i32,
                );
                let (mut min_x, mut max_x) = (w_win, -1i32);
                let (mut min_y, mut max_y) = (h_win, -1i32);
                for y in 0..h_win {
                    let row = (y * w_win) as usize;
                    for x in 0..w_win {
                        let c = full_px[row + x as usize];
                        let dr = (((c >> 16) & 255) as i32 - br).abs();
                        let dg = (((c >> 8) & 255) as i32 - bg).abs();
                        let db = ((c & 255) as i32 - bb).abs();
                        if dr > 2 || dg > 2 || db > 2 {
                            min_x = min_x.min(x);
                            max_x = max_x.max(x);
                            min_y = min_y.min(y);
                            max_y = max_y.max(y);
                        }
                    }
                }
                if min_x <= max_x && min_y <= max_y {
                    let cx0 = (min_x - pad).max(0);
                    let cy0 = (min_y - pad).max(0);
                    let cx1 = (max_x + 1 + pad).min(w_win);
                    let cy1 = (max_y + 1 + pad).min(h_win);
                    (cx0, cy0, (cx1 - cx0).max(1), (cy1 - cy0).max(1))
                } else {
                    (0, 0, w_win, h_win)
                }
            }
            _ => self.live_crop_rect(w_win, h_win, scale),
        };

        let mut cropped = Vec::with_capacity((cw * ch) as usize);
        for y in y0..(y0 + ch) {
            let start = (y * w_win + x0) as usize;
            cropped.extend_from_slice(&full_px[start..start + cw as usize]);
        }
        (cw as u32, ch as u32, cropped)
    }

    pub(crate) fn export_visualization(&mut self) {
        if self.mol.atoms.is_empty() {
            self.message = "No structure loaded to export".into();
            return;
        }
        let hint = self.mol.source_path.clone();
        let Some(path) =
            self.pick_save_dialog_path(export::SaveDialog::VisualExport, hint.as_deref())
        else {
            return;
        };
        self.message = match self.export_visualization_to_path(&path) {
            Ok(msg) => msg,
            Err(e) => e,
        };
    }

    /// Export the current live visualization directly to `path` based on its file extension (`.png`, `.svg`, `.eps`, `.glb`).
    pub(crate) fn export_visualization_to_path(&mut self, path: &std::path::Path) -> Result<String, String> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| !e.is_empty())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_else(|| "png".to_string());
        match ext.as_str() {
            "svg" => {
                let scene = self.build_export_scene();
                export::save_svg(path, &scene)?;
                Ok(format!("Exported SVG: {}", path.display()))
            }
            "eps" => {
                let scene = self.build_export_scene();
                export::save_eps(path, &scene)?;
                Ok(format!("Exported EPS: {}", path.display()))
            }
            "glb" => {
                let scene = self.build_export_scene();
                export::save_glb(path, &scene)?;
                Ok(format!("Exported glTF 2.0 (.glb): {}", path.display()))
            }
            "png" => {
                let (w, h, px) = self.capture_live_png_pixels();
                export::save_png(path, w, h, &px, 96)?;
                Ok(format!("Exported live PNG ({w}x{h}): {}", path.display()))
            }
            other => Err(format!(
                "Unsupported visualization format '.{other}' (supported: .png, .svg, .eps, .glb)"
            )),
        }
    }

}

fn rgb_u32_to_pub_rgba(px: &[u32], transparent: bool) -> Vec<[f32; 4]> {
    px.iter()
        .map(|&c| {
            if transparent && c == 0xffffff {
                [0.0, 0.0, 0.0, 0.0]
            } else {
                [
                    ((c >> 16) & 255) as f32 / 255.0,
                    ((c >> 8) & 255) as f32 / 255.0,
                    (c & 255) as f32 / 255.0,
                    1.0,
                ]
            }
        })
        .collect()
}

fn pub_format_tag(transparent: bool, bit16: bool) -> &'static str {
    match (transparent, bit16) {
        (false, false) => "RGB8",
        (true, false) => "RGBA8",
        (false, true) => "RGB16",
        (true, true) => "RGBA16",
    }
}

fn paths_refer_to_same_file(a: &std::path::Path, b: &std::path::Path) -> bool {
    if a == b {
        return true;
    }
    std::fs::canonicalize(a)
        .ok()
        .zip(std::fs::canonicalize(b).ok())
        .is_some_and(|(ca, cb)| ca == cb)
}
