//! Dựng cảnh 3D (nguyên tử, liên kết, vector dao động, ô mạng đơn vị, nhãn, trục, overlay) và chọn đối tượng.

use super::{App, Style};
use crate::io::formats;
use crate::io::trajectory::Program;
use crate::render::camera::Camera;
use crate::render::mesh_raster::{MeshMaterial, OutlineSpec};
use crate::render::scene::{
    ArrowSet, AtomInstance, AtomRadiusStyle, BondInstance, BondKind, IsoPreviewSpec, LabelSet,
    SceneFrame, SurfaceDraw,
};
use crate::render::Canvas;
use crate::surface::{LobeMode, TransparencyMode};
use crate::ui::px;
use std::sync::Arc;
use winit::window::Window;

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

    pub(crate) fn visible(&self, i: usize) -> bool {
        self.view.show_h || self.mol.atoms[i].s != "H"
    }

    pub(crate) fn make_camera(
        &self,
        w: i32,
        h: i32,
        ratio: f32,
        export_override: Option<(f32, f32, f32)>,
    ) -> Camera {
        Camera {
            rot: self.view.rot,
            zoom: self.view.zoom,
            pan: self.view.pan,
            size: self.view.size,
            projection: self.view.projection,
            viewport: (w, h),
            ratio,
            export_override,
        }
    }

    fn atom_radius_style(&self) -> AtomRadiusStyle {
        match self.view.style {
            Style::BallAndStick => AtomRadiusStyle::BallAndStick,
            Style::Sphere => AtomRadiusStyle::Sphere,
            Style::Stick => AtomRadiusStyle::Stick,
        }
    }

    /// Synchronize cached world-space atom, bond, label, and surface color buffers (rebuilt only on revision change).
    pub(crate) fn sync_scene_cache(&mut self, for_export: bool) {
        self.sync_atom_cache();
        if self.view.symbols || self.view.numbers {
            self.sync_label_cache();
        }
        self.scene_cache.revs.surfaces = self.fields.surface_rev;

        // Compact fingerprint of picked atom indices (at most 4 atoms)
        let mut pick_sig: u64 = 0;
        if !for_export {
            for &idx in &self.input.pick {
                pick_sig = pick_sig.wrapping_mul(1_000_003).wrapping_add(idx as u64 + 1);
            }
        }

        // 1. Rebuild AtomInstances only when geometry, show_h, pick state, material, or export mode changed
        let atom_mat_idx = self.render_settings.atom_material.index();
        let auto_metal = self.render_settings.metal_elements_auto;
        let metal_mat_idx = crate::render::material::MaterialPreset::Metal.index();
        let atoms_dirty = self.scene_cache.atoms_geom_rev != self.scene_cache.revs.geometry
            || self.scene_cache.atom_instances.len() != self.mol.atoms.len()
            || self.scene_cache.atoms_show_h != self.view.show_h
            || self.scene_cache.atoms_for_export != for_export
            || self.scene_cache.atoms_pick_sig != pick_sig
            || self.scene_cache.atoms_mat_idx != atom_mat_idx
            || self.scene_cache.atoms_auto_metal != auto_metal;
        if atoms_dirty {
            let show_h = self.view.show_h;
            let pick = &self.input.pick;
            self.scene_cache.atom_instances.clear();
            self.scene_cache
                .atom_instances
                .reserve(self.mol.atoms.len());
            for (i, (a, ec)) in self.mol.atoms.iter().zip(&self.mol.elem_cache).enumerate() {
                let material_id = if auto_metal && crate::chem::is_metal(&a.s) {
                    metal_mat_idx
                } else {
                    atom_mat_idx
                };
                self.scene_cache.atom_instances.push(AtomInstance {
                    pos: a.p,
                    color: ec.color,
                    cov: ec.cov,
                    vdw: ec.vdw,
                    text_color: ec.text_color,
                    is_h: ec.is_h,
                    visible: show_h || !ec.is_h,
                    picked: !for_export && !pick.is_empty() && pick.contains(&i),
                    material_id,
                });
            }
            self.scene_cache.atoms_geom_rev = self.scene_cache.revs.geometry;
            self.scene_cache.atoms_show_h = show_h;
            self.scene_cache.atoms_for_export = for_export;
            self.scene_cache.atoms_pick_sig = pick_sig;
            self.scene_cache.atoms_mat_idx = atom_mat_idx;
            self.scene_cache.atoms_auto_metal = auto_metal;
            self.scene_cache.revs.style = self.scene_cache.revs.style.wrapping_add(1);
        }

        // 2. Rebuild BondInstances only when topology, kekule, or PBC clipping changed
        let clip_pbc = self.mol.cell.is_some()
            && self.traj.trajectory.as_ref().is_some_and(|t| {
                matches!(t.program, Program::Dcd | Program::Xtc | Program::Gro)
            });
        let bonds_dirty = self.scene_cache.bonds_topo_rev != self.scene_cache.revs.topology
            || self.scene_cache.bond_instances.len() != self.mol.bonds.len()
            || self.scene_cache.bonds_kekule != self.view.kekule
            || self.scene_cache.bonds_clip_pbc != clip_pbc;
        if bonds_dirty {
            let kekule = self.view.kekule;
            self.scene_cache.bond_instances.clear();
            self.scene_cache
                .bond_instances
                .reserve(self.mol.bonds.len());
            for b in &self.mol.bonds {
                let kind = if b.dative {
                    BondKind::Dative
                } else if b.aromatic && !kekule {
                    BondKind::Aromatic
                } else {
                    BondKind::Solid(b.order)
                };
                let max_pbc_dist = if clip_pbc {
                    (self.mol.elem_cache[b.a].cov + self.mol.elem_cache[b.b].cov + 1.0).max(3.5)
                } else {
                    0.0
                };
                self.scene_cache.bond_instances.push(BondInstance {
                    a: b.a as u32,
                    b: b.b as u32,
                    side: b.side,
                    kind,
                    max_pbc_dist,
                });
            }
            self.scene_cache.bonds_topo_rev = self.scene_cache.revs.topology;
            self.scene_cache.bonds_kekule = kekule;
            self.scene_cache.bonds_clip_pbc = clip_pbc;
            self.scene_cache.revs.style = self.scene_cache.revs.style.wrapping_add(1);
        }

        // 3. Synchronize surface color buffers (mapped colors cached by key; uniform colors updated in-place)
        let show_surfaces = self
            .fields
            .surfaces
            .iter()
            .any(|s| s.visible && !s.meshes.is_empty())
            && !self.surfaces_hidden_by_motion();
        if !show_surfaces {
            self.scene_cache.surface_color_keys.clear();
            self.scene_cache.surface_colors.clear();
            return;
        }

        let mut slot = 0usize;
        for surf in &self.fields.surfaces {
            if !surf.visible {
                continue;
            }
            let app = &surf.appearance;
            for (mi, mesh) in surf.meshes.iter().enumerate() {
                if mesh.is_empty() {
                    continue;
                }
                if slot >= self.scene_cache.surface_colors.len() {
                    self.scene_cache.surface_colors.push(Vec::new());
                    self.scene_cache.surface_color_keys.push(None);
                }
                if surf.is_mapped() && mesh.val.len() == mesh.pos.len() {
                    let key = Some((
                        surf.id,
                        mi,
                        mesh.val.len(),
                        app.colormap as u8,
                        app.map_min.to_bits(),
                        app.map_max.to_bits(),
                        app.colormap_reverse,
                    ));
                    if self.scene_cache.surface_color_keys[slot] != key {
                        let buf = &mut self.scene_cache.surface_colors[slot];
                        buf.clear();
                        buf.reserve(mesh.val.len());
                        for &val in &mesh.val {
                            buf.push(app.colormap.sample_value(
                                val,
                                app.map_min,
                                app.map_max,
                                app.colormap_reverse,
                            ));
                        }
                        self.scene_cache.surface_color_keys[slot] = key;
                    }
                } else {
                    let col = if mesh.sign >= 0 {
                        app.pos_color
                    } else {
                        app.neg_color
                    };
                    let buf = &mut self.scene_cache.surface_colors[slot];
                    if buf.len() == 1 {
                        buf[0] = col;
                    } else {
                        buf.clear();
                        buf.push(col);
                    }
                    self.scene_cache.surface_color_keys[slot] = None;
                }
                slot += 1;
            }
        }
        self.scene_cache.surface_colors.truncate(slot);
        self.scene_cache.surface_color_keys.truncate(slot);
    }

    pub(crate) fn build_surface_draws(&self, show_surfaces: bool) -> Vec<SurfaceDraw<'_>> {
        if !show_surfaces {
            return Vec::new();
        }
        let dragging_iso_surf = if self.backend.is_gpu() && self.surf_win.drag == Some(super::SurfaceDrag::Iso) {
            self.fields.selected_surface
        } else {
            None
        };
        let mut out = Vec::with_capacity(self.scene_cache.surface_colors.len());
        let mut slot = 0usize;
        for (surf_idx, surf) in self.fields.surfaces.iter().enumerate() {
            if !surf.visible {
                continue;
            }
            let app = &surf.appearance;
            for mesh in &surf.meshes {
                if mesh.is_empty() {
                    continue;
                }
                if dragging_iso_surf == Some(surf_idx) {
                    slot += 1;
                    continue;
                }
                let material = MeshMaterial {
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
                    surface_id: 0,
                };
                let outline = OutlineSpec {
                    enabled: app.outline,
                    width_px: app.outline_width,
                    color: app.outline_color,
                };
                out.push(SurfaceDraw {
                    pos: &mesh.pos,
                    nrm: &mesh.nrm,
                    tri: &mesh.tri,
                    colors: &self.scene_cache.surface_colors[slot],
                    material,
                    outline,
                    wireframe: app.wireframe,
                    dots: app.dots,
                });
                slot += 1;
            }
        }
        out
    }

    pub(crate) fn build_frame<'a>(
        &'a self,
        camera: Camera,
        surfaces: &'a [SurfaceDraw<'a>],
        bands_override: Option<usize>,
    ) -> SceneFrame<'a> {
        let arrows = if self.vib.vectors {
            self.vib
                .vibrations
                .as_ref()
                .zip(self.vib.mode)
                .and_then(|(vib, idx)| vib.modes.get(idx))
                .map(|mode| ArrowSet {
                    disp: &mode.disp,
                    color: if mode.freq_cm1 < 0.0 { 0xdc2626 } else { 0x2563eb },
                    scale: 0.55 + self.vib.amp * 1.4,
                })
        } else {
            None
        };
        let cell_corners = if self.view.show_cell {
            self.mol
                .cell
                .and_then(formats::cell_vectors)
                .map(|vecs| super::cell_corners(vecs, self.mol.origin))
        } else {
            None
        };
        let labels = (self.view.symbols || self.view.numbers).then_some(LabelSet {
            texts: &self.mol.label_cache,
        });
        let iso_preview = if self.backend.is_gpu()
            && self.surf_win.drag == Some(super::SurfaceDrag::Iso)
            && !self.surfaces_hidden_by_motion()
        {
            self.fields.active_surface().and_then(|surf| {
                if !surf.visible {
                    return None;
                }
                let grid = self.fields.grids.get(surf.field_idx)?;
                let app = &surf.appearance;
                Some(IsoPreviewSpec {
                    grid,
                    mol_origin_ang: self.mol.origin,
                    iso: surf.iso,
                    lobe_mode: match app.lobe_mode {
                        LobeMode::Both => 0,
                        LobeMode::PositiveOnly => 1,
                        LobeMode::NegativeOnly => 2,
                    },
                    pos_color: app.pos_color,
                    neg_color: app.neg_color,
                    opacity: app.opacity,
                    ambient: app.ambient,
                    diffuse: app.diffuse,
                    specular: app.specular,
                    shininess: app.shininess,
                    rim_strength: app.rim_strength,
                })
            })
        } else {
            None
        };
        SceneFrame {
            camera,
            atoms: &self.scene_cache.atom_instances,
            atom_style: self.atom_radius_style(),
            bonds: &self.scene_cache.bond_instances,
            arrows,
            cell_corners,
            labels,
            surfaces,
            iso_preview,
            show_axes: self.view.axes,
            ui_scale: self.scale(),
            look: &self.render_settings,
            revs: self.scene_cache.revs,
            bands_override,
        }
    }

    /// Render the main live window through `RenderBackend`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_window_via_backend(
        &mut self,
        window: &Arc<Window>,
        w: i32,
        h: i32,
        scale: f32,
        dynamic_div: i32,
        sample_index: u32,
        sample_count: u32,
    ) -> super::render_backend::DrawOutcome {
        self.sync_scene_cache(false);
        let camera = self.make_camera(w, h, 1.0, None);
        self.view.last_k = camera.ortho_params().0;
        self.view.last_size = (w, h);
        self.sync_error_modal_wrap();
        let show_surfaces = self
            .fields
            .surfaces
            .iter()
            .any(|s| s.visible && !s.meshes.is_empty())
            && !self.surfaces_hidden_by_motion();
        // On GPU, axes triad & letters are rendered by GPU Pass 4, so rotating never dirties the CPU UI overlay.
        let overlay_dirty = self.view.overlay_dirty;
        let draw_axes_in_overlay = !self.backend.is_gpu();
        self.view.active_renderer_status = Some(self.backend.status_line(&self.renderer_reason));
        let mut backend = std::mem::take(&mut self.backend);
        let outcome = {
            let surface_draws = self.build_surface_draws(show_surfaces);
            let frame = self.build_frame(camera, &surface_draws, None);
            backend.draw_window(window, &frame, dynamic_div, sample_index, sample_count, overlay_dirty, |canvas| {
                self.paint_scene_overlay(canvas, scale, false, show_surfaces, draw_axes_in_overlay);
            })
        };
        self.backend = backend;
        self.view.active_renderer_status = None;
        if matches!(outcome, super::render_backend::DrawOutcome::Presented(_)) {
            self.view.overlay_dirty = false;
        }
        outcome
    }

    /// Render an offscreen publication image through `RenderBackend`.
    pub(crate) fn render_offscreen_via_backend(
        &mut self,
        w: i32,
        h: i32,
        scale: f32,
        ratio: f32,
        for_export: bool,
        export_cam: Option<(f32, f32, f32)>,
    ) -> Vec<u32> {
        self.sync_scene_cache(for_export);
        let camera = self.make_camera(w, h, ratio, export_cam);
        let show_surfaces = self
            .fields
            .surfaces
            .iter()
            .any(|s| s.visible && !s.meshes.is_empty())
            && !self.surfaces_hidden_by_motion();
        self.view.active_renderer_status = Some(self.backend.status_line(&self.renderer_reason));
        let mut backend = std::mem::take(&mut self.backend);
        let px = {
            let surface_draws = self.build_surface_draws(show_surfaces);
            let frame = self.build_frame(camera, &surface_draws, None);
            backend.render_offscreen(w, h, &frame, |canvas| {
                self.paint_scene_overlay(canvas, scale, for_export, show_surfaces, true);
            })
        };
        self.backend = backend;
        self.view.active_renderer_status = None;
        px
    }

    #[cfg(test)]
    pub(crate) fn paint(&mut self, canvas: &mut Canvas) {
        let scale = self.scale();
        self.paint_scene(canvas, scale, 1.0, false, None);
    }

    /// Render the 3D scene at `1/div` resolution and upscale, keeping 2D HUD overlays at full native resolution.
    #[cfg(test)]
    pub(crate) fn paint_dynamic(&mut self, canvas: &mut Canvas, div: i32) {
        let scale = self.scale();
        self.sync_scene_cache(false);
        let camera = self.make_camera(canvas.w, canvas.h, 1.0, None);
        self.view.last_k = camera.ortho_params().0;
        self.view.last_size = (canvas.w, canvas.h);
        self.sync_error_modal_wrap();
        let show_surfaces = self
            .fields
            .surfaces
            .iter()
            .any(|s| s.visible && !s.meshes.is_empty())
            && !self.surfaces_hidden_by_motion();
        self.view.active_renderer_status = Some(self.backend.status_line(&self.renderer_reason));
        let mut backend = std::mem::take(&mut self.backend);
        {
            let surface_draws = self.build_surface_draws(show_surfaces);
            let frame = self.build_frame(camera, &surface_draws, None);
            backend.draw_into_canvas(canvas, &frame, div, |c| {
                self.paint_scene_overlay(c, scale, false, show_surfaces, true);
            });
        }
        self.backend = backend;
        self.view.active_renderer_status = None;
    }


    /// Execute the live window frame lifecycle (including dynamic-res, one-shot CPU `2x2` idle SSAA,
    /// and cached 3D buffer reuse on overlay-only repaints) into an in-memory `Canvas` for testing.
    #[cfg(test)]
    pub(crate) fn paint_live_frame(&mut self, canvas: &mut Canvas, now: std::time::Instant) {
        let scale = self.scale();
        let eff_div = self.view.interactive_div;
        let (is_refine_step, sample_index, sample_count) = self.begin_frame_samples();
        self.sync_scene_cache(false);
        let camera = self.make_camera(canvas.w, canvas.h, 1.0, None);
        self.view.last_k = camera.ortho_params().0;
        self.view.last_size = (canvas.w, canvas.h);
        self.sync_error_modal_wrap();
        let show_surfaces = self.has_active_visible_surfaces();
        self.view.active_renderer_status = Some(self.backend.status_line(&self.renderer_reason));
        let mut backend = std::mem::take(&mut self.backend);
        {
            let surface_draws = self.build_surface_draws(show_surfaces);
            let frame = self.build_frame(camera, &surface_draws, None);
            backend.draw_into_canvas_samples(canvas, &frame, eff_div, sample_count, |c| {
                self.paint_scene_overlay(c, scale, false, show_surfaces, true);
            });
        }
        self.backend = backend;
        self.view.active_renderer_status = None;
        self.view.overlay_dirty = false;
        self.finish_frame_refinement(eff_div, is_refine_step, sample_index, sample_count, now);
    }

    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn render_headless_gpu(
        &mut self,
        renderer: &mut crate::render::gpu::GpuRenderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        w: u32,
        h: u32,
    ) -> Result<Vec<u32>, String> {
        self.render_headless_gpu_samples(renderer, device, queue, w, h, 1)
    }

    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn render_headless_gpu_samples(
        &mut self,
        renderer: &mut crate::render::gpu::GpuRenderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        w: u32,
        h: u32,
        samples: u32,
    ) -> Result<Vec<u32>, String> {
        self.sync_scene_cache(true);
        let camera = self.make_camera(w as i32, h as i32, 1.0, None);
        let show_surfaces = self
            .fields
            .surfaces
            .iter()
            .any(|s| s.visible && !s.meshes.is_empty());
        let surface_draws = self.build_surface_draws(show_surfaces);
        let frame = self.build_frame(camera, &surface_draws, None);
        renderer.render_offscreen_rgb_samples(device, queue, w, h, &frame, samples)
    }

    #[cfg(test)]
    pub(crate) fn paint_with_bands(&mut self, canvas: &mut Canvas, max_bands: usize) {
        let scale = self.scale();
        self.paint_into_canvas(canvas, scale, 1.0, false, None, Some(max_bands));
    }

    #[cfg(test)]
    pub(crate) fn paint_scene(
        &mut self,
        canvas: &mut Canvas,
        scale: f32,
        ratio: f32,
        for_export: bool,
        export_cam: Option<(f32, f32, f32)>,
    ) {
        self.paint_into_canvas(canvas, scale, ratio, for_export, export_cam, None);
    }

    #[cfg(test)]
    fn paint_into_canvas(
        &mut self,
        canvas: &mut Canvas,
        scale: f32,
        ratio: f32,
        for_export: bool,
        export_cam: Option<(f32, f32, f32)>,
        bands_override: Option<usize>,
    ) {
        self.sync_scene_cache(for_export);
        let camera = self.make_camera(canvas.w, canvas.h, ratio, export_cam);
        if !for_export {
            self.view.last_k = camera.ortho_params().0;
            self.view.last_size = (canvas.w, canvas.h);
            self.sync_error_modal_wrap();
        }
        let show_surfaces = self
            .fields
            .surfaces
            .iter()
            .any(|s| s.visible && !s.meshes.is_empty())
            && !self.surfaces_hidden_by_motion();
        self.view.active_renderer_status = Some(self.backend.status_line(&self.renderer_reason));
        let mut backend = std::mem::take(&mut self.backend);
        {
            let surface_draws = self.build_surface_draws(show_surfaces);
            let frame = self.build_frame(camera, &surface_draws, bands_override);
            backend.draw_into_canvas(canvas, &frame, 1, |c| {
                self.paint_scene_overlay(c, scale, for_export, show_surfaces, true);
            });
        }
        self.backend = backend;
        self.view.active_renderer_status = None;
        #[cfg(test)]
        if !for_export {
            self.ensure_projected();
        }
    }

    /// Compute screen-space atom projections on demand (used for click picking and tests, never per live frame).
    pub(crate) fn ensure_projected(&mut self) {
        let (w, h) = self.view.last_size;
        if w <= 0 || h <= 0 {
            return;
        }
        self.sync_atom_cache();
        let cam = self.make_camera(w, h, 1.0, None);
        let (k, _, _) = cam.ortho_params();
        self.view.last_k = k;
        let style = self.view.style;
        self.view.projected.clear();
        self.view.projected.reserve(self.mol.atoms.len());
        for (a, ec) in self.mol.atoms.iter().zip(&self.mol.elem_cache) {
            let (p, k_eff) = cam.project_point(a.p);
            let r = match style {
                Style::BallAndStick => k_eff * ec.cov * 0.4,
                Style::Sphere => k_eff * ec.vdw,
                Style::Stick => (k_eff * 0.08).max(0.5),
            };
            self.view.projected.push((p[0], p[1], p[2], r));
        }
    }

    pub(crate) fn paint_scene_overlay(
        &self,
        canvas: &mut Canvas,
        scale: f32,
        for_export: bool,
        show_surfaces: bool,
        draw_axes: bool,
    ) {
        let h = canvas.h as f32;
        // Trục tọa độ ở góc dưới trái, vẽ trước lớp menu để không đè lên nút menu
        let unit = scale;
        let origin = (60.0 * unit, h - 60.0 * unit);
        let mut triad: Vec<(f32, f32, f32, &str, u32)> = [("X", 0xd62728), ("Y", 0x2ca02c), ("Z", 0x1f4fd6)]
            .into_iter().enumerate()
            .map(|(n, (name, color))| (self.view.rot[0][n], -self.view.rot[1][n], self.view.rot[2][n], name, color))
            .collect();
        triad.sort_by(|a, b| a.2.total_cmp(&b.2));
        if draw_axes && self.view.axes {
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
                let draw_chevron = |canvas: &mut Canvas, r: (i32, i32, i32, i32), is_active: bool, is_hovered: bool| {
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
                };
                let items = self.menu_items();
                for (row, item) in items.iter().enumerate() {
                    let r = self.menu_item_rect_at(row, scale);
                    let is_active = item.active == Some(true);
                    let is_hovered = self.view.menu_hover == Some(row) || self.view.menu_focus == Some(row);
                    crate::ui::widgets::draw_menu_button(canvas, r, &item.label, is_active, is_hovered, scale);
                    if super::menu::OpenSubmenu::from_menu_row(row).is_some() {
                        draw_chevron(canvas, r, is_active, is_hovered);
                    }
                }
                let r0 = self.menu_item_rect_at(0, scale);
                let main_div_y = self.menu_divider_y_at(scale);
                for x in r0.0..(r0.0 + r0.2) {
                    canvas.set(x, main_div_y, 0xe2e8f0);
                }
                let modal_clear = !self.view.show_info
                    && self.dialogs.traj_prompt.is_none()
                    && self.dialogs.error_prompt.is_none()
                    && self.dialogs.save_warn_prompt.is_none();
                if modal_clear {
                    if let Some(kind) = self.view.open_submenu {
                        let sub = self.submenu_layout_at(kind, canvas.w, canvas.h, scale);
                        let sp = sub.panel_r;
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
                        if let Some(&first_sub_r) = sub.items.first() {
                            for &dy in &sub.dividers {
                                for x in first_sub_r.0..(first_sub_r.0 + first_sub_r.2) {
                                    canvas.set(x, dy, 0xe2e8f0);
                                }
                            }
                        }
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
                            if sitem.flyout.is_some() {
                                draw_chevron(canvas, r, sitem.active, is_hovered);
                            }
                        }

                        // Level 3 flyout (Style ▸ / Bonds ▸ inside View ▸)
                        if kind == super::menu::OpenSubmenu::View
                            && let Some(fkind) = self.view.open_flyout
                        {
                            let fly = self.flyout_layout_at(fkind, canvas.w, canvas.h, scale);
                            let fp = fly.panel_r;
                            canvas.rounded_rect(
                                fp.0 + px(2, scale),
                                fp.1 + px(2, scale),
                                fp.2,
                                fp.3,
                                8.0 * scale,
                                0x0f172a,
                                0x0f172a,
                                0.12,
                            );
                            canvas.rounded_rect(
                                fp.0, fp.1, fp.2, fp.3, 8.0 * scale, 0xffffff, 0xe2e8f0, 0.98,
                            );
                            if let Some(&first_fly_r) = fly.items.first() {
                                for &dy in &fly.dividers {
                                    for x in first_fly_r.0..(first_fly_r.0 + first_fly_r.2) {
                                        canvas.set(x, dy, 0xe2e8f0);
                                    }
                                }
                            }
                            let fly_items = self.flyout_items(fkind);
                            for (fidx, fitem) in fly_items.iter().enumerate() {
                                let fr = fly.items[fidx];
                                let f_hovered = self.view.fly_hover == Some(fidx)
                                    || self.view.fly_focus == Some(fidx);
                                crate::ui::widgets::draw_ui_button_state(
                                    canvas,
                                    fr,
                                    &fitem.label,
                                    fitem.active,
                                    f_hovered,
                                    fitem.enabled,
                                    true,
                                    scale,
                                );
                            }
                            if let Some((frow, fopacity)) =
                                self.view.fly_tooltip.render_state_at(std::time::Instant::now())
                                && let Some(fitem) = fly_items.get(frow)
                            {
                                let (tip_r, lines) = self.flyout_tooltip_layout_at(
                                    fkind, frow, canvas.w, canvas.h, scale,
                                );
                                crate::ui::widgets::draw_tooltip_box(
                                    canvas,
                                    tip_r,
                                    &fitem.tooltip_spec(),
                                    &lines,
                                    fopacity,
                                    scale,
                                );
                            }
                        }

                        if let Some((row, opacity)) =
                            self.view.sub_tooltip.render_state_at(std::time::Instant::now())
                        {
                            let open_fly_row = if kind == super::menu::OpenSubmenu::View {
                                self.view.open_flyout.map(super::menu::OpenFlyout::view_row)
                            } else {
                                None
                            };
                            if open_fly_row != Some(row)
                                && let Some(sitem) = sub_items.get(row)
                            {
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
            if let Some((done, total, label)) = self.pub_export_progress() {
                let (card_r, cancel_r) = self.export_progress_card();
                canvas.rounded_rect(card_r.0, card_r.1, card_r.2, card_r.3, 8.0 * scale, 0xf8fafc, 0x94a3b8, 0.96);
                let frac = (done as f32 / total.max(1) as f32).clamp(0.0, 1.0);
                let pct = (frac * 100.0).round() as u32;
                let txt = format!("{label} — {pct}% ({done}/{total})");
                canvas.text_ui(card_r.0 + px(12, scale), card_r.1 + px(15, scale), &txt, 0x0f172a, 11.5 * scale, true, 1.0);
                let bar_x = card_r.0 + px(12, scale);
                let bar_y = card_r.1 + px(30, scale);
                let bar_w = (cancel_r.0 - bar_x - px(10, scale)).max(24);
                let bar_h = px(8, scale).max(6);
                canvas.rounded_rect(bar_x, bar_y, bar_w, bar_h, (bar_h as f32) * 0.5, 0xe2e8f0, 0xcbd5e1, 1.0);
                let fill_w = ((bar_w as f32) * frac).round() as i32;
                if fill_w > 2 {
                    canvas.rounded_rect(bar_x, bar_y, fill_w, bar_h, (bar_h as f32) * 0.5, 0x2563eb, 0x2563eb, 1.0);
                }
                crate::ui::widgets::draw_button_ex(
                    canvas,
                    cancel_r,
                    "Cancel",
                    false,
                    crate::ui::rect::contains(cancel_r, self.input.mouse),
                    scale,
                );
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
            if let Some(prompt) = &self.dialogs.error_prompt {
                let (bx, by, box_w, box_h, ok_r) = self.error_box(prompt);
                let (border_c, title_c) = if prompt.is_error {
                    (0xdc2626, 0xb91c1c)
                } else {
                    (0x2563eb, 0x1e40af)
                };
                canvas.rect(bx, by, box_w, box_h, 0xf8fafc, border_c, 1.0);
                canvas.text(bx + px(14, scale), by + px(12, scale), &prompt.title, title_c, scale);
                for (i, line) in prompt.lines.iter().enumerate() {
                    canvas.text(bx + px(14, scale), by + px(34, scale) + i as i32 * px(15, scale), line, 0x1e293b, scale);
                }
                crate::ui::widgets::draw_button_ex(canvas, ok_r, "OK", true, crate::ui::rect::contains(ok_r, self.input.mouse), scale);
            }
            self.paint_save_warn_prompt(canvas, scale);
        }
    }

    pub(crate) fn surfaces_hidden_by_motion(&self) -> bool {
        if self.backend.is_gpu() {
            return false;
        }
        self.vib.playing
            || (self.vib.mode.is_some() && self.vib.phase.sin().abs() > 1e-4)
            || self.traj.playing
            || (self.traj.trajectory.is_some() && self.traj.current_step > 0)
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
