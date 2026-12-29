//! Volumetric scalar fields, loaded wavefunctions, LRU grid cache, background evaluation jobs,
//! and active isosurface state management (`FieldState`).

use crate::chem::basis::{Spin, Wavefunction};
use crate::chem::esp::EspEvaluator;
use crate::chem::grid::{FieldKind, ScalarGrid, ANG_TO_BOHR};
use crate::chem::orbital_eval::{
    auto_grid_spec, auto_orbital_grid_spec, eval_density_from_orbitals_on_grid,
    eval_density_matrix_on_grid, eval_orbital_on_grid, EvalControl, GridQuality,
};
use crate::chem::Atom;
use crate::surface::{
    extract_surface_meshes, sample_mapped_field, Appearance, ColormapKind, LobeMode, Surface,
};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

const MAX_CACHE_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DensityOption {
    TotalOrbital,
    SpinOrbital,
    Matrix(usize),
}

pub(crate) enum JobResult {
    Grid {
        wf_gen: u64,
        cache_key: String,
        grid: ScalarGrid,
        add_surface: bool,
    },
    EspVertices {
        wf_gen: u64,
        surface_id: usize,
        values: Vec<Vec<f32>>,
        grid_opt: Option<ScalarGrid>,
    },
    Cancelled,
}

pub(crate) struct ActiveJob {
    pub(crate) wf_gen: u64,
    pub(crate) label: String,
    pub(crate) ctrl: EvalControl,
    pub(crate) rx: Receiver<JobResult>,
}

impl ActiveJob {
    pub(crate) fn progress_frac(&self) -> f32 {
        (self.ctrl.progress.load(Ordering::Relaxed) as f32 / 1000.0).clamp(0.0, 1.0)
    }

    pub(crate) fn cancel(&self) {
        self.ctrl.cancel.store(true, Ordering::Relaxed);
    }
}

pub(crate) struct FieldState {
    pub(crate) wavefunction: Option<Arc<Wavefunction>>,
    /// Monotonic generation ID distinguishing successive wavefunctions attached to a scene.
    pub(crate) wf_gen: u64,
    pub(crate) grids: Vec<ScalarGrid>,
    pub(crate) surfaces: Vec<Surface>,
    pub(crate) selected_field: Option<usize>,
    pub(crate) selected_surface: Option<usize>,
    pub(crate) next_surface_id: usize,
    pub(crate) diff_a: Option<usize>,
    pub(crate) diff_b: Option<usize>,
    pub(crate) diff_scale_a: f32,
    pub(crate) diff_scale_b: f32,
    pub(crate) dens_diff_a: usize,
    pub(crate) dens_diff_b: usize,
    pub(crate) grid_quality: GridQuality,
    /// When true, switching between orbitals or fields preserves the active isovalue for visual comparison.
    pub(crate) iso_locked: bool,
    /// Reference `max_abs` captured when `iso_locked` was enabled so the iso slider bar stays fixed across fields.
    pub(crate) iso_lock_max_abs: Option<f32>,
    /// LRU cache of computed grids keyed by `(wf_gen, descriptor:quality)` capped at 256 MB.
    grid_cache: Vec<((u64, String), ScalarGrid)>,
    pub(crate) active_job: Option<ActiveJob>,
    pub(crate) surface_rev: u64,
    #[cfg(feature = "gpu")]
    pub(crate) gpu_compute: Option<(wgpu::Device, wgpu::Queue)>,
}

impl Default for FieldState {
    fn default() -> Self {
        Self {
            wavefunction: None,
            wf_gen: 1,
            grids: Vec::new(),
            surfaces: Vec::new(),
            selected_field: None,
            selected_surface: None,
            next_surface_id: 1,
            diff_a: None,
            diff_b: None,
            diff_scale_a: 1.0,
            diff_scale_b: -1.0,
            dens_diff_a: 0,
            dens_diff_b: 1,
            grid_quality: GridQuality::Medium,
            iso_locked: false,
            iso_lock_max_abs: None,
            grid_cache: Vec::new(),
            active_job: None,
            surface_rev: 1,
            #[cfg(feature = "gpu")]
            gpu_compute: None,
        }
    }
}

impl FieldState {
    pub(crate) fn bump_surface_rev(&mut self) {
        self.surface_rev = self.surface_rev.wrapping_add(1).max(1);
    }

    pub(crate) fn clear(&mut self) {
        if let Some(job) = self.active_job.take() {
            job.cancel();
        }
        self.wavefunction = None;
        self.wf_gen = self.wf_gen.wrapping_add(1).max(1);
        self.grids.clear();
        self.surfaces.clear();
        self.grid_cache.clear();
        self.selected_field = None;
        self.selected_surface = None;
        self.diff_a = None;
        self.diff_b = None;
        self.diff_scale_a = 1.0;
        self.diff_scale_b = -1.0;
        self.dens_diff_a = 0;
        self.dens_diff_b = 1;
        self.iso_locked = false;
        self.iso_lock_max_abs = None;
        self.bump_surface_rev();
    }

    /// Install a new active wavefunction, retiring any pending jobs, cached grids, computed
    /// grids/surfaces, and computed vertex ESP mappings from previous wavefunction generations
    /// while preserving externally loaded scalar grids (`wf_gen == None`).
    pub(crate) fn set_wavefunction(&mut self, wf: Wavefunction) {
        self.cancel_job();
        self.wf_gen = self.wf_gen.wrapping_add(1).max(1);
        let new_gen = self.wf_gen;
        self.grid_cache.clear();

        for idx in (0..self.grids.len()).rev() {
            if self.grids[idx].wf_gen.is_some_and(|g_gen| g_gen != new_gen) {
                let _ = self.remove_field(idx);
            }
        }
        for surf in &mut self.surfaces {
            if surf.mapped_computed_esp {
                surf.mapped_computed_esp = false;
                for m in &mut surf.meshes {
                    m.val.clear();
                }
            }
        }

        self.dens_diff_a = 0;
        self.dens_diff_b = if wf.densities.len() >= 2 { 1 } else { 0 };
        self.wavefunction = Some(Arc::new(wf));
        self.bump_surface_rev();
    }

    /// True if `grid` is either an external volumetric grid (`wf_gen == None`) or was produced by
    /// the currently active wavefunction generation.
    pub(crate) fn is_grid_current(&self, grid: &ScalarGrid) -> bool {
        grid.wf_gen
            .is_none_or(|g_gen| self.wavefunction.is_some() && g_gen == self.wf_gen)
    }

    pub(crate) fn has_any(&self) -> bool {
        !self.grids.is_empty() || self.wavefunction.is_some()
    }

    pub(crate) fn active_surface(&self) -> Option<&Surface> {
        self.selected_surface.and_then(|i| self.surfaces.get(i))
    }

    pub(crate) fn cancel_job(&mut self) {
        if let Some(job) = self.active_job.take() {
            job.cancel();
        }
    }

    /// Add grids to the field list and return the index range added.
    pub(crate) fn add_grids(&mut self, mut new_grids: Vec<ScalarGrid>) -> std::ops::Range<usize> {
        let start = self.grids.len();
        self.grids.append(&mut new_grids);
        let end = self.grids.len();
        if self.selected_field.is_none() && start < end {
            self.selected_field = Some(start);
        }
        if self.diff_a.is_none() && start < end {
            self.diff_a = Some(start);
        }
        if self.diff_b.is_none() && end >= 2 {
            self.diff_b = Some(1.min(end - 1));
        }
        start..end
    }

    fn cache_get(&mut self, wf_gen: u64, key: &str) -> Option<ScalarGrid> {
        let pos = self
            .grid_cache
            .iter()
            .position(|((g, k), _)| *g == wf_gen && k == key)?;
        let entry = self.grid_cache.remove(pos);
        let grid = entry.1.clone();
        self.grid_cache.push(entry);
        Some(grid)
    }

    fn cache_put(&mut self, wf_gen: u64, key: String, grid: ScalarGrid) {
        if let Some(pos) = self
            .grid_cache
            .iter()
            .position(|((g, k), _)| *g == wf_gen && k == &key)
        {
            self.grid_cache.remove(pos);
        }
        self.grid_cache.push(((wf_gen, key), grid));
        let mut total_bytes: usize = self
            .grid_cache
            .iter()
            .map(|(_, g)| g.data.len() * std::mem::size_of::<f32>())
            .sum();
        while total_bytes > MAX_CACHE_BYTES && self.grid_cache.len() > 1 {
            let (_, evicted) = self.grid_cache.remove(0);
            total_bytes = total_bytes.saturating_sub(evicted.data.len() * std::mem::size_of::<f32>());
        }
    }

    /// Install a computed or cached grid into `self.grids` (reusing an existing slot with the same
    /// wavefunction generation, label, and dimensions if present) and show or add a surface for it.
    pub(crate) fn install_computed_grid(
        &mut self,
        grid: ScalarGrid,
        add_surface: bool,
        mol_origin_ang: [f32; 3],
    ) -> usize {
        let fi = if let Some(pos) = self.grids.iter().position(|g| {
            g.wf_gen == grid.wf_gen && g.label == grid.label && g.dims == grid.dims
        }) {
            self.grids[pos] = grid;
            pos
        } else {
            self.grids.push(grid);
            self.grids.len() - 1
        };
        if self.diff_a.is_none() {
            self.diff_a = Some(fi);
        } else if self.diff_b.is_none() && self.diff_a != Some(fi) {
            self.diff_b = Some(fi);
        }
        self.selected_field = Some(fi);
        if add_surface || self.surfaces.is_empty() {
            let _ = self.create_surface_for_field(fi, mol_origin_ang);
        } else if let Some(si) = self.selected_surface {
            self.switch_surface_to_field(si, fi, mol_origin_ang);
        }
        fi
    }

    /// Retarget an existing surface to `field_idx`, preserving its isovalue when `iso_locked` is on
    /// and otherwise adopting the field-aware suggested isovalue.
    pub(crate) fn switch_surface_to_field(
        &mut self,
        surf_idx: usize,
        field_idx: usize,
        mol_origin_ang: [f32; 3],
    ) {
        let Some(g) = self.grids.get(field_idx) else {
            return;
        };
        let def_app = Appearance::for_field(g.kind, g.min_val, g.max_val);
        let next_iso = if self.iso_locked {
            self.surfaces
                .get(surf_idx)
                .map_or_else(|| g.suggest_isovalue().iso, |s| s.iso)
        } else {
            g.suggest_isovalue().iso
        };
        if let Some(s) = self.surfaces.get_mut(surf_idx) {
            s.field_idx = field_idx;
            s.iso = next_iso;
            s.appearance.lobe_mode = def_app.lobe_mode;
            s.mapped_computed_esp = false;
            if s.mapped_field == Some(field_idx) {
                s.mapped_field = None;
            }
        }
        self.rebuild_surface(surf_idx, mol_origin_ang);
    }

    /// Enable or disable isovalue locking, capturing the active grid's scale so the slider stays fixed.
    pub(crate) fn set_iso_locked(&mut self, locked: bool) {
        self.iso_locked = locked;
        self.iso_lock_max_abs = if locked {
            self.active_surface()
                .and_then(|s| self.grids.get(s.field_idx))
                .map(|g| g.max_abs())
        } else {
            None
        };
    }

    /// Compute and apply the optimal suggested isovalue for the active surface, returning
    /// `(iso, explanation_note)` when a surface is selected and unlocked.
    pub(crate) fn suggest_active_iso(&mut self, mol_origin_ang: [f32; 3]) -> Option<(f32, String)> {
        if self.iso_locked {
            return None;
        }
        let si = self.selected_surface?;
        let fi = self.surfaces.get(si)?.field_idx;
        let sugg = self.grids.get(fi)?.suggest_isovalue();
        if let Some(s) = self.surfaces.get_mut(si) {
            s.iso = sugg.iso;
        }
        self.rebuild_surface(si, mol_origin_ang);
        Some((sugg.iso, sugg.note))
    }

    /// Launch (or fulfill from cache) an orbital evaluation job.
    pub(crate) fn request_orbital(
        &mut self,
        mo_idx: usize,
        add_surface: bool,
        mol_origin_ang: [f32; 3],
    ) -> bool {
        let Some(wf) = self.wavefunction.clone() else {
            return false;
        };
        let Some(mo) = wf.orbitals.get(mo_idx) else {
            return false;
        };
        let wf_gen = self.wf_gen;
        let quality = self.grid_quality;
        let spin_str = if wf.unrestricted {
            format!(" ({})", mo.spin.tag())
        } else {
            String::new()
        };
        let sym_str = if mo.sym.is_empty() {
            String::new()
        } else {
            format!(" {}", mo.sym)
        };
        let label = format!("MO {}{spin_str}{sym_str}", mo.index_1based);
        let cache_key = format!("mo:{mo_idx}:{}", quality.label());
        if let Some(cached) = self.cache_get(wf_gen, &cache_key) {
            self.install_computed_grid(cached, add_surface, mol_origin_ang);
            return true;
        }
        self.cancel_job();
        let ctrl = EvalControl::default();
        let ctrl_bg = ctrl.clone();
        let (tx, rx) = mpsc::channel();
        let job_label = format!("Computing {label} ({})...", quality.label());
        let spec = auto_orbital_grid_spec(&wf, mo_idx, quality);
        #[cfg(feature = "gpu")]
        let gpu_dev = self.gpu_compute.clone();
        std::thread::spawn(move || {
            #[cfg(feature = "gpu")]
            let grid_opt = if let Some((ref dev, ref q)) = gpu_dev {
                match crate::gpu::compute::orbitals::eval_orbital_on_grid_gpu(
                    dev,
                    q,
                    &wf,
                    mo_idx,
                    spec,
                    label.clone(),
                    Some(&ctrl_bg),
                ) {
                    Ok(opt) => opt,
                    Err(err) => {
                        crate::platform::log_error(&format!("GPU orbital compute fallback to CPU: {err}"));
                        eval_orbital_on_grid(&wf, mo_idx, spec, label, Some(&ctrl_bg))
                    }
                }
            } else {
                eval_orbital_on_grid(&wf, mo_idx, spec, label, Some(&ctrl_bg))
            };
            #[cfg(not(feature = "gpu"))]
            let grid_opt = eval_orbital_on_grid(&wf, mo_idx, spec, label, Some(&ctrl_bg));
            let res = match grid_opt {
                Some(grid) => JobResult::Grid {
                    wf_gen,
                    cache_key,
                    grid: grid.with_wf_gen(Some(wf_gen)),
                    add_surface,
                },
                None => JobResult::Cancelled,
            };
            let _ = tx.send(res);
        });
        self.active_job = Some(ActiveJob {
            wf_gen,
            label: job_label,
            ctrl,
            rx,
        });
        true
    }

    /// Whether analytic electrostatic potential (ESP) can be computed from the loaded wavefunction.
    pub(crate) fn can_compute_wavefunction_esp(&self) -> bool {
        self.wavefunction
            .as_ref()
            .is_some_and(|wf| wf.has_total_electron_density())
    }

    /// List available density computations for the loaded wavefunction.
    pub(crate) fn density_options(&self) -> Vec<(DensityOption, String)> {
        use crate::chem::basis::OrbitalOccupationKind;
        let Some(wf) = &self.wavefunction else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (i, dm) in wf.densities.iter().enumerate() {
            out.push((DensityOption::Matrix(i), dm.label.clone()));
        }
        if wf.occ_kind == OrbitalOccupationKind::TotalElectron
            && !wf.densities.iter().any(|d| !d.is_spin)
        {
            out.push((DensityOption::TotalOrbital, "Total Electron Density".into()));
        }
        if wf.has_spin_density() && !wf.densities.iter().any(|d| d.is_spin) {
            let lbl = if wf.occ_kind == OrbitalOccupationKind::SpinDensity {
                "Spin Density"
            } else {
                "Spin Density (a - b)"
            };
            out.push((DensityOption::SpinOrbital, lbl.into()));
        }
        out
    }

    /// Launch (or fulfill from cache) a wavefunction density computation.
    pub(crate) fn request_density(
        &mut self,
        opt: DensityOption,
        add_surface: bool,
        mol_origin_ang: [f32; 3],
    ) -> bool {
        let Some(wf) = self.wavefunction.clone() else {
            return false;
        };
        if matches!(opt, DensityOption::TotalOrbital)
            && wf.occ_kind != crate::chem::basis::OrbitalOccupationKind::TotalElectron
        {
            return false;
        }
        let wf_gen = self.wf_gen;
        let quality = self.grid_quality;
        let (cache_key, label) = match opt {
            DensityOption::TotalOrbital => (
                format!("dens:total_orb:{}", quality.label()),
                "Total Electron Density".to_string(),
            ),
            DensityOption::SpinOrbital => (
                format!("dens:spin_orb:{}", quality.label()),
                "Spin Density".to_string(),
            ),
            DensityOption::Matrix(i) => {
                let Some(dm) = wf.densities.get(i) else {
                    return false;
                };
                (
                    format!("dens:mat:{i}:{}", quality.label()),
                    dm.label.clone(),
                )
            }
        };
        if let Some(cached) = self.cache_get(wf_gen, &cache_key) {
            self.install_computed_grid(cached, add_surface, mol_origin_ang);
            return true;
        }
        self.cancel_job();
        let ctrl = EvalControl::default();
        let ctrl_bg = ctrl.clone();
        let (tx, rx) = mpsc::channel();
        let job_label = format!("Computing {label} ({})...", quality.label());
        let spec = auto_grid_spec(&wf.coords_bohr, quality);
        #[cfg(feature = "gpu")]
        let gpu_dev = self.gpu_compute.clone();
        std::thread::spawn(move || {
            let eval_cpu = |lbl: String| match opt {
                DensityOption::TotalOrbital => {
                    eval_density_from_orbitals_on_grid(&wf, false, spec, lbl, Some(&ctrl_bg))
                }
                DensityOption::SpinOrbital => {
                    eval_density_from_orbitals_on_grid(&wf, true, spec, lbl, Some(&ctrl_bg))
                }
                DensityOption::Matrix(i) => wf.densities.get(i).and_then(|dm| {
                    let kind = if dm.is_spin { FieldKind::SpinDensity } else { FieldKind::Density };
                    eval_density_matrix_on_grid(&wf, &dm.lower_tri, kind, spec, lbl, Some(&ctrl_bg))
                }),
            };
            #[cfg(feature = "gpu")]
            let grid_opt = if let Some((ref dev, ref q)) = gpu_dev {
                let gpu_res = match opt {
                    DensityOption::TotalOrbital => {
                        crate::gpu::compute::density::eval_density_from_orbitals_gpu(
                            dev, q, &wf, false, spec, label.clone(), Some(&ctrl_bg),
                        )
                    }
                    DensityOption::SpinOrbital => {
                        crate::gpu::compute::density::eval_density_from_orbitals_gpu(
                            dev, q, &wf, true, spec, label.clone(), Some(&ctrl_bg),
                        )
                    }
                    DensityOption::Matrix(i) => match wf.densities.get(i) {
                        Some(dm) => {
                            let kind = if dm.is_spin { FieldKind::SpinDensity } else { FieldKind::Density };
                            crate::gpu::compute::density::eval_density_matrix_gpu(
                                dev, q, &wf, &dm.lower_tri, kind, spec, label.clone(), Some(&ctrl_bg),
                            )
                        }
                        None => Ok(None),
                    },
                };
                match gpu_res {
                    Ok(opt_g) => opt_g,
                    Err(err) => {
                        crate::platform::log_error(&format!("GPU density compute fallback to CPU: {err}"));
                        eval_cpu(label)
                    }
                }
            } else {
                eval_cpu(label)
            };
            #[cfg(not(feature = "gpu"))]
            let grid_opt = eval_cpu(label);
            let res = match grid_opt {
                Some(grid) => JobResult::Grid {
                    wf_gen,
                    cache_key,
                    grid: grid.with_wf_gen(Some(wf_gen)),
                    add_surface,
                },
                None => JobResult::Cancelled,
            };
            let _ = tx.send(res);
        });
        self.active_job = Some(ActiveJob {
            wf_gen,
            label: job_label,
            ctrl,
            rx,
        });
        true
    }

    /// Launch a density-matrix difference job (`densities[a] - densities[b]`, e.g. CI - SCF).
    pub(crate) fn request_density_matrix_diff(
        &mut self,
        a: usize,
        b: usize,
        mol_origin_ang: [f32; 3],
    ) -> bool {
        let Some(wf) = self.wavefunction.clone() else {
            return false;
        };
        let (Some(da), Some(db)) = (wf.densities.get(a), wf.densities.get(b)) else {
            return false;
        };
        if da.lower_tri.len() != db.lower_tri.len() {
            return false;
        }
        let wf_gen = self.wf_gen;
        let quality = self.grid_quality;
        let label = format!("{} - {}", short_name(&da.label), short_name(&db.label));
        let cache_key = format!("dens:diff:{a}:{b}:{}", quality.label());
        if let Some(cached) = self.cache_get(wf_gen, &cache_key) {
            self.install_computed_grid(cached, true, mol_origin_ang);
            return true;
        }
        let diff_tri: Vec<f64> = da
            .lower_tri
            .iter()
            .zip(&db.lower_tri)
            .map(|(va, vb)| va - vb)
            .collect();
        self.cancel_job();
        let ctrl = EvalControl::default();
        let ctrl_bg = ctrl.clone();
        let (tx, rx) = mpsc::channel();
        let job_label = format!("Computing {label} ({})...", quality.label());
        let spec = auto_grid_spec(&wf.coords_bohr, quality);
        #[cfg(feature = "gpu")]
        let gpu_dev = self.gpu_compute.clone();
        std::thread::spawn(move || {
            #[cfg(feature = "gpu")]
            let grid_opt = if let Some((ref dev, ref q)) = gpu_dev {
                match crate::gpu::compute::density::eval_density_matrix_gpu(
                    dev,
                    q,
                    &wf,
                    &diff_tri,
                    FieldKind::DensityDiff,
                    spec,
                    label.clone(),
                    Some(&ctrl_bg),
                ) {
                    Ok(opt) => opt,
                    Err(err) => {
                        crate::platform::log_error(&format!("GPU density-diff fallback to CPU: {err}"));
                        eval_density_matrix_on_grid(&wf, &diff_tri, FieldKind::DensityDiff, spec, label, Some(&ctrl_bg))
                    }
                }
            } else {
                eval_density_matrix_on_grid(&wf, &diff_tri, FieldKind::DensityDiff, spec, label, Some(&ctrl_bg))
            };
            #[cfg(not(feature = "gpu"))]
            let grid_opt = eval_density_matrix_on_grid(
                &wf,
                &diff_tri,
                FieldKind::DensityDiff,
                spec,
                label,
                Some(&ctrl_bg),
            );
            let res = match grid_opt {
                Some(grid) => JobResult::Grid {
                    wf_gen,
                    cache_key,
                    grid: grid.with_wf_gen(Some(wf_gen)),
                    add_surface: true,
                },
                None => JobResult::Cancelled,
            };
            let _ = tx.send(res);
        });
        self.active_job = Some(ActiveJob {
            wf_gen,
            label: job_label,
            ctrl,
            rx,
        });
        true
    }

    /// Compute electrostatic potential directly from the wavefunction at the active surface's
    /// vertices (fast), or optionally also on a full grid for Cube export.
    pub(crate) fn request_computed_esp(
        &mut self,
        surf_idx: usize,
        also_grid: bool,
        mol_origin_ang: [f32; 3],
    ) -> bool {
        let Some(wf) = self.wavefunction.clone() else {
            return false;
        };
        if !wf.has_total_electron_density() {
            return false;
        }
        let Some(surf) = self.surfaces.get(surf_idx) else {
            return false;
        };
        let wf_gen = self.wf_gen;
        let surface_id = surf.id;
        let ox = mol_origin_ang[0] as f64;
        let oy = mol_origin_ang[1] as f64;
        let oz = mol_origin_ang[2] as f64;
        let mesh_pts: Vec<Vec<[f64; 3]>> = surf
            .meshes
            .iter()
            .map(|m| {
                m.pos
                    .iter()
                    .map(|p| {
                        [
                            (p[0] as f64 + ox) * ANG_TO_BOHR,
                            (p[1] as f64 + oy) * ANG_TO_BOHR,
                            (p[2] as f64 + oz) * ANG_TO_BOHR,
                        ]
                    })
                    .collect()
            })
            .collect();

        let quality = self.grid_quality;
        self.cancel_job();
        let ctrl = EvalControl::default();
        let ctrl_bg = ctrl.clone();
        let (tx, rx) = mpsc::channel();
        let job_label = if also_grid {
            format!("Computing ESP on surface + {} grid...", quality.label())
        } else {
            "Computing ESP on surface vertices...".to_string()
        };
        #[cfg(feature = "gpu")]
        let gpu_dev = self.gpu_compute.clone();
        std::thread::spawn(move || {
            let Some(dm) = wf.total_density_lower_tri() else {
                let _ = tx.send(JobResult::Cancelled);
                return;
            };
            let eval = EspEvaluator::new(&wf, &dm);
            let mut all_vals = Vec::with_capacity(mesh_pts.len());
            for pts in &mesh_pts {
                #[cfg(feature = "gpu")]
                let vals_opt = if let Some((ref dev, ref q)) = gpu_dev {
                    match crate::gpu::compute::esp::eval_esp_points_gpu(dev, q, &eval, pts, Some(&ctrl_bg)) {
                        Ok(opt) => opt,
                        Err(err) => {
                            crate::platform::log_error(&format!("GPU ESP compute fallback to CPU: {err}"));
                            eval.eval_points(pts, Some(&ctrl_bg))
                        }
                    }
                } else {
                    eval.eval_points(pts, Some(&ctrl_bg))
                };
                #[cfg(not(feature = "gpu"))]
                let vals_opt = eval.eval_points(pts, Some(&ctrl_bg));
                let Some(vals) = vals_opt else {
                    let _ = tx.send(JobResult::Cancelled);
                    return;
                };
                all_vals.push(vals);
            }
            let grid_opt = if also_grid {
                let spec = auto_grid_spec(&wf.coords_bohr, quality);
                match eval.eval_on_grid(spec, "Computed ESP".into(), Some(&ctrl_bg)) {
                    Some(g) => Some(g.with_wf_gen(Some(wf_gen))),
                    None => {
                        let _ = tx.send(JobResult::Cancelled);
                        return;
                    }
                }
            } else {
                None
            };
            let _ = tx.send(JobResult::EspVertices {
                wf_gen,
                surface_id,
                values: all_vals,
                grid_opt,
            });
        });
        self.active_job = Some(ActiveJob {
            wf_gen,
            label: job_label,
            ctrl,
            rx,
        });
        true
    }

    /// Poll the active background job; returns `Some(status_message)` when finished.
    pub(crate) fn poll_job(&mut self, mol_origin_ang: [f32; 3]) -> Option<String> {
        let (job_wf_gen, res) = {
            let job = self.active_job.as_ref()?;
            match job.rx.try_recv() {
                Ok(r) => (job.wf_gen, r),
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(mpsc::TryRecvError::Disconnected) => (job.wf_gen, JobResult::Cancelled),
            }
        };
        self.active_job = None;
        if job_wf_gen != self.wf_gen {
            return Some("Surface computation cancelled".to_string());
        }
        match res {
            JobResult::Grid {
                wf_gen,
                cache_key,
                grid,
                add_surface,
            } => {
                if self.wavefunction.is_none() || wf_gen != self.wf_gen {
                    return Some("Surface computation cancelled".to_string());
                }
                let grid = grid.with_wf_gen(Some(wf_gen));
                let lbl = grid.label.clone();
                self.cache_put(wf_gen, cache_key, grid.clone());
                self.install_computed_grid(grid, add_surface, mol_origin_ang);
                Some(format!("Computed {lbl}"))
            }
            JobResult::EspVertices {
                wf_gen,
                surface_id,
                values,
                grid_opt,
            } => {
                if self.wavefunction.is_none() || wf_gen != self.wf_gen {
                    return Some("Surface computation cancelled".to_string());
                }
                let mut added_grid_idx = None;
                if let Some(g) = grid_opt {
                    let range = self.add_grids(vec![g.with_wf_gen(Some(wf_gen))]);
                    added_grid_idx = Some(range.start);
                }
                if let Some(surf) = self.surfaces.iter_mut().find(|s| s.id == surface_id) {
                    if surf.meshes.len() == values.len() {
                        for (m, vals) in surf.meshes.iter_mut().zip(values) {
                            if m.pos.len() == vals.len() {
                                m.val = vals;
                            }
                        }
                        surf.mapped_field = added_grid_idx;
                        surf.mapped_computed_esp = added_grid_idx.is_none();
                        surf.appearance.colormap = ColormapKind::RedWhiteBlue;
                        surf.appearance.colormap_reverse = false;
                        surf.appearance.map_auto = true;
                        if let Some((mn, mx)) =
                            compute_auto_map_range(&surf.meshes, FieldKind::Potential, false)
                        {
                            surf.appearance.map_min = mn;
                            surf.appearance.map_max = mx;
                        }
                    }
                }
                self.bump_surface_rev();
                Some("Mapped computed ESP onto surface".to_string())
            }
            JobResult::Cancelled => Some("Surface computation cancelled".to_string()),
        }
    }

    /// Create and extract a new surface for `field_idx`. Returns index in `self.surfaces`.
    pub(crate) fn create_surface_for_field(
        &mut self,
        field_idx: usize,
        mol_origin_ang: [f32; 3],
    ) -> Option<usize> {
        let locked_iso = if self.iso_locked {
            self.active_surface().map(|s| s.iso)
        } else {
            None
        };
        let grid = self.grids.get(field_idx)?;
        let iso = locked_iso.unwrap_or_else(|| grid.suggest_isovalue().iso);
        let appearance = Appearance::for_field(grid.kind, grid.min_val, grid.max_val);
        let meshes = extract_surface_meshes(grid, iso, appearance.lobe_mode, mol_origin_ang);
        let id = self.next_surface_id;
        self.next_surface_id += 1;
        let surf = Surface {
            id,
            field_idx,
            iso,
            meshes,
            mapped_field: None,
            mapped_computed_esp: false,
            appearance,
            visible: true,
        };
        self.surfaces.push(surf);
        let idx = self.surfaces.len() - 1;
        self.selected_surface = Some(idx);
        self.selected_field = Some(field_idx);
        Some(idx)
    }

    /// Re-extract meshes for `surf_idx` and re-sample any mapped field.
    pub(crate) fn rebuild_surface(&mut self, surf_idx: usize, mol_origin_ang: [f32; 3]) {
        let Some(surf) = self.surfaces.get(surf_idx) else {
            return;
        };
        let field_idx = surf.field_idx;
        let iso = surf.iso;
        let lobe_mode = surf.appearance.lobe_mode;
        let mapped_field = surf.mapped_field;
        let map_auto = surf.appearance.map_auto;
        let Some(grid) = self.grids.get(field_idx) else {
            return;
        };
        let mut meshes = extract_surface_meshes(grid, iso, lobe_mode, mol_origin_ang);
        let mut auto_range = None;
        if let Some(m_idx) = mapped_field {
            if let Some(m_grid) = self.grids.get(m_idx) {
                sample_mapped_field(&mut meshes, m_grid, mol_origin_ang);
                if map_auto {
                    auto_range = compute_auto_map_range(&meshes, m_grid.kind, m_grid.native_ev);
                }
            }
        }
        if let Some(surf) = self.surfaces.get_mut(surf_idx) {
            surf.meshes = meshes;
            surf.mapped_computed_esp = false;
            if let Some((mn, mx)) = auto_range {
                surf.appearance.map_min = mn;
                surf.appearance.map_max = mx;
            }
        }
        self.bump_surface_rev();
    }

    /// Apply or clear a mapped scalar field on an existing surface without re-extracting geometry.
    pub(crate) fn set_surface_mapping(
        &mut self,
        surf_idx: usize,
        mapped: Option<usize>,
        mol_origin_ang: [f32; 3],
    ) {
        let Some(surf) = self.surfaces.get_mut(surf_idx) else {
            return;
        };
        surf.mapped_field = mapped;
        surf.mapped_computed_esp = false;
        match mapped {
            None => {
                for m in &mut surf.meshes {
                    m.val.clear();
                }
            }
            Some(m_idx) => {
                if let Some(m_grid) = self.grids.get(m_idx) {
                    sample_mapped_field(&mut surf.meshes, m_grid, mol_origin_ang);
                    surf.appearance.map_auto = true;
                    if m_grid.native_ev {
                        surf.appearance.map_units = crate::surface::DisplayUnits::Ev;
                    }
                    if let Some((mn, mx)) =
                        compute_auto_map_range(&surf.meshes, m_grid.kind, m_grid.native_ev)
                    {
                        surf.appearance.map_min = mn;
                        surf.appearance.map_max = mx;
                    }
                }
            }
        }
    }

    /// Recompute automatic symmetric/asymmetric color scale range for the currently mapped surface.
    pub(crate) fn auto_range_surface(&mut self, surf_idx: usize) {
        let Some(surf) = self.surfaces.get(surf_idx) else {
            return;
        };
        if !surf.is_mapped() {
            return;
        }
        let (kind, native_ev) = if surf.mapped_computed_esp {
            (FieldKind::Potential, false)
        } else {
            surf.mapped_field
                .and_then(|m| self.grids.get(m))
                .map_or((FieldKind::Other, false), |g| (g.kind, g.native_ev))
        };
        if let Some((mn, mx)) = compute_auto_map_range(&surf.meshes, kind, native_ev) {
            if let Some(s) = self.surfaces.get_mut(surf_idx) {
                s.appearance.map_min = mn;
                s.appearance.map_max = mx;
                s.appearance.map_auto = true;
            }
        }
    }

    /// Build a new combined field `scale_a * grids[a] + scale_b * grids[b]` and select it.
    pub(crate) fn build_difference_field(
        &mut self,
        a_idx: usize,
        b_idx: usize,
        scale_a: f32,
        scale_b: f32,
        mol_origin_ang: [f32; 3],
    ) -> Option<usize> {
        let ga = self.grids.get(a_idx)?;
        let gb = self.grids.get(b_idx)?;
        if !self.is_grid_current(ga) || !self.is_grid_current(gb) {
            return None;
        }
        let kind = if (scale_b + 1.0).abs() < 1e-4 && (scale_a - 1.0).abs() < 1e-4 {
            FieldKind::DensityDiff
        } else {
            ga.kind
        };
        let label = if (scale_a - 1.0).abs() < 1e-4 && (scale_b + 1.0).abs() < 1e-4 {
            format!("{} - {}", short_name(&ga.label), short_name(&gb.label))
        } else {
            format!(
                "{scale_a:.2}*{} + {scale_b:.2}*{}",
                short_name(&ga.label),
                short_name(&gb.label)
            )
        };
        let combined = ga.combine(gb, scale_a, scale_b, label, kind)?;
        self.grids.push(combined);
        let new_idx = self.grids.len() - 1;
        let _ = self.create_surface_for_field(new_idx, mol_origin_ang);
        Some(new_idx)
    }

    /// Remove a surface by index and update `selected_surface`.
    pub(crate) fn remove_surface(&mut self, idx: usize) {
        if idx >= self.surfaces.len() {
            return;
        }
        self.surfaces.remove(idx);
        if self.surfaces.is_empty() {
            self.selected_surface = None;
            self.set_iso_locked(false);
        } else if let Some(sel) = self.selected_surface {
            if sel >= self.surfaces.len() {
                self.selected_surface = Some(self.surfaces.len() - 1);
            } else if sel > idx {
                self.selected_surface = Some(sel - 1);
            }
        }
        self.bump_surface_rev();
    }

    /// Remove a loaded/computed field at `idx`, delete surfaces extracted from it, clear scalar
    /// mappings that referenced it, and remap all remaining field/surface/arithmetic indices.
    pub(crate) fn remove_field(&mut self, idx: usize) -> Option<String> {
        if idx >= self.grids.len() {
            return None;
        }
        let removed = self.grids.remove(idx);
        let new_len = self.grids.len();

        // Preserve selected surface identity across removals/remaps
        let prev_sel_id = self.active_surface().map(|s| s.id);
        self.surfaces.retain(|s| s.field_idx != idx);
        for s in &mut self.surfaces {
            if s.field_idx > idx {
                s.field_idx -= 1;
            }
            if let Some(m) = s.mapped_field {
                if m == idx {
                    s.mapped_field = None;
                    for mesh in &mut s.meshes {
                        mesh.val.clear();
                    }
                } else if m > idx {
                    s.mapped_field = Some(m - 1);
                }
            }
        }
        if self.surfaces.is_empty() {
            self.selected_surface = None;
            self.set_iso_locked(false);
        } else {
            self.selected_surface = prev_sel_id
                .and_then(|id| self.surfaces.iter().position(|s| s.id == id))
                .or_else(|| Some(self.surfaces.len() - 1));
        }

        let remap = |opt: &mut Option<usize>| {
            if new_len == 0 {
                *opt = None;
            } else if let Some(k) = *opt {
                if k == idx {
                    *opt = Some(idx.min(new_len - 1));
                } else if k > idx {
                    *opt = Some(k - 1);
                }
            }
        };
        remap(&mut self.selected_field);
        remap(&mut self.diff_a);
        remap(&mut self.diff_b);
        if new_len < 2 {
            self.diff_b = None;
        } else if self.diff_b.is_none() || self.diff_b == self.diff_a {
            self.diff_b = Some(if self.diff_a == Some(0) { 1 } else { 0 });
        }

        self.bump_surface_rev();
        Some(removed.label)
    }

    /// Ensure at least one surface exists if grids are loaded.
    pub(crate) fn ensure_default_surface(&mut self, mol_origin_ang: [f32; 3]) {
        if self.surfaces.is_empty() && !self.grids.is_empty() {
            let pick = self.selected_field.unwrap_or(0).min(self.grids.len() - 1);
            let _ = self.create_surface_for_field(pick, mol_origin_ang);
        }
    }

    /// Cycle lobe mode on selected surface and rebuild if changed.
    pub(crate) fn set_lobe_mode(
        &mut self,
        surf_idx: usize,
        mode: LobeMode,
        mol_origin_ang: [f32; 3],
    ) {
        if let Some(s) = self.surfaces.get_mut(surf_idx) {
            if s.appearance.lobe_mode == mode {
                return;
            }
            s.appearance.lobe_mode = mode;
        }
        self.rebuild_surface(surf_idx, mol_origin_ang);
    }

    /// Filtered MO indices matching a spin filter (`None` = all, `Some(Alpha/Beta)`).
    pub(crate) fn filtered_mo_indices(&self, spin_filter: Option<Spin>) -> Vec<usize> {
        let Some(wf) = &self.wavefunction else {
            return Vec::new();
        };
        wf.orbitals
            .iter()
            .enumerate()
            .filter(|(_, o)| spin_filter.is_none_or(|sp| o.spin == sp))
            .map(|(i, _)| i)
            .collect()
    }
}

/// Check if an incoming uncentered structure matches the currently loaded centered molecule
/// (same atom count, matching element symbols, and Cartesian positions within 2e-3 Å).
pub(crate) fn molecules_match(cur_atoms: &[Atom], cur_origin: [f32; 3], new_atoms: &[Atom]) -> bool {
    if cur_atoms.is_empty() || cur_atoms.len() != new_atoms.len() {
        return false;
    }
    const TOL: f32 = 2e-3;
    for (a, b) in cur_atoms.iter().zip(new_atoms.iter()) {
        if !a.s.eq_ignore_ascii_case(&b.s) {
            return false;
        }
        for c in 0..3 {
            let world_a = a.p[c] + cur_origin[c];
            if (world_a - b.p[c]).abs() > TOL {
                return false;
            }
        }
    }
    true
}

fn short_name(s: &str) -> String {
    s.chars().take(18).collect()
}

/// Compute a visually well-contrasted scalar mapping range using the 5th and 95th percentiles so
/// nuclear cusps do not compress the color gradient.
///
/// For molecular ESP (`FieldKind::Potential` with `!native_ev`) and signed fields, returns symmetric
/// `±max(|p5|, |p95|)` so the neutral midpoint represents zero. For periodic local potentials
/// (`native_ev`, e.g. eV with an arbitrary vacuum reference), preserves asymmetric `(p5, p95)`.
fn compute_auto_map_range(
    meshes: &[crate::surface::SurfaceMesh],
    kind: FieldKind,
    native_ev: bool,
) -> Option<(f32, f32)> {
    let mut vals: Vec<f32> = Vec::new();
    for m in meshes {
        for &v in &m.val {
            if v.is_finite() {
                vals.push(v);
            }
        }
    }
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    let p05 = vals[((n as f64 * 0.05) as usize).min(n - 1)];
    let p95 = vals[((n as f64 * 0.95) as usize).min(n - 1)];
    let symmetric = !native_ev
        && (matches!(
            kind,
            FieldKind::Potential
                | FieldKind::SpinDensity
                | FieldKind::DensityDiff
                | FieldKind::Orbital
        ) || (p05 < 0.0 && p95 > 0.0));
    if symmetric {
        let m = p05.abs().max(p95.abs()).max(1e-4);
        Some((-m, m))
    } else if (p95 - p05).abs() < 1e-6 {
        Some((p05 - 1e-3, p95 + 1e-3))
    } else {
        Some((p05, p95))
    }
}
