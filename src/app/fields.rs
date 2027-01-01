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
use crate::surface::{Appearance, ColormapKind, LobeMode, Surface};
use super::surface_build::{
    compute_auto_map_range, SurfaceBuildRequest, SurfaceBuildResult, SurfaceBuilder,
};
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
#[cfg(feature = "gpu")]
use std::sync::Mutex;
use std::thread::JoinHandle;

#[cfg(test)]
pub(crate) static ESP_EVAL_BUILDS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static ACTIVE_POOLS: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
struct ActivePoolGuard {
    local: Arc<AtomicUsize>,
}

#[cfg(test)]
impl ActivePoolGuard {
    fn enter(local: Arc<AtomicUsize>, local_max: &AtomicUsize) -> Self {
        ACTIVE_POOLS.fetch_add(1, Ordering::SeqCst);
        let now = local.fetch_add(1, Ordering::SeqCst) + 1;
        local_max.fetch_max(now, Ordering::SeqCst);
        Self { local }
    }
}

#[cfg(test)]
impl Drop for ActivePoolGuard {
    fn drop(&mut self) {
        self.local.fetch_sub(1, Ordering::SeqCst);
        ACTIVE_POOLS.fetch_sub(1, Ordering::SeqCst);
    }
}

const MAX_CACHE_BYTES: usize = 256 * 1024 * 1024;
const PENDING_AUTO_ISO_PLACEHOLDER: f32 = 0.02;
#[cfg(feature = "gpu")]
const COMPUTE_WAIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);

/// Device-level GPU failure captured on a compute worker so `App` can recover or fall back.
#[cfg(feature = "gpu")]
pub(crate) struct ComputeFailure {
    pub(crate) device: Arc<crate::gpu::compute::device::ComputeDevice>,
    pub(crate) reason: String,
}

#[cfg(feature = "gpu")]
fn record_if_device_failed(
    dev: &Arc<crate::gpu::compute::device::ComputeDevice>,
    failure_slot: &Arc<Mutex<Option<ComputeFailure>>>,
    fallback_reason: Option<&str>,
) {
    if dev.has_failed() {
        let reason = dev
            .last_error
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .or_else(|| fallback_reason.map(str::to_string))
            .unwrap_or_else(|| "Compute GPU device error or lost".to_string());
        if let Ok(mut guard) = failure_slot.lock() {
            *guard = Some(ComputeFailure {
                device: Arc::clone(dev),
                reason,
            });
        }
    }
}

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
        surface_build_gen: u64,
        values: Vec<Vec<f32>>,
        grid_opt: Option<ScalarGrid>,
        built_eval: Option<(String, Arc<EspEvaluator>)>,
    },
    Cancelled,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct PendingAutoJob {
    pub(crate) surf_idx: usize,
    pub(crate) also_grid: bool,
    pub(crate) mol_origin_ang: [f32; 3],
}

struct PendingEspAfterBuild {
    surface_id: usize,
    also_grid: bool,
    auto: bool,
    mol_origin_ang: [f32; 3],
}

/// Ensures `UserEvent::ComputeDone` is sent after the result channel is written or closed.
struct ComputeDoneGuard(Option<super::events::Waker>);

impl Drop for ComputeDoneGuard {
    fn drop(&mut self) {
        if let Some(waker) = self.0.take() {
            waker.wake_compute_done();
        }
    }
}

pub(crate) struct ActiveJob {
    pub(crate) wf_gen: u64,
    pub(crate) label: String,
    pub(crate) ctrl: EvalControl,
    pub(crate) rx: Receiver<JobResult>,
    pub(crate) auto: bool,
    pub(crate) auto_surface_id: Option<usize>,
    /// Target surface for an in-flight vertex-only ESP job (`!also_grid`), regardless of `auto`.
    pub(crate) esp_surface_id: Option<usize>,
    pub(crate) handle: Option<JoinHandle<()>>,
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
    pub(crate) grids: Vec<Arc<ScalarGrid>>,
    pub(crate) surfaces: Vec<Surface>,
    pub(crate) selected_field: Option<usize>,
    pub(crate) selected_surface: Option<usize>,
    pub(crate) next_surface_id: usize,
    next_build_gen: u64,
    surface_builder: SurfaceBuilder,
    pending_auto_iso: std::collections::HashSet<usize>,
    pending_esp_after_build: Option<PendingEspAfterBuild>,
    pub(crate) pending_iso_rebuild: Option<usize>,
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
    grid_cache: Vec<((u64, String), Arc<ScalarGrid>)>,
    /// Cached analytic ESP evaluator keyed by `(wf_gen, density_source_key)`.
    pub(crate) esp_eval_cache: Option<(u64, String, Arc<EspEvaluator>)>,
    #[cfg(test)]
    pub(crate) esp_eval_builds: Arc<AtomicUsize>,
    pub(crate) active_job: Option<ActiveJob>,
    pub(crate) retiring: Vec<JoinHandle<()>>,
    pub(crate) background_job: Option<PendingAutoJob>,
    #[cfg(test)]
    pub(crate) active_pools: Arc<AtomicUsize>,
    #[cfg(test)]
    pub(crate) max_active_pools: Arc<AtomicUsize>,
    pub(crate) surface_rev: u64,
    pub(crate) compute: super::compute_slot::ComputeSlot,
    pub(crate) compute_pref: super::settings::ComputePreference,
    pub(crate) cpu_threads: u16,
    pub(crate) screening: crate::chem::screening::ScreeningAccuracy,
    #[cfg(feature = "gpu")]
    last_gpu_failure: Arc<Mutex<Option<ComputeFailure>>>,
    waker: Option<super::events::Waker>,
    surface_redraw_pending: bool,
}

impl Default for FieldState {
    fn default() -> Self {
        #[cfg(feature = "gpu")]
        let init_reason = "no wavefunction loaded";
        #[cfg(not(feature = "gpu"))]
        let init_reason = "built without GPU support";
        Self {
            wavefunction: None,
            wf_gen: 1,
            grids: Vec::new(),
            surfaces: Vec::new(),
            selected_field: None,
            selected_surface: None,
            next_surface_id: 1,
            next_build_gen: 1,
            surface_builder: SurfaceBuilder::new(),
            pending_auto_iso: std::collections::HashSet::new(),
            pending_esp_after_build: None,
            pending_iso_rebuild: None,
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
            esp_eval_cache: None,
            #[cfg(test)]
            esp_eval_builds: Arc::new(AtomicUsize::new(0)),
            active_job: None,
            retiring: Vec::new(),
            background_job: None,
            #[cfg(test)]
            active_pools: Arc::new(AtomicUsize::new(0)),
            #[cfg(test)]
            max_active_pools: Arc::new(AtomicUsize::new(0)),
            surface_rev: 1,
            compute: super::compute_slot::ComputeSlot::new_unavailable(init_reason),
            compute_pref: super::settings::ComputePreference::Auto,
            cpu_threads: 0,
            screening: crate::chem::screening::ScreeningAccuracy::Standard,
            #[cfg(feature = "gpu")]
            last_gpu_failure: Arc::new(Mutex::new(None)),
            waker: None,
            surface_redraw_pending: false,
        }
    }
}

impl FieldState {
    pub(crate) fn set_waker(&mut self, waker: Option<super::events::Waker>) {
        self.surface_builder.set_waker(waker.clone());
        self.waker = waker;
    }

    pub(crate) fn sync_compute_settings(
        &mut self,
        cpu_threads: u16,
        screening: crate::chem::screening::ScreeningAccuracy,
    ) {
        self.cpu_threads = cpu_threads;
        self.screening = screening;
    }

    pub(crate) fn make_eval_control(&self) -> EvalControl {
        EvalControl {
            threads: self.cpu_threads as usize,
            screening: self.screening,
            on_progress: self
                .waker
                .as_ref()
                .map(super::events::Waker::progress_callback),
            ..EvalControl::default()
        }
    }

    pub(crate) fn bump_surface_rev(&mut self) {
        self.surface_rev = self.surface_rev.wrapping_add(1).max(1);
    }

    pub(crate) fn clear(&mut self) {
        self.cancel_job();
        self.background_job = None;
        self.pending_esp_after_build = None;
        self.pending_iso_rebuild = None;
        self.surface_builder.clear();
        self.pending_auto_iso.clear();
        self.wavefunction = None;
        self.wf_gen = self.wf_gen.wrapping_add(1).max(1);
        self.grids.clear();
        self.surfaces.clear();
        self.grid_cache.clear();
        self.esp_eval_cache = None;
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
        self.background_job = None;
        self.pending_esp_after_build = None;
        self.pending_iso_rebuild = None;
        self.wf_gen = self.wf_gen.wrapping_add(1).max(1);
        let new_gen = self.wf_gen;
        self.grid_cache.clear();
        self.esp_eval_cache = None;

        for idx in (0..self.grids.len()).rev() {
            if self.grids[idx].wf_gen.is_some_and(|g_gen| g_gen != new_gen) {
                let _ = self.remove_field(idx);
            }
        }
        for surf in &mut self.surfaces {
            surf.esp_stale = false;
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
        if self
            .pending_esp_after_build
            .as_ref()
            .is_some_and(|p| !p.auto)
        {
            self.pending_esp_after_build = None;
        }
        self.cancel_active_job_only();
    }

    /// Cancel the active job due to an explicit user request, marking an unmapped surface stale
    /// if its ESP computation was cancelled and draining any unrelated queued background ESP job.
    pub(crate) fn cancel_user_job(&mut self) {
        let cancelled_esp_surf_id = self
            .active_job
            .as_ref()
            .and_then(|j| j.auto_surface_id.or(j.esp_surface_id));
        self.cancel_job();
        if let Some(surf_id) = cancelled_esp_surf_id
            && let Some(si) = self.surfaces.iter().position(|s| s.id == surf_id)
        {
            self.clear_pending_auto_for_surface(si);
            if self
                .pending_esp_after_build
                .as_ref()
                .is_some_and(|p| p.auto && p.surface_id == surf_id)
            {
                self.pending_esp_after_build = None;
            }
            self.mark_evicted_auto_esp_stale(si);
        }
        self.drain_background_job_if_idle();
    }

    /// Start the queued background auto-ESP job if no active job is running, or mark its surface
    /// stale when the compute device is no longer ready.
    pub(crate) fn drain_background_job_if_idle(&mut self) {
        if self.active_job.is_none()
            && self.wavefunction.is_some()
            && let Some(pending) = self.background_job.take()
        {
            if self.compute.is_ready() {
                let _ = self.request_computed_esp_inner(
                    pending.surf_idx,
                    pending.also_grid,
                    pending.mol_origin_ang,
                    true,
                );
            } else {
                self.mark_evicted_auto_esp_stale(pending.surf_idx);
            }
        }
    }

    fn mark_evicted_auto_esp_stale(&mut self, surf_idx: usize) {
        if self.can_compute_wavefunction_esp()
            && let Some(surf) = self.surfaces.get_mut(surf_idx)
            && !surf.is_mapped()
            && !surf.esp_stale
        {
            surf.esp_stale = true;
            self.bump_surface_rev();
        }
    }

    fn set_background_job(&mut self, job: PendingAutoJob) {
        let evicted = self
            .background_job
            .replace(job)
            .filter(|prev| prev.surf_idx != job.surf_idx);
        if let Some(prev) = evicted {
            self.mark_evicted_auto_esp_stale(prev.surf_idx);
        }
    }

    fn set_pending_esp_after_build(&mut self, pending: PendingEspAfterBuild) {
        let new_surface_id = pending.surface_id;
        let evicted_id = self
            .pending_esp_after_build
            .replace(pending)
            .filter(|prev| prev.auto && prev.surface_id != new_surface_id)
            .map(|prev| prev.surface_id);
        if let Some(prev_id) = evicted_id
            && let Some(prev_idx) = self.surfaces.iter().position(|s| s.id == prev_id)
        {
            self.mark_evicted_auto_esp_stale(prev_idx);
        }
    }

    fn cancel_active_job_only(&mut self) {
        self.retiring.retain(|h| !h.is_finished());
        if let Some(mut job) = self.active_job.take() {
            job.cancel();
            if let Some(handle) = job.handle.take() {
                self.retiring.push(handle);
            }
        }
    }

    fn clear_pending_auto_for_surface(&mut self, surf_idx: usize) {
        if self.background_job.is_some_and(|bg| bg.surf_idx == surf_idx) {
            self.background_job = None;
        }
    }

    fn cancel_auto_for_surface_id(&mut self, surface_id: usize) {
        if self
            .active_job
            .as_ref()
            .is_some_and(|j| j.auto && j.auto_surface_id == Some(surface_id))
        {
            self.cancel_active_job_only();
        }
    }

    fn clear_esp_intent_for_surface_id(&mut self, surface_id: usize) {
        if let Some(job) = self.active_job.as_mut()
            && job.esp_surface_id == Some(surface_id)
        {
            job.esp_surface_id = None;
        }
    }

    /// Add grids to the field list and return the index range added.
    pub(crate) fn add_grids(&mut self, new_grids: Vec<ScalarGrid>) -> std::ops::Range<usize> {
        let start = self.grids.len();
        self.grids.extend(new_grids.into_iter().map(Arc::new));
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

    pub(crate) fn cache_get(&mut self, wf_gen: u64, key: &str) -> Option<Arc<ScalarGrid>> {
        let pos = self
            .grid_cache
            .iter()
            .position(|((g, k), _)| *g == wf_gen && k == key)?;
        let entry = self.grid_cache.remove(pos);
        let grid = Arc::clone(&entry.1);
        self.grid_cache.push(entry);
        Some(grid)
    }

    pub(crate) fn cache_put(&mut self, wf_gen: u64, key: String, grid: Arc<ScalarGrid>) {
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
        grid: Arc<ScalarGrid>,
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
    /// and otherwise letting the surface builder compute the field-aware suggested isovalue.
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
        let iso_opt = if self.iso_locked {
            self.surfaces
                .get(surf_idx)
                .filter(|s| !self.pending_auto_iso.contains(&s.id))
                .map(|s| s.iso)
                .or_else(|| {
                    self.surfaces
                        .iter()
                        .find(|s| !self.pending_auto_iso.contains(&s.id))
                        .map(|s| s.iso)
                })
        } else {
            None
        };
        let surf_id = if let Some(s) = self.surfaces.get_mut(surf_idx) {
            s.field_idx = field_idx;
            if let Some(iso) = iso_opt {
                s.iso = iso;
            }
            s.appearance.lobe_mode = def_app.lobe_mode;
            s.mapped_computed_esp = false;
            s.esp_stale = false;
            if s.mapped_field == Some(field_idx) {
                s.mapped_field = None;
            }
            s.id
        } else {
            return;
        };
        self.clear_pending_auto_for_surface(surf_idx);
        self.clear_esp_intent_for_surface_id(surf_id);
        self.cancel_auto_for_surface_id(surf_id);
        if self
            .pending_esp_after_build
            .as_ref()
            .is_some_and(|p| p.surface_id == surf_id)
        {
            self.pending_esp_after_build = None;
        }
        self.enqueue_surface_build(surf_idx, iso_opt, mol_origin_ang);
        self.bump_surface_rev();
    }

    /// Enable or disable isovalue locking, capturing the active grid's scale so the slider stays fixed.
    pub(crate) fn set_iso_locked(&mut self, locked: bool) {
        self.iso_locked = locked;
        self.iso_lock_max_abs = if locked {
            self.active_surface()
                .filter(|s| !self.pending_auto_iso.contains(&s.id))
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
        if !add_surface
            && let Some(si) = self.selected_surface
        {
            self.clear_pending_auto_for_surface(si);
        }
        if let Some(cached) = self.cache_get(wf_gen, &cache_key) {
            self.cancel_job();
            self.install_computed_grid(cached, add_surface, mol_origin_ang);
            self.drain_background_job_if_idle();
            return true;
        }
        self.cancel_job();
        let retiring = std::mem::take(&mut self.retiring);
        let ctrl = self.make_eval_control();
        let ctrl_bg = ctrl.clone();
        let waker_bg = self.waker.clone();
        let (tx, rx) = mpsc::channel();
        let job_label = format!("Computing {label} ({})...", quality.label());
        let spec = auto_orbital_grid_spec(&wf, mo_idx, quality);
        #[cfg(feature = "gpu")]
        let compute_slot = self.compute.clone();
        #[cfg(feature = "gpu")]
        let failure_slot = Arc::clone(&self.last_gpu_failure);
        #[cfg(test)]
        let active_pools = Arc::clone(&self.active_pools);
        #[cfg(test)]
        let max_active_pools = Arc::clone(&self.max_active_pools);
        let handle = std::thread::spawn(move || {
            let _done_guard = ComputeDoneGuard(waker_bg);
            let tx = tx;
            for h in retiring {
                let _ = h.join();
            }
            if ctrl_bg.is_cancelled() {
                let _ = tx.send(JobResult::Cancelled);
                return;
            }
            let grid_opt = {
                #[cfg(test)]
                let _pool_guard = ActivePoolGuard::enter(active_pools, &max_active_pools);
                #[cfg(feature = "gpu")]
                let opt = if let Some(dev) = compute_slot.wait_ready(COMPUTE_WAIT_TIMEOUT) {
                    if ctrl_bg.is_cancelled() {
                        None
                    } else {
                        match crate::gpu::compute::orbitals::eval_orbital_on_grid_gpu(
                            &dev,
                            &wf,
                            mo_idx,
                            spec,
                            label.clone(),
                            Some(&ctrl_bg),
                        ) {
                            Ok(opt) => {
                                record_if_device_failed(&dev, &failure_slot, None);
                                opt
                            }
                            Err(err) => {
                                record_if_device_failed(&dev, &failure_slot, Some(&err));
                                crate::platform::log_error(&format!(
                                    "GPU orbital compute fallback to CPU: {err}"
                                ));
                                eval_orbital_on_grid(&wf, mo_idx, spec, label, Some(&ctrl_bg))
                            }
                        }
                    }
                } else if ctrl_bg.is_cancelled() {
                    None
                } else {
                    eval_orbital_on_grid(&wf, mo_idx, spec, label, Some(&ctrl_bg))
                };
                #[cfg(not(feature = "gpu"))]
                let opt = eval_orbital_on_grid(&wf, mo_idx, spec, label, Some(&ctrl_bg));
                opt
            };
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
            auto: false,
            auto_surface_id: None,
            esp_surface_id: None,
            handle: Some(handle),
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
        if wf.has_total_electron_orbitals() && !wf.densities.iter().any(|d| !d.is_spin) {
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
        if matches!(opt, DensityOption::TotalOrbital) && !wf.has_total_electron_orbitals() {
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
        if !add_surface
            && let Some(si) = self.selected_surface
        {
            self.clear_pending_auto_for_surface(si);
        }
        if let Some(cached) = self.cache_get(wf_gen, &cache_key) {
            self.cancel_job();
            self.install_computed_grid(cached, add_surface, mol_origin_ang);
            self.drain_background_job_if_idle();
            return true;
        }
        self.cancel_job();
        let retiring = std::mem::take(&mut self.retiring);
        let ctrl = self.make_eval_control();
        let ctrl_bg = ctrl.clone();
        let waker_bg = self.waker.clone();
        let (tx, rx) = mpsc::channel();
        let job_label = format!("Computing {label} ({})...", quality.label());
        let spec = auto_grid_spec(&wf.coords_bohr, quality);
        #[cfg(feature = "gpu")]
        let compute_slot = self.compute.clone();
        #[cfg(feature = "gpu")]
        let failure_slot = Arc::clone(&self.last_gpu_failure);
        #[cfg(test)]
        let active_pools = Arc::clone(&self.active_pools);
        #[cfg(test)]
        let max_active_pools = Arc::clone(&self.max_active_pools);
        let handle = std::thread::spawn(move || {
            let _done_guard = ComputeDoneGuard(waker_bg);
            let tx = tx;
            for h in retiring {
                let _ = h.join();
            }
            if ctrl_bg.is_cancelled() {
                let _ = tx.send(JobResult::Cancelled);
                return;
            }
            let grid_opt = {
                #[cfg(test)]
                let _pool_guard = ActivePoolGuard::enter(active_pools, &max_active_pools);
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
                let res_opt = if let Some(dev) = compute_slot.wait_ready(COMPUTE_WAIT_TIMEOUT) {
                    if ctrl_bg.is_cancelled() {
                        None
                    } else {
                        let gpu_res = match opt {
                            DensityOption::TotalOrbital => {
                                crate::gpu::compute::density::eval_density_from_orbitals_gpu(
                                    &dev, &wf, false, spec, label.clone(), Some(&ctrl_bg),
                                )
                            }
                            DensityOption::SpinOrbital => {
                                match wf.density_from_orbitals_ctrl_range(true, Some(&ctrl_bg), (0, 150))
                                {
                                    Some(p_s) => {
                                        crate::gpu::compute::density::eval_density_matrix_gpu_with_progress(
                                            &dev,
                                            &wf,
                                            &p_s,
                                            FieldKind::SpinDensity,
                                            spec,
                                            label.clone(),
                                            Some(&ctrl_bg),
                                            (150, 1000),
                                        )
                                    }
                                    None => Ok(None),
                                }
                            }
                            DensityOption::Matrix(i) => match wf.densities.get(i) {
                                Some(dm) => {
                                    let kind = if dm.is_spin { FieldKind::SpinDensity } else { FieldKind::Density };
                                    crate::gpu::compute::density::eval_density_matrix_gpu(
                                        &dev, &wf, &dm.lower_tri, kind, spec, label.clone(), Some(&ctrl_bg),
                                    )
                                }
                                None => Ok(None),
                            },
                        };
                        match gpu_res {
                            Ok(opt_g) => {
                                record_if_device_failed(&dev, &failure_slot, None);
                                opt_g
                            }
                            Err(err) => {
                                record_if_device_failed(&dev, &failure_slot, Some(&err));
                                crate::platform::log_error(&format!(
                                    "GPU density compute fallback to CPU: {err}"
                                ));
                                eval_cpu(label)
                            }
                        }
                    }
                } else if ctrl_bg.is_cancelled() {
                    None
                } else {
                    eval_cpu(label)
                };
                #[cfg(not(feature = "gpu"))]
                let res_opt = eval_cpu(label);
                res_opt
            };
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
            auto: false,
            auto_surface_id: None,
            esp_surface_id: None,
            handle: Some(handle),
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
            self.cancel_job();
            self.install_computed_grid(cached, true, mol_origin_ang);
            self.drain_background_job_if_idle();
            return true;
        }
        let diff_tri: Vec<f64> = da
            .lower_tri
            .iter()
            .zip(&db.lower_tri)
            .map(|(va, vb)| va - vb)
            .collect();
        self.cancel_job();
        let retiring = std::mem::take(&mut self.retiring);
        let ctrl = self.make_eval_control();
        let ctrl_bg = ctrl.clone();
        let waker_bg = self.waker.clone();
        let (tx, rx) = mpsc::channel();
        let job_label = format!("Computing {label} ({})...", quality.label());
        let spec = auto_grid_spec(&wf.coords_bohr, quality);
        #[cfg(feature = "gpu")]
        let compute_slot = self.compute.clone();
        #[cfg(feature = "gpu")]
        let failure_slot = Arc::clone(&self.last_gpu_failure);
        #[cfg(test)]
        let active_pools = Arc::clone(&self.active_pools);
        #[cfg(test)]
        let max_active_pools = Arc::clone(&self.max_active_pools);
        let handle = std::thread::spawn(move || {
            let _done_guard = ComputeDoneGuard(waker_bg);
            let tx = tx;
            for h in retiring {
                let _ = h.join();
            }
            if ctrl_bg.is_cancelled() {
                let _ = tx.send(JobResult::Cancelled);
                return;
            }
            let grid_opt = {
                #[cfg(test)]
                let _pool_guard = ActivePoolGuard::enter(active_pools, &max_active_pools);
                #[cfg(feature = "gpu")]
                let opt = if let Some(dev) = compute_slot.wait_ready(COMPUTE_WAIT_TIMEOUT) {
                    if ctrl_bg.is_cancelled() {
                        None
                    } else {
                        match crate::gpu::compute::density::eval_density_matrix_gpu(
                            &dev,
                            &wf,
                            &diff_tri,
                            FieldKind::DensityDiff,
                            spec,
                            label.clone(),
                            Some(&ctrl_bg),
                        ) {
                            Ok(opt) => {
                                record_if_device_failed(&dev, &failure_slot, None);
                                opt
                            }
                            Err(err) => {
                                record_if_device_failed(&dev, &failure_slot, Some(&err));
                                crate::platform::log_error(&format!(
                                    "GPU density-diff fallback to CPU: {err}"
                                ));
                                eval_density_matrix_on_grid(
                                    &wf,
                                    &diff_tri,
                                    FieldKind::DensityDiff,
                                    spec,
                                    label,
                                    Some(&ctrl_bg),
                                )
                            }
                        }
                    }
                } else if ctrl_bg.is_cancelled() {
                    None
                } else {
                    eval_density_matrix_on_grid(
                        &wf,
                        &diff_tri,
                        FieldKind::DensityDiff,
                        spec,
                        label,
                        Some(&ctrl_bg),
                    )
                };
                #[cfg(not(feature = "gpu"))]
                let opt = eval_density_matrix_on_grid(
                    &wf,
                    &diff_tri,
                    FieldKind::DensityDiff,
                    spec,
                    label,
                    Some(&ctrl_bg),
                );
                opt
            };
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
            auto: false,
            auto_surface_id: None,
            esp_surface_id: None,
            handle: Some(handle),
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
        self.request_computed_esp_inner(surf_idx, also_grid, mol_origin_ang, false)
    }

    /// Queue or launch an automatic background ESP refresh that never cancels a running user job.
    #[allow(dead_code)]
    pub(crate) fn request_computed_esp_auto(
        &mut self,
        surf_idx: usize,
        also_grid: bool,
        mol_origin_ang: [f32; 3],
    ) -> bool {
        self.request_computed_esp_inner(surf_idx, also_grid, mol_origin_ang, true)
    }

    fn request_computed_esp_inner(
        &mut self,
        surf_idx: usize,
        also_grid: bool,
        mol_origin_ang: [f32; 3],
        auto: bool,
    ) -> bool {
        let Some(wf) = self.wavefunction.clone() else {
            return false;
        };
        if !wf.has_total_electron_density() {
            return false;
        }
        if surf_idx >= self.surfaces.len() {
            return false;
        }
        let Some(density_key) = esp_density_source_key(&wf) else {
            return false;
        };
        if !auto {
            self.surfaces[surf_idx].esp_stale = false;
            if self
                .pending_esp_after_build
                .as_ref()
                .is_some_and(|p| !p.auto)
            {
                self.pending_esp_after_build = None;
            }
        }
        let _ = self.poll_surface_builds();
        let surface_id = self.surfaces[surf_idx].id;
        if self.surface_builder.has_pending_for(surface_id, surf_idx) {
            if auto {
                if !self.pending_esp_after_build.as_ref().is_some_and(|p| !p.auto) {
                    self.set_pending_esp_after_build(PendingEspAfterBuild {
                        surface_id,
                        also_grid,
                        auto: true,
                        mol_origin_ang,
                    });
                }
            } else {
                self.clear_pending_auto_for_surface(surf_idx);
                self.cancel_job();
                self.set_pending_esp_after_build(PendingEspAfterBuild {
                    surface_id,
                    also_grid,
                    auto: false,
                    mol_origin_ang,
                });
            }
            return true;
        }
        if auto {
            if self.active_job.as_ref().is_some_and(|j| !j.auto) {
                self.set_background_job(PendingAutoJob {
                    surf_idx,
                    also_grid,
                    mol_origin_ang,
                });
                return true;
            }
            if self.active_job.is_some() {
                self.cancel_active_job_only();
            }
        } else {
            self.clear_pending_auto_for_surface(surf_idx);
            self.cancel_job();
        }
        if self
            .pending_esp_after_build
            .as_ref()
            .is_some_and(|p| p.surface_id == surface_id)
        {
            self.pending_esp_after_build = None;
        }
        let wf_gen = self.wf_gen;
        let surf = &self.surfaces[surf_idx];
        let surface_build_gen = surf.build_gen;
        let ox = mol_origin_ang[0] as f64;
        let oy = mol_origin_ang[1] as f64;
        let oz = mol_origin_ang[2] as f64;
        let mut mesh_counts = Vec::with_capacity(surf.meshes.len());
        let mut points_bohr = Vec::new();
        for m in &surf.meshes {
            mesh_counts.push(m.pos.len());
            for p in &m.pos {
                points_bohr.push([
                    (p[0] as f64 + ox) * ANG_TO_BOHR,
                    (p[1] as f64 + oy) * ANG_TO_BOHR,
                    (p[2] as f64 + oz) * ANG_TO_BOHR,
                ]);
            }
        }
        let cached_eval = self
            .esp_eval_cache
            .as_ref()
            .and_then(|(g, k, ev)| (*g == wf_gen && k == &density_key).then(|| Arc::clone(ev)));
        #[cfg(test)]
        let eval_builds = Arc::clone(&self.esp_eval_builds);

        let quality = self.grid_quality;
        #[cfg(feature = "gpu")]
        let compute_pref = self.compute_pref;
        let retiring = std::mem::take(&mut self.retiring);
        let ctrl = self.make_eval_control();
        let ctrl_bg = ctrl.clone();
        let waker_bg = self.waker.clone();
        let (tx, rx) = mpsc::channel();
        let job_label = if also_grid {
            format!("Computing ESP on surface + {} grid...", quality.label())
        } else {
            "Computing ESP on surface vertices...".to_string()
        };
        #[cfg(feature = "gpu")]
        let compute_slot = self.compute.clone();
        #[cfg(feature = "gpu")]
        let failure_slot = Arc::clone(&self.last_gpu_failure);
        #[cfg(test)]
        let active_pools = Arc::clone(&self.active_pools);
        #[cfg(test)]
        let max_active_pools = Arc::clone(&self.max_active_pools);
        let handle = std::thread::spawn(move || {
            let _done_guard = ComputeDoneGuard(waker_bg);
            let tx = tx;
            for h in retiring {
                let _ = h.join();
            }
            if ctrl_bg.is_cancelled() {
                let _ = tx.send(JobResult::Cancelled);
                return;
            }
            let res = {
                #[cfg(test)]
                let _pool_guard = ActivePoolGuard::enter(active_pools, &max_active_pools);
                #[cfg(feature = "gpu")]
                let active_gpu = compute_slot.wait_ready(COMPUTE_WAIT_TIMEOUT);
                let run = || -> JobResult {
                    if ctrl_bg.is_cancelled() {
                        return JobResult::Cancelled;
                    }
                    let (eval, built_eval) = match cached_eval {
                        Some(ev) => (ev, None),
                        None => {
                            let Some(dm) = wf.total_density_lower_tri() else {
                                return JobResult::Cancelled;
                            };
                            #[cfg(test)]
                            {
                                ESP_EVAL_BUILDS.fetch_add(1, Ordering::Relaxed);
                                eval_builds.fetch_add(1, Ordering::Relaxed);
                            }
                            let Some(ev) =
                                EspEvaluator::new_with_ctrl(&wf, &dm, Some(&ctrl_bg), (0, 150))
                            else {
                                return JobResult::Cancelled;
                            };
                            let ev = Arc::new(ev);
                            (Arc::clone(&ev), Some((density_key, ev)))
                        }
                    };
                    // Evaluator phase spans 0..150 permille whether freshly built or reused from cache.
                    ctrl_bg.advance_progress(150);
                    let pts_end = if also_grid { 575 } else { 950 };
                    let grid_start = if points_bohr.is_empty() { 150 } else { 575 };
                    let flat_vals = if points_bohr.is_empty() {
                        Vec::new()
                    } else {
                        #[cfg(feature = "gpu")]
                        let vals_opt = if let Some(ref dev) = active_gpu {
                            if compute_pref == super::settings::ComputePreference::Auto {
                                let end = if also_grid { 575 } else { 1000 };
                                let opt = super::hybrid_esp::eval_esp_points_hybrid(
                                    Some(dev),
                                    &eval,
                                    &points_bohr,
                                    &ctrl_bg,
                                    (150, end),
                                );
                                record_if_device_failed(dev, &failure_slot, None);
                                opt
                            } else {
                                match crate::gpu::compute::esp::eval_esp_points_gpu(
                                    dev,
                                    &eval,
                                    &points_bohr,
                                    Some(&ctrl_bg),
                                    (150, pts_end),
                                ) {
                                    Ok(opt) => {
                                        record_if_device_failed(dev, &failure_slot, None);
                                        opt
                                    }
                                    Err(err) => {
                                        record_if_device_failed(dev, &failure_slot, Some(&err));
                                        if std::env::var("CMDVIEW_COMPUTE_TRACE")
                                            .ok()
                                            .is_some_and(|v| v == "1")
                                        {
                                            eprintln!(
                                                "[compute trace] ESP GPU->CPU fallback: {err}"
                                            );
                                        }
                                        crate::platform::log_error(&format!(
                                            "GPU ESP compute fallback to CPU: {err}"
                                        ));
                                        let cur = ctrl_bg.progress.load(Ordering::Relaxed).max(150);
                                        let end = if also_grid { 575.max(cur) } else { 1000 };
                                        eval.eval_points_in_range(
                                            &points_bohr,
                                            Some(&ctrl_bg),
                                            (cur, end),
                                        )
                                    }
                                }
                            }
                        } else {
                            let end = if also_grid { 575 } else { 1000 };
                            eval.eval_points_in_range(&points_bohr, Some(&ctrl_bg), (150, end))
                        };
                        #[cfg(not(feature = "gpu"))]
                        let vals_opt = {
                            let _ = pts_end;
                            let end = if also_grid { 575 } else { 1000 };
                            eval.eval_points_in_range(&points_bohr, Some(&ctrl_bg), (150, end))
                        };
                        let Some(vals) = vals_opt else {
                            return JobResult::Cancelled;
                        };
                        vals
                    };
                    let mut all_vals = Vec::with_capacity(mesh_counts.len());
                    let mut off = 0usize;
                    for count in mesh_counts {
                        all_vals.push(flat_vals[off..off + count].to_vec());
                        off += count;
                    }
                    let grid_opt = if also_grid {
                        let spec = auto_grid_spec(&wf.coords_bohr, quality);
                        #[cfg(feature = "gpu")]
                        let g_opt = if let Some(ref dev) = active_gpu
                            && !dev.has_failed()
                        {
                            if ctrl_bg.is_cancelled() {
                                None
                            } else if compute_pref == super::settings::ComputePreference::Auto {
                                let cur = ctrl_bg.progress.load(Ordering::Relaxed).max(grid_start);
                                let opt = super::hybrid_esp::eval_esp_grid_hybrid(
                                    Some(dev),
                                    &eval,
                                    spec,
                                    "Computed ESP".into(),
                                    &ctrl_bg,
                                    (cur, 1000),
                                );
                                record_if_device_failed(dev, &failure_slot, None);
                                opt
                            } else {
                                match crate::gpu::compute::esp::eval_esp_grid_gpu(
                                    dev,
                                    &eval,
                                    spec,
                                    "Computed ESP".into(),
                                    Some(&ctrl_bg),
                                    (grid_start, 1000),
                                ) {
                                    Ok(opt) => {
                                        record_if_device_failed(dev, &failure_slot, None);
                                        opt
                                    }
                                    Err(err) => {
                                        record_if_device_failed(dev, &failure_slot, Some(&err));
                                        if std::env::var("CMDVIEW_COMPUTE_TRACE")
                                            .ok()
                                            .is_some_and(|v| v == "1")
                                        {
                                            eprintln!(
                                                "[compute trace] ESP GPU->CPU fallback: {err}"
                                            );
                                        }
                                        crate::platform::log_error(&format!(
                                            "GPU ESP grid compute fallback to CPU: {err}"
                                        ));
                                        let cur =
                                            ctrl_bg.progress.load(Ordering::Relaxed).max(grid_start);
                                        eval.eval_on_grid_in_range(
                                            spec,
                                            "Computed ESP".into(),
                                            Some(&ctrl_bg),
                                            (cur, 1000),
                                        )
                                    }
                                }
                            }
                        } else {
                            let cur = ctrl_bg.progress.load(Ordering::Relaxed).max(grid_start);
                            eval.eval_on_grid_in_range(
                                spec,
                                "Computed ESP".into(),
                                Some(&ctrl_bg),
                                (cur, 1000),
                            )
                        };
                        #[cfg(not(feature = "gpu"))]
                        let g_opt = {
                            let cur = ctrl_bg.progress.load(Ordering::Relaxed).max(grid_start);
                            eval.eval_on_grid_in_range(
                                spec,
                                "Computed ESP".into(),
                                Some(&ctrl_bg),
                                (cur, 1000),
                            )
                        };
                        match g_opt {
                            Some(g) => Some(g.with_wf_gen(Some(wf_gen))),
                            None => return JobResult::Cancelled,
                        }
                    } else {
                        None
                    };
                    ctrl_bg.advance_progress(1000);
                    JobResult::EspVertices {
                        wf_gen,
                        surface_id,
                        surface_build_gen,
                        values: all_vals,
                        grid_opt,
                        built_eval,
                    }
                };
                run()
            };
            let _ = tx.send(res);
        });
        self.active_job = Some(ActiveJob {
            wf_gen,
            label: job_label,
            ctrl,
            rx,
            auto,
            auto_surface_id: auto.then_some(surface_id),
            esp_surface_id: (!also_grid).then_some(surface_id),
            handle: Some(handle),
        });
        true
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn take_compute_failure(&mut self) -> Option<ComputeFailure> {
        self.last_gpu_failure.lock().ok().and_then(|mut g| g.take())
    }

    /// Poll the active background job; returns `Some(status_message)` when finished.
    pub(crate) fn poll_job(&mut self, mol_origin_ang: [f32; 3]) -> Option<String> {
        let _ = self.poll_surface_builds();
        let (job_wf_gen, mut job, res) = {
            let job_ref = self.active_job.as_ref()?;
            let res = match job_ref.rx.try_recv() {
                Ok(r) => r,
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(mpsc::TryRecvError::Disconnected) => JobResult::Cancelled,
            };
            let job = self.active_job.take()?;
            (job.wf_gen, job, res)
        };
        if let Some(handle) = job.handle.take()
            && !handle.is_finished()
        {
            self.retiring.push(handle);
        }
        self.retiring.retain(|h| !h.is_finished());
        let status = if job_wf_gen != self.wf_gen {
            "Surface computation cancelled".to_string()
        } else {
            match res {
                JobResult::Grid {
                    wf_gen,
                    cache_key,
                    grid,
                    add_surface,
                } => {
                    if self.wavefunction.is_none() || wf_gen != self.wf_gen {
                        "Surface computation cancelled".to_string()
                    } else {
                        let grid = Arc::new(grid.with_wf_gen(Some(wf_gen)));
                        let lbl = grid.label.clone();
                        self.cache_put(wf_gen, cache_key, Arc::clone(&grid));
                        self.install_computed_grid(grid, add_surface, mol_origin_ang);
                        format!("Computed {lbl}")
                    }
                }
                JobResult::EspVertices {
                    wf_gen,
                    surface_id,
                    surface_build_gen,
                    values,
                    grid_opt,
                    built_eval,
                } => {
                    if self.wavefunction.is_none() || wf_gen != self.wf_gen {
                        "Surface computation cancelled".to_string()
                    } else {
                        if let Some((key, eval)) = built_eval {
                            self.esp_eval_cache = Some((wf_gen, key, eval));
                        }
                        let mut added_grid_idx = None;
                        if let Some(g) = grid_opt {
                            let range = self.add_grids(vec![g.with_wf_gen(Some(wf_gen))]);
                            added_grid_idx = Some(range.start);
                        }
                        if let Some(surf) = self.surfaces.iter_mut().find(|s| s.id == surface_id) {
                            if surf.build_gen == surface_build_gen
                                && surf.meshes.len() == values.len()
                            {
                                for (m, vals) in surf.meshes.iter_mut().zip(values) {
                                    if m.pos.len() == vals.len() {
                                        m.val = vals;
                                    }
                                }
                                surf.mapped_field = added_grid_idx;
                                surf.mapped_computed_esp = added_grid_idx.is_none();
                                surf.esp_stale = false;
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
                        "Mapped computed ESP onto surface".to_string()
                    }
                }
                JobResult::Cancelled => "Surface computation cancelled".to_string(),
            }
        };
        self.drain_background_job_if_idle();
        let _ = self.poll_surface_builds();
        Some(status)
    }

    fn next_surface_build_gen(&mut self) -> u64 {
        let build_gen = self.next_build_gen;
        self.next_build_gen = self.next_build_gen.wrapping_add(1).max(1);
        build_gen
    }

    fn enqueue_surface_build(
        &mut self,
        surf_idx: usize,
        iso: Option<f32>,
        mol_origin_ang: [f32; 3],
    ) {
        let Some(surf) = self.surfaces.get(surf_idx) else {
            return;
        };
        let field_idx = surf.field_idx;
        let surface_id = surf.id;
        let lobe_mode = surf.appearance.lobe_mode;
        let mapped_field = surf.mapped_field;
        let map_auto = surf.appearance.map_auto;
        let Some(grid) = self.grids.get(field_idx).map(Arc::clone) else {
            return;
        };
        let mapped = mapped_field.and_then(|mi| self.grids.get(mi).map(Arc::clone));
        let build_gen = self.next_surface_build_gen();
        if let Some(surf) = self.surfaces.get_mut(surf_idx) {
            surf.build_gen = build_gen;
        }
        if iso.is_none() {
            self.pending_auto_iso.insert(surface_id);
        } else {
            self.pending_auto_iso.remove(&surface_id);
        }
        if self.pending_iso_rebuild == Some(surf_idx) {
            self.pending_iso_rebuild = None;
        }
        self.surface_builder.request(SurfaceBuildRequest {
            build_gen,
            surf_idx,
            surface_id,
            grid,
            iso,
            lobe_mode,
            mapped,
            map_auto,
            mol_origin_ang,
        });
    }

    fn install_surface_results(&mut self, results: Vec<SurfaceBuildResult>) -> bool {
        if results.is_empty() {
            return false;
        }
        let mut installed = false;
        let mut trigger_esp: Option<PendingEspAfterBuild> = None;
        let mut auto_esp_start: Option<(usize, usize)> = None;
        let can_wf_esp = self.can_compute_wavefunction_esp();
        for res in results {
            let target_idx = if res.surface_id != 0 {
                self.surfaces.iter().position(|s| s.id == res.surface_id)
            } else {
                (res.surf_idx < self.surfaces.len()).then_some(res.surf_idx)
            };
            let Some(idx) = target_idx else {
                continue;
            };
            let (surf_id, field_idx, matches_gen) = {
                let surf = &self.surfaces[idx];
                (surf.id, surf.field_idx, surf.build_gen == res.build_gen)
            };
            if !matches_gen || self.pending_iso_rebuild == Some(idx) {
                continue;
            }
            let has_pending_esp_for_surf = self
                .pending_esp_after_build
                .as_ref()
                .is_some_and(|p| p.surface_id == surf_id);
            let had_auto_esp_intent = {
                let surf = &self.surfaces[idx];
                surf.mapped_computed_esp
                    || surf.esp_stale
                    || self
                        .active_job
                        .as_ref()
                        .is_some_and(|j| {
                            (j.auto && j.auto_surface_id == Some(surf_id))
                                || j.esp_surface_id == Some(surf_id)
                        })
                    || self.background_job.is_some_and(|bg| bg.surf_idx == idx)
            };
            let was_pending_auto = self.pending_auto_iso.remove(&surf_id);
            let res_origin = res.mol_origin_ang;
            let surf = &mut self.surfaces[idx];
            surf.iso = res.iso;
            surf.meshes = res.meshes;
            surf.mapped_computed_esp = false;
            if surf.appearance.map_auto
                && let Some((mn, mx)) = res.map_range
            {
                surf.appearance.map_min = mn;
                surf.appearance.map_max = mx;
            }
            if was_pending_auto
                && self.iso_locked
                && self.iso_lock_max_abs.is_none_or(|v| v <= 0.0)
            {
                self.iso_lock_max_abs = self.grids.get(field_idx).map(|g| g.max_abs());
            }
            if has_pending_esp_for_surf
                && !self.surface_builder.has_pending_for(surf_id, idx)
            {
                trigger_esp = self.pending_esp_after_build.take();
            } else if had_auto_esp_intent && !has_pending_esp_for_surf {
                if can_wf_esp && self.compute.is_ready() {
                    self.surfaces[idx].esp_stale = false;
                    self.cancel_auto_for_surface_id(surf_id);
                    self.set_background_job(PendingAutoJob {
                        surf_idx: idx,
                        also_grid: false,
                        mol_origin_ang: res_origin,
                    });
                    auto_esp_start = Some((surf_id, idx));
                } else if can_wf_esp {
                    self.surfaces[idx].esp_stale = true;
                    self.cancel_auto_for_surface_id(surf_id);
                    self.clear_pending_auto_for_surface(idx);
                } else {
                    self.surfaces[idx].esp_stale = false;
                    self.clear_pending_auto_for_surface(idx);
                }
            }
            installed = true;
        }
        if installed {
            self.surface_redraw_pending = true;
            self.bump_surface_rev();
        }
        if let Some(pending) = trigger_esp
            && let Some(si) = self.surfaces.iter().position(|s| s.id == pending.surface_id)
        {
            let _ = self.request_computed_esp_inner(
                si,
                pending.also_grid,
                pending.mol_origin_ang,
                pending.auto,
            );
        }
        if let Some((surf_id, idx)) = auto_esp_start
            && self.active_job.is_none()
            && !self.surface_builder.has_pending_for(surf_id, idx)
            && let Some(pending) = self.background_job.take()
        {
            let _ = self.request_computed_esp_inner(
                pending.surf_idx,
                pending.also_grid,
                pending.mol_origin_ang,
                true,
            );
        }
        installed
    }

    /// Poll completed background surface builds and install non-superseded results.
    pub(crate) fn poll_surface_builds(&mut self) -> bool {
        let results = self.surface_builder.poll();
        self.install_surface_results(results)
    }

    /// Consume whether any surface build was installed since the event loop last requested a redraw.
    pub(crate) fn take_surface_redraw(&mut self) -> bool {
        std::mem::take(&mut self.surface_redraw_pending)
    }

    /// True if a surface build is in flight, queued, or waiting to be polled.
    pub(crate) fn has_pending_surface_builds(&self) -> bool {
        self.surface_builder.is_busy()
    }

    #[cfg(test)]
    pub(crate) fn has_pending_esp_after_build(&self, surface_id: usize, auto: bool) -> bool {
        self.pending_esp_after_build
            .as_ref()
            .is_some_and(|p| p.surface_id == surface_id && p.auto == auto)
    }

    /// True if a surface is still waiting on its initial worker-computed `suggest_isovalue()`.
    pub(crate) fn is_auto_iso_pending(&self, surf_idx: usize) -> bool {
        self.surfaces
            .get(surf_idx)
            .is_some_and(|s| self.pending_auto_iso.contains(&s.id))
    }

    /// True if either a field compute job or a background surface build is active.
    #[allow(dead_code)]
    pub(crate) fn has_active_work(&self) -> bool {
        self.active_job.is_some() || self.has_pending_surface_builds()
    }

    /// Total accepted surface build requests submitted so far (tests only).
    #[cfg(test)]
    pub(crate) fn surface_build_request_count(&self) -> u64 {
        self.surface_builder.request_count()
    }

    /// Block until all queued and in-flight surface builds finish on the worker thread and install them.
    #[cfg(test)]
    pub(crate) fn flush_surface_builds(&mut self) {
        let results = self.surface_builder.flush();
        let _ = self.install_surface_results(results);
    }

    /// Wait until queued/in-flight builds finish without draining `completed` (tests only).
    #[cfg(test)]
    pub(crate) fn wait_surface_builder_idle(&self) {
        self.surface_builder.wait_until_idle();
    }

    /// Re-extract a surface through the background worker and wait for it to install (tests only).
    #[cfg(test)]
    pub(crate) fn rebuild_surface_blocking(&mut self, surf_idx: usize, mol_origin_ang: [f32; 3]) {
        self.rebuild_surface(surf_idx, mol_origin_ang);
        self.flush_surface_builds();
    }

    /// Create a new surface for `field_idx` and enqueue extraction on the background worker.
    /// Returns index in `self.surfaces`.
    pub(crate) fn create_surface_for_field(
        &mut self,
        field_idx: usize,
        mol_origin_ang: [f32; 3],
    ) -> Option<usize> {
        let locked_iso = if self.iso_locked {
            self.active_surface()
                .filter(|s| !self.pending_auto_iso.contains(&s.id))
                .map(|s| s.iso)
                .or_else(|| {
                    self.surfaces
                        .iter()
                        .find(|s| !self.pending_auto_iso.contains(&s.id))
                        .map(|s| s.iso)
                })
        } else {
            None
        };
        let grid = self.grids.get(field_idx)?;
        let appearance = Appearance::for_field(grid.kind, grid.min_val, grid.max_val);
        let id = self.next_surface_id;
        self.next_surface_id += 1;
        let surf = Surface {
            id,
            build_gen: 0,
            field_idx,
            iso: locked_iso.unwrap_or(PENDING_AUTO_ISO_PLACEHOLDER),
            meshes: Vec::new(),
            mapped_field: None,
            mapped_computed_esp: false,
            esp_stale: false,
            appearance,
            visible: true,
        };
        self.surfaces.push(surf);
        let idx = self.surfaces.len() - 1;
        self.selected_surface = Some(idx);
        self.selected_field = Some(field_idx);
        self.enqueue_surface_build(idx, locked_iso, mol_origin_ang);
        self.bump_surface_rev();
        Some(idx)
    }

    /// Update a surface's isovalue during a GPU-previewed slider drag without queueing a CPU
    /// rebuild or bumping `surface_rev`; marks `pending_iso_rebuild` for release.
    pub(crate) fn stage_iso_drag(&mut self, surf_idx: usize, new_iso: f32) {
        let Some(s) = self.surfaces.get_mut(surf_idx) else {
            return;
        };
        s.iso = new_iso;
        self.pending_auto_iso.remove(&s.id);
        self.pending_iso_rebuild = Some(surf_idx);
    }

    /// Re-extract meshes for `surf_idx` and re-sample any mapped field on the background worker.
    pub(crate) fn rebuild_surface(&mut self, surf_idx: usize, mol_origin_ang: [f32; 3]) {
        let Some(surf) = self.surfaces.get(surf_idx) else {
            return;
        };
        let iso = surf.iso;
        self.enqueue_surface_build(surf_idx, Some(iso), mol_origin_ang);
    }

    /// Apply or clear a mapped scalar field on an existing surface.
    ///
    /// Mapping to a field runs sampling and auto-range calculation on the surface builder worker
    /// so any older in-flight build for this surface is superseded cleanly.
    pub(crate) fn set_surface_mapping(
        &mut self,
        surf_idx: usize,
        mapped: Option<usize>,
        mol_origin_ang: [f32; 3],
    ) {
        let Some(surf_id) = self.surfaces.get(surf_idx).map(|s| s.id) else {
            return;
        };
        self.clear_pending_auto_for_surface(surf_idx);
        self.clear_esp_intent_for_surface_id(surf_id);
        self.cancel_auto_for_surface_id(surf_id);
        if self
            .pending_esp_after_build
            .as_ref()
            .is_some_and(|p| p.surface_id == surf_id)
        {
            self.pending_esp_after_build = None;
        }
        match mapped {
            None => {
                let was_pending = self.surface_builder.has_pending_for(surf_id, surf_idx);
                self.surface_builder.cancel_for(surf_id, surf_idx);
                let next_gen = self.next_surface_build_gen();
                let iso = {
                    let Some(surf) = self.surfaces.get_mut(surf_idx) else {
                        return;
                    };
                    surf.build_gen = next_gen;
                    surf.mapped_field = None;
                    surf.mapped_computed_esp = false;
                    surf.esp_stale = false;
                    for m in &mut surf.meshes {
                        m.val.clear();
                    }
                    (!self.pending_auto_iso.contains(&surf_id)).then_some(surf.iso)
                };
                if was_pending {
                    self.enqueue_surface_build(surf_idx, iso, mol_origin_ang);
                }
                self.bump_surface_rev();
            }
            Some(m_idx) => {
                let native_ev = self.grids.get(m_idx).map(|g| g.native_ev);
                let Some(native_ev) = native_ev else {
                    let was_pending = self.surface_builder.has_pending_for(surf_id, surf_idx);
                    self.surface_builder.cancel_for(surf_id, surf_idx);
                    let next_gen = self.next_surface_build_gen();
                    let iso = {
                        let Some(surf) = self.surfaces.get_mut(surf_idx) else {
                            return;
                        };
                        surf.build_gen = next_gen;
                        surf.mapped_field = None;
                        surf.mapped_computed_esp = false;
                        surf.esp_stale = false;
                        for m in &mut surf.meshes {
                            m.val.clear();
                        }
                        (!self.pending_auto_iso.contains(&surf_id)).then_some(surf.iso)
                    };
                    if was_pending {
                        self.enqueue_surface_build(surf_idx, iso, mol_origin_ang);
                    }
                    self.bump_surface_rev();
                    return;
                };
                let iso = {
                    let Some(surf) = self.surfaces.get_mut(surf_idx) else {
                        return;
                    };
                    surf.mapped_field = Some(m_idx);
                    surf.mapped_computed_esp = false;
                    surf.esp_stale = false;
                    surf.appearance.map_auto = true;
                    if native_ev {
                        surf.appearance.map_units = crate::surface::DisplayUnits::Ev;
                    }
                    (!self.pending_auto_iso.contains(&surf_id)).then_some(surf.iso)
                };
                self.enqueue_surface_build(surf_idx, iso, mol_origin_ang);
                self.bump_surface_rev();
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
        self.grids.push(Arc::new(combined));
        let new_idx = self.grids.len() - 1;
        let _ = self.create_surface_for_field(new_idx, mol_origin_ang);
        Some(new_idx)
    }

    /// Remove a surface by index and update `selected_surface`.
    pub(crate) fn remove_surface(&mut self, idx: usize) {
        if idx >= self.surfaces.len() {
            return;
        }
        let removed = self.surfaces.remove(idx);
        self.surface_builder.cancel_for(removed.id, idx);
        self.pending_auto_iso.remove(&removed.id);
        self.pending_iso_rebuild = match self.pending_iso_rebuild {
            Some(p) if p == idx => None,
            Some(p) if p > idx => Some(p - 1),
            other => other,
        };
        if self
            .pending_esp_after_build
            .as_ref()
            .is_some_and(|p| p.surface_id == removed.id)
        {
            self.pending_esp_after_build = None;
        }
        self.cancel_auto_for_surface_id(removed.id);
        if let Some(bg) = self.background_job {
            if bg.surf_idx == idx {
                self.background_job = None;
            } else if bg.surf_idx > idx {
                self.background_job = Some(PendingAutoJob {
                    surf_idx: bg.surf_idx - 1,
                    also_grid: bg.also_grid,
                    mol_origin_ang: bg.mol_origin_ang,
                });
            }
        }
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

        // Preserve selected surface and pending auto job identity across removals/remaps
        let prev_sel_id = self.active_surface().map(|s| s.id);
        let prev_pending_iso_id = self
            .pending_iso_rebuild
            .and_then(|pi| self.surfaces.get(pi).map(|s| s.id));
        let prev_bg_id = self
            .background_job
            .and_then(|bg| self.surfaces.get(bg.surf_idx).map(|s| (s.id, bg.also_grid, bg.mol_origin_ang)));
        let mut rebuild_unmapped: Vec<(usize, Option<[f32; 3]>)> = Vec::new();
        for (orig_idx, s) in self.surfaces.iter().enumerate() {
            if s.field_idx == idx {
                self.surface_builder.cancel_for(s.id, orig_idx);
                self.pending_auto_iso.remove(&s.id);
                if self
                    .pending_esp_after_build
                    .as_ref()
                    .is_some_and(|p| p.surface_id == s.id)
                {
                    self.pending_esp_after_build = None;
                }
            } else if s.mapped_field == Some(idx) {
                let pending_origin = self.surface_builder.pending_origin_for(s.id, orig_idx);
                self.surface_builder.cancel_for(s.id, orig_idx);
                rebuild_unmapped.push((s.id, pending_origin));
            }
        }
        self.surfaces.retain(|s| s.field_idx != idx);
        self.pending_iso_rebuild = prev_pending_iso_id
            .and_then(|id| self.surfaces.iter().position(|s| s.id == id));
        if let Some(auto_id) = self
            .active_job
            .as_ref()
            .and_then(|j| j.auto.then_some(j.auto_surface_id).flatten())
            && !self.surfaces.iter().any(|s| s.id == auto_id)
        {
            self.cancel_active_job_only();
        }
        self.background_job = prev_bg_id.and_then(|(id, also_grid, mol_origin_ang)| {
            self.surfaces
                .iter()
                .position(|s| s.id == id)
                .map(|surf_idx| PendingAutoJob {
                    surf_idx,
                    also_grid,
                    mol_origin_ang,
                })
        });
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
        for (surf_id, pending_origin) in rebuild_unmapped {
            if let Some(si) = self.surfaces.iter().position(|s| s.id == surf_id) {
                let next_gen = self.next_surface_build_gen();
                let iso = {
                    let s = &mut self.surfaces[si];
                    s.build_gen = next_gen;
                    (!self.pending_auto_iso.contains(&surf_id)).then_some(s.iso)
                };
                if let Some(origin) = pending_origin {
                    self.enqueue_surface_build(si, iso, origin);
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
        Some(removed.label.clone())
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
        let iso = if let Some(s) = self.surfaces.get_mut(surf_idx) {
            if s.appearance.lobe_mode == mode {
                return;
            }
            s.appearance.lobe_mode = mode;
            (!self.pending_auto_iso.contains(&s.id)).then_some(s.iso)
        } else {
            return;
        };
        self.enqueue_surface_build(surf_idx, iso, mol_origin_ang);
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

fn esp_density_source_key(wf: &Wavefunction) -> Option<String> {
    if let Some((idx, dm)) = wf
        .densities
        .iter()
        .enumerate()
        .find(|(_, d)| !d.is_spin && d.label.to_ascii_lowercase().contains("scf"))
    {
        return Some(format!("density:{idx}:{}", dm.label));
    }
    if let Some((idx, dm)) = wf.densities.iter().enumerate().find(|(_, d)| !d.is_spin) {
        return Some(format!("density:{idx}:{}", dm.label));
    }
    wf.has_total_electron_orbitals()
        .then(|| "orbitals:total".to_string())
}

fn short_name(s: &str) -> String {
    s.chars().take(18).collect()
}
