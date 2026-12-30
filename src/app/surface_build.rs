//! Single-worker background surface builder with a bounded latest-wins queue.
//!
//! Offloads `suggest_isovalue`, Surface Nets isosurface extraction, trilinear scalar mapping,
//! and automatic percentile color-range computation off the UI thread. At most one build runs
//! in flight globally and at most one pending request is queued per surface.

use crate::chem::grid::{FieldKind, ScalarGrid};
use crate::surface::{extract_surface_meshes_cancelable, sample_mapped_field, LobeMode, SurfaceMesh};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Request submitted to `SurfaceBuilder`.
///
/// Uses `build_gen` because `gen` is a reserved keyword in Rust 2024.
pub(crate) struct SurfaceBuildRequest {
    pub(crate) build_gen: u64,
    pub(crate) surf_idx: usize,
    /// Stable `Surface::id` when non-zero; `0` falls back to keying/matching by `surf_idx`.
    pub(crate) surface_id: usize,
    pub(crate) grid: Arc<ScalarGrid>,
    /// `None` computes `grid.suggest_isovalue().iso` on the worker thread.
    pub(crate) iso: Option<f32>,
    pub(crate) lobe_mode: LobeMode,
    pub(crate) mapped: Option<Arc<ScalarGrid>>,
    pub(crate) map_auto: bool,
    pub(crate) mol_origin_ang: [f32; 3],
}

/// Completed output returned by `SurfaceBuilder::poll`.
pub(crate) struct SurfaceBuildResult {
    pub(crate) build_gen: u64,
    pub(crate) surf_idx: usize,
    pub(crate) surface_id: usize,
    pub(crate) iso: f32,
    pub(crate) meshes: Vec<SurfaceMesh>,
    pub(crate) map_range: Option<(f32, f32)>,
    pub(crate) mol_origin_ang: [f32; 3],
    #[cfg(test)]
    pub(crate) worker_thread_id: std::thread::ThreadId,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum SurfaceKey {
    Id(usize),
    Idx(usize),
}

fn key_for(surface_id: usize, surf_idx: usize) -> SurfaceKey {
    if surface_id != 0 {
        SurfaceKey::Id(surface_id)
    } else {
        SurfaceKey::Idx(surf_idx)
    }
}

struct QueuedRequest {
    key: SurfaceKey,
    token: u64,
    cancel: Arc<AtomicBool>,
    req: SurfaceBuildRequest,
}

struct State {
    next_token: u64,
    #[cfg(test)]
    request_count: u64,
    latest_gen: HashMap<SurfaceKey, u64>,
    latest_token: HashMap<SurfaceKey, u64>,
    queued: VecDeque<QueuedRequest>,
    completed: Vec<SurfaceBuildResult>,
    in_flight: bool,
    in_flight_key: Option<SurfaceKey>,
    in_flight_origin: Option<[f32; 3]>,
    in_flight_cancel: Option<Arc<AtomicBool>>,
    waker: Option<super::events::Waker>,
    shutdown: bool,
}

impl Default for State {
    fn default() -> Self {
        Self {
            next_token: 1,
            #[cfg(test)]
            request_count: 0,
            latest_gen: HashMap::new(),
            latest_token: HashMap::new(),
            queued: VecDeque::new(),
            completed: Vec::new(),
            in_flight: false,
            in_flight_key: None,
            in_flight_origin: None,
            in_flight_cancel: None,
            waker: None,
            shutdown: false,
        }
    }
}

struct Shared {
    state: Mutex<State>,
    work_cv: Condvar,
    #[cfg(test)]
    done_cv: Condvar,
}

/// Single long-lived, lazily spawned surface build worker parked on a `Condvar` when idle.
pub(crate) struct SurfaceBuilder {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}

impl Default for SurfaceBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SurfaceBuilder {
    pub(crate) fn new() -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State::default()),
                work_cv: Condvar::new(),
                #[cfg(test)]
                done_cv: Condvar::new(),
            }),
            worker: None,
        }
    }

    pub(crate) fn set_waker(&mut self, waker: Option<super::events::Waker>) {
        let wake = {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.waker = waker;
            (!state.completed.is_empty())
                .then(|| state.waker.clone())
                .flatten()
        };
        if let Some(w) = wake {
            w.wake_surface_built();
        }
    }

    fn ensure_worker(&mut self) {
        if self.worker.is_some() {
            return;
        }
        let shared = Arc::clone(&self.shared);
        let handle = std::thread::Builder::new()
            .name("cmdview-surface-builder".to_string())
            .spawn(move || worker_main(shared))
            .expect("failed to spawn surface builder thread");
        self.worker = Some(handle);
    }

    /// Submit a build request, replacing any older queued request for the same surface and
    /// cancelling an older in-flight build for that surface between extraction passes.
    pub(crate) fn request(&mut self, req: SurfaceBuildRequest) {
        let key = key_for(req.surface_id, req.surf_idx);
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&prev_gen) = state.latest_gen.get(&key)
                && req.build_gen < prev_gen
            {
                return;
            }
            let token = state.next_token;
            state.next_token = state.next_token.wrapping_add(1).max(1);
            #[cfg(test)]
            {
                state.request_count += 1;
            }
            state.latest_gen.insert(key, req.build_gen);
            state.latest_token.insert(key, token);

            if state.in_flight_key == Some(key)
                && let Some(ref cancel) = state.in_flight_cancel
            {
                cancel.store(true, Ordering::Release);
            }

            state
                .completed
                .retain(|res| key_for(res.surface_id, res.surf_idx) != key);

            let cancel = Arc::new(AtomicBool::new(false));
            let entry = QueuedRequest {
                key,
                token,
                cancel,
                req,
            };
            if let Some(existing) = state.queued.iter_mut().find(|q| q.key == key) {
                existing.cancel.store(true, Ordering::Release);
                *existing = entry;
            } else {
                state.queued.push_back(entry);
            }
        }
        self.ensure_worker();
        self.shared.work_cv.notify_one();
    }

    /// Drain all completed non-superseded build results.
    pub(crate) fn poll(&mut self) -> Vec<SurfaceBuildResult> {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut state.completed)
    }

    /// Total accepted build requests submitted to this builder (tests only).
    #[cfg(test)]
    pub(crate) fn request_count(&self) -> u64 {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.request_count
    }

    /// Number of builds currently executing on the worker thread (`0` or `1`).
    #[allow(dead_code)]
    pub(crate) fn in_flight(&self) -> usize {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        usize::from(state.in_flight)
    }

    /// Number of pending requests currently waiting in the queue (at most one per surface).
    #[allow(dead_code)]
    pub(crate) fn queued(&self) -> usize {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.queued.len()
    }

    /// True if a build is in flight, queued, or has an unpolled completed result.
    pub(crate) fn is_busy(&self) -> bool {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.in_flight || !state.queued.is_empty() || !state.completed.is_empty()
    }

    /// True if a build for this surface is currently in flight, queued, or completed-but-unpolled.
    pub(crate) fn has_pending_for(&self, surface_id: usize, surf_idx: usize) -> bool {
        self.pending_origin_for(surface_id, surf_idx).is_some()
    }

    /// Return the `mol_origin_ang` of an in-flight, queued, or completed-but-unpolled build for this surface.
    pub(crate) fn pending_origin_for(&self, surface_id: usize, surf_idx: usize) -> Option<[f32; 3]> {
        let key = key_for(surface_id, surf_idx);
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(q) = state.queued.iter().find(|q| q.key == key) {
            return Some(q.req.mol_origin_ang);
        }
        if state.in_flight_key == Some(key) {
            return state.in_flight_origin;
        }
        state
            .completed
            .iter()
            .find(|r| key_for(r.surface_id, r.surf_idx) == key)
            .map(|r| r.mol_origin_ang)
    }

    /// Cancel and supersede any queued, in-flight, or unpolled completed build for a surface.
    pub(crate) fn cancel_for(&mut self, surface_id: usize, surf_idx: usize) {
        let key = key_for(surface_id, surf_idx);
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.in_flight_key == Some(key)
            && let Some(ref cancel) = state.in_flight_cancel
        {
            cancel.store(true, Ordering::Release);
        }
        state.queued.retain(|q| {
            if q.key == key {
                q.cancel.store(true, Ordering::Release);
                false
            } else {
                true
            }
        });
        state.latest_token.remove(&key);
        state.latest_gen.remove(&key);
        state
            .completed
            .retain(|res| key_for(res.surface_id, res.surf_idx) != key);
    }

    /// Cancel and discard all queued, in-flight, and unpolled builds.
    pub(crate) fn clear(&mut self) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref cancel) = state.in_flight_cancel {
            cancel.store(true, Ordering::Release);
        }
        for q in state.queued.drain(..) {
            q.cancel.store(true, Ordering::Release);
        }
        state.latest_token.clear();
        state.latest_gen.clear();
        state.completed.clear();
    }

    /// Block until the worker has drained all queued and in-flight work, returning completed results.
    #[cfg(test)]
    pub(crate) fn flush(&mut self) -> Vec<SurfaceBuildResult> {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.in_flight || !state.queued.is_empty() {
            state = self
                .shared
                .done_cv
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
        std::mem::take(&mut state.completed)
    }

    /// Wait until queued and in-flight work finishes without draining `completed` (tests only).
    #[cfg(test)]
    pub(crate) fn wait_until_idle(&self) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.in_flight || !state.queued.is_empty() {
            state = self
                .shared
                .done_cv
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for SurfaceBuilder {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            if let Some(ref cancel) = state.in_flight_cancel {
                cancel.store(true, Ordering::Release);
            }
            for q in state.queued.drain(..) {
                q.cancel.store(true, Ordering::Release);
            }
            state.latest_token.clear();
            state.latest_gen.clear();
            state.completed.clear();
            state.waker = None;
        }
        self.shared.work_cv.notify_all();
        // Detach without joining so dropping on the UI thread never blocks.
        let _ = self.worker.take();
    }
}

fn worker_main(shared: Arc<Shared>) {
    loop {
        let job = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while !state.shutdown && state.queued.is_empty() {
                state = shared
                    .work_cv
                    .wait(state)
                    .unwrap_or_else(|e| e.into_inner());
            }
            if state.shutdown {
                break;
            }
            let Some(job) = state.queued.pop_front() else {
                continue;
            };
            if job.cancel.load(Ordering::Relaxed)
                || state.latest_token.get(&job.key) != Some(&job.token)
            {
                #[cfg(test)]
                if !state.in_flight && state.queued.is_empty() {
                    shared.done_cv.notify_all();
                }
                continue;
            }
            state.in_flight = true;
            state.in_flight_key = Some(job.key);
            state.in_flight_origin = Some(job.req.mol_origin_ang);
            state.in_flight_cancel = Some(Arc::clone(&job.cancel));
            job
        };

        let result = run_build(&job.req, &job.cancel);

        let wake = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut wake = None;
            if let Some(res) = result
                && !state.shutdown
                && !job.cancel.load(Ordering::Relaxed)
                && state.latest_token.get(&job.key) == Some(&job.token)
            {
                state.latest_token.remove(&job.key);
                state
                    .completed
                    .retain(|r| key_for(r.surface_id, r.surf_idx) != job.key);
                state.completed.push(res);
                wake = state.waker.clone();
            }
            state.in_flight = false;
            state.in_flight_key = None;
            state.in_flight_origin = None;
            state.in_flight_cancel = None;
            #[cfg(test)]
            if state.queued.is_empty() {
                shared.done_cv.notify_all();
            }
            wake
        };
        if let Some(waker) = wake {
            waker.wake_surface_built();
        }
    }
}

fn run_build(req: &SurfaceBuildRequest, cancel: &AtomicBool) -> Option<SurfaceBuildResult> {
    let is_cancelled = || cancel.load(Ordering::Relaxed);
    if is_cancelled() {
        return None;
    }
    let iso = match req.iso {
        Some(v) => v,
        None => req.grid.suggest_isovalue().iso,
    };
    if is_cancelled() {
        return None;
    }
    let mut meshes = extract_surface_meshes_cancelable(
        &req.grid,
        iso,
        req.lobe_mode,
        req.mol_origin_ang,
        &is_cancelled,
    )?;
    let mut map_range = None;
    if let Some(ref mapped) = req.mapped {
        if is_cancelled() {
            return None;
        }
        sample_mapped_field(&mut meshes, mapped, req.mol_origin_ang);
        if req.map_auto {
            if is_cancelled() {
                return None;
            }
            map_range = compute_auto_map_range(&meshes, mapped.kind, mapped.native_ev);
        }
    }
    Some(SurfaceBuildResult {
        build_gen: req.build_gen,
        surf_idx: req.surf_idx,
        surface_id: req.surface_id,
        iso,
        meshes,
        map_range,
        mol_origin_ang: req.mol_origin_ang,
        #[cfg(test)]
        worker_thread_id: std::thread::current().id(),
    })
}

/// Compute a visually well-contrasted scalar mapping range using the 5th and 95th percentiles so
/// nuclear cusps do not compress the color gradient.
///
/// For molecular ESP (`FieldKind::Potential` with `!native_ev`) and signed fields, returns symmetric
/// `±max(|p5|, |p95|)` so the neutral midpoint represents zero. For periodic local potentials
/// (`native_ev`, e.g. eV with an arbitrary vacuum reference), preserves asymmetric `(p5, p95)`.
pub(crate) fn compute_auto_map_range(
    meshes: &[SurfaceMesh],
    kind: FieldKind,
    native_ev: bool,
) -> Option<(f32, f32)> {
    const BINS: usize = 4096;
    let mut n = 0usize;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for m in meshes {
        for &v in &m.val {
            if v.is_finite() {
                let vf = v as f64;
                if vf < min_v {
                    min_v = vf;
                }
                if vf > max_v {
                    max_v = vf;
                }
                n += 1;
            }
        }
    }
    if n == 0 {
        return None;
    }
    let span = max_v - min_v;
    let (p05, p95) = if span <= 0.0 || !span.is_finite() {
        (min_v as f32, max_v as f32)
    } else {
        let mut hist = vec![0u64; BINS];
        let inv_span = BINS as f64 / span;
        for m in meshes {
            for &v in &m.val {
                if v.is_finite() {
                    let b = (((v as f64 - min_v) * inv_span) as usize).min(BINS - 1);
                    hist[b] += 1;
                }
            }
        }
        let quantile_bin = |q: f64| -> (usize, u64, u64, u64) {
            let target = ((n as f64 * q) as usize).min(n - 1) as u64;
            let mut cum = 0u64;
            for (b, &count) in hist.iter().enumerate() {
                let next = cum + count;
                if count > 0 && next > target {
                    return (b, target, cum, count);
                }
                cum = next;
            }
            (BINS - 1, target, n.saturating_sub(1) as u64, 1)
        };
        let interp_bin = |(b, target, cum, count): (usize, u64, u64, u64)| -> f32 {
            let frac = ((target as f64 + 0.5 - cum as f64) / count as f64).clamp(0.0, 1.0);
            let val = min_v + ((b as f64 + frac) / BINS as f64) * span;
            val.clamp(min_v, max_v) as f32
        };
        let q05 = quantile_bin(0.05);
        let q95 = quantile_bin(0.95);
        if q05.0 == q95.0 {
            let target_bin = q05.0;
            let mut blo = f64::INFINITY;
            let mut bhi = f64::NEG_INFINITY;
            for m in meshes {
                for &v in &m.val {
                    if v.is_finite() {
                        let vf = v as f64;
                        let b = (((vf - min_v) * inv_span) as usize).min(BINS - 1);
                        if b == target_bin {
                            if vf < blo {
                                blo = vf;
                            }
                            if vf > bhi {
                                bhi = vf;
                            }
                        }
                    }
                }
            }
            if bhi - blo < 1e-6 {
                (blo as f32, bhi as f32)
            } else {
                (interp_bin(q05), interp_bin(q95))
            }
        } else {
            (interp_bin(q05), interp_bin(q95))
        }
    };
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
