//! Hybrid CPU + GPU double-ended brick queue scheduler for electrostatic potential evaluation.
#![cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]

use crate::app::compute_slot::ComputeDevice;
use crate::chem::esp::{EspBrickScratch, EspEvaluator};
use crate::chem::esp_multipole::brick_pack_points;
use crate::chem::grid::{FieldKind, ScalarGrid};
use crate::chem::orbital_eval::{resolve_threads, EvalControl, GridSpec};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Canonical 64-point spatial brick granularity shared by GPU workgroups and CPU workers.
pub(crate) const HYBRID_CPU_BRICK: usize = 64;

/// Grid x-slab granularity (`4` x-slabs, matching `4×4×4` voxel bricks) shared by GPU and CPU.
const HYBRID_GRID_XBRICK_SLABS: usize = 4;

struct BrickQueueInner {
    front: usize,
    back: usize,
    reclaim: Vec<usize>,
}

/// Thread-safe double-ended brick queue: GPU feeder pops chunks from the front (`take_front`),
/// CPU workers pop single bricks from the back (`take_back`). Any GPU chunk aborted mid-run
/// returns its uncompleted bricks via `return_uncompleted` so CPU workers drain them cleanly.
pub(crate) struct BrickQueue {
    state: Mutex<BrickQueueInner>,
}

impl BrickQueue {
    pub(crate) fn new(total_bricks: usize) -> Self {
        Self {
            state: Mutex::new(BrickQueueInner {
                front: 0,
                back: total_bricks,
                reclaim: Vec::new(),
            }),
        }
    }

    pub(crate) fn take_front(&self, n_bricks: usize) -> Option<Range<usize>> {
        if n_bricks == 0 {
            return None;
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.front >= guard.back {
            return None;
        }
        let take = n_bricks.min(guard.back - guard.front);
        let start = guard.front;
        guard.front += take;
        Some(start..start + take)
    }

    pub(crate) fn take_back(&self) -> Option<usize> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = guard.reclaim.pop() {
            return Some(b);
        }
        if guard.front >= guard.back {
            return None;
        }
        guard.back -= 1;
        Some(guard.back)
    }

    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn return_uncompleted(&self, range: Range<usize>) {
        if range.is_empty() {
            return;
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.reclaim.extend(range);
    }

    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn has_remaining(&self) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.front < guard.back || !guard.reclaim.is_empty()
    }
}

struct BrickProgress {
    counted: Vec<AtomicBool>,
    done: AtomicUsize,
}

impl BrickProgress {
    fn new(total: usize) -> Self {
        Self {
            counted: (0..total).map(|_| AtomicBool::new(false)).collect(),
            done: AtomicUsize::new(0),
        }
    }

    fn record(&self, bricks: Range<usize>, ctrl: &EvalControl, range: (u32, u32)) {
        // A late GPU error can return retired bricks for CPU recomputation.
        let newly_counted = self.counted[bricks]
            .iter()
            .filter(|b| !b.swap(true, Ordering::Relaxed))
            .count();
        if newly_counted == 0 {
            return;
        }
        let done = self.done.fetch_add(newly_counted, Ordering::Relaxed) + newly_counted;
        let start = range.0.min(1000);
        let end = range.1.max(start).min(1000);
        // The caller publishes the endpoint after validation and CPU recovery.
        let span = u64::from(end - start);
        if span == 0 {
            return;
        }
        let elapsed = (done as u64 * span / self.counted.len() as u64).min(span - 1);
        ctrl.advance_progress(start + elapsed as u32);
    }
}

/// Evaluate ESP on `points_bohr` cooperatively across `dev` (when `Some` and `!ctrl.exact`) and
/// CPU worker threads (`max(1, resolve_threads(ctrl.threads) - 1)` with a GPU, or
/// `resolve_threads(ctrl.threads)` without). Returns `None` if cancelled via `ctrl`.
pub(crate) fn eval_esp_points_hybrid(
    dev: Option<&Arc<ComputeDevice>>,
    eval: &Arc<EspEvaluator>,
    points_bohr: &[[f64; 3]],
    ctrl: &EvalControl,
    progress: (u32, u32),
) -> Option<Vec<f32>> {
    if ctrl.is_cancelled() {
        return None;
    }
    let n = points_bohr.len();
    if n == 0 {
        ctrl.advance_progress(progress.1.max(progress.0));
        return Some(Vec::new());
    }

    let (packed_pts, orig_indices) = brick_pack_points(points_bohr);
    let m_packed = packed_pts.len();
    let n_bricks = m_packed.div_ceil(HYBRID_CPU_BRICK);
    let mut sorted_out = vec![0.0f32; m_packed];
    let slots: Vec<Mutex<&mut [f32]>> = sorted_out
        .chunks_mut(HYBRID_CPU_BRICK)
        .map(Mutex::new)
        .collect();

    let queue = BrickQueue::new(n_bricks);
    let cpu_ctx = eval.brick_cpu_ctx(ctrl);
    let brick_progress = BrickProgress::new(n_bricks);
    let cancelled = AtomicBool::new(false);

    #[cfg(feature = "gpu")]
    let use_gpu = dev.filter(|d| !ctrl.exact && !d.has_failed());
    #[cfg(not(feature = "gpu"))]
    let use_gpu: Option<&Arc<ComputeDevice>> = {
        let _ = dev;
        None
    };

    let total_cpu = resolve_threads(ctrl.threads, crate::app::settings::available_cpu_threads());
    let n_cpu_workers = if use_gpu.is_some() {
        total_cpu.saturating_sub(1).max(1)
    } else {
        total_cpu.max(1)
    };

    let drain_cpu = || {
        let mut scratch = EspBrickScratch::new();
        while !cancelled.load(Ordering::Relaxed) {
            if ctrl.is_cancelled() {
                cancelled.store(true, Ordering::Relaxed);
                break;
            }
            let Some(b) = queue.take_back() else {
                break;
            };
            let start = b * HYBRID_CPU_BRICK;
            let end = (start + HYBRID_CPU_BRICK).min(m_packed);
            let brick_pts = &packed_pts[start..end];
            let orig_slice = &orig_indices[start..end];
            let real_len = orig_slice.iter().take_while(|&&oi| oi != u32::MAX).count();
            if real_len > 0 {
                let mut slot = slots[b].lock().unwrap_or_else(|e| e.into_inner());
                eval.eval_packed_point_brick(
                    &cpu_ctx,
                    brick_pts,
                    real_len,
                    &mut slot[..real_len],
                    &mut scratch,
                );
            }
            brick_progress.record(b..b + 1, ctrl, progress);
        }
    };

    std::thread::scope(|s| {
        let start_cpu = || {
            for _ in 0..n_cpu_workers {
                s.spawn(drain_cpu);
            }
        };
        // Recovery tests give the feeder the first claim. There is no wait if preflight fails.
        #[cfg(all(test, feature = "gpu"))]
        let defer_cpu = std::cell::Cell::new(
            use_gpu.is_some_and(|dev| dev.hybrid_after_first_chunk.lock().unwrap().is_some()),
        );
        #[cfg(all(test, feature = "gpu"))]
        if !defer_cpu.get() {
            start_cpu();
        }
        #[cfg(not(all(test, feature = "gpu")))]
        start_cpu();

        #[cfg(feature = "gpu")]
        if let Some(gpu_dev) = use_gpu {
            let gpu_res = crate::gpu::compute::esp::run_hybrid_esp_points_gpu_feeder(
                gpu_dev,
                eval,
                &packed_pts,
                &orig_indices,
                Some(ctrl),
                || queue.has_remaining(),
                |want_bricks| {
                    let claimed = queue.take_front(want_bricks);
                    #[cfg(test)]
                    if claimed.is_some() && defer_cpu.replace(false) {
                        start_cpu();
                    }
                    claimed
                },
                |brick_range, chunk_vals| {
                    for (local_b, b) in brick_range.clone().enumerate() {
                        let c_off = local_b * HYBRID_CPU_BRICK;
                        let c_end = (c_off + HYBRID_CPU_BRICK).min(chunk_vals.len());
                        if c_off < c_end {
                            let mut slot = slots[b].lock().unwrap_or_else(|e| e.into_inner());
                            let copy_len = (c_end - c_off).min(slot.len());
                            slot[..copy_len].copy_from_slice(&chunk_vals[c_off..c_off + copy_len]);
                        }
                    }
                    brick_progress.record(brick_range, ctrl, progress);
                },
                |aborted_range| {
                    queue.return_uncompleted(aborted_range);
                },
            );
            #[cfg(test)]
            if defer_cpu.replace(false) {
                start_cpu();
            }
            match gpu_res {
                Ok(true) => {}
                Ok(false) => {
                    cancelled.store(true, Ordering::Relaxed);
                }
                Err(err) => {
                    if std::env::var("CMDVIEW_COMPUTE_TRACE")
                        .ok()
                        .is_some_and(|v| v == "1" || v == "2")
                    {
                        eprintln!("[compute trace] Hybrid ESP points GPU feeder stopped: {err}");
                    }
                    crate::platform::log_error(&format!(
                        "Hybrid GPU ESP points fallback to CPU workers: {err}"
                    ));
                    // Become an extra CPU worker to drain any reclaimed or remaining bricks.
                    drain_cpu();
                }
            }
        }
    });

    drop(slots);
    if cancelled.load(Ordering::Relaxed) || ctrl.is_cancelled() {
        return None;
    }

    let mut out = vec![0.0f32; n];
    for (sorted_idx, &orig_idx) in orig_indices.iter().enumerate() {
        if orig_idx != u32::MAX {
            out[orig_idx as usize] = sorted_out[sorted_idx];
        }
    }
    ctrl.advance_progress(progress.1.max(progress.0));
    Some(out)
}

/// Evaluate ESP on `spec` cooperatively across `dev` (when `Some` and `!ctrl.exact`) and CPU
/// worker threads using 4-x-slab queue units. Returns `None` if cancelled via `ctrl`.
pub(crate) fn eval_esp_grid_hybrid(
    dev: Option<&Arc<ComputeDevice>>,
    eval: &Arc<EspEvaluator>,
    spec: GridSpec,
    label: String,
    ctrl: &EvalControl,
    progress: (u32, u32),
) -> Option<ScalarGrid> {
    if ctrl.is_cancelled() {
        return None;
    }
    let [nx, ny, nz] = spec.dims;
    let ny_nz = ny.checked_mul(nz)?;
    let total_vox = nx.checked_mul(ny_nz)?;
    if total_vox == 0 {
        ctrl.advance_progress(progress.1.max(progress.0));
        return Some(ScalarGrid::with_range(
            spec.origin,
            spec.axes,
            spec.dims,
            Vec::new(),
            FieldKind::Potential,
            label,
            false,
            0.0,
            0.0,
        ));
    }

    let slab_stride = HYBRID_GRID_XBRICK_SLABS.checked_mul(ny_nz)?;
    let n_xbricks = nx.div_ceil(HYBRID_GRID_XBRICK_SLABS);
    let mut out = vec![0.0f32; total_vox];
    let slots: Vec<Mutex<(&mut [f32], f32, f32)>> = out
        .chunks_mut(slab_stride)
        .map(|s| Mutex::new((s, f32::INFINITY, f32::NEG_INFINITY)))
        .collect();

    let queue = BrickQueue::new(n_xbricks);
    let cpu_ctx = eval.brick_cpu_ctx(ctrl);
    let brick_progress = BrickProgress::new(n_xbricks);
    let cancelled = AtomicBool::new(false);

    #[cfg(feature = "gpu")]
    let use_gpu = dev.filter(|d| !ctrl.exact && !d.has_failed());
    #[cfg(not(feature = "gpu"))]
    let use_gpu: Option<&Arc<ComputeDevice>> = {
        let _ = dev;
        None
    };

    let total_cpu = resolve_threads(ctrl.threads, crate::app::settings::available_cpu_threads());
    let n_cpu_workers = if use_gpu.is_some() {
        total_cpu.saturating_sub(1).max(1)
    } else {
        total_cpu.max(1)
    };

    let drain_cpu = || {
        let mut scratch = EspBrickScratch::new();
        while !cancelled.load(Ordering::Relaxed) {
            if ctrl.is_cancelled() {
                cancelled.store(true, Ordering::Relaxed);
                break;
            }
            let Some(bx) = queue.take_back() else {
                break;
            };
            let mut guard = slots[bx].lock().unwrap_or_else(|e| e.into_inner());
            let (slice_mut, slot_min, slot_max) = &mut *guard;
            match eval.eval_grid_xbrick(&cpu_ctx, &spec, bx, Some(ctrl), slice_mut, &mut scratch) {
                Some((lmin, lmax)) => {
                    *slot_min = lmin;
                    *slot_max = lmax;
                }
                None => {
                    cancelled.store(true, Ordering::Relaxed);
                    break;
                }
            }
            drop(guard);
            brick_progress.record(bx..bx + 1, ctrl, progress);
        }
    };

    std::thread::scope(|s| {
        let start_cpu = || {
            for _ in 0..n_cpu_workers {
                s.spawn(drain_cpu);
            }
        };
        // Recovery tests give the feeder the first claim. There is no wait if preflight fails.
        #[cfg(all(test, feature = "gpu"))]
        let defer_cpu = std::cell::Cell::new(
            use_gpu.is_some_and(|dev| dev.hybrid_after_first_chunk.lock().unwrap().is_some()),
        );
        #[cfg(all(test, feature = "gpu"))]
        if !defer_cpu.get() {
            start_cpu();
        }
        #[cfg(not(all(test, feature = "gpu")))]
        start_cpu();

        #[cfg(feature = "gpu")]
        if let Some(gpu_dev) = use_gpu {
            let gpu_res = crate::gpu::compute::esp::run_hybrid_esp_grid_gpu_feeder(
                gpu_dev,
                eval,
                spec,
                Some(ctrl),
                || queue.has_remaining(),
                |want_xbricks| {
                    let claimed = queue.take_front(want_xbricks);
                    #[cfg(test)]
                    if claimed.is_some() && defer_cpu.replace(false) {
                        start_cpu();
                    }
                    claimed
                },
                |xbrick_range, chunk_vals| {
                    let mut off = 0usize;
                    for bx in xbrick_range.clone() {
                        let mut guard = slots[bx].lock().unwrap_or_else(|e| e.into_inner());
                        let (slice_mut, slot_min, slot_max) = &mut *guard;
                        let len = slice_mut.len().min(chunk_vals.len().saturating_sub(off));
                        let src = &chunk_vals[off..off + len];
                        slice_mut[..len].copy_from_slice(src);
                        let mut lmin = f32::INFINITY;
                        let mut lmax = f32::NEG_INFINITY;
                        for &v in src {
                            if v.is_finite() {
                                lmin = lmin.min(v);
                                lmax = lmax.max(v);
                            }
                        }
                        *slot_min = lmin;
                        *slot_max = lmax;
                        off += len;
                    }
                    brick_progress.record(xbrick_range, ctrl, progress);
                },
                |aborted_range| {
                    queue.return_uncompleted(aborted_range);
                },
            );
            #[cfg(test)]
            if defer_cpu.replace(false) {
                start_cpu();
            }
            match gpu_res {
                Ok(true) => {}
                Ok(false) => {
                    cancelled.store(true, Ordering::Relaxed);
                }
                Err(err) => {
                    if std::env::var("CMDVIEW_COMPUTE_TRACE")
                        .ok()
                        .is_some_and(|v| v == "1" || v == "2")
                    {
                        eprintln!("[compute trace] Hybrid ESP grid GPU feeder stopped: {err}");
                    }
                    crate::platform::log_error(&format!(
                        "Hybrid GPU ESP grid fallback to CPU workers: {err}"
                    ));
                    drain_cpu();
                }
            }
        }
    });

    if cancelled.load(Ordering::Relaxed) || ctrl.is_cancelled() {
        drop(slots);
        return None;
    }

    let mut global_min = f32::INFINITY;
    let mut global_max = f32::NEG_INFINITY;
    for slot in slots {
        let (_, s_min, s_max) = slot.into_inner().unwrap_or_else(|e| e.into_inner());
        global_min = global_min.min(s_min);
        global_max = global_max.max(s_max);
    }
    ctrl.advance_progress(progress.1.max(progress.0));
    Some(ScalarGrid::with_range(
        spec.origin,
        spec.axes,
        spec.dims,
        out,
        FieldKind::Potential,
        label,
        false,
        global_min,
        global_max,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::basis::{
        DensityMatrix, OrbitalOccupationKind, Shell, ShellConvention, Wavefunction,
    };
    use crate::chem::esp::EspEvaluator;
    use crate::chem::orbital_eval::{EvalControl, GridSpec};
    use crate::chem::Atom;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn hybrid_progress_ignores_recomputed_bricks_and_reserves_endpoint() {
        let ctrl = EvalControl::default();
        let progress = BrickProgress::new(4);
        progress.record(0..2, &ctrl, (200, 800));
        progress.record(0..1, &ctrl, (200, 800));
        assert_eq!(ctrl.progress.load(Ordering::Relaxed), 500);
        progress.record(2..4, &ctrl, (200, 800));
        assert_eq!(ctrl.progress.load(Ordering::Relaxed), 799);
    }

    #[test]
    fn hybrid_queue_covers_each_brick_exactly_once() {
        assert_eq!(HYBRID_CPU_BRICK, 64);
        for &n_bricks in &[0usize, 1, 7, 64, 257, 1024] {
            let queue = Arc::new(BrickQueue::new(n_bricks));
            let counts: Arc<Vec<AtomicUsize>> =
                Arc::new((0..n_bricks).map(|_| AtomicUsize::new(0)).collect());

            std::thread::scope(|s| {
                for tid in 0..8usize {
                    let q = Arc::clone(&queue);
                    let c = Arc::clone(&counts);
                    s.spawn(move || {
                        let mut rng = (tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        loop {
                            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                            if (rng & 3) == 0 {
                                std::thread::sleep(Duration::from_micros((rng >> 60) & 7));
                            }
                            if tid < 2 {
                                let step = (((rng >> 32) as usize) % 13) + 1;
                                let Some(range) = q.take_front(step) else {
                                    break;
                                };
                                for idx in range {
                                    c[idx].fetch_add(1, Ordering::Relaxed);
                                }
                            } else {
                                let Some(idx) = q.take_back() else {
                                    break;
                                };
                                c[idx].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    });
                }
            });

            for (i, slot) in counts.iter().enumerate() {
                assert_eq!(
                    slot.load(Ordering::Relaxed),
                    1,
                    "n_bricks={n_bricks}: brick {i} visited {} times (expected 1)",
                    slot.load(Ordering::Relaxed)
                );
            }
        }
    }

    fn make_hybrid_test_wf() -> Wavefunction {
        let c0 = [-0.7, 0.1, 0.0];
        let c1 = [0.8, -0.15, 0.2];
        let shells = vec![
            Shell::new(c0, 0, true, ShellConvention::Fchk, vec![3.2, 0.7], &[0.6, 0.4], true, true),
            Shell::new(c0, 1, true, ShellConvention::Fchk, vec![1.1], &[1.0], true, true),
            Shell::new(c1, 0, true, ShellConvention::Fchk, vec![2.6, 0.55], &[0.65, 0.35], true, true),
            Shell::new(c1, 2, true, ShellConvention::Fchk, vec![0.9], &[1.0], true, true),
        ];
        let nbf: usize = shells.iter().map(Shell::nbf).sum();
        let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
        for i in 0..nbf {
            tri[i * (i + 1) / 2 + i] = 0.35;
            if i > 0 {
                tri[i * (i + 1) / 2 + (i - 1)] = -0.08;
            }
        }
        Wavefunction {
            atoms: vec![
                Atom {
                    s: "C".into(),
                    p: [c0[0] as f32, c0[1] as f32, c0[2] as f32],
                },
                Atom {
                    s: "O".into(),
                    p: [c1[0] as f32, c1[1] as f32, c1[2] as f32],
                },
            ],
            coords_bohr: vec![c0, c1],
            nuclear_charges: vec![6.0, 8.0],
            shells,
            nbf,
            n_alpha: 4,
            n_beta: 4,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: vec![DensityMatrix {
                label: "Total SCF Density".into(),
                is_spin: false,
                lower_tri: tri,
            }],
        }
    }

    #[test]
    fn hybrid_matches_cpu_within_tolerance() {
        let wf = make_hybrid_test_wf();
        let eval = Arc::new(EspEvaluator::new(&wf, &wf.densities[0].lower_tri));
        let pts: Vec<[f64; 3]> = (0..350)
            .map(|i| {
                let t = i as f64 * 0.037;
                [
                    1.9 * t.cos() + 0.25,
                    1.7 * (1.3 * t).sin(),
                    1.5 * (0.7 * t).cos() - 0.15,
                ]
            })
            .collect();
        let spec = GridSpec {
            origin: [-3.0, -3.0, -3.0],
            axes: [[0.55, 0.0, 0.0], [0.0, 0.55, 0.0], [0.0, 0.0, 0.55]],
            dims: [13, 11, 10],
        };
        let ctrl = EvalControl {
            threads: 4,
            ..EvalControl::default()
        };

        // With dev = None, hybrid must match CPU bitwise for both points and grid.
        let cpu_pts = eval
            .eval_points_in_range(&pts, Some(&ctrl), (0, 1000))
            .expect("cpu points");
        let hyb_none_pts =
            eval_esp_points_hybrid(None, &eval, &pts, &ctrl, (0, 1000)).expect("hybrid none pts");
        assert_eq!(hyb_none_pts.len(), cpu_pts.len());
        for (i, (&a, &b)) in hyb_none_pts.iter().zip(cpu_pts.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "dev=None point {i} not bitwise equal: hybrid={a} cpu={b}"
            );
        }

        let cpu_grid = eval
            .eval_on_grid_in_range(spec, "ESP".into(), Some(&ctrl), (0, 1000))
            .expect("cpu grid");
        let hyb_none_grid =
            eval_esp_grid_hybrid(None, &eval, spec, "ESP".into(), &ctrl, (0, 1000))
                .expect("hybrid none grid");
        assert_eq!(hyb_none_grid.dims, cpu_grid.dims);
        assert_eq!(hyb_none_grid.min_val.to_bits(), cpu_grid.min_val.to_bits());
        assert_eq!(hyb_none_grid.max_val.to_bits(), cpu_grid.max_val.to_bits());
        for (i, (&a, &b)) in hyb_none_grid.data.iter().zip(cpu_grid.data.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "dev=None voxel {i} not bitwise equal: hybrid={a} cpu={b}"
            );
        }

        #[cfg(feature = "gpu")]
        {
            use crate::chem::probes::{within_tolerance, ProbeKind};
            use crate::gpu::compute::device::ComputeDevice;

            let allow_sw = crate::app::settings::env_allow_software_gpu();
            if let Ok(dev) = ComputeDevice::open_headless(allow_sw) {
                let hyb_pts = eval_esp_points_hybrid(Some(&dev), &eval, &pts, &ctrl, (0, 1000))
                    .expect("hybrid gpu pts");
                for (i, (&h, &c)) in hyb_pts.iter().zip(cpu_pts.iter()).enumerate() {
                    assert!(
                        within_tolerance(ProbeKind::Esp, h as f64, c as f64),
                        "hybrid GPU+CPU point {i} diverged: hybrid={h} cpu={c}"
                    );
                }

                let hyb_grid = eval_esp_grid_hybrid(
                    Some(&dev),
                    &eval,
                    spec,
                    "ESP".into(),
                    &ctrl,
                    (0, 1000),
                )
                .expect("hybrid gpu grid");
                for (i, (&h, &c)) in hyb_grid.data.iter().zip(cpu_grid.data.iter()).enumerate() {
                    assert!(
                        within_tolerance(ProbeKind::Esp, h as f64, c as f64),
                        "hybrid GPU+CPU voxel {i} diverged: hybrid={h} cpu={c}"
                    );
                }
            }
        }
    }
}
