//! GPU compute offload for analytic molecular electrostatic potential (ESP) using cached,
//! storage-budget-batched scale-invariant McMurchie-Davidson Hermite pairs (`lo` `l_sum <= 8`,
//! `hi` `9 <= l_sum <= 12`), cross-checked against CPU f64 `EspEvaluator::eval_point`.

use crate::chem::esp::EspEvaluator;
use crate::chem::grid::{FieldKind, ScalarGrid};
use crate::chem::orbital_eval::{voxel_bohr, EvalControl, GridSpec};
use crate::chem::probes::{select_grid_probes, select_point_probes, within_tolerance, ProbeKind};
use crate::gpu::compute::device::ComputeDevice;
use crate::gpu::compute::esp_buffers::EspGpuBuffers;
#[cfg(test)]
pub(crate) use crate::gpu::compute::esp_buffers::hermite_ord;
use crate::gpu::compute::kernels::{Kernel, KernelId};
use crate::gpu::compute::stream::{
    finalize_f64_to_f32, run_grid_chunks_add_f64, run_grid_chunks_permille, run_point_chunks,
    run_point_chunks_add_f64, ComputeTimings, GridJob,
};
use crate::gpu::compute::validate::preflight_grid;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

pub(crate) const ESP_WGSL: &str = include_str!("shaders/esp.wgsl");

struct EspKernels {
    lo: Option<Arc<Kernel>>,
    hi: Option<Arc<Kernel>>,
}

impl EspKernels {
    fn for_batch(&self, hi: bool) -> Result<&Kernel, String> {
        if hi {
            self.hi
                .as_deref()
                .ok_or_else(|| "Missing Esp hi kernel for hi batch".to_string())
        } else {
            self.lo
                .as_deref()
                .ok_or_else(|| "Missing Esp lo kernel for lo batch".to_string())
        }
    }
}

fn compile_needed_kernels(
    dev: &ComputeDevice,
    need_lo: bool,
    need_hi: bool,
    grid: bool,
) -> Result<EspKernels, String> {
    let (lo_id, hi_id) = if grid {
        (KernelId::EspGrid, KernelId::EspGridHi)
    } else {
        (KernelId::EspPoints, KernelId::EspPointsHi)
    };
    let lo = if need_lo {
        Some(dev.kernels.get_checked(dev, lo_id)?)
    } else {
        None
    };
    let hi = if need_hi {
        Some(dev.kernels.get_checked(dev, hi_id)?)
    } else {
        None
    };
    Ok(EspKernels { lo, hi })
}

fn preflight_esp_batches(
    dev: &ComputeDevice,
    kernels: &EspKernels,
    bufs: &EspGpuBuffers,
    eval: &EspEvaluator,
    points_bohr: &[[f64; 3]],
    probe_indices: &[usize],
) -> Result<(), String> {
    if probe_indices.is_empty() {
        return Ok(());
    }
    let mut probe_pts = Vec::with_capacity(probe_indices.len());
    for &idx in probe_indices {
        let Some(&p) = points_bohr.get(idx) else {
            return Err(format!(
                "GPU ESP pre-flight probe index {idx} out of bounds for {} points",
                points_bohr.len()
            ));
        };
        probe_pts.push(p);
    }

    let mut dummy_timings = ComputeTimings::default();
    let probe_out = if bufs.batches.len() == 1 {
        let batch = &bufs.batches[0];
        let kernel = kernels.for_batch(batch.hi)?;
        let bindings = bufs.bindings(batch);
        let mut out = vec![0.0f32; probe_pts.len()];
        if run_point_chunks(
            dev,
            kernel,
            &probe_pts,
            &bindings,
            batch.seed_cost,
            [bufs.n_nuc, 0, batch.range.len() as u32, 1],
            &mut out,
            false,
            None,
            (0, probe_pts.len() as u32),
            &mut dummy_timings,
        )?
        .is_none()
        {
            return Err("GPU ESP pre-flight unexpectedly cancelled".into());
        }
        out
    } else {
        let mut accum: Vec<f64> = probe_pts.iter().map(|&p| eval.eval_nuclear_at(p)).collect();
        for batch in &bufs.batches {
            let kernel = kernels.for_batch(batch.hi)?;
            let bindings = bufs.bindings(batch);
            if run_point_chunks_add_f64(
                dev,
                kernel,
                &probe_pts,
                &bindings,
                batch.seed_cost,
                [bufs.n_nuc, 0, batch.range.len() as u32, 0],
                &mut accum,
                None,
                (0, 1000),
                &mut dummy_timings,
            )?
            .is_none()
            {
                return Err("GPU ESP pre-flight unexpectedly cancelled".into());
            }
        }
        finalize_f64_to_f32(&accum).0
    };

    for (k, &idx) in probe_indices.iter().enumerate() {
        let gpu_v = probe_out[k] as f64;
        let cpu_v = eval.eval_point(probe_pts[k]);
        if !within_tolerance(ProbeKind::Esp, gpu_v, cpu_v) {
            return Err(format!(
                "GPU ESP pre-flight mismatch at probe point {idx}: gpu={gpu_v:.6e}, cpu={cpu_v:.6e}"
            ));
        }
    }
    Ok(())
}

fn esp_batch_progress_ranges(
    batches: &[crate::gpu::compute::esp_buffers::EspPairBatch],
    p0: u32,
    p1: u32,
) -> Vec<(u32, u32)> {
    let p0 = p0.min(1000);
    let p1 = p1.max(p0).min(1000);
    let lo_cost: f64 = batches.iter().filter(|b| !b.hi).map(|b| b.seed_cost).sum();
    let hi_cost: f64 = batches.iter().filter(|b| b.hi).map(|b| b.seed_cost).sum();
    let has_lo = batches.iter().any(|b| !b.hi);
    let has_hi = batches.iter().any(|b| b.hi);
    let (lo_range, hi_range) = match (has_lo, has_hi) {
        // 7:1 lo:hi split maps (150, 950) exactly to lo=150..850 and hi=850..950.
        (true, true) => {
            let split = p0 + ((p1 - p0) * 7) / 8;
            ((p0, split), (split, p1))
        }
        (true, false) => ((p0, p1), (p1, p1)),
        (false, true) => ((p0, p0), (p0, p1)),
        (false, false) => ((p0, p1), (p1, p1)),
    };
    let lo_last = batches.iter().rposition(|b| !b.hi);
    let hi_last = batches.iter().rposition(|b| b.hi);
    let mut lo_cum = 0.0f64;
    let mut hi_cum = 0.0f64;
    batches
        .iter()
        .enumerate()
        .map(|(idx, b)| {
            let (rs, re, total, cum, is_last) = if b.hi {
                (hi_range.0, hi_range.1, hi_cost, &mut hi_cum, hi_last == Some(idx))
            } else {
                (lo_range.0, lo_range.1, lo_cost, &mut lo_cum, lo_last == Some(idx))
            };
            let span = (re - rs) as f64;
            let b_start = if total > 0.0 {
                (rs + ((*cum / total) * span).round() as u32).min(re)
            } else {
                rs
            };
            *cum += b.seed_cost;
            let b_end = if is_last || total <= 0.0 {
                re
            } else {
                (rs + ((*cum / total) * span).round() as u32)
                    .max(b_start)
                    .min(re)
            };
            (b_start, b_end)
        })
        .collect()
}

/// Evaluate ESP at arbitrary Bohr points on GPU using cached, budget-batched Hermite buffers.
/// Single-batch runs write straight to `Vec<f32>` (including the GPU nuclear term). Multi-batch
/// runs seed `f64` nuclear potentials on the host and accumulate each GPU electronic batch in `f64`
/// during readback to avoid `O(B * eps_f32 * |V_nuc|)` drift and `out_buf` re-uploads.
/// Pre-flight probe mismatches return `Err` without marking `dev` failed.
pub(crate) fn eval_esp_points_gpu(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    points_bohr: &[[f64; 3]],
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
) -> Result<Option<Vec<f32>>, String> {
    Ok(eval_esp_points_gpu_inner(dev, eval, points_bohr, ctrl, progress)?.map(|(v, _)| v))
}

/// Test/benchmark helper returning ESP point values together with `ComputeTimings`.
#[cfg(test)]
pub(crate) fn eval_esp_points_gpu_with_timings(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    points_bohr: &[[f64; 3]],
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
) -> Result<Option<(Vec<f32>, ComputeTimings)>, String> {
    eval_esp_points_gpu_inner(dev, eval, points_bohr, ctrl, progress)
}

fn eval_esp_points_gpu_inner(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    points_bohr: &[[f64; 3]],
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
) -> Result<Option<(Vec<f32>, ComputeTimings)>, String> {
    let n = points_bohr.len();
    if n == 0 {
        return Ok(Some((Vec::new(), ComputeTimings::default())));
    }

    let total_start = Instant::now();
    let mut timings = ComputeTimings::default();

    let upload_start = Instant::now();
    let bufs = dev.esp_buffers(eval)?;
    timings.upload += upload_start.elapsed();

    let need_lo = bufs.batches.iter().any(|b| !b.hi);
    let need_hi = bufs.batches.iter().any(|b| b.hi);

    let compile_start = Instant::now();
    let kernels = compile_needed_kernels(dev, need_lo, need_hi, false)?;
    timings.kernel_compile = compile_start.elapsed();

    let val_start = Instant::now();
    let probe_indices = select_point_probes(points_bohr, &eval.nuc_coords);
    preflight_esp_batches(dev, &kernels, &bufs, eval, points_bohr, &probe_indices)?;
    timings.cpu_validation = val_start.elapsed();

    let p0 = progress.0.min(1000);
    let p1 = progress.1.max(p0).min(1000);

    let (out, non_finite) = if bufs.batches.len() == 1 {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let batch = &bufs.batches[0];
        let kernel = kernels.for_batch(batch.hi)?;
        let bindings = bufs.bindings(batch);
        let mut out = vec![0.0f32; n];
        let stats_out = if let Some(c) = ctrl {
            let mut accum = points_bohr
                .iter()
                .map(|&p| eval.eval_nuclear_at(p))
                .collect::<Vec<_>>();
            let Some(s) = run_point_chunks_add_f64(
                dev,
                kernel,
                points_bohr,
                &bindings,
                batch.seed_cost,
                [bufs.n_nuc, 0, batch.range.len() as u32, 0],
                &mut accum,
                Some(c),
                (p0, p1),
                &mut timings,
            )?
            else {
                return Ok(None);
            };
            let (cast_out, fin_stats) = finalize_f64_to_f32(&accum);
            out = cast_out;
            Some(crate::gpu::compute::stream::ReadbackStats {
                min: fin_stats.min,
                max: fin_stats.max,
                non_finite: s.non_finite + fin_stats.non_finite,
            })
        } else {
            run_point_chunks(
                dev,
                kernel,
                points_bohr,
                &bindings,
                batch.seed_cost,
                [bufs.n_nuc, 0, batch.range.len() as u32, 1],
                &mut out,
                false,
                None,
                (0, n as u32),
                &mut timings,
            )?
        };
        let Some(stats) = stats_out else {
            return Ok(None);
        };
        (out, stats.non_finite)
    } else {
        let batch_ranges = esp_batch_progress_ranges(&bufs.batches, p0, p1);
        let mut accum: Vec<f64> = points_bohr
            .iter()
            .map(|&p| eval.eval_nuclear_at(p))
            .collect();
        let mut batch_non_finite = 0usize;

        for (b_idx, batch) in bufs.batches.iter().enumerate() {
            if ctrl.is_some_and(EvalControl::is_cancelled) {
                return Ok(None);
            }
            let (b_start, b_end) = batch_ranges[b_idx];
            let kernel = kernels.for_batch(batch.hi)?;
            let bindings = bufs.bindings(batch);
            let Some(stats) = run_point_chunks_add_f64(
                dev,
                kernel,
                points_bohr,
                &bindings,
                batch.seed_cost,
                [bufs.n_nuc, 0, batch.range.len() as u32, 0],
                &mut accum,
                ctrl,
                (b_start, b_end),
                &mut timings,
            )?
            else {
                return Ok(None);
            };
            batch_non_finite += stats.non_finite;
        }
        let (cast_out, fin_stats) = finalize_f64_to_f32(&accum);
        (cast_out, batch_non_finite + fin_stats.non_finite)
    };

    if non_finite > 0 {
        return Err(format!(
            "GPU ESP compute produced {non_finite} non-finite values"
        ));
    }

    timings.total = total_start.elapsed();
    timings.trace("esp_points");

    Ok(Some((out, timings)))
}

fn preflight_esp_grid_batches(
    dev: &ComputeDevice,
    kernels: &EspKernels,
    bufs: &EspGpuBuffers,
    eval: &EspEvaluator,
    spec: GridSpec,
    probes: &[[usize; 3]],
) -> Result<(), String> {
    if probes.is_empty() {
        return Ok(());
    }
    let cpu_eval = |p: [f64; 3]| eval.eval_point(p);
    if bufs.batches.len() == 1 {
        let batch = &bufs.batches[0];
        let kernel = kernels.for_batch(batch.hi)?;
        let bindings = bufs.bindings(batch);
        let mut job = GridJob {
            dev,
            kernel,
            spec,
            bindings: &bindings,
            seed_cost_per_voxel: batch.seed_cost,
            meta: [bufs.n_nuc, 0, batch.range.len() as u32, 0],
            meta_flags: 1,
            max_slab_nx: None,
            accumulate: false,
            per_chunk: None,
        };
        return preflight_grid(&mut job, probes, &cpu_eval, ProbeKind::Esp);
    }

    let [nx, ny, nz] = spec.dims;
    let mut dummy_timings = ComputeTimings::default();
    for &[pi, pj, pk] in probes {
        if pi >= nx || pj >= ny || pk >= nz {
            return Err(format!(
                "GPU ESP pre-flight probe ({pi},{pj},{pk}) out of bounds for dims {dims:?}",
                dims = spec.dims
            ));
        }
        let origin = voxel_bohr(&spec, pi, pj, pk);
        let brick_spec = GridSpec {
            origin,
            axes: spec.axes,
            dims: [1, 1, 1],
        };
        let mut accum = [eval.eval_nuclear_at(origin)];
        for batch in &bufs.batches {
            let kernel = kernels.for_batch(batch.hi)?;
            let bindings = bufs.bindings(batch);
            let mut brick_job = GridJob {
                dev,
                kernel,
                spec: brick_spec,
                bindings: &bindings,
                seed_cost_per_voxel: batch.seed_cost,
                meta: [bufs.n_nuc, 0, batch.range.len() as u32, 0],
                meta_flags: 0,
                max_slab_nx: None,
                accumulate: false,
                per_chunk: None,
            };
            if run_grid_chunks_add_f64(
                &mut brick_job,
                &mut accum,
                None,
                (0, 1000),
                &mut dummy_timings,
            )?
            .is_none()
            {
                return Err(format!(
                    "GPU ESP pre-flight unexpectedly cancelled at probe ({pi},{pj},{pk})"
                ));
            }
        }
        let gpu_v = finalize_f64_to_f32(&accum).0[0] as f64;
        let cpu_v = cpu_eval(origin);
        if !within_tolerance(ProbeKind::Esp, gpu_v, cpu_v) {
            return Err(format!(
                "GPU ESP pre-flight mismatch at probe ({pi},{pj},{pk}): gpu={gpu_v:.6e}, cpu={cpu_v:.6e}"
            ));
        }
    }
    Ok(())
}

/// Evaluate ESP on a coordinate-free 3D Bohr grid using cached, budget-batched Hermite buffers
/// (`EspGrid` `4x4x4` for `l_sum <= 8`, `EspGridHi` `4x4x2` for `9 <= l_sum <= 12`).
/// Single-batch runs write straight to `Vec<f32>` (including the GPU nuclear term). Multi-batch
/// runs seed `f64` nuclear potentials on the host and accumulate each GPU electronic batch in `f64`
/// during readback to avoid `O(B * eps_f32 * |V_nuc|)` drift and `out_buf` re-uploads.
/// Pre-flight probe mismatches return `Err` without marking `dev` failed.
pub(crate) fn eval_esp_grid_gpu(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
) -> Result<Option<ScalarGrid>, String> {
    Ok(eval_esp_grid_gpu_inner(dev, eval, spec, label, ctrl, progress)?.map(|(g, _)| g))
}

/// Test/benchmark helper returning the computed ESP grid together with `ComputeTimings`.
#[cfg(test)]
pub(crate) fn eval_esp_grid_gpu_with_timings(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
) -> Result<Option<(ScalarGrid, ComputeTimings)>, String> {
    eval_esp_grid_gpu_inner(dev, eval, spec, label, ctrl, progress)
}

fn eval_esp_grid_gpu_inner(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
) -> Result<Option<(ScalarGrid, ComputeTimings)>, String> {
    let [nx, ny, nz] = spec.dims;
    let slab_vox = ny.checked_mul(nz).ok_or("Grid slab size overflow")?;
    let total_vox = nx.checked_mul(slab_vox).ok_or("Grid size overflow")?;
    if total_vox == 0 {
        return Ok(Some((
            ScalarGrid::with_range(
                spec.origin,
                spec.axes,
                spec.dims,
                Vec::new(),
                FieldKind::Potential,
                label,
                false,
                0.0,
                0.0,
            ),
            ComputeTimings::default(),
        )));
    }
    if ctrl.is_some_and(EvalControl::is_cancelled) {
        return Ok(None);
    }

    let total_start = Instant::now();
    let mut timings = ComputeTimings::default();

    let upload_start = Instant::now();
    let bufs = dev.esp_buffers(eval)?;
    timings.upload += upload_start.elapsed();

    let need_lo = bufs.batches.iter().any(|b| !b.hi);
    let need_hi = bufs.batches.iter().any(|b| b.hi);

    let compile_start = Instant::now();
    let kernels = compile_needed_kernels(dev, need_lo, need_hi, true)?;
    timings.kernel_compile = compile_start.elapsed();

    let val_start = Instant::now();
    let cpu_eval = |p: [f64; 3]| eval.eval_point(p);
    let probes = select_grid_probes(&spec, &eval.nuc_coords, &cpu_eval, ProbeKind::Esp);
    preflight_esp_grid_batches(dev, &kernels, &bufs, eval, spec, &probes)?;
    timings.cpu_validation = val_start.elapsed();

    let p0 = progress.0.min(1000);
    let p1 = progress.1.max(p0).min(1000);

    let (data, min_val, max_val, non_finite) = if bufs.batches.len() == 1 {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let batch = &bufs.batches[0];
        let kernel = kernels.for_batch(batch.hi)?;
        let bindings = bufs.bindings(batch);
        let mut data = vec![0.0f32; total_vox];
        let mut job = GridJob {
            dev,
            kernel,
            spec,
            bindings: &bindings,
            seed_cost_per_voxel: batch.seed_cost,
            meta: [bufs.n_nuc, 0, batch.range.len() as u32, 0],
            meta_flags: 1,
            max_slab_nx: None,
            accumulate: false,
            per_chunk: None,
        };
        let Some(stats) =
            run_grid_chunks_permille(&mut job, &mut data, ctrl, (p0, p1), &mut timings)?
        else {
            return Ok(None);
        };
        (data, stats.min, stats.max, stats.non_finite)
    } else {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let mut accum = vec![0.0f64; total_vox];
        for i in 0..nx {
            if ctrl.is_some_and(EvalControl::is_cancelled) {
                return Ok(None);
            }
            let base_i = i * slab_vox;
            for j in 0..ny {
                let base_ij = base_i + j * nz;
                for k in 0..nz {
                    accum[base_ij + k] = eval.eval_nuclear_at(voxel_bohr(&spec, i, j, k));
                }
            }
        }

        let batch_ranges = esp_batch_progress_ranges(&bufs.batches, p0, p1);
        let mut batch_non_finite = 0usize;

        for (b_idx, batch) in bufs.batches.iter().enumerate() {
            if ctrl.is_some_and(EvalControl::is_cancelled) {
                return Ok(None);
            }
            let (b_start, b_end) = batch_ranges[b_idx];
            let kernel = kernels.for_batch(batch.hi)?;
            let bindings = bufs.bindings(batch);
            let mut job = GridJob {
                dev,
                kernel,
                spec,
                bindings: &bindings,
                seed_cost_per_voxel: batch.seed_cost,
                meta: [bufs.n_nuc, 0, batch.range.len() as u32, 0],
                meta_flags: 0,
                max_slab_nx: None,
                accumulate: false,
                per_chunk: None,
            };
            let Some(stats) = run_grid_chunks_add_f64(
                &mut job,
                &mut accum,
                ctrl,
                (b_start, b_end),
                &mut timings,
            )?
            else {
                return Ok(None);
            };
            batch_non_finite += stats.non_finite;
        }
        let (cast_out, fin_stats) = finalize_f64_to_f32(&accum);
        (
            cast_out,
            fin_stats.min,
            fin_stats.max,
            batch_non_finite + fin_stats.non_finite,
        )
    };

    if non_finite > 0 {
        return Err(format!(
            "GPU ESP grid compute produced {non_finite} non-finite values"
        ));
    }

    timings.total = total_start.elapsed();
    timings.trace("esp_grid");

    Ok(Some((
        ScalarGrid::with_range(
            spec.origin,
            spec.axes,
            spec.dims,
            data,
            FieldKind::Potential,
            label,
            false,
            min_val,
            max_val,
        ),
        timings,
    )))
}

/// Benchmark helper dispatching only `lo` (`hi = false`) or `hi` (`hi = true`) cached ESP batches
/// on `points_bohr` without pre-flight validation, returning `(n_pairs, n_terms, ComputeTimings)`.
#[cfg(test)]
pub(crate) fn bench_esp_variant_points(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    points_bohr: &[[f64; 3]],
    hi: bool,
) -> Result<(usize, usize, ComputeTimings), String> {
    let bufs = dev.esp_buffers(eval)?;
    let kernel = dev.kernels.get_checked(
        dev,
        if hi {
            KernelId::EspPointsHi
        } else {
            KernelId::EspPoints
        },
    )?;
    let mut timings = ComputeTimings::default();
    let mut out = vec![0.0f32; points_bohr.len()];
    let mut n_pairs = 0usize;
    let mut n_terms = 0usize;
    for batch in bufs.batches.iter().filter(|b| b.hi == hi) {
        let bindings = bufs.bindings(batch);
        let inc_nuc = u32::from(n_pairs == 0);
        run_point_chunks(
            dev,
            &kernel,
            points_bohr,
            &bindings,
            batch.seed_cost,
            [bufs.n_nuc, 0, batch.range.len() as u32, inc_nuc],
            &mut out,
            n_pairs > 0,
            None,
            (0, points_bohr.len() as u32),
            &mut timings,
        )?
        .ok_or_else(|| "ESP benchmark unexpectedly cancelled".to_string())?;
        n_pairs += batch.range.len();
        n_terms += eval.pairs[batch.range.clone()]
            .iter()
            .map(|p| p.term_count as usize)
            .sum::<usize>();
    }
    Ok((n_pairs, n_terms, timings))
}

/// Benchmark helper dispatching only `lo` (`hi = false`) or `hi` (`hi = true`) cached ESP batches
/// on `spec` without pre-flight validation, returning `(n_pairs, n_terms, ComputeTimings)`.
#[cfg(test)]
pub(crate) fn bench_esp_variant_grid(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    spec: GridSpec,
    hi: bool,
) -> Result<(usize, usize, ComputeTimings), String> {
    let bufs = dev.esp_buffers(eval)?;
    let kernel = dev.kernels.get_checked(
        dev,
        if hi {
            KernelId::EspGridHi
        } else {
            KernelId::EspGrid
        },
    )?;
    let total_vox = spec.dims[0] * spec.dims[1] * spec.dims[2];
    let mut timings = ComputeTimings::default();
    let mut out = vec![0.0f32; total_vox];
    let mut n_pairs = 0usize;
    let mut n_terms = 0usize;
    for batch in bufs.batches.iter().filter(|b| b.hi == hi) {
        let bindings = bufs.bindings(batch);
        let inc_nuc = u32::from(n_pairs == 0);
        let mut job = GridJob {
            dev,
            kernel: &kernel,
            spec,
            bindings: &bindings,
            seed_cost_per_voxel: batch.seed_cost,
            meta: [bufs.n_nuc, 0, batch.range.len() as u32, 0],
            meta_flags: inc_nuc,
            max_slab_nx: None,
            accumulate: n_pairs > 0,
            per_chunk: None,
        };
        run_grid_chunks_permille(&mut job, &mut out, None, (0, 1000), &mut timings)?
            .ok_or_else(|| "ESP grid benchmark unexpectedly cancelled".to_string())?;
        n_pairs += batch.range.len();
        n_terms += eval.pairs[batch.range.clone()]
            .iter()
            .map(|p| p.term_count as usize)
            .sum::<usize>();
    }
    Ok((n_pairs, n_terms, timings))
}

/// Evaluate ESP on GPU for an explicit half-open `pair_range` without pre-flight validation.
/// Returns `v_nuc - v_elec` when `include_nuclear` is true, or `-v_elec` when false
/// (matching `-eval.eval_pair_at(k, p)` for single-pair range `k..(k + 1)`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn eval_esp_pair_range_gpu(
    dev: &ComputeDevice,
    eval: &EspEvaluator,
    points_bohr: &[[f64; 3]],
    pair_range: Range<usize>,
    include_nuclear: bool,
) -> Result<Vec<f32>, String> {
    let n = points_bohr.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if pair_range.start > pair_range.end || pair_range.end > eval.pairs.len() {
        return Err(format!(
            "ESP pair_range {pair_range:?} out of bounds for {} pairs",
            eval.pairs.len()
        ));
    }
    if pair_range.is_empty() && !include_nuclear {
        return Ok(vec![0.0; n]);
    }

    let bufs = EspGpuBuffers::build(dev, eval)?;
    let mut active_batches = Vec::new();
    for (b_idx, batch) in bufs.batches.iter().enumerate() {
        let sub_start = pair_range.start.max(batch.range.start);
        let sub_end = pair_range.end.min(batch.range.end);
        if sub_start < sub_end {
            active_batches.push((
                b_idx,
                (sub_start - batch.range.start) as u32,
                (sub_end - batch.range.start) as u32,
            ));
        }
    }
    if active_batches.is_empty() && include_nuclear {
        active_batches.push((0, 0, 0));
    }

    let need_lo = active_batches.iter().any(|&(bi, _, _)| !bufs.batches[bi].hi);
    let need_hi = active_batches.iter().any(|&(bi, _, _)| bufs.batches[bi].hi);
    let kernels = compile_needed_kernels(dev, need_lo, need_hi, false)?;

    let mut timings = ComputeTimings::default();
    let (out, non_finite) = if active_batches.len() == 1 {
        let (b_idx, local_start, local_end) = active_batches[0];
        let batch = &bufs.batches[b_idx];
        let kernel = kernels.for_batch(batch.hi)?;
        let bindings = bufs.bindings(batch);
        let mut out = vec![0.0f32; n];
        let stats = run_point_chunks(
            dev,
            kernel,
            points_bohr,
            &bindings,
            batch.seed_cost,
            [bufs.n_nuc, local_start, local_end, u32::from(include_nuclear)],
            &mut out,
            false,
            None,
            (0, n as u32),
            &mut timings,
        )?
        .ok_or_else(|| "ESP pair-range evaluation unexpectedly cancelled".to_string())?;
        (out, stats.non_finite)
    } else {
        let mut accum: Vec<f64> = if include_nuclear {
            points_bohr.iter().map(|&p| eval.eval_nuclear_at(p)).collect()
        } else {
            vec![0.0; n]
        };
        let mut batch_non_finite = 0usize;
        for &(b_idx, local_start, local_end) in &active_batches {
            let batch = &bufs.batches[b_idx];
            let kernel = kernels.for_batch(batch.hi)?;
            let bindings = bufs.bindings(batch);
            let stats = run_point_chunks_add_f64(
                dev,
                kernel,
                points_bohr,
                &bindings,
                batch.seed_cost,
                [bufs.n_nuc, local_start, local_end, 0],
                &mut accum,
                None,
                (0, 1000),
                &mut timings,
            )?
            .ok_or_else(|| "ESP pair-range evaluation unexpectedly cancelled".to_string())?;
            batch_non_finite += stats.non_finite;
        }
        let (cast_out, fin_stats) = finalize_f64_to_f32(&accum);
        (cast_out, batch_non_finite + fin_stats.non_finite)
    };
    if non_finite > 0 {
        return Err(format!(
            "GPU ESP pair-range compute produced {non_finite} non-finite values"
        ));
    }
    Ok(out)
}
