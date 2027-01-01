//! Screened GPU compute evaluation of molecular orbitals on 3D Bohr grids, validated against CPU f64.

use crate::chem::basis::Wavefunction;
use crate::chem::grid::{FieldKind, ScalarGrid};
use crate::chem::orbital_eval::{eval_orbital_at_point, EvalControl, GridSpec};
use crate::chem::probes::{select_grid_probes, ProbeKind};
use crate::chem::screening::{mo_shell_coeffs, screening_budget, slab_candidates};
use crate::gpu::bytes::slice_as_bytes;
use crate::gpu::compute::device::ComputeDevice;
use crate::gpu::compute::kernels::KernelId;
use crate::gpu::compute::stream::{run_grid_chunks, upload_storage, ComputeTimings, GridJob};
use crate::gpu::compute::validate::preflight_grid;
use crate::gpu::compute::pack_wavefunction_shells;
use std::ops::Range;
use std::time::Instant;

pub(crate) const ORBITAL_WGSL: &str = include_str!("shaders/orbital.wgsl");

// Estimated nanoseconds per voxel for ChunkPlanner chunk 0.
// Calibrated from Mesa llvmpipe --release Fine-grid wall timings divided by a 25.0x HW-GPU factor.
const ORBITAL_SEED_NS_PER_SHELL: f64 = 0.22;
const ORBITAL_SEED_NS_PER_BF: f64 = 0.015;

#[inline]
pub(crate) fn f64_to_f32_down(x: f64) -> f32 {
    if x <= 0.0 || x.is_nan() {
        return 0.0;
    }
    let f = x as f32;
    if (f as f64) > x {
        f32::from_bits(f.to_bits().saturating_sub(1))
    } else {
        f
    }
}

/// Evaluate a single molecular orbital on `spec` using GPU compute x-slabs.
/// Returns `Ok(Some(grid))` on validated success, `Ok(None)` if cancelled, or `Err(reason)` to fall back to CPU.
pub(crate) fn eval_orbital_on_grid_gpu(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    mo_idx: usize,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Result<Option<ScalarGrid>, String> {
    Ok(eval_orbital_on_grid_gpu_inner(dev, wf, mo_idx, spec, label, ctrl, false)?
        .map(|(grid, _)| grid))
}

/// Test/benchmark helper returning both the computed MO grid and `ComputeTimings`.
#[cfg(test)]
pub(crate) fn eval_orbital_on_grid_gpu_with_timings(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    mo_idx: usize,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Result<Option<(ScalarGrid, ComputeTimings)>, String> {
    eval_orbital_on_grid_gpu_inner(dev, wf, mo_idx, spec, label, ctrl, false)
}

/// Test-only helper that dispatches `cs_orbital` with slab and brick screening disabled.
#[cfg(test)]
pub(crate) fn eval_orbital_on_grid_gpu_unscreened(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    mo_idx: usize,
    spec: GridSpec,
    label: String,
) -> Result<Option<ScalarGrid>, String> {
    Ok(eval_orbital_on_grid_gpu_inner(dev, wf, mo_idx, spec, label, None, true)?
        .map(|(grid, _)| grid))
}

fn eval_orbital_on_grid_gpu_inner(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    mo_idx: usize,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
    unscreened: bool,
) -> Result<Option<(ScalarGrid, ComputeTimings)>, String> {
    let total_start = Instant::now();
    let mut timings = ComputeTimings::default();

    let Some(mo) = wf.orbitals.get(mo_idx) else {
        return Err("Invalid MO index".into());
    };
    if mo.coefs.len() != wf.nbf {
        return Err("MO coefficient length mismatch".into());
    }
    let (mut gpu_shells, gpu_prims) = pack_wavefunction_shells(wf)?;
    let g_coeffs = mo_shell_coeffs(wf, mo_idx);
    for (sh, &ga) in gpu_shells.iter_mut().zip(&g_coeffs) {
        sh.bound[0] = ga;
    }
    let n_shells = wf.shells.len() as u32;
    let coefs_f32: Vec<f32> = mo.coefs.iter().map(|&v| v as f32).collect();

    let acc = ctrl.map(|c| c.screening).unwrap_or_default();
    let share_f32 = if n_shells == 0 {
        0.0_f32
    } else {
        let raw = screening_budget(acc, ProbeKind::Orbital) / n_shells as f64;
        f64_to_f32_down(raw)
    };
    let share_bits = if unscreened {
        (-1.0_f32).to_bits()
    } else {
        share_f32.to_bits()
    };

    let compile_start = Instant::now();
    let kernel = dev.kernels.get_checked(dev, KernelId::OrbitalGrid)?;
    timings.kernel_compile = compile_start.elapsed();

    let upload_start = Instant::now();
    let shells_buf = upload_storage(dev, slice_as_bytes(&gpu_shells), "Orbital Shells")?;
    let prims_buf = upload_storage(dev, slice_as_bytes(&gpu_prims), "Orbital Prims")?;
    let coefs_buf = upload_storage(
        dev,
        if coefs_f32.is_empty() {
            slice_as_bytes(&[0.0f32])
        } else {
            slice_as_bytes(&coefs_f32)
        },
        "Orbital Coefs",
    )?;
    timings.upload += upload_start.elapsed();

    let [nx, ny, nz] = spec.dims;
    let mut data = vec![0.0f32; nx * ny * nz];
    let bindings = [
        wgpu::BindGroupEntry {
            binding: 1,
            resource: shells_buf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 2,
            resource: prims_buf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 3,
            resource: coefs_buf.as_entire_binding(),
        },
    ];
    let mut cand_scratch: Vec<u32> = Vec::with_capacity(wf.shells.len() + 1);
    let mut per_chunk = |x_range: Range<usize>| -> Result<Vec<(u32, wgpu::Buffer)>, String> {
        cand_scratch.clear();
        cand_scratch.push(0);
        if unscreened {
            cand_scratch.extend(0..n_shells);
        } else if share_f32 == 0.0 {
            for (i, &ga) in g_coeffs.iter().enumerate() {
                if ga > 0.0 {
                    cand_scratch.push(i as u32);
                }
            }
        } else {
            let cands = slab_candidates(wf, &g_coeffs, &spec, x_range, share_f32 as f64);
            cand_scratch.extend(cands);
        }
        cand_scratch[0] = (cand_scratch.len() - 1) as u32;
        let cand_buf = upload_storage(dev, slice_as_bytes(&cand_scratch), "Orbital Candidates")?;
        Ok(vec![(4, cand_buf)])
    };
    let seed_cost_per_voxel =
        wf.shells.len().max(1) as f64 * ORBITAL_SEED_NS_PER_SHELL
            + wf.nbf as f64 * ORBITAL_SEED_NS_PER_BF;
    let mut job = GridJob {
        dev,
        kernel: &kernel,
        spec,
        bindings: &bindings,
        seed_cost_per_voxel,
        meta: [wf.nbf as u32, 0, share_bits, n_shells],
        meta_flags: 0,
        max_slab_nx: None,
        accumulate: false,
        per_chunk: Some(&mut per_chunk),
    };

    let val_start = Instant::now();
    let cpu_eval = |p: [f64; 3]| eval_orbital_at_point(wf, mo_idx, p, true);
    let probes = select_grid_probes(&spec, &wf.coords_bohr, &cpu_eval, ProbeKind::Orbital);
    preflight_grid(&mut job, &probes, &cpu_eval, ProbeKind::Orbital)?;
    timings.cpu_validation = val_start.elapsed();

    let Some(stats) = run_grid_chunks(&mut job, &mut data, ctrl, (0, nx as u32), &mut timings)?
    else {
        return Ok(None);
    };
    if stats.non_finite > 0 {
        return Err(format!(
            "GPU orbital compute produced {} non-finite values",
            stats.non_finite
        ));
    }

    timings.total = total_start.elapsed();
    timings.trace(dev, "orbital");

    Ok(Some((
        ScalarGrid::with_range(
            spec.origin,
            spec.axes,
            spec.dims,
            data,
            FieldKind::Orbital,
            label,
            false,
            stats.min,
            stats.max,
        ),
        timings,
    )))
}
