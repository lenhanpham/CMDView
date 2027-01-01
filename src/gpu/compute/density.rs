//! Screened GPU compute evaluation of electron/spin densities (orbital sum and lower-triangular density matrix),
//! cross-checked against CPU f64 reference with automatic fallback.

use crate::chem::basis::{OrbitalOccupationKind, Spin, Wavefunction};
use crate::chem::grid::{FieldKind, ScalarGrid};
use crate::chem::orbital_eval::{eval_density_matrix_at_point, EvalControl, GridSpec};
use crate::chem::probes::{select_grid_probes, ProbeKind};
use crate::chem::screening::{
    f64_to_f32_up, matrix_shell_coeffs, orbital_density_shell_coeffs, screening_budget,
    shell_pair_pmax, slab_candidates,
};
use crate::gpu::bytes::slice_as_bytes;
use crate::gpu::compute::device::ComputeDevice;
use crate::gpu::compute::kernels::KernelId;
use crate::gpu::compute::orbitals::f64_to_f32_down;
use crate::gpu::compute::stream::{
    fits_storage, run_grid_chunks, run_grid_chunks_permille, upload_storage, ComputeTimings,
    GridJob, ReadbackStats, MAX_GRID_CHUNK_BYTES,
};
use crate::gpu::compute::validate::preflight_grid;
use crate::gpu::compute::pack_wavefunction_shells;
use std::ops::Range;
use std::time::Instant;

pub(crate) const DENSITY_WGSL: &str = include_str!("shaders/density.wgsl");

const OCC_BLOCK: usize = 16;

// Estimated nanoseconds per voxel for ChunkPlanner chunk 0.
// Calibrated from Mesa llvmpipe --release Fine-grid wall timings divided by a 25.0x HW-GPU factor.
const DENSITY_ORB_SEED_NS_PER_OCC_SHELL: f64 = 0.12;
const DENSITY_DM_SEED_NS_PER_SHELL_PAIR: f64 = 0.12;

/// Choose an orbital batch size fitting `n_occ * nbf * 4` bytes within `budget`.
/// Uses a multiple of `OCC_BLOCK` (16) whenever at least 16 orbitals fit, or `1..16` otherwise;
/// returns `Err` if even a single orbital (padded to 16 bytes) exceeds `budget`.
pub(crate) fn orbital_batch_size(n_occ: usize, nbf: usize, budget: u64) -> Result<usize, String> {
    let bytes_per_orb = (nbf as u64)
        .checked_mul(4)
        .ok_or("Orbital coefficient buffer size overflow")?;
    fits_storage(bytes_per_orb.max(16), budget)?;
    let full_bytes = (n_occ as u64)
        .checked_mul(bytes_per_orb)
        .ok_or("Orbital coefficient buffer size overflow")?;
    if fits_storage(full_bytes.max(16), budget).is_ok() {
        return Ok(n_occ);
    }
    let max_fit = (budget / bytes_per_orb) as usize;
    if max_fit >= OCC_BLOCK {
        Ok((max_fit / OCC_BLOCK) * OCC_BLOCK)
    } else {
        Ok(max_fit.max(1))
    }
}

/// Exact CPU `f64` reference evaluating only the given `(orbital_index, weight)` subset at `p`.
fn eval_orbital_subset_at_point(
    wf: &Wavefunction,
    occ_pairs: &[(usize, f64)],
    p: [f64; 3],
) -> f64 {
    let mut active: Vec<(usize, f64)> = Vec::with_capacity(wf.nbf);
    let mut buf = [0.0f64; 28];
    let mut off = 0usize;
    for sh in &wf.shells {
        let dx = p[0] - sh.center[0];
        let dy = p[1] - sh.center[1];
        let dz = p[2] - sh.center[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        let n = sh.nbf();
        sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
        for (m, &val) in buf.iter().enumerate().take(n) {
            active.push((off + m, val));
        }
        off += n;
    }
    if active.is_empty() {
        return 0.0;
    }
    let mut rho = 0.0;
    for &(mo_idx, w) in occ_pairs {
        let o = &wf.orbitals[mo_idx];
        let mut psi = 0.0;
        for &(idx, val) in &active {
            psi += o.coefs[idx] * val;
        }
        rho += w * psi * psi;
    }
    rho
}

/// Evaluate electron (`spin_diff = false`) or spin (`spin_diff = true`) density from occupied orbitals on GPU.
/// Spin density forms `P_s = P_alpha - P_beta` in `f64` and dispatches the density-matrix kernel to avoid `f32` cancellation.
pub(crate) fn eval_density_from_orbitals_gpu(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    spin_diff: bool,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Result<Option<ScalarGrid>, String> {
    if spin_diff {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let Some(p_s) = wf.density_from_orbitals_ctrl_range(true, ctrl, (0, 150)) else {
            return Ok(None);
        };
        return eval_density_matrix_gpu_with_progress(
            dev,
            wf,
            &p_s,
            FieldKind::SpinDensity,
            spec,
            label,
            ctrl,
            (150, 1000),
        );
    }
    Ok(eval_density_from_orbitals_sum_gpu(dev, wf, false, spec, label, ctrl)?
        .map(|(grid, _)| grid))
}

/// Test/benchmark helper returning electron or spin density together with `ComputeTimings`.
#[cfg(test)]
pub(crate) fn eval_density_from_orbitals_gpu_with_timings(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    spin_diff: bool,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Result<Option<(ScalarGrid, ComputeTimings)>, String> {
    if spin_diff {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let Some(p_s) = wf.density_from_orbitals_ctrl_range(true, ctrl, (0, 150)) else {
            return Ok(None);
        };
        return Ok(eval_density_matrix_gpu_inner(
            dev,
            wf,
            &p_s,
            FieldKind::SpinDensity,
            spec,
            label,
            ctrl,
            (150, 1000),
            false,
            false,
            None,
        )?
        .map(|(grid, _, _, _, timings)| (grid, timings)));
    }
    eval_density_from_orbitals_sum_gpu(dev, wf, false, spec, label, ctrl)
}

/// Legacy `f32` orbital-sum spin-density GPU kernel retained solely for test parity comparisons.
#[cfg(test)]
pub(crate) fn eval_spin_density_orbital_sum_legacy_gpu(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Result<Option<ScalarGrid>, String> {
    Ok(eval_density_from_orbitals_sum_gpu(dev, wf, true, spec, label, ctrl)?
        .map(|(grid, _)| grid))
}

fn eval_density_from_orbitals_sum_gpu(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    spin_diff: bool,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Result<Option<(ScalarGrid, ComputeTimings)>, String> {
    if !spin_diff && !wf.has_total_electron_orbitals() {
        return Ok(None);
    }
    let total_start = Instant::now();
    let mut timings = ComputeTimings::default();

    let mut occ_pairs: Vec<(usize, f64)> = Vec::new();
    for (idx, o) in wf.orbitals.iter().enumerate() {
        if o.occ.abs() <= 1e-10 || o.coefs.len() != wf.nbf {
            continue;
        }
        let w = if wf.occ_kind == OrbitalOccupationKind::SpinDensity {
            o.occ
        } else if spin_diff {
            match o.spin {
                Spin::Alpha => o.occ,
                Spin::Beta => -o.occ,
            }
        } else {
            o.occ
        };
        occ_pairs.push((idx, w));
    }

    let kind = if spin_diff {
        FieldKind::SpinDensity
    } else {
        FieldKind::Density
    };
    let n_occ = occ_pairs.len();
    let [nx, ny, nz] = spec.dims;
    if n_occ == 0 || wf.nbf == 0 {
        return Ok(Some((
            ScalarGrid::with_range(
                spec.origin,
                spec.axes,
                spec.dims,
                vec![0.0; nx * ny * nz],
                kind,
                label,
                false,
                0.0,
                0.0,
            ),
            timings,
        )));
    }

    let batch_occ = orbital_batch_size(n_occ, wf.nbf, dev.storage_budget())?;
    let n_batches = n_occ.div_ceil(batch_occ);
    let (mut gpu_shells, gpu_prims) = pack_wavefunction_shells(wf)?;
    let n_shells = wf.shells.len() as u32;

    let acc = ctrl.map(|c| c.screening).unwrap_or_default();
    let share_f32 = if n_shells == 0 {
        0.0_f32
    } else {
        let raw = screening_budget(acc, ProbeKind::Density) / (n_batches as f64 * n_shells as f64);
        f64_to_f32_down(raw)
    };

    let compile_start = Instant::now();
    let kernel = dev.kernels.get_checked(dev, KernelId::DensityOrbitalsGrid)?;
    timings.kernel_compile = compile_start.elapsed();

    let upload_start = Instant::now();
    let prims_buf = upload_storage(dev, slice_as_bytes(&gpu_prims), "Density Prims")?;
    timings.upload += upload_start.elapsed();

    let mut data = vec![0.0f32; nx * ny * nz];
    let mut final_stats = ReadbackStats::default();
    let mut batch_coefs: Vec<f32> = Vec::with_capacity(batch_occ * wf.nbf);
    let mut batch_weights: Vec<f32> = Vec::with_capacity(batch_occ);
    let mut cand_scratch: Vec<u32> = Vec::with_capacity(wf.shells.len() + 1);
    let total_progress = (n_batches * nx) as u32;

    for b in 0..n_batches {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let start = b * batch_occ;
        let end = (start + batch_occ).min(n_occ);
        let batch_pairs = &occ_pairs[start..end];

        let g_coeffs = orbital_density_shell_coeffs(wf, batch_pairs);
        for (sh, &ga) in gpu_shells.iter_mut().zip(&g_coeffs) {
            sh.bound[0] = ga;
        }
        batch_coefs.clear();
        batch_weights.clear();
        for &(mo_idx, w) in batch_pairs {
            batch_weights.push(w as f32);
            batch_coefs.extend(wf.orbitals[mo_idx].coefs.iter().map(|&c| c as f32));
        }

        let upload_start = Instant::now();
        let shells_buf = upload_storage(dev, slice_as_bytes(&gpu_shells), "Density Shells")?;
        let coefs_buf = upload_storage(dev, slice_as_bytes(&batch_coefs), "Density Orbital Coefs")?;
        let weights_buf = upload_storage(
            dev,
            slice_as_bytes(&batch_weights),
            "Density Orbital Weights",
        )?;
        timings.upload += upload_start.elapsed();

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
            wgpu::BindGroupEntry {
                binding: 4,
                resource: weights_buf.as_entire_binding(),
            },
        ];
        let mut per_chunk = |x_range: Range<usize>| -> Result<Vec<(u32, wgpu::Buffer)>, String> {
            cand_scratch.clear();
            cand_scratch.push(0);
            if share_f32 == 0.0 {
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
            let cand_buf =
                upload_storage(dev, slice_as_bytes(&cand_scratch), "Density Candidates")?;
            Ok(vec![(6, cand_buf)])
        };

        let seed_cost_per_voxel = (batch_pairs.len().max(1) as f64)
            * (wf.shells.len().max(1) as f64 * DENSITY_ORB_SEED_NS_PER_OCC_SHELL);
        let mut job = GridJob {
            dev,
            kernel: &kernel,
            spec,
            bindings: &bindings,
            seed_cost_per_voxel,
            meta: [
                wf.nbf as u32,
                batch_pairs.len() as u32,
                share_f32.to_bits(),
                n_shells,
            ],
            meta_flags: 0,
            max_slab_nx: None,
            accumulate: b > 0,
            per_chunk: Some(&mut per_chunk),
        };

        let val_start = Instant::now();
        let cpu_eval = |p: [f64; 3]| eval_orbital_subset_at_point(wf, batch_pairs, p);
        let probes = select_grid_probes(&spec, &wf.coords_bohr, &cpu_eval, ProbeKind::Density);
        preflight_grid(&mut job, &probes, &cpu_eval, ProbeKind::Density)?;
        timings.cpu_validation += val_start.elapsed();

        let Some(stats) = run_grid_chunks(
            &mut job,
            &mut data,
            ctrl,
            ((b * nx) as u32, total_progress),
            &mut timings,
        )?
        else {
            return Ok(None);
        };
        if stats.non_finite > 0 {
            return Err(format!(
                "GPU density compute produced {} non-finite values",
                stats.non_finite
            ));
        }
        final_stats = stats;
    }

    timings.total = total_start.elapsed();
    timings.trace(dev, "density_orbitals");

    Ok(Some((
        ScalarGrid::with_range(
            spec.origin,
            spec.axes,
            spec.dims,
            data,
            kind,
            label,
            false,
            final_stats.min,
            final_stats.max,
        ),
        timings,
    )))
}

const DM_FLAG_LOCAL_MATRIX: u32 = 1 << 1;
const DM_FLAG_STATS: u32 = 1 << 2;

/// Retained shell/pair counters and actual per-chunk slab candidate counts read back from
/// `cs_density_matrix` in test/benchmark builds.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DensityMatrixStats {
    pub(crate) bricks: u32,
    pub(crate) retained_shells: u32,
    pub(crate) near_pairs: u32,
    pub(crate) retained_pairs: u32,
    pub(crate) used_local_matrix: bool,
    pub(crate) chunk_count: u32,
    pub(crate) total_chunk_cands: u64,
}

/// Gather the packed lower-triangular sub-matrix, local basis offsets, and shell-pair `pmax`
/// restricted to the candidate shell indices `cands`.
pub(crate) fn gather_local_matrix(
    wf: &Wavefunction,
    lower_tri: &[f64],
    cands: &[u32],
) -> (Vec<f32>, Vec<u32>, Vec<f32>) {
    let mut global_offs = Vec::with_capacity(wf.shells.len());
    let mut g_acc = 0usize;
    for sh in &wf.shells {
        global_offs.push(g_acc);
        g_acc += sh.nbf();
    }

    let mut bf_offs = Vec::with_capacity(cands.len());
    let mut local_nbf = 0usize;
    for &si in cands {
        bf_offs.push(local_nbf as u32);
        local_nbf += wf.shells[si as usize].nbf();
    }

    let mut local_tri = vec![0.0_f32; local_nbf * (local_nbf + 1) / 2];
    let mut local_pmax = vec![0.0_f32; cands.len() * (cands.len() + 1) / 2];

    for (ca, &sa_u32) in cands.iter().enumerate() {
        let sa = sa_u32 as usize;
        let ga = global_offs[sa];
        let na = wf.shells[sa].nbf();
        let la = bf_offs[ca] as usize;
        for (cb, &sb_u32) in cands.iter().enumerate().take(ca + 1) {
            let sb = sb_u32 as usize;
            let gb = global_offs[sb];
            let nb = wf.shells[sb].nbf();
            let lb = bf_offs[cb] as usize;
            let mut pmax_ab = 0.0_f64;
            for i in 0..na {
                let g_mu = ga + i;
                let l_mu = la + i;
                let l_row = l_mu * (l_mu + 1) / 2;
                let j_end = if ca == cb { i + 1 } else { nb };
                for j in 0..j_end {
                    let g_nu = gb + j;
                    let l_nu = lb + j;
                    let (g_hi, g_lo) = if g_mu >= g_nu {
                        (g_mu, g_nu)
                    } else {
                        (g_nu, g_mu)
                    };
                    let v = lower_tri[g_hi * (g_hi + 1) / 2 + g_lo];
                    local_tri[l_row + l_nu] = v as f32;
                    let av = v.abs();
                    if av > pmax_ab {
                        pmax_ab = av;
                    }
                }
            }
            local_pmax[ca * (ca + 1) / 2 + cb] = f64_to_f32_up(pmax_ab);
        }
    }

    (local_tri, bf_offs, local_pmax)
}

fn matrix_slab_candidates(
    wf: &Wavefunction,
    g_coeffs: &[f32],
    spec: &GridSpec,
    x_range: Range<usize>,
    shell_share: f32,
) -> Vec<u32> {
    if shell_share == 0.0 {
        g_coeffs
            .iter()
            .enumerate()
            .filter_map(|(i, &ga)| (ga > 0.0).then_some(i as u32))
            .collect()
    } else {
        slab_candidates(wf, g_coeffs, spec, x_range, shell_share as f64)
    }
}

fn checked_tri_bytes(n: usize) -> Option<u64> {
    let n64 = n as u64;
    let elems = n64.checked_mul(n64.checked_add(1)?)? / 2;
    Some(elems.checked_mul(4)?.max(16))
}

fn local_matrix_fits(wf: &Wavefunction, cands: &[u32], budget: u64) -> bool {
    let local_nbf: Option<usize> = cands
        .iter()
        .try_fold(0usize, |acc, &si| acc.checked_add(wf.shells[si as usize].nbf()));
    let Some(local_nbf) = local_nbf else {
        return false;
    };
    let Some(tri_bytes) = checked_tri_bytes(local_nbf) else {
        return false;
    };
    let Some(pmax_bytes) = checked_tri_bytes(cands.len()) else {
        return false;
    };
    let Some(cand_bytes) = (1usize)
        .checked_add(cands.len().saturating_mul(2))
        .and_then(|n| (n as u64).checked_mul(4))
        .map(|b| b.max(16))
    else {
        return false;
    };
    fits_storage(tri_bytes, budget).is_ok()
        && fits_storage(pmax_bytes, budget).is_ok()
        && fits_storage(cand_bytes, budget).is_ok()
}

/// Choose the largest `max_slab_nx` (halving down to `min(4, nx)`) such that every aligned
/// slab window's gathered local matrix, local `pmax`, and candidate remap buffer fit `budget`.
fn choose_local_matrix_max_slab(
    wf: &Wavefunction,
    g_coeffs: &[f32],
    spec: &GridSpec,
    shell_share: f32,
    budget: u64,
) -> Result<usize, String> {
    let [nx, ny, nz] = spec.dims;
    if nx == 0 || ny == 0 || nz == 0 {
        return Ok(1);
    }
    let slab_vox = ny.checked_mul(nz).ok_or("Grid slab size overflow")?;
    let min_slab_bytes = (slab_vox as u64)
        .checked_mul(4)
        .ok_or("Grid slab byte size overflow")?;
    fits_storage(min_slab_bytes, budget)?;
    let max_bind_vox = (budget.min(MAX_GRID_CHUNK_BYTES) / 4) as usize;
    let mut probe_nx = (max_bind_vox / slab_vox).clamp(1, nx);
    let min_probe = 4.min(nx);
    if probe_nx >= 4 {
        probe_nx &= !3;
    }

    loop {
        let mut all_fit = true;
        let stride = probe_nx.min(min_probe).max(1);
        let mut x0 = 0usize;
        while x0 < nx {
            let x1 = (x0 + probe_nx).min(nx);
            let cands = matrix_slab_candidates(wf, g_coeffs, spec, x0..x1, shell_share);
            if !local_matrix_fits(wf, &cands, budget) {
                all_fit = false;
                break;
            }
            if x1 == nx {
                break;
            }
            x0 += stride;
        }
        if all_fit {
            return Ok(probe_nx);
        }
        if probe_nx <= min_probe {
            return Err("density matrix too large for GPU budget".into());
        }
        let next = ((probe_nx / 2) & !3).max(min_probe);
        probe_nx = if next < probe_nx { next } else { min_probe };
    }
}

#[cfg(test)]
fn read_stats_buf(dev: &ComputeDevice, stats_buf: &wgpu::Buffer) -> Result<[u32; 4], String> {
    let staging = dev.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CMDView Density Stats Staging"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = dev
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("CMDView Density Stats Copy"),
        });
    enc.copy_buffer_to_buffer(stats_buf, 0, &staging, 0, 16);
    let submission = dev.queue.submit(std::iter::once(enc.finish()));
    let (tx, rx) = std::sync::mpsc::channel();
    staging
        .slice(..16)
        .map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
    dev.device
        .poll(wgpu::PollType::Wait {
            submission_index: submission,
            timeout: None,
        })
        .map_err(|e| format!("GPU density stats poll failed: {e}"))?;
    rx.recv()
        .map_err(|e| format!("GPU density stats channel failed: {e}"))?
        .map_err(|e| format!("GPU density stats map failed: {e}"))?;
    let mapped = staging
        .slice(..16)
        .get_mapped_range()
        .map_err(|e| format!("GPU density stats get_mapped_range failed: {e}"))?;
    let mut out = [0u32; 4];
    for (dst, chunk) in out.iter_mut().zip(mapped.as_chunks::<4>().0.iter()) {
        *dst = u32::from_le_bytes(*chunk);
    }
    drop(mapped);
    staging.unmap();
    Ok(out)
}

/// Evaluate a packed lower-triangular density matrix `phi^T P phi` on GPU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_density_matrix_gpu(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    lower_tri: &[f64],
    kind: FieldKind,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Result<Option<ScalarGrid>, String> {
    eval_density_matrix_gpu_with_progress(dev, wf, lower_tri, kind, spec, label, ctrl, (0, 1000))
}

/// Evaluate a packed lower-triangular density matrix `phi^T P phi` on GPU, reporting progress within `progress` (permille).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_density_matrix_gpu_with_progress(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    lower_tri: &[f64],
    kind: FieldKind,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
) -> Result<Option<ScalarGrid>, String> {
    Ok(eval_density_matrix_gpu_inner(
        dev, wf, lower_tri, kind, spec, label, ctrl, progress, false, false, None,
    )?
    .map(|(grid, _, _, _, _)| grid))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_density_matrix_gpu_with_timings(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    lower_tri: &[f64],
    kind: FieldKind,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Result<Option<(ScalarGrid, ComputeTimings)>, String> {
    Ok(eval_density_matrix_gpu_inner(
        dev, wf, lower_tri, kind, spec, label, ctrl, (0, 1000), false, false, None,
    )?
    .map(|(grid, _, _, _, timings)| (grid, timings)))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_density_matrix_gpu_with_stats(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    lower_tri: &[f64],
    kind: FieldKind,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Result<Option<(ScalarGrid, DensityMatrixStats)>, String> {
    Ok(eval_density_matrix_gpu_with_stats_opts(
        dev, wf, lower_tri, kind, spec, label, ctrl, false, None,
    )?
    .map(|(grid, stats, _)| (grid, stats)))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_density_matrix_gpu_with_stats_opts(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    lower_tri: &[f64],
    kind: FieldKind,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
    bypass_slab_filter: bool,
    max_slab_nx_override: Option<usize>,
) -> Result<Option<(ScalarGrid, DensityMatrixStats, ComputeTimings)>, String> {
    let Some((grid, raw, used_local_matrix, (chunk_count, total_chunk_cands), timings)) =
        eval_density_matrix_gpu_inner(
            dev,
            wf,
            lower_tri,
            kind,
            spec,
            label,
            ctrl,
            (0, 1000),
            true,
            bypass_slab_filter,
            max_slab_nx_override,
        )?
    else {
        return Ok(None);
    };
    Ok(Some((
        grid,
        DensityMatrixStats {
            bricks: raw[0],
            retained_shells: raw[1],
            near_pairs: raw[2],
            retained_pairs: raw[3],
            used_local_matrix,
            chunk_count,
            total_chunk_cands,
        },
        timings,
    )))
}

type DmRunOutput = (ScalarGrid, [u32; 4], bool, (u32, u64), ComputeTimings);

#[allow(clippy::too_many_arguments)]
fn eval_density_matrix_gpu_inner(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    lower_tri: &[f64],
    kind: FieldKind,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
    collect_stats: bool,
    bypass_slab_filter: bool,
    max_slab_nx_override: Option<usize>,
) -> Result<Option<DmRunOutput>, String> {
    if lower_tri.len() != wf.nbf * (wf.nbf + 1) / 2 {
        return Err("Density matrix length mismatch".into());
    }
    let total_start = Instant::now();
    let mut timings = ComputeTimings::default();

    let (mut gpu_shells, gpu_prims) = pack_wavefunction_shells(wf)?;
    let [nx, ny, nz] = spec.dims;
    let n_shells = wf.shells.len();
    if n_shells == 0 || wf.nbf == 0 {
        if let Some(c) = ctrl {
            c.advance_progress(progress.1);
        }
        return Ok(Some((
            ScalarGrid::with_range(
                spec.origin,
                spec.axes,
                spec.dims,
                vec![0.0; nx * ny * nz],
                kind,
                label,
                false,
                0.0,
                0.0,
            ),
            [0; 4],
            false,
            (0, 0),
            timings,
        )));
    }

    let pmax = shell_pair_pmax(wf, lower_tri);
    let g_coeffs = matrix_shell_coeffs(wf, &pmax);
    for (sh, &ga) in gpu_shells.iter_mut().zip(&g_coeffs) {
        sh.bound[0] = ga;
    }

    let acc = ctrl.map(|c| c.screening).unwrap_or_default();
    let eps = screening_budget(acc, ProbeKind::Density);
    let eps_half = 0.5 * eps;
    let shell_share = f64_to_f32_down(eps_half / n_shells as f64);
    let pair_budget_half = f64_to_f32_down(eps_half);

    let budget = dev.storage_budget();
    let full_tri_bytes = checked_tri_bytes(wf.nbf).ok_or("Density matrix size overflow")?;
    let full_pmax_bytes = checked_tri_bytes(n_shells).ok_or("Density pmax size overflow")?;
    let local_mode =
        fits_storage(full_tri_bytes, budget).is_err() || fits_storage(full_pmax_bytes, budget).is_err();

    let max_slab_nx = if local_mode {
        let cap = choose_local_matrix_max_slab(wf, &g_coeffs, &spec, shell_share, budget)?;
        Some(match max_slab_nx_override {
            Some(ov) => cap.min(ov.max(1)),
            None => cap,
        })
    } else {
        max_slab_nx_override.map(|ov| ov.max(1))
    };

    let compile_start = Instant::now();
    let kernel = dev.kernels.get_checked(dev, KernelId::DensityMatrixGrid)?;
    timings.kernel_compile = compile_start.elapsed();

    let upload_start = Instant::now();
    let shells_buf = upload_storage(dev, slice_as_bytes(&gpu_shells), "Density Shells")?;
    let prims_buf = upload_storage(dev, slice_as_bytes(&gpu_prims), "Density Prims")?;
    let stats_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CMDView Density Stats"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    dev.queue.write_buffer(&stats_buf, 0, &[0u8; 16]);
    let full_bufs = if local_mode {
        None
    } else {
        let tri_f32: Vec<f32> = lower_tri.iter().map(|&v| v as f32).collect();
        let tri_buf = upload_storage(dev, slice_as_bytes(&tri_f32), "Density Full P")?;
        let pmax_buf = upload_storage(dev, slice_as_bytes(&pmax), "Density Full PMax")?;
        Some((tri_buf, pmax_buf))
    };
    timings.upload += upload_start.elapsed();

    let meta_flags = (u32::from(local_mode) * DM_FLAG_LOCAL_MATRIX)
        | (u32::from(collect_stats) * DM_FLAG_STATS);
    let n_sh_f = n_shells.max(1) as f64;
    let seed_cost_per_voxel = n_sh_f * n_sh_f * DENSITY_DM_SEED_NS_PER_SHELL_PAIR;
    let cpu_eval = |p: [f64; 3]| eval_density_matrix_at_point(wf, lower_tri, p, true);
    let mut data = vec![0.0f32; nx * ny * nz];
    let mut cand_scratch: Vec<u32> = Vec::with_capacity(n_shells.saturating_mul(2) + 1);
    let mut cached_local: Option<(Vec<u32>, wgpu::Buffer, wgpu::Buffer, wgpu::Buffer)> = None;
    let chunk_count_cell = std::cell::Cell::new(0u32);
    let chunk_cands_cell = std::cell::Cell::new(0u64);

    let run_stats = if let Some((ref tri_buf, ref pmax_buf)) = full_bufs {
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
                resource: tri_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: pmax_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: stats_buf.as_entire_binding(),
            },
        ];
        let mut per_chunk = |x_range: Range<usize>| -> Result<Vec<(u32, wgpu::Buffer)>, String> {
            let cands: Vec<u32> = if bypass_slab_filter {
                (0..n_shells as u32).collect()
            } else {
                matrix_slab_candidates(wf, &g_coeffs, &spec, x_range, shell_share)
            };
            chunk_count_cell.set(chunk_count_cell.get() + 1);
            chunk_cands_cell.set(chunk_cands_cell.get() + cands.len() as u64);
            cand_scratch.clear();
            cand_scratch.push(cands.len() as u32);
            cand_scratch.extend(cands);
            let cand_buf = upload_storage(dev, slice_as_bytes(&cand_scratch), "Density Candidates")?;
            Ok(vec![(6, cand_buf)])
        };
        let mut job = GridJob {
            dev,
            kernel: &kernel,
            spec,
            bindings: &bindings,
            seed_cost_per_voxel,
            meta: [
                wf.nbf as u32,
                pair_budget_half.to_bits(),
                shell_share.to_bits(),
                n_shells as u32,
            ],
            meta_flags,
            max_slab_nx,
            accumulate: false,
            per_chunk: Some(&mut per_chunk),
        };

        let val_start = Instant::now();
        let probes = select_grid_probes(&spec, &wf.coords_bohr, &cpu_eval, ProbeKind::Density);
        preflight_grid(&mut job, &probes, &cpu_eval, ProbeKind::Density)?;
        timings.cpu_validation = val_start.elapsed();
        chunk_count_cell.set(0);
        chunk_cands_cell.set(0);
        if collect_stats {
            dev.queue.write_buffer(&stats_buf, 0, &[0u8; 16]);
        }

        let Some(stats) =
            run_grid_chunks_permille(&mut job, &mut data, ctrl, progress, &mut timings)?
        else {
            return Ok(None);
        };
        stats
    } else {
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
                binding: 7,
                resource: stats_buf.as_entire_binding(),
            },
        ];
        let mut per_chunk = |x_range: Range<usize>| -> Result<Vec<(u32, wgpu::Buffer)>, String> {
            let cands: Vec<u32> = if bypass_slab_filter {
                (0..n_shells as u32).collect()
            } else {
                matrix_slab_candidates(wf, &g_coeffs, &spec, x_range, shell_share)
            };
            chunk_count_cell.set(chunk_count_cell.get() + 1);
            chunk_cands_cell.set(chunk_cands_cell.get() + cands.len() as u64);
            if let Some((ref prev_cands, ref tri_buf, ref pmax_buf, ref cand_buf)) = cached_local
                && *prev_cands == cands
            {
                return Ok(vec![
                    (3, tri_buf.clone()),
                    (4, pmax_buf.clone()),
                    (6, cand_buf.clone()),
                ]);
            }
            let (local_tri, bf_offs, local_pmax) = gather_local_matrix(wf, lower_tri, &cands);
            cand_scratch.clear();
            cand_scratch.push(cands.len() as u32);
            cand_scratch.extend(&cands);
            cand_scratch.extend(bf_offs);
            let tri_buf = upload_storage(
                dev,
                if local_tri.is_empty() {
                    slice_as_bytes(&[0.0f32])
                } else {
                    slice_as_bytes(&local_tri)
                },
                "Density Local P",
            )?;
            let pmax_buf = upload_storage(
                dev,
                if local_pmax.is_empty() {
                    slice_as_bytes(&[0.0f32])
                } else {
                    slice_as_bytes(&local_pmax)
                },
                "Density Local PMax",
            )?;
            let cand_buf = upload_storage(dev, slice_as_bytes(&cand_scratch), "Density Candidates")?;
            let out = vec![
                (3, tri_buf.clone()),
                (4, pmax_buf.clone()),
                (6, cand_buf.clone()),
            ];
            cached_local = Some((cands, tri_buf, pmax_buf, cand_buf));
            Ok(out)
        };
        let mut job = GridJob {
            dev,
            kernel: &kernel,
            spec,
            bindings: &bindings,
            seed_cost_per_voxel,
            meta: [
                wf.nbf as u32,
                pair_budget_half.to_bits(),
                shell_share.to_bits(),
                n_shells as u32,
            ],
            meta_flags,
            max_slab_nx,
            accumulate: false,
            per_chunk: Some(&mut per_chunk),
        };

        let val_start = Instant::now();
        let probes = select_grid_probes(&spec, &wf.coords_bohr, &cpu_eval, ProbeKind::Density);
        preflight_grid(&mut job, &probes, &cpu_eval, ProbeKind::Density)?;
        timings.cpu_validation = val_start.elapsed();
        chunk_count_cell.set(0);
        chunk_cands_cell.set(0);
        if collect_stats {
            dev.queue.write_buffer(&stats_buf, 0, &[0u8; 16]);
        }

        let Some(stats) =
            run_grid_chunks_permille(&mut job, &mut data, ctrl, progress, &mut timings)?
        else {
            return Ok(None);
        };
        stats
    };

    if run_stats.non_finite > 0 {
        return Err(format!(
            "GPU density compute produced {} non-finite values",
            run_stats.non_finite
        ));
    }

    #[cfg(test)]
    let raw_stats = if collect_stats {
        read_stats_buf(dev, &stats_buf)?
    } else {
        [0; 4]
    };
    #[cfg(not(test))]
    let raw_stats = [0; 4];

    timings.total = total_start.elapsed();
    timings.trace(dev, "density_matrix");

    Ok(Some((
        ScalarGrid::with_range(
            spec.origin,
            spec.axes,
            spec.dims,
            data,
            kind,
            label,
            false,
            run_stats.min,
            run_stats.max,
        ),
        raw_stats,
        local_mode,
        (chunk_count_cell.get(), chunk_cands_cell.get()),
        timings,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbital_batch_size_respects_block_alignment_and_budget() {
        assert_eq!(orbital_batch_size(37, 46, 6808).unwrap(), 37);
        assert_eq!(orbital_batch_size(37, 46, 2944).unwrap(), 16);
        assert_eq!(orbital_batch_size(37, 46, 6000).unwrap(), 32);
        assert_eq!(orbital_batch_size(37, 46, 3500).unwrap(), 16);
        assert_eq!(orbital_batch_size(37, 46, 600).unwrap(), 3);
        assert_eq!(orbital_batch_size(37, 46, 184).unwrap(), 1);
        assert!(orbital_batch_size(37, 46, 183).is_err());
        assert!(orbital_batch_size(1, 2, 15).is_err());
    }

    #[test]
    fn gather_local_matrix_roundtrip() {
        use crate::chem::basis::{OrbitalOccupationKind, Shell, ShellConvention};

        let make_sh = |l: u8| {
            Shell::new(
                [0.0, 0.0, 0.0],
                l,
                true,
                ShellConvention::Fchk,
                vec![0.8],
                &[1.0],
                true,
                true,
            )
        };
        // Shell nbfs: 0 -> 1 (off 0), 1 -> 3 (off 1), 2 -> 5 (off 4), 3 -> 3 (off 9). Total nbf = 12.
        let shells = vec![make_sh(0), make_sh(1), make_sh(2), make_sh(1)];
        let g_offs = [0usize, 1, 4, 9];
        let nbf = 12usize;
        let mut lower_tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
        for mu in 0..nbf {
            for nu in 0..=mu {
                let sign = if (mu + nu) % 2 == 0 { 1.0 } else { -1.0 };
                lower_tri[mu * (mu + 1) / 2 + nu] = sign * ((mu as f64 + 1.0) * 0.1 + nu as f64 * 0.013);
            }
        }
        let wf = Wavefunction {
            atoms: Vec::new(),
            coords_bohr: Vec::new(),
            nuclear_charges: Vec::new(),
            shells,
            nbf,
            n_alpha: 0,
            n_beta: 0,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: Vec::new(),
        };

        let cands = [0u32, 2, 3]; // local nbfs: 1, 5, 3 -> local offsets [0, 1, 6], local_nbf = 9
        let (local_tri, bf_offs, local_pmax) = gather_local_matrix(&wf, &lower_tri, &cands);
        assert_eq!(bf_offs, vec![0, 1, 6]);
        assert_eq!(local_tri.len(), 9 * 10 / 2);
        assert_eq!(local_pmax.len(), 3 * 4 / 2);

        for (ca, &sa) in cands.iter().enumerate() {
            let ga = g_offs[sa as usize];
            let na = wf.shells[sa as usize].nbf();
            let la = bf_offs[ca] as usize;
            for (cb, &sb) in cands.iter().enumerate().take(ca + 1) {
                let gb = g_offs[sb as usize];
                let nb = wf.shells[sb as usize].nbf();
                let lb = bf_offs[cb] as usize;
                let mut exp_max = 0.0_f64;
                for i in 0..na {
                    let g_mu = ga + i;
                    let l_mu = la + i;
                    let j_end = if ca == cb { i + 1 } else { nb };
                    for j in 0..j_end {
                        let g_nu = gb + j;
                        let l_nu = lb + j;
                        let (hi, lo) = if g_mu >= g_nu { (g_mu, g_nu) } else { (g_nu, g_mu) };
                        let expected = lower_tri[hi * (hi + 1) / 2 + lo];
                        let got = local_tri[l_mu * (l_mu + 1) / 2 + l_nu];
                        assert_eq!(
                            got, expected as f32,
                            "mismatch at cand ({ca},{cb}) bf ({i},{j})"
                        );
                        exp_max = exp_max.max(expected.abs());
                    }
                }
                let pm = local_pmax[ca * (ca + 1) / 2 + cb];
                assert!(pm as f64 >= exp_max && (pm as f64 - exp_max) <= exp_max * 1e-6 + 1e-7);
            }
        }
    }
}
