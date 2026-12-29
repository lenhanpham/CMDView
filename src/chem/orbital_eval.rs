//! Shell-screened, multithreaded evaluation of molecular orbitals and electron/spin/post-SCF
//! densities on 3D volumetric grids (`ScalarGrid`).

use crate::chem::basis::{OrbitalOccupationKind, Shell, Spin, Wavefunction};
use crate::chem::grid::{FieldKind, ScalarGrid};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GridQuality {
    Coarse,
    Medium,
    Fine,
}

impl GridQuality {
    pub(crate) const ALL: [GridQuality; 3] = [
        GridQuality::Coarse,
        GridQuality::Medium,
        GridQuality::Fine,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            GridQuality::Coarse => "Coarse",
            GridQuality::Medium => "Medium",
            GridQuality::Fine => "Fine",
        }
    }

    pub(crate) fn step_bohr(self) -> f64 {
        match self {
            GridQuality::Coarse => 0.30,
            GridQuality::Medium => 0.20,
            GridQuality::Fine => 0.13,
        }
    }
}

/// Optional progress (`0..=1000` permille) and cancellation hooks for background evaluation.
#[derive(Clone, Default)]
pub(crate) struct EvalControl {
    pub(crate) progress: Arc<AtomicU32>,
    pub(crate) cancel: Arc<AtomicBool>,
}

impl EvalControl {
    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    pub(crate) fn set_progress(&self, done: usize, total: usize) {
        if total == 0 {
            return;
        }
        let pm = ((done as u64 * 1000) / total as u64).min(1000) as u32;
        self.progress.store(pm, Ordering::Relaxed);
    }
}

/// Specification of a regular grid in Bohr.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GridSpec {
    pub(crate) origin: [f64; 3],
    pub(crate) axes: [[f64; 3]; 3],
    pub(crate) dims: [usize; 3],
}

/// Build an orthogonal grid from explicit `[mn, mx]` Bohr bounds, capped at 8,000,000 grid points.
fn grid_spec_from_bounds(mn: [f64; 3], mx: [f64; 3], quality: GridQuality) -> GridSpec {
    let mut step = quality.step_bohr();
    let mut dims = [0usize; 3];
    for c in 0..3 {
        dims[c] = (((mx[c] - mn[c]) / step).ceil() as usize + 1).max(12);
    }
    const MAX_PTS: f64 = 8_000_000.0;
    let total = dims[0] as f64 * dims[1] as f64 * dims[2] as f64;
    if total > MAX_PTS {
        let scale = (total / MAX_PTS).cbrt();
        step *= scale;
        for c in 0..3 {
            dims[c] = (((mx[c] - mn[c]) / step).ceil() as usize + 1).max(12);
        }
    }
    // Center grid tightly around bounding box midpoint
    let mut origin = [0.0; 3];
    for c in 0..3 {
        let mid = 0.5 * (mn[c] + mx[c]);
        origin[c] = mid - 0.5 * (dims[c] - 1) as f64 * step;
    }
    GridSpec {
        origin,
        axes: [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        dims,
    }
}

/// Build an orthogonal grid covering the molecule bounding box + 5.0 Bohr padding,
/// capped at 8,000,000 grid points.
pub(crate) fn auto_grid_spec(coords_bohr: &[[f64; 3]], quality: GridQuality) -> GridSpec {
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for p in coords_bohr {
        for c in 0..3 {
            mn[c] = mn[c].min(p[c]);
            mx[c] = mx[c].max(p[c]);
        }
    }
    if !mn[0].is_finite() {
        mn = [-2.0; 3];
        mx = [2.0; 3];
    }
    let pad = 5.0_f64;
    for c in 0..3 {
        mn[c] -= pad;
        mx[c] += pad;
    }
    grid_spec_from_bounds(mn, mx, quality)
}

/// Build an orbital-aware orthogonal grid sized to the radial reach of the active basis shells
/// in molecular orbital `mo_idx` (expanding beyond 5.0 Bohr for diffuse / Rydberg orbitals while
/// keeping compact orbitals tight).
pub(crate) fn auto_orbital_grid_spec(
    wf: &Wavefunction,
    mo_idx: usize,
    quality: GridQuality,
) -> GridSpec {
    let Some(mo) = wf.orbitals.get(mo_idx) else {
        return auto_grid_spec(&wf.coords_bohr, quality);
    };
    if mo.coefs.len() != wf.nbf {
        return auto_grid_spec(&wf.coords_bohr, quality);
    }

    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for p in &wf.coords_bohr {
        for c in 0..3 {
            mn[c] = mn[c].min(p[c]);
            mx[c] = mx[c].max(p[c]);
        }
    }
    if !mn[0].is_finite() {
        mn = [-2.0; 3];
        mx = [2.0; 3];
    }
    const BASE_PAD: f64 = 5.0;
    const MAX_REACH: f64 = 20.0;
    const SAMPLE_DR: f64 = 0.25;
    for c in 0..3 {
        mn[c] -= BASE_PAD;
        mx[c] += BASE_PAD;
    }

    let offs = shell_offsets(&wf.shells);
    let mut active: Vec<(&Shell, f64, f64)> = Vec::with_capacity(wf.shells.len());
    let mut max_shell_peak = 0.0_f64;
    for (sh, &off) in wf.shells.iter().zip(&offs) {
        let slice = &mo.coefs[off..off + sh.nbf()];
        let l2: f64 = slice.iter().map(|&c| c * c).sum::<f64>().sqrt();
        let w = 1.25 * l2;
        if w <= 1e-4 {
            continue;
        }
        let r_cap = sh.cutoff_r2.sqrt().min(MAX_REACH + 2.0);
        let steps = (r_cap / SAMPLE_DR).ceil() as usize;
        let l_i = sh.l as i32;
        let mut peak = 0.0_f64;
        for s in 0..=steps {
            let r = s as f64 * SAMPLE_DR;
            let amp = w * r.powi(l_i) * sh.eval_radial(r * r).abs();
            if amp > peak {
                peak = amp;
            }
        }
        if peak > max_shell_peak {
            max_shell_peak = peak;
        }
        active.push((sh, w, r_cap));
    }

    if max_shell_peak > 1e-9 {
        let tail_thresh = (max_shell_peak * 0.018).clamp(3.5e-4, 1.5e-3);
        for &(sh, w, r_cap) in &active {
            let steps = (r_cap / SAMPLE_DR).ceil() as usize;
            let l_i = sh.l as i32;
            let mut r_last = 0.0_f64;
            for s in (0..=steps).rev() {
                let r = s as f64 * SAMPLE_DR;
                let amp = w * r.powi(l_i) * sh.eval_radial(r * r).abs();
                if amp >= tail_thresh {
                    r_last = r;
                    break;
                }
            }
            let reach = (r_last + 1.0).clamp(BASE_PAD, MAX_REACH);
            for c in 0..3 {
                mn[c] = mn[c].min(sh.center[c] - reach);
                mx[c] = mx[c].max(sh.center[c] + reach);
            }
        }
    }

    grid_spec_from_bounds(mn, mx, quality)
}

fn shell_offsets(shells: &[Shell]) -> Vec<usize> {
    let mut offs = Vec::with_capacity(shells.len());
    let mut acc = 0usize;
    for sh in shells {
        offs.push(acc);
        acc += sh.nbf();
    }
    offs
}

/// Evaluate a single molecular orbital at a Cartesian Bohr point.
#[cfg(any(test, feature = "gpu"))]
pub(crate) fn eval_orbital_at_point(wf: &Wavefunction, mo_idx: usize, p: [f64; 3]) -> f64 {
    let Some(mo) = wf.orbitals.get(mo_idx) else {
        return 0.0;
    };
    let offs = shell_offsets(&wf.shells);
    let mut buf = [0.0f64; 28];
    let mut psi = 0.0;
    for (sh, &off) in wf.shells.iter().zip(&offs) {
        let dx = p[0] - sh.center[0];
        let dy = p[1] - sh.center[1];
        let dz = p[2] - sh.center[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 > sh.cutoff_r2 {
            continue;
        }
        let n = sh.nbf();
        sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
        for k in 0..n {
            psi += mo.coefs[off + k] * buf[k];
        }
    }
    psi
}

/// Evaluate a packed lower-triangular density matrix `phi^T P phi` at a Cartesian Bohr point.
#[cfg(any(test, feature = "gpu"))]
pub(crate) fn eval_density_matrix_at_point(
    wf: &Wavefunction,
    lower_tri: &[f64],
    p: [f64; 3],
) -> f64 {
    let offs = shell_offsets(&wf.shells);
    let mut active: Vec<(usize, f64)> = Vec::with_capacity(wf.nbf);
    let mut buf = [0.0f64; 28];
    for (sh, &off) in wf.shells.iter().zip(&offs) {
        let dx = p[0] - sh.center[0];
        let dy = p[1] - sh.center[1];
        let dz = p[2] - sh.center[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 > sh.cutoff_r2 {
            continue;
        }
        let n = sh.nbf();
        sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
        for k in 0..n {
            if buf[k].abs() > 1e-12 {
                active.push((off + k, buf[k]));
            }
        }
    }
    eval_quad_form(&active, lower_tri)
}

#[inline]
fn eval_quad_form(active: &[(usize, f64)], lower_tri: &[f64]) -> f64 {
    let mut rho = 0.0;
    for a_i in 0..active.len() {
        let (ia, va) = active[a_i];
        let row = ia * (ia + 1) / 2;
        let mut inner = 0.0;
        for &(ib, vb) in &active[..a_i] {
            inner += lower_tri[row + ib] * vb;
        }
        rho += va * (lower_tri[row + ia] * va + 2.0 * inner);
    }
    rho
}

/// Evaluate a single molecular orbital on `spec`. Returns `None` if cancelled or invalid index.
pub(crate) fn eval_orbital_on_grid(
    wf: &Wavefunction,
    mo_idx: usize,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Option<ScalarGrid> {
    let mo = wf.orbitals.get(mo_idx)?;
    if mo.coefs.len() != wf.nbf {
        return None;
    }
    let [nx, ny, nz] = spec.dims;
    let offs = shell_offsets(&wf.shells);

    // Pre-filter shells with non-zero MO coefficients
    let active_shells: Vec<(&Shell, &[f64])> = wf
        .shells
        .iter()
        .zip(&offs)
        .filter_map(|(sh, &off)| {
            let slice = &mo.coefs[off..off + sh.nbf()];
            let max_c = slice.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            (max_c > 1e-12).then_some((sh, slice))
        })
        .collect();

    let is_ortho = is_orthogonal(&spec.axes);
    let mut data = vec![0.0f32; nx * ny * nz];
    let n_threads = thread_count(nx);
    let done_slabs = AtomicU32::new(0);
    let slab_len = ny * nz;

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        let chunk_slabs = nx.div_ceil(n_threads);
        for (t, slice_mut) in data.chunks_mut(chunk_slabs * slab_len).enumerate() {
            let i0 = t * chunk_slabs;
            let i1 = (i0 + chunk_slabs).min(nx);
            let active_shells = &active_shells;
            let done_slabs = &done_slabs;
            handles.push(s.spawn(move || {
                let mut buf = [0.0f64; 28];
                let mut xy_shells: Vec<usize> = Vec::with_capacity(active_shells.len());
                for i in i0..i1 {
                    if ctrl.is_some_and(EvalControl::is_cancelled) {
                        return;
                    }
                    let local_i = i - i0;
                    for j in 0..ny {
                        let base_out = (local_i * ny + j) * nz;
                        if is_ortho {
                            let x = spec.origin[0] + i as f64 * spec.axes[0][0];
                            let y = spec.origin[1] + j as f64 * spec.axes[1][1];
                            xy_shells.clear();
                            for (si, (sh, _)) in active_shells.iter().enumerate() {
                                let dx = x - sh.center[0];
                                let dy = y - sh.center[1];
                                if dx * dx + dy * dy <= sh.cutoff_r2 {
                                    xy_shells.push(si);
                                }
                            }
                            if xy_shells.is_empty() {
                                continue;
                            }
                            for k in 0..nz {
                                let z = spec.origin[2] + k as f64 * spec.axes[2][2];
                                let mut psi = 0.0;
                                for &si in &xy_shells {
                                    let (sh, c_slice) = active_shells[si];
                                    let dx = x - sh.center[0];
                                    let dy = y - sh.center[1];
                                    let dz = z - sh.center[2];
                                    let r2 = dx * dx + dy * dy + dz * dz;
                                    if r2 > sh.cutoff_r2 {
                                        continue;
                                    }
                                    let n = sh.nbf();
                                    sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
                                    for m in 0..n {
                                        psi += c_slice[m] * buf[m];
                                    }
                                }
                                slice_mut[base_out + k] = psi as f32;
                            }
                        } else {
                            for k in 0..nz {
                                let p = voxel_bohr(&spec, i, j, k);
                                let mut psi = 0.0;
                                for &(sh, c_slice) in active_shells {
                                    let dx = p[0] - sh.center[0];
                                    let dy = p[1] - sh.center[1];
                                    let dz = p[2] - sh.center[2];
                                    let r2 = dx * dx + dy * dy + dz * dz;
                                    if r2 > sh.cutoff_r2 {
                                        continue;
                                    }
                                    let n = sh.nbf();
                                    sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
                                    for m in 0..n {
                                        psi += c_slice[m] * buf[m];
                                    }
                                }
                                slice_mut[base_out + k] = psi as f32;
                            }
                        }
                    }
                    let d = done_slabs.fetch_add(1, Ordering::Relaxed) + 1;
                    if let Some(c) = ctrl {
                        c.set_progress(d as usize, nx);
                    }
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    if ctrl.is_some_and(EvalControl::is_cancelled) {
        return None;
    }
    Some(ScalarGrid::new(
        spec.origin,
        spec.axes,
        spec.dims,
        data,
        FieldKind::Orbital,
        label,
        false,
    ))
}

/// Evaluate electron density (`spin_diff = false`) or spin density (`spin_diff = true`) directly
/// from occupied orbitals (`rho = sum_k w_k * psi_k^2`). Fast O(N_occ * N_near) per point.
pub(crate) fn eval_density_from_orbitals_on_grid(
    wf: &Wavefunction,
    spin_diff: bool,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Option<ScalarGrid> {
    if !spin_diff && wf.occ_kind == OrbitalOccupationKind::SpinDensity {
        return None;
    }
    let [nx, ny, nz] = spec.dims;
    let offs = shell_offsets(&wf.shells);
    let occ_mos: Vec<(f64, &[f64])> = wf
        .orbitals
        .iter()
        .filter(|o| o.occ.abs() > 1e-10 && o.coefs.len() == wf.nbf)
        .map(|o| {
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
            (w, o.coefs.as_slice())
        })
        .collect();

    let is_ortho = is_orthogonal(&spec.axes);
    let mut data = vec![0.0f32; nx * ny * nz];
    let n_threads = thread_count(nx);
    let done_slabs = AtomicU32::new(0);
    let slab_len = ny * nz;

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        let chunk_slabs = nx.div_ceil(n_threads);
        for (t, slice_mut) in data.chunks_mut(chunk_slabs * slab_len).enumerate() {
            let i0 = t * chunk_slabs;
            let i1 = (i0 + chunk_slabs).min(nx);
            let occ_mos = &occ_mos;
            let offs = &offs;
            let done_slabs = &done_slabs;
            handles.push(s.spawn(move || {
                let mut buf = [0.0f64; 28];
                let mut xy_shells: Vec<usize> = Vec::with_capacity(wf.shells.len());
                let mut active: Vec<(usize, f64)> = Vec::with_capacity(wf.nbf);
                for i in i0..i1 {
                    if ctrl.is_some_and(EvalControl::is_cancelled) {
                        return;
                    }
                    let local_i = i - i0;
                    for j in 0..ny {
                        let base_out = (local_i * ny + j) * nz;
                        if is_ortho {
                            let x = spec.origin[0] + i as f64 * spec.axes[0][0];
                            let y = spec.origin[1] + j as f64 * spec.axes[1][1];
                            xy_shells.clear();
                            for (si, sh) in wf.shells.iter().enumerate() {
                                let dx = x - sh.center[0];
                                let dy = y - sh.center[1];
                                if dx * dx + dy * dy <= sh.cutoff_r2 {
                                    xy_shells.push(si);
                                }
                            }
                            if xy_shells.is_empty() {
                                continue;
                            }
                            for k in 0..nz {
                                let z = spec.origin[2] + k as f64 * spec.axes[2][2];
                                active.clear();
                                for &si in &xy_shells {
                                    let sh = &wf.shells[si];
                                    let dx = x - sh.center[0];
                                    let dy = y - sh.center[1];
                                    let dz = z - sh.center[2];
                                    let r2 = dx * dx + dy * dy + dz * dz;
                                    if r2 > sh.cutoff_r2 {
                                        continue;
                                    }
                                    let n = sh.nbf();
                                    let off = offs[si];
                                    sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
                                    for m in 0..n {
                                        if buf[m].abs() > 1e-11 {
                                            active.push((off + m, buf[m]));
                                        }
                                    }
                                }
                                if active.is_empty() {
                                    continue;
                                }
                                let mut rho = 0.0;
                                for &(w, coefs) in occ_mos {
                                    let mut psi = 0.0;
                                    for &(idx, val) in &active {
                                        psi += coefs[idx] * val;
                                    }
                                    rho += w * psi * psi;
                                }
                                slice_mut[base_out + k] = rho as f32;
                            }
                        } else {
                            for k in 0..nz {
                                let p = voxel_bohr(&spec, i, j, k);
                                active.clear();
                                for (si, sh) in wf.shells.iter().enumerate() {
                                    let dx = p[0] - sh.center[0];
                                    let dy = p[1] - sh.center[1];
                                    let dz = p[2] - sh.center[2];
                                    let r2 = dx * dx + dy * dy + dz * dz;
                                    if r2 > sh.cutoff_r2 {
                                        continue;
                                    }
                                    let n = sh.nbf();
                                    let off = offs[si];
                                    sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
                                    for m in 0..n {
                                        if buf[m].abs() > 1e-11 {
                                            active.push((off + m, buf[m]));
                                        }
                                    }
                                }
                                if active.is_empty() {
                                    continue;
                                }
                                let mut rho = 0.0;
                                for &(w, coefs) in occ_mos {
                                    let mut psi = 0.0;
                                    for &(idx, val) in &active {
                                        psi += coefs[idx] * val;
                                    }
                                    rho += w * psi * psi;
                                }
                                slice_mut[base_out + k] = rho as f32;
                            }
                        }
                    }
                    let d = done_slabs.fetch_add(1, Ordering::Relaxed) + 1;
                    if let Some(c) = ctrl {
                        c.set_progress(d as usize, nx);
                    }
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    if ctrl.is_some_and(EvalControl::is_cancelled) {
        return None;
    }
    let kind = if spin_diff {
        FieldKind::SpinDensity
    } else {
        FieldKind::Density
    };
    Some(ScalarGrid::new(
        spec.origin,
        spec.axes,
        spec.dims,
        data,
        kind,
        label,
        false,
    ))
}

/// Evaluate any packed lower-triangle density matrix (`Total SCF`, `Spin SCF`, `CI`, `MP2`, `CC`,
/// or a difference density matrix `P_A - P_B`) on `spec` via screened `phi^T P phi`.
pub(crate) fn eval_density_matrix_on_grid(
    wf: &Wavefunction,
    lower_tri: &[f64],
    kind: FieldKind,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Option<ScalarGrid> {
    if lower_tri.len() != wf.nbf * (wf.nbf + 1) / 2 {
        return None;
    }
    let [nx, ny, nz] = spec.dims;
    let offs = shell_offsets(&wf.shells);
    let is_ortho = is_orthogonal(&spec.axes);
    let mut data = vec![0.0f32; nx * ny * nz];
    let n_threads = thread_count(nx);
    let done_slabs = AtomicU32::new(0);
    let slab_len = ny * nz;

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        let chunk_slabs = nx.div_ceil(n_threads);
        for (t, slice_mut) in data.chunks_mut(chunk_slabs * slab_len).enumerate() {
            let i0 = t * chunk_slabs;
            let i1 = (i0 + chunk_slabs).min(nx);
            let offs = &offs;
            let done_slabs = &done_slabs;
            handles.push(s.spawn(move || {
                let mut buf = [0.0f64; 28];
                let mut xy_shells: Vec<usize> = Vec::with_capacity(wf.shells.len());
                let mut active: Vec<(usize, f64)> = Vec::with_capacity(wf.nbf);
                for i in i0..i1 {
                    if ctrl.is_some_and(EvalControl::is_cancelled) {
                        return;
                    }
                    let local_i = i - i0;
                    for j in 0..ny {
                        let base_out = (local_i * ny + j) * nz;
                        if is_ortho {
                            let x = spec.origin[0] + i as f64 * spec.axes[0][0];
                            let y = spec.origin[1] + j as f64 * spec.axes[1][1];
                            xy_shells.clear();
                            for (si, sh) in wf.shells.iter().enumerate() {
                                let dx = x - sh.center[0];
                                let dy = y - sh.center[1];
                                if dx * dx + dy * dy <= sh.cutoff_r2 {
                                    xy_shells.push(si);
                                }
                            }
                            if xy_shells.is_empty() {
                                continue;
                            }
                            for k in 0..nz {
                                let z = spec.origin[2] + k as f64 * spec.axes[2][2];
                                active.clear();
                                for &si in &xy_shells {
                                    let sh = &wf.shells[si];
                                    let dx = x - sh.center[0];
                                    let dy = y - sh.center[1];
                                    let dz = z - sh.center[2];
                                    let r2 = dx * dx + dy * dy + dz * dz;
                                    if r2 > sh.cutoff_r2 {
                                        continue;
                                    }
                                    let n = sh.nbf();
                                    let off = offs[si];
                                    sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
                                    for m in 0..n {
                                        if buf[m].abs() > 1e-11 {
                                            active.push((off + m, buf[m]));
                                        }
                                    }
                                }
                                if !active.is_empty() {
                                    slice_mut[base_out + k] =
                                        eval_quad_form(&active, lower_tri) as f32;
                                }
                            }
                        } else {
                            for k in 0..nz {
                                let p = voxel_bohr(&spec, i, j, k);
                                active.clear();
                                for (si, sh) in wf.shells.iter().enumerate() {
                                    let dx = p[0] - sh.center[0];
                                    let dy = p[1] - sh.center[1];
                                    let dz = p[2] - sh.center[2];
                                    let r2 = dx * dx + dy * dy + dz * dz;
                                    if r2 > sh.cutoff_r2 {
                                        continue;
                                    }
                                    let n = sh.nbf();
                                    let off = offs[si];
                                    sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
                                    for m in 0..n {
                                        if buf[m].abs() > 1e-11 {
                                            active.push((off + m, buf[m]));
                                        }
                                    }
                                }
                                if !active.is_empty() {
                                    slice_mut[base_out + k] =
                                        eval_quad_form(&active, lower_tri) as f32;
                                }
                            }
                        }
                    }
                    let d = done_slabs.fetch_add(1, Ordering::Relaxed) + 1;
                    if let Some(c) = ctrl {
                        c.set_progress(d as usize, nx);
                    }
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    if ctrl.is_some_and(EvalControl::is_cancelled) {
        return None;
    }
    Some(ScalarGrid::new(
        spec.origin,
        spec.axes,
        spec.dims,
        data,
        kind,
        label,
        false,
    ))
}

#[inline]
fn is_orthogonal(axes: &[[f64; 3]; 3]) -> bool {
    axes[0][1].abs() < 1e-12
        && axes[0][2].abs() < 1e-12
        && axes[1][0].abs() < 1e-12
        && axes[1][2].abs() < 1e-12
        && axes[2][0].abs() < 1e-12
        && axes[2][1].abs() < 1e-12
}

#[inline]
fn voxel_bohr(spec: &GridSpec, i: usize, j: usize, k: usize) -> [f64; 3] {
    let fi = i as f64;
    let fj = j as f64;
    let fk = k as f64;
    [
        spec.origin[0] + fi * spec.axes[0][0] + fj * spec.axes[1][0] + fk * spec.axes[2][0],
        spec.origin[1] + fi * spec.axes[0][1] + fj * spec.axes[1][1] + fk * spec.axes[2][1],
        spec.origin[2] + fi * spec.axes[0][2] + fj * spec.axes[1][2] + fk * spec.axes[2][2],
    ]
}

fn thread_count(nx: usize) -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(1)
        .min(nx.max(1))
}
