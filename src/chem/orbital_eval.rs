//! Shell-screened, multithreaded evaluation of molecular orbitals and electron/spin/post-SCF
//! densities on 3D volumetric grids (`ScalarGrid`).

use crate::chem::basis::{OrbitalOccupationKind, Shell, Spin, Wavefunction};
use crate::chem::grid::{FieldKind, ScalarGrid};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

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

/// Optional progress (`0..=1000` permille), cancellation, and exact-mode hooks for background evaluation.
#[derive(Clone, Default)]
pub(crate) struct EvalControl {
    pub(crate) progress: Arc<AtomicU32>,
    pub(crate) cancel: Arc<AtomicBool>,
    /// When `true`, skip `cutoff_r2`, xy-column, coefficient, and small-value AO screens.
    pub(crate) exact: bool,
    /// Worker thread cap for CPU evaluators (`0` = automatic `max(1, available / 2)`).
    pub(crate) threads: usize,
    /// Screening accuracy budget for GPU compute kernels.
    #[allow(dead_code)]
    pub(crate) screening: crate::chem::screening::ScreeningAccuracy,
    /// Optional callback invoked whenever `progress` advances (used to wake the UI event loop).
    pub(crate) on_progress: Option<Arc<dyn Fn() + Send + Sync>>,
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
        self.advance_progress(pm);
    }

    pub(crate) fn advance_progress(&self, pm: u32) {
        let clamped = pm.min(1000);
        let prev = self.progress.fetch_max(clamped, Ordering::Relaxed);
        if clamped > prev
            && let Some(cb) = &self.on_progress
        {
            cb();
        }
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

#[inline]
fn orbital_occ_weight(
    occ_kind: OrbitalOccupationKind,
    spin_diff: bool,
    spin: Spin,
    occ: f64,
) -> f64 {
    if occ_kind == OrbitalOccupationKind::SpinDensity {
        occ
    } else if spin_diff {
        match spin {
            Spin::Alpha => occ,
            Spin::Beta => -occ,
        }
    } else {
        occ
    }
}

/// Evaluate a single molecular orbital at a Cartesian Bohr point.
/// When `exact` is `true`, shell `cutoff_r2` screening is skipped.
#[cfg(any(test, feature = "gpu"))]
pub(crate) fn eval_orbital_at_point(
    wf: &Wavefunction,
    mo_idx: usize,
    p: [f64; 3],
    exact: bool,
) -> f64 {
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
        if !exact && r2 > sh.cutoff_r2 {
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

/// Evaluate electron (`spin_diff = false`) or spin (`spin_diff = true`) density from occupied
/// orbitals at a Cartesian Bohr point. When `exact` is `true`, `cutoff_r2` and `|phi|` screens
/// are skipped.
#[cfg(test)]
pub(crate) fn eval_density_from_orbitals_at_point(
    wf: &Wavefunction,
    spin_diff: bool,
    p: [f64; 3],
    exact: bool,
) -> f64 {
    if !spin_diff && !wf.has_total_electron_orbitals() {
        return 0.0;
    }
    let offs = shell_offsets(&wf.shells);
    let mut active: Vec<(usize, f64)> = Vec::with_capacity(wf.nbf);
    let mut buf = [0.0f64; 28];
    for (sh, &off) in wf.shells.iter().zip(&offs) {
        let dx = p[0] - sh.center[0];
        let dy = p[1] - sh.center[1];
        let dz = p[2] - sh.center[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if !exact && r2 > sh.cutoff_r2 {
            continue;
        }
        let n = sh.nbf();
        sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
        for (m, &val) in buf.iter().enumerate().take(n) {
            if exact || val.abs() > 1e-11 {
                active.push((off + m, val));
            }
        }
    }
    if active.is_empty() {
        return 0.0;
    }
    let mut rho = 0.0;
    for o in &wf.orbitals {
        if o.occ.abs() <= 1e-10 || o.coefs.len() != wf.nbf {
            continue;
        }
        let w = orbital_occ_weight(wf.occ_kind, spin_diff, o.spin, o.occ);
        let mut psi = 0.0;
        for &(idx, val) in &active {
            psi += o.coefs[idx] * val;
        }
        rho += w * psi * psi;
    }
    rho
}

/// Evaluate a packed lower-triangular density matrix `phi^T P phi` at a Cartesian Bohr point.
/// When `exact` is `true`, shell `cutoff_r2` and `|phi|` screens are skipped.
#[cfg(any(test, feature = "gpu"))]
pub(crate) fn eval_density_matrix_at_point(
    wf: &Wavefunction,
    lower_tri: &[f64],
    p: [f64; 3],
    exact: bool,
) -> f64 {
    let offs = shell_offsets(&wf.shells);
    let mut active: Vec<(usize, f64)> = Vec::with_capacity(wf.nbf);
    let mut buf = [0.0f64; 28];
    for (sh, &off) in wf.shells.iter().zip(&offs) {
        let dx = p[0] - sh.center[0];
        let dy = p[1] - sh.center[1];
        let dz = p[2] - sh.center[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if !exact && r2 > sh.cutoff_r2 {
            continue;
        }
        let n = sh.nbf();
        sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
        for k in 0..n {
            if exact || buf[k].abs() > 1e-12 {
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

    let exact = ctrl.is_some_and(|c| c.exact);

    // Pre-filter shells with non-zero MO coefficients (skipped in exact mode)
    let active_shells: Vec<(&Shell, &[f64])> = wf
        .shells
        .iter()
        .zip(&offs)
        .filter_map(|(sh, &off)| {
            let slice = &mo.coefs[off..off + sh.nbf()];
            let max_c = slice.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            (exact || max_c > 1e-12).then_some((sh, slice))
        })
        .collect();

    let is_ortho = is_orthogonal(&spec.axes);
    let slab_len = ny.checked_mul(nz)?;
    let total = nx.checked_mul(slab_len)?;
    if total == 0 {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return None;
        }
        return Some(ScalarGrid::new(
            spec.origin,
            spec.axes,
            spec.dims,
            Vec::new(),
            FieldKind::Orbital,
            label,
            false,
        ));
    }
    let mut data = vec![0.0f32; total];
    let done_slabs = AtomicU32::new(0);
    let cancel_step = (ny / 16).max(1);
    let slots: Vec<Mutex<&mut [f32]>> = data.chunks_mut(slab_len).map(Mutex::new).collect();

    let completed = parallel_units(nx, 0, ctrl, |i| {
        let mut slice_mut = slots[i].lock().unwrap_or_else(|e| e.into_inner());
        let mut buf = [0.0f64; 28];
        let mut xy_shells: Vec<usize> = Vec::with_capacity(active_shells.len());
        for j in 0..ny {
            if j % cancel_step == 0 && ctrl.is_some_and(EvalControl::is_cancelled) {
                return;
            }
            let base_out = j * nz;
            if is_ortho {
                let x = spec.origin[0] + i as f64 * spec.axes[0][0];
                let y = spec.origin[1] + j as f64 * spec.axes[1][1];
                xy_shells.clear();
                if exact {
                    xy_shells.extend(0..active_shells.len());
                } else {
                    for (si, (sh, _)) in active_shells.iter().enumerate() {
                        let dx = x - sh.center[0];
                        let dy = y - sh.center[1];
                        if dx * dx + dy * dy <= sh.cutoff_r2 {
                            xy_shells.push(si);
                        }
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
                        if !exact && r2 > sh.cutoff_r2 {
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
                    for &(sh, c_slice) in &active_shells {
                        let dx = p[0] - sh.center[0];
                        let dy = p[1] - sh.center[1];
                        let dz = p[2] - sh.center[2];
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if !exact && r2 > sh.cutoff_r2 {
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
    });
    drop(slots);

    if !completed {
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
    if !spin_diff && !wf.has_total_electron_orbitals() {
        return None;
    }
    let exact = ctrl.is_some_and(|c| c.exact);
    let [nx, ny, nz] = spec.dims;
    let offs = shell_offsets(&wf.shells);
    let occ_mos: Vec<(f64, &[f64])> = wf
        .orbitals
        .iter()
        .filter(|o| o.occ.abs() > 1e-10 && o.coefs.len() == wf.nbf)
        .map(|o| {
            let w = orbital_occ_weight(wf.occ_kind, spin_diff, o.spin, o.occ);
            (w, o.coefs.as_slice())
        })
        .collect();

    let is_ortho = is_orthogonal(&spec.axes);
    let kind = if spin_diff {
        FieldKind::SpinDensity
    } else {
        FieldKind::Density
    };
    let slab_len = ny.checked_mul(nz)?;
    let total = nx.checked_mul(slab_len)?;
    if total == 0 {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return None;
        }
        return Some(ScalarGrid::new(
            spec.origin,
            spec.axes,
            spec.dims,
            Vec::new(),
            kind,
            label,
            false,
        ));
    }
    let mut data = vec![0.0f32; total];
    let done_slabs = AtomicU32::new(0);
    let cancel_step = (ny / 16).max(1);
    let slots: Vec<Mutex<&mut [f32]>> = data.chunks_mut(slab_len).map(Mutex::new).collect();

    let completed = parallel_units(nx, 0, ctrl, |i| {
        let mut slice_mut = slots[i].lock().unwrap_or_else(|e| e.into_inner());
        let mut buf = [0.0f64; 28];
        let mut xy_shells: Vec<usize> = Vec::with_capacity(wf.shells.len());
        let mut active: Vec<(usize, f64)> = Vec::with_capacity(wf.nbf);
        for j in 0..ny {
            if j % cancel_step == 0 && ctrl.is_some_and(EvalControl::is_cancelled) {
                return;
            }
            let base_out = j * nz;
            if is_ortho {
                let x = spec.origin[0] + i as f64 * spec.axes[0][0];
                let y = spec.origin[1] + j as f64 * spec.axes[1][1];
                xy_shells.clear();
                if exact {
                    xy_shells.extend(0..wf.shells.len());
                } else {
                    for (si, sh) in wf.shells.iter().enumerate() {
                        let dx = x - sh.center[0];
                        let dy = y - sh.center[1];
                        if dx * dx + dy * dy <= sh.cutoff_r2 {
                            xy_shells.push(si);
                        }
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
                        if !exact && r2 > sh.cutoff_r2 {
                            continue;
                        }
                        let n = sh.nbf();
                        let off = offs[si];
                        sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
                        for m in 0..n {
                            if exact || buf[m].abs() > 1e-11 {
                                active.push((off + m, buf[m]));
                            }
                        }
                    }
                    if active.is_empty() {
                        continue;
                    }
                    let mut rho = 0.0;
                    for &(w, coefs) in &occ_mos {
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
                        if !exact && r2 > sh.cutoff_r2 {
                            continue;
                        }
                        let n = sh.nbf();
                        let off = offs[si];
                        sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
                        for m in 0..n {
                            if exact || buf[m].abs() > 1e-11 {
                                active.push((off + m, buf[m]));
                            }
                        }
                    }
                    if active.is_empty() {
                        continue;
                    }
                    let mut rho = 0.0;
                    for &(w, coefs) in &occ_mos {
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
    });
    drop(slots);

    if !completed {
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
    let exact = ctrl.is_some_and(|c| c.exact);
    let [nx, ny, nz] = spec.dims;
    let offs = shell_offsets(&wf.shells);
    let is_ortho = is_orthogonal(&spec.axes);
    let slab_len = ny.checked_mul(nz)?;
    let total = nx.checked_mul(slab_len)?;
    if total == 0 {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return None;
        }
        return Some(ScalarGrid::new(
            spec.origin,
            spec.axes,
            spec.dims,
            Vec::new(),
            kind,
            label,
            false,
        ));
    }
    let mut data = vec![0.0f32; total];
    let done_slabs = AtomicU32::new(0);
    let cancel_step = (ny / 16).max(1);
    let slots: Vec<Mutex<&mut [f32]>> = data.chunks_mut(slab_len).map(Mutex::new).collect();

    let completed = parallel_units(nx, 0, ctrl, |i| {
        let mut slice_mut = slots[i].lock().unwrap_or_else(|e| e.into_inner());
        let mut buf = [0.0f64; 28];
        let mut xy_shells: Vec<usize> = Vec::with_capacity(wf.shells.len());
        let mut active: Vec<(usize, f64)> = Vec::with_capacity(wf.nbf);
        for j in 0..ny {
            if j % cancel_step == 0 && ctrl.is_some_and(EvalControl::is_cancelled) {
                return;
            }
            let base_out = j * nz;
            if is_ortho {
                let x = spec.origin[0] + i as f64 * spec.axes[0][0];
                let y = spec.origin[1] + j as f64 * spec.axes[1][1];
                xy_shells.clear();
                if exact {
                    xy_shells.extend(0..wf.shells.len());
                } else {
                    for (si, sh) in wf.shells.iter().enumerate() {
                        let dx = x - sh.center[0];
                        let dy = y - sh.center[1];
                        if dx * dx + dy * dy <= sh.cutoff_r2 {
                            xy_shells.push(si);
                        }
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
                        if !exact && r2 > sh.cutoff_r2 {
                            continue;
                        }
                        let n = sh.nbf();
                        let off = offs[si];
                        sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
                        for m in 0..n {
                            if exact || buf[m].abs() > 1e-11 {
                                active.push((off + m, buf[m]));
                            }
                        }
                    }
                    if !active.is_empty() {
                        slice_mut[base_out + k] = eval_quad_form(&active, lower_tri) as f32;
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
                        if !exact && r2 > sh.cutoff_r2 {
                            continue;
                        }
                        let n = sh.nbf();
                        let off = offs[si];
                        sh.eval_values(dx, dy, dz, r2, &mut buf[..n]);
                        for m in 0..n {
                            if exact || buf[m].abs() > 1e-11 {
                                active.push((off + m, buf[m]));
                            }
                        }
                    }
                    if !active.is_empty() {
                        slice_mut[base_out + k] = eval_quad_form(&active, lower_tri) as f32;
                    }
                }
            }
        }
        let d = done_slabs.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(c) = ctrl {
            c.set_progress(d as usize, nx);
        }
    });
    drop(slots);

    if !completed {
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
pub(crate) fn voxel_bohr(spec: &GridSpec, i: usize, j: usize, k: usize) -> [f64; 3] {
    let fi = i as f64;
    let fj = j as f64;
    let fk = k as f64;
    [
        spec.origin[0] + fi * spec.axes[0][0] + fj * spec.axes[1][0] + fk * spec.axes[2][0],
        spec.origin[1] + fi * spec.axes[0][1] + fj * spec.axes[1][1] + fk * spec.axes[2][1],
        spec.origin[2] + fi * spec.axes[0][2] + fj * spec.axes[1][2] + fk * spec.axes[2][2],
    ]
}

/// Resolve a requested CPU thread count (`0` = auto, using half of available CPUs) against `available`.
pub(crate) fn resolve_threads(requested: usize, available: usize) -> usize {
    let avail = available.max(1);
    if requested == 0 {
        (avail / 2).max(1)
    } else {
        requested.min(avail)
    }
}

/// Execute work units `0..n_units` dynamically via a shared atomic counter inside
/// `std::thread::scope`. When `threads` is `0`, falls back to `ctrl.threads` (`0` = automatic
/// `max(1, available / 2)`). Returns `false` if cancelled via `ctrl`.
pub(crate) fn parallel_units(
    n_units: usize,
    threads: usize,
    ctrl: Option<&EvalControl>,
    f: impl Fn(usize) + Sync,
) -> bool {
    if ctrl.is_some_and(EvalControl::is_cancelled) {
        return false;
    }
    if n_units == 0 {
        return true;
    }
    let avail = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let requested = if threads != 0 {
        threads
    } else {
        ctrl.map_or(0, |c| c.threads)
    };
    let n_threads = resolve_threads(requested, avail).min(n_units.max(1));
    if n_threads <= 1 {
        for u in 0..n_units {
            if ctrl.is_some_and(EvalControl::is_cancelled) {
                return false;
            }
            f(u);
        }
        return !ctrl.is_some_and(EvalControl::is_cancelled);
    }
    let next = AtomicUsize::new(0);
    let f_ref = &f;
    let next_ref = &next;
    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(move || loop {
                if ctrl.is_some_and(EvalControl::is_cancelled) {
                    break;
                }
                let u = next_ref.fetch_add(1, Ordering::Relaxed);
                if u >= n_units {
                    break;
                }
                f_ref(u);
            });
        }
    });
    !ctrl.is_some_and(EvalControl::is_cancelled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::basis::{Orbital, ShellConvention};
    use crate::chem::Atom;
    use std::time::Instant;

    fn diffuse_fixture() -> Wavefunction {
        let centers = [
            [-6.0, 0.0, 0.0],
            [-2.0, 0.5, -0.3],
            [2.0, -0.4, 0.6],
            [6.0, 0.2, 0.0],
        ];
        let mut atoms = Vec::new();
        let mut coords_bohr = Vec::new();
        let mut nuclear_charges = Vec::new();
        let mut shells = Vec::new();
        for &c in &centers {
            atoms.push(Atom {
                s: "C".into(),
                p: [c[0] as f32, c[1] as f32, c[2] as f32],
            });
            coords_bohr.push(c);
            nuclear_charges.push(6.0);
            // Tight core s-shell (small cutoff_r2), diffuse s-shell, and p-shell
            shells.push(Shell::new(
                c,
                0,
                true,
                ShellConvention::Fchk,
                vec![12.0, 3.5],
                &[0.6, 0.5],
                true,
                true,
            ));
            shells.push(Shell::new(
                c,
                0,
                true,
                ShellConvention::Fchk,
                vec![0.08, 0.025],
                &[0.45, 0.65],
                true,
                true,
            ));
            shells.push(Shell::new(
                c,
                1,
                true,
                ShellConvention::Fchk,
                vec![0.35, 0.09],
                &[0.5, 0.6],
                true,
                true,
            ));
        }
        // Extra remote shell with tiny coefficient (exercises max_c <= 1e-12 screen)
        shells.push(Shell::new(
            [18.0, 0.0, 0.0],
            0,
            true,
            ShellConvention::Fchk,
            vec![0.5],
            &[1.0],
            true,
            true,
        ));
        let nbf: usize = shells.iter().map(Shell::nbf).sum();
        let mut c0 = vec![0.0; nbf];
        let mut c1 = vec![0.0; nbf];
        for i in 0..(nbf - 1) {
            c0[i] = if i % 2 == 0 { 0.22 } else { -0.17 };
            c1[i] = if i % 3 == 0 { -0.19 } else { 0.14 };
        }
        c0[nbf - 1] = 1e-13;
        c1[nbf - 1] = 1e-13;
        Wavefunction {
            atoms,
            coords_bohr,
            nuclear_charges,
            shells,
            nbf,
            n_alpha: 1,
            n_beta: 1,
            unrestricted: true,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: vec![
                Orbital {
                    index_1based: 1,
                    energy_eh: -0.5,
                    occ: 1.0,
                    spin: Spin::Alpha,
                    sym: String::new(),
                    coefs: c0,
                },
                Orbital {
                    index_1based: 2,
                    energy_eh: -0.45,
                    occ: 0.7,
                    spin: Spin::Beta,
                    sym: String::new(),
                    coefs: c1,
                },
            ],
            densities: Vec::new(),
        }
    }

    #[test]
    fn exact_mode_matches_screened_within_cutoff_error() {
        let wf = diffuse_fixture();
        let dm = wf.density_from_orbitals(false);
        // Large padding so most voxels lie outside the tight and diffuse shell cutoffs.
        let spec = grid_spec_from_bounds([-26.0, -20.0, -20.0], [30.0, 20.0, 20.0], GridQuality::Coarse);
        let step = 1.2;
        let spec = GridSpec {
            origin: spec.origin,
            axes: [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
            dims: [48, 34, 34],
        };
        let ctrl_screened = EvalControl::default();
        let ctrl_exact = EvalControl {
            exact: true,
            ..EvalControl::default()
        };

        let t0 = Instant::now();
        let mo_s = eval_orbital_on_grid(&wf, 0, spec, "mo_s".into(), Some(&ctrl_screened)).unwrap();
        let t_mo_s = t0.elapsed();
        let t1 = Instant::now();
        let mo_e = eval_orbital_on_grid(&wf, 0, spec, "mo_e".into(), Some(&ctrl_exact)).unwrap();
        let t_mo_e = t1.elapsed();

        let t2 = Instant::now();
        let rho_s =
            eval_density_from_orbitals_on_grid(&wf, false, spec, "rho_s".into(), Some(&ctrl_screened))
                .unwrap();
        let t_rho_s = t2.elapsed();
        let t3 = Instant::now();
        let rho_e =
            eval_density_from_orbitals_on_grid(&wf, false, spec, "rho_e".into(), Some(&ctrl_exact))
                .unwrap();
        let t_rho_e = t3.elapsed();

        let t4 = Instant::now();
        let dm_s = eval_density_matrix_on_grid(
            &wf,
            &dm,
            FieldKind::Density,
            spec,
            "dm_s".into(),
            Some(&ctrl_screened),
        )
        .unwrap();
        let t_dm_s = t4.elapsed();
        let t5 = Instant::now();
        let dm_e = eval_density_matrix_on_grid(
            &wf,
            &dm,
            FieldKind::Density,
            spec,
            "dm_e".into(),
            Some(&ctrl_exact),
        )
        .unwrap();
        let t_dm_e = t5.elapsed();

        eprintln!(
            "large-padding timing (dims={:?}): MO screened={t_mo_s:?} exact={t_mo_e:?}; \
             rho_orb screened={t_rho_s:?} exact={t_rho_e:?}; rho_dm screened={t_dm_s:?} exact={t_dm_e:?}",
            spec.dims
        );

        let max_diff = |a: &ScalarGrid, b: &ScalarGrid| -> f64 {
            a.data
                .iter()
                .zip(&b.data)
                .map(|(&x, &y)| (x as f64 - y as f64).abs())
                .fold(0.0_f64, f64::max)
        };
        let d_mo = max_diff(&mo_s, &mo_e);
        let d_rho = max_diff(&rho_s, &rho_e);
        let d_dm = max_diff(&dm_s, &dm_e);
        assert!(d_mo <= 1e-6, "MO screened vs exact max diff = {d_mo:.3e}");
        assert!(d_rho <= 1e-6, "rho_orb screened vs exact max diff = {d_rho:.3e}");
        assert!(d_dm <= 1e-6, "rho_dm screened vs exact max diff = {d_dm:.3e}");

        // Exact grid and exact point evaluators must agree closely; screened/exact point checks too.
        let [_, ny, nz] = spec.dims;
        for (i, j, k) in [(24, 17, 17), (10, 8, 9), (40, 17, 17)] {
            let p = voxel_bohr(&spec, i, j, k);
            let idx = (i * ny + j) * nz + k;
            assert!((eval_orbital_at_point(&wf, 0, p, true) as f32 - mo_e.data[idx]).abs() <= 1e-7);
            assert!(
                (eval_density_from_orbitals_at_point(&wf, false, p, true) as f32 - rho_e.data[idx])
                    .abs()
                    <= 1e-7
            );
            assert!(
                (eval_density_matrix_at_point(&wf, &dm, p, true) as f32 - dm_e.data[idx]).abs()
                    <= 1e-7
            );
            let s_diff = (eval_density_from_orbitals_at_point(&wf, true, p, false)
                - eval_density_from_orbitals_at_point(&wf, true, p, true))
            .abs();
            assert!(s_diff <= 1e-6, "spin point diff = {s_diff:.3e}");
        }

        // Verify the remote 1e-13 coefficient shell is screened out normally and included when exact.
        let mut far_wf = diffuse_fixture();
        far_wf.shells.last_mut().unwrap().center = [45.0, 0.0, 0.0];
        let far_spec = GridSpec {
            origin: [45.0, 0.0, 0.0],
            axes: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
            dims: [2, 2, 2],
        };
        let far_s =
            eval_orbital_on_grid(&far_wf, 0, far_spec, "far_s".into(), Some(&ctrl_screened))
                .unwrap();
        let far_e =
            eval_orbital_on_grid(&far_wf, 0, far_spec, "far_e".into(), Some(&ctrl_exact)).unwrap();
        assert_eq!(far_s.data[0], 0.0);
        assert!(far_e.data[0] > 0.0);
    }

    #[test]
    fn dynamic_units_cover_every_index_once() {
        use std::sync::Mutex;

        let n = 137usize;
        let expected: Vec<usize> = (0..n).collect();
        for threads in [1usize, 3, 8] {
            let seen = Mutex::new(Vec::with_capacity(n));
            let completed = parallel_units(n, threads, None, |u| {
                // Deterministic uneven work so workers dynamically claim unequal counts.
                let mut acc = u as u64;
                let iters = (u * 37) % 200;
                for k in 0..iters {
                    acc = acc.wrapping_mul(6364136223846793005).wrapping_add(k as u64);
                }
                std::hint::black_box(acc);
                seen.lock().unwrap().push(u);
            });
            assert!(completed, "threads={threads} should complete");
            let mut got = seen.into_inner().unwrap();
            got.sort_unstable();
            assert_eq!(got, expected, "threads={threads} missed or duplicated indices");
        }

        // Zero units returns true without invoking the closure.
        let empty_called = std::sync::atomic::AtomicBool::new(false);
        assert!(parallel_units(0, 3, None, |_| {
            empty_called.store(true, Ordering::Relaxed);
        }));
        assert!(!empty_called.load(Ordering::Relaxed));
    }

    #[test]
    fn resolve_threads_defaults_to_half_available_cpus() {
        assert_eq!(resolve_threads(0, 0), 1);
        assert_eq!(resolve_threads(0, 1), 1);
        assert_eq!(resolve_threads(0, 2), 1);
        assert_eq!(resolve_threads(0, 3), 1);
        assert_eq!(resolve_threads(0, 4), 2);
        assert_eq!(resolve_threads(0, 7), 3);
        assert_eq!(resolve_threads(0, 8), 4);
        assert_eq!(resolve_threads(0, 12), 6);
        assert_eq!(resolve_threads(0, 16), 8);
        assert_eq!(resolve_threads(0, 32), 16);
        // Explicit non-zero requests are honored up to `available`.
        assert_eq!(resolve_threads(1, 8), 1);
        assert_eq!(resolve_threads(7, 8), 7);
        assert_eq!(resolve_threads(32, 8), 8);
    }

    #[test]
    fn thread_cap_is_respected() {
        use std::collections::HashSet;
        use std::sync::Mutex;
        use std::thread::ThreadId;

        for requested in [1usize, 2, 3] {
            let ids: Mutex<HashSet<ThreadId>> = Mutex::new(HashSet::new());
            let completed = parallel_units(64, requested, None, |u| {
                let mut acc = u as u64;
                for k in 0..1000 {
                    acc = acc.wrapping_mul(2862933555777941757).wrapping_add(k);
                }
                std::hint::black_box(acc);
                ids.lock().unwrap().insert(std::thread::current().id());
            });
            assert!(completed, "requested={requested} should complete");
            let count = ids.into_inner().unwrap().len();
            assert!(
                (1..=requested).contains(&count),
                "requested={requested}, observed {count} distinct threads"
            );
        }

        // Pre-cancelled EvalControl returns false without executing any unit (including n=0).
        let cancelled = EvalControl::default();
        cancelled.cancel.store(true, Ordering::Relaxed);
        let ran = AtomicU32::new(0);
        assert!(!parallel_units(32, 3, Some(&cancelled), |_| {
            ran.fetch_add(1, Ordering::Relaxed);
        }));
        assert_eq!(ran.load(Ordering::Relaxed), 0);
        assert!(!parallel_units(0, 3, Some(&cancelled), |_| {
            ran.fetch_add(1, Ordering::Relaxed);
        }));

        // Cancelling mid-run stops claiming new units and returns false.
        let mid_cancel = EvalControl::default();
        let started = AtomicU32::new(0);
        assert!(!parallel_units(256, 2, Some(&mid_cancel), |u| {
            started.fetch_add(1, Ordering::Relaxed);
            if u == 0 {
                mid_cancel.cancel.store(true, Ordering::Relaxed);
            }
            let mut acc = u as u64;
            for k in 0..5000 {
                acc = acc.wrapping_mul(6364136223846793005).wrapping_add(k);
            }
            std::hint::black_box(acc);
        }));
        assert!(started.load(Ordering::Relaxed) < 256);
    }

    #[test]
    fn set_progress_is_monotonic_under_out_of_order_calls() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = Arc::clone(&calls);
        let ctrl = EvalControl {
            on_progress: Some(Arc::new(move || {
                calls_cb.fetch_add(1, Ordering::Relaxed);
            })),
            ..EvalControl::default()
        };

        // Zero total is ignored.
        ctrl.set_progress(5, 0);
        assert_eq!(ctrl.progress.load(Ordering::Relaxed), 0);
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        // Out-of-order lower/equal updates must neither regress progress nor spuriously fire callback.
        ctrl.set_progress(4, 10); // 400
        assert_eq!(ctrl.progress.load(Ordering::Relaxed), 400);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        ctrl.set_progress(2, 10); // stale 200
        assert_eq!(ctrl.progress.load(Ordering::Relaxed), 400);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        ctrl.set_progress(4, 10); // duplicate 400
        assert_eq!(ctrl.progress.load(Ordering::Relaxed), 400);
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        ctrl.set_progress(10, 10); // 1000
        assert_eq!(ctrl.progress.load(Ordering::Relaxed), 1000);
        assert_eq!(calls.load(Ordering::Relaxed), 2);

        ctrl.set_progress(9, 10); // stale 900 after completion
        assert_eq!(ctrl.progress.load(Ordering::Relaxed), 1000);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
}
