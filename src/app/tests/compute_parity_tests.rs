//! Parity harness, reusable fixture library, and baseline comparison table for GPU compute offload.

use crate::chem::basis::{
    compute_overlap_matrix, DensityMatrix, Orbital, OrbitalOccupationKind, Shell, ShellConvention,
    Spin, Wavefunction,
};
use crate::chem::esp::{EspEvaluator, NUM_ESP_TIERS, angular_tier};
use crate::chem::grid::{FieldKind, BOHR_TO_ANG};
use crate::chem::orbital_eval::{
    auto_grid_spec, eval_density_from_orbitals_on_grid, eval_density_matrix_on_grid,
    eval_orbital_on_grid, voxel_bohr, EvalControl, GridQuality, GridSpec,
};
use crate::chem::probes::{within_tolerance, ProbeKind};
use crate::chem::screening::ScreeningAccuracy;
use crate::chem::Atom;
use crate::gpu::compute::density::{eval_density_from_orbitals_gpu, eval_density_matrix_gpu};
use crate::gpu::compute::device::ComputeDevice;
use crate::gpu::compute::esp::{
    eval_esp_grid_gpu, eval_esp_pair_range_gpu, eval_esp_points_gpu,
    eval_esp_points_gpu_force_direct,
};
use crate::gpu::compute::esp_buffers::{EspGpuPlan, MAX_ESP_BATCH_BYTES};
use crate::gpu::compute::orbitals::{eval_orbital_on_grid_gpu, eval_orbital_on_grid_gpu_unscreened};
use std::sync::Arc;

/// Cases that currently run on the existing GPU kernels but fail pre-flight or full-field parity.
/// Must shrink to empty by the end of Phase 4.
const BASELINE_KNOWN_FAIL: &[&str] = &[];

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(super) enum FieldUnderTest {
    Mo(usize),
    TotalDensity,
    SpinDensity,
    Matrix(usize),
    MatrixDiff(usize, usize),
    EspPoints,
    EspGrid,
}

pub(super) struct ParityReport {
    pub(super) max_diff: f64,
    pub(super) rms_diff: f64,
    pub(super) n_fail: usize,
    pub(super) worst_fail: Option<(usize, f32, f32, f64, f64)>,
}

/// Return `(max |gpu - cpu|, rms(gpu - cpu))` in `f64` precision.
pub(super) fn parity_stats(gpu: &[f32], cpu: &[f32]) -> (f64, f64) {
    assert_eq!(gpu.len(), cpu.len(), "parity_stats length mismatch");
    if gpu.is_empty() {
        return (0.0, 0.0);
    }
    let mut max_d = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for (&g, &c) in gpu.iter().zip(cpu.iter()) {
        let gf = g as f64;
        let cf = c as f64;
        if !gf.is_finite() || !cf.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        let d = (gf - cf).abs();
        if d > max_d {
            max_d = d;
        }
        sum_sq += d * d;
    }
    (max_d, (sum_sq / gpu.len() as f64).sqrt())
}

pub(super) fn evaluate_parity(
    kind: ProbeKind,
    gpu: &[f32],
    cpu: &[f32],
    skip: &[bool],
) -> ParityReport {
    assert_eq!(gpu.len(), cpu.len(), "GPU/CPU length mismatch");
    assert_eq!(gpu.len(), skip.len(), "skip mask length mismatch");
    let (abs_tol, rel_tol) = kind.tolerances();
    let mut max_diff = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut counted = 0usize;
    let mut n_fail = 0usize;
    let mut worst_fail: Option<(usize, f32, f32, f64, f64)> = None;

    for i in 0..gpu.len() {
        if skip[i] {
            continue;
        }
        let g = gpu[i] as f64;
        let c = cpu[i] as f64;
        counted += 1;
        let tol = if c.is_finite() {
            abs_tol + rel_tol * c.abs()
        } else {
            f64::NAN
        };
        let d = if g.is_finite() && c.is_finite() {
            (g - c).abs()
        } else {
            f64::INFINITY
        };
        if d > max_diff {
            max_diff = d;
        }
        if sum_sq.is_finite() && d.is_finite() {
            sum_sq += d * d;
        } else {
            sum_sq = f64::INFINITY;
        }
        if !within_tolerance(kind, g, c) {
            n_fail += 1;
            let excess = if d.is_finite() && tol.is_finite() {
                d - tol
            } else {
                f64::INFINITY
            };
            let replace = match worst_fail {
                None => true,
                Some((_, _, _, prev_d, prev_tol)) => {
                    let prev_excess = if prev_d.is_finite() && prev_tol.is_finite() {
                        prev_d - prev_tol
                    } else {
                        f64::INFINITY
                    };
                    excess > prev_excess
                }
            };
            if replace {
                worst_fail = Some((i, gpu[i], cpu[i], d, tol));
            }
        }
    }

    let rms_diff = if counted == 0 {
        0.0
    } else if sum_sq.is_finite() {
        (sum_sq / counted as f64).sqrt()
    } else {
        f64::INFINITY
    };
    ParityReport {
        max_diff,
        rms_diff,
        n_fail,
        worst_fail,
    }
}

/// Print one parity table row (`label dmax drms n_fail`) and assert zero failures outside `skip`.
#[allow(dead_code)]
pub(super) fn assert_within(
    kind: ProbeKind,
    gpu: &[f32],
    cpu: &[f32],
    skip: &[bool],
    label: &str,
) {
    let report = evaluate_parity(kind, gpu, cpu, skip);
    println!(
        "{label:<44} {:>11.3e} {:>11.3e} {:>7}",
        report.max_diff, report.rms_diff, report.n_fail
    );
    if report.n_fail > 0 {
        let detail = report
            .worst_fail
            .map(|(idx, g, c, d, tol)| {
                format!(" (worst idx={idx}: gpu={g:.6e} cpu={c:.6e} |d|={d:.3e} tol={tol:.3e})")
            })
            .unwrap_or_default();
        panic!(
            "{label}: {} values exceeded {} tolerance (dmax={:.3e}, drms={:.3e}){detail}",
            report.n_fail,
            kind.label(),
            report.max_diff,
            report.rms_diff
        );
    }
}

fn is_near_nucleus(p: [f64; 3], nuclei: &[[f64; 3]]) -> bool {
    const MIN_D: f64 = 0.3;
    const MIN_D2: f64 = MIN_D * MIN_D;
    for n in nuclei {
        let dx = p[0] - n[0];
        let dy = p[1] - n[1];
        let dz = p[2] - n[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < MIN_D2 || (d2 < 0.0901 && d2.sqrt() < MIN_D) {
            return true;
        }
    }
    false
}

/// Mask of grid voxels strictly closer than `0.3` bohr to any nucleus (x-outer / z-inner order).
pub(super) fn near_nucleus_mask(spec: &GridSpec, nuclei: &[[f64; 3]]) -> Vec<bool> {
    let [nx, ny, nz] = spec.dims;
    let mut mask = vec![false; nx * ny * nz];
    if nuclei.is_empty() {
        return mask;
    }
    for i in 0..nx {
        for j in 0..ny {
            let row = (i * ny + j) * nz;
            for k in 0..nz {
                mask[row + k] = is_near_nucleus(voxel_bohr(spec, i, j, k), nuclei);
            }
        }
    }
    mask
}

fn near_nucleus_point_mask(points: &[[f64; 3]], nuclei: &[[f64; 3]]) -> Vec<bool> {
    points.iter().map(|&p| is_near_nucleus(p, nuclei)).collect()
}

/// Open a headless compute device, allowing software adapters only when `CMDVIEW_ALLOW_SOFTWARE_GPU=1`.
pub(super) fn test_device() -> Option<Arc<ComputeDevice>> {
    ComputeDevice::open_headless(crate::app::settings::env_allow_software_gpu()).ok()
}

/// Evaluate a field on `spec` using the unscreened CPU `f64` reference (`EvalControl.exact = true`).
pub(super) fn cpu_exact_grid(field: FieldUnderTest, wf: &Wavefunction, spec: &GridSpec) -> Vec<f32> {
    let ctrl = EvalControl {
        exact: true,
        ..Default::default()
    };
    match field {
        FieldUnderTest::Mo(idx) => eval_orbital_on_grid(wf, idx, *spec, "mo".into(), Some(&ctrl))
            .expect("cpu_exact_grid Mo failed")
            .data,
        FieldUnderTest::TotalDensity => {
            eval_density_from_orbitals_on_grid(wf, false, *spec, "rho".into(), Some(&ctrl))
                .expect("cpu_exact_grid TotalDensity failed")
                .data
        }
        FieldUnderTest::SpinDensity => {
            eval_density_from_orbitals_on_grid(wf, true, *spec, "spin".into(), Some(&ctrl))
                .expect("cpu_exact_grid SpinDensity failed")
                .data
        }
        FieldUnderTest::Matrix(idx) => {
            let dm = &wf.densities[idx];
            let kind = if dm.is_spin {
                FieldKind::SpinDensity
            } else {
                FieldKind::Density
            };
            eval_density_matrix_on_grid(wf, &dm.lower_tri, kind, *spec, "dm".into(), Some(&ctrl))
                .expect("cpu_exact_grid Matrix failed")
                .data
        }
        FieldUnderTest::MatrixDiff(a, b) => {
            let la = &wf.densities[a].lower_tri;
            let lb = &wf.densities[b].lower_tri;
            assert_eq!(la.len(), lb.len(), "MatrixDiff density length mismatch");
            let diff: Vec<f64> = la.iter().zip(lb.iter()).map(|(&x, &y)| x - y).collect();
            eval_density_matrix_on_grid(
                wf,
                &diff,
                FieldKind::DensityDiff,
                *spec,
                "diff".into(),
                Some(&ctrl),
            )
            .expect("cpu_exact_grid MatrixDiff failed")
            .data
        }
        FieldUnderTest::EspGrid => {
            let dm = wf
                .total_density_lower_tri()
                .expect("cpu_exact_grid EspGrid requires total density");
            EspEvaluator::new(wf, &dm)
                .eval_on_grid(*spec, "esp".into(), Some(&ctrl))
                .expect("cpu_exact_grid EspGrid failed")
                .data
        }
        FieldUnderTest::EspPoints => {
            panic!("cpu_exact_grid does not handle EspPoints; use EspEvaluator::eval_points")
        }
    }
}

fn make_atom(sym: &str, bohr: [f64; 3]) -> Atom {
    Atom {
        s: sym.to_string(),
        p: [
            (bohr[0] * BOHR_TO_ANG) as f32,
            (bohr[1] * BOHR_TO_ANG) as f32,
            (bohr[2] * BOHR_TO_ANG) as f32,
        ],
    }
}

fn normalize_l2(mut v: Vec<f64>) -> Vec<f64> {
    let n = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if n > 0.0 {
        for x in &mut v {
            *x /= n;
        }
    }
    v
}

fn s_dot(s_mat: &[f64], nbf: usize, a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (i, &ai) in a.iter().enumerate().take(nbf) {
        if ai == 0.0 {
            continue;
        }
        let row = i * nbf;
        let mut inner = 0.0;
        for (j, &bj) in b.iter().enumerate().take(nbf) {
            inner += s_mat[row + j] * bj;
        }
        sum += ai * inner;
    }
    sum
}

/// Gram-Schmidt orthonormalize orbitals under the AO overlap matrix `S` so `Tr(P S) = sum(occ)`.
fn s_orthonormalize(shells: &[Shell], vecs: &mut [Vec<f64>]) {
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let s_mat = compute_overlap_matrix(shells);
    for i in 0..vecs.len() {
        for j in 0..i {
            let proj = s_dot(&s_mat, nbf, &vecs[j], &vecs[i]);
            let vj = vecs[j].clone();
            for k in 0..nbf {
                vecs[i][k] -= proj * vj[k];
            }
        }
        let n2 = s_dot(&s_mat, nbf, &vecs[i], &vecs[i]);
        let inv = 1.0 / n2.max(1e-18).sqrt();
        for x in &mut vecs[i] {
            *x *= inv;
        }
    }
}

fn grid_sample_points(spec: &GridSpec, target: usize) -> Vec<[f64; 3]> {
    let [nx, ny, nz] = spec.dims;
    let total = nx * ny * nz;
    if total == 0 || target == 0 {
        return Vec::new();
    }
    let step = (total / target).max(1);
    let mut pts = Vec::with_capacity(total.div_ceil(step));
    let ny_nz = ny * nz;
    let mut idx = 0usize;
    while idx < total {
        let i = idx / ny_nz;
        let j = (idx / nz) % ny;
        let k = idx % nz;
        pts.push(voxel_bohr(spec, i, j, k));
        idx += step;
    }
    pts
}

/// Two-centre shell-pair fixture covering angular momenta `s` through `i` (pure or Cartesian).
pub(super) fn fx_pair(
    la: usize,
    lb: usize,
    pure: bool,
    alpha_a: f64,
    alpha_b: f64,
) -> (Wavefunction, GridSpec) {
    let ca = [-0.75, 0.0, 0.0];
    let cb = [0.75, 0.0, 0.0];
    let sha = Shell::new(
        ca,
        la as u8,
        pure,
        ShellConvention::Fchk,
        vec![alpha_a],
        &[1.0],
        true,
        true,
    );
    let shb = Shell::new(
        cb,
        lb as u8,
        pure,
        ShellConvention::Fchk,
        vec![alpha_b],
        &[1.0],
        true,
        true,
    );
    let na = sha.nbf();
    let nb = shb.nbf();
    let nbf = na + nb;
    let mut c0 = Vec::with_capacity(nbf);
    for k in 0..na {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        c0.push(sign * (0.55 + 0.45 * (k as f64 * 1.37 + 0.5).cos()));
    }
    for k in 0..nb {
        let sign = if k % 2 == 0 { -1.0 } else { 1.0 };
        c0.push(sign * (0.55 + 0.45 * (k as f64 * 1.71 + 0.2).sin()));
    }
    let c0 = normalize_l2(c0);

    let mut wf = Wavefunction {
        atoms: vec![make_atom("H", ca), make_atom("H", cb)],
        coords_bohr: vec![ca, cb],
        nuclear_charges: vec![1.0, 1.0],
        shells: vec![sha, shb],
        nbf,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vec![Orbital {
            index_1based: 1,
            energy_eh: -0.5,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs: c0,
        }],
        densities: Vec::new(),
    };
    let total = wf.density_from_orbitals(false);
    wf.densities.push(DensityMatrix {
        label: "Total SCF Density".into(),
        is_spin: false,
        lower_tri: total,
    });
    let spec = GridSpec {
        origin: [-2.475, -2.025, -2.025],
        axes: [[0.45, 0.0, 0.0], [0.0, 0.45, 0.0], [0.0, 0.0, 0.45]],
        dims: [12, 10, 10],
    };
    (wf, spec)
}

/// Single-centre extreme exponent contrast (`alpha = 0.01` and `1e5`).
pub(super) fn fx_diffuse_tight() -> (Wavefunction, GridSpec) {
    let c = [0.0, 0.0, 0.0];
    let sh_diff = Shell::new(
        c,
        0,
        true,
        ShellConvention::Fchk,
        vec![0.01],
        &[1.0],
        true,
        true,
    );
    let sh_tight = Shell::new(
        c,
        0,
        true,
        ShellConvention::Fchk,
        vec![1e5],
        &[1.0],
        true,
        true,
    );
    let mut vecs = vec![vec![0.6, 0.8]];
    s_orthonormalize(&[sh_diff.clone(), sh_tight.clone()], &mut vecs);
    let mut wf = Wavefunction {
        atoms: vec![make_atom("He", c)],
        coords_bohr: vec![c],
        nuclear_charges: vec![2.0],
        shells: vec![sh_diff, sh_tight],
        nbf: 2,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vec![Orbital {
            index_1based: 1,
            energy_eh: -1.0,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: "A1".into(),
            coefs: vecs.remove(0),
        }],
        densities: Vec::new(),
    };
    let total = wf.density_from_orbitals(false);
    wf.densities.push(DensityMatrix {
        label: "Total SCF Density".into(),
        is_spin: false,
        lower_tri: total,
    });
    let spec = GridSpec {
        origin: [-8.0, -8.0, -8.0],
        axes: [[0.8, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.8]],
        dims: [21, 21, 21],
    };
    (wf, spec)
}

/// Unrestricted fixture whose alpha/beta core orbitals match to `1e-6` while valence differs
/// on a displaced centre, yielding both severe cancellation (`|rho_s|/rho_tot < 1e-3`) and
/// spin-polarized regions.
pub(super) fn fx_open_shell_cancellation() -> (Wavefunction, GridSpec) {
    let c0 = [-0.8, 0.0, 0.0];
    let c1 = [0.8, 0.0, 0.0];
    let c2 = [4.0, 0.0, 0.0];
    let shells = vec![
        Shell::new(c0, 0, true, ShellConvention::Fchk, vec![20.0], &[1.0], true, true),
        Shell::new(c0, 0, true, ShellConvention::Fchk, vec![3.0], &[1.0], true, true),
        Shell::new(c1, 0, true, ShellConvention::Fchk, vec![16.0], &[1.0], true, true),
        Shell::new(c1, 0, true, ShellConvention::Fchk, vec![2.5], &[1.0], true, true),
        Shell::new(c2, 0, true, ShellConvention::Fchk, vec![0.45], &[1.0], true, true),
    ];
    let orbs = vec![
        Orbital {
            index_1based: 1,
            energy_eh: -4.0,
            occ: 1.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs: vec![0.75, 0.25, 0.0, 0.0, 0.0],
        },
        Orbital {
            index_1based: 1,
            energy_eh: -4.0,
            occ: 1.0,
            spin: Spin::Beta,
            sym: "A".into(),
            coefs: vec![0.75 + 1e-6, 0.25 - 1e-6, 0.0, 0.0, 0.0],
        },
        Orbital {
            index_1based: 2,
            energy_eh: -3.2,
            occ: 1.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs: vec![0.0, 0.0, 0.78, 0.22, 0.0],
        },
        Orbital {
            index_1based: 2,
            energy_eh: -3.2,
            occ: 1.0,
            spin: Spin::Beta,
            sym: "A".into(),
            coefs: vec![0.0, 0.0, 0.78 - 1e-6, 0.22 + 1e-6, 0.0],
        },
        Orbital {
            index_1based: 3,
            energy_eh: -0.3,
            occ: 1.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs: vec![0.0, 0.0, 0.0, 0.0, 1.0],
        },
    ];
    let mut wf = Wavefunction {
        atoms: vec![make_atom("Li", c0), make_atom("He", c1), make_atom("H", c2)],
        coords_bohr: vec![c0, c1, c2],
        nuclear_charges: vec![2.0, 2.0, 1.0],
        shells,
        nbf: 5,
        n_alpha: 3,
        n_beta: 2,
        unrestricted: true,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: orbs,
        densities: Vec::new(),
    };
    let total = wf.density_from_orbitals(false);
    let spin = wf.density_from_orbitals(true);
    wf.densities.push(DensityMatrix {
        label: "Total SCF Density".into(),
        is_spin: false,
        lower_tri: total,
    });
    wf.densities.push(DensityMatrix {
        label: "Spin SCF Density".into(),
        is_spin: true,
        lower_tri: spin,
    });
    let spec = GridSpec {
        origin: [-1.8, -1.8, -1.8],
        axes: [[0.35, 0.0, 0.0], [0.0, 0.35, 0.0], [0.0, 0.0, 0.35]],
        dims: [23, 11, 11],
    };
    (wf, spec)
}

/// Lattice of `n_centres` s-shells with coherent weak off-diagonal blocks `P_AB = 1e-9`.
pub(super) fn fx_many_weak_blocks(n_centres: usize) -> (Wavefunction, GridSpec) {
    assert!(n_centres > 0, "fx_many_weak_blocks requires n_centres > 0");
    let side = (n_centres as f64).cbrt().ceil() as usize;
    let spacing = 2.5_f64;
    let offset = 0.5 * (side - 1) as f64 * spacing;

    let mut atoms = Vec::with_capacity(n_centres);
    let mut coords = Vec::with_capacity(n_centres);
    let mut charges = Vec::with_capacity(n_centres);
    let mut shells = Vec::with_capacity(n_centres);
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for idx in 0..n_centres {
        let ix = idx % side;
        let iy = (idx / side) % side;
        let iz = idx / (side * side);
        let p = [
            ix as f64 * spacing - offset,
            iy as f64 * spacing - offset,
            iz as f64 * spacing - offset,
        ];
        for c in 0..3 {
            mn[c] = mn[c].min(p[c]);
            mx[c] = mx[c].max(p[c]);
        }
        atoms.push(make_atom("H", p));
        coords.push(p);
        charges.push(1.0);
        shells.push(Shell::new(
            p,
            0,
            true,
            ShellConvention::Fchk,
            vec![0.6],
            &[1.0],
            true,
            true,
        ));
    }
    let nbf = n_centres;
    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for i in 0..nbf {
        let row = i * (i + 1) / 2;
        for j in 0..i {
            tri[row + j] = 1e-9;
        }
        tri[row + i] = 1.0;
    }
    let c_mo = vec![1.0 / (nbf as f64).sqrt(); nbf];
    let wf = Wavefunction {
        atoms,
        coords_bohr: coords,
        nuclear_charges: charges,
        shells,
        nbf,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vec![Orbital {
            index_1based: 1,
            energy_eh: -0.5,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs: c_mo,
        }],
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri,
        }],
    };
    let dims = [10usize, 10, 10];
    let pad = 2.0_f64;
    let mut origin = [0.0; 3];
    let mut step = [0.0; 3];
    for c in 0..3 {
        origin[c] = mn[c] - pad;
        let span = (mx[c] + pad) - origin[c];
        step[c] = (span / (dims[c] - 1) as f64).max(0.5);
    }
    let spec = GridSpec {
        origin,
        axes: [[step[0], 0.0, 0.0], [0.0, step[1], 0.0], [0.0, 0.0, step[2]]],
        dims,
    };
    (wf, spec)
}

/// Compact basis on an octahedral frame sized so `Medium` quality yields `>= 1,000,000` voxels.
pub(super) fn fx_large_grid() -> (Wavefunction, GridSpec) {
    let coords = vec![
        [-5.1, 0.0, 0.0],
        [5.1, 0.0, 0.0],
        [0.0, -5.1, 0.0],
        [0.0, 5.1, 0.0],
        [0.0, 0.0, -5.1],
        [0.0, 0.0, 5.1],
    ];
    let mut atoms = Vec::with_capacity(coords.len());
    let mut shells = Vec::with_capacity(8);
    for (i, &p) in coords.iter().enumerate() {
        atoms.push(make_atom("H", p));
        shells.push(Shell::new(
            p,
            0,
            true,
            ShellConvention::Fchk,
            vec![0.5],
            &[1.0],
            true,
            true,
        ));
        if i < 2 {
            shells.push(Shell::new(
                p,
                1,
                true,
                ShellConvention::Fchk,
                vec![0.5],
                &[1.0],
                true,
                true,
            ));
        }
    }
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let coefs = normalize_l2(
        (0..nbf)
            .map(|k| {
                let s = if k % 2 == 0 { 1.0 } else { -1.0 };
                s * (0.6 + 0.4 * (k as f64 * 1.1).cos())
            })
            .collect(),
    );
    let mut wf = Wavefunction {
        atoms,
        coords_bohr: coords.clone(),
        nuclear_charges: vec![1.0; coords.len()],
        shells,
        nbf,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vec![Orbital {
            index_1based: 1,
            energy_eh: -0.5,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs,
        }],
        densities: Vec::new(),
    };
    let total = wf.density_from_orbitals(false);
    wf.densities.push(DensityMatrix {
        label: "Total SCF Density".into(),
        is_spin: false,
        lower_tri: total,
    });
    let spec = auto_grid_spec(&wf.coords_bohr, GridQuality::Medium);
    let n_vox = spec.dims[0] * spec.dims[1] * spec.dims[2];
    assert!(
        n_vox >= 1_000_000,
        "fx_large_grid must have >= 1M voxels, got {n_vox}"
    );
    (wf, spec)
}

/// Homonuclear diatomic with cross-pair centre at the origin (`gamma = 1.0`), sweeping
/// `T = gamma * r^2` from `1e-6` to `1e3` and hitting every CPU/GPU Boys branch boundary +/- 1%.
pub(super) fn fx_esp_t_sweep() -> (Wavefunction, Vec<[f64; 3]>) {
    let ca = [-1.0, 0.0, 0.0];
    let cb = [1.0, 0.0, 0.0];
    let shells = vec![
        Shell::new(ca, 0, true, ShellConvention::Fchk, vec![0.5], &[1.0], true, true),
        Shell::new(ca, 2, true, ShellConvention::Fchk, vec![0.5], &[1.0], true, true),
        Shell::new(cb, 0, true, ShellConvention::Fchk, vec![0.5], &[1.0], true, true),
        Shell::new(cb, 1, true, ShellConvention::Fchk, vec![0.5], &[1.0], true, true),
    ];
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mut c0 = (0..nbf)
        .map(|k| 0.55 + 0.45 * (k as f64 * 1.43 + 0.2).cos())
        .collect::<Vec<_>>();
    let mut vecs = vec![c0.clone()];
    s_orthonormalize(&shells, &mut vecs);
    c0 = vecs.remove(0);

    let mut wf = Wavefunction {
        atoms: vec![make_atom("H", ca), make_atom("H", cb)],
        coords_bohr: vec![ca, cb],
        nuclear_charges: vec![1.0, 1.0],
        shells,
        nbf,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vec![Orbital {
            index_1based: 1,
            energy_eh: -0.5,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs: c0,
        }],
        densities: Vec::new(),
    };
    let total = wf.density_from_orbitals(false);
    wf.densities.push(DensityMatrix {
        label: "Total SCF Density".into(),
        is_spin: false,
        lower_tri: total,
    });

    // Non-axis-aligned unit direction keeping distance >= 0.98 bohr from both nuclei at all r >= 0.
    let dir = [0.2_f64, 0.7_f64, 0.47_f64.sqrt()];
    let mut t_values = Vec::new();
    for k in 0..=18 {
        t_values.push(10.0_f64.powf(-6.0 + 0.5 * k as f64));
    }
    for boundary in [1e-10_f64, 1e-8, 1e-5, 14.0, 18.0, 26.0, 30.0, 36.0, 42.0] {
        for mult in [0.99_f64, 1.0, 1.01] {
            t_values.push(boundary * mult);
        }
    }
    t_values.sort_by(f64::total_cmp);
    t_values.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * b.abs());

    let points = t_values
        .into_iter()
        .map(|t| {
            let r = t.sqrt();
            [r * dir[0], r * dir[1], r * dir[2]]
        })
        .collect();
    (wf, points)
}

/// Strictly neutral molecule (`Tr(P S) = sum(Z)`) with far-field probe points where `|V| < 1e-3`.
pub(super) fn fx_esp_cancellation() -> (Wavefunction, Vec<[f64; 3]>) {
    let co = [0.0, 0.0, 0.0];
    let ch1 = [-1.4, 1.1, 0.0];
    let ch2 = [1.4, 1.1, 0.0];
    let shells = vec![
        Shell::new(co, 0, true, ShellConvention::Fchk, vec![3.5], &[1.0], true, true),
        Shell::new(co, 0, true, ShellConvention::Fchk, vec![0.8], &[1.0], true, true),
        Shell::new(co, 1, true, ShellConvention::Fchk, vec![0.9], &[1.0], true, true),
        Shell::new(ch1, 0, true, ShellConvention::Fchk, vec![0.6], &[1.0], true, true),
        Shell::new(ch2, 0, true, ShellConvention::Fchk, vec![0.6], &[1.0], true, true),
    ];
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mut vecs = vec![
        vec![0.9, 0.15, 0.0, 0.0, 0.0, 0.05, 0.05],
        vec![0.0, 0.65, 0.0, 0.35, 0.0, 0.35, 0.35],
        vec![0.0, 0.0, 0.6, 0.0, 0.0, 0.55, -0.55],
    ];
    debug_assert!(vecs.iter().all(|v| v.len() == nbf));
    s_orthonormalize(&shells, &mut vecs);

    let mut wf = Wavefunction {
        atoms: vec![
            make_atom("O", co),
            make_atom("H", ch1),
            make_atom("H", ch2),
        ],
        coords_bohr: vec![co, ch1, ch2],
        nuclear_charges: vec![4.0, 1.0, 1.0],
        shells,
        nbf,
        n_alpha: 3,
        n_beta: 3,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vecs
            .into_iter()
            .enumerate()
            .map(|(i, coefs)| Orbital {
                index_1based: i + 1,
                energy_eh: -1.5 + 0.5 * i as f64,
                occ: 2.0,
                spin: Spin::Alpha,
                sym: "A".into(),
                coefs,
            })
            .collect(),
        densities: Vec::new(),
    };
    let total = wf.density_from_orbitals(false);
    wf.densities.push(DensityMatrix {
        label: "Total SCF Density".into(),
        is_spin: false,
        lower_tri: total,
    });

    let inv_s3 = 1.0 / 3.0_f64.sqrt();
    let dirs = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [inv_s3, inv_s3, inv_s3],
        [-inv_s3, inv_s3, -inv_s3],
        [inv_s3, -inv_s3, inv_s3],
        [-inv_s3, -inv_s3, -inv_s3],
    ];
    let mut points = Vec::new();
    for r in [2.5_f64, 5.0, 15.0, 25.0, 40.0, 60.0, 80.0, 100.0] {
        for d in dirs {
            points.push([r * d[0], r * d[1], r * d[2]]);
        }
    }
    (wf, points)
}

enum CaseOutcome {
    Skip(&'static str),
    Ran {
        max_diff: f64,
        rms_diff: f64,
        n_fail: usize,
        note: String,
    },
    Err(String),
}

#[derive(Default)]
struct BaselineTally {
    known_fails: Vec<String>,
    unexpected_fails: Vec<String>,
    unexpected_passes: Vec<String>,
}

fn run_grid_case(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    spec: &GridSpec,
    field: FieldUnderTest,
    label: &str,
    tally: &mut BaselineTally,
) {
    let is_cart_hi = wf.shells.iter().any(|sh| sh.l >= 5 && !sh.pure);
    let outcome = match field {
        _ if is_cart_hi => CaseOutcome::Skip("unsupported"),
        FieldUnderTest::EspGrid => {
            let dm = wf
                .total_density_lower_tri()
                .expect("ESP grid fixture requires total density");
            let eval = Arc::new(EspEvaluator::new(wf, &dm));
            match eval_esp_grid_gpu(dev, &eval, *spec, "esp".into(), None, (0, 1000)) {
                Ok(Some(grid)) => {
                    let cpu = eval
                        .eval_on_grid(*spec, "esp".into(), None)
                        .expect("CPU ESP grid failed")
                        .data;
                    let skip = near_nucleus_mask(spec, &eval.nuc_coords);
                    let r = evaluate_parity(ProbeKind::Esp, &grid.data, &cpu, &skip);
                    CaseOutcome::Ran {
                        max_diff: r.max_diff,
                        rms_diff: r.rms_diff,
                        n_fail: r.n_fail,
                        note: r
                            .worst_fail
                            .map(|(i, g, c, d, t)| {
                                format!("idx={i} g={g:.3e} c={c:.3e} |d|={d:.2e} tol={t:.2e}")
                            })
                            .unwrap_or_default(),
                    }
                }
                Ok(None) => CaseOutcome::Err("unexpected cancel".into()),
                Err(e) => CaseOutcome::Err(e),
            }
        }
        FieldUnderTest::Mo(idx) => {
            match eval_orbital_on_grid_gpu(dev, wf, idx, *spec, "mo".into(), None) {
                Ok(Some(grid)) => {
                    let cpu = cpu_exact_grid(field, wf, spec);
                    let skip = near_nucleus_mask(spec, &wf.coords_bohr);
                    let r = evaluate_parity(ProbeKind::Orbital, &grid.data, &cpu, &skip);
                    CaseOutcome::Ran {
                        max_diff: r.max_diff,
                        rms_diff: r.rms_diff,
                        n_fail: r.n_fail,
                        note: r
                            .worst_fail
                            .map(|(i, g, c, d, t)| {
                                format!("idx={i} g={g:.3e} c={c:.3e} |d|={d:.2e} tol={t:.2e}")
                            })
                            .unwrap_or_default(),
                    }
                }
                Ok(None) => CaseOutcome::Err("unexpected cancel".into()),
                Err(e) => CaseOutcome::Err(e),
            }
        }
        FieldUnderTest::TotalDensity | FieldUnderTest::SpinDensity => {
            let spin_diff = matches!(field, FieldUnderTest::SpinDensity);
            match eval_density_from_orbitals_gpu(dev, wf, spin_diff, *spec, "rho".into(), None) {
                Ok(Some(grid)) => {
                    let cpu = cpu_exact_grid(field, wf, spec);
                    let skip = near_nucleus_mask(spec, &wf.coords_bohr);
                    let r = evaluate_parity(ProbeKind::Density, &grid.data, &cpu, &skip);
                    CaseOutcome::Ran {
                        max_diff: r.max_diff,
                        rms_diff: r.rms_diff,
                        n_fail: r.n_fail,
                        note: r
                            .worst_fail
                            .map(|(i, g, c, d, t)| {
                                format!("idx={i} g={g:.3e} c={c:.3e} |d|={d:.2e} tol={t:.2e}")
                            })
                            .unwrap_or_default(),
                    }
                }
                Ok(None) => CaseOutcome::Err("unexpected None".into()),
                Err(e) => CaseOutcome::Err(e),
            }
        }
        FieldUnderTest::Matrix(idx) => {
            let dm = &wf.densities[idx];
            let kind = if dm.is_spin {
                FieldKind::SpinDensity
            } else {
                FieldKind::Density
            };
            match eval_density_matrix_gpu(dev, wf, &dm.lower_tri, kind, *spec, "dm".into(), None) {
                Ok(Some(grid)) => {
                    let cpu = cpu_exact_grid(field, wf, spec);
                    let skip = near_nucleus_mask(spec, &wf.coords_bohr);
                    let r = evaluate_parity(ProbeKind::Density, &grid.data, &cpu, &skip);
                    CaseOutcome::Ran {
                        max_diff: r.max_diff,
                        rms_diff: r.rms_diff,
                        n_fail: r.n_fail,
                        note: r
                            .worst_fail
                            .map(|(i, g, c, d, t)| {
                                format!("idx={i} g={g:.3e} c={c:.3e} |d|={d:.2e} tol={t:.2e}")
                            })
                            .unwrap_or_default(),
                    }
                }
                Ok(None) => CaseOutcome::Err("unexpected cancel".into()),
                Err(e) => CaseOutcome::Err(e),
            }
        }
        FieldUnderTest::MatrixDiff(a, b) => {
            let la = &wf.densities[a].lower_tri;
            let lb = &wf.densities[b].lower_tri;
            let diff: Vec<f64> = la.iter().zip(lb.iter()).map(|(&x, &y)| x - y).collect();
            match eval_density_matrix_gpu(
                dev,
                wf,
                &diff,
                FieldKind::DensityDiff,
                *spec,
                "diff".into(),
                None,
            ) {
                Ok(Some(grid)) => {
                    let cpu = cpu_exact_grid(field, wf, spec);
                    let skip = near_nucleus_mask(spec, &wf.coords_bohr);
                    let r = evaluate_parity(ProbeKind::Density, &grid.data, &cpu, &skip);
                    CaseOutcome::Ran {
                        max_diff: r.max_diff,
                        rms_diff: r.rms_diff,
                        n_fail: r.n_fail,
                        note: r
                            .worst_fail
                            .map(|(i, g, c, d, t)| {
                                format!("idx={i} g={g:.3e} c={c:.3e} |d|={d:.2e} tol={t:.2e}")
                            })
                            .unwrap_or_default(),
                    }
                }
                Ok(None) => CaseOutcome::Err("unexpected cancel".into()),
                Err(e) => CaseOutcome::Err(e),
            }
        }
        FieldUnderTest::EspPoints => unreachable!("use run_esp_points_case"),
    };

    record_outcome(label, outcome, tally);
}

fn run_esp_points_case(
    dev: &ComputeDevice,
    wf: &Wavefunction,
    points: &[[f64; 3]],
    label: &str,
    tally: &mut BaselineTally,
) {
    let dm = wf
        .total_density_lower_tri()
        .expect("ESP fixture requires total density");
    let eval = Arc::new(EspEvaluator::new(wf, &dm));
    let is_cart_hi = wf.shells.iter().any(|sh| sh.l >= 5 && !sh.pure);
    let outcome = if is_cart_hi {
        CaseOutcome::Skip("unsupported")
    } else {
        match eval_esp_points_gpu(dev, &eval, points, None, (0, 1000)) {
            Ok(Some(gpu)) => {
                let cpu = eval.eval_points(points, None).expect("CPU ESP failed");
                let skip = near_nucleus_point_mask(points, &eval.nuc_coords);
                let r = evaluate_parity(ProbeKind::Esp, &gpu, &cpu, &skip);
                CaseOutcome::Ran {
                    max_diff: r.max_diff,
                    rms_diff: r.rms_diff,
                    n_fail: r.n_fail,
                    note: r
                        .worst_fail
                        .map(|(i, g, c, d, t)| {
                            format!("idx={i} g={g:.3e} c={c:.3e} |d|={d:.2e} tol={t:.2e}")
                        })
                        .unwrap_or_default(),
                }
            }
            Ok(None) => CaseOutcome::Err("unexpected cancel".into()),
            Err(e) => CaseOutcome::Err(e),
        }
    };

    record_outcome(label, outcome, tally);
}

fn record_outcome(label: &str, outcome: CaseOutcome, tally: &mut BaselineTally) {
    let is_known = BASELINE_KNOWN_FAIL.contains(&label);
    match outcome {
        CaseOutcome::Skip(reason) => {
            println!("{label:<44} {:>11} {:>11} {:>7}  SKIP({reason})", "-", "-", "-");
        }
        CaseOutcome::Ran {
            max_diff,
            rms_diff,
            n_fail,
            note,
        } => {
            if n_fail == 0 {
                println!(
                    "{label:<44} {max_diff:>11.3e} {rms_diff:>11.3e} {n_fail:>7}  PASS"
                );
                if is_known {
                    tally.unexpected_passes.push(label.to_string());
                }
            } else if is_known {
                println!(
                    "{label:<44} {max_diff:>11.3e} {rms_diff:>11.3e} {n_fail:>7}  KNOWN-FAIL {note}"
                );
                tally.known_fails.push(label.to_string());
            } else {
                println!(
                    "{label:<44} {max_diff:>11.3e} {rms_diff:>11.3e} {n_fail:>7}  FAIL {note}"
                );
                tally
                    .unexpected_fails
                    .push(format!("{label} (dmax={max_diff:.3e}, n_fail={n_fail})"));
            }
        }
        CaseOutcome::Err(err) => {
            if is_known {
                println!(
                    "{label:<44} {:>11} {:>11} {:>7}  KNOWN-FAIL err={err}",
                    "-", "-", "-"
                );
                tally.known_fails.push(label.to_string());
            } else {
                println!(
                    "{label:<44} {:>11} {:>11} {:>7}  FAIL err={err}",
                    "-", "-", "-"
                );
                tally.unexpected_fails.push(format!("{label} (err={err})"));
            }
        }
    }
}

#[test]
fn parity_stats_math() {
    let (dmax, drms) = parity_stats(&[1.0, 2.0], &[1.0, 2.5]);
    assert_eq!(dmax, 0.5);
    assert_eq!(drms, 0.125_f64.sqrt());
    assert_eq!(parity_stats(&[], &[]), (0.0, 0.0));
}

#[test]
fn fixture_invariants_hold() {
    let (wf_cancel, pts_cancel) = fx_esp_cancellation();
    let dm = wf_cancel.total_density_lower_tri().unwrap();
    let s_mat = compute_overlap_matrix(&wf_cancel.shells);
    let mut elec = 0.0;
    for i in 0..wf_cancel.nbf {
        for j in 0..wf_cancel.nbf {
            let (hi, lo) = if i >= j { (i, j) } else { (j, i) };
            elec += dm[hi * (hi + 1) / 2 + lo] * s_mat[i * wf_cancel.nbf + j];
        }
    }
    let nuc: f64 = wf_cancel.nuclear_charges.iter().sum();
    assert!(
        (elec - nuc).abs() < 1e-10,
        "fx_esp_cancellation must be neutral: elec={elec}, nuc={nuc}"
    );
    let eval = EspEvaluator::new(&wf_cancel, &dm);
    let vals = eval.eval_points(&pts_cancel, None).unwrap();
    let far_small = vals.iter().filter(|v| v.abs() < 1e-3).count();
    assert!(
        far_small >= 20,
        "expected >= 20 far-field points with |V| < 1e-3, got {far_small}"
    );

    let (wf_spin, spec_spin) = fx_open_shell_cancellation();
    let rho_t = cpu_exact_grid(FieldUnderTest::TotalDensity, &wf_spin, &spec_spin);
    let rho_s = cpu_exact_grid(FieldUnderTest::SpinDensity, &wf_spin, &spec_spin);
    let skip = near_nucleus_mask(&spec_spin, &wf_spin.coords_bohr);
    let severe = (0..rho_t.len())
        .filter(|&i| !skip[i] && rho_t[i] > 1e-2 && (rho_s[i].abs() / rho_t[i]) < 1e-3)
        .count();
    assert!(
        severe > 0,
        "fx_open_shell_cancellation must have non-nucleus voxels with |rho_s|/rho_tot < 1e-3"
    );

    let (wf_gh, _) = fx_pair(4, 5, true, 0.9, 1.1);
    let dm_gh = wf_gh.total_density_lower_tri().unwrap();
    assert!(
        EspEvaluator::new(&wf_gh, &dm_gh)
            .pairs
            .iter()
            .any(|pr| pr.l_sum > 8),
        "g-h pure fixture must exercise l_sum > 8"
    );

    let (_, pts_ts) = fx_esp_t_sweep();
    let t_vals: Vec<f64> = pts_ts
        .iter()
        .map(|p| p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
        .collect();
    for target in [1e-10_f64 * 0.99, 1e-10, 1e-10 * 1.01] {
        assert!(
            t_vals.iter().any(|&t| (t - target).abs() <= 1e-9 * target),
            "fx_esp_t_sweep lost Boys boundary point T={target:.3e} during dedup"
        );
    }
}

#[test]
fn parity_baseline_existing_kernels() {
    let Some(dev) = test_device() else {
        eprintln!(
            "SKIP parity_baseline_existing_kernels: no compatible compute adapter (set CMDVIEW_ALLOW_SOFTWARE_GPU=1 to allow software adapter)"
        );
        return;
    };
    println!("adapter: {}", dev.adapter_name);
    println!(
        "{:<44} {:>11} {:>11} {:>7}  status",
        "label", "dmax", "drms", "n_fail"
    );

    let mut tally = BaselineTally::default();

    let pair_cases = [
        ("s-s_pure", 0usize, 0usize, true, 0.8_f64, 1.2_f64),
        ("p-d_pure", 1, 2, true, 0.7, 1.1),
        ("p-d_cart", 1, 2, false, 0.7, 1.1),
        ("d-f_pure", 2, 3, true, 0.9, 1.3),
        ("d-f_cart", 2, 3, false, 0.9, 1.3),
        ("g-h_pure", 4, 5, true, 0.9, 1.1),
        ("h-i_pure", 5, 6, true, 0.9, 1.1),
        ("i-i_pure", 6, 6, true, 1.0, 1.0),
        ("g-h_cart", 4, 5, false, 0.9, 1.1),
        ("h-i_cart", 5, 6, false, 0.9, 1.1),
        ("i-i_cart", 6, 6, false, 1.0, 1.0),
    ];
    for (name, la, lb, pure, aa, ab) in pair_cases {
        let (wf, spec) = fx_pair(la, lb, pure, aa, ab);
        let pts = grid_sample_points(&spec, 256);
        run_grid_case(
            &dev,
            &wf,
            &spec,
            FieldUnderTest::Mo(0),
            &format!("pair/{name}/Mo(0)"),
            &mut tally,
        );
        run_grid_case(
            &dev,
            &wf,
            &spec,
            FieldUnderTest::TotalDensity,
            &format!("pair/{name}/TotalDensity"),
            &mut tally,
        );
        run_grid_case(
            &dev,
            &wf,
            &spec,
            FieldUnderTest::Matrix(0),
            &format!("pair/{name}/Matrix(0)"),
            &mut tally,
        );
        run_esp_points_case(
            &dev,
            &wf,
            &pts,
            &format!("pair/{name}/EspPoints"),
            &mut tally,
        );
        run_grid_case(
            &dev,
            &wf,
            &spec,
            FieldUnderTest::EspGrid,
            &format!("pair/{name}/EspGrid"),
            &mut tally,
        );
    }

    let (wf_dt, spec_dt) = fx_diffuse_tight();
    let pts_dt = grid_sample_points(&spec_dt, 256);
    for (suffix, field) in [
        ("Mo(0)", FieldUnderTest::Mo(0)),
        ("TotalDensity", FieldUnderTest::TotalDensity),
        ("Matrix(0)", FieldUnderTest::Matrix(0)),
        ("EspGrid", FieldUnderTest::EspGrid),
    ] {
        run_grid_case(
            &dev,
            &wf_dt,
            &spec_dt,
            field,
            &format!("diffuse_tight/{suffix}"),
            &mut tally,
        );
    }
    run_esp_points_case(
        &dev,
        &wf_dt,
        &pts_dt,
        "diffuse_tight/EspPoints",
        &mut tally,
    );

    let (wf_os, spec_os) = fx_open_shell_cancellation();
    let pts_os = grid_sample_points(&spec_os, 256);
    for (suffix, field) in [
        ("Mo(0)", FieldUnderTest::Mo(0)),
        ("TotalDensity", FieldUnderTest::TotalDensity),
        ("SpinDensity", FieldUnderTest::SpinDensity),
        ("Matrix(0)", FieldUnderTest::Matrix(0)),
        ("Matrix(1)", FieldUnderTest::Matrix(1)),
        ("MatrixDiff(0,1)", FieldUnderTest::MatrixDiff(0, 1)),
        ("EspGrid", FieldUnderTest::EspGrid),
    ] {
        run_grid_case(
            &dev,
            &wf_os,
            &spec_os,
            field,
            &format!("open_shell_cancel/{suffix}"),
            &mut tally,
        );
    }
    run_esp_points_case(
        &dev,
        &wf_os,
        &pts_os,
        "open_shell_cancel/EspPoints",
        &mut tally,
    );

    let (wf_wb, spec_wb) = fx_many_weak_blocks(27);
    let pts_wb = grid_sample_points(&spec_wb, 128);
    for (suffix, field) in [
        ("Mo(0)", FieldUnderTest::Mo(0)),
        ("TotalDensity", FieldUnderTest::TotalDensity),
        ("Matrix(0)", FieldUnderTest::Matrix(0)),
        ("EspGrid", FieldUnderTest::EspGrid),
    ] {
        run_grid_case(
            &dev,
            &wf_wb,
            &spec_wb,
            field,
            &format!("many_weak_blocks_27/{suffix}"),
            &mut tally,
        );
    }
    run_esp_points_case(
        &dev,
        &wf_wb,
        &pts_wb,
        "many_weak_blocks_27/EspPoints",
        &mut tally,
    );

    let (wf_lg, spec_lg) = fx_large_grid();
    for (suffix, field) in [
        ("Mo(0)", FieldUnderTest::Mo(0)),
        ("TotalDensity", FieldUnderTest::TotalDensity),
        ("Matrix(0)", FieldUnderTest::Matrix(0)),
        ("EspGrid", FieldUnderTest::EspGrid),
    ] {
        run_grid_case(
            &dev,
            &wf_lg,
            &spec_lg,
            field,
            &format!("large_grid/{suffix}"),
            &mut tally,
        );
    }

    let (wf_ts, pts_ts) = fx_esp_t_sweep();
    run_esp_points_case(&dev, &wf_ts, &pts_ts, "esp_t_sweep/EspPoints", &mut tally);

    let (wf_ec, pts_ec) = fx_esp_cancellation();
    run_esp_points_case(
        &dev,
        &wf_ec,
        &pts_ec,
        "esp_cancellation/EspPoints",
        &mut tally,
    );

    println!(
        "summary: known_fails={}, unexpected_fails={}, unexpected_passes={}",
        tally.known_fails.len(),
        tally.unexpected_fails.len(),
        tally.unexpected_passes.len()
    );
    assert!(
        tally.unexpected_fails.is_empty(),
        "unexpected baseline failures: {:?}",
        tally.unexpected_fails
    );
    assert!(
        tally.unexpected_passes.is_empty(),
        "entries in BASELINE_KNOWN_FAIL now pass (remove them): {:?}",
        tally.unexpected_passes
    );
}

fn fx_multi_center_sf() -> (Wavefunction, GridSpec) {
    let centers = [
        [-2.2, -1.0, 0.2],
        [0.0, 0.0, 0.0],
        [2.1, -0.8, -0.3],
        [-1.1, 1.8, 0.7],
        [1.3, 1.6, -0.6],
        [0.2, -0.5, 2.2],
    ];
    let shells = vec![
        Shell::new(centers[0], 0, true, ShellConvention::Fchk, vec![2.4, 0.45], &[0.35, 0.75], true, true),
        Shell::new(centers[1], 1, false, ShellConvention::Fchk, vec![1.1, 0.3], &[0.5, 0.6], true, true),
        Shell::new(centers[2], 2, true, ShellConvention::Fchk, vec![0.8], &[1.0], true, true),
        Shell::new(centers[2], 2, false, ShellConvention::MoldenStandard, vec![0.55], &[1.0], true, true),
        Shell::new(centers[3], 3, true, ShellConvention::MoldenFlipFg, vec![0.65], &[1.0], true, true),
        Shell::new(centers[4], 3, false, ShellConvention::Fchk, vec![0.5], &[1.0], true, true),
        // Zero-coefficient shell to exercise G_A == 0 skipping in Exact and budgeted modes.
        Shell::new(centers[5], 0, true, ShellConvention::Fchk, vec![0.9], &[1.0], true, true),
        Shell::new(centers[5], 1, true, ShellConvention::Fchk, vec![0.42], &[1.0], true, true),
    ];
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let zero_shell_off: usize = shells[..6].iter().map(Shell::nbf).sum();
    let mut coefs: Vec<f64> = (0..nbf)
        .map(|k| {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            sign * (0.4 + 0.35 * (k as f64 * 1.13 + 0.4).cos())
        })
        .collect();
    coefs[zero_shell_off] = 0.0;
    let coefs = normalize_l2(coefs);
    let wf = Wavefunction {
        atoms: centers
            .iter()
            .zip(["C", "N", "O", "F", "C", "H"])
            .map(|(&p, sym)| make_atom(sym, p))
            .collect(),
        coords_bohr: centers.to_vec(),
        nuclear_charges: vec![6.0, 7.0, 8.0, 9.0, 6.0, 1.0],
        shells,
        nbf,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vec![Orbital {
            index_1based: 1,
            energy_eh: -0.4,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs,
        }],
        densities: Vec::new(),
    };
    let spec = auto_grid_spec(&wf.coords_bohr, GridQuality::Medium);
    (wf, spec)
}

#[test]
fn parity_mo_budgeted_screening_multi_center() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP parity_mo_budgeted_screening_multi_center: no compatible compute adapter");
        return;
    };
    let (wf, spec) = fx_multi_center_sf();
    let ctrl = EvalControl {
        screening: ScreeningAccuracy::Standard,
        ..Default::default()
    };
    let gpu = eval_orbital_on_grid_gpu(&dev, &wf, 0, spec, "mo_sf".into(), Some(&ctrl))
        .expect("GPU budgeted MO evaluation failed")
        .expect("unexpected cancel");
    let cpu = cpu_exact_grid(FieldUnderTest::Mo(0), &wf, &spec);
    let skip = near_nucleus_mask(&spec, &wf.coords_bohr);
    assert_within(
        ProbeKind::Orbital,
        &gpu.data,
        &cpu,
        &skip,
        "mo_budgeted_screening_multi_center",
    );
}

#[test]
fn mo_diffuse_shell_brick_screening() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP mo_diffuse_shell_brick_screening: no compatible compute adapter");
        return;
    };
    let c0 = [0.0, 0.0, 0.0];
    let c1 = [0.0, 1.5, 0.0];
    let c_diff = [15.0, 0.0, 0.0];
    let shells = vec![
        Shell::new(c0, 0, true, ShellConvention::Fchk, vec![1.5], &[1.0], true, true),
        Shell::new(c1, 0, true, ShellConvention::Fchk, vec![1.5], &[1.0], true, true),
        Shell::new(c_diff, 0, true, ShellConvention::Fchk, vec![0.008], &[1.0], true, true),
    ];
    let wf = Wavefunction {
        atoms: vec![make_atom("H", c0), make_atom("H", c1), make_atom("H", c_diff)],
        coords_bohr: vec![c0, c1, c_diff],
        nuclear_charges: vec![1.0, 1.0, 1.0],
        shells,
        nbf: 3,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vec![Orbital {
            index_1based: 1,
            energy_eh: -0.2,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs: vec![0.5, -0.5, 1.0],
        }],
        densities: Vec::new(),
    };
    // Covers x in [-2.0, 7.5], reaching distance 10 bohr from the diffuse shell at x = 15.
    let spec = GridSpec {
        origin: [-2.0, -2.0, -2.0],
        axes: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
        dims: [20, 9, 9],
    };
    let ctrl = EvalControl {
        screening: ScreeningAccuracy::Standard,
        ..Default::default()
    };
    let gpu = eval_orbital_on_grid_gpu(&dev, &wf, 0, spec, "mo_diff".into(), Some(&ctrl))
        .expect("GPU diffuse MO evaluation failed")
        .expect("unexpected cancel");
    let cpu = cpu_exact_grid(FieldUnderTest::Mo(0), &wf, &spec);
    let skip = near_nucleus_mask(&spec, &wf.coords_bohr);
    assert_within(
        ProbeKind::Orbital,
        &gpu.data,
        &cpu,
        &skip,
        "mo_diffuse_shell_brick_screening",
    );

    let [nx, ny, nz] = spec.dims;
    let mut checked_10_bohr = 0usize;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let p = voxel_bohr(&spec, i, j, k);
                let dx = p[0] - c_diff[0];
                let dy = p[1] - c_diff[1];
                let dz = p[2] - c_diff[2];
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                if (9.5..=10.5).contains(&d) {
                    let idx = (i * ny + j) * nz + k;
                    assert!(
                        cpu[idx].abs() > 1e-3,
                        "expected significant diffuse tail at d={d:.2}: cpu={}",
                        cpu[idx]
                    );
                    assert!(
                        within_tolerance(ProbeKind::Orbital, gpu.data[idx] as f64, cpu[idx] as f64),
                        "diffuse tail mismatch at d={d:.2}: gpu={} cpu={}",
                        gpu.data[idx],
                        cpu[idx]
                    );
                    checked_10_bohr += 1;
                }
            }
        }
    }
    assert!(
        checked_10_bohr > 0,
        "expected voxels ~10 bohr from diffuse shell"
    );
}

#[test]
fn mo_exact_screening_equals_unscreened() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP mo_exact_screening_equals_unscreened: no compatible compute adapter");
        return;
    };
    let (wf, spec) = fx_multi_center_sf();
    let ctrl = EvalControl {
        screening: ScreeningAccuracy::Exact,
        ..Default::default()
    };
    let exact = eval_orbital_on_grid_gpu(&dev, &wf, 0, spec, "mo_exact".into(), Some(&ctrl))
        .expect("GPU exact-screening MO evaluation failed")
        .expect("unexpected cancel");
    let unscreened = eval_orbital_on_grid_gpu_unscreened(&dev, &wf, 0, spec, "mo_unscr".into())
        .expect("GPU unscreened MO evaluation failed")
        .expect("unexpected cancel");

    assert_eq!(exact.data.len(), unscreened.data.len());
    let mut max_rel = 0.0_f64;
    for (idx, (&a, &b)) in exact.data.iter().zip(&unscreened.data).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "non-finite at idx={idx}: {a}, {b}");
        let diff = (a as f64 - b as f64).abs();
        let scale = (a as f64).abs().max((b as f64).abs());
        if scale > 0.0 {
            let rel = diff / scale;
            if rel > max_rel {
                max_rel = rel;
            }
            assert!(
                diff <= 1e-7 * scale,
                "exact vs unscreened mismatch at idx={idx}: exact={a:.8e} unscreened={b:.8e} rel={rel:.3e}"
            );
        }
    }
    println!("mo_exact_screening_equals_unscreened max_rel={max_rel:.3e}");
}

#[test]
fn mo_multi_round_near_overflow_matches_cpu() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP mo_multi_round_near_overflow_matches_cpu: no compatible compute adapter");
        return;
    };
    const N_SHELLS: usize = 280;
    let mut shells = Vec::with_capacity(N_SHELLS);
    let mut coords = Vec::with_capacity(N_SHELLS);
    let mut atoms = Vec::with_capacity(N_SHELLS);
    for idx in 0..N_SHELLS {
        let t = idx as f64;
        // Cluster all 280 diffuse shells inside [-0.7, 0.7]^3 so every brick retains > 256 shells.
        let p = [
            0.65 * (t * 0.73).sin(),
            0.65 * (t * 1.17).cos(),
            0.65 * (t * 0.41 + 0.5).sin(),
        ];
        let l = if idx % 3 == 0 { 1u8 } else { 0u8 };
        let alpha = 0.08 + 0.02 * (idx % 10) as f64;
        shells.push(Shell::new(
            p,
            l,
            true,
            ShellConvention::Fchk,
            vec![alpha],
            &[1.0],
            true,
            true,
        ));
        coords.push(p);
        atoms.push(make_atom("H", p));
    }
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let coefs = normalize_l2(
        (0..nbf)
            .map(|k| {
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                sign * (0.5 + 0.4 * (k as f64 * 0.37).cos())
            })
            .collect(),
    );
    let wf = Wavefunction {
        atoms,
        coords_bohr: coords.clone(),
        nuclear_charges: vec![1.0; N_SHELLS],
        shells,
        nbf,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vec![Orbital {
            index_1based: 1,
            energy_eh: -0.3,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs: coefs.clone(),
        }],
        densities: Vec::new(),
    };
    let spec = GridSpec {
        origin: [-1.5, -1.5, -1.5],
        axes: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
        dims: [7, 7, 7],
    };

    // Confirm > 256 slab candidates are active in the first brick range (forcing >= 2 rounds).
    let g_coeffs = crate::chem::screening::mo_shell_coeffs(&wf, 0);
    let share = crate::chem::screening::screening_budget(
        ScreeningAccuracy::Standard,
        ProbeKind::Orbital,
    ) / N_SHELLS as f64;
    let cands = crate::chem::screening::slab_candidates(&wf, &g_coeffs, &spec, 0..4, share);
    assert!(
        cands.len() > 256,
        "expected > 256 slab candidates to force multiple wg_near rounds, got {}",
        cands.len()
    );

    // Ensure the tail shells processed in round 2 contribute well above tolerance.
    let mut tail_wf = wf.clone();
    let tail_start: usize = tail_wf.shells[..256].iter().map(Shell::nbf).sum();
    for c in &mut tail_wf.orbitals[0].coefs[..tail_start] {
        *c = 0.0;
    }
    let tail_cpu = cpu_exact_grid(FieldUnderTest::Mo(0), &tail_wf, &spec);
    let max_tail = tail_cpu.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    assert!(
        max_tail > 1e-2,
        "expected round-2 tail shells to contribute > 1e-2, got {max_tail:.3e}"
    );

    let ctrl = EvalControl {
        screening: ScreeningAccuracy::Standard,
        ..Default::default()
    };
    let gpu = eval_orbital_on_grid_gpu(&dev, &wf, 0, spec, "mo_overflow".into(), Some(&ctrl))
        .expect("GPU multi-round MO evaluation failed")
        .expect("unexpected cancel");
    let cpu = cpu_exact_grid(FieldUnderTest::Mo(0), &wf, &spec);
    // Check all voxels (none skipped), since the 280 clustered centers span [-0.65, 0.65]^3.
    let skip = vec![false; cpu.len()];
    assert_within(
        ProbeKind::Orbital,
        &gpu.data,
        &cpu,
        &skip,
        "mo_multi_round_near_overflow",
    );
}

/// Multi-center fixture with `n_occ = 37` occupied orbitals (2 full `OCC_BLOCK = 16` blocks
/// plus a tail block of 5) and `nbf >= 48` so small budget overrides force `>= 3` batches.
fn fx_occ_37() -> (Wavefunction, GridSpec) {
    let centers = [
        [-2.4, -1.2, 0.3],
        [-1.0, 0.2, -0.5],
        [0.0, 0.0, 0.0],
        [1.1, -0.6, 0.4],
        [2.3, 0.9, -0.2],
        [-0.8, 1.7, 0.6],
        [0.9, 1.5, -0.7],
        [0.1, -1.4, 1.5],
    ];
    let shells = vec![
        Shell::new(centers[0], 0, true, ShellConvention::Fchk, vec![2.2, 0.45], &[0.35, 0.75], true, true),
        Shell::new(centers[0], 1, false, ShellConvention::Fchk, vec![0.95], &[1.0], true, true),
        Shell::new(centers[1], 0, true, ShellConvention::Fchk, vec![1.6], &[1.0], true, true),
        Shell::new(centers[1], 1, true, ShellConvention::Fchk, vec![0.75], &[1.0], true, true),
        Shell::new(centers[2], 2, true, ShellConvention::Fchk, vec![0.65], &[1.0], true, true),
        Shell::new(centers[2], 0, true, ShellConvention::Fchk, vec![3.1, 0.5], &[0.3, 0.8], true, true),
        Shell::new(centers[3], 1, false, ShellConvention::Fchk, vec![1.05, 0.32], &[0.5, 0.6], true, true),
        Shell::new(centers[3], 2, false, ShellConvention::MoldenStandard, vec![0.58], &[1.0], true, true),
        Shell::new(centers[4], 0, true, ShellConvention::Fchk, vec![1.4], &[1.0], true, true),
        Shell::new(centers[4], 1, true, ShellConvention::Fchk, vec![0.62], &[1.0], true, true),
        Shell::new(centers[5], 3, true, ShellConvention::MoldenFlipFg, vec![0.60], &[1.0], true, true),
        Shell::new(centers[6], 2, true, ShellConvention::Fchk, vec![0.72], &[1.0], true, true),
        Shell::new(centers[7], 1, false, ShellConvention::Fchk, vec![0.88], &[1.0], true, true),
        // Distant shell with diffuse exponent to exercise brick screening across slabs.
        Shell::new([12.0, 0.0, 0.0], 0, true, ShellConvention::Fchk, vec![0.02], &[1.0], true, true),
        // Compact shell with exact zero coefficient across all orbitals (checks G_A == 0 skip).
        Shell::new([0.3, 0.4, -2.0], 1, true, ShellConvention::Fchk, vec![1.1], &[1.0], true, true),
    ];
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let zero_start = nbf - shells.last().unwrap().nbf();
    const N_OCC: usize = 37;
    let mut orbitals = Vec::with_capacity(N_OCC);
    for oi in 0..N_OCC {
        let mut coefs: Vec<f64> = (0..nbf)
            .map(|k| {
                let phase = (oi as f64 + 1.0) * 0.47 + (k as f64 + 0.5) * 0.91;
                let s = if (oi + k) % 2 == 0 { 1.0 } else { -1.0 };
                s * (0.15 + 0.45 * phase.sin())
            })
            .collect();
        for c in &mut coefs[zero_start..] {
            *c = 0.0;
        }
        let coefs = normalize_l2(coefs);
        let occ = if oi % 5 == 0 { 1.0 } else { 2.0 };
        orbitals.push(Orbital {
            index_1based: oi + 1,
            energy_eh: -1.5 + 0.04 * oi as f64,
            occ,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs,
        });
    }
    let wf = Wavefunction {
        atoms: centers
            .iter()
            .zip(["C", "N", "O", "F", "C", "N", "O", "H"])
            .map(|(&p, sym)| make_atom(sym, p))
            .collect(),
        coords_bohr: centers.to_vec(),
        nuclear_charges: vec![6.0, 7.0, 8.0, 9.0, 6.0, 7.0, 8.0, 1.0],
        shells,
        nbf,
        n_alpha: N_OCC,
        n_beta: N_OCC,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals,
        densities: Vec::new(),
    };
    let spec = GridSpec {
        origin: [-3.5, -2.5, -2.5],
        axes: [[0.55, 0.0, 0.0], [0.0, 0.55, 0.0], [0.0, 0.0, 0.55]],
        dims: [14, 11, 11],
    };
    (wf, spec)
}

#[test]
fn parity_total_density_orbital_blocks() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP parity_total_density_orbital_blocks: no compatible compute adapter");
        return;
    };
    let (wf, spec) = fx_occ_37();
    assert_eq!(wf.orbitals.len(), 37);
    let ctrl = EvalControl {
        screening: ScreeningAccuracy::Standard,
        ..Default::default()
    };
    let gpu = eval_density_from_orbitals_gpu(&dev, &wf, false, spec, "rho37".into(), Some(&ctrl))
        .expect("GPU total density orbital-block evaluation failed")
        .expect("unexpected cancel");
    let cpu = cpu_exact_grid(FieldUnderTest::TotalDensity, &wf, &spec);
    let skip = near_nucleus_mask(&spec, &wf.coords_bohr);
    assert_within(
        ProbeKind::Density,
        &gpu.data,
        &cpu,
        &skip,
        "total_density_orbital_blocks_37",
    );
}

#[test]
fn orbital_batching_matches_single_pass() {
    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(single_dev) = ComputeDevice::open_headless(allow_sw) else {
        eprintln!("SKIP orbital_batching_matches_single_pass: no compatible compute adapter");
        return;
    };
    let (wf, spec) = fx_occ_37();
    let n_occ = wf.orbitals.len();
    let bytes_per_orb = wf.nbf * 4;
    let full_bytes = (n_occ * bytes_per_orb) as u64;
    // Choose a budget holding exactly 16 orbitals per batch (3 batches: 16, 16, 5)
    // while still fitting shells, primitives, candidates, and the minimum x-slab output.
    let budget = (16 * bytes_per_orb) as u64;
    assert!(
        full_bytes > 2 * budget,
        "fixture must force >= 3 batches (full={full_bytes}, budget={budget})"
    );
    let batched_dev = ComputeDevice::open_headless(allow_sw)
        .expect("second headless device for budget override")
        .with_budget_override(budget);

    for acc in [ScreeningAccuracy::Exact, ScreeningAccuracy::Standard] {
        let ctrl = EvalControl {
            screening: acc,
            ..Default::default()
        };
        let single =
            eval_density_from_orbitals_gpu(&single_dev, &wf, false, spec, "rho_single".into(), Some(&ctrl))
                .expect("single-pass GPU orbital density failed")
                .expect("unexpected cancel");
        let batched =
            eval_density_from_orbitals_gpu(&batched_dev, &wf, false, spec, "rho_batch".into(), Some(&ctrl))
                .expect("batched GPU orbital density failed")
                .expect("unexpected cancel");

        assert_eq!(single.data.len(), batched.data.len());
        let mut max_abs = 0.0_f64;
        let mut max_rel = 0.0_f64;
        for (idx, (&s, &b)) in single.data.iter().zip(&batched.data).enumerate() {
            assert!(
                s.is_finite() && b.is_finite(),
                "non-finite ({acc:?}) at idx={idx}: single={s}, batched={b}"
            );
            let d = (s as f64 - b as f64).abs();
            let scale = (s as f64).abs().max((b as f64).abs());
            if d > max_abs {
                max_abs = d;
            }
            if scale > 1e-6 {
                let rel = d / scale;
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            let tol = match acc {
                ScreeningAccuracy::Exact => 1e-6 * scale + 1e-6,
                ScreeningAccuracy::Standard => 1e-5 * scale + 1e-6,
                ScreeningAccuracy::Fast => 1e-5 * scale + 5e-6,
            };
            assert!(
                d <= tol,
                "batching mismatch ({acc:?}) at idx={idx}: single={s:.8e} batched={b:.8e} |d|={d:.3e} tol={tol:.3e}"
            );
        }
        println!(
            "orbital_batching_matches_single_pass ({acc:?}): max_abs={max_abs:.3e} max_rel={max_rel:.3e}"
        );

        let cpu = cpu_exact_grid(FieldUnderTest::TotalDensity, &wf, &spec);
        let skip = near_nucleus_mask(&spec, &wf.coords_bohr);
        assert_within(
            ProbeKind::Density,
            &batched.data,
            &cpu,
            &skip,
            &format!("orbital_batching_vs_cpu_{}", acc.as_str()),
        );
    }
}

#[test]
fn total_density_multi_round_near_overflow_matches_cpu() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP total_density_multi_round_near_overflow_matches_cpu: no compatible compute adapter");
        return;
    };
    const N_SHELLS: usize = 272;
    const N_OCC: usize = 19; // > OCC_BLOCK (16), not a multiple of 16
    let mut shells = Vec::with_capacity(N_SHELLS);
    let mut coords = Vec::with_capacity(N_SHELLS);
    let mut atoms = Vec::with_capacity(N_SHELLS);
    for idx in 0..N_SHELLS {
        let t = idx as f64;
        let p = [
            0.65 * (t * 0.73).sin(),
            0.65 * (t * 1.17).cos(),
            0.65 * (t * 0.41 + 0.5).sin(),
        ];
        let alpha = 0.08 + 0.02 * (idx % 10) as f64;
        shells.push(Shell::new(
            p,
            0,
            true,
            ShellConvention::Fchk,
            vec![alpha],
            &[1.0],
            true,
            true,
        ));
        coords.push(p);
        atoms.push(make_atom("H", p));
    }
    let nbf = N_SHELLS;
    let mut orbitals = Vec::with_capacity(N_OCC);
    for oi in 0..N_OCC {
        let coefs = normalize_l2(
            (0..nbf)
                .map(|k| {
                    let sign = if (oi + k) % 2 == 0 { 1.0 } else { -1.0 };
                    sign * (0.4 + 0.35 * ((oi as f64 + 1.0) * 0.53 + k as f64 * 0.31).cos())
                })
                .collect(),
        );
        orbitals.push(Orbital {
            index_1based: oi + 1,
            energy_eh: -0.8 + 0.03 * oi as f64,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs,
        });
    }
    let wf = Wavefunction {
        atoms,
        coords_bohr: coords,
        nuclear_charges: vec![1.0; N_SHELLS],
        shells,
        nbf,
        n_alpha: N_OCC,
        n_beta: N_OCC,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals,
        densities: Vec::new(),
    };
    let spec = GridSpec {
        origin: [-1.5, -1.5, -1.5],
        axes: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
        dims: [7, 7, 7],
    };

    let occ_pairs: Vec<(usize, f64)> = wf.orbitals.iter().enumerate().map(|(i, o)| (i, o.occ)).collect();
    let g_coeffs = crate::chem::screening::orbital_density_shell_coeffs(&wf, &occ_pairs);
    let share = crate::chem::screening::screening_budget(
        ScreeningAccuracy::Standard,
        ProbeKind::Density,
    ) / N_SHELLS as f64;
    let cands = crate::chem::screening::slab_candidates(&wf, &g_coeffs, &spec, 0..4, share);
    assert!(
        cands.len() > 256,
        "expected > 256 slab candidates to force multiple wg_near rounds, got {}",
        cands.len()
    );

    let ctrl = EvalControl {
        screening: ScreeningAccuracy::Standard,
        ..Default::default()
    };
    let gpu = eval_density_from_orbitals_gpu(&dev, &wf, false, spec, "rho_overflow".into(), Some(&ctrl))
        .expect("GPU multi-round total density evaluation failed")
        .expect("unexpected cancel");
    let cpu = cpu_exact_grid(FieldUnderTest::TotalDensity, &wf, &spec);
    let skip = vec![false; cpu.len()];
    assert_within(
        ProbeKind::Density,
        &gpu.data,
        &cpu,
        &skip,
        "total_density_multi_round_near_overflow",
    );
}

#[test]
fn parity_density_matrix_and_difference_screened() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP parity_density_matrix_and_difference_screened: no compatible compute adapter");
        return;
    };
    let (wf, spec) = fx_open_shell_cancellation();
    let skip = near_nucleus_mask(&spec, &wf.coords_bohr);
    let ctrl = EvalControl {
        screening: ScreeningAccuracy::Standard,
        ..Default::default()
    };

    // Matrix(0): Total density
    let dm0 = &wf.densities[0];
    let g0 = eval_density_matrix_gpu(
        &dev,
        &wf,
        &dm0.lower_tri,
        FieldKind::Density,
        spec,
        "dm0".into(),
        Some(&ctrl),
    )
    .expect("GPU Matrix(0) failed")
    .expect("unexpected cancel");
    let c0 = cpu_exact_grid(FieldUnderTest::Matrix(0), &wf, &spec);
    assert_within(ProbeKind::Density, &g0.data, &c0, &skip, "dm_screened_total");

    // Matrix(1): Spin density (is_spin = true)
    let dm1 = &wf.densities[1];
    assert!(dm1.is_spin);
    let g1 = eval_density_matrix_gpu(
        &dev,
        &wf,
        &dm1.lower_tri,
        FieldKind::SpinDensity,
        spec,
        "dm1".into(),
        Some(&ctrl),
    )
    .expect("GPU Matrix(1) failed")
    .expect("unexpected cancel");
    let c1 = cpu_exact_grid(FieldUnderTest::Matrix(1), &wf, &spec);
    assert_within(ProbeKind::Density, &g1.data, &c1, &skip, "dm_screened_spin");

    // MatrixDiff(0, 1): P_A - P_B difference
    let diff: Vec<f64> = dm0
        .lower_tri
        .iter()
        .zip(&dm1.lower_tri)
        .map(|(&a, &b)| a - b)
        .collect();
    let gd = eval_density_matrix_gpu(
        &dev,
        &wf,
        &diff,
        FieldKind::DensityDiff,
        spec,
        "dm_diff".into(),
        Some(&ctrl),
    )
    .expect("GPU MatrixDiff(0,1) failed")
    .expect("unexpected cancel");
    let cd = cpu_exact_grid(FieldUnderTest::MatrixDiff(0, 1), &wf, &spec);
    assert_within(ProbeKind::Density, &gd.data, &cd, &skip, "dm_screened_diff");
}

#[test]
fn dm_screening_many_weak_blocks_error_within_budget() {
    use crate::gpu::compute::density::eval_density_matrix_gpu_with_stats;

    let Some(dev) = test_device() else {
        eprintln!("SKIP dm_screening_many_weak_blocks_error_within_budget: no compatible compute adapter");
        return;
    };
    let (wf, spec) = fx_many_weak_blocks(400);
    let dm = &wf.densities[0];
    let ctrl_std = EvalControl {
        screening: ScreeningAccuracy::Standard,
        ..Default::default()
    };
    let ctrl_exact = EvalControl {
        screening: ScreeningAccuracy::Exact,
        ..Default::default()
    };

    let (g_std, stats_std) = eval_density_matrix_gpu_with_stats(
        &dev,
        &wf,
        &dm.lower_tri,
        FieldKind::Density,
        spec,
        "wb_std".into(),
        Some(&ctrl_std),
    )
    .expect("GPU Standard many-weak-blocks failed")
    .expect("unexpected cancel");
    let (g_exact, _stats_exact) = eval_density_matrix_gpu_with_stats(
        &dev,
        &wf,
        &dm.lower_tri,
        FieldKind::Density,
        spec,
        "wb_exact".into(),
        Some(&ctrl_exact),
    )
    .expect("GPU Exact many-weak-blocks failed")
    .expect("unexpected cancel");

    let cpu = cpu_exact_grid(FieldUnderTest::Matrix(0), &wf, &spec);
    let skip = near_nucleus_mask(&spec, &wf.coords_bohr);
    assert_within(
        ProbeKind::Density,
        &g_std.data,
        &cpu,
        &skip,
        "dm_many_weak_blocks_400_std",
    );

    // Screening-only error on the same device: |Standard - Exact| <= eps (1e-6) + 1e-7 * |v| at every voxel.
    let mut max_scr_diff = 0.0_f64;
    for (idx, (&s, &e)) in g_std.data.iter().zip(&g_exact.data).enumerate() {
        assert!(s.is_finite() && e.is_finite(), "non-finite at idx={idx}: {s}, {e}");
        let d = (s as f64 - e as f64).abs();
        let tol = 1e-6 + 1e-7 * (e as f64).abs();
        if d > max_scr_diff {
            max_scr_diff = d;
        }
        assert!(
            d <= tol,
            "screening-only error exceeded budget at idx={idx}: std={s:.8e} exact={e:.8e} |d|={d:.3e} tol={tol:.3e}"
        );
    }

    assert!(stats_std.bricks > 0 && stats_std.near_pairs > 0);
    let skipped_pct =
        100.0 * (1.0 - (stats_std.retained_pairs as f64) / (stats_std.near_pairs as f64));
    println!(
        "dm_screening_many_weak_blocks_400: bricks={} retained_shells={} near_pairs={} retained_pairs={} skipped={skipped_pct:.2}% max_std_vs_exact={max_scr_diff:.3e}",
        stats_std.bricks,
        stats_std.retained_shells,
        stats_std.near_pairs,
        stats_std.retained_pairs
    );
    assert!(
        skipped_pct >= 50.0,
        "expected >= 50% of pairs skipped, got {skipped_pct:.2}% (near_pairs={}, retained_pairs={})",
        stats_std.near_pairs,
        stats_std.retained_pairs
    );
}

#[test]
fn dm_local_matrix_streaming_matches_full_upload() {
    use crate::gpu::compute::density::eval_density_matrix_gpu_with_stats;

    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(full_dev) = ComputeDevice::open_headless(allow_sw) else {
        eprintln!("SKIP dm_local_matrix_streaming_matches_full_upload: no compatible compute adapter");
        return;
    };

    // Two spatially separated shell clusters along x so each 4-plane slab sees a strict subset of shells.
    let mut shells = Vec::new();
    let mut coords = Vec::new();
    let mut atoms = Vec::new();
    let mut charges = Vec::new();
    for cx in [-12.0_f64, 12.0_f64] {
        for i in 0..56usize {
            let t = i as f64;
            let p = [
                cx + 1.4 * (t * 0.61).sin(),
                1.4 * (t * 0.97).cos(),
                1.4 * (t * 0.43 + 0.3).sin(),
            ];
            let l = match i {
                0 => 1u8, // p shell (3 bfs) to exercise multi-bf local bf_off remapping
                1 => 2u8, // pure d shell (5 bfs)
                _ => 0u8,
            };
            shells.push(Shell::new(
                p,
                l,
                true,
                ShellConvention::Fchk,
                vec![0.8 + 0.05 * (i % 6) as f64],
                &[1.0],
                true,
                true,
            ));
            coords.push(p);
            atoms.push(make_atom("H", p));
            charges.push(1.0);
        }
    }
    let nbf: usize = shells.iter().map(Shell::nbf).sum(); // 2 * (3 + 5 + 54) = 124
    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for i in 0..nbf {
        let row = i * (i + 1) / 2;
        tri[row + i] = 1.0;
        for j in 0..i {
            let same_cluster = (i < nbf / 2) == (j < nbf / 2);
            tri[row + j] = if same_cluster {
                0.02 * ((i * 7 + j * 13) as f64).sin()
            } else {
                0.0
            };
        }
    }
    let wf = Wavefunction {
        atoms,
        coords_bohr: coords,
        nuclear_charges: charges,
        shells,
        nbf,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri,
        }],
    };
    let spec = GridSpec {
        origin: [-14.0, -2.5, -2.5],
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dims: [29, 6, 6],
    };

    let full_tri_bytes = (wf.densities[0].lower_tri.len() * 4) as u64;
    let stream_budget = full_tri_bytes / 2;
    let stream_dev = ComputeDevice::open_headless(allow_sw)
        .expect("second headless device for budget override")
        .with_budget_override(stream_budget);

    let ctrl = EvalControl {
        screening: ScreeningAccuracy::Standard,
        ..Default::default()
    };
    let (full_grid, full_stats) = eval_density_matrix_gpu_with_stats(
        &full_dev,
        &wf,
        &wf.densities[0].lower_tri,
        FieldKind::Density,
        spec,
        "dm_full".into(),
        Some(&ctrl),
    )
    .expect("full-P GPU density matrix failed")
    .expect("unexpected cancel");
    let (stream_grid, stream_stats) = eval_density_matrix_gpu_with_stats(
        &stream_dev,
        &wf,
        &wf.densities[0].lower_tri,
        FieldKind::Density,
        spec,
        "dm_stream".into(),
        Some(&ctrl),
    )
    .expect("local-matrix streaming GPU density matrix failed")
    .expect("unexpected cancel");

    assert!(!full_stats.used_local_matrix, "full-P run should use fast path");
    assert!(
        stream_stats.used_local_matrix,
        "budget-capped run should use local-matrix streaming"
    );
    assert_eq!(full_grid.data.len(), stream_grid.data.len());
    let mut max_d = 0.0_f64;
    for (idx, (&f, &s)) in full_grid.data.iter().zip(&stream_grid.data).enumerate() {
        assert!(f.is_finite() && s.is_finite(), "non-finite at idx={idx}: {f}, {s}");
        let d = (f as f64 - s as f64).abs();
        let tol = 1e-6 + 1e-6 * (f as f64).abs().max((s as f64).abs());
        if d > max_d {
            max_d = d;
        }
        assert!(
            d <= tol,
            "local-matrix mismatch at idx={idx}: full={f:.8e} stream={s:.8e} |d|={d:.3e} tol={tol:.3e}"
        );
    }
    println!("dm_local_matrix_streaming_matches_full_upload: max_d={max_d:.3e}");

    let cpu = cpu_exact_grid(FieldUnderTest::Matrix(0), &wf, &spec);
    let skip = near_nucleus_mask(&spec, &wf.coords_bohr);
    assert_within(
        ProbeKind::Density,
        &stream_grid.data,
        &cpu,
        &skip,
        "dm_local_matrix_streaming_vs_cpu",
    );

    // Budget too small even for a 4-plane slab's local matrix must report the exact fallback error.
    let tiny_dev = ComputeDevice::open_headless(allow_sw)
        .expect("third headless device for tiny budget")
        .with_budget_override(512);
    let err = match eval_density_matrix_gpu(
        &tiny_dev,
        &wf,
        &wf.densities[0].lower_tri,
        FieldKind::Density,
        spec,
        "dm_tiny".into(),
        Some(&ctrl),
    ) {
        Ok(_) => panic!("expected Err when 4-plane local matrix exceeds budget"),
        Err(e) => e,
    };
    assert!(
        err.contains("density matrix too large for GPU budget"),
        "unexpected error message: {err}"
    );
}

#[test]
fn dm_multi_round_near_overflow_matches_cpu() {
    use crate::gpu::compute::density::eval_density_matrix_gpu_with_stats;

    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(full_dev) = ComputeDevice::open_headless(allow_sw) else {
        eprintln!("SKIP dm_multi_round_near_overflow_matches_cpu: no compatible compute adapter");
        return;
    };

    const N_CLUSTER: usize = 272;
    const N_FAR: usize = 20;
    let mut shells = Vec::with_capacity(N_CLUSTER + N_FAR);
    let mut coords = Vec::with_capacity(N_CLUSTER + N_FAR);
    let mut atoms = Vec::with_capacity(N_CLUSTER + N_FAR);
    let mut charges = Vec::with_capacity(N_CLUSTER + N_FAR);

    for idx in 0..N_CLUSTER {
        let t = idx as f64;
        // Cluster 272 overlapping diffuse shells (including p and pure d shells) inside [-0.65, 0.65]^3
        // so every brick retains > 256 shells and exercises the tiled m > NEAR_CAP path.
        let p = [
            0.65 * (t * 0.73).sin(),
            0.65 * (t * 1.17).cos(),
            0.65 * (t * 0.41 + 0.5).sin(),
        ];
        let l = if idx % 29 == 0 {
            2u8
        } else if idx % 17 == 0 {
            1u8
        } else {
            0u8
        };
        let alpha = 0.08 + 0.02 * (idx % 10) as f64;
        shells.push(Shell::new(
            p,
            l,
            true,
            ShellConvention::Fchk,
            vec![alpha],
            &[1.0],
            true,
            true,
        ));
        coords.push(p);
        atoms.push(make_atom("H", p));
        charges.push(1.0);
    }
    let cluster_nbf: usize = shells.iter().map(Shell::nbf).sum();

    // Add distant compact shells so local-matrix streaming sees strictly fewer candidates than full P.
    for idx in 0..N_FAR {
        let p = [20.0 + 0.5 * (idx % 4) as f64, 0.5 * (idx / 4) as f64, 0.0];
        shells.push(Shell::new(
            p,
            0,
            true,
            ShellConvention::Fchk,
            vec![1.5],
            &[1.0],
            true,
            true,
        ));
        coords.push(p);
        atoms.push(make_atom("H", p));
        charges.push(1.0);
    }

    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for i in 0..nbf {
        let row = i * (i + 1) / 2;
        tri[row + i] = 0.5;
        let same_group_i = i < cluster_nbf;
        for j in 0..i {
            let same_group = same_group_i == (j < cluster_nbf);
            tri[row + j] = if same_group {
                0.008 * ((i * 7 + j * 13) as f64).sin()
            } else {
                0.0
            };
        }
    }

    let wf = Wavefunction {
        atoms,
        coords_bohr: coords,
        nuclear_charges: charges,
        shells,
        nbf,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri,
        }],
    };
    let spec = GridSpec {
        origin: [-1.5, -1.5, -1.5],
        axes: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
        dims: [7, 7, 7],
    };
    let ctrl = EvalControl {
        screening: ScreeningAccuracy::Standard,
        ..Default::default()
    };

    // 1. Full-P path exercising tiled m > NEAR_CAP fallback
    let (full_grid, full_stats) = eval_density_matrix_gpu_with_stats(
        &full_dev,
        &wf,
        &wf.densities[0].lower_tri,
        FieldKind::Density,
        spec,
        "dm_overflow_full".into(),
        Some(&ctrl),
    )
    .expect("full-P multi-round density matrix failed")
    .expect("unexpected cancel");
    assert!(!full_stats.used_local_matrix);
    assert!(
        full_stats.bricks > 0 && full_stats.retained_shells > 256 * full_stats.bricks,
        "expected every brick avg > 256 retained shells to hit tiled overflow path, got bricks={} retained_shells={}",
        full_stats.bricks,
        full_stats.retained_shells
    );

    let cpu = cpu_exact_grid(FieldUnderTest::Matrix(0), &wf, &spec);
    let skip = vec![false; cpu.len()];
    assert_within(
        ProbeKind::Density,
        &full_grid.data,
        &cpu,
        &skip,
        "dm_multi_round_overflow_full",
    );

    // 2. Local-matrix streaming path exercising tiled m > NEAR_CAP + multi-bf bf_off remapping
    let cluster_tri_bytes = (cluster_nbf * (cluster_nbf + 1) / 2 * 4) as u64;
    let full_tri_bytes = (nbf * (nbf + 1) / 2 * 4) as u64;
    assert!(cluster_tri_bytes + 4096 < full_tri_bytes);
    let stream_dev = ComputeDevice::open_headless(allow_sw)
        .expect("second headless device for overflow streaming")
        .with_budget_override(cluster_tri_bytes + 4096);
    let (stream_grid, stream_stats) = eval_density_matrix_gpu_with_stats(
        &stream_dev,
        &wf,
        &wf.densities[0].lower_tri,
        FieldKind::Density,
        spec,
        "dm_overflow_stream".into(),
        Some(&ctrl),
    )
    .expect("local-matrix streaming multi-round density matrix failed")
    .expect("unexpected cancel");
    assert!(stream_stats.used_local_matrix);
    assert!(
        stream_stats.bricks > 0 && stream_stats.retained_shells > 256 * stream_stats.bricks,
        "expected > 256 retained shells per brick in streaming overflow path, got bricks={} retained_shells={}",
        stream_stats.bricks,
        stream_stats.retained_shells
    );
    assert_within(
        ProbeKind::Density,
        &stream_grid.data,
        &cpu,
        &skip,
        "dm_multi_round_overflow_stream",
    );
}

#[test]
fn spin_density_severe_cancellation_within_tolerance() {
    use crate::gpu::compute::density::eval_spin_density_orbital_sum_legacy_gpu;
    use std::sync::atomic::Ordering;

    let Some(dev) = test_device() else {
        eprintln!("SKIP spin_density_severe_cancellation_within_tolerance: no compatible compute adapter");
        return;
    };

    let (wf, _coarse_spec) = fx_open_shell_cancellation();
    let spec = GridSpec {
        origin: [-1.8, -1.8, -1.8],
        axes: [[0.12, 0.0, 0.0], [0.0, 0.12, 0.0], [0.0, 0.0, 0.12]],
        dims: [66, 31, 31],
    };
    let cpu_t = cpu_exact_grid(FieldUnderTest::TotalDensity, &wf, &spec);
    let cpu_s = cpu_exact_grid(FieldUnderTest::SpinDensity, &wf, &spec);
    let near_nuc = near_nucleus_mask(&spec, &wf.coords_bohr);

    let mut skip_severe = vec![true; cpu_t.len()];
    let mut n_severe = 0usize;
    for i in 0..cpu_t.len() {
        if !near_nuc[i] && cpu_t[i] > 1e-2 && (cpu_s[i].abs() / cpu_t[i]) < 1e-3 {
            skip_severe[i] = false;
            n_severe += 1;
        }
    }
    assert!(
        n_severe >= 1_000,
        "expected >= 1,000 severe-cancellation voxels with rho_t > 1e-2 and |rho_s|/rho_t < 1e-3, got {n_severe}"
    );

    let ctrl_ps = EvalControl {
        screening: ScreeningAccuracy::Standard,
        ..Default::default()
    };
    let gpu_ps = eval_density_from_orbitals_gpu(&dev, &wf, true, spec, "spin_ps".into(), Some(&ctrl_ps))
        .expect("GPU P_s spin density failed")
        .expect("unexpected cancel");
    assert_eq!(ctrl_ps.progress.load(Ordering::Relaxed), 1000);

    let ctrl_legacy = EvalControl {
        screening: ScreeningAccuracy::Standard,
        ..Default::default()
    };
    let gpu_legacy =
        eval_spin_density_orbital_sum_legacy_gpu(&dev, &wf, spec, "spin_legacy".into(), Some(&ctrl_legacy))
            .expect("GPU legacy orbital-sum spin density failed")
            .expect("unexpected cancel");

    let legacy_report = evaluate_parity(ProbeKind::Density, &gpu_legacy.data, &cpu_s, &skip_severe);
    let ps_report = evaluate_parity(ProbeKind::Density, &gpu_ps.data, &cpu_s, &skip_severe);
    println!(
        "spin_density_severe_cancellation (n_severe={n_severe}): P_s dmax={:.3e} drms={:.3e} n_fail={} | legacy_orbital_sum dmax={:.3e} drms={:.3e} n_fail={}",
        ps_report.max_diff,
        ps_report.rms_diff,
        ps_report.n_fail,
        legacy_report.max_diff,
        legacy_report.rms_diff,
        legacy_report.n_fail
    );

    assert_within(
        ProbeKind::Density,
        &gpu_ps.data,
        &cpu_s,
        &skip_severe,
        "spin_density_ps_severe_cancel",
    );
}

#[test]
fn esp_per_pair_contributions_match_cpu() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_per_pair_contributions_match_cpu: no compatible compute adapter");
        return;
    };
    let (_, pts) = fx_esp_t_sweep();
    let cases = [
        ("d-f_pure", 2usize, 3usize, true, 0.9_f64, 1.3_f64),
        ("h-h_pure", 5, 5, true, 0.9, 1.1),
        ("h-i_pure", 5, 6, true, 0.9, 1.1),
        ("i-i_pure", 6, 6, true, 1.0, 1.0),
    ];

    let mut worst_ratio = -1.0_f64;
    let mut worst_desc = String::new();
    let mut worst_pt_sum = 0.0_f64;
    let mut worst_pt_desc = String::new();

    for (name, la, lb, pure, aa, ab) in cases {
        let (wf, _) = fx_pair(la, lb, pure, aa, ab);
        let dm = wf.total_density_lower_tri().unwrap();
        let eval = EspEvaluator::new(&wf, &dm);
        assert!(
            !eval.pairs.is_empty(),
            "{name} must produce non-empty ESP pairs"
        );
        let mut pt_err_sum = vec![0.0_f64; pts.len()];

        for k in 0..eval.pairs.len() {
            let pr = &eval.pairs[k];
            let gpu = eval_esp_pair_range_gpu(&dev, &eval, &pts, k..(k + 1), false)
                .unwrap_or_else(|e| panic!("{name} pair {k} (l_sum={}) failed: {e}", pr.l_sum));
            assert_eq!(gpu.len(), pts.len());
            for (pi, &pt) in pts.iter().enumerate() {
                let g = gpu[pi] as f64;
                let c = -eval.eval_pair_at(k, pt);
                assert!(
                    g.is_finite(),
                    "{name} pair {k} (l_sum={}) non-finite at pt {pi}: {g}",
                    pr.l_sum
                );
                let dx = pr.p[0] - pt[0];
                let dy = pr.p[1] - pt[1];
                let dz = pr.p[2] - pt[2];
                let t = pr.gamma * (dx * dx + dy * dy + dz * dz);
                let d = (g - c).abs();
                let tol = 1e-6 + 5e-4 * c.abs();
                let ratio = d / tol;
                if ratio > worst_ratio {
                    worst_ratio = ratio;
                    worst_desc = format!(
                        "{name} pair={k} l_sum={} T={t:.4e} pt={pi} gpu={g:.6e} cpu={c:.6e} |d|={d:.3e} tol={tol:.3e}",
                        pr.l_sum
                    );
                }
                assert!(
                    d <= tol,
                    "per-pair mismatch: {name} pair={k} l_sum={} T={t:.4e} pt={pi} gpu={g:.6e} cpu={c:.6e} |d|={d:.3e} tol={tol:.3e}",
                    pr.l_sum
                );
                pt_err_sum[pi] += d;
            }
        }

        for (pi, &s) in pt_err_sum.iter().enumerate() {
            if s > worst_pt_sum {
                worst_pt_sum = s;
                worst_pt_desc = format!("{name} pt={pi} sum|d_k|={s:.3e}");
            }
            assert!(
                s <= 2e-4,
                "accumulated per-pair error exceeded 2e-4 Ha: {name} pt={pi} sum|d_k|={s:.3e}"
            );
        }
    }

    println!("esp_per_pair_contributions_match_cpu worst_pair: {worst_desc}");
    println!("esp_per_pair_contributions_match_cpu worst_pt_sum: {worst_pt_desc}");
}

fn sample_points_04_to_6(count: usize) -> Vec<[f64; 3]> {
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut pts = Vec::with_capacity(count);
    for i in 0..count {
        let u = (i as f64 + 0.5) / count as f64;
        let z = 1.0 - 2.0 * u;
        let rad_xy = (1.0 - z * z).max(0.0).sqrt();
        let theta = golden * i as f64;
        let r = 0.4 + (6.0 - 0.4) * ((i * 73 % count) as f64 / (count - 1) as f64);
        pts.push([r * rad_xy * theta.cos(), r * rad_xy * theta.sin(), r * z]);
    }
    pts
}

#[test]
fn esp_tight_high_l_pairs_finite_and_within_tolerance() {
    let Some(dev) = test_device() else {
        eprintln!(
            "SKIP esp_tight_high_l_pairs_finite_and_within_tolerance: no compatible compute adapter"
        );
        return;
    };
    let pts = sample_points_04_to_6(500);
    let cases = [
        ("h-h_tight", 5usize, 5usize, 1e7_f64, 1e7_f64, false),
        ("h-h_diffuse", 5, 5, 0.05, 0.05, false),
        ("i-i_tight", 6, 6, 1e7, 1e7, false),
        ("i-i_diffuse", 6, 6, 0.05, 0.05, false),
        ("i-i_mixed_same_center", 6, 6, 1e7, 0.05, true),
        ("h-h_mixed_same_center", 5, 5, 1e7, 0.05, true),
    ];

    for (name, la, lb, aa, ab, same_center) in cases {
        let wf = if same_center {
            let c = [0.0, 0.0, 0.0];
            let sha = Shell::new(c, la as u8, true, ShellConvention::Fchk, vec![aa], &[1.0], true, true);
            let shb = Shell::new(c, lb as u8, true, ShellConvention::Fchk, vec![ab], &[1.0], true, true);
            let nbf = sha.nbf() + shb.nbf();
            let c0 = normalize_l2(
                (0..nbf)
                    .map(|k| {
                        let s = if k % 2 == 0 { 1.0 } else { -1.0 };
                        s * (0.6 + 0.4 * (k as f64 * 1.31 + 0.3).cos())
                    })
                    .collect(),
            );
            let mut wf = Wavefunction {
                atoms: vec![make_atom("He", c)],
                coords_bohr: vec![c],
                nuclear_charges: vec![2.0],
                shells: vec![sha, shb],
                nbf,
                n_alpha: 1,
                n_beta: 1,
                unrestricted: false,
                occ_kind: OrbitalOccupationKind::TotalElectron,
                orbitals: vec![Orbital {
                    index_1based: 1,
                    energy_eh: -0.5,
                    occ: 2.0,
                    spin: Spin::Alpha,
                    sym: "A".into(),
                    coefs: c0,
                }],
                densities: Vec::new(),
            };
            let total = wf.density_from_orbitals(false);
            wf.densities.push(DensityMatrix {
                label: "Total SCF Density".into(),
                is_spin: false,
                lower_tri: total,
            });
            wf
        } else {
            fx_pair(la, lb, true, aa, ab).0
        };
        let dm = wf.total_density_lower_tri().unwrap();
        let eval = Arc::new(EspEvaluator::new(&wf, &dm));
        let gpu = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
            .unwrap_or_else(|e| panic!("{name} GPU ESP failed: {e}"))
            .expect("not cancelled");
        assert!(
            gpu.iter().all(|v| v.is_finite()),
            "{name} produced non-finite values"
        );
        let cpu = eval.eval_points(&pts, None).expect("CPU ESP failed");
        let skip = near_nucleus_point_mask(&pts, &eval.nuc_coords);
        assert_within(ProbeKind::Esp, &gpu, &cpu, &skip, &format!("esp_tight_hi/{name}"));
    }
}

#[test]
fn esp_t_sweep_all_boys_branches() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_t_sweep_all_boys_branches: no compatible compute adapter");
        return;
    };
    let (wf, pts) = fx_esp_t_sweep();
    let dm = wf.total_density_lower_tri().unwrap();
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let gpu = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
        .expect("esp_t_sweep GPU ESP failed")
        .expect("not cancelled");
    let cpu = eval.eval_points(&pts, None).expect("CPU ESP failed");
    let skip = near_nucleus_point_mask(&pts, &eval.nuc_coords);
    assert_within(
        ProbeKind::Esp,
        &gpu,
        &cpu,
        &skip,
        "esp_t_sweep_all_boys_branches",
    );
}

#[test]
fn esp_near_zero_cancellation_points() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_near_zero_cancellation_points: no compatible compute adapter");
        return;
    };
    let (wf, pts) = fx_esp_cancellation();
    let dm = wf.total_density_lower_tri().unwrap();
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let gpu = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
        .expect("esp_cancellation GPU ESP failed")
        .expect("not cancelled");
    let cpu = eval.eval_points(&pts, None).expect("CPU ESP failed");
    let mut checked = 0usize;
    let mut max_abs = 0.0_f64;
    for (i, (&g, &c)) in gpu.iter().zip(&cpu).enumerate() {
        if c.abs() < 1e-3 {
            let d = (g as f64 - c as f64).abs();
            max_abs = max_abs.max(d);
            assert!(
                d <= 2e-4,
                "near-zero cancellation mismatch at pt {i}: gpu={g:.6e} cpu={c:.6e} |d|={d:.3e}"
            );
            checked += 1;
        }
    }
    assert!(
        checked >= 20,
        "expected >= 20 points with |V_cpu| < 1e-3, checked {checked}"
    );
    println!("esp_near_zero_cancellation_points: checked={checked} max_abs={max_abs:.3e}");
}

fn fx_esp_multi_center_lo() -> (Wavefunction, Vec<[f64; 3]>) {
    let centers = [
        [-1.1_f64, 0.2, -0.3],
        [0.9, -0.4, 0.25],
        [0.1, 1.0, 0.5],
    ];
    let mut shells = Vec::new();
    let mut coords = Vec::new();
    let mut atoms = Vec::new();
    let mut charges = Vec::new();
    for (ci, &c) in centers.iter().enumerate() {
        let shift = 0.08 * ci as f64;
        shells.push(Shell::new(
            c,
            0,
            true,
            ShellConvention::Fchk,
            vec![0.45 + shift, 1.8 + shift],
            &[0.55, 0.45],
            true,
            true,
        ));
        shells.push(Shell::new(
            c,
            1,
            true,
            ShellConvention::Fchk,
            vec![0.6 + shift, 2.2 + shift],
            &[0.6, 0.4],
            true,
            true,
        ));
        shells.push(Shell::new(
            c,
            2,
            true,
            ShellConvention::Fchk,
            vec![0.75 + shift],
            &[1.0],
            true,
            true,
        ));
        coords.push(c);
        atoms.push(make_atom("C", c));
        charges.push(6.0);
    }
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for i in 0..nbf {
        let row = i * (i + 1) / 2;
        tri[row + i] = 0.6 + 0.15 * (i % 4) as f64;
        for j in 0..i {
            tri[row + j] = 0.08 * ((i * 5 + j * 11) as f64).sin();
        }
    }
    let wf = Wavefunction {
        atoms,
        coords_bohr: coords,
        nuclear_charges: charges,
        shells,
        nbf,
        n_alpha: 9,
        n_beta: 9,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri,
        }],
    };
    (wf, sample_points_04_to_6(160))
}

fn fx_esp_mixed_lo_hi() -> (Wavefunction, Vec<[f64; 3]>) {
    let c_a = [-0.45_f64, 0.1, -0.2];
    let c_b = [0.55, -0.15, 0.25];
    let c_c = [0.05, 0.65, -0.35];
    let shells = vec![
        Shell::new(c_a, 2, true, ShellConvention::Fchk, vec![0.7, 1.9], &[0.6, 0.4], true, true),
        Shell::new(c_b, 2, true, ShellConvention::Fchk, vec![0.8, 2.1], &[0.55, 0.45], true, true),
        Shell::new(c_a, 4, true, ShellConvention::Fchk, vec![0.95], &[1.0], true, true),
        Shell::new(c_b, 5, true, ShellConvention::Fchk, vec![1.05], &[1.0], true, true),
        Shell::new(c_c, 1, true, ShellConvention::Fchk, vec![0.65], &[1.0], true, true),
    ];
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for i in 0..nbf {
        let row = i * (i + 1) / 2;
        tri[row + i] = 0.25 + 0.05 * (i % 3) as f64;
        for j in 0..i {
            tri[row + j] = 0.04 * ((i * 7 + j * 13) as f64).cos();
        }
    }
    let wf = Wavefunction {
        atoms: vec![make_atom("C", c_a), make_atom("N", c_b), make_atom("H", c_c)],
        coords_bohr: vec![c_a, c_b, c_c],
        nuclear_charges: vec![6.0, 7.0, 1.0],
        shells,
        nbf,
        n_alpha: 7,
        n_beta: 7,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri,
        }],
    };
    (wf, sample_points_04_to_6(128))
}

#[test]
fn esp_buffers_cached_per_evaluator() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_buffers_cached_per_evaluator: no compatible compute adapter");
        return;
    };
    let (wf, _) = fx_esp_cancellation();
    let dm = wf.total_density_lower_tri().unwrap();
    let eval1 = Arc::new(EspEvaluator::new(&wf, &dm));
    let b1 = dev.esp_plan(&eval1).expect("first esp_plan build");
    let b2 = dev.esp_plan(&eval1).expect("cached esp_plan lookup");
    assert!(Arc::ptr_eq(&b1, &b2), "same Arc<EspEvaluator> must hit cache");
    assert_eq!(dev.has_esp_cache(), 1);

    let eval2 = Arc::new(EspEvaluator::new(&wf, &dm));
    let b3 = dev.esp_plan(&eval2).expect("new evaluator esp_plan build");
    assert!(
        !Arc::ptr_eq(&b1, &b3),
        "new Arc<EspEvaluator> must rebuild plan"
    );
    assert_eq!(dev.has_esp_cache(), 1);

    drop(eval1);
    let b4 = dev
        .esp_plan(&eval2)
        .expect("cached eval2 lookup after dropping eval1");
    assert!(Arc::ptr_eq(&b3, &b4));
}

#[test]
fn esp_pair_batching_matches_single_batch() {
    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(full_dev) = ComputeDevice::open_headless(allow_sw) else {
        eprintln!("SKIP esp_pair_batching_matches_single_batch: no compatible compute adapter");
        return;
    };

    let static_mp_bytes = |eval: &EspEvaluator| -> (u64, u64, u64) {
        let n_nodes = eval.multipole.nodes.len();
        let nodes_bytes = (n_nodes.max(1) as u64 * 32).max(16);
        let moments_bytes = if n_nodes == 0 {
            16
        } else {
            (n_nodes as u64 * 84 * 4).max(16)
        };
        let ranges_bytes = (n_nodes.max(1) as u64 * 4 * 8).max(16);
        (nodes_bytes, moments_bytes, ranges_bytes)
    };

    let assert_plan_partitions = |eval: &EspEvaluator, plan: &EspGpuPlan| {
        for tier in 0..NUM_ESP_TIERS {
            let expected = eval.tier_offsets[tier]..eval.tier_offsets[tier + 1];
            let mut cursor = expected.start;
            let mut saw_any = false;
            for p in plan.partitions.iter().filter(|p| p.tier == tier) {
                saw_any = true;
                assert!(p.tier < NUM_ESP_TIERS);
                assert!(!p.pair_range.is_empty());
                assert!(p.pair_bytes <= MAX_ESP_BATCH_BYTES);
                assert!(p.term_bytes <= MAX_ESP_BATCH_BYTES);
                assert_eq!(
                    p.pair_range.start, cursor,
                    "ESP tier {tier} partitions must cover pairs contiguously"
                );
                for pr in &eval.pairs[p.pair_range.clone()] {
                    assert_eq!(
                        angular_tier(pr.l_sum),
                        p.tier,
                        "ESP partition tier {} must match pair angular tier",
                        p.tier
                    );
                }
                cursor = p.pair_range.end;
            }
            if expected.is_empty() {
                assert!(!saw_any, "empty tier {tier} must produce zero partitions");
            } else {
                assert_eq!(cursor, expected.end, "tier {tier} must end at offset {}", expected.end);
            }
        }
        assert!(plan.partitions.iter().all(|p| p.tier < NUM_ESP_TIERS));
    };

    // Case 1: lo-only multi-center fixture — one partition per non-empty tier vs >= 4 partitions.
    // Augment with extra Band-1 d shells so total_term_bytes comfortably exceeds 5 * static multipole bytes.
    let (mut wf_lo, pts_lo) = fx_esp_multi_center_lo();
    for (ci, &c) in wf_lo.coords_bohr.clone().iter().enumerate() {
        let shift = 0.08 * ci as f64;
        wf_lo.shells.push(Shell::new(
            c,
            2,
            true,
            ShellConvention::Fchk,
            vec![1.7 + shift, 1.9 + shift],
            &[0.6, 0.4],
            true,
            true,
        ));
        wf_lo.shells.push(Shell::new(
            c,
            2,
            true,
            ShellConvention::Fchk,
            vec![2.1 + shift, 2.3 + shift],
            &[0.6, 0.4],
            true,
            true,
        ));
    }
    wf_lo.nbf = wf_lo.shells.iter().map(Shell::nbf).sum();
    let mut tri_lo = vec![0.0_f64; wf_lo.nbf * (wf_lo.nbf + 1) / 2];
    for i in 0..wf_lo.nbf {
        let row = i * (i + 1) / 2;
        tri_lo[row + i] = 0.35 + 0.05 * (i % 4) as f64;
        for j in 0..i {
            tri_lo[row + j] = 0.04 * ((i * 5 + j * 11) as f64).sin();
        }
    }
    wf_lo.densities = vec![DensityMatrix {
        label: "Total SCF Density".into(),
        is_spin: false,
        lower_tri: tri_lo,
    }];
    let dm_lo = wf_lo.total_density_lower_tri().unwrap();
    let eval_lo = Arc::new(EspEvaluator::new(&wf_lo, &dm_lo));
    let full_plan_lo = full_dev.esp_plan(&eval_lo).expect("full lo plan");
    let non_empty_tiers_lo = (0..NUM_ESP_TIERS)
        .filter(|&t| eval_lo.tier_offsets[t] < eval_lo.tier_offsets[t + 1])
        .count();
    assert_eq!(
        full_plan_lo.partitions.len(),
        non_empty_tiers_lo,
        "lo fixture must use one partition per non-empty tier on full device"
    );
    assert!(full_plan_lo.partitions.iter().all(|p| p.tier < 3));
    assert_plan_partitions(&eval_lo, &full_plan_lo);

    let max_pair_bytes = eval_lo
        .pairs
        .iter()
        .map(|p| (p.term_count as u64 * 8).max(32))
        .max()
        .unwrap_or(32);
    let (nodes_lo, moments_lo, ranges_lo) = static_mp_bytes(&eval_lo);
    let total_term_bytes: u64 = full_plan_lo.partitions.iter().map(|p| p.term_bytes).sum();
    let budget_lo = (total_term_bytes / 5)
        .max(max_pair_bytes)
        .max(nodes_lo)
        .max(moments_lo)
        .max(ranges_lo);
    let batched_dev_lo = ComputeDevice::open_headless(allow_sw)
        .expect("batched lo device")
        .with_budget_override(budget_lo);
    let batched_plan_lo = batched_dev_lo.esp_plan(&eval_lo).expect("batched lo plan");
    assert!(
        batched_plan_lo.partitions.len() >= 4,
        "expected >= 4 lo partitions, got {} (budget={budget_lo}, total_term_bytes={total_term_bytes}, moments={moments_lo})",
        batched_plan_lo.partitions.len()
    );
    assert_plan_partitions(&eval_lo, &batched_plan_lo);

    let g_single = eval_esp_points_gpu(&full_dev, &eval_lo, &pts_lo, None, (0, 1000))
        .expect("single-batch ESP failed")
        .expect("not cancelled");
    let g_batched = eval_esp_points_gpu(&batched_dev_lo, &eval_lo, &pts_lo, None, (0, 1000))
        .expect("batched lo ESP failed")
        .expect("not cancelled");
    assert_eq!(g_single.len(), g_batched.len());
    let cpu_lo = eval_lo.eval_points(&pts_lo, None).expect("CPU lo ESP failed");
    let mut max_lo_d = 0.0_f64;
    let mut n_cancel = 0usize;
    for (i, (&gs, &gb)) in g_single.iter().zip(&g_batched).enumerate() {
        let p = pts_lo[i];
        let v_nuc = eval_lo.eval_nuclear_at(p).abs();
        let d = (gb as f64 - gs as f64).abs();
        max_lo_d = max_lo_d.max(d);
        let strict_tol = 1e-6 * (gs as f64).abs() + 1e-7;
        let scaled_tol = 1e-6 * ((gs as f64).abs() + v_nuc) + 1e-7;
        assert!(
            d <= scaled_tol,
            "lo batching mismatch at pt {i}: single={gs:.8e} batched={gb:.8e} v_nuc={v_nuc:.4} |d|={d:.3e} tol={scaled_tol:.3e}"
        );
        if v_nuc > 2.0 * (gs as f64).abs().max(0.1) {
            n_cancel += 1;
        } else {
            assert!(
                d <= strict_tol,
                "lo non-canceling batching mismatch at pt {i}: single={gs:.8e} batched={gb:.8e} v_nuc={v_nuc:.4} |d|={d:.3e} tol={strict_tol:.3e}"
            );
        }
    }
    println!(
        "esp_pair_batching_matches_single_batch (lo): partitions={} max|d|={max_lo_d:.3e} cancel_pts={n_cancel}/{}",
        batched_plan_lo.partitions.len(),
        pts_lo.len()
    );
    let skip_lo = near_nucleus_point_mask(&pts_lo, &eval_lo.nuc_coords);
    assert_within(ProbeKind::Esp, &g_batched, &cpu_lo, &skip_lo, "esp_batch_lo_vs_cpu");

    // Case 2: mixed lo + hi fixture — verify separate tiered partitions (>= 4 total) match full + CPU
    let (wf_mix, pts_mix) = fx_esp_mixed_lo_hi();
    let dm_mix = wf_mix.total_density_lower_tri().unwrap();
    let eval_mix = Arc::new(EspEvaluator::new(&wf_mix, &dm_mix));
    let full_plan_mix = full_dev.esp_plan(&eval_mix).expect("full mixed plan");
    assert!(full_plan_mix.partitions.iter().any(|p| p.tier < 3));
    assert!(full_plan_mix.partitions.iter().any(|p| p.tier == 3));
    assert_plan_partitions(&eval_mix, &full_plan_mix);

    let max_mix_pair_bytes = eval_mix
        .pairs
        .iter()
        .map(|p| (p.term_count as u64 * 8).max(32))
        .max()
        .unwrap_or(32);
    let (nodes_mix, moments_mix, ranges_mix) = static_mp_bytes(&eval_mix);
    let lo_term_bytes: u64 = eval_mix.pairs[..eval_mix.tier_offsets[3]]
        .iter()
        .map(|p| p.term_count as u64 * 8)
        .sum();
    let hi_term_bytes: u64 = eval_mix.pairs[eval_mix.tier_offsets[3]..]
        .iter()
        .map(|p| p.term_count as u64 * 8)
        .sum();
    let budget_mix = (lo_term_bytes.min(hi_term_bytes) / 2)
        .max(max_mix_pair_bytes)
        .max(nodes_mix)
        .max(moments_mix)
        .max(ranges_mix);
    let batched_dev_mix = ComputeDevice::open_headless(allow_sw)
        .expect("batched mixed device")
        .with_budget_override(budget_mix);
    let batched_plan_mix = batched_dev_mix
        .esp_plan(&eval_mix)
        .expect("batched mixed plan");
    assert!(
        batched_plan_mix.partitions.len() >= 4,
        "expected >= 4 mixed partitions, got {} (budget={budget_mix}, lo_bytes={lo_term_bytes}, hi_bytes={hi_term_bytes}, moments={moments_mix})",
        batched_plan_mix.partitions.len()
    );
    assert!(batched_plan_mix.partitions.iter().any(|p| p.tier < 3));
    assert!(batched_plan_mix.partitions.iter().any(|p| p.tier == 3));
    assert_plan_partitions(&eval_mix, &batched_plan_mix);

    let g_mix_full = eval_esp_points_gpu(&full_dev, &eval_mix, &pts_mix, None, (0, 1000))
        .expect("full mixed ESP failed")
        .expect("not cancelled");
    let g_mix_batched = eval_esp_points_gpu(&batched_dev_mix, &eval_mix, &pts_mix, None, (0, 1000))
        .expect("batched mixed ESP failed")
        .expect("not cancelled");
    let mut max_mix_d = 0.0_f64;
    for (i, (&gs, &gb)) in g_mix_full.iter().zip(&g_mix_batched).enumerate() {
        let d = (gb as f64 - gs as f64).abs();
        max_mix_d = max_mix_d.max(d);
        let tol = 1e-6 * (gs as f64).abs() + 1e-7;
        assert!(
            d <= tol,
            "mixed batching mismatch at pt {i}: full={gs:.8e} batched={gb:.8e} |d|={d:.3e} tol={tol:.3e}"
        );
    }
    println!(
        "esp_pair_batching_matches_single_batch (mix): partitions={} max|d|={max_mix_d:.3e}",
        batched_plan_mix.partitions.len()
    );
    let cpu_mix = eval_mix.eval_points(&pts_mix, None).expect("CPU mixed ESP failed");
    let skip_mix = near_nucleus_point_mask(&pts_mix, &eval_mix.nuc_coords);
    assert_within(
        ProbeKind::Esp,
        &g_mix_batched,
        &cpu_mix,
        &skip_mix,
        "esp_batch_mixed_vs_cpu",
    );

    // Case 3: non-canceling Tier-0 single-term s-s pairs forcing next_pair_bytes > budget
    let ca = [-0.7_f64, 0.0, 0.1];
    let cb = [0.7, 0.0, -0.1];
    let mut shells_s = Vec::with_capacity(32);
    for k in 0..16usize {
        let a = 6.2 + 0.15 * k as f64;
        shells_s.push(Shell::new(
            ca,
            0,
            true,
            ShellConvention::Fchk,
            vec![a],
            &[1.0],
            true,
            true,
        ));
    }
    for k in 0..16usize {
        let a = 6.3 + 0.15 * k as f64;
        shells_s.push(Shell::new(
            cb,
            0,
            true,
            ShellConvention::Fchk,
            vec![a],
            &[1.0],
            true,
            true,
        ));
    }
    let nbf_s = shells_s.len();
    let mut tri_s = vec![0.0_f64; nbf_s * (nbf_s + 1) / 2];
    for i in 0..nbf_s {
        tri_s[i * (i + 1) / 2 + i] = 0.05;
        for j in 0..i {
            tri_s[i * (i + 1) / 2 + j] = 0.008;
        }
    }
    let wf_s = Wavefunction {
        atoms: vec![make_atom("Be", ca), make_atom("Be", cb)],
        coords_bohr: vec![ca, cb],
        nuclear_charges: vec![4.0, 4.0],
        shells: shells_s,
        nbf: nbf_s,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri_s,
        }],
    };
    let eval_s = Arc::new(EspEvaluator::new(&wf_s, &wf_s.densities[0].lower_tri));
    let (nodes_s, moments_s, ranges_s) = static_mp_bytes(&eval_s);
    let total_pair_bytes_s = eval_s.pairs.len() as u64 * 32;
    let budget_s = nodes_s.max(moments_s).max(ranges_s).max(32);
    assert!(
        eval_s.tier_offsets[1] == eval_s.pairs.len() && total_pair_bytes_s > 4 * budget_s,
        "Case 3 requires Tier-0-only pairs with total_pair_bytes ({total_pair_bytes_s}) > 4 * budget ({budget_s})"
    );
    let full_plan_s = full_dev.esp_plan(&eval_s).expect("full Case 3 plan");
    assert_eq!(full_plan_s.partitions.len(), 1);
    let batched_dev_s = ComputeDevice::open_headless(allow_sw)
        .expect("batched Case 3 device")
        .with_budget_override(budget_s);
    let batched_plan_s = batched_dev_s
        .esp_plan(&eval_s)
        .expect("batched Case 3 plan");
    assert!(
        batched_plan_s.partitions.len() >= 4
            && batched_plan_s
                .partitions
                .iter()
                .all(|p| p.tier == 0 && p.pair_bytes <= budget_s),
        "expected >= 4 pair-byte-limited Tier-0 partitions (budget={budget_s}, total_pair_bytes={total_pair_bytes_s}), got {}",
        batched_plan_s.partitions.len()
    );
    assert_plan_partitions(&eval_s, &batched_plan_s);

    let pts_s = sample_points_04_to_6(128);
    let g_s_single = eval_esp_points_gpu(&full_dev, &eval_s, &pts_s, None, (0, 1000))
        .expect("single-batch Case 3 ESP failed")
        .expect("not cancelled");
    let g_s_batched = eval_esp_points_gpu(&batched_dev_s, &eval_s, &pts_s, None, (0, 1000))
        .expect("batched Case 3 ESP failed")
        .expect("not cancelled");
    let mut max_s_d = 0.0_f64;
    for (i, (&gs, &gb)) in g_s_single.iter().zip(&g_s_batched).enumerate() {
        let d = (gb as f64 - gs as f64).abs();
        max_s_d = max_s_d.max(d);
        let tol = 1e-6 * (gs as f64).abs() + 1e-7;
        assert!(
            d <= tol,
            "Tier-0 pair-bytes batching mismatch at pt {i}: single={gs:.8e} batched={gb:.8e} |d|={d:.3e} tol={tol:.3e}"
        );
    }
    println!(
        "esp_pair_batching_matches_single_batch (tier0-pairs): partitions={} budget={budget_s} max|d|={max_s_d:.3e}",
        batched_plan_s.partitions.len()
    );
    let cpu_s = eval_s.eval_points(&pts_s, None).expect("CPU Case 3 ESP failed");
    let skip_s = near_nucleus_point_mask(&pts_s, &eval_s.nuc_coords);
    assert_within(
        ProbeKind::Esp,
        &g_s_batched,
        &cpu_s,
        &skip_s,
        "esp_batch_tier0_pairs_vs_cpu",
    );
}

#[test]
fn esp_large_heavy_atom_cancellation_stays_on_gpu_across_all_screenings() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_large_heavy_atom_cancellation_stays_on_gpu_across_all_screenings: no GPU");
        return;
    };

    // Build a 300-atom neutral complex spanning [-32, +32] bohr:
    // - 2 heavy centers (Z = 75.0) at [-30, 0, 0] and [+30, 0, 0]
    // - 298 heavy centers (Z = 75.0) packed in a globular core spanning ~[-11, +11] bohr
    //   so sum Z_A = 22,500 e and raw V_nuc > 1,500 Ha at outer surface points where
    //   net ESP |V_net| cancels down to < 0.1 Ha (~0.005..0.05 Ha).
    let n_atoms = 300usize;
    let z_heavy = 75.0_f64;
    let mut atoms = Vec::with_capacity(n_atoms);
    let mut coords = Vec::with_capacity(n_atoms);
    let mut charges = Vec::with_capacity(n_atoms);
    let mut shells = Vec::with_capacity(n_atoms * 4);

    let mut positions = Vec::with_capacity(n_atoms);
    positions.push([-30.0_f64, 0.0, 0.0]);
    positions.push([30.0_f64, 0.0, 0.0]);
    // Fill 298 core sites on a deterministic 7x7x7 lattice excluding outer corners, spacing 3.2 bohr.
    let mut core = Vec::with_capacity(343);
    for ix in 0..7i32 {
        for iy in 0..7i32 {
            for iz in 0..7i32 {
                let p = [
                    (ix - 3) as f64 * 3.2,
                    (iy - 3) as f64 * 3.2,
                    (iz - 3) as f64 * 3.2,
                ];
                let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
                core.push((r2, p));
            }
        }
    }
    core.sort_by(|a, b| a.0.total_cmp(&b.0));
    for &(_, p) in core.iter().take(n_atoms - 2) {
        positions.push(p);
    }

    // Per-atom diagonal shell occupations sum exactly to Z = 75.0 (orthogonal shells => Q_elec = sum Z).
    // Tight core s (alpha = 4000): 18 e, inner s (alpha = 180): 17 e,
    // inner p (alpha = 36): 18 e (6/comp), valence d (alpha = 1.6): 22 e (4.4/comp).
    let mut diag = Vec::with_capacity(n_atoms * 10);
    for (ai, &p) in positions.iter().enumerate() {
        atoms.push(make_atom("Re", p));
        coords.push(p);
        charges.push(z_heavy);
        shells.push(Shell::new(
            p,
            0,
            true,
            ShellConvention::Fchk,
            vec![4000.0],
            &[1.0],
            true,
            true,
        ));
        diag.push(18.0);
        shells.push(Shell::new(
            p,
            0,
            true,
            ShellConvention::Fchk,
            vec![180.0],
            &[1.0],
            true,
            true,
        ));
        diag.push(17.0);
        shells.push(Shell::new(
            p,
            1,
            true,
            ShellConvention::Fchk,
            vec![36.0],
            &[1.0],
            true,
            true,
        ));
        diag.extend([6.0; 3]);
        // Keep d shell compact enough that outer surface tails cancel to ~0.01 Ha.
        let alpha_d = 1.6 + 0.02 * (ai % 5) as f64;
        shells.push(Shell::new(
            p,
            2,
            true,
            ShellConvention::Fchk,
            vec![alpha_d],
            &[1.0],
            true,
            true,
        ));
        diag.extend([4.4; 5]);
    }

    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    assert_eq!(nbf, diag.len());
    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for (i, &d) in diag.iter().enumerate() {
        tri[i * (i + 1) / 2 + i] = d;
    }
    let wf = Wavefunction {
        atoms,
        coords_bohr: coords.clone(),
        nuclear_charges: charges,
        shells,
        nbf,
        n_alpha: 0,
        n_beta: 0,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri,
        }],
    };
    let eval = Arc::new(EspEvaluator::new(&wf, &wf.densities[0].lower_tri));
    let total_z: f64 = eval.nuc_charges.iter().sum();
    assert!(total_z > 2_000.0, "expected sum Z > 2000 e, got {total_z}");

    // Construct 1,024 points all >= 0.4 bohr from every nucleus:
    // - 320 outer surface points around the globular core (radius ~13.5..15.5 bohr)
    // - 64 points near the +-30 bohr heavy centers (0.45..2.5 bohr away)
    // - 640 points on a surrounding shell spanning [-32, +32] bohr
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let min_nuc_dist = |pt: [f64; 3]| -> f64 {
        coords
            .iter()
            .map(|c| {
                let dx = pt[0] - c[0];
                let dy = pt[1] - c[1];
                let dz = pt[2] - c[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            })
            .fold(f64::INFINITY, f64::min)
    };
    let mut pts = Vec::with_capacity(1_024);
    let mut probe_idx = 0usize;
    while pts.len() < 320 {
        let z = 1.0 - 2.0 * ((probe_idx as f64 + 0.5) / 512.0);
        let rxy = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden * probe_idx as f64;
        let r = 13.8 + 0.5 * (probe_idx % 4) as f64;
        let pt = [r * rxy * phi.cos(), r * rxy * phi.sin(), r * z];
        if min_nuc_dist(pt) >= 2.2 {
            pts.push(pt);
        }
        probe_idx += 1;
    }
    for side in [-30.0_f64, 30.0] {
        for k in 0..32usize {
            let z = 1.0 - 2.0 * ((k as f64 + 0.5) / 32.0);
            let rxy = (1.0 - z * z).max(0.0).sqrt();
            let phi = golden * k as f64;
            let r = 0.55 + 0.06 * k as f64;
            let pt = [side + r * rxy * phi.cos(), r * rxy * phi.sin(), r * z];
            assert!(min_nuc_dist(pt) >= 0.4);
            pts.push(pt);
        }
    }
    let mut k = 0usize;
    while pts.len() < 1_024 {
        let z = 1.0 - 2.0 * ((k as f64 + 0.5) / 768.0);
        let rxy = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden * (k + 17) as f64;
        let rx = 31.8;
        let ry = 14.5 + 1.5 * ((k % 3) as f64);
        let rz = 14.5 + 1.5 * (((k + 1) % 3) as f64);
        let pt = [rx * rxy * phi.cos(), ry * rxy * phi.sin(), rz * z];
        if min_nuc_dist(pt) >= 0.4 {
            pts.push(pt);
        }
        k += 1;
    }
    assert_eq!(pts.len(), 1_024);

    let cpu_pts_f64 = eval
        .eval_probes_exact(&pts, None)
        .expect("exact CPU point eval");
    let cpu_pts: Vec<f32> = cpu_pts_f64.iter().map(|&v| v as f32).collect();
    let skip_pts = near_nucleus_point_mask(&pts, &eval.nuc_coords);
    assert!(skip_pts.iter().all(|&s| !s), "all 1024 points must be >= 0.4 bohr from nuclei");

    let mut cancel_witnesses = 0usize;
    let mut max_vnuc = 0.0_f64;
    for (i, &p) in pts.iter().enumerate() {
        let v_nuc = eval.eval_nuclear_at(p);
        let v_net = cpu_pts_f64[i].abs();
        max_vnuc = max_vnuc.max(v_nuc);
        if v_nuc > 1_500.0 && v_net < 0.1 {
            cancel_witnesses += 1;
        }
    }
    println!(
        "esp_large_heavy_atom_cancellation: total_Z={total_z:.0} max_Vnuc={max_vnuc:.1}Ha cancel_witnesses={cancel_witnesses}/{}",
        pts.len()
    );
    assert!(
        cancel_witnesses >= 32,
        "expected >= 32 vertices with V_nuc > 1500 Ha and |V_net| < 0.1 Ha, got {cancel_witnesses} (max_Vnuc={max_vnuc:.1})"
    );

    // 20x16x16 grid covering the full [-32, +32] x [-14, +14] x [-14, +14] complex.
    let spec = GridSpec {
        origin: [-32.0, -14.0, -14.0],
        axes: [[64.0 / 19.0, 0.0, 0.0], [0.0, 28.0 / 15.0, 0.0], [0.0, 0.0, 28.0 / 15.0]],
        dims: [20, 16, 16],
    };
    let [nx, ny, nz] = spec.dims;
    let mut grid_coords = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                grid_coords.push(voxel_bohr(&spec, i, j, k));
            }
        }
    }
    let cpu_grid: Vec<f32> = eval
        .eval_probes_exact(&grid_coords, None)
        .expect("exact CPU grid eval")
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let skip_grid = near_nucleus_mask(&spec, &eval.nuc_coords);

    for acc in [
        ScreeningAccuracy::Exact,
        ScreeningAccuracy::Standard,
        ScreeningAccuracy::Fast,
    ] {
        let ctrl = EvalControl {
            screening: acc,
            ..EvalControl::default()
        };
        let gpu_pts = eval_esp_points_gpu(&dev, &eval, &pts, Some(&ctrl), (0, 1000))
            .unwrap_or_else(|e| panic!("300-atom heavy ESP points fell back under {acc:?}: {e}"))
            .expect("not cancelled");
        assert_within(
            ProbeKind::Esp,
            &gpu_pts,
            &cpu_pts,
            &skip_pts,
            &format!("heavy300_pts/{acc:?}"),
        );

        let gpu_grid = eval_esp_grid_gpu(&dev, &eval, spec, "heavy300".into(), Some(&ctrl), (0, 1000))
            .unwrap_or_else(|e| panic!("300-atom heavy ESP grid fell back under {acc:?}: {e}"))
            .expect("not cancelled");
        assert_within(
            ProbeKind::Esp,
            &gpu_grid.data,
            &cpu_grid,
            &skip_grid,
            &format!("heavy300_grid/{acc:?}"),
        );
    }

    let gpu_direct = eval_esp_points_gpu_force_direct(&dev, &eval, &pts, None, (0, 1000))
        .unwrap_or_else(|e| panic!("300-atom heavy force_direct points fell back: {e}"))
        .expect("not cancelled");
    assert_within(
        ProbeKind::Esp,
        &gpu_direct,
        &cpu_pts,
        &skip_pts,
        "heavy300_pts/force_direct",
    );
    assert!(!dev.has_failed());
}

#[test]
fn esp_diffuse_triple_zeta_and_tight_core_multipole_parity() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_diffuse_triple_zeta_and_tight_core_multipole_parity: no GPU");
        return;
    };

    let centers = [
        [-2.2_f64, 0.1, -0.2],
        [0.0, -0.3, 0.4],
        [2.4, 0.25, -0.15],
    ];
    let mut atoms = Vec::with_capacity(centers.len());
    let mut coords = Vec::with_capacity(centers.len());
    let mut charges = Vec::with_capacity(centers.len());
    let mut shells = Vec::new();
    for (ci, &c) in centers.iter().enumerate() {
        atoms.push(make_atom("Si", c));
        coords.push(c);
        charges.push(14.0 + ci as f64);
        // Tight core (alpha = 1e4 -> gamma = 2e4, Band 0)
        shells.push(Shell::new(c, 0, true, ShellConvention::Fchk, vec![1.0e4], &[1.0], true, true));
        // Inner valence (alpha = 2.0 -> gamma = 4.0, Band 1)
        shells.push(Shell::new(c, 1, true, ShellConvention::Fchk, vec![2.0], &[1.0], true, true));
        // Triple-zeta outer valence (alpha = 0.11 -> gamma = 0.22, Band 2)
        shells.push(Shell::new(c, 0, true, ShellConvention::Fchk, vec![0.11], &[1.0], true, true));
        // Diffuse augmentation (alpha = 0.03 -> gamma = 0.06 < 0.15, direct-diffuse)
        shells.push(Shell::new(c, 0, true, ShellConvention::Fchk, vec![0.03], &[1.0], true, true));
    }
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for i in 0..nbf {
        tri[i * (i + 1) / 2 + i] = match i % 6 {
            0 => 2.0,
            1..=3 => 2.0,
            4 => 1.5,
            _ => 0.4,
        };
        for j in 0..i {
            // Add modest off-diagonal couplings between outer valence and diffuse shells across centers.
            if (i % 6 >= 4) && (j % 6 >= 4) {
                tri[i * (i + 1) / 2 + j] = 0.05 * ((i * 5 + j * 7) as f64).cos();
            }
        }
    }
    let wf = Wavefunction {
        atoms,
        coords_bohr: coords,
        nuclear_charges: charges,
        shells,
        nbf,
        n_alpha: 0,
        n_beta: 0,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri,
        }],
    };
    let eval = Arc::new(EspEvaluator::new(&wf, &wf.densities[0].lower_tri));
    let n_active = eval.multipole.n_active_approx;

    let mut saw_band0 = false;
    let mut saw_band2 = false;
    let mut saw_direct_diffuse = false;
    for node in &eval.multipole.nodes {
        if node.gamma_min >= 8.0 {
            saw_band0 = true;
            for acc in [ScreeningAccuracy::Exact, ScreeningAccuracy::Standard, ScreeningAccuracy::Fast] {
                let r = node.r_far(acc, n_active, false);
                assert!(
                    r <= 2.35,
                    "Band 0 core node (gamma_min={}) must have r_far <= 2.35 under {acc:?}, got {r}",
                    node.gamma_min
                );
            }
        } else if node.gamma_min >= 0.15 && node.gamma_min < 1.5 {
            saw_band2 = true;
            assert!(
                node.r_far(ScreeningAccuracy::Standard, n_active, false).is_finite(),
                "Band 2 node (gamma_min={}) must have finite r_far under Standard",
                node.gamma_min
            );
            assert!(
                node.r_far(ScreeningAccuracy::Fast, n_active, false).is_finite(),
                "Band 2 node (gamma_min={}) must have finite r_far under Fast",
                node.gamma_min
            );
        } else if node.gamma_min >= crate::chem::esp_multipole::GAMMA_ALWAYS_NEAR
            && node.gamma_min < 0.15
        {
            saw_direct_diffuse = true;
            for acc in [ScreeningAccuracy::Standard, ScreeningAccuracy::Fast] {
                assert!(
                    node.r_far(acc, n_active, false).is_finite(),
                    "spatially bucketed diffuse node (gamma_min={}) must have finite r_far under {acc:?}",
                    node.gamma_min
                );
            }
        } else if node.c_shift.is_infinite() {
            saw_direct_diffuse = true;
            for acc in [ScreeningAccuracy::Exact, ScreeningAccuracy::Standard, ScreeningAccuracy::Fast] {
                assert_eq!(
                    node.r_far(acc, n_active, false),
                    f32::INFINITY,
                    "ultra-diffuse always-near node (gamma_min={}) must keep r_far == +inf under {acc:?}",
                    node.gamma_min
                );
            }
        }
    }
    assert!(saw_band0 && saw_band2 && saw_direct_diffuse,
        "fixture must contain band0={saw_band0}, band2={saw_band2}, direct_diffuse={saw_direct_diffuse}");

    // Sample near-core through far-field points (including a compact r=16..24 bohr brick so Band 2
    // concentric nodes satisfy d >= r_far and exercise far-field multipole collapse).
    let mut pts = sample_points_04_to_6(192);
    pts.extend(sample_surface_shell_points(&eval.nuc_coords, 128));
    for i in 0..64usize {
        let r = 16.0 + (i as f64) * (8.0 / 63.0);
        let y = 0.05 * ((i % 8) as f64 - 3.5);
        let z = 0.05 * ((i / 8) as f64 - 3.5);
        pts.push([r, y, z]);
    }
    let (sorted_check, _) = crate::chem::esp_multipole::morton_sort_points(&pts);
    for acc in [ScreeningAccuracy::Standard, ScreeningAccuracy::Fast] {
        let band2_collapsed = sorted_check.chunks(64).any(|chunk| {
            let mut blo = [f64::INFINITY; 3];
            let mut bhi = [f64::NEG_INFINITY; 3];
            for &p in chunk {
                for a in 0..3 {
                    blo[a] = blo[a].min(p[a]);
                    bhi[a] = bhi[a].max(p[a]);
                }
            }
            for a in 0..3 {
                blo[a] -= 1e-5;
                bhi[a] += 1e-5;
            }
            eval.multipole
                .nodes
                .iter()
                .filter(|n| n.gamma_min >= 0.15 && n.gamma_min < 1.5)
                .any(|n| {
                    let rf = n.r_far(acc, n_active, false) as f64;
                    if !rf.is_finite() {
                        return false;
                    }
                    let mut d2 = 0.0;
                    for a in 0..3 {
                        let da = (blo[a] - n.center[a]).max(n.center[a] - bhi[a]).max(0.0);
                        d2 += da * da;
                    }
                    d2.sqrt() >= rf
                })
        });
        assert!(
            band2_collapsed,
            "expected at least one Band 2 node to satisfy d_brick >= r_far under {acc:?}"
        );
    }
    let cpu_pts: Vec<f32> = eval
        .eval_probes_exact(&pts, None)
        .expect("CPU exact points")
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let skip_pts = near_nucleus_point_mask(&pts, &eval.nuc_coords);

    let spec = GridSpec {
        origin: [-8.0, -6.0, -6.0],
        axes: [[1.6, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 1.5]],
        dims: [11, 9, 9],
    };
    let mut grid_coords = Vec::with_capacity(11 * 9 * 9);
    for i in 0..spec.dims[0] {
        for j in 0..spec.dims[1] {
            for k in 0..spec.dims[2] {
                grid_coords.push(voxel_bohr(&spec, i, j, k));
            }
        }
    }
    let cpu_grid: Vec<f32> = eval
        .eval_probes_exact(&grid_coords, None)
        .expect("CPU exact grid")
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let skip_grid = near_nucleus_mask(&spec, &eval.nuc_coords);

    for acc in [
        ScreeningAccuracy::Exact,
        ScreeningAccuracy::Standard,
        ScreeningAccuracy::Fast,
    ] {
        let ctrl = EvalControl {
            screening: acc,
            ..EvalControl::default()
        };
        let gpu_pts = eval_esp_points_gpu(&dev, &eval, &pts, Some(&ctrl), (0, 1000))
            .expect("diffuse/core GPU points failed")
            .expect("not cancelled");
        assert_within(
            ProbeKind::Esp,
            &gpu_pts,
            &cpu_pts,
            &skip_pts,
            &format!("diffuse_tz_core_pts/{acc:?}"),
        );
        let gpu_grid = eval_esp_grid_gpu(&dev, &eval, spec, "diff_tz".into(), Some(&ctrl), (0, 1000))
            .expect("diffuse/core GPU grid failed")
            .expect("not cancelled");
        assert_within(
            ProbeKind::Esp,
            &gpu_grid.data,
            &cpu_grid,
            &skip_grid,
            &format!("diffuse_tz_core_grid/{acc:?}"),
        );
    }
}

#[test]
fn esp_streamed_multi_partition_matches_single_partition_without_double_counting() {
    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(cached_dev) = ComputeDevice::open_headless(allow_sw) else {
        eprintln!("SKIP esp_streamed_multi_partition_matches_single_partition_without_double_counting: no GPU");
        return;
    };

    // Multi-center fixture with heavy nuclei, tiers 0..=3 (s, p, d, g, h), and gamma < 0.15 direct-diffuse pairs.
    let c0 = [-2.0_f64, 0.1, -0.15];
    let c1 = [2.1, -0.2, 0.2];
    let c2 = [0.1, 1.8, -0.3];
    let shells = vec![
        // Heavy core/valence + direct-diffuse s on c0
        Shell::new(c0, 0, true, ShellConvention::Fchk, vec![120.0], &[1.0], true, true),
        Shell::new(c0, 0, true, ShellConvention::Fchk, vec![0.03], &[1.0], true, true),
        Shell::new(c0, 2, true, ShellConvention::Fchk, vec![1.2, 0.45], &[0.6, 0.4], true, true),
        Shell::new(c0, 4, true, ShellConvention::Fchk, vec![0.95], &[1.0], true, true),
        // Heavy center c1 reaching Tier 3 (g-h, h-h)
        Shell::new(c1, 0, true, ShellConvention::Fchk, vec![95.0], &[1.0], true, true),
        Shell::new(c1, 1, true, ShellConvention::Fchk, vec![1.6], &[1.0], true, true),
        Shell::new(c1, 2, true, ShellConvention::Fchk, vec![0.85], &[1.0], true, true),
        Shell::new(c1, 5, true, ShellConvention::Fchk, vec![1.05], &[1.0], true, true),
        // Third center c2 contributing bond cells and direct-diffuse coupling
        Shell::new(c2, 0, true, ShellConvention::Fchk, vec![0.035], &[1.0], true, true),
        Shell::new(c2, 1, true, ShellConvention::Fchk, vec![0.75], &[1.0], true, true),
    ];
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for i in 0..nbf {
        tri[i * (i + 1) / 2 + i] = 0.35 + 0.05 * (i % 5) as f64;
        for j in 0..i {
            tri[i * (i + 1) / 2 + j] = 0.025 * ((i * 7 + j * 13) as f64).sin();
        }
    }
    let wf = Wavefunction {
        atoms: vec![make_atom("Fe", c0), make_atom("Cu", c1), make_atom("O", c2)],
        coords_bohr: vec![c0, c1, c2],
        nuclear_charges: vec![26.0, 29.0, 8.0],
        shells,
        nbf,
        n_alpha: 0,
        n_beta: 0,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri,
        }],
    };
    let eval = Arc::new(EspEvaluator::new(&wf, &wf.densities[0].lower_tri));
    assert!(
        eval.multipole.nodes.iter().any(|n| n.gamma_min < 0.15),
        "fixture must include direct-diffuse gamma < 0.15 node"
    );
    for t in 0..NUM_ESP_TIERS {
        assert!(
            eval.tier_offsets[t] < eval.tier_offsets[t + 1],
            "fixture must populate near-field tier {t}"
        );
    }

    let cached_plan = cached_dev.esp_plan(&eval).expect("cached plan");
    assert!(!cached_plan.is_streamed());

    // Compute a tight storage budget covering static multipole buffers + one grid slab while splitting tiers.
    let n_nodes = eval.multipole.nodes.len();
    let nodes_bytes = (n_nodes.max(1) as u64 * 32).max(16);
    let moments_bytes = (n_nodes as u64 * 84 * 4).max(16);
    let ranges_bytes = (n_nodes.max(1) as u64 * 4 * 8).max(16);
    let max_single_term_bytes = eval
        .pairs
        .iter()
        .map(|p| (p.term_count as u64 * 8).max(32))
        .max()
        .unwrap_or(32);
    let spec = GridSpec {
        origin: [-14.0, -12.0, -12.0],
        axes: [[3.5, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        dims: [9, 9, 9],
    };
    let min_slab_bytes = (spec.dims[1] * spec.dims[2] * 8) as u64;
    let small_budget = nodes_bytes
        .max(moments_bytes)
        .max(ranges_bytes)
        .max(max_single_term_bytes)
        .max(min_slab_bytes);
    let streamed_dev = ComputeDevice::open_headless(allow_sw)
        .expect("streamed device")
        .with_esp_cache_ceiling(256)
        .with_budget_override(small_budget);
    let streamed_plan = streamed_dev.esp_plan(&eval).expect("streamed plan");
    assert!(streamed_plan.is_streamed(), "plan must run in streamed mode under 256 B ceiling");
    assert!(
        streamed_plan.partitions.len() >= 4,
        "expected >= 4 streamed partitions, got {}",
        streamed_plan.partitions.len()
    );

    // Combine near-field and far-field points (up to ~24 bohr) so collapsed multipoles are exercised.
    let mut pts = sample_points_04_to_6(128);
    pts.extend((0..128usize).map(|k| {
        let z = 1.0 - 2.0 * ((k as f64 + 0.5) / 128.0);
        let rxy = (1.0 - z * z).max(0.0).sqrt();
        let phi = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt()) * k as f64;
        let r = 10.0 + 14.0 * (k % 3) as f64 / 2.0;
        [r * rxy * phi.cos(), r * rxy * phi.sin(), r * z]
    }));
    let ctrl = EvalControl {
        screening: ScreeningAccuracy::Standard,
        ..EvalControl::default()
    };

    let c_pts = eval_esp_points_gpu(&cached_dev, &eval, &pts, Some(&ctrl), (0, 1000))
        .expect("cached points failed")
        .expect("not cancelled");
    let s_pts = eval_esp_points_gpu(&streamed_dev, &eval, &pts, Some(&ctrl), (0, 1000))
        .expect("streamed points failed")
        .expect("not cancelled");
    let mut max_pt_d = 0.0_f64;
    for (i, (&gc, &gs)) in c_pts.iter().zip(&s_pts).enumerate() {
        let d = (gs as f64 - gc as f64).abs();
        max_pt_d = max_pt_d.max(d);
        let tol = 1e-6 * (gc as f64).abs() + 1e-6;
        assert!(
            d <= tol,
            "streamed vs cached point mismatch at {i}: cached={gc:.8e} streamed={gs:.8e} |d|={d:.3e} tol={tol:.3e}"
        );
    }

    let c_grid = eval_esp_grid_gpu(&cached_dev, &eval, spec, "cached".into(), Some(&ctrl), (0, 1000))
        .expect("cached grid failed")
        .expect("not cancelled");
    let s_grid = eval_esp_grid_gpu(&streamed_dev, &eval, spec, "streamed".into(), Some(&ctrl), (0, 1000))
        .expect("streamed grid failed")
        .expect("not cancelled");
    let mut max_grid_d = 0.0_f64;
    for (i, (&gc, &gs)) in c_grid.data.iter().zip(&s_grid.data).enumerate() {
        let d = (gs as f64 - gc as f64).abs();
        max_grid_d = max_grid_d.max(d);
        let tol = 1e-6 * (gc as f64).abs() + 1e-6;
        assert!(
            d <= tol,
            "streamed vs cached grid mismatch at {i}: cached={gc:.8e} streamed={gs:.8e} |d|={d:.3e} tol={tol:.3e}"
        );
    }
    println!(
        "esp_streamed_multi_partition: partitions={} budget={small_budget} max_pt_d={max_pt_d:.3e} max_grid_d={max_grid_d:.3e}",
        streamed_plan.partitions.len()
    );

    let cpu_pts: Vec<f32> = eval
        .eval_probes_exact(&pts, None)
        .expect("CPU exact points")
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let skip_pts = near_nucleus_point_mask(&pts, &eval.nuc_coords);
    assert_within(ProbeKind::Esp, &s_pts, &cpu_pts, &skip_pts, "esp_streamed_pts_vs_cpu");

    let mut grid_coords = Vec::with_capacity(9 * 9 * 9);
    for i in 0..spec.dims[0] {
        for j in 0..spec.dims[1] {
            for k in 0..spec.dims[2] {
                grid_coords.push(voxel_bohr(&spec, i, j, k));
            }
        }
    }
    let cpu_grid: Vec<f32> = eval
        .eval_probes_exact(&grid_coords, None)
        .expect("CPU exact grid")
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let skip_grid = near_nucleus_mask(&spec, &eval.nuc_coords);
    assert_within(
        ProbeKind::Esp,
        &s_grid.data,
        &cpu_grid,
        &skip_grid,
        "esp_streamed_grid_vs_cpu",
    );
}

#[test]
fn parity_esp_points_two_lobes() {
    use crate::app::fields::FieldState;
    use crate::surface::{Appearance, Surface, SurfaceMesh};
    use std::time::{Duration, Instant};

    let Some(dev) = test_device() else {
        eprintln!("SKIP parity_esp_points_two_lobes: no compatible compute adapter");
        return;
    };
    let (wf, _) = fx_esp_cancellation();
    let dm = wf.total_density_lower_tri().unwrap();
    let eval = EspEvaluator::new(&wf, &dm);
    let mol_origin = [0.25_f32, -0.15, 0.1];

    let make_lobe = |count: usize, radius_bohr: f64| -> (SurfaceMesh, Vec<[f64; 3]>) {
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        let mut pos = Vec::with_capacity(count);
        let mut bohr = Vec::with_capacity(count);
        for i in 0..count {
            let u = (i as f64 + 0.5) / count as f64;
            let z = 1.0 - 2.0 * u;
            let rad_xy = (1.0 - z * z).max(0.0).sqrt();
            let theta = golden * i as f64;
            let pb = [
                radius_bohr * rad_xy * theta.cos(),
                radius_bohr * rad_xy * theta.sin(),
                radius_bohr * z,
            ];
            pos.push([
                (pb[0] * BOHR_TO_ANG - mol_origin[0] as f64) as f32,
                (pb[1] * BOHR_TO_ANG - mol_origin[1] as f64) as f32,
                (pb[2] * BOHR_TO_ANG - mol_origin[2] as f64) as f32,
            ]);
            bohr.push([
                (pos.last().unwrap()[0] as f64 + mol_origin[0] as f64) / BOHR_TO_ANG,
                (pos.last().unwrap()[1] as f64 + mol_origin[1] as f64) / BOHR_TO_ANG,
                (pos.last().unwrap()[2] as f64 + mol_origin[2] as f64) / BOHR_TO_ANG,
            ]);
        }
        let mesh = SurfaceMesh {
            pos,
            nrm: vec![[0.0, 0.0, 1.0]; count],
            tri: Vec::new(),
            sign: 1,
            val: Vec::new(),
        };
        (mesh, bohr)
    };

    let (lobe0, bohr0) = make_lobe(40, 1.8);
    let (lobe1, bohr1) = make_lobe(55, 3.1);

    let mut fields = FieldState::default();
    fields.compute.set_ready_next_gen(Arc::clone(&dev));
    fields.set_wavefunction(wf);
    fields.surfaces.push(Surface {
        id: 1,
        build_gen: 0,
        field_idx: 0,
        iso: 0.05,
        meshes: vec![lobe0, lobe1],
        mapped_field: None,
        mapped_computed_esp: false,
        esp_stale: false,
        appearance: Appearance::for_field(FieldKind::Orbital, -1.0, 1.0),
        visible: true,
    });

    assert!(fields.request_computed_esp(0, false, mol_origin));
    let deadline = Instant::now() + Duration::from_secs(180);
    let mut done_msg = None;
    while Instant::now() < deadline {
        if let Some(msg) = fields.poll_job(mol_origin) {
            done_msg = Some(msg);
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let msg = done_msg.expect("request_computed_esp timed out");
    assert_eq!(msg, "Mapped computed ESP onto surface");
    assert_eq!(
        dev.has_esp_cache(),
        1,
        "request_computed_esp should evaluate through cached GPU ESP buffers"
    );

    let surf = &fields.surfaces[0];
    assert!(surf.mapped_computed_esp);
    assert_eq!(surf.meshes[0].val.len(), bohr0.len());
    assert_eq!(surf.meshes[1].val.len(), bohr1.len());

    let cpu0 = eval.eval_points(&bohr0, None).expect("CPU lobe0 ESP failed");
    let cpu1 = eval.eval_points(&bohr1, None).expect("CPU lobe1 ESP failed");
    let skip0 = near_nucleus_point_mask(&bohr0, &eval.nuc_coords);
    let skip1 = near_nucleus_point_mask(&bohr1, &eval.nuc_coords);
    assert_within(
        ProbeKind::Esp,
        &surf.meshes[0].val,
        &cpu0,
        &skip0,
        "parity_esp_points_two_lobes/lobe0",
    );
    assert_within(
        ProbeKind::Esp,
        &surf.meshes[1].val,
        &cpu1,
        &skip1,
        "parity_esp_points_two_lobes/lobe1",
    );
}

#[test]
fn parity_esp_grid_matches_cpu_grid() {
    use crate::app::fields::FieldState;
    use crate::surface::{Appearance, Surface, SurfaceMesh};
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(dev) = ComputeDevice::open_headless(allow_sw) else {
        eprintln!("SKIP parity_esp_grid_matches_cpu_grid: no compatible compute adapter");
        return;
    };

    // 1. Coarse grid, 3 atoms with a d shell (single-batch lo path + permille progress + cancel).
    let (wf_lo, _) = fx_esp_multi_center_lo();
    let dm_lo = wf_lo.total_density_lower_tri().unwrap();
    let eval_lo = Arc::new(EspEvaluator::new(&wf_lo, &dm_lo));
    let spec_lo = auto_grid_spec(&wf_lo.coords_bohr, GridQuality::Coarse);
    let plan_lo = dev.esp_plan(&eval_lo).expect("lo esp_plan");
    let non_empty_lo = (0..NUM_ESP_TIERS)
        .filter(|&t| eval_lo.tier_offsets[t] < eval_lo.tier_offsets[t + 1])
        .count();
    assert_eq!(plan_lo.partitions.len(), non_empty_lo);
    assert!(plan_lo.partitions.iter().all(|p| p.tier < 3));

    let ctrl_prog = EvalControl::default();
    ctrl_prog.progress.store(500, Ordering::Relaxed);
    let gpu_lo = eval_esp_grid_gpu(
        &dev,
        &eval_lo,
        spec_lo,
        "Computed ESP".into(),
        Some(&ctrl_prog),
        (500, 1000),
    )
    .expect("single-batch lo EspGrid failed")
    .expect("not cancelled");
    assert_eq!(gpu_lo.kind, FieldKind::Potential);
    assert_eq!(gpu_lo.dims, spec_lo.dims);
    assert_eq!(ctrl_prog.progress.load(Ordering::Relaxed), 1000);
    let cpu_lo = eval_lo
        .eval_on_grid(spec_lo, "Computed ESP".into(), None)
        .expect("CPU lo EspGrid failed");
    let skip_lo = near_nucleus_mask(&spec_lo, &eval_lo.nuc_coords);
    assert_within(
        ProbeKind::Esp,
        &gpu_lo.data,
        &cpu_lo.data,
        &skip_lo,
        "esp_grid/lo_3atom_d_coarse",
    );

    let ctrl_cancel = EvalControl::default();
    ctrl_cancel.cancel.store(true, Ordering::Relaxed);
    assert!(
        eval_esp_grid_gpu(
            &dev,
            &eval_lo,
            spec_lo,
            "cancel".into(),
            Some(&ctrl_cancel),
            (500, 1000),
        )
        .expect("cancelled single-batch EspGrid should be Ok(None)")
        .is_none()
    );

    // 2. Single-batch hi-only (i-i pure, l_sum = 12) with odd nz = 9 (proves 4x4x2 covers z = 6..9).
    let (wf_hi, _) = fx_pair(6, 6, true, 1.0, 1.0);
    let dm_hi = wf_hi.total_density_lower_tri().unwrap();
    let eval_hi = Arc::new(EspEvaluator::new(&wf_hi, &dm_hi));
    assert!(
        !eval_hi.pairs.is_empty() && eval_hi.pairs.iter().all(|p| p.l_sum > 8),
        "i-i pure fixture must be hi-only"
    );
    let spec_hi = GridSpec {
        origin: [-2.0, -1.8, -2.2],
        axes: [[0.8, 0.0, 0.0], [0.0, 0.7, 0.0], [0.0, 0.0, 0.55]],
        dims: [5, 5, 9],
    };
    let gpu_hi = eval_esp_grid_gpu(&dev, &eval_hi, spec_hi, "hi".into(), None, (0, 1000))
        .expect("hi EspGrid failed")
        .expect("not cancelled");
    let cpu_hi = eval_hi
        .eval_on_grid(spec_hi, "hi".into(), None)
        .expect("CPU hi EspGrid failed");
    let skip_hi = near_nucleus_mask(&spec_hi, &eval_hi.nuc_coords);
    assert_within(
        ProbeKind::Esp,
        &gpu_hi.data,
        &cpu_hi.data,
        &skip_hi,
        "esp_grid/hi_ii_pure_nz9",
    );

    // 3. Mixed lo + hi multi-batch + forced >= 4-batch f64 accumulation with odd nz = 9.
    let (wf_mix, _) = fx_esp_mixed_lo_hi();
    let dm_mix = wf_mix.total_density_lower_tri().unwrap();
    let eval_mix = Arc::new(EspEvaluator::new(&wf_mix, &dm_mix));
    let spec_mix = GridSpec {
        origin: [-2.2, -2.0, -2.2],
        axes: [[0.75, 0.0, 0.0], [0.0, 0.75, 0.0], [0.0, 0.0, 0.55]],
        dims: [7, 6, 9],
    };
    let full_plan_mix = dev.esp_plan(&eval_mix).expect("full mixed plan");
    assert!(full_plan_mix.partitions.iter().any(|p| p.tier < 3));
    assert!(full_plan_mix.partitions.iter().any(|p| p.tier == 3));

    let max_pair_bytes = eval_mix
        .pairs
        .iter()
        .map(|p| (p.term_count as u64 * 8).max(32))
        .max()
        .unwrap_or(32);
    let n_nodes_mix = eval_mix.multipole.nodes.len();
    let nodes_bytes_mix = (n_nodes_mix.max(1) as u64 * 32).max(16);
    let moments_bytes_mix = if n_nodes_mix == 0 {
        16
    } else {
        (n_nodes_mix as u64 * 84 * 4).max(16)
    };
    let ranges_bytes_mix = (n_nodes_mix.max(1) as u64 * 4 * 8).max(16);
    let lo_term_bytes: u64 = eval_mix.pairs[..eval_mix.tier_offsets[3]]
        .iter()
        .map(|p| p.term_count as u64 * 8)
        .sum();
    let hi_term_bytes: u64 = eval_mix.pairs[eval_mix.tier_offsets[3]..]
        .iter()
        .map(|p| p.term_count as u64 * 8)
        .sum();
    let min_slab_bytes = (spec_mix.dims[1] * spec_mix.dims[2] * 8) as u64;
    let budget_mix = (lo_term_bytes.min(hi_term_bytes) / 2)
        .max(max_pair_bytes)
        .max(nodes_bytes_mix)
        .max(moments_bytes_mix)
        .max(ranges_bytes_mix)
        .max(min_slab_bytes);
    let batched_dev = ComputeDevice::open_headless(allow_sw)
        .expect("batched mixed device")
        .with_budget_override(budget_mix);
    let batched_plan = batched_dev
        .esp_plan(&eval_mix)
        .expect("batched mixed plan");
    assert!(
        batched_plan.partitions.len() >= 4,
        "expected >= 4 mixed grid partitions, got {} (budget={budget_mix}, lo={lo_term_bytes}, hi={hi_term_bytes}, moments={moments_bytes_mix})",
        batched_plan.partitions.len()
    );

    let g_mix_full = eval_esp_grid_gpu(&dev, &eval_mix, spec_mix, "mix".into(), None, (0, 1000))
        .expect("full mixed EspGrid failed")
        .expect("not cancelled");
    let ctrl_mix = EvalControl::default();
    let g_mix_batched = eval_esp_grid_gpu(
        &batched_dev,
        &eval_mix,
        spec_mix,
        "mix_batched".into(),
        Some(&ctrl_mix),
        (200, 900),
    )
    .expect("batched mixed EspGrid failed")
    .expect("not cancelled");
    assert_eq!(ctrl_mix.progress.load(Ordering::Relaxed), 900);
    let cpu_mix = eval_mix
        .eval_on_grid(spec_mix, "mix".into(), None)
        .expect("CPU mixed EspGrid failed");
    let skip_mix = near_nucleus_mask(&spec_mix, &eval_mix.nuc_coords);
    assert_within(
        ProbeKind::Esp,
        &g_mix_full.data,
        &cpu_mix.data,
        &skip_mix,
        "esp_grid/mixed_lo_hi_nz9",
    );
    assert_within(
        ProbeKind::Esp,
        &g_mix_batched.data,
        &cpu_mix.data,
        &skip_mix,
        "esp_grid/mixed_batched_vs_cpu",
    );
    for (i, (&gf, &gb)) in g_mix_full.data.iter().zip(&g_mix_batched.data).enumerate() {
        let d = (gb as f64 - gf as f64).abs();
        let tol = 1e-6 * (gf as f64).abs() + 1e-7;
        assert!(
            d <= tol,
            "mixed EspGrid batching mismatch at voxel {i}: full={gf:.8e} batched={gb:.8e} |d|={d:.3e} tol={tol:.3e}"
        );
    }

    assert!(
        eval_esp_grid_gpu(
            &batched_dev,
            &eval_mix,
            spec_mix,
            "cancel_mix".into(),
            Some(&ctrl_cancel),
            (0, 1000),
        )
        .expect("cancelled multi-batch EspGrid should be Ok(None)")
        .is_none()
    );

    // 4. End-to-end request_computed_esp(..., also_grid = true, ...) installs GPU-computed Potential grid.
    let mut fields = FieldState::default();
    fields.grid_quality = GridQuality::Coarse;
    fields.compute.set_ready_next_gen(Arc::clone(&dev));
    fields.set_wavefunction(wf_lo);
    let mol_origin = [0.0f32; 3];
    let pt_bohr = [2.2_f64, 0.5, 0.4];
    let pt_ang = [
        (pt_bohr[0] * BOHR_TO_ANG) as f32,
        (pt_bohr[1] * BOHR_TO_ANG) as f32,
        (pt_bohr[2] * BOHR_TO_ANG) as f32,
    ];
    fields.surfaces.push(Surface {
        id: 1,
        build_gen: 0,
        field_idx: 0,
        iso: 0.05,
        meshes: vec![SurfaceMesh {
            pos: vec![pt_ang],
            nrm: vec![[0.0, 0.0, 1.0]],
            tri: Vec::new(),
            sign: 1,
            val: Vec::new(),
        }],
        mapped_field: None,
        mapped_computed_esp: false,
        esp_stale: false,
        appearance: Appearance::for_field(FieldKind::Orbital, -1.0, 1.0),
        visible: true,
    });

    assert!(fields.request_computed_esp(0, true, mol_origin));
    let deadline = Instant::now() + Duration::from_secs(180);
    let mut done_msg = None;
    while Instant::now() < deadline {
        if let Some(msg) = fields.poll_job(mol_origin) {
            done_msg = Some(msg);
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        done_msg.as_deref(),
        Some("Mapped computed ESP onto surface")
    );
    assert_eq!(dev.has_esp_cache(), 1);
    let pot_idx = fields.surfaces[0]
        .mapped_field
        .expect("also_grid must attach a mapped FieldKind::Potential grid");
    assert!(!fields.surfaces[0].mapped_computed_esp);
    let pot_grid = &fields.grids[pot_idx];
    assert_eq!(pot_grid.kind, FieldKind::Potential);
    assert_eq!(pot_grid.label, "Computed ESP");
    assert_eq!(pot_grid.dims, spec_lo.dims);
    assert_within(
        ProbeKind::Esp,
        &pot_grid.data,
        &cpu_lo.data,
        &skip_lo,
        "esp_grid/request_computed_esp_also_grid",
    );
}

#[cfg(target_os = "linux")]
fn read_process_rss_bytes() -> Option<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    Some(pages.saturating_mul(4096))
}

#[test]
fn gpu_memory_exhaustion_falls_back_cleanly() {
    use crate::app::fields::{DensityOption, FieldState};
    use crate::chem::orbital_eval::auto_orbital_grid_spec;
    use crate::surface::{Appearance, Surface, SurfaceMesh};
    use std::time::{Duration, Instant};

    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(base_dev) = ComputeDevice::open_headless(allow_sw) else {
        eprintln!("SKIP gpu_memory_exhaustion_falls_back_cleanly: no compatible compute adapter");
        return;
    };
    drop(base_dev);

    let (wf, spec) = fx_large_grid();
    let dm = wf.total_density_lower_tri().unwrap();
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let pts = grid_sample_points(&spec, 256);
    let skip_grid = near_nucleus_mask(&spec, &eval.nuc_coords);
    let skip_pts = near_nucleus_point_mask(&pts, &eval.nuc_coords);
    let skip_none = vec![false; spec.dims[0] * spec.dims[1] * spec.dims[2]];

    let cpu_mo = cpu_exact_grid(FieldUnderTest::Mo(0), &wf, &spec);
    let cpu_rho = cpu_exact_grid(FieldUnderTest::TotalDensity, &wf, &spec);
    let cpu_dm = cpu_exact_grid(FieldUnderTest::Matrix(0), &wf, &spec);
    let cpu_esp_pts = eval.eval_points(&pts, None).expect("CPU ESP points failed");
    let cpu_esp_grid = cpu_exact_grid(FieldUnderTest::EspGrid, &wf, &spec);

    // 1. 64 KiB budget on fx_large_grid: one slab + minimal partitions fit, so all five paths
    // must execute on GPU within tolerance rather than silently falling back.
    let min_slab_bytes = (spec.dims[1] * spec.dims[2] * 4) as u64;
    assert!(
        min_slab_bytes <= 64 * 1024,
        "fx_large_grid single slab ({min_slab_bytes} B) must fit in 64 KiB"
    );
    let dev_64k = ComputeDevice::open_headless(allow_sw)
        .expect("open headless 64k device")
        .with_budget_override(64 * 1024);

    let mo_64k = eval_orbital_on_grid_gpu(&dev_64k, &wf, 0, spec, "mo_64k".into(), None)
        .expect("mo_64k must execute partitioned on GPU under 64 KiB")
        .expect("unexpected cancel for mo_64k");
    assert_within(ProbeKind::Orbital, &mo_64k.data, &cpu_mo, &skip_none, "oom_64k/mo");
    assert!(!dev_64k.has_failed(), "64 KiB budget must not mark device failed after MO");

    let rho_64k = eval_density_from_orbitals_gpu(&dev_64k, &wf, false, spec, "rho_64k".into(), None)
        .expect("rho_64k must execute partitioned on GPU under 64 KiB")
        .expect("unexpected cancel for rho_64k");
    assert_within(ProbeKind::Density, &rho_64k.data, &cpu_rho, &skip_none, "oom_64k/rho");
    assert!(!dev_64k.has_failed(), "64 KiB budget must not mark device failed after orbital density");

    let dm_64k = eval_density_matrix_gpu(&dev_64k, &wf, &dm, FieldKind::Density, spec, "dm_64k".into(), None)
        .expect("dm_64k must execute partitioned on GPU under 64 KiB")
        .expect("unexpected cancel for dm_64k");
    assert_within(ProbeKind::Density, &dm_64k.data, &cpu_dm, &skip_none, "oom_64k/dm");
    assert!(!dev_64k.has_failed(), "64 KiB budget must not mark device failed after density matrix");

    let esp_pts_64k = eval_esp_points_gpu(&dev_64k, &eval, &pts, None, (0, 1000))
        .expect("esp_pts_64k must execute partitioned on GPU under 64 KiB")
        .expect("unexpected cancel for esp_pts_64k");
    assert_within(ProbeKind::Esp, &esp_pts_64k, &cpu_esp_pts, &skip_pts, "oom_64k/esp_pts");
    assert!(!dev_64k.has_failed(), "64 KiB budget must not mark device failed after ESP points");

    // ESP grid outputs vec2<f32> (8 B/voxel), so a single slab of fx_large_grid is 83,232 B > 64 KiB:
    // verify 64 KiB rejects cleanly without poisoning dev_64k, and exact 1-slab budget executes on GPU.
    let esp_grid_min_slab = (spec.dims[1] * spec.dims[2] * 8) as u64;
    assert!(esp_grid_min_slab > 64 * 1024);
    assert!(
        eval_esp_grid_gpu(&dev_64k, &eval, spec, "esp_64k".into(), None, (0, 1000)).is_err(),
        "64 KiB budget must cleanly reject an {esp_grid_min_slab}-byte vec2<f32> ESP slab"
    );
    assert!(!dev_64k.has_failed(), "budget rejection must not mark device failed after ESP grid");
    let dev_esp_slab = ComputeDevice::open_headless(allow_sw)
        .expect("open headless 1-slab ESP device")
        .with_budget_override(esp_grid_min_slab);
    let esp_grid_slab = eval_esp_grid_gpu(&dev_esp_slab, &eval, spec, "esp_slab".into(), None, (0, 1000))
        .expect("esp_grid_slab must execute partitioned on GPU at 1-slab vec2<f32> budget")
        .expect("unexpected cancel for esp_grid_slab");
    assert_within(ProbeKind::Esp, &esp_grid_slab.data, &cpu_esp_grid, &skip_grid, "oom_slab/esp_grid");
    assert!(!dev_esp_slab.has_failed(), "1-slab budget must not mark device failed after ESP grid");

    // 1b. Molecular data strictly larger than 64 KiB (density matrix & ESP pairs/terms) must
    // still run via the partitioned GPU paths (local-matrix streaming and multi-batch ESP).
    // Two spatially separated shell clusters along x keep each slab's local partition < 64 KiB
    // while the full density matrix and ESP pair/term buffers exceed 64 KiB.
    let mut big_shells = Vec::with_capacity(200);
    let mut big_coords = Vec::with_capacity(200);
    let mut big_atoms = Vec::with_capacity(200);
    for cx in [-14.0_f64, 14.0_f64] {
        for i in 0..100usize {
            let t = i as f64;
            let p = [
                cx + 1.4 * (t * 0.61).sin(),
                1.4 * (t * 0.97).cos(),
                1.4 * (t * 0.43 + 0.3).sin(),
            ];
            big_shells.push(Shell::new(
                p,
                0,
                true,
                ShellConvention::Fchk,
                vec![0.8 + 0.05 * (i % 6) as f64],
                &[1.0],
                true,
                true,
            ));
            big_coords.push(p);
            big_atoms.push(make_atom("H", p));
        }
    }
    let big_nbf = big_shells.len();
    let mut big_tri = vec![0.0_f64; big_nbf * (big_nbf + 1) / 2];
    for i in 0..big_nbf {
        let row = i * (i + 1) / 2;
        big_tri[row + i] = 1.0;
        for j in 0..i {
            big_tri[row + j] = 1e-6 * ((i + j) as f64).sin();
        }
    }
    let wf_big = Wavefunction {
        atoms: big_atoms,
        coords_bohr: big_coords,
        nuclear_charges: vec![1.0; big_nbf],
        shells: big_shells,
        nbf: big_nbf,
        n_alpha: 100,
        n_beta: 100,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: big_tri,
        }],
    };
    let spec_big = GridSpec {
        origin: [-16.0, -3.5, -3.5],
        axes: [[32.0 / 15.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dims: [16, 8, 8],
    };
    let dm_big = wf_big.total_density_lower_tri().unwrap();
    let full_tri_bytes = (dm_big.len() * 4) as u64;
    assert!(
        full_tri_bytes > 64 * 1024,
        "expected density matrix > 64 KiB, got {full_tri_bytes} B"
    );
    let cpu_dm_big = cpu_exact_grid(FieldUnderTest::Matrix(0), &wf_big, &spec_big);
    let skip_none_big = vec![false; cpu_dm_big.len()];
    let (dm_big_grid, dm_big_stats) =
        crate::gpu::compute::density::eval_density_matrix_gpu_with_stats(
            &dev_64k,
            &wf_big,
            &dm_big,
            FieldKind::Density,
            spec_big,
            "dm_big_64k".into(),
            None,
        )
        .expect("dm_big_64k must succeed via local-matrix partitioning under 64 KiB")
        .expect("unexpected cancel for dm_big_64k");
    assert!(
        dm_big_stats.used_local_matrix,
        "expected local-matrix partitioned path when full P ({full_tri_bytes} B) > 64 KiB"
    );
    assert_within(
        ProbeKind::Density,
        &dm_big_grid.data,
        &cpu_dm_big,
        &skip_none_big,
        "oom_64k_partitioned/dm_local_matrix",
    );

    let eval_big = Arc::new(EspEvaluator::new(&wf_big, &dm_big));
    let esp_pairs_bytes = eval_big.pairs.len() as u64 * 32;
    let esp_terms_bytes = eval_big.term_index.len() as u64 * 8;
    assert!(
        esp_pairs_bytes > 64 * 1024 || esp_terms_bytes > 64 * 1024,
        "expected ESP molecular buffers > 64 KiB, got pairs={esp_pairs_bytes} B terms={esp_terms_bytes} B"
    );
    let n_nodes_big = eval_big.multipole.nodes.len();
    let moments_bytes_big = (n_nodes_big as u64 * 84 * 4).max(16);
    let nodes_bytes_big = (n_nodes_big.max(1) as u64 * 32).max(16);
    let ranges_bytes_big = (n_nodes_big.max(1) as u64 * 4 * 8).max(16);
    let static_big = moments_bytes_big.max(nodes_bytes_big).max(ranges_bytes_big);
    assert!(static_big > 64 * 1024);
    assert!(
        dev_64k.esp_plan(&eval_big).is_err(),
        "64 KiB budget must cleanly reject {static_big}-byte static multipole buffers"
    );
    assert!(!dev_64k.has_failed(), "budget rejection must not mark device failed");

    let dev_esp_big = ComputeDevice::open_headless(allow_sw)
        .expect("open headless ESP big device")
        .with_budget_override(static_big);
    let plan_big = dev_esp_big
        .esp_plan(&eval_big)
        .expect("partitioned >static ESP plan must build under static_big budget");
    assert!(
        plan_big.partitions.len() > 1,
        "expected multi-partition ESP under {static_big} B, got {}",
        plan_big.partitions.len()
    );
    println!(
        "oom_64k_partitioned stats: full_tri={full_tri_bytes}B static_mp={static_big}B esp_pairs={esp_pairs_bytes}B esp_terms={esp_terms_bytes}B esp_partitions={}",
        plan_big.partitions.len()
    );
    let pts_big = grid_sample_points(&spec_big, 64);
    let cpu_esp_big = eval_big.eval_points(&pts_big, None).expect("CPU big ESP points failed");
    let skip_pts_big = near_nucleus_point_mask(&pts_big, &eval_big.nuc_coords);
    let gpu_esp_big = eval_esp_points_gpu(&dev_esp_big, &eval_big, &pts_big, None, (0, 1000))
        .expect("esp_big must succeed via multi-partition ESP under static_big budget")
        .expect("unexpected cancel for esp_big");
    assert_within(
        ProbeKind::Esp,
        &gpu_esp_big,
        &cpu_esp_big,
        &skip_pts_big,
        "oom_partitioned/esp_pts_batched",
    );
    assert!(!dev_esp_big.has_failed(), "partitioned ESP paths must not mark device failed");

    // 2. Tiny 1 KiB budget: smallest slab/partition cannot fit, so every path returns Err cleanly.
    let dev_1k = ComputeDevice::open_headless(allow_sw)
        .expect("open headless 1k device")
        .with_budget_override(1024);
    assert!(eval_orbital_on_grid_gpu(&dev_1k, &wf, 0, spec, "mo_1k".into(), None).is_err());
    assert!(eval_density_from_orbitals_gpu(&dev_1k, &wf, false, spec, "rho_1k".into(), None).is_err());
    assert!(eval_density_matrix_gpu(&dev_1k, &wf, &dm, FieldKind::Density, spec, "dm_1k".into(), None).is_err());
    assert!(eval_esp_grid_gpu(&dev_1k, &eval, spec, "esp_1k".into(), None, (0, 1000)).is_err());
    assert!(!dev_1k.has_failed(), "budget rejection must not mark device failed");

    // Also confirm sub-16-byte budget fails cleanly in point evaluation.
    let dev_8b = ComputeDevice::open_headless(allow_sw)
        .expect("open headless 8b device")
        .with_budget_override(8);
    assert!(eval_esp_points_gpu(&dev_8b, &eval, &pts, None, (0, 1000)).is_err());
    assert!(!dev_8b.has_failed(), "point budget rejection must not mark device failed");

    // 3. End-to-end FieldState GPU -> CPU fallback on Coarse grid under 1 KiB budget.
    let spec_coarse = auto_grid_spec(&wf.coords_bohr, GridQuality::Coarse);
    let mo_spec_coarse = auto_orbital_grid_spec(&wf, 0, GridQuality::Coarse);
    let cpu_mo_c = cpu_exact_grid(FieldUnderTest::Mo(0), &wf, &mo_spec_coarse);
    let cpu_dm_c = cpu_exact_grid(FieldUnderTest::Matrix(0), &wf, &spec_coarse);
    let cpu_esp_c = cpu_exact_grid(FieldUnderTest::EspGrid, &wf, &spec_coarse);
    let skip_none_mo_c = vec![false; cpu_mo_c.len()];
    let skip_none_c = vec![false; cpu_dm_c.len()];
    let skip_esp_c = near_nucleus_mask(&spec_coarse, &eval.nuc_coords);

    let wait_job = |fields: &mut FieldState| -> String {
        let deadline = Instant::now() + Duration::from_secs(180);
        while Instant::now() < deadline {
            if let Some(msg) = fields.poll_job([0.0; 3]) {
                return msg;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("FieldState fallback job timed out");
    };

    let mut fields = FieldState::default();
    fields.grid_quality = GridQuality::Coarse;
    fields.compute.set_ready_next_gen(Arc::clone(&dev_1k));
    fields.set_wavefunction(wf);

    assert!(fields.request_orbital(0, true, [0.0; 3]));
    let _ = wait_job(&mut fields);
    assert_within(
        ProbeKind::Orbital,
        &fields.grids[0].data,
        &cpu_mo_c,
        &skip_none_mo_c,
        "oom_1k_fieldstate/mo",
    );

    assert!(fields.request_density(DensityOption::Matrix(0), true, [0.0; 3]));
    let _ = wait_job(&mut fields);
    assert_within(
        ProbeKind::Density,
        &fields.grids[1].data,
        &cpu_dm_c,
        &skip_none_c,
        "oom_1k_fieldstate/dm",
    );

    let pt_bohr = [2.4_f64, 0.8, 0.4];
    let pt_ang = [
        (pt_bohr[0] * BOHR_TO_ANG) as f32,
        (pt_bohr[1] * BOHR_TO_ANG) as f32,
        (pt_bohr[2] * BOHR_TO_ANG) as f32,
    ];
    fields.surfaces.push(Surface {
        id: 99,
        build_gen: 0,
        field_idx: 0,
        iso: 0.05,
        meshes: vec![SurfaceMesh {
            pos: vec![pt_ang],
            nrm: vec![[0.0, 0.0, 1.0]],
            tri: Vec::new(),
            sign: 1,
            val: Vec::new(),
        }],
        mapped_field: None,
        mapped_computed_esp: false,
        esp_stale: false,
        appearance: Appearance::for_field(FieldKind::Orbital, -1.0, 1.0),
        visible: true,
    });
    let surf_idx = fields.surfaces.len() - 1;
    assert!(fields.request_computed_esp(surf_idx, true, [0.0; 3]));
    let _ = wait_job(&mut fields);
    let pot_idx = fields.surfaces[surf_idx]
        .mapped_field
        .expect("ESP grid fallback must attach Potential grid");
    assert_within(
        ProbeKind::Esp,
        &fields.grids[pot_idx].data,
        &cpu_esp_c,
        &skip_esp_c,
        "oom_1k_fieldstate/esp_grid",
    );
    assert!(!dev_1k.has_failed());
    assert!(fields.take_compute_failure().is_none());
}

#[test]
fn device_loss_mid_run_falls_back_and_slot_recovers() {
    use crate::app::settings::ComputePreference;
    use crate::app::App;
    use crate::chem::orbital_eval::auto_orbital_grid_spec;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(raw_dev) = ComputeDevice::open_headless_isolated(allow_sw) else {
        eprintln!(
            "SKIP device_loss_mid_run_falls_back_and_slot_recovers: no compatible compute adapter"
        );
        return;
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "cmdview-device-loss-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("create isolated temp dir");
    let _tmp_guard = TempDirGuard(tmp_dir.clone());
    let lock_path = tmp_dir.join("compute-init.lock");

    let (wf, _) = fx_large_grid();
    let spec = auto_orbital_grid_spec(&wf, 0, GridQuality::Coarse);
    assert!(
        spec.dims[0] >= 4,
        "expected >= 4 x-slabs for mid-run device loss, got {:?}",
        spec.dims
    );
    let min_slab_bytes = ((spec.dims[1] * spec.dims[2] * 4) as u64).max(16);
    // Cap storage budget to one x-slab so ChunkPlanner emits >= 4 sequential chunks.
    let dev = raw_dev.with_budget_override(min_slab_bytes);
    let fired = Arc::new(AtomicBool::new(false));
    let fired_cb = Arc::clone(&fired);
    dev.set_after_chunk_hook(2, move |device| {
        fired_cb.store(true, Ordering::Release);
        device.destroy();
    });

    let cpu_mo = cpu_exact_grid(FieldUnderTest::Mo(0), &wf, &spec);
    let skip_none = vec![false; cpu_mo.len()];

    let mut app = App::new();
    app.test_compute_marker_path = Some(lock_path.clone());
    app.compute_pref = ComputePreference::Auto;
    app.compute_crash_locked = false;
    app.fields.grid_quality = GridQuality::Coarse;
    app.fields.set_wavefunction(wf);
    app.fields.compute.set_ready_next_gen(Arc::clone(&dev));

    assert!(app.fields.request_orbital(0, true, [0.0; 3]));
    let job_deadline = Instant::now() + Duration::from_secs(180);
    let mut handled_failure = false;
    while Instant::now() < job_deadline {
        let _ = app.poll_compute_and_surfaces();
        if let Some(failure) = app.fields.take_compute_failure() {
            app.handle_compute_failure(failure);
            handled_failure = true;
        }
        if app.fields.active_job.is_none() {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(app.fields.active_job.is_none(), "orbital job timed out after device loss");
    let _ = app.poll_compute_and_surfaces();
    if let Some(failure) = app.fields.take_compute_failure() {
        app.handle_compute_failure(failure);
        handled_failure = true;
    }

    assert!(fired.load(Ordering::Acquire), "mid-run destroy hook must fire after chunk 2");
    assert!(dev.has_failed(), "destroyed device must report failure");
    assert!(handled_failure, "App must receive and handle ComputeFailure");
    assert_eq!(app.fields.grids.len(), 1, "CPU fallback must deliver the completed grid");
    assert_within(
        ProbeKind::Orbital,
        &app.fields.grids[0].data,
        &cpu_mo,
        &skip_none,
        "device_loss_mid_run/mo_cpu_fallback",
    );

    let init_deadline = Instant::now() + Duration::from_secs(180);
    while app.compute_init_pending() && Instant::now() < init_deadline {
        let _ = app.poll_compute_init();
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(!app.compute_init_pending(), "headless re-init timed out");
    let _ = app.poll_compute_init();

    let recovered = app
        .fields
        .compute
        .current_device()
        .expect("LossTracker must re-open headless compute slot once");
    assert!(!Arc::ptr_eq(&dev, &recovered), "slot must hold a fresh ComputeDevice");
    assert!(!recovered.has_failed(), "recovered device must be healthy");
    assert!(!lock_path.exists(), "isolated compute smoke-test lock must be cleared");

    // Verify LossTracker permits only one re-init within the window.
    recovered.mark_failed("simulated second headless loss".into());
    app.handle_compute_failure(crate::app::fields::ComputeFailure {
        device: Arc::clone(&recovered),
        reason: "simulated second headless loss".into(),
    });
    assert!(app.compute_headless_disabled, "second failure must disable headless retry");
    assert!(
        app.fields.compute.current_device().is_none(),
        "slot must not re-open a second time"
    );
}

#[test]
fn repeated_gpu_calculations_do_not_grow_caches() {
    // Run in an isolated child process so process-wide RSS (`/proc/self/statm`) is not
    // polluted by concurrent tests loading large fixtures and 250 dispatches do not monopolize
    // the shared software-GPU queue.
    if std::env::var_os("CMDVIEW_RSS_CACHE_CHILD").is_none() {
        let exe = std::env::current_exe().expect("test binary path");
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "app::tests::compute_parity_tests::repeated_gpu_calculations_do_not_grow_caches",
                "--nocapture",
            ])
            .env("CMDVIEW_RSS_CACHE_CHILD", "1")
            .status()
            .expect("spawn isolated RSS cache child");
        assert!(
            status.success(),
            "repeated_gpu_calculations_do_not_grow_caches child failed: {status}"
        );
        return;
    }

    let Some(dev) = test_device() else {
        eprintln!("SKIP repeated_gpu_calculations_do_not_grow_caches: no compatible compute adapter");
        return;
    };
    let (wf_orb, spec_orb) = fx_open_shell_cancellation();
    let dm_orb = wf_orb.total_density_lower_tri().unwrap();

    let (wf_mix, _) = fx_esp_mixed_lo_hi();
    let spec_mix = GridSpec {
        origin: [-2.2, -2.0, -2.2],
        axes: [[0.75, 0.0, 0.0], [0.0, 0.75, 0.0], [0.0, 0.0, 0.55]],
        dims: [7, 6, 9],
    };
    let dm_mix = wf_mix.total_density_lower_tri().unwrap();
    let eval_mix_shared = Arc::new(EspEvaluator::new(&wf_mix, &dm_mix));

    let (wf_lo, _) = fx_esp_multi_center_lo();
    let spec_lo = auto_grid_spec(&wf_lo.coords_bohr, GridQuality::Coarse);
    let dm_lo = wf_lo.total_density_lower_tri().unwrap();
    let eval_lo_shared = Arc::new(EspEvaluator::new(&wf_lo, &dm_lo));
    let pts_mix = grid_sample_points(&spec_mix, 64);

    #[cfg(target_os = "linux")]
    let mut rss_after_10 = None;
    #[cfg(target_os = "linux")]
    let mut rss_after_50 = None;

    for iter in 1..=50usize {
        let mo = eval_orbital_on_grid_gpu(&dev, &wf_orb, 0, spec_orb, "mo".into(), None)
            .expect("MO failed")
            .expect("not cancelled");
        assert_eq!(mo.dims, spec_orb.dims);

        let rho = eval_density_from_orbitals_gpu(&dev, &wf_orb, false, spec_orb, "rho".into(), None)
            .expect("orbital density failed")
            .expect("not cancelled");
        assert_eq!(rho.dims, spec_orb.dims);

        let dmat = eval_density_matrix_gpu(
            &dev,
            &wf_orb,
            &dm_orb,
            FieldKind::Density,
            spec_orb,
            "dm".into(),
            None,
        )
        .expect("density matrix failed")
        .expect("not cancelled");
        assert_eq!(dmat.dims, spec_orb.dims);

        // Alternate shared reuse and fresh Arc<EspEvaluator> instances to exercise weak-cache eviction.
        let (eval, spec) = if iter % 5 == 0 {
            (Arc::new(EspEvaluator::new(&wf_mix, &dm_mix)), spec_mix)
        } else if iter % 2 == 0 {
            (Arc::clone(&eval_lo_shared), spec_lo)
        } else {
            (Arc::clone(&eval_mix_shared), spec_mix)
        };
        let ep = eval_esp_points_gpu(&dev, &eval, &pts_mix, None, (0, 1000))
            .expect("ESP points failed")
            .expect("not cancelled");
        assert_eq!(ep.len(), pts_mix.len());

        let eg = eval_esp_grid_gpu(&dev, &eval, spec, "esp".into(), None, (0, 1000))
            .expect("ESP grid failed")
            .expect("not cancelled");
        assert_eq!(eg.dims, spec.dims);

        assert!(
            dev.kernels.len() <= 13,
            "kernel cache grew past 13 entries on iter {iter}: {}",
            dev.kernels.len()
        );
        assert!(
            dev.has_esp_cache() <= 1,
            "ESP cache grew past 1 entry on iter {iter}: {}",
            dev.has_esp_cache()
        );

        #[cfg(target_os = "linux")]
        if iter == 10 {
            rss_after_10 = read_process_rss_bytes();
        } else if iter == 50 {
            rss_after_50 = read_process_rss_bytes();
        }
    }

    assert!(!dev.has_failed(), "device must stay healthy across 50 runs");
    #[cfg(target_os = "linux")]
    if let (Some(r10), Some(r50)) = (rss_after_10, rss_after_50) {
        let delta = r50.saturating_sub(r10);
        println!(
            "repeated_gpu_calculations_do_not_grow_caches: kernels={} esp_cache={} rss10={:.2}MB rss50={:.2}MB delta={:.2}MB",
            dev.kernels.len(),
            dev.has_esp_cache(),
            r10 as f64 / (1024.0 * 1024.0),
            r50 as f64 / (1024.0 * 1024.0),
            delta as f64 / (1024.0 * 1024.0),
        );
        assert!(
            delta < 64 * 1024 * 1024,
            "RSS grew by {delta} bytes (>= 64 MB) between run 10 ({r10}) and run 50 ({r50})"
        );
    }
}

#[test]
fn cpu_gpu_large_grid_parity() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP cpu_gpu_large_grid_parity: no compatible compute adapter");
        return;
    };
    let (wf, spec) = fx_large_grid();
    let dm = wf.total_density_lower_tri().unwrap();
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let skip_none = vec![false; spec.dims[0] * spec.dims[1] * spec.dims[2]];
    let skip_esp = near_nucleus_mask(&spec, &eval.nuc_coords);

    let gpu_rho = eval_density_from_orbitals_gpu(&dev, &wf, false, spec, "rho".into(), None)
        .expect("large-grid density GPU failed")
        .expect("not cancelled");
    let cpu_rho = cpu_exact_grid(FieldUnderTest::TotalDensity, &wf, &spec);
    assert_within(
        ProbeKind::Density,
        &gpu_rho.data,
        &cpu_rho,
        &skip_none,
        "large_grid/total_density",
    );

    let gpu_esp = eval_esp_grid_gpu(&dev, &eval, spec, "esp".into(), None, (0, 1000))
        .expect("large-grid ESP GPU failed")
        .expect("not cancelled");
    let cpu_esp = cpu_exact_grid(FieldUnderTest::EspGrid, &wf, &spec);
    assert_within(
        ProbeKind::Esp,
        &gpu_esp.data,
        &cpu_esp,
        &skip_esp,
        "large_grid/esp_grid",
    );
}

// ============================================================================
// Task 6.3 Benchmarks & Screening Statistics (all #[ignore])
// ============================================================================

fn fx_bench_phases() -> (Wavefunction, Vec<f64>) {
    let n_atoms = 6usize;
    let radius = 2.6_f64;
    let mut atoms = Vec::with_capacity(n_atoms);
    let mut coords = Vec::with_capacity(n_atoms);
    let mut charges = Vec::with_capacity(n_atoms);
    let mut shells = Vec::with_capacity(n_atoms * 2);

    for i in 0..n_atoms {
        let ang = (i as f64) * std::f64::consts::TAU / (n_atoms as f64);
        let z = if i % 2 == 0 { 0.4 } else { -0.4 };
        let c = [radius * ang.cos(), radius * ang.sin(), z];
        atoms.push(make_atom("C", c));
        coords.push(c);
        charges.push(6.0);
        shells.push(Shell::new(
            c,
            0,
            true,
            ShellConvention::Fchk,
            vec![3.2, 0.7],
            &[0.45, 0.65],
            true,
            true,
        ));
        shells.push(Shell::new(
            c,
            1,
            true,
            ShellConvention::Fchk,
            vec![1.1, 0.35],
            &[0.5, 0.6],
            true,
            true,
        ));
    }

    let nbf: usize = shells.iter().map(Shell::nbf).sum(); // 6 * (1 + 3) = 24
    let mut alpha_vecs: Vec<Vec<f64>> = (0..6)
        .map(|k| {
            (0..nbf)
                .map(|j| ((k + 1) as f64 * (j + 2) as f64 * 0.37).cos() + 0.1 * ((j + k) as f64 * 0.73).sin())
                .collect()
        })
        .collect();
    s_orthonormalize(&shells, &mut alpha_vecs);
    let mut beta_vecs: Vec<Vec<f64>> = (0..5)
        .map(|k| {
            (0..nbf)
                .map(|j| ((k + 1) as f64 * (j + 3) as f64 * 0.41).sin() + 0.08 * ((j + 2 * k) as f64 * 0.61).cos())
                .collect()
        })
        .collect();
    s_orthonormalize(&shells, &mut beta_vecs);

    let mut orbitals = Vec::with_capacity(alpha_vecs.len() + beta_vecs.len());
    for (idx, coefs) in alpha_vecs.into_iter().enumerate() {
        orbitals.push(Orbital {
            index_1based: idx + 1,
            energy_eh: -0.9 + 0.12 * idx as f64,
            occ: 1.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs,
        });
    }
    for (idx, coefs) in beta_vecs.into_iter().enumerate() {
        orbitals.push(Orbital {
            index_1based: idx + 1,
            energy_eh: -0.88 + 0.12 * idx as f64,
            occ: 1.0,
            spin: Spin::Beta,
            sym: "A".into(),
            coefs,
        });
    }

    let mut wf = Wavefunction {
        atoms,
        coords_bohr: coords,
        nuclear_charges: charges,
        shells,
        nbf,
        n_alpha: 6,
        n_beta: 5,
        unrestricted: true,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals,
        densities: Vec::new(),
    };
    let total = wf.density_from_orbitals(false);
    let spin = wf.density_from_orbitals(true);
    wf.densities.push(DensityMatrix {
        label: "Total SCF Density".into(),
        is_spin: false,
        lower_tri: total.clone(),
    });
    wf.densities.push(DensityMatrix {
        label: "Spin SCF Density".into(),
        is_spin: true,
        lower_tri: spin,
    });
    (wf, total)
}

fn sample_surface_shell_points(nuclei: &[[f64; 3]], target: usize) -> Vec<[f64; 3]> {
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for p in nuclei {
        for c in 0..3 {
            mn[c] = mn[c].min(p[c]);
            mx[c] = mx[c].max(p[c]);
        }
    }
    let center = [
        0.5 * (mn[0] + mx[0]),
        0.5 * (mn[1] + mx[1]),
        0.5 * (mn[2] + mx[2]),
    ];
    let base_r = [
        0.5 * (mx[0] - mn[0]) + 2.0,
        0.5 * (mx[1] - mn[1]) + 2.0,
        0.5 * (mx[2] - mn[2]) + 2.0,
    ];
    let mut out = Vec::with_capacity(target);
    let mut i = 0usize;
    while out.len() < target {
        let frac = ((i % 4096) as f64 + 0.5) / 4096.0;
        let z = 1.0 - 2.0 * frac;
        let rxy = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden * (i as f64);
        let shell_scale = 0.85 + 0.45 * ((i / 4096) as f64 * 0.37).sin().abs();
        let pt = [
            center[0] + shell_scale * base_r[0] * rxy * phi.cos(),
            center[1] + shell_scale * base_r[1] * rxy * phi.sin(),
            center[2] + shell_scale * base_r[2] * z,
        ];
        if !is_near_nucleus(pt, nuclei) {
            out.push(pt);
        }
        i += 1;
    }
    out
}

fn fx_scaling_lattice(n_atoms: usize, dense: bool) -> (Wavefunction, GridSpec, Vec<[f64; 3]>) {
    let side_x = (n_atoms as f64).cbrt().ceil() as usize;
    let side_y = (n_atoms as f64 / side_x as f64).sqrt().ceil() as usize;
    let spacing = 2.6_f64;

    let mut atoms = Vec::with_capacity(n_atoms);
    let mut coords = Vec::with_capacity(n_atoms);
    let mut charges = Vec::with_capacity(n_atoms);
    let mut shells = Vec::with_capacity(n_atoms * 2);
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];

    for idx in 0..n_atoms {
        let ix = idx % side_x;
        let iy = (idx / side_x) % side_y;
        let iz = idx / (side_x * side_y);
        let p = [
            ix as f64 * spacing,
            iy as f64 * spacing,
            iz as f64 * spacing,
        ];
        for c in 0..3 {
            mn[c] = mn[c].min(p[c]);
            mx[c] = mx[c].max(p[c]);
        }
        atoms.push(make_atom("C", p));
        coords.push(p);
        charges.push(6.0);
        shells.push(Shell::new(
            p,
            0,
            true,
            ShellConvention::Fchk,
            vec![0.9, 0.3],
            &[0.55, 0.45],
            true,
            true,
        ));
        shells.push(Shell::new(
            p,
            1,
            true,
            ShellConvention::Fchk,
            vec![0.7],
            &[1.0],
            true,
            true,
        ));
    }

    let nbf: usize = shells.iter().map(Shell::nbf).sum(); // 4 * n_atoms
    let n_occ = n_atoms.min(16);
    let mut orbitals = Vec::with_capacity(n_occ);
    for k in 0..n_occ {
        let mut coefs = vec![0.0_f64; nbf];
        let norm = 1.0 / (n_atoms.min(8) as f64).sqrt();
        for a in 0..n_atoms {
            if (a + k) % (n_atoms / n_atoms.min(8)).max(1) == 0 {
                let sign = if (a + k) % 2 == 0 { 1.0 } else { -1.0 };
                let base = a * 4;
                coefs[base] = sign * 0.7 * norm;
                coefs[base + 1 + (k % 3)] = sign * 0.5 * norm;
            }
        }
        let coefs = normalize_l2(coefs);
        orbitals.push(Orbital {
            index_1based: k + 1,
            energy_eh: -0.5 + 0.02 * k as f64,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs,
        });
    }

    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for mu in 0..nbf {
        let atom_a = mu / 4;
        let ca = coords[atom_a];
        let row = mu * (mu + 1) / 2;
        tri[row + mu] = 0.6;
        for nu in 0..mu {
            let atom_b = nu / 4;
            if dense {
                tri[row + nu] = 0.05 * ((mu * 3 + nu * 7) as f64).cos();
            } else {
                let cb = coords[atom_b];
                let dx = ca[0] - cb[0];
                let dy = ca[1] - cb[1];
                let dz = ca[2] - cb[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 <= 140.0 {
                    let decay = (-0.15 * r2).exp();
                    let sign = if (mu + nu) % 2 == 0 { 1.0 } else { -1.0 };
                    let val = sign * 0.25 * decay;
                    if val.abs() >= 1e-10 {
                        tri[row + nu] = val;
                    }
                }
            }
        }
    }

    let step = 1.0_f64;
    let pad = 2.0_f64;
    let mut origin = [0.0; 3];
    let mut dims = [0usize; 3];
    for c in 0..3 {
        origin[c] = mn[c] - pad;
        let span = (mx[c] + pad) - origin[c];
        dims[c] = (span / step).ceil() as usize + 1;
    }
    let spec = GridSpec {
        origin,
        axes: [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        dims,
    };

    let wf = Wavefunction {
        atoms,
        coords_bohr: coords.clone(),
        nuclear_charges: charges,
        shells,
        nbf,
        n_alpha: n_occ,
        n_beta: n_occ,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals,
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri,
        }],
    };
    let pts = sample_surface_shell_points(&coords, 32);
    (wf, spec, pts)
}

fn fx_screening_chain() -> (Wavefunction, Vec<f64>, GridSpec) {
    let n_atoms = 30usize;
    let mut atoms = Vec::with_capacity(n_atoms);
    let mut coords = Vec::with_capacity(n_atoms);
    let mut charges = Vec::with_capacity(n_atoms);
    let mut shells = Vec::with_capacity(n_atoms * 2);
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];

    for i in 0..n_atoms {
        let ang = (i as f64) * 0.85;
        let p = [i as f64 * 1.8, 3.0 * ang.cos(), 3.0 * ang.sin()];
        for c in 0..3 {
            mn[c] = mn[c].min(p[c]);
            mx[c] = mx[c].max(p[c]);
        }
        atoms.push(make_atom("C", p));
        coords.push(p);
        charges.push(6.0);
        shells.push(Shell::new(
            p,
            0,
            true,
            ShellConvention::Fchk,
            vec![0.9, 0.3],
            &[0.55, 0.45],
            true,
            true,
        ));
        shells.push(Shell::new(
            p,
            1,
            true,
            ShellConvention::Fchk,
            vec![0.7],
            &[1.0],
            true,
            true,
        ));
    }

    let nbf: usize = shells.iter().map(Shell::nbf).sum(); // 120
    let mut mo_coefs = vec![0.0_f64; nbf];
    for (i, c) in mo_coefs.iter_mut().enumerate() {
        let atom = i / 4;
        // Localized-ish amplitude spanning the chain with varying strength.
        let env = 0.2 + 0.8 * (atom as f64 * 0.35).cos().abs();
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        *c = sign * env;
    }
    let mo_coefs = normalize_l2(mo_coefs);

    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for mu in 0..nbf {
        let ca = coords[mu / 4];
        let row = mu * (mu + 1) / 2;
        tri[row + mu] = 0.6;
        for nu in 0..mu {
            let cb = coords[nu / 4];
            let dx = ca[0] - cb[0];
            let dy = ca[1] - cb[1];
            let dz = ca[2] - cb[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 <= 120.0 {
                let sign = if (mu + nu) % 2 == 0 { 1.0 } else { -1.0 };
                let val = sign * 0.25 * (-0.18 * r2).exp();
                if val.abs() >= 1e-10 {
                    tri[row + nu] = val;
                }
            }
        }
    }

    let dims = [48usize, 20, 20];
    let pad = 3.0_f64;
    let mut origin = [0.0; 3];
    let mut step = [0.0; 3];
    for c in 0..3 {
        origin[c] = mn[c] - pad;
        step[c] = ((mx[c] + pad) - origin[c]) / (dims[c] - 1) as f64;
    }
    let spec = GridSpec {
        origin,
        axes: [[step[0], 0.0, 0.0], [0.0, step[1], 0.0], [0.0, 0.0, step[2]]],
        dims,
    };
    let wf = Wavefunction {
        atoms,
        coords_bohr: coords,
        nuclear_charges: charges,
        shells,
        nbf,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vec![Orbital {
            index_1based: 1,
            energy_eh: -0.5,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: "A".into(),
            coefs: mo_coefs,
        }],
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri.clone(),
        }],
    };
    (wf, tri, spec)
}

fn orbital_shell_passes_brick_mirror(sh: &Shell, ga: f32, dist: f32, share: f32) -> bool {
    use crate::chem::screening::angular_sum_max;
    if share < 0.0 {
        return true;
    }
    if ga == 0.0 {
        return false;
    }
    if share == 0.0 {
        return true;
    }
    let f32_max = 3.4028234e38_f32;
    if !(ga > 0.0 && ga <= f32_max) {
        return true;
    }
    let k_ang = crate::chem::screening::f64_to_f32_up(angular_sum_max(
        sh.l as usize,
        sh.pure,
        sh.convention,
    ));
    if !(k_ang > 0.0 && k_ang <= f32_max) {
        return true;
    }
    let scale = 1.0001_f32 * ga * k_ang;
    if !(scale > 0.0 && scale <= f32_max) {
        return true;
    }
    let l = sh.l as u32;
    let lf = l as f32;
    let dist2 = dist * dist;
    let mut rad_bound = 0.0_f32;
    for (&alpha_f64, &coef_f64) in sh.exps.iter().zip(&sh.norm_coefs) {
        let ca = (coef_f64 as f32).abs();
        if ca == 0.0 {
            continue;
        }
        let alpha = alpha_f64 as f32;
        if ca.is_nan() || ca > f32_max || alpha.is_nan() || alpha <= 0.0 || alpha > f32_max {
            return true;
        }
        let arg = alpha * dist2;
        let gl = if l == 0 {
            (-arg).exp()
        } else if 2.0 * arg >= lf {
            let mut d_pow = 1.0_f32;
            for _ in 0..l {
                d_pow *= dist;
            }
            if d_pow <= 1.0e30 && arg <= 80.0 {
                d_pow * (-arg).exp()
            } else {
                (lf * dist.ln() - arg).exp()
            }
        } else {
            (lf / (2.0 * alpha * std::f32::consts::E)).powf(0.5 * lf)
        };
        if gl.is_nan() || gl > f32_max {
            return true;
        }
        rad_bound += ca * gl;
        if scale * rad_bound > share {
            return true;
        }
    }
    scale * rad_bound > share
}

fn measure_mo_brick_stats(
    wf: &Wavefunction,
    mo_idx: usize,
    spec: &GridSpec,
    acc: ScreeningAccuracy,
    bypass_slab_filter: bool,
) -> (f64, f64, usize) {
    use crate::chem::screening::{mo_shell_coeffs, screening_budget, slab_candidates};
    use crate::gpu::compute::orbitals::f64_to_f32_down;

    let n_shells = wf.shells.len();
    let g_coeffs = mo_shell_coeffs(wf, mo_idx);
    let share_f32 = if n_shells == 0 {
        0.0_f32
    } else {
        f64_to_f32_down(screening_budget(acc, ProbeKind::Orbital) / n_shells as f64)
    };
    let [nx, ny, nz] = spec.dims;
    let mut total_cands = 0usize;
    let mut n_slabs = 0usize;
    let mut total_bricks = 0usize;
    let mut total_retained = 0usize;

    let origin = [
        spec.origin[0] as f32,
        spec.origin[1] as f32,
        spec.origin[2] as f32,
    ];
    let ax0 = [
        spec.axes[0][0] as f32,
        spec.axes[0][1] as f32,
        spec.axes[0][2] as f32,
    ];
    let ax1 = [
        spec.axes[1][0] as f32,
        spec.axes[1][1] as f32,
        spec.axes[1][2] as f32,
    ];
    let ax2 = [
        spec.axes[2][0] as f32,
        spec.axes[2][1] as f32,
        spec.axes[2][2] as f32,
    ];

    let mut x0 = 0usize;
    while x0 < nx {
        let x1 = (x0 + 4).min(nx);
        let cands: Vec<u32> = if bypass_slab_filter {
            (0..n_shells as u32).collect()
        } else if share_f32 == 0.0 {
            g_coeffs
                .iter()
                .enumerate()
                .filter_map(|(i, &ga)| (ga > 0.0).then_some(i as u32))
                .collect()
        } else {
            slab_candidates(wf, &g_coeffs, spec, x0..x1, share_f32 as f64)
        };
        total_cands += cands.len();
        n_slabs += 1;

        let bx1 = x1 - 1;
        for by0 in (0..ny).step_by(4) {
            let by1 = (by0 + 3).min(ny - 1);
            for bz0 in (0..nz).step_by(4) {
                let bz1 = (bz0 + 3).min(nz - 1);
                let mut brick_lo = [3.4028234e38_f32; 3];
                let mut brick_hi = [-3.4028234e38_f32; 3];
                for &fi in &[x0 as f32, bx1 as f32] {
                    for &fj in &[by0 as f32, by1 as f32] {
                        for &fk in &[bz0 as f32, bz1 as f32] {
                            for axis in 0..3 {
                                let c = origin[axis]
                                    + ax0[axis] * fi
                                    + ax1[axis] * fj
                                    + ax2[axis] * fk;
                                let pad = (c.abs() + 1.0) * 1e-6_f32;
                                brick_lo[axis] = brick_lo[axis].min(c - pad);
                                brick_hi[axis] = brick_hi[axis].max(c + pad);
                            }
                        }
                    }
                }
                let mut ret = 0usize;
                for &si in &cands {
                    let sh = &wf.shells[si as usize];
                    let dx = (brick_lo[0] - sh.center[0] as f32)
                        .max(sh.center[0] as f32 - brick_hi[0])
                        .max(0.0);
                    let dy = (brick_lo[1] - sh.center[1] as f32)
                        .max(sh.center[1] as f32 - brick_hi[1])
                        .max(0.0);
                    let dz = (brick_lo[2] - sh.center[2] as f32)
                        .max(sh.center[2] as f32 - brick_hi[2])
                        .max(0.0);
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    if orbital_shell_passes_brick_mirror(sh, g_coeffs[si as usize], dist, share_f32)
                    {
                        ret += 1;
                    }
                }
                total_retained += ret;
                total_bricks += 1;
            }
        }
        x0 = x1;
    }

    (
        total_cands as f64 / n_slabs.max(1) as f64,
        total_retained as f64 / total_bricks.max(1) as f64,
        total_bricks,
    )
}

#[test]
fn chunk_major_points_bitwise_equals_pass_major() {
    let Some(mut dev) = test_device() else {
        eprintln!("SKIP chunk_major_points_bitwise_equals_pass_major: no GPU");
        return;
    };
    let (wf, _) = fx_esp_mixed_lo_hi();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let pts = sample_surface_shell_points(&wf.coords_bohr, 5_000);

    let chunk_out = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
        .expect("chunk-major points ok")
        .expect("not cancelled");
    let pass_out = {
        Arc::get_mut(&mut dev)
            .expect("test device wrapper is unshared")
            .force_esp_pass_major = true;
        eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
            .expect("pass-major points ok")
            .expect("not cancelled")
    };
    assert_eq!(chunk_out.len(), pass_out.len());
    for (i, (&c, &p)) in chunk_out.iter().zip(&pass_out).enumerate() {
        assert_eq!(
            c.to_bits(),
            p.to_bits(),
            "point {i} bitwise mismatch: chunk={c:.8e} ({:#010x}) vs pass={p:.8e} ({:#010x})",
            c.to_bits(),
            p.to_bits()
        );
    }
}

#[test]
fn chunk_major_grid_bitwise_equals_pass_major() {
    let Some(mut dev) = test_device() else {
        eprintln!("SKIP chunk_major_grid_bitwise_equals_pass_major: no GPU");
        return;
    };
    let (wf, _) = fx_esp_multi_center_lo();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let mut spec = auto_grid_spec(&wf.coords_bohr, GridQuality::Coarse);
    if spec.dims[0].is_multiple_of(4) {
        spec.dims[0] += 1;
    }
    assert_ne!(spec.dims[0] % 4, 0);
    spec.dims[1] = spec.dims[1].min(19);
    spec.dims[2] = spec.dims[2].min(17);

    let chunk_grid = eval_esp_grid_gpu(&dev, &eval, spec, "cm".into(), None, (0, 1000))
        .expect("chunk-major grid ok")
        .expect("not cancelled");
    let pass_grid = {
        Arc::get_mut(&mut dev)
            .expect("test device wrapper is unshared")
            .force_esp_pass_major = true;
        eval_esp_grid_gpu(&dev, &eval, spec, "pm".into(), None, (0, 1000))
            .expect("pass-major grid ok")
            .expect("not cancelled")
    };
    assert_eq!(chunk_grid.data.len(), pass_grid.data.len());
    for (i, (&c, &p)) in chunk_grid.data.iter().zip(&pass_grid.data).enumerate() {
        assert_eq!(
            c.to_bits(),
            p.to_bits(),
            "voxel {i} bitwise mismatch: chunk={c:.8e} ({:#010x}) vs pass={p:.8e} ({:#010x})",
            c.to_bits(),
            p.to_bits()
        );
    }
}

#[test]
fn chunk_major_partial_tail_matches_pass_major() {
    let Some(mut dev) = test_device() else {
        eprintln!("SKIP chunk_major_partial_tail_matches_pass_major: no GPU");
        return;
    };
    let (wf, _) = fx_esp_mixed_lo_hi();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let n = 64 * 37 + 13;
    let pts = sample_surface_shell_points(&wf.coords_bohr, n);
    assert_eq!(pts.len(), n);

    let chunk_out = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
        .expect("chunk-major partial tail ok")
        .expect("not cancelled");
    let pass_out = {
        Arc::get_mut(&mut dev)
            .expect("test device wrapper is unshared")
            .force_esp_pass_major = true;
        eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
            .expect("pass-major partial tail ok")
            .expect("not cancelled")
    };
    assert_eq!(chunk_out.len(), n);
    for (i, (&c, &p)) in chunk_out.iter().zip(&pass_out).enumerate() {
        assert_eq!(
            c.to_bits(),
            p.to_bits(),
            "partial tail point {i} mismatch: chunk={c:.8e} vs pass={p:.8e}"
        );
    }
}

#[test]
fn streamed_plan_still_uses_pass_major_path() {
    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(raw_dev) = ComputeDevice::open_headless(allow_sw) else {
        eprintln!("SKIP streamed_plan_still_uses_pass_major_path: no GPU");
        return;
    };

    // Build a multi-tier high-l wavefunction whose dense-weight GPU ESP plan exceeds 1 MiB (`1 << 20`).
    let centers: Vec<[f64; 3]> = (0..10)
        .map(|i| [i as f64 * 1.35 - 5.4, (i % 2) as f64 * 0.8, (i % 3) as f64 * 0.6])
        .collect();
    let mut shells = Vec::new();
    let mut atoms = Vec::new();
    let mut charges = Vec::new();
    for &c in &centers {
        shells.push(Shell::new(
            c,
            0,
            true,
            ShellConvention::Fchk,
            vec![80.0, 12.0, 1.8, 0.04],
            &[0.25, 0.25, 0.25, 0.25],
            true,
            true,
        ));
        shells.push(Shell::new(
            c,
            2,
            true,
            ShellConvention::Fchk,
            vec![2.4, 0.9, 0.35],
            &[0.4, 0.35, 0.25],
            true,
            true,
        ));
        shells.push(Shell::new(
            c,
            4,
            true,
            ShellConvention::Fchk,
            vec![1.5, 0.65],
            &[0.55, 0.45],
            true,
            true,
        ));
        shells.push(Shell::new(
            c,
            5,
            true,
            ShellConvention::Fchk,
            vec![1.1, 0.5],
            &[0.5, 0.5],
            true,
            true,
        ));
        atoms.push(make_atom("Fe", c));
        charges.push(26.0);
    }
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for i in 0..nbf {
        tri[i * (i + 1) / 2 + i] = 0.3 + 0.04 * (i % 5) as f64;
        for j in 0..i {
            tri[i * (i + 1) / 2 + j] = 0.03 * ((i * 5 + j * 11) as f64).sin();
        }
    }
    let wf = Wavefunction {
        atoms,
        coords_bohr: centers,
        nuclear_charges: charges,
        shells,
        nbf,
        n_alpha: 0,
        n_beta: 0,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri,
        }],
    };
    let eval = Arc::new(EspEvaluator::new(&wf, &wf.densities[0].lower_tri));

    let dev = raw_dev.with_esp_cache_ceiling(1 << 20);
    let plan = dev.esp_plan(&eval).expect("streamed plan");
    assert!(
        plan.total_bytes > (1 << 20),
        "expected plan total_bytes > 1 MiB, got {}",
        plan.total_bytes
    );
    assert!(plan.is_streamed(), "plan exceeding 1 MiB ceiling must be streamed");

    let pts = sample_points_04_to_6(192);
    let out = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
        .expect("streamed points ok")
        .expect("not cancelled");
    assert_eq!(out.len(), pts.len());
    assert_eq!(plan.test_partition_uploads(), plan.partitions.len());
}

#[test]
fn chunk_major_cancel_returns_none() {
    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(raw_dev) = ComputeDevice::open_headless(allow_sw) else {
        eprintln!("SKIP chunk_major_cancel_returns_none: no GPU");
        return;
    };
    let (wf, _) = fx_esp_multi_center_lo();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));

    // 32 KiB storage budget caps point slot capacity to 2048 points while keeping the small
    // fixture cached (`!plan.is_streamed()`), forcing 3 main chunks on 6144 points.
    let dev = raw_dev.with_budget_override(32_768);
    let plan = dev.esp_plan(&eval).expect("cached plan");
    assert!(!plan.is_streamed());

    let ctrl = EvalControl::default();
    let cancel_flag = Arc::clone(&ctrl.cancel);
    // Chunk 1 is pre-flight (<= 2048 packed probe points); chunk 2 is main chunk 1.
    dev.set_after_chunk_hook(2, move |_| {
        cancel_flag.store(true, std::sync::atomic::Ordering::Release);
    });

    let pts = sample_surface_shell_points(&wf.coords_bohr, 6_144);
    let res = eval_esp_points_gpu(&dev, &eval, &pts, Some(&ctrl), (0, 1000))
        .expect("cancellation must not report GPU error");
    assert!(res.is_none(), "expected Ok(None) after mid-chunk cancellation");
}

#[test]
fn esp_points_first_main_chunk_at_least_floor_on_fast_device() {
    use crate::gpu::compute::esp::{
        eval_esp_points_gpu_with_timings, preflight_report_points_for_test, PreflightReport,
    };
    use crate::gpu::compute::stream::MAX_SAFE_CHUNK_MS;

    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_points_first_main_chunk_at_least_floor_on_fast_device: no GPU");
        return;
    };
    let (wf, dm) = fx_bench_phases();
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let pts = sample_surface_shell_points(&wf.coords_bohr, 20_000);

    let report: PreflightReport = preflight_report_points_for_test(&dev, &eval, &pts)
        .expect("preflight ok")
        .expect("not cancelled");
    assert!(
        report.ns_per_item.is_finite() && report.ns_per_item > 0.0,
        "expected positive finite preflight ns_per_item, got {}",
        report.ns_per_item
    );

    if crate::gpu::probe::is_software_adapter_name(&dev.adapter_name, "") {
        return;
    }

    let (_, timings) = eval_esp_points_gpu_with_timings(&dev, &eval, &pts, None, (0, 1000))
        .expect("ESP points ok")
        .expect("not cancelled");
    if timings.dispatch_and_readback.as_secs_f64() * 1e3 <= MAX_SAFE_CHUNK_MS {
        assert!(
            timings.min_chunk_units >= 8192.min(pts.len()),
            "expected first/min main chunk >= 8192, got {}",
            timings.min_chunk_units
        );
    }
}

#[test]
fn esp_dense_direct_pairs_preserve_cancellation() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_dense_direct_pairs_preserve_cancellation: no GPU");
        return;
    };
    let center = [0.0; 3];
    let wf = Wavefunction {
        atoms: vec![make_atom("He", center)],
        coords_bohr: vec![center],
        nuclear_charges: vec![2.0],
        shells: vec![Shell::new(
            center,
            0,
            true,
            ShellConvention::Fchk,
            vec![900.0; 50],
            &[0.02; 50],
            true,
            true,
        )],
        nbf: 1,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: Vec::new(),
    };
    let eval = Arc::new(EspEvaluator::new(&wf, &[2.0]));
    let point = [(40.0_f64 / 1800.0).sqrt(), 0.0, 0.0];
    let exact = eval.eval_point_exact(point);
    let ctrl = EvalControl {
        screening: ScreeningAccuracy::Exact,
        ..Default::default()
    };
    let gpu = eval_esp_points_gpu(&dev, &eval, &[point], Some(&ctrl), (0, 1000))
        .expect("direct GPU ESP")
        .expect("not cancelled")[0];
    assert!(
        within_tolerance(ProbeKind::Esp, f64::from(gpu), exact),
        "GPU={gpu}, exact={exact}"
    );
}

#[test]
fn esp_heavy_core_within_tolerance() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_heavy_core_within_tolerance: no GPU");
        return;
    };

    let centers = [[-2.4_f64, 0.0, 0.0], [2.4, 0.0, 0.0]];
    let z_xe = 54.0_f64;
    let mut atoms = Vec::with_capacity(2);
    let mut shells = Vec::new();
    let mut diag = Vec::new();
    for (ai, &p) in centers.iter().enumerate() {
        atoms.push(make_atom("Xe", p));
        // Tight core s (alpha = 3200): 12 e, inner s (alpha = 150): 10 e,
        // inner p (alpha = 32): 12 e (4/comp), valence d (alpha = 1.5): 20 e (4/comp) => 54 e.
        shells.push(Shell::new(
            p,
            0,
            true,
            ShellConvention::Fchk,
            vec![3200.0, 900.0],
            &[0.6, 0.4],
            true,
            true,
        ));
        diag.push(12.0);
        shells.push(Shell::new(
            p,
            0,
            true,
            ShellConvention::Fchk,
            vec![150.0, 42.0],
            &[0.55, 0.45],
            true,
            true,
        ));
        diag.push(10.0);
        shells.push(Shell::new(
            p,
            1,
            true,
            ShellConvention::Fchk,
            vec![32.0, 9.5],
            &[0.6, 0.4],
            true,
            true,
        ));
        diag.extend([4.0; 3]);
        let alpha_d = 1.5 + 0.05 * ai as f64;
        shells.push(Shell::new(
            p,
            2,
            true,
            ShellConvention::Fchk,
            vec![alpha_d, 0.55],
            &[0.65, 0.35],
            true,
            true,
        ));
        diag.extend([4.0; 5]);
    }
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for (i, &d) in diag.iter().enumerate() {
        tri[i * (i + 1) / 2 + i] = d;
    }
    let wf = Wavefunction {
        atoms,
        coords_bohr: centers.to_vec(),
        nuclear_charges: vec![z_xe, z_xe],
        shells,
        nbf,
        n_alpha: 0,
        n_beta: 0,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri,
        }],
    };
    let eval = Arc::new(EspEvaluator::new(&wf, &wf.densities[0].lower_tri));

    // Sample 2,000 points across shells at 1.0, 2.0, and 3.0 bohr around the two Z = 54 nuclei.
    let radii = [1.0_f64, 2.0, 3.0];
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut pts = Vec::with_capacity(2_000);
    let mut idx = 0usize;
    while pts.len() < 2_000 {
        let c = centers[idx % 2];
        let r = radii[(idx / 2) % 3];
        let k = idx / 6;
        let z = 1.0 - 2.0 * (((k % 340) as f64 + 0.5) / 340.0);
        let rxy = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden * k as f64;
        let pt = [
            c[0] + r * rxy * phi.cos(),
            c[1] + r * rxy * phi.sin(),
            c[2] + r * z,
        ];
        if !is_near_nucleus(pt, &centers) {
            pts.push(pt);
        }
        idx += 1;
    }

    let gpu_vals = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
        .expect("GPU Z=54 ESP ok")
        .expect("not cancelled");
    let mut max_abs_diff = 0.0_f64;
    for (i, (&g, &pt)) in gpu_vals.iter().zip(&pts).enumerate() {
        let cpu_exact = eval.eval_point_exact(pt);
        let diff = (g as f64 - cpu_exact).abs();
        max_abs_diff = max_abs_diff.max(diff);
        assert!(
            within_tolerance(ProbeKind::Esp, g as f64, cpu_exact),
            "Z=54 point {i} exceeded ESP tolerance: gpu={g:.6e} cpu={cpu_exact:.6e} |diff|={diff:.3e}"
        );
    }
    println!("esp_heavy_core_within_tolerance: max_abs_diff={max_abs_diff:.3e} Ha");
}

#[test]
#[ignore]
fn bench_compute_phases() {
    use crate::gpu::compute::density::{
        eval_density_from_orbitals_gpu_with_timings, eval_density_matrix_gpu_with_timings,
    };
    use crate::gpu::compute::esp::{
        eval_esp_grid_gpu_with_timings, eval_esp_points_gpu_with_timings,
    };
    use crate::gpu::compute::orbitals::eval_orbital_on_grid_gpu_with_timings;
    use std::time::Instant;

    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let init_start = Instant::now();
    let Ok(dev) = ComputeDevice::open_headless(allow_sw) else {
        eprintln!("SKIP bench_compute_phases: no compatible compute adapter");
        return;
    };
    let device_init = init_start.elapsed();
    let device_init_ms = device_init.as_secs_f64() * 1e3;

    let (wf, total_dm) = fx_bench_phases();
    let eval = Arc::new(EspEvaluator::new(&wf, &total_dm));
    let n_shells = wf.shells.len();
    let n_occ = wf.orbitals.len();
    let n_pairs = eval.pairs.len();
    let n_terms: usize = eval.pairs.iter().map(|p| p.term_count as usize).sum();

    println!(
        "\n=== bench_compute_phases (adapter={}, device_init={device_init_ms:.2} ms) ===",
        dev.adapter_name
    );
    println!(
        "Fixture: 6-atom puckered C ring, n_shells={n_shells}, nbf={}, n_occ={n_occ} (6a/5b), esp_pairs={n_pairs}, esp_terms={n_terms}",
        wf.nbf
    );
    println!(
        "{:<16} {:<10} {:>12} {:>8} {:>9} {:>9} {:>10} {:>9} {:>10} {:>7} {:>9} {:>6}",
        "field", "phase", "dims/pts", "init_ms", "comp_ms", "upld_ms", "disp_sum", "val_ms", "total_ms", "chk0_u", "chk0_ms", "chks"
    );

    let wall_disp_ns = |wall: std::time::Duration, t: &crate::gpu::compute::stream::ComputeTimings| -> f64 {
        let non_disp = t.kernel_compile + t.upload + t.cpu_validation;
        wall.saturating_sub(non_disp).as_nanos() as f64
    };

    let print_row = |field: &str,
                     phase: &str,
                     dims_s: String,
                     init_ms: f64,
                     t: &crate::gpu::compute::stream::ComputeTimings,
                     wall_ms: f64| {
        println!(
            "{field:<16} {phase:<10} {dims_s:>12} {init_ms:>8.2} {:>9.2} {:>9.2} {:>10.2} {:>9.2} {wall_ms:>10.2} {:>7} {:>9.2} {:>6}",
            t.kernel_compile.as_secs_f64() * 1e3,
            t.upload.as_secs_f64() * 1e3,
            t.dispatch_and_readback.as_secs_f64() * 1e3,
            t.cpu_validation.as_secs_f64() * 1e3,
            t.chunk0_units,
            t.chunk0_elapsed.as_secs_f64() * 1e3,
            t.chunk_count,
        );
    };

    let spec_c = auto_grid_spec(&wf.coords_bohr, GridQuality::Coarse);
    let spec_m = auto_grid_spec(&wf.coords_bohr, GridQuality::Medium);
    let spec_f = auto_grid_spec(&wf.coords_bohr, GridQuality::Fine);
    let pt_counts = [("Coarse", 4_096usize), ("Medium", 16_384), ("Fine", 65_536)];

    let mut mo_ns_vox = 0.0_f64;
    let mut orb_ns_vox = 0.0_f64;
    let mut dm_ns_vox = 0.0_f64;
    let mut esp_pt_ns = 0.0_f64;
    let mut esp_grid_ns = 0.0_f64;

    // 1. MO
    for (phase, spec, init_ms) in [
        ("cold", spec_c, device_init_ms),
        ("warmup", spec_c, 0.0),
        ("Coarse", spec_c, 0.0),
        ("Medium", spec_m, 0.0),
        ("Fine", spec_f, 0.0),
    ] {
        let s0 = Instant::now();
        let (_, t) = eval_orbital_on_grid_gpu_with_timings(&dev, &wf, 0, spec, "mo".into(), None)
            .expect("MO failed")
            .expect("not cancelled");
        let wall = s0.elapsed();
        print_row(
            "MO",
            phase,
            format!("{}x{}x{}", spec.dims[0], spec.dims[1], spec.dims[2]),
            init_ms,
            &t,
            wall.as_secs_f64() * 1e3,
        );
        if phase == "Fine" {
            let vox = (spec.dims[0] * spec.dims[1] * spec.dims[2]) as f64;
            mo_ns_vox = wall_disp_ns(wall, &t) / vox;
        }
    }

    // 2. Total orbital density
    for (phase, spec) in [
        ("cold", spec_c),
        ("warmup", spec_c),
        ("Coarse", spec_c),
        ("Medium", spec_m),
        ("Fine", spec_f),
    ] {
        let s0 = Instant::now();
        let (_, t) = eval_density_from_orbitals_gpu_with_timings(
            &dev,
            &wf,
            false,
            spec,
            "rho".into(),
            None,
        )
        .expect("orbital density failed")
        .expect("not cancelled");
        let wall = s0.elapsed();
        print_row(
            "OrbitalDensity",
            phase,
            format!("{}x{}x{}", spec.dims[0], spec.dims[1], spec.dims[2]),
            0.0,
            &t,
            wall.as_secs_f64() * 1e3,
        );
        if phase == "Fine" {
            let vox = (spec.dims[0] * spec.dims[1] * spec.dims[2]) as f64;
            orb_ns_vox = wall_disp_ns(wall, &t) / vox;
        }
    }

    // 3. Density matrix
    for (phase, spec) in [
        ("cold", spec_c),
        ("warmup", spec_c),
        ("Coarse", spec_c),
        ("Medium", spec_m),
        ("Fine", spec_f),
    ] {
        let s0 = Instant::now();
        let (_, t) = eval_density_matrix_gpu_with_timings(
            &dev,
            &wf,
            &total_dm,
            FieldKind::Density,
            spec,
            "dm".into(),
            None,
        )
        .expect("density matrix failed")
        .expect("not cancelled");
        let wall = s0.elapsed();
        print_row(
            "DensityMatrix",
            phase,
            format!("{}x{}x{}", spec.dims[0], spec.dims[1], spec.dims[2]),
            0.0,
            &t,
            wall.as_secs_f64() * 1e3,
        );
        if phase == "Fine" {
            let vox = (spec.dims[0] * spec.dims[1] * spec.dims[2]) as f64;
            dm_ns_vox = wall_disp_ns(wall, &t) / vox;
        }
    }

    // 4. Spin density (builds f64 P_s on host + dispatches density-matrix kernel)
    for (phase, spec) in [
        ("warmup", spec_c),
        ("Coarse", spec_c),
        ("Medium", spec_m),
        ("Fine", spec_f),
    ] {
        let s0 = Instant::now();
        let (_, t) = eval_density_from_orbitals_gpu_with_timings(
            &dev,
            &wf,
            true,
            spec,
            "spin".into(),
            None,
        )
        .expect("spin density failed")
        .expect("not cancelled");
        print_row(
            "SpinDensity",
            phase,
            format!("{}x{}x{}", spec.dims[0], spec.dims[1], spec.dims[2]),
            0.0,
            &t,
            s0.elapsed().as_secs_f64() * 1e3,
        );
    }

    // 5. ESP points
    let pts_c = sample_surface_shell_points(&wf.coords_bohr, pt_counts[0].1);
    let pts_m = sample_surface_shell_points(&wf.coords_bohr, pt_counts[1].1);
    let pts_f = sample_surface_shell_points(&wf.coords_bohr, pt_counts[2].1);
    for (phase, pts) in [
        ("cold", &pts_c),
        ("warmup", &pts_c),
        ("Coarse", &pts_c),
        ("Medium", &pts_m),
        ("Fine", &pts_f),
    ] {
        let s0 = Instant::now();
        let (_, t) = eval_esp_points_gpu_with_timings(&dev, &eval, pts, None, (0, 1000))
            .expect("ESP points failed")
            .expect("not cancelled");
        let wall = s0.elapsed();
        print_row(
            "EspPoints",
            phase,
            format!("{} pts", pts.len()),
            0.0,
            &t,
            wall.as_secs_f64() * 1e3,
        );
        if phase == "Fine" {
            esp_pt_ns = wall_disp_ns(wall, &t) / pts.len() as f64;
        }
    }

    // 6. ESP grid
    for (phase, spec) in [
        ("cold", spec_c),
        ("warmup", spec_c),
        ("Coarse", spec_c),
        ("Medium", spec_m),
        ("Fine", spec_f),
    ] {
        let s0 = Instant::now();
        let (_, t) =
            eval_esp_grid_gpu_with_timings(&dev, &eval, spec, "esp".into(), None, (0, 1000))
                .expect("ESP grid failed")
                .expect("not cancelled");
        let wall = s0.elapsed();
        print_row(
            "EspGrid",
            phase,
            format!("{}x{}x{}", spec.dims[0], spec.dims[1], spec.dims[2]),
            0.0,
            &t,
            wall.as_secs_f64() * 1e3,
        );
        if phase == "Fine" {
            let vox = (spec.dims[0] * spec.dims[1] * spec.dims[2]) as f64;
            esp_grid_ns = wall_disp_ns(wall, &t) / vox;
        }
    }

    println!("\nDerived Fine-grid non-overlapped wall unit costs (raw device, divide by 25.0 for llvmpipe->HW seed):");
    println!(
        "  MO:             {mo_ns_vox:>8.1} ns/vox  (/{n_shells} shells = {:.2} ns/vox-shell; /25 = {:.3})",
        mo_ns_vox / n_shells as f64,
        mo_ns_vox / (n_shells as f64 * 25.0)
    );
    println!(
        "  OrbitalDensity: {orb_ns_vox:>8.1} ns/vox  (/({n_occ}*{n_shells}) = {:.2} ns/vox-occ-shell; /25 = {:.3})",
        orb_ns_vox / (n_occ * n_shells) as f64,
        orb_ns_vox / ((n_occ * n_shells) as f64 * 25.0)
    );
    println!(
        "  DensityMatrix:  {dm_ns_vox:>8.1} ns/vox  (/({n_shells}^2) = {:.2} ns/vox-sh2; /25 = {:.3})",
        dm_ns_vox / (n_shells * n_shells) as f64,
        dm_ns_vox / ((n_shells * n_shells) as f64 * 25.0)
    );
    println!(
        "  EspPoints:      {esp_pt_ns:>8.1} ns/pt   (/{n_pairs} pairs = {:.2} ns/pair-pt; /{n_terms} terms = {:.2} ns/term-pt; /25 = {:.3} ns/term-pt)",
        esp_pt_ns / n_pairs as f64,
        esp_pt_ns / n_terms as f64,
        esp_pt_ns / (n_terms as f64 * 25.0)
    );
    println!(
        "  EspGrid:        {esp_grid_ns:>8.1} ns/vox  (/{n_pairs} pairs = {:.2} ns/pair-vox; /{n_terms} terms = {:.2} ns/term-vox; /25 = {:.3} ns/term-vox)",
        esp_grid_ns / n_pairs as f64,
        esp_grid_ns / n_terms as f64,
        esp_grid_ns / (n_terms as f64 * 25.0)
    );
}

#[test]
#[ignore]
fn bench_esp_lo_vs_hi() {
    use crate::gpu::compute::esp::{
        bench_esp_multipole_grid, bench_esp_multipole_points, bench_esp_tier_grid,
        bench_esp_tier_points,
    };

    let Some(dev) = test_device() else {
        eprintln!("SKIP bench_esp_lo_vs_hi: no compatible compute adapter");
        return;
    };
    let (wf, _) = fx_esp_mixed_lo_hi();
    let dm = wf.total_density_lower_tri().unwrap();
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let (wf_lo, _) = fx_esp_multi_center_lo();
    let eval_lo = Arc::new(EspEvaluator::new(&wf_lo, &wf_lo.densities[0].lower_tri));
    assert!(
        eval_lo.tier_offsets[1] - eval_lo.tier_offsets[0] >= 16,
        "Tier 0 benchmark fixture must contain >= 16 Tier-0 pairs"
    );

    let pts_mp = sample_surface_shell_points(&wf.coords_bohr, 16_384);
    let pts_lo = sample_surface_shell_points(&wf.coords_bohr, 4_096);
    let pts_hi = sample_surface_shell_points(&wf.coords_bohr, 512);
    let spec_mp = GridSpec {
        origin: [-4.0, -4.0, -4.0],
        axes: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
        dims: [16, 16, 16],
    };
    let spec_lo = GridSpec {
        origin: [-3.0, -3.0, -3.0],
        axes: [[0.4, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, 0.4]],
        dims: [16, 16, 16],
    };
    let spec_hi = GridSpec {
        origin: [-2.8, -2.8, -2.8],
        axes: [[0.8, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.8]],
        dims: [8, 8, 8],
    };

    // Warm up Multipole and Tier 0..=3 pipelines plus the ESP buffer plan cache.
    let warm_spec = GridSpec { dims: [4, 4, 4], ..spec_hi };
    let _ = bench_esp_multipole_points(&dev, &eval, &pts_hi[..64], ScreeningAccuracy::Standard)
        .expect("warmup mp pts");
    let _ = bench_esp_multipole_grid(&dev, &eval, warm_spec, ScreeningAccuracy::Standard)
        .expect("warmup mp grid");
    for tier in 0..NUM_ESP_TIERS {
        let ev = if tier == 0 { &eval_lo } else { &eval };
        let _ = bench_esp_tier_points(&dev, ev, &pts_hi[..64], tier).expect("warmup tier pts");
        let _ = bench_esp_tier_grid(&dev, ev, warm_spec, tier).expect("warmup tier grid");
    }

    println!(
        "\n=== bench_esp_lo_vs_hi (Multipole + Tier 0..=3, adapter={}) ===",
        dev.adapter_name
    );
    println!(
        "{:<16} {:<7} {:>8} {:>9} {:>8} {:>13} {:>10} {:>12} {:>12}",
        "variant", "mode", "n_items", "n_terms", "pts/vox", "work_items", "disp_ms", "ns/work", "ns/term-pt"
    );

    let s0 = std::time::Instant::now();
    let (nn, t_mp_p) =
        bench_esp_multipole_points(&dev, &eval, &pts_mp, ScreeningAccuracy::Standard)
            .expect("bench mp pts");
    let wall_mp_p = s0
        .elapsed()
        .saturating_sub(t_mp_p.kernel_compile + t_mp_p.upload + t_mp_p.cpu_validation);
    let work_mp_p = nn as f64 * pts_mp.len() as f64;
    println!(
        "{:<16} {:<7} {nn:>8} {:>9} {:>8} {work_mp_p:>13.0} {:>10.2} {:>12.2} {:>12}",
        "Multipole(nd)",
        "points",
        "-",
        pts_mp.len(),
        wall_mp_p.as_secs_f64() * 1e3,
        wall_mp_p.as_nanos() as f64 / work_mp_p.max(1.0),
        "-"
    );

    let s0 = std::time::Instant::now();
    let (nn, t_mp_g) =
        bench_esp_multipole_grid(&dev, &eval, spec_mp, ScreeningAccuracy::Standard)
            .expect("bench mp grid");
    let wall_mp_g = s0
        .elapsed()
        .saturating_sub(t_mp_g.kernel_compile + t_mp_g.upload + t_mp_g.cpu_validation);
    let vox_mp = spec_mp.dims[0] * spec_mp.dims[1] * spec_mp.dims[2];
    let work_mp_g = nn as f64 * vox_mp as f64;
    println!(
        "{:<16} {:<7} {nn:>8} {:>9} {vox_mp:>8} {work_mp_g:>13.0} {:>10.2} {:>12.2} {:>12}",
        "Multipole(nd)",
        "grid",
        "-",
        wall_mp_g.as_secs_f64() * 1e3,
        wall_mp_g.as_nanos() as f64 / work_mp_g.max(1.0),
        "-"
    );

    let tier_labels = ["Tier0 (l<=2)", "Tier1 (3..4)", "Tier2 (5..8)", "Tier3 (9..12)"];
    let mut t0_pt_ns = 0.0_f64;
    let mut t3_pt_ns = 0.0_f64;
    let mut t0_grid_ns = 0.0_f64;
    let mut t3_grid_ns = 0.0_f64;

    for (tier, &label) in tier_labels.iter().enumerate() {
        let ev = if tier == 0 { &eval_lo } else { &eval };
        let pts = if tier == 3 { &pts_hi } else { &pts_lo };
        let s0 = std::time::Instant::now();
        let (np, nt, t) = bench_esp_tier_points(&dev, ev, pts, tier).expect("bench tier pts");
        let wall = s0.elapsed().saturating_sub(t.kernel_compile + t.upload + t.cpu_validation);
        let pp = np as f64 * pts.len() as f64;
        let tp = nt as f64 * pts.len() as f64;
        let disp_ns = wall.as_nanos() as f64;
        let ns_pp = disp_ns / pp.max(1.0);
        let ns_tp = disp_ns / tp.max(1.0);
        println!(
            "{label:<16} {:<7} {np:>8} {nt:>9} {:>8} {pp:>13.0} {:>10.2} {ns_pp:>12.2} {ns_tp:>12.3}",
            "points",
            pts.len(),
            wall.as_secs_f64() * 1e3,
        );
        if tier == 0 {
            t0_pt_ns = ns_pp;
        } else if tier == 3 {
            t3_pt_ns = ns_pp;
        }
    }

    for (tier, &label) in tier_labels.iter().enumerate() {
        let ev = if tier == 0 { &eval_lo } else { &eval };
        let spec = if tier == 3 { spec_hi } else { spec_lo };
        let s0 = std::time::Instant::now();
        let (np, nt, t) = bench_esp_tier_grid(&dev, ev, spec, tier).expect("bench tier grid");
        let wall = s0.elapsed().saturating_sub(t.kernel_compile + t.upload + t.cpu_validation);
        let vox = spec.dims[0] * spec.dims[1] * spec.dims[2];
        let pp = np as f64 * vox as f64;
        let tp = nt as f64 * vox as f64;
        let disp_ns = wall.as_nanos() as f64;
        let ns_pp = disp_ns / pp.max(1.0);
        let ns_tp = disp_ns / tp.max(1.0);
        println!(
            "{label:<16} {:<7} {np:>8} {nt:>9} {vox:>8} {pp:>13.0} {:>10.2} {ns_pp:>12.2} {ns_tp:>12.3}",
            "grid",
            wall.as_secs_f64() * 1e3,
        );
        if tier == 0 {
            t0_grid_ns = ns_pp;
        } else if tier == 3 {
            t3_grid_ns = ns_pp;
        }
    }

    if t0_pt_ns > 0.0 && t0_grid_ns > 0.0 {
        println!(
            "Tier3/Tier0 ratio: points={:.2}x, grid={:.2}x",
            t3_pt_ns / t0_pt_ns,
            t3_grid_ns / t0_grid_ns
        );
    }
}

#[test]
#[ignore]
fn bench_scaling() {
    use std::time::Instant;

    let Some(dev) = test_device() else {
        eprintln!("SKIP bench_scaling: no compatible compute adapter");
        return;
    };
    println!(
        "\n=== bench_scaling (adapter={}; note: software adapters run GPU shaders on CPU) ===",
        dev.adapter_name
    );
    println!("Fixed spacing: 1.0 bohr (pad=2.0 bohr), n_occ=min(N,16), ESP: 32 points (sparse & dense P)");
    println!(
        "{:>6} {:>8} {:>6} {:>7} {:<16} {:>10} {:>10} {:>9}",
        "atoms", "n_shells", "nbf", "voxels", "field", "gpu_ms", "cpu_ms", "cpu/gpu"
    );

    const MAX_DM_BYTES: u64 = 64 << 20;
    const MAX_VOXELS: usize = 250_000;
    let cpu_ctrl = EvalControl::default();
    for n_atoms in [10usize, 30, 100, 300, 500] {
        let nbf_est = n_atoms * 4;
        let dm_bytes = ((nbf_est as u64) * (nbf_est as u64 + 1) / 2) * 8;
        if dm_bytes > MAX_DM_BYTES || dm_bytes > dev.storage_budget() {
            println!("{n_atoms:>6} skipped: DM size {dm_bytes} bytes exceeds limit");
            continue;
        }
        let (wf_sparse, spec, pts) = fx_scaling_lattice(n_atoms, false);
        let n_vox = spec.dims[0] * spec.dims[1] * spec.dims[2];
        if n_vox > MAX_VOXELS {
            println!("{n_atoms:>6} skipped: {n_vox} voxels exceeds cap {MAX_VOXELS}");
            continue;
        }
        let (wf_dense, _, _) = fx_scaling_lattice(n_atoms, true);
        let sparse_dm = &wf_sparse.densities[0].lower_tri;
        let dense_dm = &wf_dense.densities[0].lower_tri;
        let eval_sparse = Arc::new(EspEvaluator::new(&wf_sparse, sparse_dm));
        let eval_dense = Arc::new(EspEvaluator::new(&wf_dense, dense_dm));
        let n_shells = wf_sparse.shells.len();
        let nbf = wf_sparse.nbf;

        // Warm up pipelines once on smallest size.
        if n_atoms == 10 {
            let _ = eval_orbital_on_grid_gpu(&dev, &wf_sparse, 0, spec, "w".into(), None);
            let _ = eval_density_from_orbitals_gpu(&dev, &wf_sparse, false, spec, "w".into(), None);
            let _ = eval_density_matrix_gpu(&dev, &wf_sparse, sparse_dm, FieldKind::Density, spec, "w".into(), None);
            let _ = eval_esp_points_gpu(&dev, &eval_sparse, &pts, None, (0, 1000));
        }

        let report = |field: &str, gpu_ms: f64, cpu_ms: f64| {
            let ratio = if gpu_ms > 0.0 { cpu_ms / gpu_ms } else { 0.0 };
            println!(
                "{n_atoms:>6} {n_shells:>8} {nbf:>6} {n_vox:>7} {field:<16} {gpu_ms:>10.2} {cpu_ms:>10.2} {ratio:>8.2}x"
            );
        };

        // MO
        let t0 = Instant::now();
        let _ = eval_orbital_on_grid_gpu(&dev, &wf_sparse, 0, spec, "mo".into(), None)
            .expect("GPU MO failed");
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let _ = eval_orbital_on_grid(&wf_sparse, 0, spec, "mo".into(), Some(&cpu_ctrl))
            .expect("CPU MO failed");
        let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        report("MO", gpu_ms, cpu_ms);

        // Orbital density
        let t0 = Instant::now();
        let _ = eval_density_from_orbitals_gpu(&dev, &wf_sparse, false, spec, "rho".into(), None)
            .expect("GPU orbital density failed");
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let _ = eval_density_from_orbitals_on_grid(&wf_sparse, false, spec, "rho".into(), Some(&cpu_ctrl))
            .expect("CPU orbital density failed");
        let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        report("OrbDensity", gpu_ms, cpu_ms);

        // Sparse density matrix
        let t0 = Instant::now();
        let _ = eval_density_matrix_gpu(
            &dev,
            &wf_sparse,
            sparse_dm,
            FieldKind::Density,
            spec,
            "dm_s".into(),
            None,
        )
        .expect("GPU sparse DM failed");
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let _ = eval_density_matrix_on_grid(
            &wf_sparse,
            sparse_dm,
            FieldKind::Density,
            spec,
            "dm_s".into(),
            Some(&cpu_ctrl),
        )
        .expect("CPU sparse DM failed");
        let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        report("DM_sparse", gpu_ms, cpu_ms);

        // Dense density matrix
        let t0 = Instant::now();
        let _ = eval_density_matrix_gpu(
            &dev,
            &wf_dense,
            dense_dm,
            FieldKind::Density,
            spec,
            "dm_d".into(),
            None,
        )
        .expect("GPU dense DM failed");
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let _ = eval_density_matrix_on_grid(
            &wf_dense,
            dense_dm,
            FieldKind::Density,
            spec,
            "dm_d".into(),
            Some(&cpu_ctrl),
        )
        .expect("CPU dense DM failed");
        let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        report("DM_dense", gpu_ms, cpu_ms);

        // ESP points (sparse P)
        let t0 = Instant::now();
        let _ = eval_esp_points_gpu(&dev, &eval_sparse, &pts, None, (0, 1000))
            .expect("GPU ESP sparse points failed");
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let _ = eval_sparse.eval_points(&pts, Some(&cpu_ctrl));
        let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        report("ESP_pts_sparse", gpu_ms, cpu_ms);

        // ESP points (dense P)
        let t0 = Instant::now();
        let _ = eval_esp_points_gpu(&dev, &eval_dense, &pts, None, (0, 1000))
            .expect("GPU ESP dense points failed");
        let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let _ = eval_dense.eval_points(&pts, Some(&cpu_ctrl));
        let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        report("ESP_pts_dense", gpu_ms, cpu_ms);

        // 50,000-vertex surface ESP (sparse P) with far-field multipole collapse stats
        if crate::gpu::probe::is_software_adapter_name(&dev.adapter_name, "") && n_atoms > 100 {
            println!(
                "{n_atoms:>6} {n_shells:>8} {nbf:>6} {:>7} {:<16} skipped (software adapter >100 atoms)",
                50_000,
                "ESP_50k_surf"
            );
            continue;
        }
        let surf_pts = sample_surface_shell_points(&wf_sparse.coords_bohr, 50_000);
        let (sorted_surf, _) = crate::chem::esp_multipole::morton_sort_points(&surf_pts);
        let n_active = eval_sparse.multipole.n_active_approx;
        let mut far_node_bricks = 0u64;
        let mut total_node_bricks = 0u64;
        let mut far_pair_bricks = 0u64;
        let mut total_pair_bricks = 0u64;
        for chunk in sorted_surf.chunks(64) {
            let mut blo = [f64::INFINITY; 3];
            let mut bhi = [f64::NEG_INFINITY; 3];
            for &p in chunk {
                for a in 0..3 {
                    blo[a] = blo[a].min(p[a]);
                    bhi[a] = bhi[a].max(p[a]);
                }
            }
            for a in 0..3 {
                blo[a] -= 1e-5;
                bhi[a] += 1e-5;
            }
            for nd in &eval_sparse.multipole.nodes {
                let rf = nd.r_far(ScreeningAccuracy::Standard, n_active, false) as f64;
                let np: u64 = nd
                    .tier_ranges
                    .iter()
                    .map(|&(s, e)| (e - s) as u64)
                    .sum();
                total_node_bricks += 1;
                total_pair_bricks += np;
                if rf.is_finite() {
                    let mut d2 = 0.0;
                    for a in 0..3 {
                        let da = (blo[a] - nd.center[a]).max(nd.center[a] - bhi[a]).max(0.0);
                        d2 += da * da;
                    }
                    if d2.sqrt() >= rf {
                        far_node_bricks += 1;
                        far_pair_bricks += np;
                    }
                }
            }
        }
        let mp_node_pct = 100.0 * far_node_bricks as f64 / total_node_bricks.max(1) as f64;
        let mp_pair_pct = 100.0 * far_pair_bricks as f64 / total_pair_bricks.max(1) as f64;
        let t_build = Instant::now();
        let eval_fresh = Arc::new(
            EspEvaluator::new_with_ctrl(&wf_sparse, sparse_dm, Some(&cpu_ctrl), (0, 150))
                .expect("eval build"),
        );
        let build_ms = t_build.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let _ = eval_esp_points_gpu(&dev, &eval_fresh, &surf_pts, Some(&cpu_ctrl), (150, 1000))
            .expect("GPU ESP 50k surf failed");
        let gpu_50k_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let _ = eval_fresh.eval_points(&surf_pts, Some(&cpu_ctrl));
        let cpu_50k_ms = t0.elapsed().as_secs_f64() * 1e3;
        let ratio = if gpu_50k_ms > 0.0 { cpu_50k_ms / gpu_50k_ms } else { 0.0 };
        println!(
            "{n_atoms:>6} {n_shells:>8} {nbf:>6} {:>7} {:<16} {gpu_50k_ms:>10.2} {cpu_50k_ms:>10.2} {ratio:>8.2}x  [build={build_ms:.1}ms mp_node={mp_node_pct:.1}% mp_pair={mp_pair_pct:.1}%]",
            surf_pts.len(),
            "ESP_50k_surf"
        );
    }
}

#[test]
#[ignore]
fn bench_screening_stats() {
    use crate::gpu::compute::density::eval_density_matrix_gpu_with_stats_opts;

    let Some(dev) = test_device() else {
        eprintln!("SKIP bench_screening_stats: no compatible compute adapter");
        return;
    };
    let (wf, dm, spec) = fx_screening_chain();
    let n_shells = wf.shells.len();
    let total_pairs = n_shells * (n_shells + 1) / 2;
    let slab_cap = 4usize;

    // Warm up DM kernel once.
    let _ = eval_density_matrix_gpu_with_stats_opts(
        &dev,
        &wf,
        &dm,
        FieldKind::Density,
        spec,
        "warmup".into(),
        None,
        false,
        Some(slab_cap),
    )
    .expect("DM stats warmup failed");

    println!(
        "\n=== bench_screening_stats (adapter={}) ===",
        dev.adapter_name
    );
    println!(
        "Fixture: 30-atom helical C chain, n_shells={n_shells}, nbf={}, total_pairs={total_pairs}, grid={}x{}x{}, max_slab_nx={slab_cap}",
        wf.nbf, spec.dims[0], spec.dims[1], spec.dims[2]
    );
    println!(
        "Note: DM slab-candidate and brick counts come directly from GPU per_chunk/stats_buf; MO counts mirror orbital.wgsl's screening predicate."
    );
    println!(
        "{:<6} {:<10} {:<10} {:>6} {:>14} {:>14} {:>12} {:>15} {:>9}",
        "field", "accuracy", "index", "chunks", "avg_slab_cands", "ret_sh/brick", "near_pr/brk", "ret_pairs/brk", "disp_ms"
    );

    for acc in [
        ScreeningAccuracy::Exact,
        ScreeningAccuracy::Standard,
        ScreeningAccuracy::Fast,
    ] {
        for (idx_label, bypass) in [("two-level", false), ("all-shell", true)] {
            let (mo_cands, mo_ret_sh, _mo_bricks) =
                measure_mo_brick_stats(&wf, 0, &spec, acc, bypass);
            let mo_chunks = spec.dims[0].div_ceil(slab_cap);
            println!(
                "{:<6} {:<10} {:<10} {:>6} {:>6.1} ({:>4.1}%) {:>6.1} ({:>4.1}%) {:>12} {:>15} {:>9}",
                "MO*",
                acc.as_str(),
                idx_label,
                mo_chunks,
                mo_cands,
                100.0 * mo_cands / n_shells as f64,
                mo_ret_sh,
                100.0 * mo_ret_sh / n_shells as f64,
                "-",
                "-",
                "-",
            );
        }
    }

    for acc in [
        ScreeningAccuracy::Exact,
        ScreeningAccuracy::Standard,
        ScreeningAccuracy::Fast,
    ] {
        let ctrl = EvalControl {
            screening: acc,
            ..Default::default()
        };
        for (idx_label, bypass) in [("two-level", false), ("all-shell", true)] {
            let (_, st, t) = eval_density_matrix_gpu_with_stats_opts(
                &dev,
                &wf,
                &dm,
                FieldKind::Density,
                spec,
                "dm_stats".into(),
                Some(&ctrl),
                bypass,
                Some(slab_cap),
            )
            .expect("DM stats failed")
            .expect("not cancelled");
            let avg_cands = st.total_chunk_cands as f64 / st.chunk_count.max(1) as f64;
            let bricks = st.bricks.max(1) as f64;
            let ret_sh = st.retained_shells as f64 / bricks;
            let near_pr = st.near_pairs as f64 / bricks;
            let ret_pr = st.retained_pairs as f64 / bricks;
            println!(
                "{:<6} {:<10} {:<10} {:>6} {:>6.1} ({:>4.1}%) {:>6.1} ({:>4.1}%) {:>12.1} {:>6.1} ({:>5.2}%) {:>9.2}",
                "DM",
                acc.as_str(),
                idx_label,
                st.chunk_count,
                avg_cands,
                100.0 * avg_cands / n_shells as f64,
                ret_sh,
                100.0 * ret_sh / n_shells as f64,
                near_pr,
                ret_pr,
                100.0 * ret_pr / total_pairs as f64,
                t.dispatch_and_readback.as_secs_f64() * 1e3,
            );
        }
    }
}

#[test]
#[ignore]
fn bench_esp_matrix() {
    use crate::gpu::compute::esp::{
        eval_esp_grid_gpu_with_timings, eval_esp_points_gpu_with_timings,
    };
    use std::time::Instant;

    let dev = test_device();
    let adapter_label = dev
        .as_ref()
        .map(|d| d.adapter_name.as_str())
        .unwrap_or("none (CPU-only)");
    println!("\n=== bench_esp_matrix (adapter={adapter_label}, screening=Standard) ===");
    println!(
        "{:<24} | {:>9} | {:>15} | {:>14} | {:>9} | {:>9} | {:>9} | {:>14} | {:>16} | {:>10} | {:>13} | {:>8}",
        "case",
        "n_items",
        "near_pair_evals",
        "far_node_evals",
        "cpu_ms",
        "gpu_ms",
        "hybrid_ms",
        "gpu_compile_ms",
        "gpu_preflight_ms",
        "gpu_chunks",
        "gpu_min_chunk",
        "speedup"
    );

    let cpu_ctrl = EvalControl {
        threads: 0,
        screening: ScreeningAccuracy::Standard,
        ..EvalControl::default()
    };

    let cases: Vec<(&str, Wavefunction, GridSpec)> = {
        let (wf_bp, _) = fx_bench_phases();
        let spec_bp = auto_grid_spec(&wf_bp.coords_bohr, GridQuality::Coarse);
        let (wf_mix, _) = fx_esp_mixed_lo_hi();
        let spec_mix = auto_grid_spec(&wf_mix.coords_bohr, GridQuality::Coarse);
        let (wf_lo, _) = fx_esp_multi_center_lo();
        let spec_lo = auto_grid_spec(&wf_lo.coords_bohr, GridQuality::Coarse);
        let (wf_32, spec_32, _) = fx_scaling_lattice(32, false);
        let (wf_128, spec_128, _) = fx_scaling_lattice(128, true);
        let (wf_512, spec_512, _) = fx_scaling_lattice(512, false);
        vec![
            ("bench_phases", wf_bp, spec_bp),
            ("mixed_lo_hi", wf_mix, spec_mix),
            ("multi_center_lo", wf_lo, spec_lo),
            ("lattice_32_sparse", wf_32, spec_32),
            ("lattice_128_dense", wf_128, spec_128),
            ("lattice_512_sparse", wf_512, spec_512),
        ]
    };

    // Report-only check (`hybrid_never_slower_than_best_single`): logs `hybrid_ms` alongside
    // `cpu_ms` and `gpu_ms` without asserting wall-clock speed on software/shared CI runners.
    let print_row = |case_name: String,
                     n_items: usize,
                     near_evals: u64,
                     far_evals: u64,
                     cpu_ms: f64,
                     gpu_opt: Option<(f64, f64, &crate::gpu::compute::stream::ComputeTimings)>| {
        if let Some((gpu_ms, hybrid_ms, t)) = gpu_opt {
            let speedup = if gpu_ms > 0.0 { cpu_ms / gpu_ms } else { 0.0 };
            println!(
                "{:<24} | {:>9} | {:>15} | {:>14} | {:>9.2} | {:>9.2} | {:>9.2} | {:>14.2} | {:>16.2} | {:>10} | {:>13} | {:>7.2}x",
                case_name,
                n_items,
                near_evals,
                far_evals,
                cpu_ms,
                gpu_ms,
                hybrid_ms,
                t.kernel_compile.as_secs_f64() * 1e3,
                t.preflight.as_secs_f64() * 1e3,
                t.chunk_count,
                t.min_chunk_units,
                speedup,
            );
        } else {
            println!(
                "{:<24} | {:>9} | {:>15} | {:>14} | {:>9.2} | {:>9} | {:>9} | {:>14} | {:>16} | {:>10} | {:>13} | {:>8}",
                case_name,
                n_items,
                near_evals,
                far_evals,
                cpu_ms,
                "n/a",
                "n/a",
                "n/a",
                "n/a",
                "n/a",
                "n/a",
                "n/a",
            );
        }
    };

    for (name, wf, spec) in &cases {
        let dm = wf
            .total_density_lower_tri()
            .expect("fixture requires total density");
        let eval = Arc::new(EspEvaluator::new(wf, &dm));
        let pts = sample_surface_shell_points(&wf.coords_bohr, 20_000);

        let (pt_near, pt_far) = eval.count_brick_work(&pts, ScreeningAccuracy::Standard);
        let t_cpu = Instant::now();
        let _ = eval
            .eval_points(&pts, Some(&cpu_ctrl))
            .expect("CPU ESP points failed");
        let pt_cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;
        let run_gpu = dev.as_ref().filter(|d| {
            !(crate::gpu::probe::is_software_adapter_name(&d.adapter_name, "")
                && wf.atoms.len() > 64)
        });
        let pt_gpu = run_gpu.map(|d| {
            let t0 = Instant::now();
            let (_, timings) =
                eval_esp_points_gpu_with_timings(d, &eval, &pts, Some(&cpu_ctrl), (0, 1000))
                    .expect("GPU ESP points failed")
                    .expect("not cancelled");
            let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
            let th = Instant::now();
            let _ = crate::app::hybrid_esp::eval_esp_points_hybrid(
                Some(d),
                &eval,
                &pts,
                &cpu_ctrl,
                (0, 1000),
            )
            .expect("Hybrid ESP points failed");
            let hybrid_ms = th.elapsed().as_secs_f64() * 1e3;
            (gpu_ms, hybrid_ms, timings)
        });
        print_row(
            format!("{name}_pts"),
            pts.len(),
            pt_near,
            pt_far,
            pt_cpu_ms,
            pt_gpu.as_ref().map(|(gms, hms, t)| (*gms, *hms, t)),
        );

        let n_vox = spec.dims[0] * spec.dims[1] * spec.dims[2];
        let (gr_near, gr_far) = eval.count_grid_brick_work(*spec, ScreeningAccuracy::Standard);
        let t_cpu = Instant::now();
        let _ = eval
            .eval_on_grid(*spec, "esp".into(), Some(&cpu_ctrl))
            .expect("CPU ESP grid failed");
        let gr_cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;
        let gr_gpu = run_gpu.map(|d| {
            let t0 = Instant::now();
            let (_, timings) = eval_esp_grid_gpu_with_timings(
                d,
                &eval,
                *spec,
                "esp".into(),
                Some(&cpu_ctrl),
                (0, 1000),
            )
            .expect("GPU ESP grid failed")
            .expect("not cancelled");
            let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;
            let th = Instant::now();
            let _ = crate::app::hybrid_esp::eval_esp_grid_hybrid(
                Some(d),
                &eval,
                *spec,
                "esp".into(),
                &cpu_ctrl,
                (0, 1000),
            )
            .expect("Hybrid ESP grid failed");
            let hybrid_ms = th.elapsed().as_secs_f64() * 1e3;
            (gpu_ms, hybrid_ms, timings)
        });
        print_row(
            format!("{name}_grid"),
            n_vox,
            gr_near,
            gr_far,
            gr_cpu_ms,
            gr_gpu.as_ref().map(|(gms, hms, t)| (*gms, *hms, t)),
        );
    }
}

/// Pure Tiers 0-1 fixture (`s`, `p`, `d` -> `l_sum in 0..=4`) including sparse same-center `d`
/// pairs with `term_count < hermite_len(l_sum)` and odd-`l` (`p x d`, `l_sum = 3`) cross-pairs.
fn make_wf_df() -> (Wavefunction, Vec<[f64; 3]>) {
    let c_a = [-0.6, 0.15, -0.1];
    let c_b = [0.7, -0.2, 0.25];
    let shells = vec![
        Shell::new(c_a, 0, true, ShellConvention::Fchk, vec![2.4, 0.55], &[0.65, 0.35], true, true),
        Shell::new(c_a, 1, true, ShellConvention::Fchk, vec![1.35], &[1.0], true, true),
        Shell::new(c_a, 2, true, ShellConvention::Fchk, vec![0.95, 0.32], &[0.7, 0.3], true, true),
        Shell::new(c_b, 1, true, ShellConvention::Fchk, vec![1.15], &[1.0], true, true),
        Shell::new(c_b, 2, true, ShellConvention::Fchk, vec![0.85], &[1.0], true, true),
    ];
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    // Sparse single-component occupation so same-center d-d pairs have term_count < hermite_len(4).
    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for i in (0..nbf).step_by(2) {
        let row = i * (i + 1) / 2;
        tri[row + i] = 0.42;
        if i >= 2 {
            tri[row + (i - 2)] = -0.11;
        }
    }
    let wf = Wavefunction {
        atoms: vec![make_atom("C", c_a), make_atom("O", c_b)],
        coords_bohr: vec![c_a, c_b],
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
    };
    (wf, sample_points_04_to_6(320))
}

#[test]
fn esp_dense_tier01_matches_sparse_cpu() {
    use crate::chem::esp::hermite_len;
    use crate::gpu::compute::kernels::{KernelId, kernel_source};

    let t0_src = kernel_source(KernelId::EspTier0Points);
    let t1_src = kernel_source(KernelId::EspTier1Points);
    assert!(
        t0_src.contains("fn eval_pair_dense") && t0_src.contains("wts: array<f32>"),
        "Tier 0 points kernel must splice dense generated evaluator"
    );
    assert!(
        t1_src.contains("fn eval_pair_dense")
            && t1_src.contains("wts: array<f32>")
            && !t1_src.contains("var r_buf"),
        "Tier 1 points kernel must splice dense generated evaluator without r_buf"
    );

    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_dense_tier01_matches_sparse_cpu: no GPU");
        return;
    };

    for (label, (wf, pts)) in [("mixed_lo_hi", fx_esp_mixed_lo_hi()), ("d_tier01", make_wf_df())] {
        let dm = wf.total_density_lower_tri().expect("density");
        let eval = Arc::new(EspEvaluator::new(&wf, &dm));
        if label == "d_tier01" {
            assert!(
                eval.pairs.iter().any(|p| p.l_sum == 3),
                "d_tier01 must exercise odd l_sum=3"
            );
            assert!(
                eval.pairs
                    .iter()
                    .any(|p| p.l_sum == 4 && (p.term_count as usize) < hermite_len(4)),
                "d_tier01 must exercise zero-padded dense weights where term_count < hermite_len(4)"
            );
        }

        let plan = dev.esp_plan(&eval).expect("esp_plan");
        for spec in &plan.partitions {
            if spec.tier <= 1 {
                let dense_elems: usize = spec
                    .pair_range
                    .clone()
                    .map(|pi| hermite_len(eval.pairs[pi].l_sum))
                    .sum();
                let expected_bytes = ((dense_elems * std::mem::size_of::<f32>()) as u64).max(16);
                assert_eq!(
                    spec.term_bytes, expected_bytes,
                    "{label} tier {} partition must account dense f32 weights",
                    spec.tier
                );
            }
        }

        let gpu1 = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
            .unwrap_or_else(|e| panic!("{label} GPU ESP run 1 failed: {e}"))
            .expect("not cancelled");
        let gpu2 = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
            .unwrap_or_else(|e| panic!("{label} GPU ESP run 2 failed: {e}"))
            .expect("not cancelled");
        assert_eq!(gpu1.len(), gpu2.len());
        for (i, (&a, &b)) in gpu1.iter().zip(&gpu2).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label} point {i} non-deterministic across runs"
            );
        }

        let cpu = eval.eval_points(&pts, None).expect("CPU ESP");
        let skip = near_nucleus_point_mask(&pts, &eval.nuc_coords);
        assert_within(ProbeKind::Esp, &gpu1, &cpu, &skip, &format!("dense_tier01/{label}"));
    }
}

fn make_wf_h() -> Wavefunction {
    fx_pair(5, 6, true, 1.45, 0.95).0
}

fn make_wf_i() -> Wavefunction {
    fx_pair(6, 6, true, 0.85, 0.65).0
}

#[test]
fn esp_rys_tier23_matches_cpu() {
    use crate::gpu::compute::kernels::{KernelId, kernel_source};

    for kid in [
        KernelId::EspTier2Points,
        KernelId::EspTier2Grid,
        KernelId::EspTier3Points,
        KernelId::EspTier3Grid,
    ] {
        let src = kernel_source(kid);
        for banned in ["r_buf", "f_buf", "seeds", "pow_scale"] {
            assert!(
                !src.contains(banned),
                "{kid:?} must not contain legacy private-array symbol `{banned}`"
            );
        }
        assert!(
            src.contains("rys_tab") && src.contains("eval_pair_rys_l"),
            "{kid:?} must bind `rys_tab` and generated `eval_pair_rys_l*`"
        );
    }

    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_rys_tier23_matches_cpu: no GPU");
        return;
    };

    for (label, wf) in [("make_wf_h", make_wf_h()), ("make_wf_i", make_wf_i())] {
        let dm = wf.total_density_lower_tri().expect("density");
        let eval = Arc::new(EspEvaluator::new(&wf, &dm));
        let pts = sample_surface_shell_points(&wf.coords_bohr, 512);
        let skip_pts = near_nucleus_point_mask(&pts, &eval.nuc_coords);

        let spec = GridSpec {
            origin: [-3.5, -3.5, -3.5],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dims: [8, 8, 8],
        };
        let skip_grid = near_nucleus_mask(&spec, &eval.nuc_coords);

        for acc in [ScreeningAccuracy::Exact, ScreeningAccuracy::Standard] {
            let ctrl = EvalControl {
                screening: acc,
                ..Default::default()
            };
            let cpu_pts = eval
                .eval_points_in_range(&pts, Some(&ctrl), (0, 1000))
                .expect("cpu pts");
            let gpu_pts = eval_esp_points_gpu(&dev, &eval, &pts, Some(&ctrl), (0, 1000))
                .expect("gpu pts")
                .expect("not cancelled");
            assert_within(
                ProbeKind::Esp,
                &gpu_pts,
                &cpu_pts,
                &skip_pts,
                &format!("rys_pts/{label}/{acc:?}"),
            );

            let cpu_grid = eval
                .eval_on_grid_in_range(spec, "esp".into(), Some(&ctrl), (0, 1000))
                .expect("cpu grid");
            let gpu_grid = eval_esp_grid_gpu(&dev, &eval, spec, "esp".into(), Some(&ctrl), (0, 1000))
                .expect("gpu grid")
                .expect("not cancelled");
            assert_within(
                ProbeKind::Esp,
                &gpu_grid.data,
                &cpu_grid.data,
                &skip_grid,
                &format!("rys_grid/{label}/{acc:?}"),
            );
        }
    }
}

#[test]
fn esp_partial_tail_threads_participate_in_barriers() {
    use crate::gpu::compute::kernels::{KernelId, kernel_source};

    let t0_src = kernel_source(KernelId::EspTier0Points);
    assert!(
        t0_src.contains("workgroupBarrier") && t0_src.contains("wg_near"),
        "ESP kernels must use workgroup-shared near-node list and barriers"
    );

    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_partial_tail_threads_participate_in_barriers: no GPU");
        return;
    };
    let (wf, _) = fx_esp_mixed_lo_hi();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let pts = sample_surface_shell_points(&wf.coords_bohr, 64 * 50 + 1);
    assert_eq!(pts.len(), 3201);

    let gpu = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
        .expect("partial-tail GPU ESP failed")
        .expect("not cancelled");
    assert!(!dev.has_failed(), "partial-tail barriers must not trigger GPU validation error");
    let cpu = eval.eval_points(&pts, None).expect("CPU ESP");
    let skip = near_nucleus_point_mask(&pts, &eval.nuc_coords);
    assert_within(ProbeKind::Esp, &gpu, &cpu, &skip, "esp_partial_tail_barriers");
}

#[test]
fn esp_near_list_overflow_rounds_cover_all_nodes() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_near_list_overflow_rounds_cover_all_nodes: no GPU");
        return;
    };
    let (wf, _, _) = fx_scaling_lattice(512, false);
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    assert!(
        eval.multipole.nodes.len() > 512,
        "expected > NEAR_CAP (512) multipole nodes, got {}",
        eval.multipole.nodes.len()
    );

    let pts = sample_surface_shell_points(&wf.coords_bohr, 4_096);
    let ctrl = EvalControl {
        screening: ScreeningAccuracy::Exact,
        ..Default::default()
    };

    let gpu = eval_esp_points_gpu(&dev, &eval, &pts, Some(&ctrl), (0, 1000))
        .expect("512-atom Exact GPU ESP failed")
        .expect("not cancelled");
    let cpu = eval
        .eval_points(&pts, Some(&ctrl))
        .expect("512-atom Exact CPU ESP failed");
    let skip = near_nucleus_point_mask(&pts, &eval.nuc_coords);
    assert_within(ProbeKind::Esp, &gpu, &cpu, &skip, "esp_near_list_overflow_exact");

    // Also saturate 100% of every 512-node window (`wg_near` full on multiple rounds) via force_direct.
    let sub_pts = &pts[..129];
    let gpu_direct = crate::gpu::compute::esp::eval_esp_points_gpu_force_direct(
        &dev,
        &eval,
        sub_pts,
        Some(&ctrl),
        (0, 1000),
    )
    .expect("512-atom force_direct GPU ESP failed")
    .expect("not cancelled");
    let cpu_exact: Vec<f32> = sub_pts
        .iter()
        .map(|&p| eval.eval_point_exact(p) as f32)
        .collect();
    let sub_skip = near_nucleus_point_mask(sub_pts, &eval.nuc_coords);
    assert_within(
        ProbeKind::Esp,
        &gpu_direct,
        &cpu_exact,
        &sub_skip,
        "esp_near_list_overflow_force_direct",
    );
}

#[test]
fn esp_gpu_output_bitwise_deterministic() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_gpu_output_bitwise_deterministic: no GPU");
        return;
    };
    let (wf, _) = fx_esp_mixed_lo_hi();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let pts = sample_surface_shell_points(&wf.coords_bohr, 2_049);

    let r1 = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
        .expect("run 1")
        .expect("not cancelled");
    let r2 = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
        .expect("run 2")
        .expect("not cancelled");
    let r3 = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
        .expect("run 3")
        .expect("not cancelled");
    for i in 0..pts.len() {
        assert_eq!(r1[i].to_bits(), r2[i].to_bits(), "point {i} run 1 vs 2 mismatch");
        assert_eq!(r1[i].to_bits(), r3[i].to_bits(), "point {i} run 1 vs 3 mismatch");
    }

    let spec = GridSpec {
        origin: [-2.5, -2.5, -2.5],
        axes: [[0.35, 0.0, 0.0], [0.0, 0.35, 0.0], [0.0, 0.0, 0.35]],
        dims: [15, 13, 11],
    };
    let g1 = eval_esp_grid_gpu(&dev, &eval, spec, "esp".into(), None, (0, 1000))
        .expect("grid 1")
        .expect("not cancelled");
    let g2 = eval_esp_grid_gpu(&dev, &eval, spec, "esp".into(), None, (0, 1000))
        .expect("grid 2")
        .expect("not cancelled");
    let g3 = eval_esp_grid_gpu(&dev, &eval, spec, "esp".into(), None, (0, 1000))
        .expect("grid 3")
        .expect("not cancelled");
    for i in 0..g1.data.len() {
        assert_eq!(g1.data[i].to_bits(), g2.data[i].to_bits(), "grid {i} run 1 vs 2 mismatch");
        assert_eq!(g1.data[i].to_bits(), g3.data[i].to_bits(), "grid {i} run 1 vs 3 mismatch");
    }
}

#[test]
fn esp_tier3_runs_with_64_wide_workgroups() {
    use crate::gpu::compute::kernels::KernelId;

    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_tier3_runs_with_64_wide_workgroups: no GPU");
        return;
    };
    let k_pts = dev
        .kernels
        .get_checked(&dev, KernelId::EspTier3Points)
        .expect("compile EspTier3Points");
    let k_grd = dev
        .kernels
        .get_checked(&dev, KernelId::EspTier3Grid)
        .expect("compile EspTier3Grid");
    assert_eq!(k_pts.wg_size, [64, 1, 1], "Tier-3 points must use 64x1x1 workgroups");
    assert_eq!(k_grd.wg_size, [4, 4, 4], "Tier-3 grid must use 4x4x4 workgroups");

    let wf = make_wf_i();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let pts = sample_points_04_to_6(129);
    let gpu_pts = eval_esp_points_gpu(&dev, &eval, &pts, None, (0, 1000))
        .expect("Tier-3 points GPU ESP")
        .expect("not cancelled");
    let cpu_pts = eval.eval_points(&pts, None).expect("Tier-3 points CPU ESP");
    let skip_pts = near_nucleus_point_mask(&pts, &eval.nuc_coords);
    assert_within(ProbeKind::Esp, &gpu_pts, &cpu_pts, &skip_pts, "tier3_64_points");

    let spec = GridSpec {
        origin: [-2.4, -2.4, -2.4],
        axes: [[0.6, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.6]],
        dims: [9, 9, 9],
    };
    let gpu_grid = eval_esp_grid_gpu(&dev, &eval, spec, "esp".into(), None, (0, 1000))
        .expect("Tier-3 grid GPU ESP")
        .expect("not cancelled");
    let cpu_grid = eval
        .eval_on_grid(spec, "esp".into(), None)
        .expect("Tier-3 grid CPU ESP");
    let skip_grid = near_nucleus_mask(&spec, &eval.nuc_coords);
    assert_within(
        ProbeKind::Esp,
        &gpu_grid.data,
        &cpu_grid.data,
        &skip_grid,
        "tier3_64_grid",
    );
}

#[test]
fn r_far_never_exceeds_t_cut_radius_and_reduces_bench_work() {
    let (wf_bp, _) = fx_bench_phases();
    let (wf_mx, _) = fx_esp_mixed_lo_hi();
    for (name, wf) in [("bench_phases", wf_bp), ("mixed_lo_hi", wf_mx)] {
        let dm = wf.total_density_lower_tri().expect("density");
        let eval = EspEvaluator::new(&wf, &dm);
        let n_act = eval.multipole.n_active_approx;
        for acc in [
            ScreeningAccuracy::Exact,
            ScreeningAccuracy::Standard,
            ScreeningAccuracy::Fast,
        ] {
            for (i, nd) in eval.multipole.nodes.iter().enumerate() {
                let r_new = nd.r_far(acc, n_act, false);
                let r_old = nd.r_far_legacy(acc, n_act, false);
                if r_old.is_finite() {
                    assert!(
                        r_new <= r_old + 1e-5,
                        "{name} node {i} {acc:?}: r_new={r_new} > r_old={r_old}"
                    );
                } else {
                    assert!(!r_new.is_finite());
                }
            }
        }
        if name == "bench_phases" {
            let pts = sample_surface_shell_points(&wf.coords_bohr, 20_000);
            let (near_new, _) = eval.count_brick_work(&pts, ScreeningAccuracy::Standard);
            let r_old: Vec<f32> = eval
                .multipole
                .nodes
                .iter()
                .map(|nd| nd.r_far_legacy(ScreeningAccuracy::Standard, n_act, false))
                .collect();
            let r_new: Vec<f32> = eval
                .multipole
                .nodes
                .iter()
                .map(|nd| nd.r_far(ScreeningAccuracy::Standard, n_act, false))
                .collect();
            let (sorted, _) = crate::chem::esp_multipole::morton_sort_points(&pts);
            let mut near_old = 0u64;
            let mut scr_old = 0u64;
            let mut scr_new = 0u64;
            for brick in sorted.chunks(64) {
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                for p in brick {
                    for a in 0..3 {
                        lo[a] = lo[a].min((p[a] as f32) as f64);
                        hi[a] = hi[a].max((p[a] as f32) as f64);
                    }
                }
                for a in 0..3 {
                    lo[a] -= 1e-5;
                    hi[a] += 1e-5;
                }
                for (nid, node) in eval.multipole.nodes.iter().enumerate() {
                    let rf_o = r_old[nid] as f64;
                    let rf_n = r_new[nid] as f64;
                    let d_min = crate::chem::screening::aabb_min_distance(node.center, lo, hi);
                    let np: u64 = node
                        .tier_ranges
                        .iter()
                        .map(|&(s, e)| e.saturating_sub(s) as u64)
                        .sum();
                    let work = (brick.len() as u64) * np;
                    if !(rf_o.is_finite() && d_min >= rf_o) {
                        near_old += work;
                        if rf_o.is_finite() {
                            scr_old += work;
                        }
                    }
                    if rf_n.is_finite() && d_min < rf_n {
                        scr_new += work;
                    }
                }
            }
            assert!(near_new < near_old);
            // Also check compact 4x4x4 grid bricks across [-8, 8]^3 around fx_bench_phases().
            let gspec = GridSpec {
                origin: [-8.0, -8.0, -6.0],
                axes: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
                dims: [33, 33, 25],
            };
            let mut g_scr_old = 0u64;
            let mut g_scr_new = 0u64;
            for bx in (0..gspec.dims[0]).step_by(4) {
                for by in (0..gspec.dims[1]).step_by(4) {
                    for bz in (0..gspec.dims[2]).step_by(4) {
                        let x1 = (bx + 4).min(gspec.dims[0]);
                        let y1 = (by + 4).min(gspec.dims[1]);
                        let z1 = (bz + 4).min(gspec.dims[2]);
                        let m = ((x1 - bx) * (y1 - by) * (z1 - bz)) as u64;
                        let lo = [
                            gspec.origin[0] + bx as f64 * 0.5 - 1e-5,
                            gspec.origin[1] + by as f64 * 0.5 - 1e-5,
                            gspec.origin[2] + bz as f64 * 0.5 - 1e-5,
                        ];
                        let hi = [
                            gspec.origin[0] + (x1 - 1) as f64 * 0.5 + 1e-5,
                            gspec.origin[1] + (y1 - 1) as f64 * 0.5 + 1e-5,
                            gspec.origin[2] + (z1 - 1) as f64 * 0.5 + 1e-5,
                        ];
                        for (nid, node) in eval.multipole.nodes.iter().enumerate() {
                            let rf_o = r_old[nid] as f64;
                            let rf_n = r_new[nid] as f64;
                            if !rf_o.is_finite() {
                                continue;
                            }
                            let d_min =
                                crate::chem::screening::aabb_min_distance(node.center, lo, hi);
                            let np: u64 = node
                                .tier_ranges
                                .iter()
                                .map(|&(s, e)| e.saturating_sub(s) as u64)
                                .sum();
                            if d_min < rf_o {
                                g_scr_old += m * np;
                            }
                            if d_min < rf_n {
                                g_scr_new += m * np;
                            }
                        }
                    }
                }
            }
            let g_scr_ratio = g_scr_old as f64 / (g_scr_new.max(1) as f64);
            assert!(
                g_scr_ratio >= 1.5 || (scr_old as f64 / (scr_new.max(1) as f64)) >= 1.5,
                "fx_bench_phases screenable near_pair_evals ratio grid={g_scr_ratio:.3}x pts={:.3}x < 1.5x",
                scr_old as f64 / (scr_new.max(1) as f64)
            );
        }
    }
}

#[test]
fn screened_cpu_matches_exact_with_new_cutoffs() {
    let fixtures: Vec<(&str, Wavefunction)> = vec![
        ("bench_phases", fx_bench_phases().0),
        ("mixed_lo_hi", fx_esp_mixed_lo_hi().0),
        ("multi_center_lo", fx_esp_multi_center_lo().0),
        ("lattice_32_sparse", fx_scaling_lattice(32, false).0),
        ("lattice_128_dense", fx_scaling_lattice(128, true).0),
        ("lattice_512_sparse", fx_scaling_lattice(512, false).0),
    ];
    for (name, wf) in &fixtures {
        let dm = wf.total_density_lower_tri().expect("density");
        let eval = EspEvaluator::new(wf, &dm);
        let n_pts = if wf.atoms.len() >= 512 {
            128
        } else if wf.atoms.len() >= 128 {
            256
        } else {
            2_000
        };
        let pts = sample_surface_shell_points(&wf.coords_bohr, n_pts);
        let skip = near_nucleus_point_mask(&pts, &eval.nuc_coords);
        let exact_ctrl = EvalControl {
            exact: true,
            ..Default::default()
        };
        let exact = eval
            .eval_points(&pts, Some(&exact_ctrl))
            .expect("exact CPU ESP");
        for acc in [ScreeningAccuracy::Standard, ScreeningAccuracy::Fast] {
            let ctrl = EvalControl {
                screening: acc,
                ..Default::default()
            };
            let got = eval
                .eval_points(&pts, Some(&ctrl))
                .expect("screened CPU ESP");
            for (i, ((&g, &e), &sk)) in got.iter().zip(&exact).zip(&skip).enumerate() {
                if sk {
                    continue;
                }
                let diff = (g as f64 - e as f64).abs();
                let limit = 0.5 * (2e-4 + 1e-3 * (e as f64).abs());
                assert!(
                    diff <= limit,
                    "{name} {acc:?} pt[{i}]: diff={diff:.3e} > 0.5*tol={limit:.3e} (got={g}, exact={e})"
                );
            }
        }
    }
}

#[test]
fn geometric_bands_reduce_near_work() {
    let build_legacy = |wf: &Wavefunction, dm: &[f64]| -> EspEvaluator {
        let base = EspEvaluator::new(wf, dm);
        let (h, pairs, ti, tw) = crate::chem::esp_multipole::build_multipole_hierarchy_legacy_3band(
            &base.nuc_coords,
            &base.nuc_charges,
            base.pairs,
            &base.term_index,
            &base.term_weight,
        );
        let n_lo = h.tier_offsets[3];
        EspEvaluator {
            nuc_coords: base.nuc_coords,
            nuc_charges: base.nuc_charges,
            pairs,
            n_lo,
            term_index: ti,
            term_weight: tw,
            tier_offsets: h.tier_offsets,
            multipole: h,
            tree_cache: std::sync::Mutex::new(None),
            #[cfg(test)]
            test_near_pair_evals: std::sync::atomic::AtomicU64::new(0),
            #[cfg(test)]
            test_far_node_evals: std::sync::atomic::AtomicU64::new(0),
        }
    };

    // 1. fx_scaling_lattice(128, true) on 20,000 surface points.
    let (wf_lat, _, _) = fx_scaling_lattice(128, true);
    let dm_lat = wf_lat.total_density_lower_tri().expect("density");
    let eval_lat_new = EspEvaluator::new(&wf_lat, &dm_lat);
    let eval_lat_old = build_legacy(&wf_lat, &dm_lat);
    let pts_lat = sample_surface_shell_points(&wf_lat.coords_bohr, 20_000);
    let (near_lat_new, _) = eval_lat_new.count_brick_work(&pts_lat, ScreeningAccuracy::Standard);
    let (near_lat_old, _) = eval_lat_old.count_brick_work(&pts_lat, ScreeningAccuracy::Standard);
    let lat_ratio = near_lat_old as f64 / (near_lat_new.max(1) as f64);
    eprintln!(
        "geometric_bands lattice_128_dense: old={near_lat_old}, new={near_lat_new}, ratio={lat_ratio:.3}x"
    );
    assert!(
        near_lat_new < near_lat_old,
        "expected geometric bands to reduce near_pair_evals on fx_scaling_lattice(128, true), got {lat_ratio:.3}x"
    );

    // Multi-zeta 27-atom lattice (`alpha` spanning `[0.25, 24.0]` across 5 geometric bands)
    // isolates pure 16-band vs 3-band gain (`>= 1.25x`).
    let mut mz_atoms = Vec::new();
    let mut mz_coords = Vec::new();
    let mut mz_charges = Vec::new();
    let mut mz_shells = Vec::new();
    for ix in 0..4 {
        for iy in 0..4 {
            for iz in 0..4 {
                let p = [ix as f64 * 3.2, iy as f64 * 3.2, iz as f64 * 3.2];
                mz_atoms.push(make_atom("C", p));
                mz_coords.push(p);
                mz_charges.push(6.0);
                mz_shells.push(Shell::new(
                    p,
                    0,
                    true,
                    ShellConvention::Fchk,
                    vec![18.0, 2.4, 0.65, 0.16],
                    &[0.25, 0.25, 0.25, 0.25],
                    true,
                    true,
                ));
                mz_shells.push(Shell::new(
                    p,
                    1,
                    true,
                    ShellConvention::Fchk,
                    vec![2.2, 0.62, 0.16],
                    &[0.35, 0.35, 0.30],
                    true,
                    true,
                ));
            }
        }
    }
    let mz_nbf: usize = mz_shells.iter().map(Shell::nbf).sum();
    let mut mz_tri = vec![0.0_f64; mz_nbf * (mz_nbf + 1) / 2];
    for i in 0..mz_nbf {
        mz_tri[i * (i + 1) / 2 + i] = 0.5;
    }
    let mz_wf = Wavefunction {
        atoms: mz_atoms,
        coords_bohr: mz_coords.clone(),
        nuclear_charges: mz_charges,
        shells: mz_shells,
        nbf: mz_nbf,
        n_alpha: 6,
        n_beta: 6,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: mz_tri,
        }],
    };
    let eval_mz_new = EspEvaluator::new(&mz_wf, &mz_wf.densities[0].lower_tri);
    let eval_mz_old = build_legacy(&mz_wf, &mz_wf.densities[0].lower_tri);
    let mz_spec = GridSpec {
        origin: [-4.5, -4.5, -4.5],
        axes: [[0.6, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.6]],
        dims: [32, 32, 32],
    };
    let (near_mz_new, _) =
        eval_mz_new.count_grid_brick_work(mz_spec, ScreeningAccuracy::Standard);
    let (near_mz_old, _) =
        eval_mz_old.count_grid_brick_work(mz_spec, ScreeningAccuracy::Standard);
    let mz_ratio = near_mz_old as f64 / (near_mz_new.max(1) as f64);
    eprintln!("geometric_bands multi_zeta_grid: old={near_mz_old}, new={near_mz_new}, ratio={mz_ratio:.3}x");
    assert!(
        mz_ratio >= 1.25,
        "expected >= 1.25x pure geometric-band reduction on multi-zeta molecular grid, got {mz_ratio:.3}x"
    );

    // 2. fx_esp_mixed_lo_hi() on a [-5, 5]^3 grid spanning the [1.9, 4.0] bohr band-split zone.
    let (wf_mix, _) = fx_esp_mixed_lo_hi();
    let dm_mix = wf_mix.total_density_lower_tri().expect("density");
    let eval_mix_new = EspEvaluator::new(&wf_mix, &dm_mix);
    let eval_mix_old = build_legacy(&wf_mix, &dm_mix);
    let mix_spec = GridSpec {
        origin: [-4.5, -4.5, -4.5],
        axes: [[0.3, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.3]],
        dims: [31, 31, 31],
    };
    let (near_mix_new, _) =
        eval_mix_new.count_grid_brick_work(mix_spec, ScreeningAccuracy::Standard);
    let (near_mix_old, _) =
        eval_mix_old.count_grid_brick_work(mix_spec, ScreeningAccuracy::Standard);
    let mix_ratio = near_mix_old as f64 / (near_mix_new.max(1) as f64);
    eprintln!(
        "geometric_bands mixed_lo_hi: old={near_mix_old}, new={near_mix_new}, ratio={mix_ratio:.3}x"
    );
    assert!(
        (near_mix_new as f64) <= (near_mix_old as f64) * 1.05,
        "geometric bands must not regress narrow-span 3-atom fx_esp_mixed_lo_hi beyond 5% (old={near_mix_old}, new={near_mix_new})"
    );
}

#[test]
fn diffuse_cells_reduce_near_work_on_large_systems() {
    let build_task2 = |wf: &Wavefunction, dm: &[f64]| -> EspEvaluator {
        let base = EspEvaluator::new(wf, dm);
        let (h_t2, pairs_t2, ti_t2, tw_t2) =
            crate::chem::esp_multipole::build_multipole_hierarchy_no_diffuse_cells(
                &base.nuc_coords,
                &base.nuc_charges,
                base.pairs,
                &base.term_index,
                &base.term_weight,
            );
        let n_lo_t2 = h_t2.tier_offsets[3];
        EspEvaluator {
            nuc_coords: base.nuc_coords,
            nuc_charges: base.nuc_charges,
            pairs: pairs_t2,
            n_lo: n_lo_t2,
            term_index: ti_t2,
            term_weight: tw_t2,
            tier_offsets: h_t2.tier_offsets,
            multipole: h_t2,
            tree_cache: std::sync::Mutex::new(None),
            #[cfg(test)]
            test_near_pair_evals: std::sync::atomic::AtomicU64::new(0),
            #[cfg(test)]
            test_far_node_evals: std::sync::atomic::AtomicU64::new(0),
        }
    };

    // 1. Non-diffuse fx_scaling_lattice(128, true) (gamma >= 0.60): must not regress.
    let (wf_nd, _, _) = fx_scaling_lattice(128, true);
    let dm_nd = wf_nd.total_density_lower_tri().expect("density");
    let pts_nd = sample_surface_shell_points(&wf_nd.coords_bohr, 20_000);
    let (near_nd_new, _) =
        EspEvaluator::new(&wf_nd, &dm_nd).count_brick_work(&pts_nd, ScreeningAccuracy::Standard);
    let (near_nd_t2, _) =
        build_task2(&wf_nd, &dm_nd).count_brick_work(&pts_nd, ScreeningAccuracy::Standard);
    assert!(near_nd_new <= near_nd_t2);

    // 2. Diffuse-augmented 128-atom system (`2 x 4 x 16` ribbon, spacing 4.2 bohr, diffuse s
    // `alpha = 0.065 -> gamma = 0.13 < 0.15`): spatial diffuse bucketing drops near work >= 2x vs Task 2.
    let mut atoms = Vec::with_capacity(128);
    let mut coords = Vec::with_capacity(128);
    let mut charges = Vec::with_capacity(128);
    let mut shells = Vec::with_capacity(128 * 2);
    for idx in 0..128usize {
        let ix = idx % 2;
        let iy = (idx / 2) % 4;
        let iz = idx / 8;
        let p = [ix as f64 * 4.2, iy as f64 * 4.2, iz as f64 * 4.2];
        atoms.push(make_atom("C", p));
        coords.push(p);
        charges.push(6.0);
        shells.push(Shell::new(p, 0, true, ShellConvention::Fchk, vec![2.4, 0.55], &[0.6, 0.4], true, true));
        shells.push(Shell::new(p, 0, true, ShellConvention::Fchk, vec![0.065], &[1.0], true, true));
    }
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
    for a in 0..128usize {
        for b in 0..=a {
            let da = coords[a];
            let db = coords[b];
            let r2 = (da[0] - db[0]).powi(2) + (da[1] - db[1]).powi(2) + (da[2] - db[2]).powi(2);
            if r2 <= 36.0 {
                for la in 0..2 {
                    for lb in 0..2 {
                        let mu = 2 * a + la;
                        let nu = 2 * b + lb;
                        if mu >= nu {
                            let v = if mu == nu { 1.0 } else { 0.18 * (-0.12 * r2).exp() };
                            tri[mu * (mu + 1) / 2 + nu] = v;
                        }
                    }
                }
            }
        }
    }
    let wf_diff = Wavefunction {
        atoms,
        coords_bohr: coords.clone(),
        nuclear_charges: charges,
        shells,
        nbf,
        n_alpha: 8,
        n_beta: 8,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: tri,
        }],
    };
    let dm_diff = &wf_diff.densities[0].lower_tri;
    let eval_new = EspEvaluator::new(&wf_diff, dm_diff);
    let eval_t2 = build_task2(&wf_diff, dm_diff);
    let pts = sample_surface_shell_points(&coords, 20_000);
    let (near_new, _) = eval_new.count_brick_work(&pts, ScreeningAccuracy::Standard);
    let (near_t2, _) = eval_t2.count_brick_work(&pts, ScreeningAccuracy::Standard);
    let ratio = near_t2 as f64 / (near_new.max(1) as f64);
    eprintln!(
        "diffuse_cells aug_128_ribbon: task2={near_t2}, task3={near_new}, ratio={ratio:.3}x"
    );
    assert!(
        ratio >= 2.0,
        "expected >= 2.0x near_pair_evals reduction on 128-atom diffuse system vs Task 2, got {ratio:.3}x"
    );
}

#[test]
fn brick_pack_reduces_mean_brick_diagonal() {
    let (wf, _) = fx_bench_phases();
    let pts = sample_surface_shell_points(&wf.coords_bohr, 20_000);

    let brick_mean_diag = |slice: &[[f64; 3]]| -> f64 {
        if slice.is_empty() {
            return f64::INFINITY;
        }
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for brick in slice.chunks(64) {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for p in brick {
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
            sum += ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2))
                .sqrt();
            cnt += 1;
        }
        sum / (cnt as f64)
    };

    let (plain_pts, _) = crate::chem::esp_multipole::morton_sort_points(&pts);
    let (packed_pts, orig) = crate::chem::esp_multipole::brick_pack_points(&pts);
    assert_eq!(packed_pts.len(), orig.len());
    assert!(
        packed_pts.len() >= pts.len() && packed_pts.len().is_multiple_of(64),
        "expected padded length >= {} and multiple of 64, got {}",
        pts.len(),
        packed_pts.len()
    );
    let pad_frac = (packed_pts.len() - pts.len()) as f64 / (pts.len() as f64);
    assert!(
        pad_frac <= crate::chem::esp_multipole::MAX_BRICK_PADDING_FRACTION + 1e-12,
        "pad_frac {pad_frac:.4} exceeded MAX_BRICK_PADDING_FRACTION"
    );

    let plain_diag = brick_mean_diag(&plain_pts);
    let packed_diag = brick_mean_diag(&packed_pts);
    let ratio = packed_diag / plain_diag;
    eprintln!(
        "brick_pack fx_bench_phases(20k): plain_diag={plain_diag:.4}, packed_diag={packed_diag:.4}, ratio={ratio:.4}, pad_frac={pad_frac:.4}"
    );
    assert!(
        packed_diag <= 0.85 * plain_diag,
        "expected packed mean brick diagonal <= 0.85 * plain ({:.4}), got {:.4} (ratio {:.4})",
        0.85 * plain_diag,
        packed_diag,
        ratio
    );
}

#[test]
fn brick_pack_cpu_and_gpu_esp_parity() {
    let Some(dev) = test_device() else {
        eprintln!("SKIP brick_pack_cpu_and_gpu_esp_parity: no GPU");
        return;
    };
    let (wf, _) = fx_bench_phases();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));

    let mut shell_pts = sample_surface_shell_points(&wf.coords_bohr, 4_097);
    // Append an extreme outlier to exercise outlier sub-run Morton refinement + padded un-permute end-to-end.
    shell_pts.push([1.0e4, -1.0e4, 1.0e4]);
    let tiny_pts = sample_surface_shell_points(&wf.coords_bohr, 5);

    let exact_ctrl = EvalControl {
        exact: true,
        ..Default::default()
    };

    for (case_name, pts) in [("shell_4098_outlier", &shell_pts[..]), ("tiny_5", &tiny_pts[..])] {
        let (packed, _) = crate::chem::esp_multipole::brick_pack_points(pts);
        assert!(
            packed.len() >= pts.len(),
            "{case_name}: brick_pack_points did not pack input points"
        );
        let exact = eval
            .eval_points_in_range(pts, Some(&exact_ctrl), (0, 1000))
            .expect("exact CPU ESP");

        for acc in [ScreeningAccuracy::Standard, ScreeningAccuracy::Fast] {
            let ctrl = EvalControl {
                screening: acc,
                ..Default::default()
            };
            let cpu_screened = eval
                .eval_points_in_range(pts, Some(&ctrl), (0, 1000))
                .expect("screened CPU ESP");
            let gpu_vals = eval_esp_points_gpu(
                &dev,
                &eval,
                pts,
                Some(&ctrl),
                (0, 1000),
            )
            .expect("GPU ESP result")
            .expect("GPU ESP not cancelled");

            assert_eq!(cpu_screened.len(), pts.len());
            assert_eq!(gpu_vals.len(), pts.len());
            for i in 0..pts.len() {
                let ex = exact[i] as f64;
                let cv = cpu_screened[i] as f64;
                let gv = gpu_vals[i] as f64;
                assert!(
                    within_tolerance(ProbeKind::Esp, cv, ex),
                    "{case_name} {acc:?} CPU mismatch at {i}: cpu={cv:.6e}, exact={ex:.6e}"
                );
                assert!(
                    within_tolerance(ProbeKind::Esp, gv, ex),
                    "{case_name} {acc:?} GPU mismatch at {i}: gpu={gv:.6e}, exact={ex:.6e}"
                );
            }
        }
    }
}

#[test]
fn tree_acceptance_implies_all_leaves_far() {
    let (wf, _, _) = fx_scaling_lattice(512, false);
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = EspEvaluator::new(&wf, &dm);
    let nodes = &eval.multipole.nodes;
    let n_active = eval.multipole.n_active_approx;

    for acc in [ScreeningAccuracy::Standard, ScreeningAccuracy::Fast] {
        let r_fars: Vec<f32> = nodes
            .iter()
            .map(|nd| nd.r_far(acc, n_active, false))
            .collect();
        let tree = crate::chem::esp_tree::build_cluster_tree(nodes, acc, n_active);
        assert!(
            tree.clusters.len() > 16,
            "expected multi-level tree on 512-atom lattice, got {} clusters",
            tree.clusters.len()
        );

        let mut seed = 0x517C_C1B7_2722_0A95_u64;
        let next_u01 = |s: &mut u64| -> f64 {
            *s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (*s >> 11) as f64 / ((1u64 << 53) as f64)
        };

        let mut total_accepted_clusters = 0usize;
        for b_idx in 0..400 {
            let cx = -10.0 + 55.0 * next_u01(&mut seed);
            let cy = -10.0 + 55.0 * next_u01(&mut seed);
            let cz = -10.0 + 55.0 * next_u01(&mut seed);
            let hx = 0.2 + 2.0 * next_u01(&mut seed);
            let hy = 0.2 + 2.0 * next_u01(&mut seed);
            let hz = 0.2 + 2.0 * next_u01(&mut seed);
            let lo = [cx - hx, cy - hy, cz - hz];
            let hi = [cx + hx, cy + hy, cz + hz];

            let mut seen_far = vec![0u32; nodes.len()];
            let mut seen_near = vec![0u32; nodes.len()];
            crate::chem::esp_tree::for_each_far_and_near(
                &tree,
                lo,
                hi,
                |cl| {
                    total_accepted_clusters += 1;
                    let start = cl.first_leaf as usize;
                    let end = start + cl.leaf_count as usize;
                    for &nid_u32 in &tree.leaf_nodes[start..end] {
                        let nid = nid_u32 as usize;
                        seen_far[nid] += 1;
                        let d_leaf =
                            crate::chem::screening::aabb_min_distance(nodes[nid].center, lo, hi);
                        let rf_leaf = r_fars[nid] as f64;
                        assert!(
                            rf_leaf.is_finite() && d_leaf >= rf_leaf,
                            "brick {b_idx} ({acc:?}): accepted cluster (r_far={}) contains near leaf {nid} (d_leaf={d_leaf:.6} < rf_leaf={rf_leaf:.6})",
                            cl.r_far
                        );
                    }
                },
                |nid_u32| {
                    seen_near[nid_u32 as usize] += 1;
                },
            );

            for nid in 0..nodes.len() {
                let cnt = seen_far[nid] + seen_near[nid];
                assert_eq!(
                    cnt, 1,
                    "brick {b_idx} ({acc:?}): node {nid} visited {cnt} times (must be exact partition of unity)"
                );
            }
        }
        assert!(
            total_accepted_clusters > 0,
            "expected accepted clusters across 400 randomized bricks ({acc:?})"
        );
    }
}

#[test]
fn tree_degenerate_small_molecule_equals_flat() {
    // Single-atom multi-shell fixture with <= 4 far-capable multipole nodes.
    let c0 = [0.25, -0.4, 0.15];
    let shells = vec![
        Shell::new(c0, 0, true, ShellConvention::Fchk, vec![8.5, 1.8], &[0.6, 0.4], true, true),
        Shell::new(c0, 1, true, ShellConvention::Fchk, vec![0.75], &[1.0], true, true),
    ];
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mut tri = vec![0.0f64; nbf * (nbf + 1) / 2];
    for i in 0..nbf {
        tri[i * (i + 1) / 2 + i] = 0.9;
    }
    tri[1] = 0.12;
    let wf = Wavefunction {
        atoms: vec![make_atom("C", c0)],
        coords_bohr: vec![c0],
        nuclear_charges: vec![6.0],
        shells,
        nbf,
        n_alpha: 2,
        n_beta: 2,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: Vec::new(),
    };
    let eval = Arc::new(EspEvaluator::new(&wf, &tri));
    let tree = crate::chem::esp_tree::build_cluster_tree(
        &eval.multipole.nodes,
        ScreeningAccuracy::Standard,
        eval.multipole.n_active_approx,
    );
    assert_eq!(
        tree.clusters.len(),
        1,
        "expected degenerate 1-cluster tree for <= 4 far-capable nodes, got {}",
        tree.clusters.len()
    );
    assert!(tree.clusters[0].is_leaf);

    let pts = sample_surface_shell_points(&wf.coords_bohr, 512);
    let ctrl = EvalControl {
        screening: ScreeningAccuracy::Standard,
        ..Default::default()
    };
    let cpu_tree = eval
        .eval_points_in_range(&pts, Some(&ctrl), (0, 1000))
        .expect("cpu tree");
    let cpu_flat = eval
        .eval_points_flat_for_test(&pts, ScreeningAccuracy::Standard);
    for (i, (&vt, &vf)) in cpu_tree.iter().zip(cpu_flat.iter()).enumerate() {
        let diff = (vt as f64 - vf as f64).abs();
        assert!(
            diff <= 1e-12,
            "CPU degenerate tree != flat at {i}: tree={vt}, flat={vf}, diff={diff:.3e}"
        );
    }

    if let Some(dev) = test_device() {
        let gpu_tree = eval_esp_points_gpu(&dev, &eval, &pts, Some(&ctrl), (0, 1000))
            .expect("gpu tree")
            .expect("not cancelled");
        let gpu_flat = crate::gpu::compute::esp::eval_esp_points_gpu_flat_for_test(
            &dev,
            &eval,
            &pts,
            Some(&ctrl),
        )
        .expect("gpu flat")
        .expect("not cancelled");
        assert_eq!(gpu_tree.len(), gpu_flat.len());
        for (i, (&gt, &gf)) in gpu_tree.iter().zip(gpu_flat.iter()).enumerate() {
            assert_eq!(
                gt.to_bits(),
                gf.to_bits(),
                "GPU degenerate tree must be bitwise equal to flat at {i}: tree={gt} ({:#010x}), flat={gf} ({:#010x})",
                gt.to_bits(),
                gf.to_bits()
            );
        }
    }
}

#[test]
fn tree_reduces_far_evaluations_large_system() {
    let (wf, _, _) = fx_scaling_lattice(512, false);
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = EspEvaluator::new(&wf, &dm);
    let pts = sample_surface_shell_points(&wf.coords_bohr, 20_000);

    let (_, tree_far) = eval.count_brick_work(&pts, ScreeningAccuracy::Standard);
    let (_, flat_far) = eval.count_brick_work_flat_for_test(&pts, ScreeningAccuracy::Standard);
    let ratio = flat_far as f64 / (tree_far.max(1) as f64);
    eprintln!(
        "esp_tree 512-atom surface(20k): flat_far={flat_far}, tree_far={tree_far}, ratio={ratio:.2}x"
    );
    assert!(
        tree_far > 0 && ratio >= 3.0,
        "expected >= 3.0x fewer far evaluations on 512-atom lattice, got flat={flat_far}, tree={tree_far} ({ratio:.2}x)"
    );
}

#[test]
fn tree_cpu_and_gpu_parity_roadmap_fixtures() {
    let dev_opt = test_device();

    // Include a multi-atom heavy-nuclear-charge cluster (Z = 54) to verify Review Focus #3
    // (near-field nuclear charges for rejected leaves added exactly once).
    let mut h_atoms = Vec::new();
    let mut h_coords = Vec::new();
    let mut h_charges = Vec::new();
    let mut h_shells = Vec::new();
    for k in 0..8 {
        let p = [(k % 2) as f64 * 4.0, ((k / 2) % 2) as f64 * 4.0, (k / 4) as f64 * 4.5];
        h_atoms.push(make_atom("Xe", p));
        h_coords.push(p);
        h_charges.push(54.0);
        h_shells.push(Shell::new(p, 0, true, ShellConvention::Fchk, vec![40.0, 6.0, 0.8], &[0.5, 0.3, 0.2], true, true));
        h_shells.push(Shell::new(p, 1, true, ShellConvention::Fchk, vec![2.4, 0.5], &[0.6, 0.4], true, true));
    }
    let h_nbf: usize = h_shells.iter().map(Shell::nbf).sum();
    let mut h_dm = vec![0.0f64; h_nbf * (h_nbf + 1) / 2];
    for i in 0..h_nbf {
        h_dm[i * (i + 1) / 2 + i] = 1.5;
    }
    let wf_heavy = Wavefunction {
        atoms: h_atoms,
        coords_bohr: h_coords,
        nuclear_charges: h_charges,
        shells: h_shells,
        nbf: h_nbf,
        n_alpha: 16,
        n_beta: 16,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: vec![DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: h_dm,
        }],
    };

    let (wf_bp, _) = fx_bench_phases();
    let (wf_mx, _) = fx_esp_mixed_lo_hi();
    let (wf_mc, _) = fx_esp_multi_center_lo();
    let (wf_32, spec_32, _) = fx_scaling_lattice(32, false);
    let spec_bp = auto_grid_spec(&wf_bp.coords_bohr, GridQuality::Coarse);
    let spec_mx = auto_grid_spec(&wf_mx.coords_bohr, GridQuality::Coarse);
    let spec_mc = auto_grid_spec(&wf_mc.coords_bohr, GridQuality::Coarse);
    let spec_hv = GridSpec {
        origin: [-2.0, -2.0, -2.0],
        axes: [[1.1, 0.0, 0.0], [0.0, 1.1, 0.0], [0.0, 0.0, 1.1]],
        dims: [8, 8, 9],
    };

    for (name, wf, gspec) in [
        ("bench_phases", wf_bp, spec_bp),
        ("mixed_lo_hi", wf_mx, spec_mx),
        ("multi_center_lo", wf_mc, spec_mc),
        ("lattice_32", wf_32, spec_32),
        ("heavy_xe8", wf_heavy, spec_hv),
    ] {
        let dm = wf.total_density_lower_tri().expect("density");
        let eval = Arc::new(EspEvaluator::new(&wf, &dm));
        let pts = sample_surface_shell_points(&wf.coords_bohr, 1024);
        let exact_pts: Vec<f64> = pts.iter().map(|&p| eval.eval_point_exact(p)).collect();

        // Compact sub-grid for quick full-voxel parity against eval_point_exact
        let sub_spec = GridSpec {
            origin: gspec.origin,
            axes: [
                [gspec.axes[0][0] * 2.0, 0.0, 0.0],
                [0.0, gspec.axes[1][1] * 2.0, 0.0],
                [0.0, 0.0, gspec.axes[2][2] * 2.0],
            ],
            dims: [
                gspec.dims[0].div_ceil(2).min(12),
                gspec.dims[1].div_ceil(2).min(12),
                gspec.dims[2].div_ceil(2).min(12),
            ],
        };
        let skip_grid = near_nucleus_mask(&sub_spec, &eval.nuc_coords);

        for acc in [ScreeningAccuracy::Standard, ScreeningAccuracy::Fast] {
            let ctrl = EvalControl {
                screening: acc,
                ..Default::default()
            };
            let cpu_pts = eval
                .eval_points_in_range(&pts, Some(&ctrl), (0, 1000))
                .expect("cpu pts");
            for (i, (&cv, &ex)) in cpu_pts.iter().zip(exact_pts.iter()).enumerate() {
                assert!(
                    within_tolerance(ProbeKind::Esp, cv as f64, ex),
                    "{name} {acc:?} CPU point {i}: cpu={cv:.6e}, exact={ex:.6e}"
                );
            }

            let cpu_grid = eval
                .eval_on_grid_in_range(sub_spec, "esp".into(), Some(&ctrl), (0, 1000))
                .expect("cpu grid");
            for ix in 0..sub_spec.dims[0] {
                for iy in 0..sub_spec.dims[1] {
                    for iz in 0..sub_spec.dims[2] {
                        let flat_i = (ix * sub_spec.dims[1] + iy) * sub_spec.dims[2] + iz;
                        if skip_grid[flat_i] {
                            continue;
                        }
                        let pt = voxel_bohr(&sub_spec, ix, iy, iz);
                        let ex = eval.eval_point_exact(pt);
                        let cv = cpu_grid.data[flat_i] as f64;
                        assert!(
                            within_tolerance(ProbeKind::Esp, cv, ex),
                            "{name} {acc:?} CPU voxel ({ix},{iy},{iz}): cpu={cv:.6e}, exact={ex:.6e}"
                        );
                    }
                }
            }

            let run_gpu = dev_opt.as_ref().filter(|d| {
                !(crate::gpu::probe::is_software_adapter_name(&d.adapter_name, "")
                    && wf.atoms.len() > 64)
            });
            if let Some(dev) = run_gpu {
                let gpu_pts = eval_esp_points_gpu(dev, &eval, &pts, Some(&ctrl), (0, 1000))
                    .expect("gpu pts")
                    .expect("not cancelled");
                for (i, (&gv, &ex)) in gpu_pts.iter().zip(exact_pts.iter()).enumerate() {
                    assert!(
                        within_tolerance(ProbeKind::Esp, gv as f64, ex),
                        "{name} {acc:?} GPU point {i}: gpu={gv:.6e}, exact={ex:.6e}"
                    );
                }

                let gpu_grid =
                    eval_esp_grid_gpu(dev, &eval, sub_spec, "esp".into(), Some(&ctrl), (0, 1000))
                        .expect("gpu grid")
                        .expect("not cancelled");
                for (flat_i, &gv) in gpu_grid.data.iter().enumerate() {
                    if skip_grid[flat_i] {
                        continue;
                    }
                    let iz = flat_i % sub_spec.dims[2];
                    let iy = (flat_i / sub_spec.dims[2]) % sub_spec.dims[1];
                    let ix = flat_i / (sub_spec.dims[1] * sub_spec.dims[2]);
                    let ex = eval.eval_point_exact(voxel_bohr(&sub_spec, ix, iy, iz));
                    assert!(
                        within_tolerance(ProbeKind::Esp, gv as f64, ex),
                        "{name} {acc:?} GPU voxel {flat_i}: gpu={gv:.6e}, exact={ex:.6e}"
                    );
                }
            }
        }
    }
}


#[test]
fn gpu_workgroup_memory_within_limit() {
    use crate::gpu::compute::kernels::{KernelId, kernel_source};

    fn wgsl_type_bytes(
        types: &naga::UniqueArena<naga::Type>,
        ty: naga::Handle<naga::Type>,
    ) -> usize {
        match &types[ty].inner {
            naga::TypeInner::Scalar(s) => s.width as usize,
            naga::TypeInner::Atomic(s) => s.width as usize,
            naga::TypeInner::Vector { size, scalar } => {
                let n = match size {
                    naga::VectorSize::Bi => 2,
                    naga::VectorSize::Tri => 4, // WGSL align(vec3<T>) = 16 -> 4 * width stride
                    naga::VectorSize::Quad => 4,
                };
                n * (scalar.width as usize)
            }
            naga::TypeInner::Matrix {
                columns,
                rows,
                scalar,
            } => {
                let c = match columns {
                    naga::VectorSize::Bi => 2,
                    naga::VectorSize::Tri => 3,
                    naga::VectorSize::Quad => 4,
                };
                let r = match rows {
                    naga::VectorSize::Bi => 2,
                    naga::VectorSize::Tri => 4,
                    naga::VectorSize::Quad => 4,
                };
                c * r * (scalar.width as usize)
            }
            naga::TypeInner::Array { base, size, stride } => match size {
                naga::ArraySize::Constant(nz) => {
                    let elem = (*stride as usize).max(wgsl_type_bytes(types, *base));
                    (nz.get() as usize) * elem
                }
                _ => panic!("unexpected dynamic var<workgroup> array"),
            },
            naga::TypeInner::Struct { span, .. } => *span as usize,
            other => panic!("unexpected var<workgroup> type: {other:?}"),
        }
    }

    for id in KernelId::ALL {
        let src = kernel_source(id);
        let declared_wg_lines = src
            .lines()
            .filter(|l| l.trim_start().starts_with("var<workgroup>"))
            .count();
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| {
            panic!(
                "kernel {id:?} failed Naga WGSL parse:\n{}",
                e.emit_to_string(&src)
            )
        });
        let mut total_bytes = 0usize;
        let mut naga_wg_vars = 0usize;
        let mut has_wg_local = false;
        let mut has_wg_t = false;
        for (_, gv) in module.global_variables.iter() {
            if gv.space == naga::AddressSpace::WorkGroup {
                naga_wg_vars += 1;
                let sz = wgsl_type_bytes(&module.types, gv.ty);
                total_bytes += sz;
                if gv.name.as_deref() == Some("wg_local") {
                    assert_eq!(sz, 84 * 4, "{id:?}: wg_local must be 84 * 4 bytes");
                    has_wg_local = true;
                }
                if matches!(gv.name.as_deref(), Some("wg_t") | Some("wg_t0")) {
                    assert_eq!(sz, 455 * 4, "{id:?}: M2L tensor buffer must be 455 * 4 bytes");
                    has_wg_t = true;
                }
            }
        }
        assert_eq!(
            naga_wg_vars, declared_wg_lines,
            "{id:?}: Naga workgroup var count {naga_wg_vars} != textual count {declared_wg_lines}"
        );
        assert!(
            total_bytes <= 16_384,
            "{id:?}: workgroup memory {total_bytes} bytes exceeds 16384-byte WebGPU limit"
        );
        if matches!(id, KernelId::EspMultipolePoints | KernelId::EspMultipoleGrid) {
            assert!(
                has_wg_local && has_wg_t,
                "{id:?}: multipole kernel must declare cooperative M2L workgroup arrays (wg_local[84] & wg_t0[455])"
            );
        }
    }
}

#[test]
fn local_expansion_cpu_and_gpu_parity_and_far_speedup() {
    use std::time::Instant;

    let dev_opt = test_device();
    let (wf_bp, _) = fx_bench_phases();
    let (wf_mx, _) = fx_esp_mixed_lo_hi();
    let (wf_mc, _) = fx_esp_multi_center_lo();
    let (wf_32, spec_32, _) = fx_scaling_lattice(32, false);
    let (wf_128, spec_128, _) = fx_scaling_lattice(128, false);
    let spec_bp = auto_grid_spec(&wf_bp.coords_bohr, GridQuality::Coarse);
    let spec_mx = auto_grid_spec(&wf_mx.coords_bohr, GridQuality::Coarse);
    let spec_mc = auto_grid_spec(&wf_mc.coords_bohr, GridQuality::Coarse);

    let mut saw_m2l = false;
    for (name, wf, gspec) in [
        ("bench_phases", wf_bp, spec_bp),
        ("mixed_lo_hi", wf_mx, spec_mx),
        ("multi_center_lo", wf_mc, spec_mc),
        ("lattice_32", wf_32, spec_32),
        ("lattice_128", wf_128, spec_128),
    ] {
        let dm = wf.total_density_lower_tri().expect("density");
        let eval = Arc::new(EspEvaluator::new(&wf, &dm));
        let pts = sample_surface_shell_points(&wf.coords_bohr, 1024);
        let exact_pts: Vec<f64> = pts.iter().map(|&p| eval.eval_point_exact(p)).collect();

        let sub_spec = GridSpec {
            origin: gspec.origin,
            axes: [
                [gspec.axes[0][0] * 3.0, 0.0, 0.0],
                [0.0, gspec.axes[1][1] * 3.0, 0.0],
                [0.0, 0.0, gspec.axes[2][2] * 3.0],
            ],
            dims: [
                gspec.dims[0].div_ceil(3).min(8),
                gspec.dims[1].div_ceil(3).min(8),
                gspec.dims[2].div_ceil(3).min(8),
            ],
        };
        let skip_grid = near_nucleus_mask(&sub_spec, &eval.nuc_coords);

        for acc in [ScreeningAccuracy::Standard, ScreeningAccuracy::Fast] {
            let m2l_cnt = eval.count_brick_m2l_evals(&pts, acc);
            if name == "lattice_128" {
                assert!(
                    m2l_cnt > 0,
                    "expected M2L local expansions on lattice_128 ({acc:?}), got 0"
                );
                saw_m2l = true;
            }
            let ctrl = EvalControl {
                screening: acc,
                ..Default::default()
            };
            let cpu_pts = eval
                .eval_points_in_range(&pts, Some(&ctrl), (0, 1000))
                .expect("cpu pts");
            for (i, (&cv, &ex)) in cpu_pts.iter().zip(exact_pts.iter()).enumerate() {
                assert!(
                    within_tolerance(ProbeKind::Esp, cv as f64, ex),
                    "{name} {acc:?} CPU point {i}: cpu={cv:.6e}, exact={ex:.6e}"
                );
            }

            let cpu_grid = eval
                .eval_on_grid_in_range(sub_spec, "esp".into(), Some(&ctrl), (0, 1000))
                .expect("cpu grid");
            for (flat_i, &cv_f32) in cpu_grid.data.iter().enumerate() {
                if skip_grid[flat_i] {
                    continue;
                }
                let iz = flat_i % sub_spec.dims[2];
                let iy = (flat_i / sub_spec.dims[2]) % sub_spec.dims[1];
                let ix = flat_i / (sub_spec.dims[1] * sub_spec.dims[2]);
                let ex = eval.eval_point_exact(voxel_bohr(&sub_spec, ix, iy, iz));
                assert!(
                    within_tolerance(ProbeKind::Esp, cv_f32 as f64, ex),
                    "{name} {acc:?} CPU voxel {flat_i}: cpu={cv_f32:.6e}, exact={ex:.6e}"
                );
            }

            let run_gpu = dev_opt.as_ref().filter(|d| {
                !(crate::gpu::probe::is_software_adapter_name(&d.adapter_name, "")
                    && wf.atoms.len() > 64)
            });
            if let Some(dev) = run_gpu {
                let gpu_pts = eval_esp_points_gpu(dev, &eval, &pts, Some(&ctrl), (0, 1000))
                    .expect("gpu pts")
                    .expect("not cancelled");
                for (i, (&gv, &ex)) in gpu_pts.iter().zip(exact_pts.iter()).enumerate() {
                    assert!(
                        within_tolerance(ProbeKind::Esp, gv as f64, ex),
                        "{name} {acc:?} GPU point {i}: gpu={gv:.6e}, exact={ex:.6e}"
                    );
                }

                let gpu_grid =
                    eval_esp_grid_gpu(dev, &eval, sub_spec, "esp".into(), Some(&ctrl), (0, 1000))
                        .expect("gpu grid")
                        .expect("not cancelled");
                for (flat_i, &gv) in gpu_grid.data.iter().enumerate() {
                    if skip_grid[flat_i] {
                        continue;
                    }
                    let iz = flat_i % sub_spec.dims[2];
                    let iy = (flat_i / sub_spec.dims[2]) % sub_spec.dims[1];
                    let ix = flat_i / (sub_spec.dims[1] * sub_spec.dims[2]);
                    let ex = eval.eval_point_exact(voxel_bohr(&sub_spec, ix, iy, iz));
                    assert!(
                        within_tolerance(ProbeKind::Esp, gv as f64, ex),
                        "{name} {acc:?} GPU voxel {flat_i}: gpu={gv:.6e}, exact={ex:.6e}"
                    );
                }
            }
        }
    }
    assert!(saw_m2l, "must exercise M2L local expansions");

    // Verify far-field multipole evaluation time drops >= 2x on the 512-atom lattice vs Task 1.
    let (wf_512, _, _) = fx_scaling_lattice(512, false);
    let dm_512 = wf_512.total_density_lower_tri().expect("512 density");
    let eval_512 = EspEvaluator::new(&wf_512, &dm_512);
    let pts_512 = sample_surface_shell_points(&wf_512.coords_bohr, 4_096);
    let m2l_512 = eval_512.count_brick_m2l_evals(&pts_512, ScreeningAccuracy::Standard);
    assert!(
        m2l_512 > 0,
        "expected M2L accumulations on 512-atom lattice, got 0"
    );
    let _ = eval_512.cluster_tree(ScreeningAccuracy::Standard);
    let t_no_m2l = Instant::now();
    let v_no_m2l =
        eval_512.eval_far_field_points_for_bench(&pts_512, ScreeningAccuracy::Standard, false);
    let ms_no_m2l = t_no_m2l.elapsed().as_secs_f64() * 1e3;

    let t_m2l = Instant::now();
    let v_m2l =
        eval_512.eval_far_field_points_for_bench(&pts_512, ScreeningAccuracy::Standard, true);
    let ms_m2l = t_m2l.elapsed().as_secs_f64() * 1e3;

    assert_eq!(v_no_m2l.len(), pts_512.len());
    assert_eq!(v_m2l.len(), pts_512.len());
    for (i, (&a, &b)) in v_no_m2l.iter().zip(v_m2l.iter()).enumerate() {
        assert!(
            within_tolerance(ProbeKind::Esp, b as f64, a as f64),
            "512-atom far-field M2L point {i} diverged: m2l={b:.6e}, direct_tree={a:.6e}"
        );
    }
    let ratio = ms_no_m2l / ms_m2l.max(1e-6);
    assert!(
        ratio >= 2.0,
        "expected >= 2.0x lower far-field time on 512-atom lattice vs Task 1, got {ratio:.2}x \
         (task1={ms_no_m2l:.2} ms, task2={ms_m2l:.2} ms, m2l_evals={m2l_512})"
    );
}

#[test]
fn precompile_populates_kernel_cache() {
    use crate::gpu::compute::esp::eval_esp_points_gpu_with_timings;
    use std::time::Duration;

    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(dev) = ComputeDevice::open_headless_isolated(allow_sw) else {
        eprintln!("SKIP precompile_populates_kernel_cache: no GPU");
        return;
    };
    assert_eq!(dev.kernels.len(), 0, "fresh isolated device starts with 0 kernels");

    dev.precompile_esp_kernels(false)
        .join()
        .expect("precompile thread panicked");
    assert!(
        dev.kernels.len() >= 5,
        "expected >= 5 precompiled ESP point kernels, got {}",
        dev.kernels.len()
    );

    let (wf, pts) = fx_esp_mixed_lo_hi();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let (_, timings) = eval_esp_points_gpu_with_timings(&dev, &eval, &pts, None, (0, 1000))
        .expect("GPU ESP points after precompile")
        .expect("not cancelled");
    assert!(
        timings.kernel_compile < Duration::from_millis(5),
        "expected timings.kernel_compile < 5 ms after precompile, got {:?}",
        timings.kernel_compile
    );
}

#[test]
fn hybrid_gpu_failure_cpu_completes() {
    use crate::app::hybrid_esp::{eval_esp_grid_hybrid, eval_esp_points_hybrid};
    use std::sync::atomic::{AtomicBool, Ordering};

    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let (wf, _) = fx_esp_mixed_lo_hi();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let pts = sample_points_04_to_6(16_384);
    let ctrl = EvalControl {
        threads: 2,
        ..EvalControl::default()
    };
    let cpu_pts = eval
        .eval_points_in_range(&pts, Some(&ctrl), (0, 1000))
        .expect("cpu reference points");

    // 1. Points: the feeder-only hook leaves preflight intact and destroys the device
    // after it submits a claimed range.
    if let Ok(raw_dev) = ComputeDevice::open_headless_isolated(allow_sw) {
        raw_dev
            .precompile_esp_kernels(false)
            .join()
            .expect("precompile point kernels");
        let _ = raw_dev.boys_table_buffer();
        let _ = raw_dev.rys_table_buffer();
        // Cap storage budget to 4 bricks (256 points * 16 B = 4096 B) so GPU processes multiple chunks.
        let dev = raw_dev.with_budget_override(256 * 16);
        let fired = Arc::new(AtomicBool::new(false));
        let fired_cb = Arc::clone(&fired);
        *dev.hybrid_after_first_chunk.lock().unwrap() = Some(Box::new(move |device| {
            fired_cb.store(true, Ordering::Release);
            device.destroy();
        }));
        let out_pts = eval_esp_points_hybrid(Some(&dev), &eval, &pts, &ctrl, (0, 1000))
            .expect("hybrid points must succeed on CPU when GPU fails mid-run");
        assert!(
            fired.load(Ordering::Acquire),
            "feeder hook must fire during hybrid point GPU dispatch"
        );
        assert!(dev.has_failed(), "destroyed GPU device must report failed");
        assert_eq!(out_pts.len(), cpu_pts.len());
        let skip_none = vec![false; cpu_pts.len()];
        assert_within(
            ProbeKind::Esp,
            &out_pts,
            &cpu_pts,
            &skip_none,
            "hybrid_gpu_failure/points",
        );
    } else {
        eprintln!("SKIP hybrid_gpu_failure_cpu_completes (points): no GPU");
        return;
    }

    // 2. Grid: exercise the same recovery path for claimed x-slabs.
    if let Ok(raw_dev) = ComputeDevice::open_headless_isolated(allow_sw) {
        raw_dev
            .precompile_esp_kernels(true)
            .join()
            .expect("precompile grid kernels");
        let spec = GridSpec {
            origin: [-4.0, -4.0, -4.0],
            axes: [[0.125, 0.0, 0.0], [0.0, 0.35, 0.0], [0.0, 0.0, 0.35]],
            dims: [64, 24, 24],
        };
        let grid_ctrl = EvalControl {
            threads: 2,
            ..EvalControl::default()
        };
        let cpu_grid = eval
            .eval_on_grid_in_range(spec, "ESP".into(), Some(&grid_ctrl), (0, 1000))
            .expect("cpu reference grid");
        // Cap storage budget to 4 x-slabs (`4 * 24 * 24 * 16` B) while Boys/Rys tables still fit.
        let dev = raw_dev.with_budget_override(((4 * 24 * 24 * 16) as u64).max(1 << 20));
        // Also cap budget after table upload by pre-uploading Boys & Rys tables first.
        let _ = dev.boys_table_buffer();
        let _ = dev.rys_table_buffer();
        let dev = dev.with_budget_override((4 * 24 * 24 * 16) as u64);
        let fired = Arc::new(AtomicBool::new(false));
        let fired_cb = Arc::clone(&fired);
        *dev.hybrid_after_first_chunk.lock().unwrap() = Some(Box::new(move |device| {
            fired_cb.store(true, Ordering::Release);
            device.destroy();
        }));
        let out_grid =
            eval_esp_grid_hybrid(Some(&dev), &eval, spec, "ESP".into(), &grid_ctrl, (0, 1000))
                .expect("hybrid grid must succeed on CPU when GPU fails mid-run");
        assert!(
            fired.load(Ordering::Acquire),
            "feeder hook must fire during hybrid grid GPU dispatch"
        );
        assert!(dev.has_failed(), "destroyed GPU device must report failed");
        assert_eq!(out_grid.data.len(), cpu_grid.data.len());
        let skip_none = vec![false; cpu_grid.data.len()];
        assert_within(
            ProbeKind::Esp,
            &out_grid.data,
            &cpu_grid.data,
            &skip_none,
            "hybrid_gpu_failure/grid",
        );
    }
}

#[test]
fn int64_accumulator_matches_fx96_bitwise_after_rounding() {
    use crate::gpu::compute::device::ShaderCaps;
    use crate::gpu::compute::esp::{eval_esp_grid_gpu, eval_esp_points_gpu};
    use crate::gpu::compute::kernels::{KernelId, kernel_source_with_caps};

    // Offline Naga validation of all 10 ESP kernels with int64 enabled.
    let caps_i64 = ShaderCaps {
        int64: true,
        subgroup: false,
        timestamp: false,
    };
    for id in KernelId::ESP_POINTS
        .into_iter()
        .chain(KernelId::ESP_GRID)
    {
        let src = kernel_source_with_caps(id, caps_i64);
        assert!(src.contains("i64"), "{id:?} with int64 cap must emit i64 Fx accumulator");
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{id:?} int64 WGSL parse failed:\n{}", e.emit_to_string(&src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("{id:?} int64 WGSL validation failed: {e:?}"));
    }

    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(dev_check) = ComputeDevice::open_headless_isolated(allow_sw) else {
        eprintln!("SKIP int64_accumulator_matches_fx96_bitwise_after_rounding: no GPU");
        return;
    };
    if !dev_check.caps.int64 {
        eprintln!("SKIP int64_accumulator_matches_fx96_bitwise_after_rounding: SHADER_INT64 unsupported");
        return;
    }

    let dev_fx96 = dev_check.with_caps_override(ShaderCaps {
        int64: false,
        subgroup: false,
        timestamp: false,
    });
    let dev_i64 = ComputeDevice::open_headless_isolated(allow_sw)
        .expect("open int64 device")
        .with_caps_override(caps_i64);

    let (wf, pts) = fx_esp_mixed_lo_hi();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));

    let v_fx96 = eval_esp_points_gpu(&dev_fx96, &eval, &pts, None, (0, 1000))
        .expect("fx96 points")
        .expect("not cancelled");
    let v_i64 = eval_esp_points_gpu(&dev_i64, &eval, &pts, None, (0, 1000))
        .expect("i64 points")
        .expect("not cancelled");
    assert_eq!(v_fx96.len(), v_i64.len());
    for (i, (&a, &b)) in v_fx96.iter().zip(v_i64.iter()).enumerate() {
        let ulp_diff = (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs();
        assert!(
            ulp_diff <= 1,
            "point {i}: i64={b:.8e} (0x{:08x}) vs fx96={a:.8e} (0x{:08x}) ulp_diff={ulp_diff}",
            b.to_bits(),
            a.to_bits()
        );
    }

    let spec = GridSpec {
        origin: [-3.0, -3.0, -3.0],
        axes: [[0.6, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.6]],
        dims: [12, 10, 10],
    };
    let g_fx96 = eval_esp_grid_gpu(&dev_fx96, &eval, spec, "esp".into(), None, (0, 1000))
        .expect("fx96 grid")
        .expect("not cancelled");
    let g_i64 = eval_esp_grid_gpu(&dev_i64, &eval, spec, "esp".into(), None, (0, 1000))
        .expect("i64 grid")
        .expect("not cancelled");
    for (i, (&a, &b)) in g_fx96.data.iter().zip(g_i64.data.iter()).enumerate() {
        let ulp_diff = (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs();
        assert!(
            ulp_diff <= 1,
            "voxel {i}: i64={b:.8e} vs fx96={a:.8e} ulp_diff={ulp_diff}"
        );
    }
}

#[test]
fn subgroup_variant_matches_baseline_bitwise() {
    use crate::gpu::compute::device::ShaderCaps;
    use crate::gpu::compute::esp::{eval_esp_grid_gpu, eval_esp_points_gpu};
    use crate::gpu::compute::kernels::{KernelId, kernel_source_with_caps};

    let caps_sg = ShaderCaps {
        int64: false,
        subgroup: true,
        timestamp: false,
    };
    for id in KernelId::ESP_POINTS
        .into_iter()
        .chain(KernelId::ESP_GRID)
    {
        let src = kernel_source_with_caps(id, caps_sg);
        assert!(
            src.contains("subgroupBroadcastFirst"),
            "{id:?} subgroup variant must emit subgroupBroadcastFirst"
        );
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{id:?} subgroup WGSL parse failed:\n{}", e.emit_to_string(&src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("{id:?} subgroup WGSL validation failed: {e:?}"));
    }

    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(dev_check) = ComputeDevice::open_headless_isolated(allow_sw) else {
        eprintln!("SKIP subgroup_variant_matches_baseline_bitwise: no GPU");
        return;
    };
    if !dev_check.caps.subgroup {
        eprintln!("SKIP subgroup_variant_matches_baseline_bitwise: SUBGROUP unsupported");
        return;
    }

    let dev_base = dev_check.with_caps_override(ShaderCaps {
        int64: false,
        subgroup: false,
        timestamp: false,
    });
    let dev_sg = ComputeDevice::open_headless_isolated(allow_sw)
        .expect("open subgroup device")
        .with_caps_override(caps_sg);

    let (wf, pts) = fx_esp_mixed_lo_hi();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));

    let v_base = eval_esp_points_gpu(&dev_base, &eval, &pts, None, (0, 1000))
        .expect("baseline points")
        .expect("not cancelled");
    let v_sg = eval_esp_points_gpu(&dev_sg, &eval, &pts, None, (0, 1000))
        .expect("subgroup points")
        .expect("not cancelled");
    assert_eq!(v_base.len(), v_sg.len());
    for (i, (&a, &b)) in v_base.iter().zip(v_sg.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "point {i} subgroup output not bitwise identical: sg={b} (0x{:08x}) base={a} (0x{:08x})",
            b.to_bits(),
            a.to_bits()
        );
    }

    let spec = GridSpec {
        origin: [-3.0, -3.0, -3.0],
        axes: [[0.6, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.6]],
        dims: [12, 10, 10],
    };
    let g_base = eval_esp_grid_gpu(&dev_base, &eval, spec, "esp".into(), None, (0, 1000))
        .expect("baseline grid")
        .expect("not cancelled");
    let g_sg = eval_esp_grid_gpu(&dev_sg, &eval, spec, "esp".into(), None, (0, 1000))
        .expect("subgroup grid")
        .expect("not cancelled");
    for (i, (&a, &b)) in g_base.data.iter().zip(g_sg.data.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "voxel {i} subgroup output not bitwise identical: sg={b} base={a}"
        );
    }
}

#[test]
fn timestamp_exec_close_to_wall_exec() {
    use crate::gpu::compute::esp::eval_esp_points_gpu_with_timings;
    use std::time::Duration;

    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(dev) = ComputeDevice::open_headless_isolated(allow_sw) else {
        eprintln!("SKIP timestamp_exec_close_to_wall_exec: no GPU");
        return;
    };
    if !dev.caps.timestamp {
        eprintln!("SKIP timestamp_exec_close_to_wall_exec: TIMESTAMP_QUERY unsupported");
        return;
    }

    let (wf, _) = fx_esp_mixed_lo_hi();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let pts = sample_points_04_to_6(4096);
    let (_, timings) = eval_esp_points_gpu_with_timings(&dev, &eval, &pts, None, (0, 1000))
        .expect("timestamp ESP points")
        .expect("not cancelled");

    assert!(
        timings.gpu_timestamp_exec > Duration::ZERO,
        "expected positive GPU timestamp duration, got {:?}",
        timings.gpu_timestamp_exec
    );
    // GPU timestamp duration cannot drastically exceed wall dispatch+readback time + scheduling slack.
    let upper = timings.dispatch_and_readback.mul_f64(4.0) + Duration::from_millis(50);
    assert!(
        timings.gpu_timestamp_exec <= upper,
        "timestamp exec {:?} exceeded plausible wall bound {:?} (wall={:?})",
        timings.gpu_timestamp_exec,
        upper,
        timings.dispatch_and_readback
    );
}

#[test]
fn preflight_esp_grid_skips_unused_rys_table_on_low_l_wavefunction() {
    use crate::gpu::compute::esp::eval_esp_grid_gpu;

    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(dev) = ComputeDevice::open_headless(allow_sw) else {
        eprintln!("SKIP preflight_esp_grid_skips_unused_rys_table_on_low_l_wavefunction: no GPU");
        return;
    };
    assert!(
        !dev.has_boys_table_buffer() && !dev.has_rys_table_buffer(),
        "fresh ComputeDevice wrapper must start with uninitialized Boys/Rys table buffers"
    );

    let (wf, _) = fx_esp_multi_center_lo();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));
    let spec = auto_grid_spec(&wf.coords_bohr, GridQuality::Coarse);
    let _grid = eval_esp_grid_gpu(&dev, &eval, spec, "esp".into(), None, (0, 1000))
        .expect("low-l grid ESP")
        .expect("not cancelled");

    assert!(
        dev.has_boys_table_buffer(),
        "s/p/d grid ESP must upload boys_tab for Tier 0-1 passes"
    );
    assert!(
        !dev.has_rys_table_buffer(),
        "s/p/d grid ESP without Tier 2-3 shells must not allocate or upload rys_tab"
    );
}

#[test]
fn hybrid_feeder_skips_cold_compile_and_preflight_when_queue_drained() {
    use crate::app::hybrid_esp::BrickQueue;
    use crate::chem::esp_multipole::brick_pack_points;
    use crate::gpu::compute::esp::{
        run_hybrid_esp_grid_gpu_feeder, run_hybrid_esp_points_gpu_feeder,
    };

    let allow_sw = crate::app::settings::env_allow_software_gpu();
    let Ok(dev) = ComputeDevice::open_headless(allow_sw) else {
        eprintln!("SKIP hybrid_feeder_skips_cold_compile_and_preflight_when_queue_drained: no GPU");
        return;
    };
    assert_eq!(dev.kernels.len(), 0, "fresh ComputeDevice wrapper must have empty local KernelCache");

    let (wf, pts) = fx_esp_multi_center_lo();
    let dm = wf.total_density_lower_tri().expect("density");
    let eval = Arc::new(EspEvaluator::new(&wf, &dm));

    // Simulate a 1-brick point job already claimed by a CPU worker before GPU compile starts.
    let (packed_pts, orig_idx) = brick_pack_points(&pts[..1]);
    let pt_queue = BrickQueue::new(1);
    assert_eq!(pt_queue.take_back(), Some(0));
    assert!(!pt_queue.has_remaining());

    let ok_pts = run_hybrid_esp_points_gpu_feeder(
        &dev,
        &eval,
        &packed_pts,
        &orig_idx,
        None,
        || pt_queue.has_remaining(),
        |n| pt_queue.take_front(n),
        |_, _| panic!("drained queue must not retire any GPU chunks"),
        |_| panic!("drained queue must not abort any GPU chunks"),
    )
    .expect("drained point feeder should succeed cleanly");
    assert!(ok_pts);
    assert_eq!(dev.has_esp_cache(), 1, "EspGpuPlan cache should still be populated");
    assert_eq!(
        dev.kernels.len(),
        0,
        "point feeder must skip cold kernel compile and preflight once CPU workers drained the queue"
    );

    // Same invariant for the grid feeder when CPU workers already claimed all x-bricks.
    let spec = auto_grid_spec(&wf.coords_bohr, GridQuality::Coarse);
    let grd_queue = BrickQueue::new(1);
    assert_eq!(grd_queue.take_back(), Some(0));
    assert!(!grd_queue.has_remaining());

    let ok_grd = run_hybrid_esp_grid_gpu_feeder(
        &dev,
        &eval,
        spec,
        None,
        || grd_queue.has_remaining(),
        |n| grd_queue.take_front(n),
        |_, _| panic!("drained grid queue must not retire any GPU chunks"),
        |_| panic!("drained grid queue must not abort any GPU chunks"),
    )
    .expect("drained grid feeder should succeed cleanly");
    assert!(ok_grd);
    assert_eq!(
        dev.kernels.len(),
        0,
        "grid feeder must skip cold kernel compile and preflight once CPU workers drained the queue"
    );
}

#[test]
fn esp_gpu_tight_f_shell_and_pure_nuclear_tree_parity() {
    use crate::app::hybrid_esp::{eval_esp_grid_hybrid, eval_esp_points_hybrid};
    use crate::chem::basis::{OrbitalOccupationKind, Shell, ShellConvention, Wavefunction};
    use crate::chem::esp::EspEvaluator;
    use crate::chem::orbital_eval::EvalControl;
    use crate::chem::probes::{ProbeKind, within_tolerance};
    use crate::chem::screening::{ScreeningAccuracy, screening_budget};
    use crate::gpu::compute::esp::{eval_esp_grid_gpu, eval_esp_points_gpu};

    let Some(dev) = test_device() else {
        eprintln!("SKIP esp_gpu_tight_f_shell_and_pure_nuclear_tree_parity: no GPU");
        return;
    };

    // 1. Tight pure f shell (alpha = 10_000) retains order-6 detraced moments on GPU & Hybrid.
    {
        let center = [0.0; 3];
        let shell = Shell::new(
            center,
            3,
            true,
            ShellConvention::Fchk,
            vec![10_000.0],
            &[1.0],
            true,
            true,
        );
        let nbf = shell.nbf();
        let wf = Wavefunction {
            atoms: vec![make_atom("H", center)],
            coords_bohr: vec![center],
            nuclear_charges: vec![1.0],
            shells: vec![shell],
            nbf,
            n_alpha: 1,
            n_beta: 0,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: Vec::new(),
        };
        let mut dm = vec![0.0; nbf * (nbf + 1) / 2];
        dm[0] = 1.0;
        let eval = Arc::new(EspEvaluator::new(&wf, &dm));
        assert_eq!(eval.multipole.nodes[0].max_ord, Some(6));
        let pt = [0.0, 0.0, 0.049805873147651974];
        let exact = eval.eval_point_exact(pt);
        for screening in [
            ScreeningAccuracy::Exact,
            ScreeningAccuracy::Standard,
            ScreeningAccuracy::Fast,
        ] {
            let ctrl = EvalControl {
                screening,
                ..Default::default()
            };
            let gpu_v = eval_esp_points_gpu(&dev, &eval, &[pt], Some(&ctrl), (0, 1000))
                .expect("tight f GPU points")
                .expect("not cancelled")[0];
            assert!(
                within_tolerance(ProbeKind::Esp, f64::from(gpu_v), exact),
                "GPU tight f {screening:?}: got={gpu_v}, exact={exact}"
            );
            let hyb_v = eval_esp_points_hybrid(Some(&dev), &eval, &[pt], &ctrl, (0, 1000))
                .expect("tight f hybrid points")[0];
            assert!(
                within_tolerance(ProbeKind::Esp, f64::from(hyb_v), exact),
                "Hybrid tight f {screening:?}: got={hyb_v}, exact={exact}"
            );
        }
    }

    // 2. 128 signed unit charges and zero shells (`n_active_approx == 1`, `nodes.len() == 128`):
    //    verify GPU tree metadata uses all-node budget denominator and GPU/Hybrid match exact ESP.
    {
        let n_charges = 128usize;
        let mut atoms = Vec::with_capacity(n_charges);
        let mut coords = Vec::with_capacity(n_charges);
        let mut charges = Vec::with_capacity(n_charges);
        let r_center = 4.55_f64;
        for g in 0..32usize {
            let yg = ((g % 8) as f64 - 3.5) * 0.01;
            let zg = ((g / 8) as f64 - 1.5) * 0.01;
            let spec: [(f64, f64); 4] = if g % 2 == 0 {
                [(-1.50, 1.0), (-1.20, -1.0), (1.20, -1.0), (1.50, 1.0)]
            } else {
                [(-1.00, -1.0), (-0.436, 1.0), (0.436, 1.0), (1.00, -1.0)]
            };
            for (dx, q) in spec {
                let p = [r_center + dx, yg, zg];
                atoms.push(make_atom("H", p));
                coords.push(p);
                charges.push(q);
            }
        }
        let wf = Wavefunction {
            atoms,
            coords_bohr: coords,
            nuclear_charges: charges,
            shells: Vec::new(),
            nbf: 0,
            n_alpha: 0,
            n_beta: 0,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: Vec::new(),
        };
        let eval = Arc::new(EspEvaluator::new(&wf, &[]));
        let plan = dev.esp_plan(&eval).expect("pure-nuclear plan");
        let tree_bufs = plan
            .tree_buffers(&dev, &eval, ScreeningAccuracy::Fast, true)
            .expect("pure-nuclear tree buffers");
        let expected_sigma =
            (screening_budget(ScreeningAccuracy::Fast, ProbeKind::Esp) / (n_charges as f64)) as f32;
        assert_eq!(
            tree_bufs.sigma_bits,
            expected_sigma.to_bits(),
            "GPU tree_buffers sigma_bits must divide by n_active.max(nodes.len())"
        );

        let single = [[0.0, 0.0, 0.0]];
        let exact0 = eval.eval_point_exact(single[0]);
        for screening in [ScreeningAccuracy::Standard, ScreeningAccuracy::Fast] {
            let ctrl = EvalControl {
                screening,
                ..Default::default()
            };
            let g0 = eval_esp_points_gpu(&dev, &eval, &single, Some(&ctrl), (0, 1000))
                .expect("128-charge GPU single point")
                .expect("not cancelled")[0];
            assert!(
                within_tolerance(ProbeKind::Esp, f64::from(g0), exact0),
                "128-charge GPU single-point {screening:?}: got={g0}, exact={exact0}"
            );
        }

        let mut pts = Vec::with_capacity(64);
        for bx in 0..8 {
            for by in 0..8 {
                pts.push([0.0, (bx as f64 - 3.5) * 0.01, (by as f64 - 3.5) * 0.01]);
            }
        }
        let exacts: Vec<f64> = pts.iter().map(|&p| eval.eval_point_exact(p)).collect();
        for screening in [ScreeningAccuracy::Standard, ScreeningAccuracy::Fast] {
            let ctrl = EvalControl {
                screening,
                ..Default::default()
            };
            let gpu_pts = eval_esp_points_gpu(&dev, &eval, &pts, Some(&ctrl), (0, 1000))
                .expect("128-charge GPU points")
                .expect("not cancelled");
            for (i, (&got, &ex)) in gpu_pts.iter().zip(&exacts).enumerate() {
                assert!(
                    within_tolerance(ProbeKind::Esp, f64::from(got), ex),
                    "128-charge GPU {screening:?} pt {i}: got={got}, exact={ex}"
                );
            }
        }
        let fast_ctrl = EvalControl {
            screening: ScreeningAccuracy::Fast,
            ..Default::default()
        };
        let spec = auto_grid_spec(&wf.coords_bohr, GridQuality::Coarse);
        let cpu_grid = eval
            .eval_on_grid_in_range(spec, "ESP".into(), Some(&fast_ctrl), (0, 1000))
            .expect("128-charge CPU grid");
        let gpu_grid = eval_esp_grid_gpu(&dev, &eval, spec, "ESP".into(), Some(&fast_ctrl), (0, 1000))
            .expect("128-charge GPU grid")
            .expect("not cancelled");
        let hyb_grid = eval_esp_grid_hybrid(Some(&dev), &eval, spec, "ESP".into(), &fast_ctrl, (0, 1000))
            .expect("128-charge Hybrid grid");
        let skip_none = vec![false; cpu_grid.data.len()];
        assert_within(
            ProbeKind::Esp,
            &gpu_grid.data,
            &cpu_grid.data,
            &skip_none,
            "pure_nuclear_128/gpu_grid",
        );
        assert_within(
            ProbeKind::Esp,
            &hyb_grid.data,
            &cpu_grid.data,
            &skip_none,
            "pure_nuclear_128/hybrid_grid",
        );
    }
}
