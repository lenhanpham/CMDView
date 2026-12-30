//! Deterministic validation probe selection and numerical tolerances for GPU compute offload.

use crate::chem::grid::invert_axes;
use crate::chem::orbital_eval::{voxel_bohr, GridSpec};

const MAX_PROBES: usize = 32;
const MAX_ATOM_SEEDS: usize = 8;
const MAX_LCG_PROBES: usize = 8;
const MAX_LCG_TRIES: usize = 256;
const LCG_SEED: u64 = 0x9E37_79B9;
const MIN_NUCLEUS_DIST_BOHR: f64 = 0.3;
const MIN_NUCLEUS_DIST_SQ: f64 = MIN_NUCLEUS_DIST_BOHR * MIN_NUCLEUS_DIST_BOHR;

/// Field category determining validation tolerance and LCG value-band filtering.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ProbeKind {
    Orbital,
    Density,
    Esp,
}

impl ProbeKind {
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn label(self) -> &'static str {
        match self {
            ProbeKind::Orbital => "orbital",
            ProbeKind::Density => "density",
            ProbeKind::Esp => "ESP",
        }
    }

    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn tolerances(self) -> (f64, f64) {
        match self {
            ProbeKind::Orbital => (2e-5, 1e-3),
            ProbeKind::Density => (1e-5, 1e-3),
            ProbeKind::Esp => (2e-4, 1e-3),
        }
    }
}

/// Check whether `gpu` agrees with `cpu` within `abs + rel * |cpu|` for `kind`.
/// Non-finite values always fail.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn within_tolerance(kind: ProbeKind, gpu: f64, cpu: f64) -> bool {
    if !gpu.is_finite() || !cpu.is_finite() {
        return false;
    }
    let (abs_tol, rel_tol) = kind.tolerances();
    (gpu - cpu).abs() <= abs_tol + rel_tol * cpu.abs()
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
fn far_from_nuclei(p: [f64; 3], nuclei_bohr: &[[f64; 3]]) -> bool {
    for n in nuclei_bohr {
        let dx = p[0] - n[0];
        let dy = p[1] - n[1];
        let dz = p[2] - n[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < MIN_NUCLEUS_DIST_SQ {
            return false;
        }
        if d2 < 0.0901 && d2.sqrt() < MIN_NUCLEUS_DIST_BOHR {
            return false;
        }
    }
    true
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
fn in_value_band(kind: ProbeKind, v: f64) -> bool {
    if !v.is_finite() {
        return false;
    }
    match kind {
        ProbeKind::Density => (1e-4..=1.0).contains(&v.abs()),
        ProbeKind::Orbital => v.abs() >= 1e-3,
        ProbeKind::Esp => true,
    }
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
fn next_u32(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 32) as u32
}

/// Select up to 32 deterministic unique grid voxel probes away from nuclei (`>= 0.3` bohr):
/// up to 3 radial offsets (0.5, 1.5, 3.0 bohr along `normalize(1, 0.618, 0.382)`) for the first
/// 8 nuclei projected via `invert_axes`, plus up to 8 LCG voxels inside the `kind` value band.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn select_grid_probes(
    spec: &GridSpec,
    nuclei_bohr: &[[f64; 3]],
    cpu_eval: &dyn Fn([f64; 3]) -> f64,
    kind: ProbeKind,
) -> Vec<[usize; 3]> {
    let [nx, ny, nz] = spec.dims;
    if nx == 0 || ny == 0 || nz == 0 {
        return Vec::new();
    }

    let mut probes: Vec<[usize; 3]> = Vec::with_capacity(MAX_PROBES);
    if let Some(inv) = invert_axes(&spec.axes) {
        let raw_dir = [1.0_f64, 0.618, 0.382];
        let norm = (raw_dir[0] * raw_dir[0] + raw_dir[1] * raw_dir[1] + raw_dir[2] * raw_dir[2])
            .sqrt();
        let dir = [raw_dir[0] / norm, raw_dir[1] / norm, raw_dir[2] / norm];
        let radii = [0.5_f64, 1.5, 3.0];

        for atom in nuclei_bohr.iter().take(MAX_ATOM_SEEDS) {
            for &r in &radii {
                if probes.len() >= MAX_PROBES {
                    break;
                }
                let target = [
                    atom[0] + r * dir[0],
                    atom[1] + r * dir[1],
                    atom[2] + r * dir[2],
                ];
                let d = [
                    target[0] - spec.origin[0],
                    target[1] - spec.origin[1],
                    target[2] - spec.origin[2],
                ];
                let fx = inv[0][0] * d[0] + inv[0][1] * d[1] + inv[0][2] * d[2];
                let fy = inv[1][0] * d[0] + inv[1][1] * d[1] + inv[1][2] * d[2];
                let fz = inv[2][0] * d[0] + inv[2][1] * d[1] + inv[2][2] * d[2];
                if !fx.is_finite() || !fy.is_finite() || !fz.is_finite() {
                    continue;
                }
                let i = fx.round().clamp(0.0, (nx - 1) as f64) as usize;
                let j = fy.round().clamp(0.0, (ny - 1) as f64) as usize;
                let k = fz.round().clamp(0.0, (nz - 1) as f64) as usize;
                let v = [i, j, k];
                if !probes.contains(&v) && far_from_nuclei(voxel_bohr(spec, i, j, k), nuclei_bohr) {
                    probes.push(v);
                }
            }
        }
    }

    let mut state = LCG_SEED;
    let mut lcg_added = 0usize;
    for _ in 0..MAX_LCG_TRIES {
        if lcg_added >= MAX_LCG_PROBES || probes.len() >= MAX_PROBES {
            break;
        }
        let i = (next_u32(&mut state) as usize) % nx;
        let j = (next_u32(&mut state) as usize) % ny;
        let k = (next_u32(&mut state) as usize) % nz;
        let v = [i, j, k];
        if probes.contains(&v) {
            continue;
        }
        let p = voxel_bohr(spec, i, j, k);
        if !far_from_nuclei(p, nuclei_bohr) {
            continue;
        }
        if in_value_band(kind, cpu_eval(p)) {
            probes.push(v);
            lcg_added += 1;
        }
    }

    probes
}

/// Select up to 32 deterministic strided point indices at least `0.3` bohr from every nucleus.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn select_point_probes(
    points_bohr: &[[f64; 3]],
    nuclei_bohr: &[[f64; 3]],
) -> Vec<usize> {
    let n = points_bohr.len();
    if n == 0 {
        return Vec::new();
    }
    let target = MAX_PROBES.min(n);
    let mut probes = Vec::with_capacity(target);
    for s in 0..target {
        let start = ((s as u128 * n as u128) / target as u128) as usize;
        let end = (((s + 1) as u128 * n as u128) / target as u128) as usize;
        for (idx, &p) in points_bohr.iter().enumerate().take(end).skip(start) {
            if far_from_nuclei(p, nuclei_bohr) {
                probes.push(idx);
                break;
            }
        }
    }
    probes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::orbital_eval::{voxel_bohr, GridSpec};

    fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    #[test]
    fn within_tolerance_matches_spec_table() {
        assert!(within_tolerance(ProbeKind::Density, 0.100_05, 0.1));
        assert!(!within_tolerance(ProbeKind::Density, 0.1002, 0.1));
        assert!(within_tolerance(ProbeKind::Esp, 0.0251, 0.025));
        assert!(!within_tolerance(ProbeKind::Orbital, f64::NAN, 0.0));

        assert!(within_tolerance(ProbeKind::Orbital, 1.99e-5, 0.0));
        assert!(!within_tolerance(ProbeKind::Orbital, 2.1e-5, 0.0));
        assert!(within_tolerance(ProbeKind::Density, 9.9e-6, 0.0));
        assert!(!within_tolerance(ProbeKind::Density, 1.1e-5, 0.0));
        assert!(within_tolerance(ProbeKind::Esp, 1.99e-4, 0.0));
        assert!(!within_tolerance(ProbeKind::Esp, 2.1e-4, 0.0));
        assert!(!within_tolerance(ProbeKind::Esp, f64::INFINITY, 1.0));
        assert!(!within_tolerance(ProbeKind::Esp, 0.0, f64::NAN));
    }

    #[test]
    fn select_grid_probes_respects_bounds_exclusion_uniqueness_and_determinism() {
        let spec = GridSpec {
            origin: [-4.0, -4.0, -4.0],
            axes: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
            dims: [17, 17, 17],
        };
        let nuclei: Vec<[f64; 3]> = (0..10)
            .map(|i| [-2.0 + 0.4 * i as f64, 0.1 * (i % 3) as f64, 0.0])
            .collect();
        let f = |p: [f64; 3]| (-(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])).exp();
        let probes = select_grid_probes(&spec, &nuclei, &f, ProbeKind::Density);
        assert!(!probes.is_empty() && probes.len() <= 32);
        assert!(probes.iter().all(|v| (0..3).all(|a| v[a] < spec.dims[a])));
        assert!(probes
            .iter()
            .all(|v| nuclei.iter().all(|n| dist(voxel_bohr(&spec, v[0], v[1], v[2]), *n) >= 0.3)));
        assert_eq!(probes, select_grid_probes(&spec, &nuclei, &f, ProbeKind::Density));

        let mut dedup = probes.clone();
        dedup.sort_unstable();
        dedup.dedup();
        assert_eq!(dedup.len(), probes.len(), "probes must be unique");

        // Degenerate zero-dimension grid yields no probes.
        let empty_spec = GridSpec {
            dims: [0, 4, 4],
            ..spec
        };
        assert!(select_grid_probes(&empty_spec, &nuclei, &f, ProbeKind::Density).is_empty());
    }

    #[test]
    fn select_grid_probes_handles_skewed_axes_and_value_bands() {
        let skewed = GridSpec {
            origin: [-3.0, -3.0, -3.0],
            axes: [[0.5, 0.15, 0.0], [0.0, 0.5, 0.1], [0.1, 0.0, 0.5]],
            dims: [16, 16, 16],
        };
        let nuclei = vec![[0.0, 0.0, 0.0]];
        let f_density = |p: [f64; 3]| (-(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])).exp();
        let p_dens = select_grid_probes(&skewed, &nuclei, &f_density, ProbeKind::Density);
        assert!(!p_dens.is_empty() && p_dens.len() <= 32);
        assert!(p_dens
            .iter()
            .all(|v| nuclei.iter().all(|n| dist(voxel_bohr(&skewed, v[0], v[1], v[2]), *n) >= 0.3)));

        // No nuclei: all selected probes come from the LCG value-band pass (at most 8).
        let f_tiny = |_: [f64; 3]| 1e-6;
        assert!(select_grid_probes(&skewed, &[], &f_tiny, ProbeKind::Density).is_empty());
        assert!(select_grid_probes(&skewed, &[], &f_tiny, ProbeKind::Orbital).is_empty());
        assert_eq!(
            select_grid_probes(&skewed, &[], &f_tiny, ProbeKind::Esp).len(),
            8
        );

        let f_nan = |_: [f64; 3]| f64::NAN;
        assert!(select_grid_probes(&skewed, &[], &f_nan, ProbeKind::Esp).is_empty());

        let f_neg_orb = |_: [f64; 3]| -0.05;
        assert_eq!(
            select_grid_probes(&skewed, &[], &f_neg_orb, ProbeKind::Orbital).len(),
            8
        );
        let f_neg_dens = |_: [f64; 3]| -0.05;
        assert_eq!(
            select_grid_probes(&skewed, &[], &f_neg_dens, ProbeKind::Density).len(),
            8
        );
    }

    #[test]
    fn select_point_probes_strided_capped_and_excludes_near_nuclei() {
        assert!(select_point_probes(&[], &[[0.0, 0.0, 0.0]]).is_empty());

        let nuclei = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let mut pts = Vec::new();
        for i in 0..200 {
            if i == 0 || i == 100 {
                pts.push([0.1, 0.0, 0.0]);
            } else {
                pts.push([i as f64 * 0.05 - 5.0, 1.0, 0.5]);
            }
        }
        let probes = select_point_probes(&pts, &nuclei);
        assert!(!probes.is_empty() && probes.len() <= 32);
        assert!(!probes.contains(&0));
        assert!(!probes.contains(&100));
        assert!(probes
            .iter()
            .all(|&idx| nuclei.iter().all(|n| dist(pts[idx], *n) >= 0.3)));
        assert_eq!(probes, select_point_probes(&pts, &nuclei));
        let mut dedup = probes.clone();
        dedup.sort_unstable();
        dedup.dedup();
        assert_eq!(dedup.len(), probes.len());
    }
}
