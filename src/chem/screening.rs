//! Exponent-aware shell bounds, contribution coefficients, and error-budgeted slab screening.

use crate::chem::basis::{eval_angular, shell_nbf, Shell, ShellConvention, Wavefunction};
use crate::chem::orbital_eval::{voxel_bohr, GridSpec};
use crate::chem::probes::ProbeKind;
use std::f64::consts::{E, PI};
use std::ops::Range;
use std::sync::OnceLock;

const MAX_CACHED_L: usize = 6;
const ANGULAR_SAMPLES: usize = 20_000;
const ANGULAR_SAFETY: f64 = 1.05;

/// User-selectable screening error budget fraction relative to field validation `abs_tol`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum ScreeningAccuracy {
    Exact,
    #[default]
    Standard,
    Fast,
}

impl ScreeningAccuracy {
    #[allow(dead_code)]
    pub(crate) fn fraction(self) -> f64 {
        match self {
            Self::Exact => 0.0,
            Self::Standard => 0.1,
            Self::Fast => 0.5,
        }
    }

    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "exact" => Some(Self::Exact),
            "standard" => Some(Self::Standard),
            "fast" => Some(Self::Fast),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Standard => "standard",
            Self::Fast => "fast",
        }
    }
}

/// Per-voxel screening error budget `fraction * abs_tol(kind)`.
#[allow(dead_code)]
pub(crate) fn screening_budget(acc: ScreeningAccuracy, kind: ProbeKind) -> f64 {
    let (abs_tol, _) = kind.tolerances();
    acc.fraction() * abs_tol
}

fn conv_index(conv: ShellConvention) -> usize {
    match conv {
        ShellConvention::Fchk => 0,
        ShellConvention::MoldenStandard => 1,
        ShellConvention::MoldenFlipFg => 2,
    }
}

fn compute_angular_sum_max(l: usize, pure: bool, conv: ShellConvention) -> f64 {
    let nbf = shell_nbf(l as u8, pure);
    let mut buf = [0.0_f64; 28];
    let golden = PI * (3.0 - 5.0_f64.sqrt());
    let mut max_sum = 0.0_f64;
    for i in 0..ANGULAR_SAMPLES {
        let z = 1.0 - 2.0 * (i as f64 + 0.5) / (ANGULAR_SAMPLES as f64);
        let r = (1.0 - z * z).max(0.0).sqrt();
        let theta = golden * (i as f64);
        let x = r * theta.cos();
        let y = r * theta.sin();
        eval_angular(l as u8, pure, conv, x, y, z, 1.0, &mut buf[..nbf]);
        let mut s = 0.0_f64;
        for &v in &buf[..nbf] {
            s += v.abs();
        }
        if s > max_sum {
            max_sum = s;
        }
    }
    max_sum * ANGULAR_SAFETY
}

/// Upper bound `K(l, pure, conv)` on `sum_{mu in shell} |angular_mu(u)|` over unit vectors `u`,
/// sampled on 20,000 Fibonacci-sphere points with a 1.05 safety factor and cached per entry.
#[allow(dead_code)]
pub(crate) fn angular_sum_max(l: usize, pure: bool, conv: ShellConvention) -> f64 {
    if l > MAX_CACHED_L {
        return f64::INFINITY;
    }
    static TABLE: [[[OnceLock<f64>; 3]; 2]; MAX_CACHED_L + 1] =
        [const { [const { [const { OnceLock::new() }; 3] }; 2] }; MAX_CACHED_L + 1];
    let pure_idx = usize::from(pure);
    let conv_idx = conv_index(conv);
    *TABLE[l][pure_idx][conv_idx].get_or_init(|| compute_angular_sum_max(l, pure, conv))
}

#[inline]
fn g_l(alpha: f64, d: f64, l: u8) -> f64 {
    if alpha <= 0.0 || !alpha.is_finite() {
        return if l == 0 && alpha == 0.0 {
            1.0
        } else {
            f64::INFINITY
        };
    }
    let dist = d.max(0.0);
    if l == 0 {
        return (-alpha * dist * dist).exp();
    }
    let lf = l as f64;
    let d_peak = (lf / (2.0 * alpha)).sqrt();
    if dist >= d_peak {
        let pow = dist.powi(l as i32);
        if pow.is_finite() {
            pow * (-alpha * dist * dist).exp()
        } else {
            (lf * dist.ln() - alpha * dist * dist).exp()
        }
    } else {
        (lf / (2.0 * alpha * E)).powf(0.5 * lf)
    }
}

/// Exponent-aware radial upper bound `sum_k |norm_coef_k| * g_l(alpha_k, d)` for all `r >= d`.
#[allow(dead_code)]
pub(crate) fn radial_bound(sh: &Shell, d: f64) -> f64 {
    let mut sum = 0.0_f64;
    for (&alpha, &coef) in sh.exps.iter().zip(&sh.norm_coefs) {
        let ca = coef.abs();
        if ca > 0.0 {
            sum += ca * g_l(alpha, d, sh.l);
        }
    }
    sum
}

/// Region upper bound `S_A(d_min) = K(l, pure, conv) * R_A(d_min)` dominating
/// `sum_{mu in A} |phi_mu(r)|` everywhere at distance `>= d_min` from the shell center.
#[allow(dead_code)]
pub(crate) fn shell_region_bound(sh: &Shell, d_min: f64) -> f64 {
    let rad = radial_bound(sh, d_min);
    if rad == 0.0 {
        return 0.0;
    }
    angular_sum_max(sh.l as usize, sh.pure, sh.convention) * rad
}

/// Minimum Euclidean distance from point `c` to the axis-aligned box `[lo, hi]` (`0.0` if inside).
#[allow(dead_code)]
pub(crate) fn aabb_min_distance(c: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> f64 {
    let dx = (lo[0] - c[0]).max(c[0] - hi[0]).max(0.0);
    let dy = (lo[1] - c[1]).max(c[1] - hi[1]).max(0.0);
    let dz = (lo[2] - c[2]).max(c[2] - hi[2]).max(0.0);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Round a non-negative `f64` upward to `f32` so cast upper bounds never underestimate.
/// Maps `NaN` to `f32::INFINITY` as a defensive fail-safe against silent exclusion.
#[inline]
pub(crate) fn f64_to_f32_up(x: f64) -> f32 {
    if x.is_nan() {
        return f32::INFINITY;
    }
    let f = x as f32;
    if x > 0.0 && (f as f64) < x {
        f32::from_bits(f.to_bits() + 1)
    } else {
        f
    }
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

fn max_abs_in_shell(coefs: &[f64], start: usize, nbf: usize) -> f64 {
    let mut m = 0.0_f64;
    for i in 0..nbf {
        if let Some(&v) = coefs.get(start + i) {
            let av = v.abs();
            if av > m {
                m = av;
            }
        }
    }
    m
}

/// Per-shell contribution coefficient `G_A = max_{mu in A} |C_{mo, mu}|`.
#[allow(dead_code)]
pub(crate) fn mo_shell_coeffs(wf: &Wavefunction, mo: usize) -> Vec<f32> {
    let n_sh = wf.shells.len();
    let Some(orb) = wf.orbitals.get(mo) else {
        return vec![0.0_f32; n_sh];
    };
    let offs = shell_offsets(&wf.shells);
    wf.shells
        .iter()
        .zip(offs)
        .map(|(sh, off)| f64_to_f32_up(max_abs_in_shell(&orb.coefs, off, sh.nbf())))
        .collect()
}

/// Per-shell contribution coefficient `G_A` for orbital-sum density:
/// `T_i = sum_B max_{nu in B} |C_{i, nu}| * S_B(0)`,
/// `G_A = 2 * sum_{(i, w_i)} |w_i| * max_{mu in A} |C_{i, mu}| * T_i`.
#[allow(dead_code)]
pub(crate) fn orbital_density_shell_coeffs(wf: &Wavefunction, occ: &[(usize, f64)]) -> Vec<f32> {
    let n_sh = wf.shells.len();
    let s0: Vec<f64> = wf.shells.iter().map(|sh| shell_region_bound(sh, 0.0)).collect();
    let offs = shell_offsets(&wf.shells);
    let mut g = vec![0.0_f64; n_sh];
    let mut max_c = vec![0.0_f64; n_sh];

    for &(mo_idx, w) in occ {
        let abs_w = w.abs();
        if abs_w == 0.0 {
            continue;
        }
        let Some(orb) = wf.orbitals.get(mo_idx) else {
            continue;
        };
        let mut t_i = 0.0_f64;
        for b in 0..n_sh {
            let mc = max_abs_in_shell(&orb.coefs, offs[b], wf.shells[b].nbf());
            max_c[b] = mc;
            if mc != 0.0 && s0[b] != 0.0 {
                t_i += mc * s0[b];
            }
        }
        let scale = 2.0 * abs_w * t_i;
        for a in 0..n_sh {
            if max_c[a] != 0.0 {
                g[a] += scale * max_c[a];
            }
        }
    }

    g.into_iter().map(f64_to_f32_up).collect()
}

/// Per-shell contribution coefficient `G_A = sum_B s_AB * P^max_AB * S_B(0)` for density matrix
/// evaluation, with `s_AB = 2` for `A != B` and `1` for `A == B`.
#[allow(dead_code)]
pub(crate) fn matrix_shell_coeffs(wf: &Wavefunction, pmax: &[f32]) -> Vec<f32> {
    let n_sh = wf.shells.len();
    let s0: Vec<f64> = wf.shells.iter().map(|sh| shell_region_bound(sh, 0.0)).collect();
    let mut out = vec![0.0_f32; n_sh];
    for (a, out_a) in out.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        for (b, &sb) in s0.iter().enumerate() {
            let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
            let idx = hi * (hi + 1) / 2 + lo;
            let p = pmax.get(idx).copied().unwrap_or(0.0) as f64;
            if p == 0.0 || sb == 0.0 {
                continue;
            }
            let sym = if a == b { 1.0 } else { 2.0 };
            sum += sym * p * sb;
        }
        *out_a = f64_to_f32_up(sum);
    }
    out
}

/// Packed lower-triangle shell-pair max `|P|` (`a >= b`, indexed by `a*(a+1)/2 + b`).
#[allow(dead_code)]
pub(crate) fn shell_pair_pmax(wf: &Wavefunction, lower_tri: &[f64]) -> Vec<f32> {
    let n_sh = wf.shells.len();
    let offs = shell_offsets(&wf.shells);
    let mut out = vec![0.0_f32; n_sh * (n_sh + 1) / 2];

    for a in 0..n_sh {
        let oa = offs[a];
        let na = wf.shells[a].nbf();
        for b in 0..=a {
            let ob = offs[b];
            let nb = wf.shells[b].nbf();
            let mut m = 0.0_f64;
            for ia in 0..na {
                let mu = oa + ia;
                let ib_end = if a == b { ia + 1 } else { nb };
                for ib in 0..ib_end {
                    let nu = ob + ib;
                    let (hi, lo) = if mu >= nu { (mu, nu) } else { (nu, mu) };
                    if let Some(&v) = lower_tri.get(hi * (hi + 1) / 2 + lo) {
                        let av = v.abs();
                        if av > m {
                            m = av;
                        }
                    }
                }
            }
            out[a * (a + 1) / 2 + b] = f64_to_f32_up(m);
        }
    }

    out
}

/// Return indices of shells whose contribution bound across the slab's enclosing AABB
/// strictly exceeds `share`.
#[allow(dead_code)]
pub(crate) fn slab_candidates(
    wf: &Wavefunction,
    g: &[f32],
    spec: &GridSpec,
    x_range: Range<usize>,
    share: f64,
) -> Vec<u32> {
    let [nx, ny, nz] = spec.dims;
    if x_range.is_empty() || nx == 0 || ny == 0 || nz == 0 || x_range.start >= nx {
        return Vec::new();
    }
    let x0 = x_range.start;
    let x1 = x_range.end.saturating_sub(1).min(nx - 1);
    let y1 = ny - 1;
    let z1 = nz - 1;

    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &i in &[x0, x1] {
        for &j in &[0, y1] {
            for &k in &[0, z1] {
                let p = voxel_bohr(spec, i, j, k);
                for axis in 0..3 {
                    if p[axis] < lo[axis] {
                        lo[axis] = p[axis];
                    }
                    if p[axis] > hi[axis] {
                        hi[axis] = p[axis];
                    }
                }
            }
        }
    }

    let mut out = Vec::new();
    for (a, sh) in wf.shells.iter().enumerate() {
        let ga = g.get(a).copied().unwrap_or(0.0) as f64;
        if ga == 0.0 && share >= 0.0 {
            continue;
        }
        let d_slab = aabb_min_distance(sh.center, lo, hi);
        if ga * shell_region_bound(sh, d_slab) > share {
            out.push(a as u32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::basis::{
        eval_angular, Orbital, OrbitalOccupationKind, Shell, ShellConvention, Spin, Wavefunction,
    };
    use crate::chem::orbital_eval::GridSpec;
    use crate::chem::probes::ProbeKind;
    use crate::chem::Atom;
    use std::f64::consts::PI;

    fn make_shell(center: [f64; 3], l: u8, pure: bool, conv: ShellConvention, alpha: f64) -> Shell {
        Shell::new(center, l, pure, conv, vec![alpha], &[1.0], true, true)
    }

    fn s_diffuse(alpha: f64) -> Shell {
        make_shell([0.0, 0.0, 0.0], 0, true, ShellConvention::Fchk, alpha)
    }

    fn s_tight(alpha: f64) -> Shell {
        make_shell([0.0, 0.0, 0.0], 0, true, ShellConvention::Fchk, alpha)
    }

    fn d_pure(alpha: f64) -> Shell {
        make_shell([0.0, 0.0, 0.0], 2, true, ShellConvention::Fchk, alpha)
    }

    fn f_cart(alpha: f64) -> Shell {
        make_shell([0.0, 0.0, 0.0], 3, false, ShellConvention::Fchk, alpha)
    }

    fn i_pure(alpha: f64) -> Shell {
        make_shell([0.0, 0.0, 0.0], 6, true, ShellConvention::Fchk, alpha)
    }

    fn fibonacci_sphere(n: usize) -> Vec<[f64; 3]> {
        let golden = PI * (3.0 - 5.0_f64.sqrt());
        (0..n)
            .map(|i| {
                let z = 1.0 - 2.0 * (i as f64 + 0.5) / (n as f64);
                let r = (1.0 - z * z).max(0.0).sqrt();
                let theta = golden * (i as f64);
                [r * theta.cos(), r * theta.sin(), z]
            })
            .collect()
    }

    fn max_sum_abs_phi_on_shell_of_radius_ge(sh: &Shell, d: f64) -> f64 {
        let dirs = fibonacci_sphere(2_000);
        let mut radii = vec![d];
        // Sample around each primitive's radial peak as well as a span above d.
        for &alpha in &sh.exps {
            if sh.l > 0 && alpha > 0.0 {
                let peak = (sh.l as f64 / (2.0 * alpha)).sqrt();
                if peak >= d {
                    radii.push(peak);
                }
            }
            if alpha > 0.0 {
                let spread = (1.0 / alpha).sqrt();
                for k in 1..=8 {
                    radii.push(d + spread * (k as f64) * 0.5);
                }
            }
        }
        for step in [0.05, 0.15, 0.35, 0.7, 1.2, 2.0, 4.0, 8.0, 16.0] {
            radii.push(d + step);
        }

        let nbf = sh.nbf();
        let mut buf = vec![0.0_f64; nbf];
        let mut best = 0.0_f64;
        for r in radii {
            let r2 = r * r;
            for u in &dirs {
                let dx = u[0] * r;
                let dy = u[1] * r;
                let dz = u[2] * r;
                sh.eval_values(dx, dy, dz, r2, &mut buf);
                let s: f64 = buf.iter().map(|v| v.abs()).sum();
                if s > best {
                    best = s;
                }
            }
        }
        best
    }

    fn sample_wf() -> Wavefunction {
        let shells = vec![
            make_shell([0.0, 0.0, 0.0], 0, true, ShellConvention::Fchk, 0.5),
            make_shell([1.2, 0.0, 0.0], 1, false, ShellConvention::Fchk, 0.8),
            make_shell([0.0, 1.5, 0.0], 2, true, ShellConvention::Fchk, 0.4),
        ];
        let nbf: usize = shells.iter().map(Shell::nbf).sum(); // 1 + 3 + 5 = 9
        let mut c0 = vec![0.0; nbf];
        c0[0] = 0.7;
        c0[1] = -0.3;
        c0[3] = 0.55;
        c0[5] = -0.4;
        c0[8] = 0.25;
        let mut c1 = vec![0.0; nbf];
        c1[0] = -0.2;
        c1[2] = 0.8;
        c1[4] = 0.1;
        c1[6] = -0.6;
        Wavefunction {
            atoms: vec![Atom {
                s: "C".into(),
                p: [0.0, 0.0, 0.0],
            }],
            coords_bohr: vec![[0.0, 0.0, 0.0]],
            nuclear_charges: vec![6.0],
            shells,
            nbf,
            n_alpha: 1,
            n_beta: 1,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: vec![
                Orbital {
                    index_1based: 1,
                    energy_eh: -0.5,
                    occ: 2.0,
                    spin: Spin::Alpha,
                    sym: "A".into(),
                    coefs: c0,
                },
                Orbital {
                    index_1based: 2,
                    energy_eh: -0.2,
                    occ: 1.0,
                    spin: Spin::Alpha,
                    sym: "A".into(),
                    coefs: c1,
                },
            ],
            densities: Vec::new(),
        }
    }

    #[test]
    fn screening_accuracy_parse_as_str_and_budget() {
        assert_eq!(ScreeningAccuracy::default(), ScreeningAccuracy::Standard);
        assert_eq!(ScreeningAccuracy::Exact.fraction(), 0.0);
        assert_eq!(ScreeningAccuracy::Standard.fraction(), 0.1);
        assert_eq!(ScreeningAccuracy::Fast.fraction(), 0.5);

        for acc in [
            ScreeningAccuracy::Exact,
            ScreeningAccuracy::Standard,
            ScreeningAccuracy::Fast,
        ] {
            assert_eq!(ScreeningAccuracy::parse(acc.as_str()), Some(acc));
        }
        assert_eq!(
            ScreeningAccuracy::parse("  FAST "),
            Some(ScreeningAccuracy::Fast)
        );
        assert_eq!(ScreeningAccuracy::parse("bogus"), None);

        assert!(
            (screening_budget(ScreeningAccuracy::Standard, ProbeKind::Density) - 1e-6).abs()
                < 1e-18
        );
        assert_eq!(
            screening_budget(ScreeningAccuracy::Exact, ProbeKind::Esp),
            0.0
        );
        assert!(
            (screening_budget(ScreeningAccuracy::Standard, ProbeKind::Orbital) - 2e-6).abs()
                < 1e-18
        );
        assert_eq!(
            screening_budget(ScreeningAccuracy::Fast, ProbeKind::Esp),
            1e-4
        );
    }

    #[test]
    fn shell_region_bound_dominates_sampled_values() {
        let shells = [
            s_diffuse(0.01),
            s_tight(1e5),
            d_pure(0.8),
            f_cart(0.5),
            i_pure(0.3),
            Shell::new(
                [0.0, 0.0, 0.0],
                3,
                true,
                ShellConvention::MoldenFlipFg,
                vec![0.15, 1.2],
                &[0.6, -0.4],
                true,
                false,
            ),
            make_shell([0.0, 0.0, 0.0], 4, false, ShellConvention::MoldenStandard, 0.35),
        ];
        for sh in &shells {
            for d in [0.0, 0.2, 1.0, 3.0, 8.0] {
                let sampled = max_sum_abs_phi_on_shell_of_radius_ge(sh, d);
                let bound = shell_region_bound(sh, d);
                assert!(
                    bound >= sampled,
                    "bound {bound} < sampled {sampled} for l={} pure={} conv={:?} d={d}",
                    sh.l,
                    sh.pure,
                    sh.convention
                );
            }
        }
    }

    #[test]
    fn angular_sum_max_cached_and_covers_all_supported_shells() {
        let alt_dirs = fibonacci_sphere(3_333);
        let mut buf = [0.0_f64; 28];
        for conv in [
            ShellConvention::Fchk,
            ShellConvention::MoldenStandard,
            ShellConvention::MoldenFlipFg,
        ] {
            for l in 0..=6usize {
                for pure in [true, false] {
                    let k = angular_sum_max(l, pure, conv);
                    let k2 = angular_sum_max(l, pure, conv);
                    assert_eq!(k, k2);
                    assert!(k.is_finite() && k > 0.0);
                    let nbf = crate::chem::basis::shell_nbf(l as u8, pure);
                    let mut best = 0.0_f64;
                    for u in &alt_dirs {
                        eval_angular(l as u8, pure, conv, u[0], u[1], u[2], 1.0, &mut buf[..nbf]);
                        let s: f64 = buf[..nbf].iter().map(|v| v.abs()).sum();
                        if s > best {
                            best = s;
                        }
                    }
                    assert!(k >= best, "l={l} pure={pure} conv={conv:?}: {k} < {best}");
                }
            }
        }
    }

    #[test]
    fn radial_bound_is_exponent_aware_and_flat_inside_peak() {
        assert!(
            shell_region_bound(&s_tight(1e5), 1.0) < 1e-30
                && shell_region_bound(&s_diffuse(0.01), 1.0) > 1e-2
        );
        let dsh = d_pure(0.8);
        let d_peak = (2.0_f64 / (2.0 * 0.8)).sqrt();
        let b0 = radial_bound(&dsh, 0.0);
        let b_mid = radial_bound(&dsh, 0.5 * d_peak);
        let b_after = radial_bound(&dsh, d_peak + 1.0);
        assert!((b0 - b_mid).abs() < 1e-15);
        assert!(b_after < b0);
        let zero_sh = Shell {
            center: [0.0; 3],
            l: 1,
            pure: false,
            convention: ShellConvention::Fchk,
            exps: vec![0.5],
            norm_coefs: vec![0.0],
            cutoff_r2: 4.0,
        };
        assert_eq!(radial_bound(&zero_sh, 0.0), 0.0);
    }

    #[test]
    fn aabb_min_distance_handles_inside_face_edge_and_corner() {
        let lo = [-1.0, -2.0, -3.0];
        let hi = [1.0, 2.0, 3.0];
        assert_eq!(aabb_min_distance([0.0, 0.5, -1.0], lo, hi), 0.0);
        assert_eq!(aabb_min_distance([1.0, 0.0, 0.0], lo, hi), 0.0);
        assert!((aabb_min_distance([4.0, 0.0, 0.0], lo, hi) - 3.0).abs() < 1e-12);
        assert!((aabb_min_distance([4.0, 6.0, 0.0], lo, hi) - 5.0).abs() < 1e-12);
        assert!(
            (aabb_min_distance([-2.0, 4.0, 5.0], lo, hi) - (1.0_f64 + 4.0 + 4.0).sqrt()).abs()
                < 1e-12
        );
    }

    #[test]
    fn contribution_bounds_and_shell_pair_pmax_match_definitions() {
        let wf = sample_wf();
        let n_sh = wf.shells.len();
        let nbf = wf.nbf;

        let g_mo = mo_shell_coeffs(&wf, 0);
        assert_eq!(g_mo.len(), n_sh);
        assert!((g_mo[0] as f64 - 0.7).abs() < 1e-6);
        assert!((g_mo[1] as f64 - 0.55).abs() < 1e-6);
        assert!((g_mo[2] as f64 - 0.4).abs() < 1e-6);
        assert!(g_mo[0] as f64 >= 0.7 && g_mo[1] as f64 >= 0.55 && g_mo[2] as f64 >= 0.4);
        assert_eq!(mo_shell_coeffs(&wf, 99), vec![0.0; n_sh]);

        let s0: Vec<f64> = wf.shells.iter().map(|sh| shell_region_bound(sh, 0.0)).collect();
        let occ = &[(0, 2.0), (1, -1.0), (99, 5.0)];
        let g_orb = orbital_density_shell_coeffs(&wf, occ);
        let t0 = 0.7 * s0[0] + 0.55 * s0[1] + 0.4 * s0[2];
        let t1 = 0.2 * s0[0] + 0.8 * s0[1] + 0.6 * s0[2];
        let expected_orb = [
            2.0 * (2.0 * 0.7 * t0 + 1.0 * 0.2 * t1),
            2.0 * (2.0 * 0.55 * t0 + 1.0 * 0.8 * t1),
            2.0 * (2.0 * 0.4 * t0 + 1.0 * 0.6 * t1),
        ];
        for a in 0..n_sh {
            let diff = g_orb[a] as f64 - expected_orb[a];
            assert!(diff >= 0.0 && diff <= expected_orb[a] * 1e-6 + 1e-7);
        }

        let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
        let set_p = |tri: &mut [f64], mu: usize, nu: usize, v: f64| {
            let (hi, lo) = if mu >= nu { (mu, nu) } else { (nu, mu) };
            tri[hi * (hi + 1) / 2 + lo] = v;
        };
        set_p(&mut tri, 0, 0, 0.5);
        set_p(&mut tri, 2, 0, -0.3);
        set_p(&mut tri, 3, 1, 0.25);
        set_p(&mut tri, 7, 2, -0.9);
        set_p(&mut tri, 8, 4, 0.125);

        let pmax = shell_pair_pmax(&wf, &tri);
        assert_eq!(pmax.len(), n_sh * (n_sh + 1) / 2);
        let expected_pmax = [0.5_f64, 0.3, 0.25, 0.0, 0.9, 0.125];
        for (got, exp) in pmax.iter().zip(expected_pmax) {
            assert!(*got as f64 >= exp && (*got as f64 - exp) <= exp * 1e-6 + 1e-7);
        }

        let g_mat = matrix_shell_coeffs(&wf, &pmax);
        assert_eq!(g_mat.len(), n_sh);
        for (a, &ga) in g_mat.iter().enumerate() {
            let mut exp_ga = 0.0_f64;
            for (b, &sb) in s0.iter().enumerate() {
                let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
                let sym = if a == b { 1.0 } else { 2.0 };
                exp_ga += sym * (pmax[hi * (hi + 1) / 2 + lo] as f64) * sb;
            }
            let diff = ga as f64 - exp_ga;
            assert!(diff >= 0.0 && diff <= exp_ga * 1e-6 + 1e-7);
        }
    }

    #[test]
    fn slab_candidates_filters_far_shells_and_handles_skewed_and_empty_slabs() {
        let shells = vec![
            make_shell([0.0, 0.0, 0.0], 0, true, ShellConvention::Fchk, 2.0),
            make_shell([20.0, 0.0, 0.0], 0, true, ShellConvention::Fchk, 2.0),
            make_shell([10.0, 0.0, 0.0], 0, true, ShellConvention::Fchk, 0.01),
        ];
        let wf = Wavefunction {
            atoms: Vec::new(),
            coords_bohr: Vec::new(),
            nuclear_charges: Vec::new(),
            shells,
            nbf: 3,
            n_alpha: 0,
            n_beta: 0,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: Vec::new(),
        };
        let g = vec![1.0_f32, 1.0, 1.0];
        let ortho = GridSpec {
            origin: [-1.0, -1.0, -1.0],
            axes: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
            dims: [6, 5, 5],
        };
        assert_eq!(slab_candidates(&wf, &g, &ortho, 0..4, 1e-6), vec![0, 2]);
        assert!(slab_candidates(&wf, &g, &ortho, 2..2, 1e-6).is_empty());
        assert!(slab_candidates(&wf, &g, &ortho, 10..12, 1e-6).is_empty());
        let empty = GridSpec { dims: [0, 5, 5], ..ortho };
        assert!(slab_candidates(&wf, &g, &empty, 0..1, 1e-6).is_empty());

        // Skewed grid whose far corner reaches close to [4.0, 4.0, 0.0].
        let skewed = GridSpec {
            origin: [0.0, 0.0, 0.0],
            axes: [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dims: [4, 2, 2],
        };
        let skew_wf = Wavefunction {
            shells: vec![
                make_shell([2.5, 3.5, 0.5], 0, true, ShellConvention::Fchk, 5.0),
                make_shell([30.0, 0.0, 0.0], 0, true, ShellConvention::Fchk, 5.0),
            ],
            nbf: 2,
            ..wf
        };
        assert_eq!(
            slab_candidates(&skew_wf, &[1.0, 1.0], &skewed, 2..4, 1e-6),
            vec![0]
        );
    }

    #[test]
    fn non_finite_shell_bounds_do_not_poison_with_nan() {
        assert_eq!(f64_to_f32_up(f64::NAN), f32::INFINITY);

        let shells = vec![
            make_shell([0.0, 0.0, 0.0], 0, true, ShellConvention::Fchk, 1.0),
            // Unsupported l = 7 shell yields S_1(d) = +inf.
            Shell {
                center: [10.0, 0.0, 0.0],
                l: 7,
                pure: true,
                convention: ShellConvention::Fchk,
                exps: vec![0.5],
                norm_coefs: vec![1.0],
                cutoff_r2: 16.0,
            },
            make_shell([20.0, 0.0, 0.0], 0, true, ShellConvention::Fchk, 1.0),
            // Degenerate alpha = 0, l = 1 shell also yields S_3(d) = +inf.
            Shell {
                center: [15.0, 0.0, 0.0],
                l: 1,
                pure: false,
                convention: ShellConvention::Fchk,
                exps: vec![0.0],
                norm_coefs: vec![1.0],
                cutoff_r2: 16.0,
            },
        ];
        // nbf = 1 + 15 + 1 + 3 = 20
        let nbf: usize = shells.iter().map(Shell::nbf).sum();
        assert_eq!(nbf, 20);
        let mut c0 = vec![0.0_f64; nbf];
        c0[0] = 0.5;
        c0[1] = 0.25; // couples orbital 0 to l = 7 shell 1
        let mut c1 = vec![0.0_f64; nbf];
        c1[0] = 0.3; // shells 1, 2, 3 are exact zero in orbital 1

        let wf = Wavefunction {
            atoms: Vec::new(),
            coords_bohr: Vec::new(),
            nuclear_charges: Vec::new(),
            shells,
            nbf,
            n_alpha: 1,
            n_beta: 1,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: vec![
                Orbital {
                    index_1based: 1,
                    energy_eh: -0.5,
                    occ: 2.0,
                    spin: Spin::Alpha,
                    sym: "A".into(),
                    coefs: c0,
                },
                Orbital {
                    index_1based: 2,
                    energy_eh: -0.2,
                    occ: 1.0,
                    spin: Spin::Alpha,
                    sym: "A".into(),
                    coefs: c1,
                },
            ],
            densities: Vec::new(),
        };

        // Orbital 1 alone has zero weight on both +inf shells; shell 0 stays finite, zeros stay 0.
        let g_orb_only1 = orbital_density_shell_coeffs(&wf, &[(1, 2.0)]);
        assert!(g_orb_only1.iter().all(|v| !v.is_nan()));
        assert!(g_orb_only1[0].is_finite() && g_orb_only1[0] > 0.0);
        assert_eq!(g_orb_only1[1], 0.0);
        assert_eq!(g_orb_only1[2], 0.0);
        assert_eq!(g_orb_only1[3], 0.0);

        // Combining orbital 0 (coupled to l=7), orbital 1, and a zero-weight entry.
        let g_orb = orbital_density_shell_coeffs(&wf, &[(0, 2.0), (1, 1.0), (0, 0.0)]);
        assert!(g_orb.iter().all(|v| !v.is_nan()));
        assert_eq!(g_orb[0], f32::INFINITY);
        assert_eq!(g_orb[1], f32::INFINITY);
        assert_eq!(g_orb[2], 0.0);
        assert_eq!(g_orb[3], 0.0);

        let mut tri = vec![0.0_f64; nbf * (nbf + 1) / 2];
        let set_p = |tri: &mut [f64], mu: usize, nu: usize, v: f64| {
            let (hi, lo) = if mu >= nu { (mu, nu) } else { (nu, mu) };
            tri[hi * (hi + 1) / 2 + lo] = v;
        };
        set_p(&mut tri, 0, 0, 0.4);
        set_p(&mut tri, 1, 0, 0.1); // couples shell 0 to l = 7 shell 1
        set_p(&mut tri, 17, 0, 0.05); // couples shell 0 to alpha = 0 shell 3
        let pmax = shell_pair_pmax(&wf, &tri);
        let g_mat = matrix_shell_coeffs(&wf, &pmax);
        assert!(g_mat.iter().all(|v| !v.is_nan()));
        assert_eq!(g_mat[0], f32::INFINITY);
        assert!(g_mat[1].is_finite() && g_mat[1] > 0.0);
        assert_eq!(g_mat[2], 0.0);
        assert!(g_mat[3].is_finite() && g_mat[3] > 0.0);

        let spec = GridSpec {
            origin: [-1.0, -1.0, -1.0],
            axes: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
            dims: [4, 4, 4],
        };
        assert_eq!(slab_candidates(&wf, &g_orb, &spec, 0..2, 1e-6), vec![0, 1]);
        assert_eq!(
            slab_candidates(&wf, &g_mat, &spec, 0..2, 1e-6),
            vec![0, 1, 3]
        );
    }
}
