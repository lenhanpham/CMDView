//! Gaussian basis sets, Cartesian and pure real solid harmonics (s through g),
//! contraction normalization, and analytic overlap matrix `S`.

use crate::chem::Atom;
use std::f64::consts::PI;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Spin {
    Alpha,
    Beta,
}

impl Spin {
    pub(crate) fn tag(self) -> &'static str {
        match self {
            Spin::Alpha => "a",
            Spin::Beta => "b",
        }
    }
}

/// Angular ordering & normalization variant for a shell.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ShellConvention {
    /// Standard formatted-checkpoint ordering & normalization (Cartesian d/f/g normalized per component).
    Fchk,
    /// Molden ordering (standard signs).
    MoldenStandard,
    /// Molden ordering with flipped f(+-3) and g(+-3, +-4) signs.
    MoldenFlipFg,
}

/// One contracted Gaussian shell centered at `center` (in Bohr).
#[derive(Clone, Debug)]
pub(crate) struct Shell {
    pub(crate) center: [f64; 3],
    pub(crate) l: u8,
    pub(crate) pure: bool,
    pub(crate) convention: ShellConvention,
    /// Primitive Gaussian exponents (Bohr^-2).
    pub(crate) exps: Vec<f64>,
    /// Effective contraction coefficients already multiplied by axial primitive normalization
    /// `N_axial(alpha, l)` and contracted-shell normalization.
    pub(crate) norm_coefs: Vec<f64>,
    /// Precomputed screening cutoff radius squared (Bohr^2) beyond which `|radial(r)| < 1e-8`.
    pub(crate) cutoff_r2: f64,
}

/// One Cartesian monomial term `coeff * x^lx * y^ly * z^lz` inside a basis function.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CartTerm {
    pub(crate) lx: u8,
    pub(crate) ly: u8,
    pub(crate) lz: u8,
    pub(crate) coeff: f64,
}

impl Shell {
    /// Build a shell from raw contraction coefficients `raw_coefs`.
    /// When `apply_prim_norm` is true, multiplies each primitive by `N_axial(alpha, l)`.
    /// When `renorm_contracted` is true, scales the contracted axial Gaussian to unit L2 norm.
    pub(crate) fn new(
        center: [f64; 3],
        l: u8,
        pure: bool,
        convention: ShellConvention,
        exps: Vec<f64>,
        raw_coefs: &[f64],
        apply_prim_norm: bool,
        renorm_contracted: bool,
    ) -> Self {
        let mut norm_coefs: Vec<f64> = exps
            .iter()
            .zip(raw_coefs.iter())
            .map(|(&a, &c)| {
                if apply_prim_norm {
                    c * prim_norm_axial(a, l)
                } else {
                    c
                }
            })
            .collect();

        if renorm_contracted && !norm_coefs.is_empty() {
            let s = contracted_axial_self_overlap(&exps, &norm_coefs, l);
            if s > 1e-24 {
                let inv_sqrt = 1.0 / s.sqrt();
                for c in &mut norm_coefs {
                    *c *= inv_sqrt;
                }
            }
        }

        let cutoff_r2 = compute_shell_cutoff_r2(&exps, &norm_coefs, l);
        Self {
            center,
            l,
            pure,
            convention,
            exps,
            norm_coefs,
            cutoff_r2,
        }
    }

    /// Number of basis functions in this shell.
    pub(crate) fn nbf(&self) -> usize {
        shell_nbf(self.l, self.pure)
    }

    /// Evaluate the shell's radial part `sum_p norm_coefs[p] * exp(-exps[p] * r2)`.
    #[inline]
    pub(crate) fn eval_radial(&self, r2: f64) -> f64 {
        let mut sum = 0.0;
        for (&a, &c) in self.exps.iter().zip(&self.norm_coefs) {
            let arg = a * r2;
            if arg < 40.0 {
                sum += c * (-arg).exp();
            }
        }
        sum
    }

    /// Evaluate all basis functions of this shell at displacement `(dx, dy, dz)` from `center`
    /// and write them into `out` (length >= `self.nbf()`).
    #[inline]
    pub(crate) fn eval_values(&self, dx: f64, dy: f64, dz: f64, r2: f64, out: &mut [f64]) {
        let rad = self.eval_radial(r2);
        if rad == 0.0 {
            for v in out.iter_mut().take(self.nbf()) {
                *v = 0.0;
            }
            return;
        }
        eval_angular(self.l, self.pure, self.convention, dx, dy, dz, rad, out);
    }

    /// Expand each basis function of this shell as a small list of Cartesian monomial terms
    /// (relative to `N_axial(alpha, l)`). Used for exact overlap and Coulomb/ESP integrals.
    pub(crate) fn basis_cart_terms(&self) -> Vec<Vec<CartTerm>> {
        shell_cart_terms(self.l, self.pure, self.convention)
    }
}

/// One molecular orbital.
#[derive(Clone, Debug)]
pub(crate) struct Orbital {
    pub(crate) index_1based: usize,
    pub(crate) energy_eh: f64,
    pub(crate) occ: f64,
    pub(crate) spin: Spin,
    pub(crate) sym: String,
    pub(crate) coefs: Vec<f64>,
}

/// Packed lower-triangle density matrix (`nbf * (nbf + 1) / 2` entries: `idx(i, j) = i*(i+1)/2 + j` for `i >= j`).
#[derive(Clone, Debug)]
pub(crate) struct DensityMatrix {
    pub(crate) label: String,
    pub(crate) is_spin: bool,
    pub(crate) lower_tri: Vec<f64>,
}

/// Complete molecular wavefunction loaded from `.fchk`/`.fch` or `.molden`.
#[derive(Clone, Debug)]
pub(crate) struct Wavefunction {
    pub(crate) atoms: Vec<Atom>,
    /// Atomic coordinates in Bohr (matching `Shell.center`).
    pub(crate) coords_bohr: Vec<[f64; 3]>,
    /// Nuclear charges (effective nuclear charges if ECPs are used, otherwise atomic numbers).
    pub(crate) nuclear_charges: Vec<f64>,
    pub(crate) shells: Vec<Shell>,
    pub(crate) nbf: usize,
    pub(crate) n_alpha: usize,
    pub(crate) n_beta: usize,
    pub(crate) unrestricted: bool,
    pub(crate) orbitals: Vec<Orbital>,
    pub(crate) densities: Vec<DensityMatrix>,
}

impl Wavefunction {
    /// Index of the Alpha HOMO in `self.orbitals`, if present.
    pub(crate) fn alpha_homo_index(&self) -> Option<usize> {
        // Prefer highest occupied orbital with occ > 0.25, fallback to n_alpha - 1
        let mut best = None;
        for (i, o) in self.orbitals.iter().enumerate() {
            if o.spin == Spin::Alpha && o.occ > 0.25 {
                best = Some(i);
            }
        }
        best.or_else(|| {
            if self.n_alpha > 0 {
                self.orbitals
                    .iter()
                    .enumerate()
                    .filter(|(_, o)| o.spin == Spin::Alpha)
                    .nth(self.n_alpha - 1)
                    .map(|(i, _)| i)
            } else {
                None
            }
        })
    }

    /// Build or retrieve the Total SCF (or total occupied orbital) density matrix in lower-triangular form.
    pub(crate) fn total_density_lower_tri(&self) -> Vec<f64> {
        if let Some(dm) = self
            .densities
            .iter()
            .find(|d| !d.is_spin && d.label.to_ascii_lowercase().contains("scf"))
        {
            return dm.lower_tri.clone();
        }
        if let Some(dm) = self.densities.iter().find(|d| !d.is_spin) {
            return dm.lower_tri.clone();
        }
        self.density_from_orbitals(false)
    }

    /// Build lower-triangular density matrix `P_ij = sum_k occ_k * C_{ik} * C_{jk}` from occupied orbitals.
    /// If `spin_diff` is true, computes `P_alpha - P_beta`.
    pub(crate) fn density_from_orbitals(&self, spin_diff: bool) -> Vec<f64> {
        let n = self.nbf;
        let mut tri = vec![0.0f64; n * (n + 1) / 2];
        for mo in &self.orbitals {
            if mo.occ.abs() < 1e-10 || mo.coefs.len() != n {
                continue;
            }
            let w = if spin_diff {
                match mo.spin {
                    Spin::Alpha => mo.occ,
                    Spin::Beta => -mo.occ,
                }
            } else {
                mo.occ
            };
            for i in 0..n {
                let ci = mo.coefs[i] * w;
                if ci.abs() < 1e-14 {
                    continue;
                }
                let row = i * (i + 1) / 2;
                for j in 0..=i {
                    tri[row + j] += ci * mo.coefs[j];
                }
            }
        }
        tri
    }

    /// Whether spin density is meaningful (unrestricted or explicit spin density matrix present).
    pub(crate) fn has_spin_density(&self) -> bool {
        self.unrestricted
            || self.n_alpha != self.n_beta
            || self.densities.iter().any(|d| d.is_spin)
    }
}

#[inline]
pub(crate) fn shell_nbf(l: u8, pure: bool) -> usize {
    let li = l as usize;
    if pure && l >= 2 {
        2 * li + 1
    } else {
        (li + 1) * (li + 2) / 2
    }
}

#[inline]
pub(crate) fn double_factorial(n: i32) -> f64 {
    if n <= 1 {
        return 1.0;
    }
    let mut r = 1.0;
    let mut k = n;
    while k > 1 {
        r *= k as f64;
        k -= 2;
    }
    r
}

/// Axial primitive normalization `N_axial(alpha, l) = (2*alpha/pi)^(3/4) * (4*alpha)^(l/2) / sqrt((2l-1)!!)`.
#[inline]
pub(crate) fn prim_norm_axial(alpha: f64, l: u8) -> f64 {
    let pref = (2.0 * alpha / PI).powf(0.75);
    let ang = (4.0 * alpha).powf(0.5 * l as f64) / double_factorial(2 * l as i32 - 1).sqrt();
    pref * ang
}

/// Self-overlap `<chi_axial | chi_axial>` of a contracted axial Gaussian whose coefficients already
/// include `prim_norm_axial` (or whatever scaling was applied).
pub(crate) fn contracted_axial_self_overlap(exps: &[f64], coefs: &[f64], l: u8) -> f64 {
    let df = double_factorial(2 * l as i32 - 1);
    let mut sum = 0.0;
    for i in 0..exps.len() {
        for j in 0..exps.len() {
            let g = exps[i] + exps[j];
            let s_ij = (PI / g).powf(1.5) * df / (2.0 * g).powi(l as i32);
            sum += coefs[i] * coefs[j] * s_ij;
        }
    }
    sum
}

/// Conservative cutoff radius squared (Bohr^2) where the shell radial amplitude falls below `1e-7`.
fn compute_shell_cutoff_r2(exps: &[f64], norm_coefs: &[f64], l: u8) -> f64 {
    let mut max_r2 = 4.0f64;
    let l_f = l as f64;
    for (&a, &c) in exps.iter().zip(norm_coefs) {
        let ca = c.abs();
        if a <= 1e-12 || ca <= 1e-15 {
            continue;
        }
        // Solve |c| * r^l * exp(-a*r^2) = 1e-7 via 3 fixed-point steps
        let target = 1e-7_f64;
        let mut r = ((ca / target).max(1.0).ln() / a).sqrt().max(1.0);
        for _ in 0..4 {
            let val = (ca * r.powf(l_f) / target).max(1.0);
            r = (val.ln() / a).sqrt().max(1.0);
        }
        let r2 = (r + 0.5) * (r + 0.5);
        if r2 > max_r2 {
            max_r2 = r2;
        }
    }
    max_r2.min(2500.0)
}

/// Cartesian component normalization ratio `sqrt((2L-1)!! / ((2lx-1)!! (2ly-1)!! (2lz-1)!!))`.
#[inline]
fn cart_rel_norm(l: u8, lx: u8, ly: u8, lz: u8) -> f64 {
    let num = double_factorial(2 * l as i32 - 1);
    let den = double_factorial(2 * lx as i32 - 1)
        * double_factorial(2 * ly as i32 - 1)
        * double_factorial(2 * lz as i32 - 1);
    (num / den).sqrt()
}

/// Exact Cartesian monomial lists for each basis function in a shell (relative to `N_axial(alpha, l)`).
pub(crate) fn shell_cart_terms(l: u8, pure: bool, conv: ShellConvention) -> Vec<Vec<CartTerm>> {
    let t = |lx, ly, lz, coeff| CartTerm { lx, ly, lz, coeff };
    match (l, pure) {
        (0, _) => vec![vec![t(0, 0, 0, 1.0)]],
        (1, _) => vec![
            vec![t(1, 0, 0, 1.0)],
            vec![t(0, 1, 0, 1.0)],
            vec![t(0, 0, 1, 1.0)],
        ],
        (2, true) => {
            let s3 = 3.0_f64.sqrt();
            vec![
                // d0 = 0.5*(2z^2 - x^2 - y^2)
                vec![t(0, 0, 2, 1.0), t(2, 0, 0, -0.5), t(0, 2, 0, -0.5)],
                // d+1 = sqrt(3)*xz
                vec![t(1, 0, 1, s3)],
                // d-1 = sqrt(3)*yz
                vec![t(0, 1, 1, s3)],
                // d+2 = 0.5*sqrt(3)*(x^2 - y^2)
                vec![t(2, 0, 0, 0.5 * s3), t(0, 2, 0, -0.5 * s3)],
                // d-2 = sqrt(3)*xy
                vec![t(1, 1, 0, s3)],
            ]
        }
        (2, false) => {
            // xx, yy, zz, xy, xz, yz (same order in Fchk and Molden)
            let comps = [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)];
            comps
                .iter()
                .map(|&(lx, ly, lz)| vec![t(lx, ly, lz, cart_rel_norm(2, lx, ly, lz))])
                .collect()
        }
        (3, true) => {
            let s6_4 = 6.0_f64.sqrt() * 0.25;
            let s15_2 = 15.0_f64.sqrt() * 0.5;
            let s15 = 15.0_f64.sqrt();
            let fg_sign = if conv == ShellConvention::MoldenFlipFg {
                -1.0
            } else {
                1.0
            };
            let s10_4 = 10.0_f64.sqrt() * 0.25 * fg_sign;
            vec![
                // f0 = 0.5*z*(2z^2 - 3x^2 - 3y^2)
                vec![t(0, 0, 3, 1.0), t(2, 0, 1, -1.5), t(0, 2, 1, -1.5)],
                // f+1 = sqrt(6)/4 * x*(4z^2 - x^2 - y^2)
                vec![
                    t(1, 0, 2, 4.0 * s6_4),
                    t(3, 0, 0, -s6_4),
                    t(1, 2, 0, -s6_4),
                ],
                // f-1 = sqrt(6)/4 * y*(4z^2 - x^2 - y^2)
                vec![
                    t(0, 1, 2, 4.0 * s6_4),
                    t(2, 1, 0, -s6_4),
                    t(0, 3, 0, -s6_4),
                ],
                // f+2 = sqrt(15)/2 * z*(x^2 - y^2)
                vec![t(2, 0, 1, s15_2), t(0, 2, 1, -s15_2)],
                // f-2 = sqrt(15)*xyz
                vec![t(1, 1, 1, s15)],
                // f+3 = sqrt(10)/4 * x*(x^2 - 3y^2)
                vec![t(3, 0, 0, s10_4), t(1, 2, 0, -3.0 * s10_4)],
                // f-3 = sqrt(10)/4 * y*(3x^2 - y^2)
                vec![t(2, 1, 0, 3.0 * s10_4), t(0, 3, 0, -s10_4)],
            ]
        }
        (3, false) => {
            // Fchk: xxx, yyy, zzz, xyy, xxy, xxz, xzz, yzz, yyz, xyz
            // Molden: xxx, yyy, zzz, xyy, xxy, xxz, xzz, yzz, yyz, xyz (standard)
            let comps = [
                (3, 0, 0),
                (0, 3, 0),
                (0, 0, 3),
                (1, 2, 0),
                (2, 1, 0),
                (2, 0, 1),
                (1, 0, 2),
                (0, 1, 2),
                (0, 2, 1),
                (1, 1, 1),
            ];
            comps
                .iter()
                .map(|&(lx, ly, lz)| vec![t(lx, ly, lz, cart_rel_norm(3, lx, ly, lz))])
                .collect()
        }
        (4, true) => {
            let fg_sign = if conv == ShellConvention::MoldenFlipFg {
                -1.0
            } else {
                1.0
            };
            let s10_4 = 10.0_f64.sqrt() * 0.25;
            let s5_4 = 5.0_f64.sqrt() * 0.25;
            let s5_2 = 5.0_f64.sqrt() * 0.5;
            let s70_4 = 70.0_f64.sqrt() * 0.25 * fg_sign;
            let s35_8 = 35.0_f64.sqrt() * 0.125 * fg_sign;
            let s35_2 = 35.0_f64.sqrt() * 0.5 * fg_sign;
            vec![
                // g0 = 1/8*(8z^4 - 24z^2(x^2+y^2) + 3(x^4 + 2x^2y^2 + y^4))
                vec![
                    t(0, 0, 4, 1.0),
                    t(2, 0, 2, -3.0),
                    t(0, 2, 2, -3.0),
                    t(4, 0, 0, 0.375),
                    t(2, 2, 0, 0.75),
                    t(0, 4, 0, 0.375),
                ],
                // g+1 = sqrt(10)/4 * xz*(4z^2 - 3x^2 - 3y^2)
                vec![
                    t(1, 0, 3, 4.0 * s10_4),
                    t(3, 0, 1, -3.0 * s10_4),
                    t(1, 2, 1, -3.0 * s10_4),
                ],
                // g-1 = sqrt(10)/4 * yz*(4z^2 - 3x^2 - 3y^2)
                vec![
                    t(0, 1, 3, 4.0 * s10_4),
                    t(2, 1, 1, -3.0 * s10_4),
                    t(0, 3, 1, -3.0 * s10_4),
                ],
                // g+2 = sqrt(5)/4 * (x^2 - y^2)*(6z^2 - x^2 - y^2)
                vec![
                    t(2, 0, 2, 6.0 * s5_4),
                    t(0, 2, 2, -6.0 * s5_4),
                    t(4, 0, 0, -s5_4),
                    t(0, 4, 0, s5_4),
                ],
                // g-2 = sqrt(5)/2 * xy*(6z^2 - x^2 - y^2)
                vec![
                    t(1, 1, 2, 6.0 * s5_2),
                    t(3, 1, 0, -s5_2),
                    t(1, 3, 0, -s5_2),
                ],
                // g+3 = sqrt(70)/4 * xz*(x^2 - 3y^2)
                vec![t(3, 0, 1, s70_4), t(1, 2, 1, -3.0 * s70_4)],
                // g-3 = sqrt(70)/4 * yz*(3x^2 - y^2)
                vec![t(2, 1, 1, 3.0 * s70_4), t(0, 3, 1, -s70_4)],
                // g+4 = sqrt(35)/8 * (x^4 - 6x^2y^2 + y^4)
                vec![
                    t(4, 0, 0, s35_8),
                    t(2, 2, 0, -6.0 * s35_8),
                    t(0, 4, 0, s35_8),
                ],
                // g-4 = sqrt(35)/2 * xy*(x^2 - y^2)
                vec![t(3, 1, 0, s35_2), t(1, 3, 0, -s35_2)],
            ]
        }
        (4, false) => {
            let comps = match conv {
                ShellConvention::Fchk => [
                    (0, 0, 4),
                    (0, 1, 3),
                    (0, 2, 2),
                    (0, 3, 1),
                    (0, 4, 0),
                    (1, 0, 3),
                    (1, 1, 2),
                    (1, 2, 1),
                    (1, 3, 0),
                    (2, 0, 2),
                    (2, 1, 1),
                    (2, 2, 0),
                    (3, 0, 1),
                    (3, 1, 0),
                    (4, 0, 0),
                ],
                ShellConvention::MoldenStandard | ShellConvention::MoldenFlipFg => [
                    (4, 0, 0),
                    (0, 4, 0),
                    (0, 0, 4),
                    (3, 1, 0),
                    (3, 0, 1),
                    (1, 3, 0),
                    (0, 3, 1),
                    (1, 0, 3),
                    (0, 1, 3),
                    (2, 2, 0),
                    (2, 0, 2),
                    (0, 2, 2),
                    (2, 1, 1),
                    (1, 2, 1),
                    (1, 1, 2),
                ],
            };
            comps
                .iter()
                .map(|&(lx, ly, lz)| vec![t(lx, ly, lz, cart_rel_norm(4, lx, ly, lz))])
                .collect()
        }
        _ => vec![vec![t(0, 0, 0, 1.0)]],
    }
}

/// Fast direct angular evaluation multiplied by radial value `rad`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_angular(
    l: u8,
    pure: bool,
    conv: ShellConvention,
    x: f64,
    y: f64,
    z: f64,
    rad: f64,
    out: &mut [f64],
) {
    match (l, pure) {
        (0, _) => {
            out[0] = rad;
        }
        (1, _) => {
            out[0] = x * rad;
            out[1] = y * rad;
            out[2] = z * rad;
        }
        (2, true) => {
            let xx = x * x;
            let yy = y * y;
            let zz = z * z;
            const S3: f64 = 1.732_050_807_568_877_2;
            out[0] = (zz - 0.5 * (xx + yy)) * rad;
            out[1] = S3 * x * z * rad;
            out[2] = S3 * y * z * rad;
            out[3] = 0.5 * S3 * (xx - yy) * rad;
            out[4] = S3 * x * y * rad;
        }
        (2, false) => {
            const S3: f64 = 1.732_050_807_568_877_2;
            out[0] = x * x * rad;
            out[1] = y * y * rad;
            out[2] = z * z * rad;
            out[3] = S3 * x * y * rad;
            out[4] = S3 * x * z * rad;
            out[5] = S3 * y * z * rad;
        }
        (3, true) => {
            let xx = x * x;
            let yy = y * y;
            let zz = z * z;
            const S6_4: f64 = 0.612_372_435_695_794_5;
            const S15_2: f64 = 1.936_491_673_103_708_5;
            const S15: f64 = 3.872_983_346_207_417;
            let fg_sign = if conv == ShellConvention::MoldenFlipFg {
                -1.0
            } else {
                1.0
            };
            let s10_4 = 0.790_569_415_042_094_9 * fg_sign;
            let rxy2 = xx + yy;
            out[0] = z * (zz - 1.5 * rxy2) * rad;
            out[1] = S6_4 * x * (4.0 * zz - rxy2) * rad;
            out[2] = S6_4 * y * (4.0 * zz - rxy2) * rad;
            out[3] = S15_2 * z * (xx - yy) * rad;
            out[4] = S15 * x * y * z * rad;
            out[5] = s10_4 * x * (xx - 3.0 * yy) * rad;
            out[6] = s10_4 * y * (3.0 * xx - yy) * rad;
        }
        (3, false) => {
            let xx = x * x;
            let yy = y * y;
            let zz = z * z;
            const S5: f64 = 2.236_067_977_499_79;
            const S15: f64 = 3.872_983_346_207_417;
            out[0] = x * xx * rad;
            out[1] = y * yy * rad;
            out[2] = z * zz * rad;
            out[3] = S5 * x * yy * rad;
            out[4] = S5 * xx * y * rad;
            out[5] = S5 * xx * z * rad;
            out[6] = S5 * x * zz * rad;
            out[7] = S5 * y * zz * rad;
            out[8] = S5 * yy * z * rad;
            out[9] = S15 * x * y * z * rad;
        }
        _ => {
            let terms = shell_cart_terms(l, pure, conv);
            for (idx, list) in terms.iter().enumerate() {
                let mut v = 0.0;
                for term in list {
                    v += term.coeff
                        * x.powi(term.lx as i32)
                        * y.powi(term.ly as i32)
                        * z.powi(term.lz as i32);
                }
                out[idx] = v * rad;
            }
        }
    }
}

/// 1D Gaussian overlap table `s[i][j]` for `0 <= i <= la`, `0 <= j <= lb` via Obara-Saika recursion.
#[inline]
fn overlap_1d(la: usize, lb: usize, pa: f64, pb: f64, gamma: f64) -> [[f64; 5]; 5] {
    let mut s = [[0.0f64; 5]; 5];
    let inv2g = 0.5 / gamma;
    s[0][0] = (PI / gamma).sqrt();
    for i in 0..la {
        s[i + 1][0] = pa * s[i][0] + if i > 0 { i as f64 * inv2g * s[i - 1][0] } else { 0.0 };
    }
    for j in 0..lb {
        for i in 0..=la {
            let mut v = pb * s[i][j];
            if i > 0 {
                v += i as f64 * inv2g * s[i - 1][j];
            }
            if j > 0 {
                v += j as f64 * inv2g * s[i][j - 1];
            }
            s[i][j + 1] = v;
        }
    }
    s
}

/// Compute the full symmetric analytic overlap matrix `S` (`nbf * nbf`, row-major) for `shells`.
pub(crate) fn compute_overlap_matrix(shells: &[Shell]) -> Vec<f64> {
    let mut offsets = Vec::with_capacity(shells.len());
    let mut terms_all = Vec::with_capacity(shells.len());
    let mut nbf = 0usize;
    for sh in shells {
        offsets.push(nbf);
        nbf += sh.nbf();
        terms_all.push(sh.basis_cart_terms());
    }
    let mut s_mat = vec![0.0f64; nbf * nbf];

    for sa in 0..shells.len() {
        let sha = &shells[sa];
        let off_a = offsets[sa];
        let la = sha.l as usize;
        let ta = &terms_all[sa];

        for sb in sa..shells.len() {
            let shb = &shells[sb];
            let off_b = offsets[sb];
            let lb = shb.l as usize;
            let tb = &terms_all[sb];

            let ab = [
                sha.center[0] - shb.center[0],
                sha.center[1] - shb.center[1],
                sha.center[2] - shb.center[2],
            ];
            let rab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

            // Accumulate contracted Cartesian overlap block for primitive pairs
            let mut block = vec![0.0f64; ta.len() * tb.len()];
            for (&ea, &ca) in sha.exps.iter().zip(&sha.norm_coefs) {
                for (&eb, &cb) in shb.exps.iter().zip(&shb.norm_coefs) {
                    let gamma = ea + eb;
                    let mu = ea * eb / gamma;
                    let arg = mu * rab2;
                    if arg > 42.0 {
                        continue;
                    }
                    let pref = ca * cb * (-arg).exp();
                    let p = [
                        (ea * sha.center[0] + eb * shb.center[0]) / gamma,
                        (ea * sha.center[1] + eb * shb.center[1]) / gamma,
                        (ea * sha.center[2] + eb * shb.center[2]) / gamma,
                    ];
                    let sx = overlap_1d(la, lb, p[0] - sha.center[0], p[0] - shb.center[0], gamma);
                    let sy = overlap_1d(la, lb, p[1] - sha.center[1], p[1] - shb.center[1], gamma);
                    let sz = overlap_1d(la, lb, p[2] - sha.center[2], p[2] - shb.center[2], gamma);

                    for (ia, list_a) in ta.iter().enumerate() {
                        for (ib, list_b) in tb.iter().enumerate() {
                            let mut val = 0.0;
                            for ca_t in list_a {
                                for cb_t in list_b {
                                    val += ca_t.coeff
                                        * cb_t.coeff
                                        * sx[ca_t.lx as usize][cb_t.lx as usize]
                                        * sy[ca_t.ly as usize][cb_t.ly as usize]
                                        * sz[ca_t.lz as usize][cb_t.lz as usize];
                                }
                            }
                            block[ia * tb.len() + ib] += pref * val;
                        }
                    }
                }
            }

            for ia in 0..ta.len() {
                for ib in 0..tb.len() {
                    let v = block[ia * tb.len() + ib];
                    s_mat[(off_a + ia) * nbf + (off_b + ib)] = v;
                    s_mat[(off_b + ib) * nbf + (off_a + ia)] = v;
                }
            }
        }
    }
    s_mat
}

/// Measure maximum deviation of `C^T S C` from identity on a sample of MOs (for calibration & tests).
pub(crate) fn max_orthonormality_error(
    shells: &[Shell],
    orbitals: &[Orbital],
    spin: Spin,
    max_mos: usize,
) -> f64 {
    let s = compute_overlap_matrix(shells);
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mos: Vec<&Orbital> = orbitals
        .iter()
        .filter(|o| o.spin == spin && o.coefs.len() == nbf)
        .take(max_mos)
        .collect();
    if mos.is_empty() || nbf == 0 {
        return f64::INFINITY;
    }
    let mut sc = vec![vec![0.0f64; nbf]; mos.len()];
    for (m_idx, mo) in mos.iter().enumerate() {
        for i in 0..nbf {
            let row = &s[i * nbf..(i + 1) * nbf];
            let mut sum = 0.0;
            for j in 0..nbf {
                sum += row[j] * mo.coefs[j];
            }
            sc[m_idx][i] = sum;
        }
    }
    let mut max_err = 0.0f64;
    for a in 0..mos.len() {
        for b in a..mos.len() {
            let mut dot = 0.0;
            for i in 0..nbf {
                dot += mos[a].coefs[i] * sc[b][i];
            }
            let target = if a == b { 1.0 } else { 0.0 };
            let err = (dot - target).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    max_err
}
