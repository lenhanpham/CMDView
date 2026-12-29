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

/// Physical meaning of `Orbital::occ` weights when reconstructing densities from orbitals.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum OrbitalOccupationKind {
    /// Standard electron occupations (`sum_k occ_k * |psi_k|^2` reconstructs total electron density).
    #[default]
    TotalElectron,
    /// Unrestricted Natural Spin-Orbitals (`.unso`): `occ_k` are spin-density eigenvalues
    /// (`sum_k occ_k * |psi_k|^2` reconstructs spin density `rho_alpha - rho_beta`, not total density).
    SpinDensity,
}

/// Complete molecular wavefunction loaded from `.fchk`/`.fch`, `.molden`, or `.gbw`/`.unso`.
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
    pub(crate) occ_kind: OrbitalOccupationKind,
    pub(crate) orbitals: Vec<Orbital>,
    pub(crate) densities: Vec<DensityMatrix>,
}

impl Wavefunction {
    /// Index of the Alpha HOMO in `self.orbitals`, if present.
    pub(crate) fn alpha_homo_index(&self) -> Option<usize> {
        if self.occ_kind == OrbitalOccupationKind::SpinDensity {
            return None;
        }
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

    /// Whether at least one occupied orbital with full AO coefficient length is present.
    pub(crate) fn has_usable_occupied_orbitals(&self) -> bool {
        self.nbf > 0
            && self
                .orbitals
                .iter()
                .any(|o| o.occ.abs() > 1e-10 && o.coefs.len() == self.nbf)
    }

    /// Whether usable total-electron occupied orbitals exist for density/ESP reconstruction.
    pub(crate) fn has_total_electron_orbitals(&self) -> bool {
        self.occ_kind == OrbitalOccupationKind::TotalElectron
            && self.nbf > 0
            && self
                .orbitals
                .iter()
                .any(|o| o.occ > 1e-10 && o.coefs.len() == self.nbf)
    }

    /// Whether a total electron density is available (either an explicit non-spin density matrix
    /// or usable total-electron occupied orbitals).
    pub(crate) fn has_total_electron_density(&self) -> bool {
        self.densities.iter().any(|d| !d.is_spin) || self.has_total_electron_orbitals()
    }

    /// Build or retrieve the Total SCF (or total occupied orbital) density matrix in lower-triangular form.
    /// Returns `None` when the wavefunction lacks an explicit total density matrix and has no usable
    /// total-electron occupied orbitals (e.g., `.unso` spin-only weights or basis-only Molden files).
    pub(crate) fn total_density_lower_tri(&self) -> Option<Vec<f64>> {
        if let Some(dm) = self
            .densities
            .iter()
            .find(|d| !d.is_spin && d.label.to_ascii_lowercase().contains("scf"))
        {
            return Some(dm.lower_tri.clone());
        }
        if let Some(dm) = self.densities.iter().find(|d| !d.is_spin) {
            return Some(dm.lower_tri.clone());
        }
        self.has_total_electron_orbitals()
            .then(|| self.density_from_orbitals(false))
    }

    /// Build lower-triangular density matrix `P_ij = sum_k occ_k * C_{ik} * C_{jk}` from occupied orbitals.
    /// If `spin_diff` is true, computes `P_alpha - P_beta` (or direct UNSO spin density).
    pub(crate) fn density_from_orbitals(&self, spin_diff: bool) -> Vec<f64> {
        let n = self.nbf;
        let mut tri = vec![0.0f64; n * (n + 1) / 2];
        if !spin_diff && self.occ_kind == OrbitalOccupationKind::SpinDensity {
            return tri;
        }
        for mo in &self.orbitals {
            if mo.occ.abs() < 1e-10 || mo.coefs.len() != n {
                continue;
            }
            let w = if self.occ_kind == OrbitalOccupationKind::SpinDensity {
                mo.occ
            } else if spin_diff {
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

    /// Whether spin density is meaningful (UNSO spin orbitals, unrestricted, or explicit spin density matrix).
    pub(crate) fn has_spin_density(&self) -> bool {
        let has_coefs = self.nbf > 0 && self.orbitals.iter().any(|o| o.coefs.len() == self.nbf);
        self.densities.iter().any(|d| d.is_spin)
            || (self.occ_kind == OrbitalOccupationKind::SpinDensity && has_coefs)
            || (self.has_usable_occupied_orbitals()
                && (self.unrestricted || self.n_alpha != self.n_beta))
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
        (5, true) => {
            let fg_sign = if conv == ShellConvention::MoldenFlipFg {
                -1.0
            } else {
                1.0
            };
            let c1 = (15.0_f64 / 64.0).sqrt();
            let c2p = (105.0_f64 / 16.0).sqrt();
            let c2m = (105.0_f64 / 4.0).sqrt();
            let c3 = (35.0_f64 / 128.0).sqrt() * fg_sign;
            let c4p = (315.0_f64 / 64.0).sqrt() * fg_sign;
            let c4m = (315.0_f64 / 4.0).sqrt() * fg_sign;
            let c5 = (63.0_f64 / 128.0).sqrt();
            vec![
                // h0 = 1/8 * z * (8z^4 - 40z^2(x^2+y^2) + 15(x^2+y^2)^2)
                vec![
                    t(0, 0, 5, 1.0),
                    t(2, 0, 3, -5.0),
                    t(0, 2, 3, -5.0),
                    t(4, 0, 1, 1.875),
                    t(2, 2, 1, 3.75),
                    t(0, 4, 1, 1.875),
                ],
                // h+1 = sqrt(15)/8 * x * (8z^4 - 12z^2(x^2+y^2) + (x^2+y^2)^2)
                vec![
                    t(1, 0, 4, 8.0 * c1),
                    t(3, 0, 2, -12.0 * c1),
                    t(1, 2, 2, -12.0 * c1),
                    t(5, 0, 0, c1),
                    t(3, 2, 0, 2.0 * c1),
                    t(1, 4, 0, c1),
                ],
                // h-1 = sqrt(15)/8 * y * (8z^4 - 12z^2(x^2+y^2) + (x^2+y^2)^2)
                vec![
                    t(0, 1, 4, 8.0 * c1),
                    t(2, 1, 2, -12.0 * c1),
                    t(0, 3, 2, -12.0 * c1),
                    t(4, 1, 0, c1),
                    t(2, 3, 0, 2.0 * c1),
                    t(0, 5, 0, c1),
                ],
                // h+2 = sqrt(105)/4 * z * (x^2 - y^2) * (2z^2 - x^2 - y^2)
                vec![
                    t(2, 0, 3, 2.0 * c2p),
                    t(0, 2, 3, -2.0 * c2p),
                    t(4, 0, 1, -c2p),
                    t(0, 4, 1, c2p),
                ],
                // h-2 = sqrt(105)/2 * x*y*z * (2z^2 - x^2 - y^2)
                vec![t(1, 1, 3, 2.0 * c2m), t(3, 1, 1, -c2m), t(1, 3, 1, -c2m)],
                // h+3 = +-sqrt(70)/16 * x * (x^2 - 3y^2) * (8z^2 - x^2 - y^2)
                vec![
                    t(3, 0, 2, 8.0 * c3),
                    t(1, 2, 2, -24.0 * c3),
                    t(5, 0, 0, -c3),
                    t(3, 2, 0, 2.0 * c3),
                    t(1, 4, 0, 3.0 * c3),
                ],
                // h-3 = +-sqrt(70)/16 * y * (3x^2 - y^2) * (8z^2 - x^2 - y^2)
                vec![
                    t(2, 1, 2, 24.0 * c3),
                    t(0, 3, 2, -8.0 * c3),
                    t(4, 1, 0, -3.0 * c3),
                    t(2, 3, 0, -2.0 * c3),
                    t(0, 5, 0, c3),
                ],
                // h+4 = +-sqrt(315)/8 * z * (x^4 - 6x^2y^2 + y^4)
                vec![t(4, 0, 1, c4p), t(2, 2, 1, -6.0 * c4p), t(0, 4, 1, c4p)],
                // h-4 = +-sqrt(315)/2 * x*y*z * (x^2 - y^2)
                vec![t(3, 1, 1, c4m), t(1, 3, 1, -c4m)],
                // h+5 = sqrt(126)/16 * x * (x^4 - 10x^2y^2 + 5y^4) (unflipped!)
                vec![t(5, 0, 0, c5), t(3, 2, 0, -10.0 * c5), t(1, 4, 0, 5.0 * c5)],
                // h-5 = sqrt(126)/16 * y * (5x^4 - 10x^2y^2 + y^4) (unflipped!)
                vec![t(4, 1, 0, 5.0 * c5), t(2, 3, 0, -10.0 * c5), t(0, 5, 0, c5)],
            ]
        }
        (6, true) => {
            let fg_sign = if conv == ShellConvention::MoldenFlipFg {
                -1.0
            } else {
                1.0
            };
            let c1 = (21.0_f64 / 64.0).sqrt();
            let c2p = (105.0_f64 / 512.0).sqrt();
            let c2m = (105.0_f64 / 128.0).sqrt();
            let c3 = (105.0_f64 / 128.0).sqrt() * fg_sign;
            let c4p = (63.0_f64 / 256.0).sqrt() * fg_sign;
            let c4m = (63.0_f64 / 16.0).sqrt() * fg_sign;
            let c5 = (693.0_f64 / 128.0).sqrt();
            let c6p = (231.0_f64 / 512.0).sqrt();
            let c6m = (231.0_f64 / 128.0).sqrt();
            vec![
                // i0 = 1/16 * (16z^6 - 120z^4(x^2+y^2) + 90z^2(x^2+y^2)^2 - 5(x^2+y^2)^3)
                vec![
                    t(0, 0, 6, 1.0),
                    t(2, 0, 4, -7.5),
                    t(0, 2, 4, -7.5),
                    t(4, 0, 2, 5.625),
                    t(2, 2, 2, 11.25),
                    t(0, 4, 2, 5.625),
                    t(6, 0, 0, -0.3125),
                    t(4, 2, 0, -0.9375),
                    t(2, 4, 0, -0.9375),
                    t(0, 6, 0, -0.3125),
                ],
                // i+1 = sqrt(21)/8 * x*z * (8z^4 - 20z^2(x^2+y^2) + 5(x^2+y^2)^2)
                vec![
                    t(1, 0, 5, 8.0 * c1),
                    t(3, 0, 3, -20.0 * c1),
                    t(1, 2, 3, -20.0 * c1),
                    t(5, 0, 1, 5.0 * c1),
                    t(3, 2, 1, 10.0 * c1),
                    t(1, 4, 1, 5.0 * c1),
                ],
                // i-1 = sqrt(21)/8 * y*z * (8z^4 - 20z^2(x^2+y^2) + 5(x^2+y^2)^2)
                vec![
                    t(0, 1, 5, 8.0 * c1),
                    t(2, 1, 3, -20.0 * c1),
                    t(0, 3, 3, -20.0 * c1),
                    t(4, 1, 1, 5.0 * c1),
                    t(2, 3, 1, 10.0 * c1),
                    t(0, 5, 1, 5.0 * c1),
                ],
                // i+2 = sqrt(210)/32 * (x^2 - y^2) * (16z^4 - 16z^2(x^2+y^2) + (x^2+y^2)^2)
                vec![
                    t(2, 0, 4, 16.0 * c2p),
                    t(0, 2, 4, -16.0 * c2p),
                    t(4, 0, 2, -16.0 * c2p),
                    t(0, 4, 2, 16.0 * c2p),
                    t(6, 0, 0, c2p),
                    t(4, 2, 0, c2p),
                    t(2, 4, 0, -c2p),
                    t(0, 6, 0, -c2p),
                ],
                // i-2 = sqrt(210)/16 * x*y * (16z^4 - 16z^2(x^2+y^2) + (x^2+y^2)^2)
                vec![
                    t(1, 1, 4, 16.0 * c2m),
                    t(3, 1, 2, -16.0 * c2m),
                    t(1, 3, 2, -16.0 * c2m),
                    t(5, 1, 0, c2m),
                    t(3, 3, 0, 2.0 * c2m),
                    t(1, 5, 0, c2m),
                ],
                // i+3 = +-sqrt(210)/16 * x*z * (x^2 - 3y^2) * (8z^2 - 3(x^2+y^2))
                vec![
                    t(3, 0, 3, 8.0 * c3),
                    t(1, 2, 3, -24.0 * c3),
                    t(5, 0, 1, -3.0 * c3),
                    t(3, 2, 1, 6.0 * c3),
                    t(1, 4, 1, 9.0 * c3),
                ],
                // i-3 = +-sqrt(210)/16 * y*z * (3x^2 - y^2) * (8z^2 - 3(x^2+y^2))
                vec![
                    t(2, 1, 3, 24.0 * c3),
                    t(0, 3, 3, -8.0 * c3),
                    t(4, 1, 1, -9.0 * c3),
                    t(2, 3, 1, -6.0 * c3),
                    t(0, 5, 1, 3.0 * c3),
                ],
                // i+4 = +-sqrt(63)/16 * (x^4 - 6x^2y^2 + y^4) * (10z^2 - x^2 - y^2)
                vec![
                    t(4, 0, 2, 10.0 * c4p),
                    t(2, 2, 2, -60.0 * c4p),
                    t(0, 4, 2, 10.0 * c4p),
                    t(6, 0, 0, -c4p),
                    t(4, 2, 0, 5.0 * c4p),
                    t(2, 4, 0, 5.0 * c4p),
                    t(0, 6, 0, -c4p),
                ],
                // i-4 = +-sqrt(63)/4 * x*y * (x^2 - y^2) * (10z^2 - x^2 - y^2)
                vec![
                    t(3, 1, 2, 10.0 * c4m),
                    t(1, 3, 2, -10.0 * c4m),
                    t(5, 1, 0, -c4m),
                    t(1, 5, 0, c4m),
                ],
                // i+5 = sqrt(1386)/16 * x*z * (x^4 - 10x^2y^2 + 5y^4) (unflipped!)
                vec![t(5, 0, 1, c5), t(3, 2, 1, -10.0 * c5), t(1, 4, 1, 5.0 * c5)],
                // i-5 = sqrt(1386)/16 * y*z * (5x^4 - 10x^2y^2 + y^4) (unflipped!)
                vec![t(4, 1, 1, 5.0 * c5), t(2, 3, 1, -10.0 * c5), t(0, 5, 1, c5)],
                // i+6 = sqrt(462)/32 * (x^6 - 15x^4y^2 + 15x^2y^4 - y^6) (unflipped!)
                vec![
                    t(6, 0, 0, c6p),
                    t(4, 2, 0, -15.0 * c6p),
                    t(2, 4, 0, 15.0 * c6p),
                    t(0, 6, 0, -c6p),
                ],
                // i-6 = sqrt(462)/16 * x*y * (3x^4 - 10x^2y^2 + 3y^4) (unflipped!)
                vec![t(5, 1, 0, 3.0 * c6m), t(3, 3, 0, -10.0 * c6m), t(1, 5, 0, 3.0 * c6m)],
            ]
        }
        (5 | 6, false) => {
            let mut out = Vec::with_capacity(((l as usize + 1) * (l as usize + 2)) / 2);
            match conv {
                ShellConvention::Fchk => {
                    for lx in 0..=l {
                        for ly in 0..=(l - lx) {
                            let lz = l - lx - ly;
                            out.push(vec![t(lx, ly, lz, cart_rel_norm(l, lx, ly, lz))]);
                        }
                    }
                }
                ShellConvention::MoldenStandard | ShellConvention::MoldenFlipFg => {
                    for lx in (0..=l).rev() {
                        for ly in (0..=(l - lx)).rev() {
                            let lz = l - lx - ly;
                            out.push(vec![t(lx, ly, lz, cart_rel_norm(l, lx, ly, lz))]);
                        }
                    }
                }
            }
            out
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
        (4, true) => {
            let xx = x * x;
            let yy = y * y;
            let zz = z * z;
            let x4 = xx * xx;
            let y4 = yy * yy;
            let z4 = zz * zz;
            let rxy2 = xx + yy;
            let fg_sign = if conv == ShellConvention::MoldenFlipFg {
                -1.0
            } else {
                1.0
            };
            const S10_4: f64 = 0.790_569_415_042_094_9;
            const S5_4: f64 = 0.559_016_994_374_947_5;
            const S5_2: f64 = 1.118_033_988_749_895;
            let s70_4 = 2.091_650_066_335_189 * fg_sign;
            let s35_8 = 0.739_509_972_887_452 * fg_sign;
            let s35_2 = 2.958_039_891_549_808 * fg_sign;
            out[0] = (z4 - 3.0 * zz * rxy2 + 0.375 * rxy2 * rxy2) * rad;
            out[1] = S10_4 * x * z * (4.0 * zz - 3.0 * rxy2) * rad;
            out[2] = S10_4 * y * z * (4.0 * zz - 3.0 * rxy2) * rad;
            out[3] = S5_4 * (xx - yy) * (6.0 * zz - rxy2) * rad;
            out[4] = S5_2 * x * y * (6.0 * zz - rxy2) * rad;
            out[5] = s70_4 * x * z * (xx - 3.0 * yy) * rad;
            out[6] = s70_4 * y * z * (3.0 * xx - yy) * rad;
            out[7] = s35_8 * (x4 - 6.0 * xx * yy + y4) * rad;
            out[8] = s35_2 * x * y * (xx - yy) * rad;
        }
        (5, true) => {
            let xx = x * x;
            let yy = y * y;
            let zz = z * z;
            let x4 = xx * xx;
            let y4 = yy * yy;
            let z4 = zz * zz;
            let rxy2 = xx + yy;
            let rxy4 = rxy2 * rxy2;
            let dxy = xx - yy;
            let q4 = x4 - 6.0 * xx * yy + y4;
            let fg_sign = if conv == ShellConvention::MoldenFlipFg {
                -1.0
            } else {
                1.0
            };
            const C1: f64 = 0.484_122_918_275_927_1; // sqrt(15/64)
            const C2P: f64 = 2.561_737_691_489_899_5; // sqrt(105/16)
            const C2M: f64 = 5.123_475_382_979_799; // sqrt(105/4)
            let c3 = 0.522_912_516_583_797_2 * fg_sign; // sqrt(35/128) * fg_sign
            let c4p = 2.218_529_918_662_356 * fg_sign; // sqrt(315/64) * fg_sign
            let c4m = 8.874_119_674_649_424 * fg_sign; // sqrt(315/4) * fg_sign
            const C5: f64 = 0.701_560_760_020_114; // sqrt(63/128)
            out[0] = 0.125 * z * (8.0 * z4 - 40.0 * zz * rxy2 + 15.0 * rxy4) * rad;
            out[1] = C1 * x * (8.0 * z4 - 12.0 * zz * rxy2 + rxy4) * rad;
            out[2] = C1 * y * (8.0 * z4 - 12.0 * zz * rxy2 + rxy4) * rad;
            out[3] = C2P * z * dxy * (2.0 * zz - rxy2) * rad;
            out[4] = C2M * x * y * z * (2.0 * zz - rxy2) * rad;
            out[5] = c3 * x * (xx - 3.0 * yy) * (8.0 * zz - rxy2) * rad;
            out[6] = c3 * y * (3.0 * xx - yy) * (8.0 * zz - rxy2) * rad;
            out[7] = c4p * z * q4 * rad;
            out[8] = c4m * x * y * z * dxy * rad;
            out[9] = C5 * x * (x4 - 10.0 * xx * yy + 5.0 * y4) * rad;
            out[10] = C5 * y * (5.0 * x4 - 10.0 * xx * yy + y4) * rad;
        }
        (6, true) => {
            let xx = x * x;
            let yy = y * y;
            let zz = z * z;
            let x4 = xx * xx;
            let y4 = yy * yy;
            let z4 = zz * zz;
            let x6 = x4 * xx;
            let y6 = y4 * yy;
            let z6 = z4 * zz;
            let rxy2 = xx + yy;
            let rxy4 = rxy2 * rxy2;
            let rxy6 = rxy4 * rxy2;
            let dxy = xx - yy;
            let q4 = x4 - 6.0 * xx * yy + y4;
            let fg_sign = if conv == ShellConvention::MoldenFlipFg {
                -1.0
            } else {
                1.0
            };
            const C1: f64 = 0.572_821_961_869_48; // sqrt(21/64)
            const C2P: f64 = 0.452_855_523_318_419_95; // sqrt(105/512)
            const C2M: f64 = 0.905_711_046_636_839_9; // sqrt(105/128)
            let c3 = 0.905_711_046_636_839_9 * fg_sign; // sqrt(105/128) * fg_sign
            let c4p = 0.496_078_370_824_610_76 * fg_sign; // sqrt(63/256) * fg_sign
            let c4m = 1.984_313_483_298_443 * fg_sign; // sqrt(63/16) * fg_sign
            const C5: f64 = 2.326_813_808_623_285_5; // sqrt(693/128)
            const C6P: f64 = 0.671_693_289_381_396_2; // sqrt(231/512)
            const C6M: f64 = 1.343_386_578_762_792_5; // sqrt(231/128)
            let p2 = 16.0 * z4 - 16.0 * zz * rxy2 + rxy4;
            out[0] = 0.0625 * (16.0 * z6 - 120.0 * z4 * rxy2 + 90.0 * zz * rxy4 - 5.0 * rxy6) * rad;
            out[1] = C1 * x * z * (8.0 * z4 - 20.0 * zz * rxy2 + 5.0 * rxy4) * rad;
            out[2] = C1 * y * z * (8.0 * z4 - 20.0 * zz * rxy2 + 5.0 * rxy4) * rad;
            out[3] = C2P * dxy * p2 * rad;
            out[4] = C2M * x * y * p2 * rad;
            out[5] = c3 * x * z * (xx - 3.0 * yy) * (8.0 * zz - 3.0 * rxy2) * rad;
            out[6] = c3 * y * z * (3.0 * xx - yy) * (8.0 * zz - 3.0 * rxy2) * rad;
            out[7] = c4p * q4 * (10.0 * zz - rxy2) * rad;
            out[8] = c4m * x * y * dxy * (10.0 * zz - rxy2) * rad;
            out[9] = C5 * x * z * (x4 - 10.0 * xx * yy + 5.0 * y4) * rad;
            out[10] = C5 * y * z * (5.0 * x4 - 10.0 * xx * yy + y4) * rad;
            out[11] = C6P * (x6 - 15.0 * x4 * yy + 15.0 * xx * y4 - y6) * rad;
            out[12] = C6M * x * y * (3.0 * x4 - 10.0 * xx * yy + 3.0 * y4) * rad;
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
fn overlap_1d(la: usize, lb: usize, pa: f64, pb: f64, gamma: f64) -> [[f64; 7]; 7] {
    let mut s = [[0.0f64; 7]; 7];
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

/// Evaluate the contracted AO overlap block (`ta.len() * tb.len()`, row-major) for shell pair `(sha, shb)`.
/// Returns `false` (leaving `block` untouched) when Gaussian distance screening proves the pair is negligible.
fn eval_shell_pair_overlap_block(
    sha: &Shell,
    ta: &[Vec<CartTerm>],
    min_ea: f64,
    shb: &Shell,
    tb: &[Vec<CartTerm>],
    min_eb: f64,
    block: &mut [f64],
) -> bool {
    let ab = [
        sha.center[0] - shb.center[0],
        sha.center[1] - shb.center[1],
        sha.center[2] - shb.center[2],
    ];
    let rab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if min_ea > 0.0 && min_eb > 0.0 {
        let min_mu = min_ea * min_eb / (min_ea + min_eb);
        if min_mu * rab2 > 60.0 {
            return false;
        }
    }

    let la = sha.l as usize;
    let lb = shb.l as usize;
    let nb_cart = (lb + 1) * (lb + 2) / 2;
    let mut cart_s = [0.0f64; 28 * 28];
    let mut any_prim = false;

    for (&ea, &ca) in sha.exps.iter().zip(&sha.norm_coefs) {
        for (&eb, &cb) in shb.exps.iter().zip(&shb.norm_coefs) {
            let gamma = ea + eb;
            let mu = ea * eb / gamma;
            let arg = mu * rab2;
            if arg > 60.0 {
                continue;
            }
            any_prim = true;
            let pref = ca * cb * (-arg).exp();
            let p = [
                (ea * sha.center[0] + eb * shb.center[0]) / gamma,
                (ea * sha.center[1] + eb * shb.center[1]) / gamma,
                (ea * sha.center[2] + eb * shb.center[2]) / gamma,
            ];
            let sx = overlap_1d(la, lb, p[0] - sha.center[0], p[0] - shb.center[0], gamma);
            let sy = overlap_1d(la, lb, p[1] - sha.center[1], p[1] - shb.center[1], gamma);
            let sz = overlap_1d(la, lb, p[2] - sha.center[2], p[2] - shb.center[2], gamma);

            for sa_s in 0..=la {
                let lza = la - sa_s;
                let ra_base = sa_s * (sa_s + 1) / 2;
                for lya in 0..=sa_s {
                    let lxa = sa_s - lya;
                    let ra = ra_base + lya;
                    let row = &mut cart_s[ra * nb_cart..(ra + 1) * nb_cart];
                    for sb_s in 0..=lb {
                        let lzb = lb - sb_s;
                        let sz_val = pref * sz[lza][lzb];
                        let rb_base = sb_s * (sb_s + 1) / 2;
                        for lyb in 0..=sb_s {
                            let lxb = sb_s - lyb;
                            row[rb_base + lyb] += sz_val * sx[lxa][lxb] * sy[lya][lyb];
                        }
                    }
                }
            }
        }
    }

    if !any_prim {
        return false;
    }

    let nb = tb.len();
    for (ia, list_a) in ta.iter().enumerate() {
        for (ib, list_b) in tb.iter().enumerate() {
            let mut val = 0.0;
            for ca_t in list_a {
                let sa_s = (ca_t.lx + ca_t.ly) as usize;
                let ra = sa_s * (sa_s + 1) / 2 + ca_t.ly as usize;
                let row = &cart_s[ra * nb_cart..(ra + 1) * nb_cart];
                for cb_t in list_b {
                    let sb_s = (cb_t.lx + cb_t.ly) as usize;
                    let rb = sb_s * (sb_s + 1) / 2 + cb_t.ly as usize;
                    val += ca_t.coeff * cb_t.coeff * row[rb];
                }
            }
            block[ia * nb + ib] = val;
        }
    }
    true
}

/// Compute the full symmetric analytic overlap matrix `S` (`nbf * nbf`, row-major) for `shells`.
#[cfg(test)]
pub(crate) fn compute_overlap_matrix(shells: &[Shell]) -> Vec<f64> {
    let mut offsets = Vec::with_capacity(shells.len());
    let mut terms_all = Vec::with_capacity(shells.len());
    let mut min_exps = Vec::with_capacity(shells.len());
    let mut nbf = 0usize;
    for sh in shells {
        offsets.push(nbf);
        nbf += sh.nbf();
        terms_all.push(sh.basis_cart_terms());
        min_exps.push(sh.exps.iter().copied().fold(f64::INFINITY, f64::min));
    }
    let mut s_mat = vec![0.0f64; nbf * nbf];
    let mut block = [0.0f64; 28 * 28];

    for sa in 0..shells.len() {
        let sha = &shells[sa];
        let off_a = offsets[sa];
        let ta = &terms_all[sa];

        for sb in sa..shells.len() {
            let shb = &shells[sb];
            let off_b = offsets[sb];
            let tb = &terms_all[sb];
            let nb = tb.len();
            if !eval_shell_pair_overlap_block(
                sha,
                ta,
                min_exps[sa],
                shb,
                tb,
                min_exps[sb],
                &mut block[..ta.len() * nb],
            ) {
                continue;
            }
            for ia in 0..ta.len() {
                for ib in 0..nb {
                    let v = block[ia * nb + ib];
                    s_mat[(off_a + ia) * nbf + (off_b + ib)] = v;
                    s_mat[(off_b + ib) * nbf + (off_a + ia)] = v;
                }
            }
        }
    }
    s_mat
}

/// Measure maximum deviation of `C^T S C` from identity on a sample of MOs (for calibration & tests)
/// by streaming shell-pair overlap blocks directly into `S * C_sample` (`O(k * nbf)` memory,
/// avoiding any `nbf * nbf` dense overlap allocation).
pub(crate) fn max_orthonormality_error(
    shells: &[Shell],
    orbitals: &[Orbital],
    spin: Spin,
    max_mos: usize,
) -> f64 {
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let all_spin_mos: Vec<&Orbital> = orbitals
        .iter()
        .filter(|o| o.spin == spin && o.coefs.len() == nbf)
        .collect();
    if all_spin_mos.is_empty() || nbf == 0 {
        return f64::INFINITY;
    }
    let mut mos: Vec<&Orbital> = all_spin_mos.iter().copied().take(max_mos).collect();
    // When calibrating a small sample (`max_mos < all_spin_mos.len()`) on systems with deep core
    // orbitals, also include up to 4 higher MOs carrying the largest pure `l >= 3` weight so
    // `MoldenFlipFg` vs `MoldenStandard` phase flips are always probed.
    if max_mos < all_spin_mos.len() && shells.iter().any(|sh| sh.l >= 3 && sh.pure) {
        let mut high_l_aos = Vec::new();
        let mut off = 0usize;
        for sh in shells {
            let n = sh.nbf();
            if sh.l >= 3 && sh.pure {
                high_l_aos.extend(off..off + n);
            }
            off += n;
        }
        let mut ranked: Vec<(usize, f64)> = all_spin_mos[max_mos..]
            .iter()
            .enumerate()
            .map(|(rel_i, o)| {
                let w: f64 = high_l_aos.iter().map(|&ai| o.coefs[ai].abs()).sum();
                (max_mos + rel_i, w)
            })
            .filter(|&(_, w)| w > 1e-8)
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for &(idx, _) in ranked.iter().take(4) {
            mos.push(all_spin_mos[idx]);
        }
    }

    let mut offsets = Vec::with_capacity(shells.len());
    let mut terms_all = Vec::with_capacity(shells.len());
    let mut min_exps = Vec::with_capacity(shells.len());
    let mut shell_active = Vec::with_capacity(shells.len());
    let mut acc = 0usize;
    for sh in shells {
        let dim = sh.nbf();
        offsets.push(acc);
        let active = mos
            .iter()
            .any(|mo| mo.coefs[acc..acc + dim].iter().any(|&c| c != 0.0));
        shell_active.push(active);
        terms_all.push(if active {
            sh.basis_cart_terms()
        } else {
            Vec::new()
        });
        min_exps.push(sh.exps.iter().copied().fold(f64::INFINITY, f64::min));
        acc += dim;
    }

    let mut sc = vec![vec![0.0f64; nbf]; mos.len()];
    let mut block = [0.0f64; 28 * 28];

    for sa in 0..shells.len() {
        if !shell_active[sa] {
            continue;
        }
        let sha = &shells[sa];
        let off_a = offsets[sa];
        let ta = &terms_all[sa];
        let na = ta.len();

        for sb in sa..shells.len() {
            if !shell_active[sb] {
                continue;
            }
            let shb = &shells[sb];
            let off_b = offsets[sb];
            let tb = &terms_all[sb];
            let nb = tb.len();
            if !eval_shell_pair_overlap_block(
                sha,
                ta,
                min_exps[sa],
                shb,
                tb,
                min_exps[sb],
                &mut block[..na * nb],
            ) {
                continue;
            }
            if sa == sb {
                for (m_idx, mo) in mos.iter().enumerate() {
                    let sc_m = &mut sc[m_idx];
                    let c_m = &mo.coefs;
                    for ia in 0..na {
                        let mut sum = 0.0;
                        let row = &block[ia * nb..(ia + 1) * nb];
                        for ib in 0..nb {
                            sum += row[ib] * c_m[off_b + ib];
                        }
                        sc_m[off_a + ia] += sum;
                    }
                }
            } else {
                for (m_idx, mo) in mos.iter().enumerate() {
                    let sc_m = &mut sc[m_idx];
                    let c_m = &mo.coefs;
                    for ia in 0..na {
                        let row = &block[ia * nb..(ia + 1) * nb];
                        let ca_val = c_m[off_a + ia];
                        let mut sum_a = 0.0;
                        for ib in 0..nb {
                            let v = row[ib];
                            sum_a += v * c_m[off_b + ib];
                            sc_m[off_b + ib] += v * ca_val;
                        }
                        sc_m[off_a + ia] += sum_a;
                    }
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::{Atom, orbital_eval::eval_orbital_at_point};

    #[test]
    fn pure_and_cartesian_h_and_i_shells_are_orthonormal_and_eval_angular_matches_cart_terms() {
        let (dx, dy, dz) = (0.73_f64, -1.19_f64, 0.61_f64);
        let r2 = dx * dx + dy * dy + dz * dz;

        for (l, exp_pure_nbf) in [(5u8, 11usize), (6u8, 13usize)] {
            let mut vals_std = vec![0.0_f64; exp_pure_nbf];
            let mut vals_flip = vec![0.0_f64; exp_pure_nbf];

            for (conv, out_vals) in [
                (ShellConvention::MoldenStandard, &mut vals_std),
                (ShellConvention::MoldenFlipFg, &mut vals_flip),
            ] {
                let sh = Shell::new(
                    [0.0; 3],
                    l,
                    true,
                    conv,
                    vec![1.3, 0.45],
                    &[0.4, 0.7],
                    true,
                    true,
                );
                assert_eq!(sh.nbf(), exp_pure_nbf);
                let terms = sh.basis_cart_terms();
                assert_eq!(terms.len(), exp_pure_nbf, "l={l} pure cart_terms count");

                // Self-overlap matrix of a contracted pure spherical shell must equal identity I.
                let s = compute_overlap_matrix(std::slice::from_ref(&sh));
                for i in 0..exp_pure_nbf {
                    for j in 0..exp_pure_nbf {
                        let target = if i == j { 1.0 } else { 0.0 };
                        let err = (s[i * exp_pure_nbf + j] - target).abs();
                        assert!(
                            err < 1e-12,
                            "l={l} {conv:?} overlap S[{i},{j}] = {}, expected {target}",
                            s[i * exp_pure_nbf + j]
                        );
                    }
                }

                // Fast `eval_values` (`eval_angular`) must match explicit monomial summation.
                sh.eval_values(dx, dy, dz, r2, out_vals);
                let rad = sh.eval_radial(r2);
                for (c_idx, list) in terms.iter().enumerate() {
                    let mut poly = 0.0;
                    for tm in list {
                        poly += tm.coeff
                            * dx.powi(tm.lx as i32)
                            * dy.powi(tm.ly as i32)
                            * dz.powi(tm.lz as i32);
                    }
                    let expected = poly * rad;
                    assert!(
                        (out_vals[c_idx] - expected).abs() < 1e-13,
                        "l={l} {conv:?} comp {c_idx}: eval={} vs poly={expected}",
                        out_vals[c_idx]
                    );
                }
            }

            // Under MoldenFlipFg, ONLY |m| in {3, 4} (indices 5..=8) negate; |m| in {0,1,2,5,6} stay equal.
            for idx in 0..exp_pure_nbf {
                if (5..=8).contains(&idx) {
                    assert!(
                        (vals_flip[idx] + vals_std[idx]).abs() < 1e-13 && vals_std[idx].abs() > 1e-6,
                        "l={l} comp {idx} (|m| in 3..=4) must negate under MoldenFlipFg"
                    );
                } else {
                    assert!(
                        (vals_flip[idx] - vals_std[idx]).abs() < 1e-13 && vals_std[idx].abs() > 1e-6,
                        "l={l} comp {idx} (|m| not in 3..=4) must keep identical sign under MoldenFlipFg"
                    );
                }
            }
        }

        // Cartesian h (21 AOs) and Cartesian i (28 AOs): unit diagonal self-overlap & 28-AO orbital eval
        for (l, exp_cart_nbf) in [(5u8, 21usize), (6u8, 28usize)] {
            let sh = Shell::new(
                [0.0; 3],
                l,
                false,
                ShellConvention::Fchk,
                vec![1.1],
                &[1.0],
                true,
                true,
            );
            assert_eq!(sh.nbf(), exp_cart_nbf);
            let s = compute_overlap_matrix(std::slice::from_ref(&sh));
            for i in 0..exp_cart_nbf {
                assert!(
                    (s[i * exp_cart_nbf + i] - 1.0).abs() < 1e-12,
                    "Cartesian l={l} diag S[{i},{i}] = {}",
                    s[i * exp_cart_nbf + i]
                );
            }
            if l == 6 {
                let mut coefs = vec![0.0; 28];
                coefs[27] = 1.0;
                let wf = Wavefunction {
                    atoms: vec![Atom {
                        s: "O".into(),
                        p: [0.0; 3],
                    }],
                    coords_bohr: vec![[0.0; 3]],
                    nuclear_charges: vec![8.0],
                    shells: vec![sh],
                    nbf: 28,
                    n_alpha: 1,
                    n_beta: 0,
                    unrestricted: false,
                    occ_kind: OrbitalOccupationKind::TotalElectron,
                    orbitals: vec![Orbital {
                        index_1based: 1,
                        energy_eh: -0.5,
                        occ: 1.0,
                        spin: Spin::Alpha,
                        sym: String::new(),
                        coefs,
                    }],
                    densities: Vec::new(),
                };
                let val = eval_orbital_at_point(&wf, 0, [dx, dy, dz]);
                assert!(val.is_finite() && val.abs() > 1e-6);
            }
        }
    }
}
