//! Gaussian basis sets, Cartesian and pure real solid harmonics (s through g),
//! contraction normalization, and analytic overlap matrix `S`.

use crate::chem::Atom;
use std::f64::consts::PI;
use std::sync::OnceLock;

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
        self.density_from_orbitals_ctrl(spin_diff, None)
            .unwrap_or_default()
    }

    /// Build lower-triangular density matrix `P_ij = sum_k occ_k * C_{ik} * C_{jk}` from occupied orbitals,
    /// honouring `EvalControl.threads`, progress updates (`0..=1000`), and cancellation.
    /// Returns `None` if cancelled via `ctrl`.
    pub(crate) fn density_from_orbitals_ctrl(
        &self,
        spin_diff: bool,
        ctrl: Option<&crate::chem::orbital_eval::EvalControl>,
    ) -> Option<Vec<f64>> {
        self.density_from_orbitals_ctrl_range(spin_diff, ctrl, (0, 1000))
    }

    /// Same as `density_from_orbitals_ctrl`, reporting monotonic progress within `progress_range` (permille).
    pub(crate) fn density_from_orbitals_ctrl_range(
        &self,
        spin_diff: bool,
        ctrl: Option<&crate::chem::orbital_eval::EvalControl>,
        progress_range: (u32, u32),
    ) -> Option<Vec<f64>> {
        use crate::chem::orbital_eval::EvalControl;
        use std::sync::atomic::{AtomicU64, Ordering};

        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return None;
        }
        let n = self.nbf;
        let total_elems = n * (n + 1) / 2;
        let mut tri = vec![0.0f64; total_elems];
        let (p0, p1) = progress_range;
        let p0 = p0.min(1000);
        let p1 = p1.max(p0).min(1000);

        if n == 0 || (!spin_diff && self.occ_kind == OrbitalOccupationKind::SpinDensity) {
            if let Some(c) = ctrl {
                c.advance_progress(p1);
            }
            return Some(tri);
        }

        let active_mos: Vec<(&[f64], f64)> = self
            .orbitals
            .iter()
            .filter(|mo| mo.occ.abs() >= 1e-10 && mo.coefs.len() == n)
            .map(|mo| {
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
                (mo.coefs.as_slice(), w)
            })
            .collect();

        if active_mos.is_empty() {
            if let Some(c) = ctrl {
                c.advance_progress(p1);
            }
            return Some(tri);
        }

        let avail = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let requested = ctrl.map_or(0, |c| c.threads);
        let n_threads = crate::chem::orbital_eval::resolve_threads(requested, avail).min(n.max(1));

        // Partition rows into disjoint lower-triangle blocks with balanced element counts.
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n_threads);
        let mut r0 = 0usize;
        for t in 0..n_threads {
            if r0 >= n {
                break;
            }
            if t + 1 == n_threads {
                ranges.push((r0, n));
                break;
            }
            let target = ((t + 1) as u128 * total_elems as u128 / n_threads as u128) as usize;
            let mut r1 = r0 + 1;
            while r1 < n && (r1 * (r1 + 1) / 2) < target {
                r1 += 1;
            }
            let max_r1 = n.saturating_sub(n_threads - 1 - t).max(r0 + 1);
            r1 = r1.min(max_r1);
            ranges.push((r0, r1));
            r0 = r1;
        }

        let done_elems = AtomicU64::new(0);
        let span = p1.saturating_sub(p0) as u64;
        let eval_block = |block: &mut [f64], start_off: usize, row_start: usize, row_end: usize| {
            for i in row_start..row_end {
                if ctrl.is_some_and(EvalControl::is_cancelled) {
                    return;
                }
                let row_len = i + 1;
                let local_row = i * row_len / 2 - start_off;
                let row_slice = &mut block[local_row..local_row + row_len];
                // Sum orbitals in the exact same order as serial execution for bit-for-bit parity.
                for &(coefs, w) in &active_mos {
                    let ci = coefs[i] * w;
                    if ci.abs() < 1e-14 {
                        continue;
                    }
                    for j in 0..row_len {
                        row_slice[j] += ci * coefs[j];
                    }
                }
                if let Some(c) = ctrl {
                    let done = done_elems.fetch_add(row_len as u64, Ordering::Relaxed) + row_len as u64;
                    let pm = p0 + ((done * span) / total_elems as u64).min(span) as u32;
                    c.advance_progress(pm);
                }
            }
        };

        if ranges.len() == 1 {
            eval_block(&mut tri, 0, ranges[0].0, ranges[0].1);
        } else {
            let mut rest = tri.as_mut_slice();
            let mut block_start = 0usize;
            std::thread::scope(|s| {
                for (row_start, row_end) in ranges {
                    let block_end = row_end * (row_end + 1) / 2;
                    let (block, tail) = rest.split_at_mut(block_end - block_start);
                    rest = tail;
                    let start_off = block_start;
                    block_start = block_end;
                    s.spawn(move || eval_block(block, start_off, row_start, row_end));
                }
            });
        }

        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return None;
        }
        if let Some(c) = ctrl {
            c.advance_progress(p1);
        }
        Some(tri)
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

pub(crate) const CART_G_MOLDEN: [[u8; 3]; 15] = [
    [4, 0, 0],
    [0, 4, 0],
    [0, 0, 4],
    [3, 1, 0],
    [3, 0, 1],
    [1, 3, 0],
    [0, 3, 1],
    [1, 0, 3],
    [0, 1, 3],
    [2, 2, 0],
    [2, 0, 2],
    [0, 2, 2],
    [2, 1, 1],
    [1, 2, 1],
    [1, 1, 2],
];

/// Cartesian monomial exponents `[lx, ly, lz]` for `l <= 6` in ascending `(lx, ly)` order
/// (`Fchk` ordering for `l >= 4`; reversed for `Molden*` when `l = 5, 6`).
pub(crate) fn cart_monomials(l: usize) -> &'static [[u8; 3]] {
    static TABLES: [OnceLock<Vec<[u8; 3]>>; 7] = [const { OnceLock::new() }; 7];
    assert!(l <= 6, "cart_monomials supports l <= 6, got {l}");
    TABLES[l].get_or_init(|| {
        let mut out = Vec::with_capacity((l + 1) * (l + 2) / 2);
        let lu = l as u8;
        for lx in 0..=lu {
            for ly in 0..=(lu - lx) {
                let lz = lu - lx - ly;
                out.push([lx, ly, lz]);
            }
        }
        out
    })
}

/// Cached relative normalization factors aligned with `cart_monomials(l)` for `l <= 6`.
fn cart_rel_norms(l: usize) -> &'static [f64] {
    static TABLES: [OnceLock<Vec<f64>>; 7] = [const { OnceLock::new() }; 7];
    assert!(l <= 6, "cart_rel_norms supports l <= 6, got {l}");
    TABLES[l].get_or_init(|| {
        let lu = l as u8;
        cart_monomials(l)
            .iter()
            .map(|&[lx, ly, lz]| cart_rel_norm(lu, lx, ly, lz))
            .collect()
    })
}

/// Cached relative normalization factors aligned with `CART_G_MOLDEN`.
fn cart_g_molden_norms() -> &'static [f64] {
    static TABLE: OnceLock<[f64; 15]> = OnceLock::new();
    TABLE.get_or_init(|| CART_G_MOLDEN.map(|[lx, ly, lz]| cart_rel_norm(4, lx, ly, lz)))
}

/// Stack-allocated power table `[1, v, v^2, ..., v^l]` (padded to length 7 for `l <= 6`).
#[inline]
fn axis_powers(v: f64, l: usize) -> [f64; 7] {
    let mut p = [1.0f64; 7];
    for i in 1..=l {
        p[i] = p[i - 1] * v;
    }
    p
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
                ShellConvention::Fchk => cart_monomials(4),
                ShellConvention::MoldenStandard | ShellConvention::MoldenFlipFg => {
                    &CART_G_MOLDEN[..]
                }
            };
            comps
                .iter()
                .map(|&[lx, ly, lz]| vec![t(lx, ly, lz, cart_rel_norm(4, lx, ly, lz))])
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
pub(crate) fn eval_angular(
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
        (4, false) => {
            let px = axis_powers(x, 4);
            let py = axis_powers(y, 4);
            let pz = axis_powers(z, 4);
            let (monos, norms) = match conv {
                ShellConvention::Fchk => (cart_monomials(4), cart_rel_norms(4)),
                ShellConvention::MoldenStandard | ShellConvention::MoldenFlipFg => {
                    (&CART_G_MOLDEN[..], cart_g_molden_norms())
                }
            };
            for (idx, (&[lx, ly, lz], &norm)) in monos.iter().zip(norms).enumerate() {
                out[idx] = norm * px[lx as usize] * py[ly as usize] * pz[lz as usize] * rad;
            }
        }
        (5 | 6, false) => {
            let lu = l as usize;
            let px = axis_powers(x, lu);
            let py = axis_powers(y, lu);
            let pz = axis_powers(z, lu);
            let monos = cart_monomials(lu);
            let norms = cart_rel_norms(lu);
            match conv {
                ShellConvention::Fchk => {
                    for (idx, (&[lx, ly, lz], &norm)) in monos.iter().zip(norms).enumerate() {
                        out[idx] = norm * px[lx as usize] * py[ly as usize] * pz[lz as usize] * rad;
                    }
                }
                ShellConvention::MoldenStandard | ShellConvention::MoldenFlipFg => {
                    for (idx, (&[lx, ly, lz], &norm)) in monos.iter().zip(norms).rev().enumerate() {
                        out[idx] = norm * px[lx as usize] * py[ly as usize] * pz[lz as usize] * rad;
                    }
                }
            }
        }
        _ => {
            out[0] = rad;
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
        .filter(|o| {
            o.spin == spin
                && o.coefs.len() == nbf
                && o.coefs.iter().any(|&c| c.abs() > 1e-12)
        })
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
                let val = eval_orbital_at_point(&wf, 0, [dx, dy, dz], false);
                assert!(val.is_finite() && val.abs() > 1e-6);
            }
        }
    }

    #[test]
    fn cartesian_h_i_angular_matches_previous() {
        const POINTS: [([f64; 3], f64); 10] = [
            ([0.73, -1.19, 0.61], 0.85),
            ([-1.42, 0.37, 0.94], 1.12),
            ([0.28, 0.91, -1.33], 0.43),
            ([-0.67, -0.82, -0.55], 1.75),
            ([1.85, -0.24, 0.47], 0.19),
            ([0.0, 0.83, -0.62], 0.91),
            ([0.52, 0.0, 1.17], 0.64),
            ([-0.96, 1.24, 0.0], 0.77),
            ([0.33, -0.49, 1.61], 0.31),
            ([-1.11, 0.58, -0.89], 1.28),
        ];
        // Golden values captured from the pre-refactor `eval_angular` fallback arm (Fchk ordering).
        const GOLDEN_H_FCHK: [[f64; 21]; 10] = [
            [0.07179068558499999, -0.4201520451449999, 1.2520221173870405, -2.442469376541931, 3.1193051411549995, -2.028400610915, 0.2577403302149999, -1.3302967405423975, 3.3503488386586397, -5.062706837629908, 3.732938939414999, 0.47115499354251383, -2.055256010269585, 4.009433856099682, -3.4979627271142038, 0.5638412217803854, -1.9051736980248417, 2.145809067893587, 0.4417346387549998, -0.8617446231449998, 0.17621108540499994],
            [0.8219725050879999, 0.970627107072, 0.583599188014672, 0.22971457400577516, 0.059193501024, 0.007766523184, -3.725109437952, -3.8793764642006554, -1.9713338165325232, -0.6010487075023423, -0.089419969632, 8.59583201397213, 7.565659512097792, 2.977972361144876, 0.5242151052798156, -12.985193042383433, -8.852845973759846, -2.011852566209022, 12.841640523264, 5.054688291072, -6.4663579939839995],
            [-1.7894792233990007, 3.6731415638190006, -3.838979654532587, 2.626670289943349, -1.1765406058770003, 0.2683338223930001, 1.1301974042520004, -2.045940864884203, 1.807204099320742, -0.9577950309291696, 0.24769275913200006, -0.3634536951036769, 0.5560627997909976, -0.3804640209096299, 0.11641751977588252, 0.07651656739024779, -0.09067881949625277, 0.03582077531565617, -0.010545652992000002, 0.007215446784000001, 0.0007400458240000002],
            [-0.08807476562500002, -0.3939344062500001, -0.8971467109698485, -1.3375641872641377, -1.3055015819999998, -0.6487947255999997, -0.3218732343750001, -1.2696530111132556, -2.443771438395797, -2.8221973047026534, -1.5903382907999997, -0.5989428294978661, -1.996740077713639, -2.976957934045789, -1.984901036902054, -0.7296212650246733, -1.8841230964917035, -1.6218093838102154, -0.5818636188750003, -0.8675057590500004, -0.2362718937250001],
            [0.004357555132999999, -0.006675403608, 0.005206900821794267, -0.0026588429728311154, 0.0008888279040000001, -0.000151289856, 0.05145623614500001, -0.06951850429434021, 0.0458287675549325, -0.018127052274124023, 0.0034985779200000003, 0.3093857302533139, -0.3532634165692713, 0.18038982973750026, -0.04119461328435714, 1.2177948956779376, -1.0770804931977338, 0.3175418107335863, 3.138048324375, -1.6024076550000002, 4.117297446875001],
            [-0.08336808771200001, 0.334816997424, -0.684671567076479, 0.9165764526991576, -0.8032795412459998, 0.35845269851299993, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.4031667428479995, 0.0, 0.0, 0.0, 0.0, 0.0, 1.8708889904639996, 0.0, 0.0, 0.0, 0.0, 1.2701467282460437, 0.0, 0.0, 0.0, 0.5645096569982415, 0.0, 0.0, 0.16424814182400002, 0.0, 0.024333058048000008],
            [0.0, 0.0, 0.0, 0.0, 0.0, 2.2573512980480004, 0.0, 0.0, 0.0, 0.0, -5.2428804341760005, 0.0, 0.0, 0.0, 6.200231341732764, 0.0, 0.0, -4.800179103276979, 0.0, 2.432868286464, -0.627836977152],
            [3.353444120831001, -3.0618402842370007, 1.4234464359227261, -0.433222828324308, 0.086316365373, -0.008756732718999998, 2.0620557016290006, -1.6604263492396523, 0.652400365035711, -0.1538013064513099, 0.017692174268999997, 0.6456198120449184, -0.4393716744118054, 0.133721813951419, -0.018200673586866684, 0.13233201116448637, -0.06975827685359287, 0.012257596497277564, 0.017756795133000002, -0.005404241997000001, 0.0012131971830000004],
            [-0.7147596094720001, 1.3973951915520002, -1.3910592358844667, 0.9065329851831356, -0.38675256729599994, 0.08401366630399998, -2.6743252803840005, 4.61106491880641, -3.879391397196524, 1.9582909212049948, -0.4823543255039999, -5.094899181133329, 7.424352501531279, -4.838342079649598, 1.4100988398486825, -6.354312461862916, 7.17244424499606, -2.6986374348828237, -5.188157433216002, 3.381046417152001, -2.1568744385280008],
        ];
        const GOLDEN_I_FCHK: [[f64; 28]; 10] = [
            [0.043792318206849985, -0.283342293358107, 0.9573905986145885, -2.2098881988007064, 3.643538905396719, -4.103740688068963, 2.4137967269888496, 0.17381502029530935, -1.0172452827118923, 3.0313159425973555, -5.913550773263693, 7.552262274681536, -4.91103393818089, 0.3602806652084699, -1.859546754702579, 4.68326360591475, -7.076872236856549, 5.218064721004867, 0.5101501267434435, -2.2253592310375128, 4.341274565466623, -3.787471539172241, 0.5159730354463682, -1.7434309838476882, 1.9636372359462564, 0.3564998930556898, -0.6954670044856899, 0.12863409234564993],
            [0.77265415478272, 1.0086845233251944, 0.6876854808370464, 0.32027846872662546, 0.1065461094687547, 0.02421312472730889, 0.00287361357808, -3.8711676300588542, -4.571272414218434, -2.7485229391330557, -1.0818654122119473, -0.2787781387522591, -0.03657727352423258, 10.12891894492199, 10.548385333970105, 5.360239953653393, 1.6343073248308142, 0.24314121223720797, -18.104544571166997, -15.93479486621016, -6.272206489891233, -1.1041020488756368, 23.114477320666246, 15.75863422406725, 3.5812267374368596, -20.15969423259053, -7.935198793679253, 9.18222835145728],
            [2.3800073671206707, -5.400878350277459, 6.40051285296481, -5.181655589280281, 2.9963619727175983, -1.1836502678944645, 0.24418377837763006, -1.6618087231622953, 3.411081063333132, -3.5650874257299816, 2.4392703439205135, -1.0926002472871978, 0.24918953008304517, 0.6059657138901596, -1.0969499771476865, 0.9689490686053113, -0.5135305987201081, 0.13280274671324538, -0.1509449056504042, 0.2309368372942498, -0.1580094149908025, 0.04834902430586646, 0.026857206155796544, -0.031828136470815054, 0.012573041108946305, -0.0032644242534169286, 0.0022335534365484247, 0.00020721283072000008],
            [0.048441121093750025, 0.23953097988282568, 0.6185481059235025, 1.0911605652179805, 1.374914864208142, 1.1834947689272337, 0.5320116749919998, 0.1957143372213332, 0.8753768537535993, 1.9935843448662358, 2.9722530232551145, 2.9010054701752925, 1.4417118094204484, 0.412948014201458, 1.628904281780949, 3.135242247176318, 3.6207445919653205, 2.0403282067538346, 0.5952117734011688, 1.9843015796240648, 2.9584132641667873, 1.9725362889656224, 0.6128012019009407, 1.58245510843272, 1.3621405889527018, 0.4309938709959035, 0.6425726803938925, 0.1583021687957501],
            [0.00204805091251, -0.0034685700910675726, 0.0030677819373665584, -0.0018535396798582948, 0.0007999286536546571, -0.00023583269286128237, 3.630956544e-5, 0.026736894451979205, -0.04095864682005326, 0.031948272240996826, -0.016314011357104762, 0.0054536310224171545, -0.0009282776208369625, 0.18228270278883763, -0.2462679318576839, 0.16234750617697918, -0.0642147255545613, 0.012393643355061407, 0.848952414314437, -0.969352497737692, 0.49498850948307677, -0.11303774862489795, 2.824185379333621, -2.497854927829284, 0.7364104927551677, 6.4180994673391325, -3.2773273875774294, 7.617000276718753],
            [0.05168821438144001, -0.2294955531370184, 0.5321343633223939, -0.8428915998250601, 0.9536611937897947, -0.7370889257559636, 0.29751573976579, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.6417050891321594, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.4199643542525964, 0.0, 0.0, 0.0, 0.0, 0.0, 1.8628894284760475, 0.0, 0.0, 0.0, 0.0, 0.9796446654184128, 0.0, 0.0, 0.0, 0.36797815871131806, 0.0, 0.0, 0.09442323955016994, 0.0, 0.012653190184960004],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.79911560957952, 0.0, 0.0, 0.0, 0.0, 0.0, -7.18731578462106, 0.0, 0.0, 0.0, 0.0, 9.637777632778409, 0.0, 0.0, 0.0, -8.828572088870715, 0.0, 0.0, 5.776649236712138, 0.0, -2.5820516065779087, 0.60272349806592],
            [5.399045034537912, -5.449836793067637, 2.872859109993898, -1.03454300784608, 0.2661060423245766, -0.046758902877546145, 0.004290799032309999, 3.67029824839249, -3.351141878967056, 1.5579424532510369, -0.47415639881553273, 0.09447206907912384, -0.00958412295005604, 1.3030168974524594, -1.0492265501486575, 0.41225302443291123, -0.09718733640318375, 0.01117971837859125, 0.31601094843954974, -0.21505885810500433, 0.0654526959450013, -0.008908667322656818, 0.054742695163216254, -0.028857387198331263, 0.005070684429106987, 0.006478188962890693, -0.001971622727836298, 0.0004003550703900001],
            [0.6361360524300801, -1.3749418751533562, 1.551968682502685, -1.1966990824727124, 0.6591115576239149, -0.2479912094693183, 0.048727926456319993, 2.631354278310734, -5.144445442989524, 5.121119916711863, -3.3373590468459327, 1.4238115991945344, -0.30929240731566665, 5.684246770842921, -9.800763978534771, 8.245600557305366, -4.162324204493242, 1.02523841705394, 8.388221958983756, -12.223424737273703, 7.965827356874997, -2.3215811799685357, 8.841762967246007, -9.980159504377081, 3.7550423711419723, 6.366653476930208, -4.149055074853393, 2.394130626766081],
        ];

        for l in 0..=6usize {
            let monos = cart_monomials(l);
            assert_eq!(monos.len(), (l + 1) * (l + 2) / 2);
            for &[lx, ly, lz] in monos {
                assert_eq!((lx + ly + lz) as usize, l);
            }
        }

        let assert_rel = |got: f64, exp: f64, ctx: &str| {
            if exp == 0.0 {
                assert_eq!(got, 0.0, "{ctx}: got={got}, exp=0.0");
            } else {
                let rel = (got - exp).abs() / exp.abs();
                assert!(rel <= 1e-14, "{ctx}: got={got:.17e}, exp={exp:.17e}, rel={rel:.3e}");
            }
        };

        for (pi, &([x, y, z], rad)) in POINTS.iter().enumerate() {
            // Cartesian g (l = 4) must remain exact across all conventions.
            for conv in [
                ShellConvention::Fchk,
                ShellConvention::MoldenStandard,
                ShellConvention::MoldenFlipFg,
            ] {
                let terms = shell_cart_terms(4, false, conv);
                let mut out = [0.0_f64; 15];
                eval_angular(4, false, conv, x, y, z, rad, &mut out);
                for (i, list) in terms.iter().enumerate() {
                    let mut exp = 0.0;
                    for tm in list {
                        exp += tm.coeff * x.powi(tm.lx as i32) * y.powi(tm.ly as i32) * z.powi(tm.lz as i32);
                    }
                    assert_rel(out[i], exp * rad, &format!("l=4 {conv:?} p={pi} i={i}"));
                }
            }

            // Cartesian h (l = 5) and i (l = 6) against captured pre-refactor goldens.
            let mut h_out = [0.0_f64; 21];
            let mut i_out = [0.0_f64; 28];
            for conv in [
                ShellConvention::Fchk,
                ShellConvention::MoldenStandard,
                ShellConvention::MoldenFlipFg,
            ] {
                eval_angular(5, false, conv, x, y, z, rad, &mut h_out);
                for idx in 0..21 {
                    let exp = if conv == ShellConvention::Fchk {
                        GOLDEN_H_FCHK[pi][idx]
                    } else {
                        GOLDEN_H_FCHK[pi][20 - idx]
                    };
                    assert_rel(h_out[idx], exp, &format!("l=5 {conv:?} p={pi} i={idx}"));
                }
                eval_angular(6, false, conv, x, y, z, rad, &mut i_out);
                for idx in 0..28 {
                    let exp = if conv == ShellConvention::Fchk {
                        GOLDEN_I_FCHK[pi][idx]
                    } else {
                        GOLDEN_I_FCHK[pi][27 - idx]
                    };
                    assert_rel(i_out[idx], exp, &format!("l=6 {conv:?} p={pi} i={idx}"));
                }
            }
        }
    }

    #[test]
    fn density_from_orbitals_ctrl_matches_serial() {
        use crate::chem::orbital_eval::EvalControl;
        use std::sync::atomic::Ordering;

        let nbf = 48usize;
        let shells: Vec<Shell> = (0..nbf)
            .map(|i| {
                Shell::new(
                    [i as f64 * 0.3, 0.0, 0.0],
                    0,
                    true,
                    ShellConvention::Fchk,
                    vec![0.8],
                    &[1.0],
                    true,
                    true,
                )
            })
            .collect();
        let make_orb = |idx: usize, spin: Spin, occ: f64, seed: f64| Orbital {
            index_1based: idx,
            energy_eh: -1.0 + idx as f64 * 0.1,
            occ,
            spin,
            sym: "A".into(),
            coefs: (0..nbf)
                .map(|j| {
                    let v = ((j as f64 + 1.0) * seed + idx as f64 * 0.37).sin();
                    if (j + idx) % 13 == 0 {
                        v * 1e-15 // exercise ci.abs() < 1e-14 skip
                    } else {
                        v * 0.25
                    }
                })
                .collect(),
        };
        let orbitals = vec![
            make_orb(1, Spin::Alpha, 1.0, 0.71),
            make_orb(2, Spin::Beta, 1.0, 0.71 + 1e-6),
            make_orb(3, Spin::Alpha, 1.0, 1.13),
            make_orb(4, Spin::Beta, 1.0, 1.13 - 2e-6),
            make_orb(5, Spin::Alpha, 1.0, 1.91),
            make_orb(6, Spin::Alpha, 0.0, 2.33), // unoccupied skip
            make_orb(7, Spin::Beta, 0.5, 0.43),
            make_orb(8, Spin::Alpha, 0.5, 2.71),
        ];
        let wf_tot = Wavefunction {
            atoms: Vec::new(),
            coords_bohr: Vec::new(),
            nuclear_charges: Vec::new(),
            shells: shells.clone(),
            nbf,
            n_alpha: 4,
            n_beta: 3,
            unrestricted: true,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: orbitals.clone(),
            densities: Vec::new(),
        };
        let wf_unso = Wavefunction {
            occ_kind: OrbitalOccupationKind::SpinDensity,
            ..wf_tot.clone()
        };

        for (name, wf, spin_diff) in [
            ("total_false", &wf_tot, false),
            ("total_true", &wf_tot, true),
            ("unso_false", &wf_unso, false),
            ("unso_true", &wf_unso, true),
        ] {
            let serial = wf.density_from_orbitals(spin_diff);
            for threads in [0usize, 1, 4] {
                let ctrl = EvalControl {
                    threads,
                    ..EvalControl::default()
                };
                let got = wf
                    .density_from_orbitals_ctrl(spin_diff, Some(&ctrl))
                    .expect("expected non-cancelled density matrix");
                assert_eq!(got.len(), serial.len(), "{name} threads={threads} len mismatch");
                for (k, (&g, &s)) in got.iter().zip(&serial).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        s.to_bits(),
                        "{name} threads={threads} idx={k} mismatch: got={g:.17e} serial={s:.17e}"
                    );
                }
                assert_eq!(ctrl.progress.load(Ordering::Relaxed), 1000);
            }
        }

        let cancelled = EvalControl {
            threads: 4,
            ..EvalControl::default()
        };
        cancelled.cancel.store(true, Ordering::Relaxed);
        assert!(wf_tot.density_from_orbitals_ctrl(true, Some(&cancelled)).is_none());
    }
}
