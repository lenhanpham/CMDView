//! Analytic electrostatic potential (ESP) from a Gaussian wavefunction using
//! McMurchie-Davidson Hermite Coulomb integrals with pre-contracted Hermite densities.
//!
//! `V(C) = sum_A Z_A / |C - R_A| - sum_{mu,nu} P_{mu,nu} <phi_mu | 1/|r - C| | phi_nu>`

#[cfg(test)]
use crate::chem::basis::Shell;
use crate::chem::basis::{Wavefunction, prim_norm_axial};
use crate::chem::grid::{FieldKind, ScalarGrid};
use crate::chem::orbital_eval::{EvalControl, GridSpec};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};

const MAX_L_SUM: usize = 12; // Supports up to i-i shell pairs (6 + 6)
const MAX_HERMITE_LEN: usize = (MAX_L_SUM + 1) * (MAX_L_SUM + 2) * (MAX_L_SUM + 3) / 6; // 455
const FACTORIAL: [f64; MAX_L_SUM + 1] = [
    1.0,
    1.0,
    2.0,
    6.0,
    24.0,
    120.0,
    720.0,
    5_040.0,
    40_320.0,
    362_880.0,
    3_628_800.0,
    39_916_800.0,
    479_001_600.0,
];

/// One pre-contracted Gaussian primitive pair with Hermite Coulomb weights `D_{t,u,v}`.
pub(crate) struct HermitePair {
    pub(crate) p: [f64; 3],
    pub(crate) gamma: f64,
    pub(crate) l_sum: usize,
    /// Non-zero `(t, u, v, weight)` entries (sparse for fast evaluation).
    pub(crate) terms: Vec<(u8, u8, u8, f64)>,
}

/// Pre-contracted wavefunction density ready for fast ESP evaluation at arbitrary points.
pub(crate) struct EspEvaluator {
    pub(crate) nuc_coords: Vec<[f64; 3]>,
    pub(crate) nuc_charges: Vec<f64>,
    pub(crate) pairs: Vec<HermitePair>,
}

impl EspEvaluator {
    /// Pre-contract the density matrix `lower_tri` with all significant primitive pairs.
    pub(crate) fn new(wf: &Wavefunction, lower_tri: &[f64]) -> Self {
        let mut offsets = Vec::with_capacity(wf.shells.len());
        let mut cart_all = Vec::with_capacity(wf.shells.len());
        let mut prim_weights_all = Vec::with_capacity(wf.shells.len());
        let mut acc = 0usize;
        for sh in &wf.shells {
            offsets.push(acc);
            acc += sh.nbf();
            cart_all.push(sh.basis_cart_terms());
            prim_weights_all.push(
                sh.exps
                    .iter()
                    .zip(&sh.norm_coefs)
                    .map(|(&e, &c)| {
                        let pn = prim_norm_axial(e, sh.l);
                        if pn > 0.0 { c.abs() / pn } else { 0.0 }
                    })
                    .collect::<Vec<f64>>(),
            );
        }

        let mut pairs = Vec::new();
        for sa in 0..wf.shells.len() {
            let sha = &wf.shells[sa];
            let off_a = offsets[sa];
            let ta = &cart_all[sa];
            let pwa = &prim_weights_all[sa];
            let la = sha.l as usize;

            for sb in sa..wf.shells.len() {
                let shb = &wf.shells[sb];
                let off_b = offsets[sb];
                let tb = &cart_all[sb];
                let pwb = &prim_weights_all[sb];
                let lb = shb.l as usize;
                let l_sum = la + lb;
                if l_sum > MAX_L_SUM {
                    continue;
                }

                // Extract shell-pair density block (doubled for off-diagonal shell pairs sa < sb)
                let sym_fac = if sa == sb { 1.0 } else { 2.0 };
                let mut p_block = vec![0.0f64; ta.len() * tb.len()];
                let mut p_max = 0.0f64;
                for ia in 0..ta.len() {
                    let mu = off_a + ia;
                    for ib in 0..tb.len() {
                        let nu = off_b + ib;
                        let (hi, lo) = if mu >= nu { (mu, nu) } else { (nu, mu) };
                        let v = lower_tri[hi * (hi + 1) / 2 + lo] * sym_fac;
                        p_block[ia * tb.len() + ib] = v;
                        p_max = p_max.max(v.abs());
                    }
                }
                if p_max < 1e-11 {
                    continue;
                }

                let ab = [
                    sha.center[0] - shb.center[0],
                    sha.center[1] - shb.center[1],
                    sha.center[2] - shb.center[2],
                ];
                let rab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

                // Pre-contract Cartesian monomial weights `W[(lx1,ly1,lz1),(lx2,ly2,lz2)]` once per shell pair
                let mut cart_pairs: Vec<([u8; 3], [u8; 3], f64)> = Vec::new();
                for (ia, list_a) in ta.iter().enumerate() {
                    for (ib, list_b) in tb.iter().enumerate() {
                        let p_val = p_block[ia * tb.len() + ib];
                        if p_val.abs() < 1e-12 {
                            continue;
                        }
                        for ca in list_a {
                            for cb in list_b {
                                let w = p_val * ca.coeff * cb.coeff;
                                if w.abs() < 1e-13 {
                                    continue;
                                }
                                let ka = [ca.lx, ca.ly, ca.lz];
                                let kb = [cb.lx, cb.ly, cb.lz];
                                if let Some(entry) =
                                    cart_pairs.iter_mut().find(|e| e.0 == ka && e.1 == kb)
                                {
                                    entry.2 += w;
                                } else {
                                    cart_pairs.push((ka, kb, w));
                                }
                            }
                        }
                    }
                }
                cart_pairs.retain(|e| e.2.abs() > 1e-13);
                if cart_pairs.is_empty() {
                    continue;
                }

                for ((&ea, &ca), &wa) in sha.exps.iter().zip(&sha.norm_coefs).zip(pwa) {
                    for ((&eb, &cb), &wb) in shb.exps.iter().zip(&shb.norm_coefs).zip(pwb) {
                        let gamma = ea + eb;
                        let mu = ea * eb / gamma;
                        let arg = mu * rab2;
                        if arg > 64.0 {
                            continue;
                        }
                        let exp_neg_arg = (-arg).exp();
                        let pair_bound_eh = wa
                            * wb
                            * p_max
                            * 2.0
                            * gamma.sqrt()
                            * (1.0 + 2.0 * arg).powi((l_sum / 2 + 1) as i32)
                            * exp_neg_arg;
                        if pair_bound_eh < 1e-14 {
                            continue;
                        }
                        let pref = (2.0 * PI / gamma) * ca * cb * exp_neg_arg;
                        let p = [
                            (ea * sha.center[0] + eb * shb.center[0]) / gamma,
                            (ea * sha.center[1] + eb * shb.center[1]) / gamma,
                            (ea * sha.center[2] + eb * shb.center[2]) / gamma,
                        ];
                        let ex = hermite_e(la, lb, p[0] - sha.center[0], p[0] - shb.center[0], gamma);
                        let ey = hermite_e(la, lb, p[1] - sha.center[1], p[1] - shb.center[1], gamma);
                        let ez = hermite_e(la, lb, p[2] - sha.center[2], p[2] - shb.center[2], gamma);

                        let n_herm = hermite_len(l_sum);
                        let mut d_herm = [0.0f64; MAX_HERMITE_LEN];
                        for &(ka, kb, w) in &cart_pairs {
                            let pw = pref * w;
                            let t_max = (ka[0] + kb[0]) as usize;
                            let u_max = (ka[1] + kb[1]) as usize;
                            let v_max = (ka[2] + kb[2]) as usize;
                            for t in 0..=t_max {
                                let wt = pw * ex[ka[0] as usize][kb[0] as usize][t];
                                if wt == 0.0 {
                                    continue;
                                }
                                for u in 0..=u_max {
                                    let wtu = wt * ey[ka[1] as usize][kb[1] as usize][u];
                                    if wtu == 0.0 {
                                        continue;
                                    }
                                    for v in 0..=v_max {
                                        let w_all = wtu * ez[ka[2] as usize][kb[2] as usize][v];
                                        if w_all != 0.0 {
                                            d_herm[hermite_idx(t, u, v)] += w_all;
                                        }
                                    }
                                }
                            }
                        }

                        // Scale-invariant Indritz-Cramer upper bound on sup_R |R^0_{t,u,v}(gamma, R)|:
                        // |R^0_{t,u,v}| <= (2*gamma)^((t+u+v)/2) * sqrt(t! u! v!) / (t + u + v + 1).
                        let sqrt_2g = (2.0 * gamma).sqrt();
                        let mut two_g_half_pow = [1.0f64; MAX_L_SUM + 1];
                        for ord in 1..=l_sum {
                            two_g_half_pow[ord] = two_g_half_pow[ord - 1] * sqrt_2g;
                        }

                        let mut terms = Vec::new();
                        let mut eff_l = 0usize;
                        for ord in 0..=l_sum {
                            let ord_scale = two_g_half_pow[ord] / (ord + 1) as f64;
                            for t in (0..=ord).rev() {
                                for u in (0..=(ord - t)).rev() {
                                    let v = ord - t - u;
                                    let val = d_herm[hermite_idx(t, u, v)];
                                    let r_bound = ord_scale
                                        * (FACTORIAL[t] * FACTORIAL[u] * FACTORIAL[v]).sqrt();
                                    if val.abs() * r_bound > 1e-14 {
                                        terms.push((t as u8, u as u8, v as u8, val));
                                        eff_l = eff_l.max(ord);
                                    }
                                }
                            }
                        }
                        if !terms.is_empty() && n_herm <= MAX_HERMITE_LEN {
                            pairs.push(HermitePair {
                                p,
                                gamma,
                                l_sum: eff_l,
                                terms,
                            });
                        }
                    }
                }
            }
        }

        Self {
            nuc_coords: wf.coords_bohr.clone(),
            nuc_charges: wf.nuclear_charges.clone(),
            pairs,
        }
    }

    /// Evaluate ESP (in atomic units / Hartree per e) at a single Bohr coordinate `c`.
    pub(crate) fn eval_point(&self, c: [f64; 3]) -> f64 {
        let mut v_nuc = 0.0;
        for (r, &q) in self.nuc_coords.iter().zip(&self.nuc_charges) {
            if q == 0.0 {
                continue;
            }
            let dx = c[0] - r[0];
            let dy = c[1] - r[1];
            let dz = c[2] - r[2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d > 1e-6 {
                v_nuc += q / d;
            }
        }

        let mut v_elec = 0.0;
        let mut f_buf = [0.0f64; MAX_L_SUM + 1];
        let mut r_buf = [0.0f64; MAX_HERMITE_LEN];
        let mut tmp_buf = [0.0f64; MAX_HERMITE_LEN];

        for pair in &self.pairs {
            let dx = pair.p[0] - c[0];
            let dy = pair.p[1] - c[1];
            let dz = pair.p[2] - c[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let t_arg = pair.gamma * r2;
            let l = pair.l_sum;
            if l == 0 {
                let f0 = boys_f0(t_arg);
                v_elec += pair.terms[0].3 * f0;
            } else {
                boys_vec(l, t_arg, &mut f_buf[..=l]);
                hermite_coulomb_r(l, pair.gamma, dx, dy, dz, &f_buf[..=l], &mut r_buf, &mut tmp_buf);
                let mut acc = 0.0;
                for &(ti, ui, vi, w) in &pair.terms {
                    acc += w * r_buf[hermite_idx(ti as usize, ui as usize, vi as usize)];
                }
                v_elec += acc;
            }
        }

        v_nuc - v_elec
    }

    /// Evaluate ESP at a list of Bohr points in parallel with progress & cancellation support.
    pub(crate) fn eval_points(
        &self,
        points_bohr: &[[f64; 3]],
        ctrl: Option<&EvalControl>,
    ) -> Option<Vec<f32>> {
        let n = points_bohr.len();
        if n == 0 {
            return Some(Vec::new());
        }
        let mut out = vec![0.0f32; n];
        let n_threads = std::thread::available_parallelism()
            .map(|t| t.get().min(8))
            .unwrap_or(1)
            .min(n.div_ceil(64).max(1));
        let done = AtomicUsize::new(0);
        let chunk = n.div_ceil(n_threads).max(1);

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for (t, out_chunk) in out.chunks_mut(chunk).enumerate() {
                let start = t * chunk;
                let pts = &points_bohr[start..start + out_chunk.len()];
                let done = &done;
                handles.push(s.spawn(move || {
                    for (local_i, (&pt, slot)) in pts.iter().zip(out_chunk.iter_mut()).enumerate() {
                        if (local_i & 63) == 0 {
                            if ctrl.is_some_and(EvalControl::is_cancelled) {
                                return;
                            }
                            let cur = done.fetch_add(64.min(pts.len() - local_i), Ordering::Relaxed)
                                + 64.min(pts.len() - local_i);
                            if let Some(c) = ctrl {
                                c.set_progress(cur.min(n), n);
                            }
                        }
                        *slot = self.eval_point(pt) as f32;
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
        if let Some(c) = ctrl {
            c.set_progress(n, n);
        }
        Some(out)
    }

    /// Evaluate ESP on a full 3D grid (for Cube export).
    #[allow(dead_code)]
    pub(crate) fn eval_on_grid(
        &self,
        spec: GridSpec,
        label: String,
        ctrl: Option<&EvalControl>,
    ) -> Option<ScalarGrid> {
        let [nx, ny, nz] = spec.dims;
        let mut pts = Vec::with_capacity(nx * ny * nz);
        for i in 0..nx {
            let fi = i as f64;
            for j in 0..ny {
                let fj = j as f64;
                for k in 0..nz {
                    let fk = k as f64;
                    pts.push([
                        spec.origin[0] + fi * spec.axes[0][0] + fj * spec.axes[1][0] + fk * spec.axes[2][0],
                        spec.origin[1] + fi * spec.axes[0][1] + fj * spec.axes[1][1] + fk * spec.axes[2][1],
                        spec.origin[2] + fi * spec.axes[0][2] + fj * spec.axes[1][2] + fk * spec.axes[2][2],
                    ]);
                }
            }
        }
        let data = self.eval_points(&pts, ctrl)?;
        Some(ScalarGrid::new(
            spec.origin,
            spec.axes,
            spec.dims,
            data,
            FieldKind::Potential,
            label,
            false,
        ))
    }
}

/// Evaluate electronic potential of a single shell at `c` (used in unit tests for point-charge limit).
#[cfg(test)]
pub(crate) fn eval_single_shell_esp(shell: &Shell, c: [f64; 3]) -> f64 {
    let wf = Wavefunction {
        atoms: Vec::new(),
        coords_bohr: Vec::new(),
        nuclear_charges: Vec::new(),
        shells: vec![shell.clone()],
        nbf: shell.nbf(),
        n_alpha: 0,
        n_beta: 0,
        unrestricted: false,
        occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
        orbitals: Vec::new(),
        densities: Vec::new(),
    };
    let mut dm = vec![0.0f64; wf.nbf * (wf.nbf + 1) / 2];
    dm[0] = 1.0;
    EspEvaluator::new(&wf, &dm).eval_point(c)
}

#[inline]
const fn hermite_len(l: usize) -> usize {
    (l + 1) * (l + 2) * (l + 3) / 6
}

/// Dense index for `(t, u, v)` grouped by `ord = t + u + v`.
#[inline]
const fn hermite_idx(t: usize, u: usize, v: usize) -> usize {
    let ord = t + u + v;
    let base = ord * (ord + 1) * (ord + 2) / 6;
    let rem = ord - t;
    base + rem * (rem + 1) / 2 + v
}

/// 1D McMurchie-Davidson Hermite expansion `e[i][j][t]` for `0 <= i <= la`, `0 <= j <= lb`, `0 <= t <= i+j`.
fn hermite_e(la: usize, lb: usize, pa: f64, pb: f64, gamma: f64) -> [[[f64; 13]; 7]; 7] {
    let mut e = [[[0.0f64; 13]; 7]; 7];
    let inv2g = 0.5 / gamma;
    e[0][0][0] = 1.0;
    for i in 0..la {
        for t in 0..=(i + 1) {
            let mut v = pa * e[i][0][t];
            if t > 0 {
                v += inv2g * e[i][0][t - 1];
            }
            if t + 1 <= i {
                v += (t + 1) as f64 * e[i][0][t + 1];
            }
            e[i + 1][0][t] = v;
        }
    }
    for j in 0..lb {
        for i in 0..=la {
            for t in 0..=(i + j + 1) {
                let mut v = pb * e[i][j][t];
                if t > 0 {
                    v += inv2g * e[i][j][t - 1];
                }
                if t + 1 <= i + j {
                    v += (t + 1) as f64 * e[i][j][t + 1];
                }
                e[i][j + 1][t] = v;
            }
        }
    }
    e
}

/// Build Hermite Coulomb auxiliary integrals `R_{t,u,v}^0` into `out` for all `t+u+v <= l_max`.
fn hermite_coulomb_r(
    l_max: usize,
    gamma: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    boys: &[f64],
    out: &mut [f64; MAX_HERMITE_LEN],
    tmp: &mut [f64; MAX_HERMITE_LEN],
) {
    let neg2g = -2.0 * gamma;
    // Start at n = l_max with only (0, 0, 0)
    let mut pow_neg2g = [1.0f64; MAX_L_SUM + 1];
    for n in 1..=l_max {
        pow_neg2g[n] = pow_neg2g[n - 1] * neg2g;
    }

    // Track which buffer holds `R^{n+1}` and which receives `R^n`
    let mut prev_is_out = true;
    out[0] = pow_neg2g[l_max] * boys[l_max];

    for n in (0..l_max).rev() {
        let max_ord = l_max - n;
        let (prev, cur): (&[f64; MAX_HERMITE_LEN], &mut [f64; MAX_HERMITE_LEN]) = if prev_is_out {
            (&*out, tmp)
        } else {
            (&*tmp, out)
        };
        cur[0] = pow_neg2g[n] * boys[n];
        for ord in 1..=max_ord {
            for t in (0..=ord).rev() {
                for u in (0..=(ord - t)).rev() {
                    let v = ord - t - u;
                    let val = if t > 0 {
                        let mut s = dx * prev[hermite_idx(t - 1, u, v)];
                        if t > 1 {
                            s += (t - 1) as f64 * prev[hermite_idx(t - 2, u, v)];
                        }
                        s
                    } else if u > 0 {
                        let mut s = dy * prev[hermite_idx(0, u - 1, v)];
                        if u > 1 {
                            s += (u - 1) as f64 * prev[hermite_idx(0, u - 2, v)];
                        }
                        s
                    } else {
                        let mut s = dz * prev[hermite_idx(0, 0, v - 1)];
                        if v > 1 {
                            s += (v - 1) as f64 * prev[hermite_idx(0, 0, v - 2)];
                        }
                        s
                    };
                    cur[hermite_idx(t, u, v)] = val;
                }
            }
        }
        prev_is_out = !prev_is_out;
    }

    if !prev_is_out {
        let n_len = hermite_len(l_max);
        out[..n_len].copy_from_slice(&tmp[..n_len]);
    }
}

/// Fast `F_0(T) = int_0^1 exp(-T u^2) du`.
#[inline]
pub(crate) fn boys_f0(t: f64) -> f64 {
    if t < 1e-8 {
        1.0 - t / 3.0 + t * t / 10.0
    } else if t >= 36.0 {
        0.5 * (PI / t).sqrt()
    } else if t < 18.0 {
        let mut sum = 1.0;
        let mut term = 1.0;
        let two_t = 2.0 * t;
        for k in 1..60 {
            term *= two_t / (2 * k + 1) as f64;
            sum += term;
            if term < 1e-16 * sum {
                break;
            }
        }
        (-t).exp() * sum
    } else {
        let sq = t.sqrt();
        0.5 * (PI / t).sqrt() * (1.0 - erfc_large(sq))
    }
}

/// Compute Boys functions `F_0(T) ..= F_{m_max}(T)` accurate to `< 1e-13` for all `T >= 0`.
pub(crate) fn boys_vec(m_max: usize, t: f64, out: &mut [f64]) {
    if t < 1e-10 {
        for (m, slot) in out.iter_mut().enumerate().take(m_max + 1) {
            let d = (2 * m + 1) as f64;
            *slot = 1.0 / d - t / (d + 2.0);
        }
        return;
    }
    if t >= 42.0 {
        out[0] = 0.5 * (PI / t).sqrt();
        let inv2t = 0.5 / t;
        for m in 0..m_max {
            out[m + 1] = (2 * m + 1) as f64 * out[m] * inv2t;
        }
        return;
    }
    let exp_mt = (-t).exp();
    if t < 18.0 {
        // Positive-term series for F_{m_max}(T) + stable downward recursion
        let mut sum = 1.0 / (2 * m_max + 1) as f64;
        let mut term = sum;
        let two_t = 2.0 * t;
        for k in 1..96 {
            term *= two_t / (2 * (m_max + k) + 1) as f64;
            sum += term;
            if term < 1e-16 * sum {
                break;
            }
        }
        out[m_max] = exp_mt * sum;
        for m in (1..=m_max).rev() {
            out[m - 1] = (two_t * out[m] + exp_mt) / (2 * m - 1) as f64;
        }
    } else {
        // 18 <= T < 36: accurate erfc continued fraction + stable upward recursion
        let sq = t.sqrt();
        out[0] = 0.5 * (PI / t).sqrt() * (1.0 - erfc_large(sq));
        let inv2t = 0.5 / t;
        for m in 0..m_max {
            out[m + 1] = ((2 * m + 1) as f64 * out[m] - exp_mt) * inv2t;
        }
    }
}

/// Continued-fraction `erfc(x)` accurate to 15+ digits for `x >= 4.0`.
#[inline]
fn erfc_large(x: f64) -> f64 {
    let mut cf = x;
    for k in (1..=16).rev() {
        cf = x + (0.5 * k as f64) / cf;
    }
    (-x * x).exp() / (PI.sqrt() * cf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::{
        Atom,
        basis::{Orbital, Shell, ShellConvention, Spin},
    };

    #[test]
    fn esp_evaluator_handles_h_and_i_shell_pairs_up_to_l_sum_12() {
        // Tight pure i-shell (l = 6) with 2 electrons in i_0 (l_sum = 12) + nuclear charge +2.0:
        // Neutral system must screen to ~0 far from origin (if l_sum=12 pair were skipped, V = +2/5 = +0.4).
        let sh_i = Shell::new(
            [0.0, 0.0, 0.0],
            6,
            true,
            ShellConvention::MoldenFlipFg,
            vec![35.0],
            &[1.0],
            true,
            true,
        );
        let mut coefs = vec![0.0_f64; 13];
        coefs[0] = 1.0;
        let wf = Wavefunction {
            atoms: vec![Atom {
                s: "He".into(),
                p: [0.0; 3],
            }],
            coords_bohr: vec![[0.0; 3]],
            nuclear_charges: vec![2.0],
            shells: vec![sh_i],
            nbf: 13,
            n_alpha: 1,
            n_beta: 1,
            unrestricted: false,
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals: vec![Orbital {
                index_1based: 1,
                energy_eh: -0.5,
                occ: 2.0,
                spin: Spin::Alpha,
                sym: String::new(),
                coefs,
            }],
            densities: Vec::new(),
        };
        let dm = wf.total_density_lower_tri().unwrap();
        let esp = EspEvaluator::new(&wf, &dm);
        assert!(
            !esp.pairs.is_empty(),
            "EspEvaluator must retain i-i shell pairs (l_sum = 12)"
        );
        // At r = 5.0 Bohr along (3, 4, 0), tight alpha=35 2e- i_0 multipole expansion decays as O(1/r^13) +
        // small quadrupole/hexadecapole O(alpha^-1 / r^3) < 0.005, cancelling +2/5 = +0.40 nuclear potential!
        let v = esp.eval_point([3.0, 4.0, 0.0]);
        assert!(
            v.abs() < 0.005,
            "neutral tight i-shell ESP at r=5 Bohr should cancel nuclear +0.40, got {v}"
        );

        // 2. Two-center off-axis h-i (l_sum = 11) + i-i (l_sum = 12) cationic system (Q_nuc = 5,
        //    2 electrons in mixed h+3 / i+4 / i-6 MO -> net charge Q_net = +3.0) exercises
        //    non-zero PA/PB odd Hermite terms and high-|m| components.
        let c_a = [-0.25, 0.15, -0.10];
        let c_b = [0.35, -0.20, 0.25];
        let sh_h = Shell::new(c_a, 5, true, ShellConvention::MoldenFlipFg, vec![6.0], &[1.0], true, true);
        let sh_i2 = Shell::new(c_b, 6, true, ShellConvention::MoldenFlipFg, vec![5.5], &[1.0], true, true);
        let s2 = crate::chem::basis::compute_overlap_matrix(&[sh_h.clone(), sh_i2.clone()]);
        // Normalize a mixed MO coupling h+3 (idx 5), h+5 (idx 9), i+4 (idx 11+7=18), i-6 (idx 11+12=23)
        let mut raw_c = vec![0.0_f64; 24];
        raw_c[5] = 0.5;
        raw_c[9] = -0.35;
        raw_c[18] = 0.6;
        raw_c[23] = -0.45;
        let mut norm2 = 0.0;
        for i in 0..24 {
            for j in 0..24 {
                norm2 += raw_c[i] * s2[i * 24 + j] * raw_c[j];
            }
        }
        for c in &mut raw_c {
            *c /= norm2.sqrt();
        }
        let wf2 = Wavefunction {
            atoms: vec![
                Atom { s: "Li".into(), p: [0.0; 3] },
                Atom { s: "He".into(), p: [0.0; 3] },
            ],
            coords_bohr: vec![c_a, c_b],
            nuclear_charges: vec![3.0, 2.0],
            shells: vec![sh_h, sh_i2],
            nbf: 24,
            n_alpha: 1,
            n_beta: 1,
            unrestricted: false,
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals: vec![Orbital {
                index_1based: 1,
                energy_eh: -0.8,
                occ: 2.0,
                spin: Spin::Alpha,
                sym: String::new(),
                coefs: raw_c,
            }],
            densities: Vec::new(),
        };
        let dm2 = wf2.total_density_lower_tri().unwrap();
        let esp2 = EspEvaluator::new(&wf2, &dm2);
        assert!(esp2.pairs.iter().any(|p| p.l_sum >= 11));
        // Antisymmetric average 0.5*(V(+R) + V(-R)) around charge centroid cancels O(1/R^2) dipole,
        // matching Q_net / R = +3.0 / 30.0 = +0.10 to < 5e-5!
        let r_far = 30.0_f64;
        let v_sym = 0.5 * (esp2.eval_point([0.0, 0.0, r_far]) + esp2.eval_point([0.0, 0.0, -r_far]));
        assert!(
            (v_sym - (3.0 / r_far)).abs() < 5e-5,
            "two-center h-i cationic far-field ESP = {v_sym}, expected {}",
            3.0 / r_far
        );
    }

    #[test]
    fn esp_near_center_matches_analytic_for_tight_and_diffuse_high_l_shells() {
        // For any normalized pure spherical harmonic shell (l, m) with single exponent alpha,
        // <phi_{l,m} | 1/r | phi_{l,m}> = (2^(l+1) * l! / (2l+1)!!) * sqrt(2 * alpha / pi).
        // Electronic ESP at the shell center (with 0 nuclear charge and P_{m,m} = 1) is -<1/r>.
        for &(l, alpha, analytic_coeff) in &[
            (6u8, 35.0_f64, 2048.0 / 3003.0), // 2^7 * 6! / 13!! = 92160 / 135135 = 2048 / 3003
            (6u8, 6.0_f64, 2048.0 / 3003.0),
            (6u8, 0.01_f64, 2048.0 / 3003.0), // diffuse aug-cc-pV6Z regime
            (5u8, 35.0_f64, 512.0 / 693.0),   // 2^6 * 5! / 11!! = 7680 / 10395 = 512 / 693
        ] {
            let sh = Shell::new(
                [0.0, 0.0, 0.0],
                l,
                true,
                ShellConvention::MoldenFlipFg,
                vec![alpha],
                &[1.0],
                true,
                true,
            );
            let expected = -analytic_coeff * (2.0 * alpha / PI).sqrt();
            let v_m0 = eval_single_shell_esp(&sh, [0.0, 0.0, 0.0]);
            assert!(
                (v_m0 - expected).abs() < 1e-11,
                "near-center ESP mismatch for l={l}, alpha={alpha} (m=0): got {v_m0:.12}, expected {expected:.12}"
            );

            // Also verify highest-|m| component (index nbf - 1) at the origin
            let nbf = sh.nbf();
            let wf = Wavefunction {
                atoms: Vec::new(),
                coords_bohr: Vec::new(),
                nuclear_charges: Vec::new(),
                shells: vec![sh],
                nbf,
                n_alpha: 0,
                n_beta: 0,
                unrestricted: false,
                occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
                orbitals: Vec::new(),
                densities: Vec::new(),
            };
            let mut dm = vec![0.0f64; nbf * (nbf + 1) / 2];
            let last = nbf - 1;
            dm[last * (last + 1) / 2 + last] = 1.0;
            let v_hi_m = EspEvaluator::new(&wf, &dm).eval_point([0.0, 0.0, 0.0]);
            assert!(
                (v_hi_m - expected).abs() < 1e-11,
                "near-center ESP mismatch for l={l}, alpha={alpha} (highest |m|): got {v_hi_m:.12}, expected {expected:.12}"
            );
        }
    }
}
