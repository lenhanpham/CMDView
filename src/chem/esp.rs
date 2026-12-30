//! Analytic electrostatic potential (ESP) from a Gaussian wavefunction using
//! McMurchie-Davidson Hermite Coulomb integrals with pre-contracted Hermite densities.
//!
//! `V(C) = sum_A Z_A / |C - R_A| - sum_{mu,nu} P_{mu,nu} <phi_mu | 1/|r - C| | phi_nu>`

#[cfg(test)]
use crate::chem::basis::Shell;
use crate::chem::basis::{Wavefunction, prim_norm_axial};
use crate::chem::grid::{FieldKind, ScalarGrid};
use crate::chem::orbital_eval::{parallel_units, EvalControl, GridSpec, voxel_bohr};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const POINT_UNIT: usize = 256;

const MAX_L_SUM: usize = 12; // Supports up to i-i shell pairs (6 + 6)
const MAX_HERMITE_LEN: usize = (MAX_L_SUM + 1) * (MAX_L_SUM + 2) * (MAX_L_SUM + 3) / 6; // 455
type CartPairKey = (u8, u8, u8, u8, u8, u8);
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
    /// Start offset into `EspEvaluator::{term_index, term_weight}`.
    pub(crate) term_start: u32,
    /// Number of non-zero Hermite terms for this pair.
    pub(crate) term_count: u32,
}

/// Pre-contracted wavefunction density ready for fast ESP evaluation at arbitrary points.
pub(crate) struct EspEvaluator {
    pub(crate) nuc_coords: Vec<[f64; 3]>,
    pub(crate) nuc_charges: Vec<f64>,
    /// Partitioned so `pairs[..n_lo]` have `l_sum <= 8` and `pairs[n_lo..]` have `9 <= l_sum <= 12`.
    pub(crate) pairs: Vec<HermitePair>,
    /// Number of leading pairs with `l_sum <= 8`.
    #[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
    pub(crate) n_lo: usize,
    /// Flattened dense Hermite indices (`< MAX_HERMITE_LEN`), contiguous per pair.
    pub(crate) term_index: Vec<u16>,
    /// Flattened Hermite weights parallel to `term_index`.
    pub(crate) term_weight: Vec<f64>,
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

        let mut lo_pairs = Vec::new();
        let mut lo_index = Vec::new();
        let mut lo_weight = Vec::new();
        let mut hi_pairs = Vec::new();
        let mut hi_index = Vec::new();
        let mut hi_weight = Vec::new();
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
                let mut cart_map: HashMap<CartPairKey, f64> = HashMap::new();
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
                                let key = (ca.lx, ca.ly, ca.lz, cb.lx, cb.ly, cb.lz);
                                *cart_map.entry(key).or_insert(0.0) += w;
                            }
                        }
                    }
                }
                let mut cart_pairs: Vec<(CartPairKey, f64)> = cart_map
                    .into_iter()
                    .filter(|&(_, w)| w.abs() > 1e-13)
                    .collect();
                if cart_pairs.is_empty() {
                    continue;
                }
                cart_pairs.sort_unstable_by_key(|&(k, _)| k);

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

                        let mut d_herm = [0.0f64; MAX_HERMITE_LEN];
                        for &((kax, kay, kaz, kbx, kby, kbz), w) in &cart_pairs {
                            let pw = pref * w;
                            let t_max = (kax + kbx) as usize;
                            let u_max = (kay + kby) as usize;
                            let v_max = (kaz + kbz) as usize;
                            for t in 0..=t_max {
                                let wt = pw * ex[kax as usize][kbx as usize][t];
                                if wt == 0.0 {
                                    continue;
                                }
                                for u in 0..=u_max {
                                    let wtu = wt * ey[kay as usize][kby as usize][u];
                                    if wtu == 0.0 {
                                        continue;
                                    }
                                    for v in 0..=v_max {
                                        let w_all = wtu * ez[kaz as usize][kbz as usize][v];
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

                        let mut terms: Vec<(u16, f64)> = Vec::new();
                        let mut eff_l = 0usize;
                        for ord in 0..=l_sum {
                            let ord_scale = two_g_half_pow[ord] / (ord + 1) as f64;
                            for t in (0..=ord).rev() {
                                for u in (0..=(ord - t)).rev() {
                                    let v = ord - t - u;
                                    let hi = hermite_idx(t, u, v);
                                    let val = d_herm[hi];
                                    let r_bound = ord_scale
                                        * (FACTORIAL[t] * FACTORIAL[u] * FACTORIAL[v]).sqrt();
                                    if val.abs() * r_bound > 1e-14 {
                                        terms.push((hi as u16, val));
                                        eff_l = eff_l.max(ord);
                                    }
                                }
                            }
                        }
                        if !terms.is_empty() {
                            let (dst_pairs, dst_idx, dst_wt) = if eff_l <= 8 {
                                (&mut lo_pairs, &mut lo_index, &mut lo_weight)
                            } else {
                                (&mut hi_pairs, &mut hi_index, &mut hi_weight)
                            };
                            let term_start = u32::try_from(dst_idx.len())
                                .expect("ESP Hermite term count exceeds u32::MAX");
                            let term_count = u32::try_from(terms.len())
                                .expect("ESP Hermite term count exceeds u32::MAX");
                            for (hi, val) in terms {
                                dst_idx.push(hi);
                                dst_wt.push(val);
                            }
                            dst_pairs.push(HermitePair {
                                p,
                                gamma,
                                l_sum: eff_l,
                                term_start,
                                term_count,
                            });
                        }
                    }
                }
            }
        }

        let n_lo = lo_pairs.len();
        let hi_term_offset =
            u32::try_from(lo_index.len()).expect("ESP Hermite term count exceeds u32::MAX");
        for pr in &mut hi_pairs {
            pr.term_start = pr
                .term_start
                .checked_add(hi_term_offset)
                .expect("ESP Hermite term count exceeds u32::MAX");
        }
        lo_pairs.extend(hi_pairs);
        lo_index.extend(hi_index);
        lo_weight.extend(hi_weight);

        Self {
            nuc_coords: wf.coords_bohr.clone(),
            nuc_charges: wf.nuclear_charges.clone(),
            pairs: lo_pairs,
            n_lo,
            term_index: lo_index,
            term_weight: lo_weight,
        }
    }

    /// Evaluate the nuclear potential contribution `sum_A Z_A / |c - R_A|` (Hartree per e).
    pub(crate) fn eval_nuclear_at(&self, c: [f64; 3]) -> f64 {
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
        v_nuc
    }

    /// Evaluate the electronic contribution of pre-contracted Hermite pair `k` at Bohr coordinate `c`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn eval_pair_at(&self, k: usize, c: [f64; 3]) -> f64 {
        let mut f_buf = [0.0f64; MAX_L_SUM + 1];
        let mut r_buf = [0.0f64; MAX_HERMITE_LEN];
        let mut tmp_buf = [0.0f64; MAX_HERMITE_LEN];
        self.eval_pair_with_bufs(&self.pairs[k], c, &mut f_buf, &mut r_buf, &mut tmp_buf)
    }

    #[inline]
    fn eval_pair_with_bufs(
        &self,
        pair: &HermitePair,
        c: [f64; 3],
        f_buf: &mut [f64; MAX_L_SUM + 1],
        r_buf: &mut [f64; MAX_HERMITE_LEN],
        tmp_buf: &mut [f64; MAX_HERMITE_LEN],
    ) -> f64 {
        let dx = pair.p[0] - c[0];
        let dy = pair.p[1] - c[1];
        let dz = pair.p[2] - c[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        let t_arg = pair.gamma * r2;
        let l = pair.l_sum;
        let start = pair.term_start as usize;
        let end = start + pair.term_count as usize;
        if l == 0 {
            self.term_weight[start] * boys_f0(t_arg)
        } else {
            boys_vec(l, t_arg, &mut f_buf[..=l]);
            hermite_coulomb_r(l, pair.gamma, dx, dy, dz, &f_buf[..=l], r_buf, tmp_buf);
            let mut acc = 0.0;
            for (&hi, &w) in self.term_index[start..end]
                .iter()
                .zip(&self.term_weight[start..end])
            {
                acc += w * r_buf[hi as usize];
            }
            acc
        }
    }

    /// Evaluate ESP (in atomic units / Hartree per e) at a single Bohr coordinate `c`.
    pub(crate) fn eval_point(&self, c: [f64; 3]) -> f64 {
        let v_nuc = self.eval_nuclear_at(c);

        let mut v_elec = 0.0;
        let mut f_buf = [0.0f64; MAX_L_SUM + 1];
        let mut r_buf = [0.0f64; MAX_HERMITE_LEN];
        let mut tmp_buf = [0.0f64; MAX_HERMITE_LEN];

        for pair in &self.pairs {
            v_elec += self.eval_pair_with_bufs(pair, c, &mut f_buf, &mut r_buf, &mut tmp_buf);
        }

        v_nuc - v_elec
    }

    /// Evaluate ESP at a list of Bohr points in parallel with progress & cancellation support.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn eval_points(
        &self,
        points_bohr: &[[f64; 3]],
        ctrl: Option<&EvalControl>,
    ) -> Option<Vec<f32>> {
        self.eval_points_in_range(points_bohr, ctrl, (0, 1000))
    }

    /// Evaluate ESP at a list of Bohr points in parallel, advancing progress monotonically
    /// within `range` (`0..=1000` permille).
    pub(crate) fn eval_points_in_range(
        &self,
        points_bohr: &[[f64; 3]],
        ctrl: Option<&EvalControl>,
        range: (u32, u32),
    ) -> Option<Vec<f32>> {
        let n = points_bohr.len();
        if n == 0 {
            if ctrl.is_some_and(EvalControl::is_cancelled) {
                return None;
            }
            if let Some(c) = ctrl {
                c.advance_progress(range.1.max(range.0));
            }
            return Some(Vec::new());
        }
        let mut out = vec![0.0f32; n];
        let n_units = n.div_ceil(POINT_UNIT);
        let done_units = AtomicUsize::new(0);
        let slots: Vec<Mutex<&mut [f32]>> = out.chunks_mut(POINT_UNIT).map(Mutex::new).collect();

        let completed = parallel_units(n_units, 0, ctrl, |u| {
            let start = u * POINT_UNIT;
            let mut out_chunk = slots[u].lock().unwrap_or_else(|e| e.into_inner());
            let pts = &points_bohr[start..start + out_chunk.len()];
            for (&pt, slot) in pts.iter().zip(out_chunk.iter_mut()) {
                *slot = self.eval_point(pt) as f32;
            }
            let finished = done_units.fetch_add(1, Ordering::Relaxed) + 1;
            if let Some(c) = ctrl {
                update_progress_range(c, (finished * POINT_UNIT).min(n), n, range);
            }
        });
        drop(slots);

        if !completed {
            return None;
        }
        if let Some(c) = ctrl {
            c.advance_progress(range.1.max(range.0));
        }
        Some(out)
    }

    /// Evaluate ESP on a full 3D grid without materializing a coordinate buffer.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn eval_on_grid(
        &self,
        spec: GridSpec,
        label: String,
        ctrl: Option<&EvalControl>,
    ) -> Option<ScalarGrid> {
        self.eval_on_grid_in_range(spec, label, ctrl, (0, 1000))
    }

    /// Evaluate ESP on a full 3D grid without materializing a coordinate buffer, advancing
    /// progress monotonically within `range` (`0..=1000` permille).
    pub(crate) fn eval_on_grid_in_range(
        &self,
        spec: GridSpec,
        label: String,
        ctrl: Option<&EvalControl>,
        range: (u32, u32),
    ) -> Option<ScalarGrid> {
        let [nx, ny, nz] = spec.dims;
        let ny_nz = ny.checked_mul(nz)?;
        let n = nx.checked_mul(ny_nz)?;
        if n == 0 {
            if ctrl.is_some_and(EvalControl::is_cancelled) {
                return None;
            }
            if let Some(c) = ctrl {
                c.advance_progress(range.1.max(range.0));
            }
            return Some(ScalarGrid::with_range(
                spec.origin,
                spec.axes,
                spec.dims,
                Vec::new(),
                FieldKind::Potential,
                label,
                false,
                0.0,
                0.0,
            ));
        }
        let mut out = vec![0.0f32; n];
        let done_slabs = AtomicUsize::new(0);
        let cancel_step = (ny / 16).max(1);
        let slots: Vec<Mutex<(&mut [f32], f32, f32)>> = out
            .chunks_mut(ny_nz)
            .map(|s| Mutex::new((s, f32::INFINITY, f32::NEG_INFINITY)))
            .collect();

        let completed = parallel_units(nx, 0, ctrl, |i| {
            let mut guard = slots[i].lock().unwrap_or_else(|e| e.into_inner());
            let (slice_mut, slot_min, slot_max) = &mut *guard;
            let mut local_min = f32::INFINITY;
            let mut local_max = f32::NEG_INFINITY;
            for j in 0..ny {
                if j % cancel_step == 0 && ctrl.is_some_and(EvalControl::is_cancelled) {
                    return;
                }
                let base = j * nz;
                for k in 0..nz {
                    let v = self.eval_point(voxel_bohr(&spec, i, j, k)) as f32;
                    slice_mut[base + k] = v;
                    if v.is_finite() {
                        local_min = local_min.min(v);
                        local_max = local_max.max(v);
                    }
                }
            }
            *slot_min = local_min;
            *slot_max = local_max;
            let d = done_slabs.fetch_add(1, Ordering::Relaxed) + 1;
            if let Some(c) = ctrl {
                update_progress_range(c, d, nx, range);
            }
        });

        if !completed {
            drop(slots);
            return None;
        }
        let mut global_min = f32::INFINITY;
        let mut global_max = f32::NEG_INFINITY;
        for slot in slots {
            let (_, s_min, s_max) = slot.into_inner().unwrap_or_else(|e| e.into_inner());
            global_min = global_min.min(s_min);
            global_max = global_max.max(s_max);
        }
        if let Some(c) = ctrl {
            c.advance_progress(range.1.max(range.0));
        }
        Some(ScalarGrid::with_range(
            spec.origin,
            spec.axes,
            spec.dims,
            out,
            FieldKind::Potential,
            label,
            false,
            global_min,
            global_max,
        ))
    }
}

#[inline]
fn update_progress_range(ctrl: &EvalControl, done: usize, total: usize, range: (u32, u32)) {
    if total == 0 {
        return;
    }
    let lo = range.0.min(1000);
    let hi = range.1.max(lo).min(1000);
    let span = (hi - lo) as u64;
    let pm = lo + ((done.min(total) as u64 * span) / total as u64).min(span) as u32;
    ctrl.advance_progress(pm);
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

    #[test]
    fn esp_grid_matches_point_eval() {
        let c_a = [-0.6, 0.2, -0.15];
        let c_b = [0.75, -0.35, 0.4];
        let sh_s = Shell::new(
            c_a,
            0,
            true,
            ShellConvention::MoldenFlipFg,
            vec![3.4, 0.62],
            &[0.55, 0.55],
            true,
            true,
        );
        let sh_p = Shell::new(
            c_b,
            1,
            true,
            ShellConvention::MoldenFlipFg,
            vec![1.8, 0.45],
            &[0.45, 0.65],
            true,
            true,
        );
        let wf = Wavefunction {
            atoms: vec![
                Atom { s: "H".into(), p: [0.0; 3] },
                Atom { s: "C".into(), p: [0.0; 3] },
            ],
            coords_bohr: vec![c_a, c_b],
            nuclear_charges: vec![1.0, 6.0],
            shells: vec![sh_s, sh_p],
            nbf: 4,
            n_alpha: 2,
            n_beta: 2,
            unrestricted: false,
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals: vec![
                Orbital {
                    index_1based: 1,
                    energy_eh: -0.9,
                    occ: 2.0,
                    spin: Spin::Alpha,
                    sym: String::new(),
                    coefs: vec![0.7, 0.3, -0.2, 0.4],
                },
                Orbital {
                    index_1based: 2,
                    energy_eh: -0.4,
                    occ: 2.0,
                    spin: Spin::Alpha,
                    sym: String::new(),
                    coefs: vec![-0.25, 0.6, 0.5, -0.35],
                },
            ],
            densities: Vec::new(),
        };
        let dm = wf.total_density_lower_tri().unwrap();
        let esp = EspEvaluator::new(&wf, &dm);

        let spec = GridSpec {
            origin: [-1.7, -1.1, -0.8],
            axes: [
                [0.45, 0.03, -0.02],
                [-0.02, 0.50, 0.04],
                [0.01, -0.03, 0.55],
            ],
            dims: [7, 5, 3],
        };
        let grid = esp
            .eval_on_grid(spec, "test-esp".into(), None)
            .expect("grid eval should succeed");
        assert_eq!(grid.dims, [7, 5, 3]);
        assert_eq!(grid.data.len(), 7 * 5 * 3);

        let mut expected_min = f32::INFINITY;
        let mut expected_max = f32::NEG_INFINITY;
        for i in 0..7 {
            for j in 0..5 {
                for k in 0..3 {
                    let idx = (i * 5 + j) * 3 + k;
                    let pt = voxel_bohr(&spec, i, j, k);
                    let expected = esp.eval_point(pt) as f32;
                    assert_eq!(
                        grid.data[idx], expected,
                        "voxel ({i}, {j}, {k}) mismatch: got {}, expected {expected}",
                        grid.data[idx]
                    );
                    expected_min = expected_min.min(expected);
                    expected_max = expected_max.max(expected);
                }
            }
        }
        assert_eq!(grid.min_val, expected_min);
        assert_eq!(grid.max_val, expected_max);

        // Zero-dimension grids must not divide by zero or panic.
        for dims in [[0, 5, 3], [7, 0, 3], [7, 5, 0]] {
            let empty_spec = GridSpec { dims, ..spec };
            let empty = esp
                .eval_on_grid(empty_spec, "empty".into(), None)
                .expect("zero-dimension grid should return empty ScalarGrid");
            assert_eq!(empty.dims, dims);
            assert!(empty.data.is_empty());
            assert_eq!(empty.min_val, 0.0);
            assert_eq!(empty.max_val, 0.0);
        }

        // EvalControl cancellation & progress updates.
        let ctrl = EvalControl::default();
        let completed = esp
            .eval_on_grid(spec, "progress".into(), Some(&ctrl))
            .expect("un-cancelled grid should finish");
        assert_eq!(completed.data.len(), 7 * 5 * 3);
        assert_eq!(ctrl.progress.load(Ordering::Relaxed), 1000);

        ctrl.cancel.store(true, Ordering::Relaxed);
        assert!(esp.eval_on_grid(spec, "cancelled".into(), Some(&ctrl)).is_none());
    }

    const GOLDEN_POINTS_SS: [[f64; 3]; 5] = [
        [0.10, -0.20, 0.30],
        [1.40, -0.80, 0.60],
        [-1.90, 1.20, -0.70],
        [3.20, 2.10, -1.50],
        [-4.50, -2.00, 3.00],
    ];
    const GOLDEN_POINTS_DF: [[f64; 3]; 5] = [
        [0.15, 0.25, -0.35],
        [1.30, -0.95, 0.75],
        [-1.60, 1.10, 0.85],
        [2.80, -1.70, -1.40],
        [-3.90, 2.40, -2.10],
    ];
    const GOLDEN_POINTS_H: [[f64; 3]; 5] = [
        [0.05, 0.45, -0.55],
        [1.25, -0.70, 0.90],
        [-1.50, 0.85, 1.15],
        [2.60, 1.40, -1.80],
        [-3.40, -2.20, 2.50],
    ];
    const GOLDEN_POINTS_I: [[f64; 3]; 5] = [
        [0.40, -0.30, 0.50],
        [1.10, 0.75, -0.60],
        [-1.75, -1.25, 0.95],
        [3.00, 4.00, 0.00],
        [-2.80, 3.10, -2.40],
    ];

    fn make_wf_ss() -> Wavefunction {
        let c_a = [-0.60, 0.20, -0.10];
        let c_b = [0.70, -0.30, 0.40];
        let sh_a = Shell::new(
            c_a,
            0,
            true,
            ShellConvention::MoldenFlipFg,
            vec![2.5, 0.75],
            &[0.52, 0.58],
            true,
            true,
        );
        let sh_b = Shell::new(
            c_b,
            0,
            true,
            ShellConvention::MoldenFlipFg,
            vec![1.6, 0.42],
            &[0.48, 0.62],
            true,
            true,
        );
        Wavefunction {
            atoms: vec![
                Atom { s: "H".into(), p: [0.0; 3] },
                Atom { s: "H".into(), p: [0.0; 3] },
            ],
            coords_bohr: vec![c_a, c_b],
            nuclear_charges: vec![1.0, 1.0],
            shells: vec![sh_a, sh_b],
            nbf: 2,
            n_alpha: 1,
            n_beta: 1,
            unrestricted: false,
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals: vec![Orbital {
                index_1based: 1,
                energy_eh: -0.6,
                occ: 2.0,
                spin: Spin::Alpha,
                sym: String::new(),
                coefs: vec![0.68, 0.54],
            }],
            densities: Vec::new(),
        }
    }

    fn make_wf_df() -> Wavefunction {
        let c_a = [-0.50, 0.15, -0.20];
        let c_b = [0.65, -0.25, 0.35];
        let sh_d = Shell::new(
            c_a,
            2,
            true,
            ShellConvention::MoldenFlipFg,
            vec![1.8, 0.50],
            &[0.55, 0.55],
            true,
            true,
        );
        let sh_f = Shell::new(
            c_b,
            3,
            true,
            ShellConvention::MoldenFlipFg,
            vec![1.4, 0.40],
            &[0.46, 0.64],
            true,
            true,
        );
        let na = sh_d.nbf();
        let nb = sh_f.nbf();
        let nbf = na + nb;
        let s_mat = crate::chem::basis::compute_overlap_matrix(&[sh_d.clone(), sh_f.clone()]);
        let mut raw_c = vec![0.0_f64; nbf];
        for (i, slot) in raw_c.iter_mut().enumerate() {
            *slot = ((i as f64 * 1.13 + 0.4).sin()) * if i % 2 == 0 { 1.0 } else { -0.8 };
        }
        let mut norm2 = 0.0;
        for i in 0..nbf {
            for j in 0..nbf {
                norm2 += raw_c[i] * s_mat[i * nbf + j] * raw_c[j];
            }
        }
        for c in &mut raw_c {
            *c /= norm2.sqrt();
        }
        Wavefunction {
            atoms: vec![
                Atom { s: "C".into(), p: [0.0; 3] },
                Atom { s: "N".into(), p: [0.0; 3] },
            ],
            coords_bohr: vec![c_a, c_b],
            nuclear_charges: vec![6.0, 7.0],
            shells: vec![sh_d, sh_f],
            nbf,
            n_alpha: 1,
            n_beta: 1,
            unrestricted: false,
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals: vec![Orbital {
                index_1based: 1,
                energy_eh: -0.7,
                occ: 2.0,
                spin: Spin::Alpha,
                sym: String::new(),
                coefs: raw_c,
            }],
            densities: Vec::new(),
        }
    }

    fn make_wf_h() -> Wavefunction {
        let c_a = [-0.25, 0.15, -0.10];
        let c_b = [0.35, -0.20, 0.25];
        let sh_h = Shell::new(c_a, 5, true, ShellConvention::MoldenFlipFg, vec![6.0], &[1.0], true, true);
        let sh_i2 = Shell::new(c_b, 6, true, ShellConvention::MoldenFlipFg, vec![5.5], &[1.0], true, true);
        let s2 = crate::chem::basis::compute_overlap_matrix(&[sh_h.clone(), sh_i2.clone()]);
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
        Wavefunction {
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
        }
    }

    fn make_wf_i() -> Wavefunction {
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
        Wavefunction {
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
        }
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn esp_refactor_preserves_values() {
        let golden_ss = [
            3.43369515845082240e-1_f64,
            2.85268705410602230e-1,
            -6.03072071915378149e-2,
            -3.43162444519368171e-3,
            -1.14863725917202508e-2,
        ];
        let golden_df = [
            1.46883100621263409e1_f64,
            8.23599683744926914e0,
            4.88186025374091148e0,
            3.12617972555224277e0,
            2.14805302316392233e0,
        ];
        let golden_h = [
            4.54944195466578272e0_f64,
            1.74230955328106063e0,
            1.48486403107524190e0,
            8.55640684285467135e-1,
            6.33227875836615328e-1,
        ];
        let golden_i = [
            -2.92895899804723747e-2_f64,
            4.39258590014568462e-3,
            1.07692302594619704e-3,
            2.17715868699674964e-4,
            6.27428939928842411e-5,
        ];

        let assert_layout_and_pair_sum = |name: &str, esp: &EspEvaluator, pts: &[[f64; 3]]| {
            assert_eq!(esp.term_index.len(), esp.term_weight.len());
            assert!(esp.n_lo <= esp.pairs.len());

            let mut cursor = 0usize;
            for (k, pr) in esp.pairs.iter().enumerate() {
                if k < esp.n_lo {
                    assert!(pr.l_sum <= 8, "{name} pair {k} in lo has l_sum={}", pr.l_sum);
                } else {
                    assert!(
                        (9..=MAX_L_SUM).contains(&pr.l_sum),
                        "{name} pair {k} in hi has l_sum={}",
                        pr.l_sum
                    );
                }
                assert_eq!(
                    pr.term_start as usize, cursor,
                    "{name} pair {k} term_start not contiguous"
                );
                let end = cursor + pr.term_count as usize;
                assert!(end <= esp.term_index.len());
                for &hi in &esp.term_index[cursor..end] {
                    assert!((hi as usize) < MAX_HERMITE_LEN);
                }
                if pr.l_sum == 0 {
                    assert_eq!(pr.term_count, 1);
                    assert_eq!(esp.term_index[cursor], 0);
                }
                cursor = end;
            }
            assert_eq!(cursor, esp.term_index.len());

            for (idx, &pt) in pts.iter().enumerate() {
                let total = esp.eval_point(pt);
                let pair_sum: f64 = (0..esp.pairs.len()).map(|k| esp.eval_pair_at(k, pt)).sum();
                let elec_from_total = esp.eval_nuclear_at(pt) - total;
                let elec_tol = 1e-14_f64.max(1e-12 * elec_from_total.abs());
                assert!(
                    (pair_sum - elec_from_total).abs() <= elec_tol,
                    "{name}[{idx}] pair sum mismatch: sum={pair_sum:.17e}, v_nuc-v={elec_from_total:.17e}"
                );
            }
        };

        for (name, wf, pts, expected_vals) in [
            ("s-s", make_wf_ss(), GOLDEN_POINTS_SS, golden_ss),
            ("d-f", make_wf_df(), GOLDEN_POINTS_DF, golden_df),
            ("h-i", make_wf_h(), GOLDEN_POINTS_H, golden_h),
            ("i", make_wf_i(), GOLDEN_POINTS_I, golden_i),
        ] {
            let dm = wf.total_density_lower_tri().unwrap();
            let esp = EspEvaluator::new(&wf, &dm);
            assert_layout_and_pair_sum(name, &esp, &pts);

            for (idx, (&pt, &exp)) in pts.iter().zip(&expected_vals).enumerate() {
                let got = esp.eval_point(pt);
                let tol = 1e-14_f64.max(1e-12 * exp.abs());
                assert!(
                    (got - exp).abs() <= tol,
                    "{name}[{idx}] mismatch: got={got:.17e}, expected={exp:.17e}, diff={:.3e}",
                    (got - exp).abs()
                );
            }
        }

        // Mixed s + g + h system verifies a strict lo/hi split including the l_sum=8 / l_sum=9 boundary.
        let c_a = [-0.30, 0.10, -0.05];
        let c_c = [0.05, 0.30, -0.25];
        let c_b = [0.40, -0.15, 0.20];
        let sh_s = Shell::new(c_a, 0, true, ShellConvention::MoldenFlipFg, vec![1.5], &[1.0], true, true);
        let sh_g = Shell::new(c_c, 4, true, ShellConvention::MoldenFlipFg, vec![2.5], &[1.0], true, true);
        let sh_h = Shell::new(c_b, 5, true, ShellConvention::MoldenFlipFg, vec![4.0], &[1.0], true, true);
        let off_g = sh_s.nbf();
        let off_h = off_g + sh_g.nbf();
        let nbf = off_h + sh_h.nbf();
        let mut coefs = vec![0.0_f64; nbf];
        coefs[0] = 0.5;
        coefs[off_g] = 0.45;
        coefs[off_h - 1] = -0.35;
        coefs[off_h] = 0.45;
        coefs[nbf - 1] = -0.4;
        let wf_mixed = Wavefunction {
            atoms: vec![
                Atom { s: "H".into(), p: [0.0; 3] },
                Atom { s: "He".into(), p: [0.0; 3] },
                Atom { s: "Li".into(), p: [0.0; 3] },
            ],
            coords_bohr: vec![c_a, c_c, c_b],
            nuclear_charges: vec![1.0, 2.0, 3.0],
            shells: vec![sh_s, sh_g, sh_h],
            nbf,
            n_alpha: 1,
            n_beta: 1,
            unrestricted: false,
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals: vec![Orbital {
                index_1based: 1,
                energy_eh: -0.6,
                occ: 2.0,
                spin: Spin::Alpha,
                sym: String::new(),
                coefs,
            }],
            densities: Vec::new(),
        };
        let dm_mixed = wf_mixed.total_density_lower_tri().unwrap();
        let esp_mixed = EspEvaluator::new(&wf_mixed, &dm_mixed);
        assert!(esp_mixed.n_lo > 0 && esp_mixed.n_lo < esp_mixed.pairs.len());
        assert!(
            esp_mixed.pairs[..esp_mixed.n_lo].iter().any(|p| p.l_sum == 8),
            "mixed fixture should include an l_sum == 8 pair in lo partition"
        );
        assert!(
            esp_mixed.pairs[esp_mixed.n_lo..].iter().any(|p| p.l_sum == 9),
            "mixed fixture should include an l_sum == 9 pair in hi partition"
        );
        assert_layout_and_pair_sum("mixed-s-g-h", &esp_mixed, &GOLDEN_POINTS_H);
    }

    #[test]
    fn esp_points_and_grid_dynamic_blocks_match_point_eval() {
        let sh = Shell::new(
            [0.0, 0.0, 0.0],
            0,
            true,
            ShellConvention::Fchk,
            vec![0.8, 0.25],
            &[0.6, 0.4],
            true,
            true,
        );
        let wf = Wavefunction {
            atoms: vec![Atom {
                s: "H".into(),
                p: [0.0; 3],
            }],
            coords_bohr: vec![[0.0, 0.0, 0.0]],
            nuclear_charges: vec![1.0],
            shells: vec![sh],
            nbf: 1,
            n_alpha: 1,
            n_beta: 0,
            unrestricted: false,
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals: vec![Orbital {
                index_1based: 1,
                energy_eh: -0.5,
                occ: 1.0,
                spin: Spin::Alpha,
                sym: String::new(),
                coefs: vec![1.0],
            }],
            densities: Vec::new(),
        };
        let dm = wf.total_density_lower_tri().unwrap();
        let esp = EspEvaluator::new(&wf, &dm);

        // Multi-block point evaluation (> 2 * 256 points, partial trailing block).
        let pts: Vec<[f64; 3]> = (0..600)
            .map(|idx| {
                let t = idx as f64 * 0.03;
                [0.8 + t.cos() * 1.5, -0.5 + t.sin() * 1.3, 0.2 + (idx % 11) as f64 * 0.15]
            })
            .collect();
        let ctrl = EvalControl {
            threads: 3,
            ..EvalControl::default()
        };
        let got_pts = esp
            .eval_points_in_range(&pts, Some(&ctrl), (150, 575))
            .expect("multi-block point eval should finish");
        assert_eq!(got_pts.len(), pts.len());
        for (i, (&got, &pt)) in got_pts.iter().zip(&pts).enumerate() {
            let expected = esp.eval_point(pt) as f32;
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "point {i} mismatch: got={got}, expected={expected}"
            );
        }
        assert_eq!(ctrl.progress.load(Ordering::Relaxed), 575);

        ctrl.cancel.store(true, Ordering::Relaxed);
        assert!(esp.eval_points_in_range(&pts, Some(&ctrl), (150, 575)).is_none());

        // Dynamic x-slab grid evaluation with ny=17 (exercises ny/16 cancel checks) and threads=3.
        let spec = GridSpec {
            origin: [-2.0, -1.5, -0.7],
            axes: [[0.25, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.4]],
            dims: [19, 17, 3],
        };
        let g_ctrl = EvalControl {
            threads: 3,
            ..EvalControl::default()
        };
        let grid = esp
            .eval_on_grid_in_range(spec, "dyn-esp".into(), Some(&g_ctrl), (100, 900))
            .expect("grid eval should finish");
        let mut expected_min = f32::INFINITY;
        let mut expected_max = f32::NEG_INFINITY;
        for i in 0..spec.dims[0] {
            for j in 0..spec.dims[1] {
                for k in 0..spec.dims[2] {
                    let idx = (i * spec.dims[1] + j) * spec.dims[2] + k;
                    let expected = esp.eval_point(voxel_bohr(&spec, i, j, k)) as f32;
                    assert_eq!(
                        grid.data[idx].to_bits(),
                        expected.to_bits(),
                        "grid ({i},{j},{k}) mismatch"
                    );
                    expected_min = expected_min.min(expected);
                    expected_max = expected_max.max(expected);
                }
            }
        }
        assert_eq!(grid.min_val.to_bits(), expected_min.to_bits());
        assert_eq!(grid.max_val.to_bits(), expected_max.to_bits());
        assert_eq!(g_ctrl.progress.load(Ordering::Relaxed), 900);
    }
}
