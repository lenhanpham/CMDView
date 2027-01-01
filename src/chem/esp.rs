//! Analytic electrostatic potential (ESP) from a Gaussian wavefunction using
//! McMurchie-Davidson Hermite Coulomb integrals with pre-contracted Hermite densities.
//!
//! `V(C) = sum_A Z_A / |C - R_A| - sum_{mu,nu} P_{mu,nu} <phi_mu | 1/|r - C| | phi_nu>`

#[cfg(test)]
use crate::chem::basis::Shell;
use crate::chem::basis::{Wavefunction, prim_norm_axial};
use crate::chem::esp_local::{
    BrickSubPartition, LocalExpansion, LocalRawAccum, certified_brick_v_lower_bound,
    cluster_is_m2l_eligible, l2p, node_is_m2l_eligible, point_brick_center_and_radius,
    populate_tree_v_bounds,
};
use crate::chem::esp_multipole::{
    EspMultipoleHierarchy, brick_pack_points, build_multipole_hierarchy, eval_multipole_moments_at,
    eval_multipole_node_at,
};
use crate::chem::esp_tree::{EspClusterTree, build_cluster_tree, for_each_far_m2l_and_near};
use crate::chem::grid::{FieldKind, ScalarGrid};
use crate::chem::orbital_eval::{parallel_units, EvalControl, GridSpec, voxel_bohr};
use crate::chem::probes::ProbeKind;
use crate::chem::screening::{ScreeningAccuracy, aabb_min_distance, screening_budget};
use std::f64::consts::PI;
#[cfg(test)]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const POINT_UNIT: usize = 256;
const ESP_BRICK_ITEMS: usize = 64;
const PROBE_PAIR_CHUNK: usize = 2048;

pub(crate) const MAX_L_SUM: usize = 12; // Supports up to i-i shell pairs (6 + 6)
pub(crate) const MAX_HERMITE_LEN: usize = (MAX_L_SUM + 1) * (MAX_L_SUM + 2) * (MAX_L_SUM + 3) / 6; // 455
pub(crate) const NUM_ESP_TIERS: usize = 4;
type CartPairKey = (u8, u8, u8, u8, u8, u8);
pub(crate) const FACTORIAL: [f64; MAX_L_SUM + 1] = [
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

/// Map a pair's effective angular momentum sum `l_sum` to its GPU kernel tier (`0..4`).
#[inline]
pub(crate) fn angular_tier(l_sum: usize) -> usize {
    match l_sum {
        0..=2 => 0,
        3..=4 => 1,
        5..=8 => 2,
        _ => 3,
    }
}

/// Return the total angular order `t + u + v` for dense Hermite index `hi`.
#[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
#[inline]
pub(crate) fn hermite_ord_u16(hi: u16) -> u8 {
    debug_assert!((hi as usize) < MAX_HERMITE_LEN);
    let idx = hi as usize;
    let mut ord = 0usize;
    while ord < MAX_L_SUM && idx >= (ord + 1) * (ord + 2) * (ord + 3) / 6 {
        ord += 1;
    }
    ord as u8
}

/// Pack dense Hermite index `hi` (low 16 bits) and total order `ord` (high bits) into `u32`.
#[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
#[inline]
pub(crate) fn pack_term_index_ord(hi: u16, ord: u8) -> u32 {
    ((ord as u32) << 16) | (hi as u32)
}

/// One pre-contracted Gaussian primitive pair with Hermite Coulomb weights `D_{t,u,v}`.
pub(crate) struct HermitePair {
    pub(crate) p: [f64; 3],
    pub(crate) gamma: f64,
    pub(crate) l_sum: usize,
    /// Start offset into `EspEvaluator::{term_index, term_weight}`.
    pub(crate) term_start: u32,
    /// Number of non-zero Hermite terms for this pair.
    pub(crate) term_count: u32,
    /// Owning atom index when both shells share the same nuclear center, else `None`.
    pub(crate) atom_idx: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoysMode {
    Series,
    Table,
}

#[derive(Default)]
struct RowOut {
    lo_pairs: Vec<HermitePair>,
    lo_index: Vec<u16>,
    lo_weight: Vec<f64>,
    hi_pairs: Vec<HermitePair>,
    hi_index: Vec<u16>,
    hi_weight: Vec<f64>,
}

/// Pre-contracted wavefunction density ready for fast ESP evaluation at arbitrary points.
pub(crate) struct EspEvaluator {
    pub(crate) nuc_coords: Vec<[f64; 3]>,
    pub(crate) nuc_charges: Vec<f64>,
    /// Partitioned by `(angular_tier in 0..4, node_id in 0..multipole.nodes.len())`.
    /// `pairs[..n_lo]` have `l_sum <= 8` and `pairs[n_lo..]` have `9 <= l_sum <= 12`.
    pub(crate) pairs: Vec<HermitePair>,
    /// Number of leading pairs with `l_sum <= 8` (`tier_offsets[3]`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) n_lo: usize,
    /// Flattened dense Hermite indices (`< MAX_HERMITE_LEN`), contiguous per pair.
    pub(crate) term_index: Vec<u16>,
    /// Flattened Hermite weights parallel to `term_index`.
    pub(crate) term_weight: Vec<f64>,
    /// Screening-independent two-tier multipole hierarchy over `pairs`.
    pub(crate) multipole: EspMultipoleHierarchy,
    /// Tier slice boundaries inside `pairs` (`n_lo == tier_offsets[3]`).
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) tier_offsets: [usize; NUM_ESP_TIERS + 1],
    /// Lazily built far-field cluster tree for the most recently requested `ScreeningAccuracy`.
    pub(crate) tree_cache: Mutex<Option<(ScreeningAccuracy, Arc<EspClusterTree>)>>,
    #[cfg(test)]
    pub(crate) test_near_pair_evals: AtomicU64,
    #[cfg(test)]
    pub(crate) test_far_node_evals: AtomicU64,
}

impl EspEvaluator {
    /// Pre-contract the density matrix `lower_tri` with all significant primitive pairs.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new(wf: &Wavefunction, lower_tri: &[f64]) -> Self {
        Self::new_with_ctrl(wf, lower_tri, None, (0, 150))
            .expect("uncancelled EspEvaluator::new")
    }

    /// Pre-contract the density matrix `lower_tri` in parallel across shell rows without per-pair
    /// heap allocations, advancing `ctrl` progress monotonically inside `progress_range`.
    /// Returns `None` if cancelled via `ctrl`.
    pub(crate) fn new_with_ctrl(
        wf: &Wavefunction,
        lower_tri: &[f64],
        ctrl: Option<&EvalControl>,
        progress_range: (u32, u32),
    ) -> Option<Self> {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return None;
        }
        let n_shells = wf.shells.len();
        if n_shells == 0 {
            let (multipole, pairs, term_index, term_weight) = build_multipole_hierarchy(
                &wf.coords_bohr,
                &wf.nuclear_charges,
                Vec::new(),
                &[],
                &[],
            );
            let tier_offsets = multipole.tier_offsets;
            let n_lo = tier_offsets[3];
            if let Some(c) = ctrl {
                c.advance_progress(progress_range.1.max(progress_range.0));
            }
            return Some(Self {
                nuc_coords: wf.coords_bohr.clone(),
                nuc_charges: wf.nuclear_charges.clone(),
                pairs,
                n_lo,
                term_index,
                term_weight,
                multipole,
                tier_offsets,
                tree_cache: Mutex::new(None),
                #[cfg(test)]
                test_near_pair_evals: AtomicU64::new(0),
                #[cfg(test)]
                test_far_node_evals: AtomicU64::new(0),
            });
        }

        let mut offsets = Vec::with_capacity(n_shells);
        let mut cart_all = Vec::with_capacity(n_shells);
        let mut prim_weights_all = Vec::with_capacity(n_shells);
        let mut shell_atom = Vec::with_capacity(n_shells);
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
            let atom_match = wf
                .coords_bohr
                .iter()
                .position(|&c| {
                    let dx = sh.center[0] - c[0];
                    let dy = sh.center[1] - c[1];
                    let dz = sh.center[2] - c[2];
                    dx * dx + dy * dy + dz * dz <= 1e-18
                })
                .and_then(|idx| u32::try_from(idx).ok());
            shell_atom.push(atom_match);
        }

        let row_outputs: Vec<Mutex<RowOut>> = (0..n_shells)
            .map(|_| Mutex::new(RowOut::default()))
            .collect();
        let done_rows = AtomicUsize::new(0);

        let completed = parallel_units(n_shells, 0, ctrl, |sa| {
            let sha = &wf.shells[sa];
            let off_a = offsets[sa];
            let ta = &cart_all[sa];
            let pwa = &prim_weights_all[sa];
            let la = sha.l as usize;

            let mut row = RowOut::default();
            let mut p_block: Vec<f64> = Vec::new();
            let mut cart_pairs: Vec<(CartPairKey, f64)> = Vec::new();
            let mut terms: Vec<(u16, f64)> = Vec::new();

            for sb in sa..n_shells {
                if ctrl.is_some_and(EvalControl::is_cancelled) {
                    return;
                }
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
                p_block.clear();
                p_block.resize(ta.len() * tb.len(), 0.0);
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

                // Pre-contract Cartesian monomial weights `W[(lx1,ly1,lz1),(lx2,ly2,lz2)]`
                // using reusable scratch sorted and merged in place (no HashMap).
                cart_pairs.clear();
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
                                cart_pairs.push((key, w));
                            }
                        }
                    }
                }
                if cart_pairs.is_empty() {
                    continue;
                }
                cart_pairs.sort_unstable_by_key(|&(k, _)| k);
                let mut write = 0usize;
                let mut i = 0usize;
                while i < cart_pairs.len() {
                    let key = cart_pairs[i].0;
                    let mut sum = cart_pairs[i].1;
                    i += 1;
                    while i < cart_pairs.len() && cart_pairs[i].0 == key {
                        sum += cart_pairs[i].1;
                        i += 1;
                    }
                    if sum.abs() > 1e-13 {
                        cart_pairs[write] = (key, sum);
                        write += 1;
                    }
                }
                cart_pairs.truncate(write);
                if cart_pairs.is_empty() {
                    continue;
                }

                let atom_idx = match (shell_atom[sa], shell_atom[sb]) {
                    (Some(a), Some(b)) if a == b => Some(a),
                    _ => None,
                };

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

                        terms.clear();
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
                                (&mut row.lo_pairs, &mut row.lo_index, &mut row.lo_weight)
                            } else {
                                (&mut row.hi_pairs, &mut row.hi_index, &mut row.hi_weight)
                            };
                            let term_start = u32::try_from(dst_idx.len())
                                .expect("ESP Hermite term count exceeds u32::MAX");
                            let term_count = u32::try_from(terms.len())
                                .expect("ESP Hermite term count exceeds u32::MAX");
                            for &(hi, val) in &terms {
                                dst_idx.push(hi);
                                dst_wt.push(val);
                            }
                            dst_pairs.push(HermitePair {
                                p,
                                gamma,
                                l_sum: eff_l,
                                term_start,
                                term_count,
                                atom_idx,
                            });
                        }
                    }
                }
            }

            if ctrl.is_some_and(EvalControl::is_cancelled) {
                return;
            }
            *row_outputs[sa].lock().unwrap_or_else(|e| e.into_inner()) = row;
            let finished = done_rows.fetch_add(1, Ordering::Relaxed) + 1;
            if let Some(c) = ctrl {
                update_progress_range(c, finished, n_shells, progress_range);
            }
        });

        if !completed {
            return None;
        }

        let mut rows: Vec<RowOut> = row_outputs
            .into_iter()
            .map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()))
            .collect();
        let total_lo_pairs: usize = rows.iter().map(|r| r.lo_pairs.len()).sum();
        let total_hi_pairs: usize = rows.iter().map(|r| r.hi_pairs.len()).sum();
        let total_lo_terms: usize = rows.iter().map(|r| r.lo_index.len()).sum();
        let total_hi_terms: usize = rows.iter().map(|r| r.hi_index.len()).sum();

        let mut pairs = Vec::with_capacity(total_lo_pairs + total_hi_pairs);
        let mut term_index = Vec::with_capacity(total_lo_terms + total_hi_terms);
        let mut term_weight = Vec::with_capacity(total_lo_terms + total_hi_terms);

        for row in &mut rows {
            let base =
                u32::try_from(term_index.len()).expect("ESP Hermite term count exceeds u32::MAX");
            for mut pr in std::mem::take(&mut row.lo_pairs) {
                pr.term_start = pr
                    .term_start
                    .checked_add(base)
                    .expect("ESP Hermite term count exceeds u32::MAX");
                pairs.push(pr);
            }
            term_index.extend(std::mem::take(&mut row.lo_index));
            term_weight.extend(std::mem::take(&mut row.lo_weight));
        }
        for row in rows {
            let base =
                u32::try_from(term_index.len()).expect("ESP Hermite term count exceeds u32::MAX");
            for mut pr in row.hi_pairs {
                pr.term_start = pr
                    .term_start
                    .checked_add(base)
                    .expect("ESP Hermite term count exceeds u32::MAX");
                pairs.push(pr);
            }
            term_index.extend(row.hi_index);
            term_weight.extend(row.hi_weight);
        }

        let (multipole, pairs, term_index, term_weight) = build_multipole_hierarchy(
            &wf.coords_bohr,
            &wf.nuclear_charges,
            pairs,
            &term_index,
            &term_weight,
        );
        let tier_offsets = multipole.tier_offsets;
        let n_lo = tier_offsets[3];

        if let Some(c) = ctrl {
            c.advance_progress(progress_range.1.max(progress_range.0));
        }
        Some(Self {
            nuc_coords: wf.coords_bohr.clone(),
            nuc_charges: wf.nuclear_charges.clone(),
            pairs,
            n_lo,
            term_index,
            term_weight,
            multipole,
            tier_offsets,
            tree_cache: Mutex::new(None),
            #[cfg(test)]
            test_near_pair_evals: AtomicU64::new(0),
            #[cfg(test)]
            test_far_node_evals: AtomicU64::new(0),
        })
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
        self.eval_pair_with_bufs(
            &self.pairs[k],
            c,
            &mut f_buf,
            &mut r_buf,
            &mut tmp_buf,
            BoysMode::Series,
        )
    }

    #[inline]
    fn eval_pair_with_bufs(
        &self,
        pair: &HermitePair,
        c: [f64; 3],
        f_buf: &mut [f64; MAX_L_SUM + 1],
        r_buf: &mut [f64; MAX_HERMITE_LEN],
        tmp_buf: &mut [f64; MAX_HERMITE_LEN],
        boys_mode: BoysMode,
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
            let f0 = match boys_mode {
                BoysMode::Series => boys_f0(t_arg),
                BoysMode::Table => crate::chem::boys::boys_f0_table(t_arg),
            };
            self.term_weight[start] * f0
        } else {
            match boys_mode {
                BoysMode::Series => boys_vec(l, t_arg, &mut f_buf[..=l]),
                BoysMode::Table => crate::chem::boys::boys_vec_table(l, t_arg, &mut f_buf[..=l]),
            }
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

    /// Evaluate exact all-pairs ESP (in atomic units / Hartree per e) at Bohr coordinate `c`.
    pub(crate) fn eval_point_exact(&self, c: [f64; 3]) -> f64 {
        let v_nuc = self.eval_nuclear_at(c);

        let mut v_elec = 0.0;
        let mut f_buf = [0.0f64; MAX_L_SUM + 1];
        let mut r_buf = [0.0f64; MAX_HERMITE_LEN];
        let mut tmp_buf = [0.0f64; MAX_HERMITE_LEN];

        for pair in &self.pairs {
            v_elec += self.eval_pair_with_bufs(
                pair,
                c,
                &mut f_buf,
                &mut r_buf,
                &mut tmp_buf,
                BoysMode::Series,
            );
        }

        v_nuc - v_elec
    }

    /// Evaluate ESP (in atomic units / Hartree per e) at a single Bohr coordinate `c`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn eval_point(&self, c: [f64; 3]) -> f64 {
        self.eval_point_exact(c)
    }

    /// Evaluate exact all-pairs `f64` ESP at a batch of probe points in a single pair-parallel
    /// pass (for pre-flight validation). Returns `None` if cancelled via `ctrl`.
    #[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
    pub(crate) fn eval_probes_exact(
        &self,
        points_bohr: &[[f64; 3]],
        ctrl: Option<&EvalControl>,
    ) -> Option<Vec<f64>> {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return None;
        }
        if points_bohr.is_empty() {
            return Some(Vec::new());
        }
        let k = points_bohr.len();
        let mut out: Vec<f64> = points_bohr
            .iter()
            .map(|&pt| self.eval_nuclear_at(pt))
            .collect();
        if self.pairs.is_empty() {
            return Some(out);
        }

        let n_chunks = self.pairs.len().div_ceil(PROBE_PAIR_CHUNK);
        let chunk_slots: Vec<Mutex<Vec<f64>>> =
            (0..n_chunks).map(|_| Mutex::new(Vec::new())).collect();

        let completed = parallel_units(n_chunks, 0, ctrl, |chunk_idx| {
            let start = chunk_idx * PROBE_PAIR_CHUNK;
            let end = (start + PROBE_PAIR_CHUNK).min(self.pairs.len());
            let mut local_elec = vec![0.0f64; k];
            let mut f_buf = [0.0f64; MAX_L_SUM + 1];
            let mut r_buf = [0.0f64; MAX_HERMITE_LEN];
            let mut tmp_buf = [0.0f64; MAX_HERMITE_LEN];

            for (pair_off, pair) in self.pairs[start..end].iter().enumerate() {
                if (pair_off & 127) == 0 && ctrl.is_some_and(EvalControl::is_cancelled) {
                    return;
                }
                for (pt, slot) in points_bohr.iter().zip(&mut local_elec) {
                    *slot += self.eval_pair_with_bufs(
                        pair,
                        *pt,
                        &mut f_buf,
                        &mut r_buf,
                        &mut tmp_buf,
                        BoysMode::Series,
                    );
                }
            }
            *chunk_slots[chunk_idx]
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = local_elec;
        });

        if !completed {
            return None;
        }
        let mut total_elec = vec![0.0f64; k];
        for slot in chunk_slots {
            let local = slot.into_inner().unwrap_or_else(|e| e.into_inner());
            for (acc, v) in total_elec.iter_mut().zip(local) {
                *acc += v;
            }
        }
        for (dst, e) in out.iter_mut().zip(total_elec) {
            *dst -= e;
        }
        Some(out)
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

    #[cfg(test)]
    pub(crate) fn reset_test_work_counts(&self) {
        self.test_near_pair_evals.store(0, Ordering::Relaxed);
        self.test_far_node_evals.store(0, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn test_work_counts(&self) -> (u64, u64) {
        (
            self.test_near_pair_evals.load(Ordering::Relaxed),
            self.test_far_node_evals.load(Ordering::Relaxed),
        )
    }

    /// Return (or build and cache) the far-field `EspClusterTree` for `acc`.
    pub(crate) fn cluster_tree(&self, acc: ScreeningAccuracy) -> Arc<EspClusterTree> {
        {
            let guard = self.tree_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((c_acc, tree)) = guard.as_ref()
                && *c_acc == acc
            {
                return Arc::clone(tree);
            }
        }
        let mut tree = build_cluster_tree(
            &self.multipole.nodes,
            acc,
            self.multipole.n_active_approx,
        );
        populate_tree_v_bounds(
            &mut tree,
            &self.multipole.nodes,
            &self.pairs,
            &self.term_index,
            &self.term_weight,
            acc,
            self.multipole.n_active_approx,
        );
        let built = Arc::new(tree);
        let mut guard = self.tree_cache.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some((acc, Arc::clone(&built)));
        built
    }

    #[inline]
    fn screening_total_budget(&self, acc: ScreeningAccuracy) -> f64 {
        if acc == ScreeningAccuracy::Exact {
            0.0
        } else {
            screening_budget(acc, ProbeKind::Esp)
        }
    }

    fn count_brick_screened(
        &self,
        brick_pts: &[[f64; 3]],
        brick_lo: [f64; 3],
        brick_hi: [f64; 3],
        r_fars: &[f32],
        tree: &EspClusterTree,
        total_budget: f64,
    ) -> (u64, u64, u64) {
        let mut near_pair_evals = 0u64;
        let mut far_cluster_evals = 0u64;
        let mut m2l_cluster_evals = 0u64;
        let mut m2l_sub_cluster_evals = 0u64;
        let mut m2l_leaf_evals = 0u64;
        let mut far_leaf_evals = 0u64;
        let m = brick_pts.len();
        let m_u64 = m as u64;
        let (brick_center, brick_radius) =
            point_brick_center_and_radius(brick_pts, brick_lo, brick_hi);
        let eff_budget = if total_budget > 0.0 {
            total_budget
                * (1.0
                    + 5.0
                        * certified_brick_v_lower_bound(
                            tree,
                            &self.multipole.nodes,
                            brick_lo,
                            brick_hi,
                        ))
        } else {
            0.0
        };
        let subs = BrickSubPartition::build(brick_pts, eff_budget > 0.0);
        let mut sub_has_m2l_cl = [false; 8];
        let mut sub_has_m2l_lf = [false; 8];
        let mut brick_has_m2l_cl = false;
        let mut brick_has_m2l_lf = false;

        for_each_far_m2l_and_near(
            tree,
            brick_lo,
            brick_hi,
            brick_center,
            brick_radius,
            eff_budget,
            |_| {
                m2l_cluster_evals += 1;
                brick_has_m2l_cl = true;
            },
            |cl| {
                if cl.max_ord.is_some() {
                    if subs.n_subs > 1 && cl.max_ord.is_some_and(|o| o >= 3) {
                        for si in 0..subs.n_subs {
                            if cluster_is_m2l_eligible(
                                cl,
                                subs.centers[si],
                                subs.radii[si],
                                eff_budget,
                            ) {
                                m2l_sub_cluster_evals += 1;
                                sub_has_m2l_cl[si] = true;
                            } else {
                                far_cluster_evals += subs.sub_indices(si).len() as u64;
                            }
                        }
                    } else {
                        far_cluster_evals += m_u64;
                    }
                }
            },
            |nid_u32| {
                let node_id = nid_u32 as usize;
                let node = &self.multipole.nodes[node_id];
                let rf = r_fars[node_id] as f64;
                let d_min = aabb_min_distance(node.center, brick_lo, brick_hi);
                if rf.is_finite() && d_min >= rf {
                    if node.max_ord.is_some() {
                        if node_is_m2l_eligible(
                            node,
                            &tree.node_rot_norms[node_id],
                            m,
                            d_min,
                            rf,
                            tree.node_m2l_shares[node_id],
                            brick_center,
                            brick_radius,
                            eff_budget,
                        ) {
                            m2l_leaf_evals += 1;
                            brick_has_m2l_lf = true;
                        } else if subs.n_subs > 1 && node.max_ord.is_some_and(|o| o >= 3) {
                            for si in 0..subs.n_subs {
                                let sb_len = subs.sub_indices(si).len();
                                if node_is_m2l_eligible(
                                    node,
                                    &tree.node_rot_norms[node_id],
                                    sb_len,
                                    d_min,
                                    rf,
                                    tree.node_m2l_shares[node_id],
                                    subs.centers[si],
                                    subs.radii[si],
                                    eff_budget,
                                ) {
                                    m2l_leaf_evals += 1;
                                    sub_has_m2l_lf[si] = true;
                                } else {
                                    far_leaf_evals += sb_len as u64;
                                }
                            }
                        } else {
                            far_leaf_evals += m_u64;
                        }
                    }
                } else {
                    let node_pairs: u64 = node
                        .tier_ranges
                        .iter()
                        .map(|&(s, e)| e.saturating_sub(s) as u64)
                        .sum();
                    if node.nuc_charge != 0.0 || node_pairs > 0 {
                        near_pair_evals += m_u64 * node_pairs;
                    }
                }
            },
        );
        let m2l_total = m2l_cluster_evals + m2l_sub_cluster_evals + m2l_leaf_evals;
        let mut l2p_evals = if brick_has_m2l_cl || brick_has_m2l_lf {
            m_u64
        } else {
            0
        };
        for si in 0..subs.n_subs {
            if sub_has_m2l_cl[si] || sub_has_m2l_lf[si] {
                l2p_evals += subs.sub_indices(si).len() as u64;
            }
        }
        (
            near_pair_evals,
            far_cluster_evals + far_leaf_evals + m2l_total + l2p_evals,
            m2l_total,
        )
    }

    #[cfg(all(test, feature = "gpu"))]
    fn count_brick_screened_flat(
        &self,
        m: usize,
        brick_lo: [f64; 3],
        brick_hi: [f64; 3],
        r_fars: &[f32],
    ) -> (u64, u64) {
        let mut near_pair_evals = 0u64;
        let mut far_node_evals = 0u64;
        let m_u64 = m as u64;
        for (node_id, node) in self.multipole.nodes.iter().enumerate() {
            let rf = r_fars[node_id] as f64;
            let d_min = aabb_min_distance(node.center, brick_lo, brick_hi);
            if rf.is_finite() && d_min >= rf {
                if node.max_ord.is_some() {
                    far_node_evals += m_u64;
                }
            } else {
                let node_pairs: u64 = node
                    .tier_ranges
                    .iter()
                    .map(|&(s, e)| e.saturating_sub(s) as u64)
                    .sum();
                if node.nuc_charge == 0.0 && node_pairs == 0 {
                    continue;
                }
                near_pair_evals += m_u64 * node_pairs;
            }
        }
        (near_pair_evals, far_node_evals)
    }

    /// Count `(near_pair_evals, far_evals)` across packed 64-point bricks without evaluating
    /// integrals, sharing the exact brick partitioning and cluster tree of `eval_points_in_range`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn count_brick_work(
        &self,
        points_bohr: &[[f64; 3]],
        acc: ScreeningAccuracy,
    ) -> (u64, u64) {
        if points_bohr.is_empty() {
            return (0, 0);
        }
        let r_fars: Vec<f32> = self
            .multipole
            .nodes
            .iter()
            .map(|nd| nd.r_far(acc, self.multipole.n_active_approx, false))
            .collect();
        let tree = self.cluster_tree(acc);
        let total_budget = self.screening_total_budget(acc);
        let (packed_pts, orig_indices) = brick_pack_points(points_bohr);
        let mut total_near = 0u64;
        let mut total_far = 0u64;
        for (u, unit) in packed_pts.chunks(POINT_UNIT).enumerate() {
            let unit_start = u * POINT_UNIT;
            for_each_point_brick(unit, |off, pts, lo, hi| {
                let orig_slice = &orig_indices[unit_start + off..unit_start + off + pts.len()];
                let real_len = orig_slice.iter().take_while(|&&oi| oi != u32::MAX).count();
                if real_len > 0 {
                    let (n_p, f_n, _) = self.count_brick_screened(
                        &pts[..real_len],
                        lo,
                        hi,
                        &r_fars,
                        &tree,
                        total_budget,
                    );
                    total_near += n_p;
                    total_far += f_n;
                }
                true
            });
        }
        (total_near, total_far)
    }

    /// Count per-brick M2L cluster accumulations across packed 64-point bricks for `acc`.
    #[cfg(test)]
    pub(crate) fn count_brick_m2l_evals(
        &self,
        points_bohr: &[[f64; 3]],
        acc: ScreeningAccuracy,
    ) -> u64 {
        if points_bohr.is_empty() {
            return 0;
        }
        let r_fars: Vec<f32> = self
            .multipole
            .nodes
            .iter()
            .map(|nd| nd.r_far(acc, self.multipole.n_active_approx, false))
            .collect();
        let tree = self.cluster_tree(acc);
        let total_budget = self.screening_total_budget(acc);
        let (packed_pts, orig_indices) = brick_pack_points(points_bohr);
        let mut total_m2l = 0u64;
        for (u, unit) in packed_pts.chunks(POINT_UNIT).enumerate() {
            let unit_start = u * POINT_UNIT;
            for_each_point_brick(unit, |off, pts, lo, hi| {
                let orig_slice = &orig_indices[unit_start + off..unit_start + off + pts.len()];
                let real_len = orig_slice.iter().take_while(|&&oi| oi != u32::MAX).count();
                if real_len > 0 {
                    let (_, _, m2l_n) = self.count_brick_screened(
                        &pts[..real_len],
                        lo,
                        hi,
                        &r_fars,
                        &tree,
                        total_budget,
                    );
                    total_m2l += m2l_n;
                }
                true
            });
        }
        total_m2l
    }

    /// Evaluate only the far-field multipole/tree contribution across packed 64-point bricks,
    /// toggling per-brick M2L local expansions via `enable_m2l` for Task 1 vs Task 2 benchmarking.
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn eval_far_field_points_for_bench(
        &self,
        points_bohr: &[[f64; 3]],
        acc: ScreeningAccuracy,
        enable_m2l: bool,
    ) -> Vec<f32> {
        let n = points_bohr.len();
        if n == 0 {
            return Vec::new();
        }
        let r_fars: Vec<f32> = self
            .multipole
            .nodes
            .iter()
            .map(|nd| nd.r_far(acc, self.multipole.n_active_approx, false))
            .collect();
        let tree = self.cluster_tree(acc);
        let total_budget = if enable_m2l {
            self.screening_total_budget(acc)
        } else {
            0.0
        };
        let (packed_pts, orig_indices) = brick_pack_points(points_bohr);
        let m_packed = packed_pts.len();
        let mut sorted_out = vec![0.0f32; m_packed];
        let n_units = m_packed.div_ceil(POINT_UNIT);
        let slots: Vec<Mutex<&mut [f32]>> =
            sorted_out.chunks_mut(POINT_UNIT).map(Mutex::new).collect();

        let _ = parallel_units(n_units, 0, None, |u| {
            let unit_start = u * POINT_UNIT;
            let mut out_chunk = slots[u].lock().unwrap_or_else(|e| e.into_inner());
            let unit_len = out_chunk.len();
            let unit_pts = &packed_pts[unit_start..unit_start + unit_len];
            let mut acc_buf = [0.0f64; ESP_BRICK_ITEMS];
            let mut far_cluster_acc = [0.0f64; ESP_BRICK_ITEMS];
            for_each_point_brick(unit_pts, |off, pts, lo, hi| {
                let orig_slice = &orig_indices[unit_start + off..unit_start + off + pts.len()];
                let m = orig_slice.iter().take_while(|&&oi| oi != u32::MAX).count();
                if m > 0 {
                    let bpts = &pts[..m];
                    acc_buf[..m].fill(0.0);
                    far_cluster_acc[..m].fill(0.0);
                    let (brick_center, brick_radius) = point_brick_center_and_radius(bpts, lo, hi);
                    let eff_budget = if total_budget > 0.0 {
                        total_budget * (1.0 + 5.0 * certified_brick_v_lower_bound(&tree, &self.multipole.nodes, lo, hi))
                    } else {
                        0.0
                    };
                    let subs = BrickSubPartition::build(bpts, eff_budget > 0.0);
                    let mut brick_raw_cl = LocalRawAccum::new(brick_center);
                    let mut brick_raw_lf = LocalRawAccum::new(brick_center);
                    let mut sub_raws_cl = subs.make_raws();
                    let mut sub_raws_lf = subs.make_raws();
                    let has_comp = tree.cluster_comp_moments.len() == tree.clusters.len()
                        && tree.node_comp_moments.len() == self.multipole.nodes.len();
                    for_each_far_m2l_and_near(
                        &tree,
                        lo,
                        hi,
                        brick_center,
                        brick_radius,
                        eff_budget,
                        |cl| {
                            if has_comp {
                                brick_raw_cl.accumulate_compressed(
                                    cl.center,
                                    cl.max_ord,
                                    &tree.cluster_comp_moments[cl.cluster_idx as usize],
                                );
                            }
                        },
                        |cl| {
                            if cl.max_ord.is_some() {
                                if has_comp && subs.n_subs > 1 && cl.max_ord.is_some_and(|o| o >= 3) {
                                    for si in 0..subs.n_subs {
                                        if cluster_is_m2l_eligible(
                                            cl,
                                            subs.centers[si],
                                            subs.radii[si],
                                            eff_budget,
                                        ) {
                                            sub_raws_cl[si].accumulate_compressed(
                                                cl.center,
                                                cl.max_ord,
                                                &tree.cluster_comp_moments[cl.cluster_idx as usize],
                                            );
                                        } else {
                                            for &pi in subs.sub_indices(si) {
                                                let idx = pi as usize;
                                                far_cluster_acc[idx] += eval_multipole_moments_at(
                                                    cl.center,
                                                    cl.max_ord,
                                                    &cl.moments,
                                                    bpts[idx],
                                                );
                                            }
                                        }
                                    }
                                } else {
                                    for (pt, slot) in bpts.iter().zip(&mut far_cluster_acc[..m]) {
                                        *slot += eval_multipole_moments_at(
                                            cl.center,
                                            cl.max_ord,
                                            &cl.moments,
                                            *pt,
                                        );
                                    }
                                }
                            }
                        },
                        |nid_u32| {
                            let node_id = nid_u32 as usize;
                            let node = &self.multipole.nodes[node_id];
                            let rf = r_fars[node_id] as f64;
                            let d_min = aabb_min_distance(node.center, lo, hi);
                            if rf.is_finite() && d_min >= rf && node.max_ord.is_some() {
                                if has_comp
                                    && node_is_m2l_eligible(
                                        node,
                                        &tree.node_rot_norms[node_id],
                                        m,
                                        d_min,
                                        rf,
                                        tree.node_m2l_shares[node_id],
                                        brick_center,
                                        brick_radius,
                                        eff_budget,
                                    )
                                {
                                    brick_raw_lf.accumulate_compressed(
                                        node.center,
                                        node.max_ord,
                                        &tree.node_comp_moments[node_id],
                                    );
                                } else if has_comp
                                    && subs.n_subs > 1
                                    && node.max_ord.is_some_and(|o| o >= 3)
                                {
                                    for si in 0..subs.n_subs {
                                        let idxs = subs.sub_indices(si);
                                        if node_is_m2l_eligible(
                                            node,
                                            &tree.node_rot_norms[node_id],
                                            idxs.len(),
                                            d_min,
                                            rf,
                                            tree.node_m2l_shares[node_id],
                                            subs.centers[si],
                                            subs.radii[si],
                                            eff_budget,
                                        ) {
                                            sub_raws_lf[si].accumulate_compressed(
                                                node.center,
                                                node.max_ord,
                                                &tree.node_comp_moments[node_id],
                                            );
                                        } else {
                                            for &pi in idxs {
                                                let idx = pi as usize;
                                                acc_buf[idx] +=
                                                    eval_multipole_node_at(node, bpts[idx]);
                                            }
                                        }
                                    }
                                } else {
                                    for (pt, slot) in bpts.iter().zip(&mut acc_buf[..m]) {
                                        *slot += eval_multipole_node_at(node, *pt);
                                    }
                                }
                            }
                        },
                    );
                    brick_raw_cl.merge_from(&brick_raw_lf);
                    if brick_raw_cl.has_any {
                        let mut local_exp = LocalExpansion::new(brick_center);
                        brick_raw_cl.finish_into(&mut local_exp);
                        for (pt, slot) in bpts.iter().zip(&mut far_cluster_acc[..m]) {
                            *slot += l2p(&local_exp, *pt);
                        }
                    }
                    for si in 0..subs.n_subs {
                        sub_raws_cl[si].merge_from(&sub_raws_lf[si]);
                        if sub_raws_cl[si].has_any {
                            let mut sb_exp = LocalExpansion::new(subs.centers[si]);
                            sub_raws_cl[si].finish_into(&mut sb_exp);
                            for &pi in subs.sub_indices(si) {
                                let idx = pi as usize;
                                far_cluster_acc[idx] += l2p(&sb_exp, bpts[idx]);
                            }
                        }
                    }
                    for (dst, (&a, &fc)) in out_chunk[off..off + m]
                        .iter_mut()
                        .zip(acc_buf[..m].iter().zip(&far_cluster_acc[..m]))
                    {
                        *dst = (a + fc) as f32;
                    }
                }
                true
            });
        });
        drop(slots);
        let mut out = vec![0.0f32; n];
        for (sorted_idx, &orig_idx) in orig_indices.iter().enumerate() {
            if orig_idx != u32::MAX {
                out[orig_idx as usize] = sorted_out[sorted_idx];
            }
        }
        out
    }

    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn count_brick_work_flat_for_test(
        &self,
        points_bohr: &[[f64; 3]],
        acc: ScreeningAccuracy,
    ) -> (u64, u64) {
        if points_bohr.is_empty() {
            return (0, 0);
        }
        let r_fars: Vec<f32> = self
            .multipole
            .nodes
            .iter()
            .map(|nd| nd.r_far(acc, self.multipole.n_active_approx, false))
            .collect();
        let (packed_pts, orig_indices) = brick_pack_points(points_bohr);
        let mut total_near = 0u64;
        let mut total_far = 0u64;
        for (u, unit) in packed_pts.chunks(POINT_UNIT).enumerate() {
            let unit_start = u * POINT_UNIT;
            for_each_point_brick(unit, |off, pts, lo, hi| {
                let orig_slice = &orig_indices[unit_start + off..unit_start + off + pts.len()];
                let real_len = orig_slice.iter().take_while(|&&oi| oi != u32::MAX).count();
                if real_len > 0 {
                    let (n_p, f_n) = self.count_brick_screened_flat(real_len, lo, hi, &r_fars);
                    total_near += n_p;
                    total_far += f_n;
                }
                true
            });
        }
        (total_near, total_far)
    }

    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn eval_points_flat_for_test(
        &self,
        points_bohr: &[[f64; 3]],
        acc: ScreeningAccuracy,
    ) -> Vec<f32> {
        let n = points_bohr.len();
        if n == 0 {
            return Vec::new();
        }
        let r_fars: Vec<f32> = self
            .multipole
            .nodes
            .iter()
            .map(|nd| nd.r_far(acc, self.multipole.n_active_approx, false))
            .collect();
        let flat_tree = EspClusterTree {
            clusters: Vec::new(),
            leaf_nodes: Vec::new(),
            direct_nodes: (0..self.multipole.nodes.len() as u32).collect(),
            node_m2l_shares: vec![0.0; self.multipole.nodes.len()],
            node_rot_norms: Vec::new(),
            cluster_comp_moments: Vec::new(),
            node_comp_moments: Vec::new(),
            cluster_v_bounds: Vec::new(),
            node_v_bounds: Vec::new(),
        };
        let (packed_pts, orig_indices) = brick_pack_points(points_bohr);
        let mut sorted_out = vec![0.0f32; packed_pts.len()];
        let mut acc_buf = [0.0f64; ESP_BRICK_ITEMS];
        let mut f_buf = [0.0f64; MAX_L_SUM + 1];
        let mut r_buf = [0.0f64; MAX_HERMITE_LEN];
        let mut tmp_buf = [0.0f64; MAX_HERMITE_LEN];
        for_each_point_brick(&packed_pts, |off, pts, lo, hi| {
            let orig_slice = &orig_indices[off..off + pts.len()];
            let real_len = orig_slice.iter().take_while(|&&oi| oi != u32::MAX).count();
            if real_len > 0 {
                self.eval_brick_screened(
                    &pts[..real_len],
                    lo,
                    hi,
                    &r_fars,
                    &flat_tree,
                    0.0,
                    &mut acc_buf,
                    &mut f_buf,
                    &mut r_buf,
                    &mut tmp_buf,
                );
                for (dst, &val) in sorted_out[off..off + real_len]
                    .iter_mut()
                    .zip(&acc_buf[..real_len])
                {
                    *dst = val as f32;
                }
            }
            true
        });
        let mut out = vec![0.0f32; n];
        for (si, &oi) in orig_indices.iter().enumerate() {
            if oi != u32::MAX {
                out[oi as usize] = sorted_out[si];
            }
        }
        out
    }

    /// Count `(near_pair_evals, far_evals)` across `4x4x4` grid bricks without evaluating
    /// integrals, sharing the exact brick partitioning and cluster tree of `eval_on_grid_in_range`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn count_grid_brick_work(
        &self,
        spec: GridSpec,
        acc: ScreeningAccuracy,
    ) -> (u64, u64) {
        const BRICK_DIM: usize = 4;
        let [nx, ny, nz] = spec.dims;
        let Some(ny_nz) = ny.checked_mul(nz) else {
            return (0, 0);
        };
        if nx.checked_mul(ny_nz).unwrap_or(0) == 0 {
            return (0, 0);
        }
        let r_fars: Vec<f32> = self
            .multipole
            .nodes
            .iter()
            .map(|nd| nd.r_far(acc, self.multipole.n_active_approx, false))
            .collect();
        let tree = self.cluster_tree(acc);
        let total_budget = self.screening_total_budget(acc);
        let mut total_near = 0u64;
        let mut total_far = 0u64;
        let n_xbricks = nx.div_ceil(BRICK_DIM);
        for bx in 0..n_xbricks {
            let i0 = bx * BRICK_DIM;
            let i1 = (i0 + BRICK_DIM).min(nx);
            for_each_grid_brick_in_xslab(
                &spec,
                i0,
                i1,
                ny_nz,
                |_| false,
                |m, brick_pts, _, lo, hi| {
                    let (n_p, f_n, _) = self.count_brick_screened(
                        &brick_pts[..m],
                        lo,
                        hi,
                        &r_fars,
                        &tree,
                        total_budget,
                    );
                    total_near += n_p;
                    total_far += f_n;
                    true
                },
            );
        }
        (total_near, total_far)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_brick_screened(
        &self,
        brick_pts: &[[f64; 3]],
        brick_lo: [f64; 3],
        brick_hi: [f64; 3],
        r_fars: &[f32],
        tree: &EspClusterTree,
        total_budget: f64,
        acc_buf: &mut [f64; ESP_BRICK_ITEMS],
        f_buf: &mut [f64; MAX_L_SUM + 1],
        r_buf: &mut [f64; MAX_HERMITE_LEN],
        tmp_buf: &mut [f64; MAX_HERMITE_LEN],
    ) {
        let m = brick_pts.len();
        acc_buf[..m].fill(0.0);
        let mut far_cluster_acc = [0.0f64; ESP_BRICK_ITEMS];
        let (brick_center, brick_radius) =
            point_brick_center_and_radius(brick_pts, brick_lo, brick_hi);
        let eff_budget = if total_budget > 0.0 {
            total_budget * (1.0 + 5.0 * certified_brick_v_lower_bound(tree, &self.multipole.nodes, brick_lo, brick_hi))
        } else {
            0.0
        };
        let subs = BrickSubPartition::build(brick_pts, eff_budget > 0.0);
        let mut brick_raw_cl = LocalRawAccum::new(brick_center);
        let mut brick_raw_lf = LocalRawAccum::new(brick_center);
        let mut sub_raws_cl = subs.make_raws();
        let mut sub_raws_lf = subs.make_raws();
        let has_comp = tree.cluster_comp_moments.len() == tree.clusters.len()
            && tree.node_comp_moments.len() == self.multipole.nodes.len();
        #[cfg(test)]
        let mut local_near = 0u64;
        #[cfg(test)]
        let mut local_far_clusters = 0u64;
        #[cfg(test)]
        let mut local_m2l_clusters = 0u64;
        #[cfg(test)]
        let mut local_m2l_sub_clusters = 0u64;
        #[cfg(test)]
        let mut local_m2l_leaves = 0u64;
        #[cfg(test)]
        let mut local_far_leaves = 0u64;
        for_each_far_m2l_and_near(
            tree,
            brick_lo,
            brick_hi,
            brick_center,
            brick_radius,
            eff_budget,
            |cl| {
                if has_comp {
                    brick_raw_cl.accumulate_compressed(
                        cl.center,
                        cl.max_ord,
                        &tree.cluster_comp_moments[cl.cluster_idx as usize],
                    );
                    #[cfg(test)]
                    {
                        local_m2l_clusters += 1;
                    }
                }
            },
            |cl| {
                if cl.max_ord.is_some() {
                    if has_comp && subs.n_subs > 1 && cl.max_ord.is_some_and(|o| o >= 3) {
                        for si in 0..subs.n_subs {
                            if cluster_is_m2l_eligible(
                                cl,
                                subs.centers[si],
                                subs.radii[si],
                                eff_budget,
                            ) {
                                sub_raws_cl[si].accumulate_compressed(
                                    cl.center,
                                    cl.max_ord,
                                    &tree.cluster_comp_moments[cl.cluster_idx as usize],
                                );
                                #[cfg(test)]
                                {
                                    local_m2l_sub_clusters += 1;
                                }
                            } else {
                                for &pi in subs.sub_indices(si) {
                                    #[cfg(test)]
                                    {
                                        local_far_clusters += 1;
                                    }
                                    let idx = pi as usize;
                                    far_cluster_acc[idx] += eval_multipole_moments_at(
                                        cl.center,
                                        cl.max_ord,
                                        &cl.moments,
                                        brick_pts[idx],
                                    );
                                }
                            }
                        }
                    } else {
                        for (pt, slot) in brick_pts.iter().zip(&mut far_cluster_acc[..m]) {
                            #[cfg(test)]
                            {
                                local_far_clusters += 1;
                            }
                            *slot += eval_multipole_moments_at(
                                cl.center,
                                cl.max_ord,
                                &cl.moments,
                                *pt,
                            );
                        }
                    }
                }
            },
            |nid_u32| {
                let node_id = nid_u32 as usize;
                let node = &self.multipole.nodes[node_id];
                let rf = r_fars[node_id] as f64;
                let d_min = aabb_min_distance(node.center, brick_lo, brick_hi);
                if rf.is_finite() && d_min >= rf {
                    if node.max_ord.is_some() {
                        if has_comp
                            && node_is_m2l_eligible(
                                node,
                                &tree.node_rot_norms[node_id],
                                m,
                                d_min,
                                rf,
                                tree.node_m2l_shares[node_id],
                                brick_center,
                                brick_radius,
                                eff_budget,
                            )
                        {
                            brick_raw_lf.accumulate_compressed(
                                node.center,
                                node.max_ord,
                                &tree.node_comp_moments[node_id],
                            );
                            #[cfg(test)]
                            {
                                local_m2l_leaves += 1;
                            }
                        } else if has_comp
                            && subs.n_subs > 1
                            && node.max_ord.is_some_and(|o| o >= 3)
                        {
                            for si in 0..subs.n_subs {
                                let idxs = subs.sub_indices(si);
                                if node_is_m2l_eligible(
                                    node,
                                    &tree.node_rot_norms[node_id],
                                    idxs.len(),
                                    d_min,
                                    rf,
                                    tree.node_m2l_shares[node_id],
                                    subs.centers[si],
                                    subs.radii[si],
                                    eff_budget,
                                ) {
                                    sub_raws_lf[si].accumulate_compressed(
                                        node.center,
                                        node.max_ord,
                                        &tree.node_comp_moments[node_id],
                                    );
                                    #[cfg(test)]
                                    {
                                        local_m2l_leaves += 1;
                                    }
                                } else {
                                    for &pi in idxs {
                                        #[cfg(test)]
                                        {
                                            local_far_leaves += 1;
                                        }
                                        let idx = pi as usize;
                                        acc_buf[idx] +=
                                            eval_multipole_node_at(node, brick_pts[idx]);
                                    }
                                }
                            }
                        } else {
                            for (pt, slot) in brick_pts.iter().zip(&mut acc_buf[..m]) {
                                #[cfg(test)]
                                {
                                    local_far_leaves += 1;
                                }
                                *slot += eval_multipole_node_at(node, *pt);
                            }
                        }
                    }
                } else {
                    let has_nuc = node.nuc_charge != 0.0;
                    let has_pairs = node.tier_ranges.iter().any(|&(s, e)| s < e);
                    if has_nuc || has_pairs {
                        for (pt, slot) in brick_pts.iter().zip(&mut acc_buf[..m]) {
                            if has_nuc {
                                let dx = pt[0] - node.center[0];
                                let dy = pt[1] - node.center[1];
                                let dz = pt[2] - node.center[2];
                                let r = (dx * dx + dy * dy + dz * dz).sqrt();
                                if r > 1e-6 {
                                    *slot += node.nuc_charge / r;
                                }
                            }
                            for &(s, e) in &node.tier_ranges {
                                for pair in &self.pairs[s as usize..e as usize] {
                                    #[cfg(test)]
                                    {
                                        local_near += 1;
                                    }
                                    *slot -= self.eval_pair_with_bufs(
                                        pair,
                                        *pt,
                                        f_buf,
                                        r_buf,
                                        tmp_buf,
                                        BoysMode::Table,
                                    );
                                }
                            }
                        }
                    }
                }
            },
        );
        brick_raw_cl.merge_from(&brick_raw_lf);
        #[cfg(test)]
        let mut l2p_evals = 0u64;
        if brick_raw_cl.has_any {
            let mut local_exp = LocalExpansion::new(brick_center);
            brick_raw_cl.finish_into(&mut local_exp);
            for (pt, slot) in brick_pts.iter().zip(&mut far_cluster_acc[..m]) {
                *slot += l2p(&local_exp, *pt);
            }
            #[cfg(test)]
            {
                l2p_evals += m as u64;
            }
        }
        for si in 0..subs.n_subs {
            sub_raws_cl[si].merge_from(&sub_raws_lf[si]);
            if sub_raws_cl[si].has_any {
                let mut sb_exp = LocalExpansion::new(subs.centers[si]);
                sub_raws_cl[si].finish_into(&mut sb_exp);
                let idxs = subs.sub_indices(si);
                for &pi in idxs {
                    let idx = pi as usize;
                    far_cluster_acc[idx] += l2p(&sb_exp, brick_pts[idx]);
                }
                #[cfg(test)]
                {
                    l2p_evals += idxs.len() as u64;
                }
            }
        }
        for (dst, &fc) in acc_buf[..m].iter_mut().zip(&far_cluster_acc[..m]) {
            *dst += fc;
        }
        #[cfg(test)]
        {
            self.test_near_pair_evals
                .fetch_add(local_near, Ordering::Relaxed);
            self.test_far_node_evals.fetch_add(
                local_far_clusters
                    + local_far_leaves
                    + local_m2l_clusters
                    + local_m2l_sub_clusters
                    + local_m2l_leaves
                    + l2p_evals,
                Ordering::Relaxed,
            );
        }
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
        let exact = ctrl.is_some_and(|c| c.exact);
        let completed = if exact {
            let n_units = n.div_ceil(POINT_UNIT);
            let done_units = AtomicUsize::new(0);
            let slots: Vec<Mutex<&mut [f32]>> =
                out.chunks_mut(POINT_UNIT).map(Mutex::new).collect();

            let ok = parallel_units(n_units, 0, ctrl, |u| {
                let start = u * POINT_UNIT;
                let mut out_chunk = slots[u].lock().unwrap_or_else(|e| e.into_inner());
                let pts = &points_bohr[start..start + out_chunk.len()];
                for (&pt, slot) in pts.iter().zip(out_chunk.iter_mut()) {
                    *slot = self.eval_point_exact(pt) as f32;
                }
                let finished = done_units.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(c) = ctrl {
                    update_progress_range(c, (finished * POINT_UNIT).min(n), n, range);
                }
            });
            drop(slots);
            ok
        } else {
            let acc = ctrl.map_or(ScreeningAccuracy::Standard, |c| c.screening);
            let r_fars: Vec<f32> = self
                .multipole
                .nodes
                .iter()
                .map(|nd| nd.r_far(acc, self.multipole.n_active_approx, false))
                .collect();
            let tree = self.cluster_tree(acc);
            let sigma = self.screening_total_budget(acc);
            let (packed_pts, orig_indices) = brick_pack_points(points_bohr);
            let m_packed = packed_pts.len();
            let mut sorted_out = vec![0.0f32; m_packed];
            let n_units = m_packed.div_ceil(POINT_UNIT);
            let done_units = AtomicUsize::new(0);
            let slots: Vec<Mutex<&mut [f32]>> =
                sorted_out.chunks_mut(POINT_UNIT).map(Mutex::new).collect();

            let ok = parallel_units(n_units, 0, ctrl, |u| {
                let unit_start = u * POINT_UNIT;
                let mut out_chunk = slots[u].lock().unwrap_or_else(|e| e.into_inner());
                let unit_len = out_chunk.len();
                let mut acc_buf = [0.0f64; ESP_BRICK_ITEMS];
                let mut f_buf = [0.0f64; MAX_L_SUM + 1];
                let mut r_buf = [0.0f64; MAX_HERMITE_LEN];
                let mut tmp_buf = [0.0f64; MAX_HERMITE_LEN];
                let unit_pts = &packed_pts[unit_start..unit_start + unit_len];
                let mut cancelled = false;
                for_each_point_brick(unit_pts, |off, pts, lo, hi| {
                    if ctrl.is_some_and(EvalControl::is_cancelled) {
                        cancelled = true;
                        return false;
                    }
                    let orig_slice = &orig_indices[unit_start + off..unit_start + off + pts.len()];
                    let real_len = orig_slice.iter().take_while(|&&oi| oi != u32::MAX).count();
                    if real_len > 0 {
                        self.eval_brick_screened(
                            &pts[..real_len],
                            lo,
                            hi,
                            &r_fars,
                            &tree,
                            sigma,
                            &mut acc_buf,
                            &mut f_buf,
                            &mut r_buf,
                            &mut tmp_buf,
                        );
                        for (dst, &val) in out_chunk[off..off + real_len]
                            .iter_mut()
                            .zip(&acc_buf[..real_len])
                        {
                            *dst = val as f32;
                        }
                    }
                    true
                });
                if cancelled {
                    return;
                }
                let finished = done_units.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(c) = ctrl {
                    update_progress_range(c, (finished * POINT_UNIT).min(m_packed), m_packed, range);
                }
            });
            drop(slots);
            if ok {
                for (sorted_idx, &orig_idx) in orig_indices.iter().enumerate() {
                    if orig_idx != u32::MAX {
                        out[orig_idx as usize] = sorted_out[sorted_idx];
                    }
                }
            }
            ok
        };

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
        let exact = ctrl.is_some_and(|c| c.exact);
        let done_slabs = AtomicUsize::new(0);
        let mut global_min = f32::INFINITY;
        let mut global_max = f32::NEG_INFINITY;

        let completed = if exact {
            let cancel_step = (ny / 16).max(1);
            let slots: Vec<Mutex<(&mut [f32], f32, f32)>> = out
                .chunks_mut(ny_nz)
                .map(|s| Mutex::new((s, f32::INFINITY, f32::NEG_INFINITY)))
                .collect();

            let ok = parallel_units(nx, 0, ctrl, |i| {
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
                        let v = self.eval_point_exact(voxel_bohr(&spec, i, j, k)) as f32;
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

            if ok {
                for slot in slots {
                    let (_, s_min, s_max) = slot.into_inner().unwrap_or_else(|e| e.into_inner());
                    global_min = global_min.min(s_min);
                    global_max = global_max.max(s_max);
                }
            } else {
                drop(slots);
            }
            ok
        } else {
            const BRICK_DIM: usize = 4;
            let acc = ctrl.map_or(ScreeningAccuracy::Standard, |c| c.screening);
            let r_fars: Vec<f32> = self
                .multipole
                .nodes
                .iter()
                .map(|nd| nd.r_far(acc, self.multipole.n_active_approx, false))
                .collect();
            let tree = self.cluster_tree(acc);
            let sigma = self.screening_total_budget(acc);
            let slab_stride = BRICK_DIM.checked_mul(ny_nz)?;
            let n_xbricks = nx.div_ceil(BRICK_DIM);
            let cancel_step = (ny.div_ceil(BRICK_DIM) / 4).max(1);
            let slots: Vec<Mutex<(&mut [f32], f32, f32)>> = out
                .chunks_mut(slab_stride)
                .map(|s| Mutex::new((s, f32::INFINITY, f32::NEG_INFINITY)))
                .collect();

            let ok = parallel_units(n_xbricks, 0, ctrl, |bx| {
                let i0 = bx * BRICK_DIM;
                let i1 = (i0 + BRICK_DIM).min(nx);
                let mut guard = slots[bx].lock().unwrap_or_else(|e| e.into_inner());
                let (slice_mut, slot_min, slot_max) = &mut *guard;
                let mut local_min = f32::INFINITY;
                let mut local_max = f32::NEG_INFINITY;
                let mut acc_buf = [0.0f64; ESP_BRICK_ITEMS];
                let mut f_buf = [0.0f64; MAX_L_SUM + 1];
                let mut r_buf = [0.0f64; MAX_HERMITE_LEN];
                let mut tmp_buf = [0.0f64; MAX_HERMITE_LEN];

                let mut cancelled = false;
                for_each_grid_brick_in_xslab(
                    &spec,
                    i0,
                    i1,
                    ny_nz,
                    |j_brick| {
                        let c = j_brick.is_multiple_of(cancel_step)
                            && ctrl.is_some_and(EvalControl::is_cancelled);
                        if c {
                            cancelled = true;
                        }
                        c
                    },
                    |m, brick_pts, brick_offs, lo, hi| {
                        self.eval_brick_screened(
                            &brick_pts[..m],
                            lo,
                            hi,
                            &r_fars,
                            &tree,
                            sigma,
                            &mut acc_buf,
                            &mut f_buf,
                            &mut r_buf,
                            &mut tmp_buf,
                        );
                        for t in 0..m {
                            let v = acc_buf[t] as f32;
                            slice_mut[brick_offs[t]] = v;
                            if v.is_finite() {
                                local_min = local_min.min(v);
                                local_max = local_max.max(v);
                            }
                        }
                        true
                    },
                );
                if cancelled {
                    return;
                }
                *slot_min = local_min;
                *slot_max = local_max;
                let d = done_slabs.fetch_add(i1 - i0, Ordering::Relaxed) + (i1 - i0);
                if let Some(c) = ctrl {
                    update_progress_range(c, d, nx, range);
                }
            });

            if ok {
                for slot in slots {
                    let (_, s_min, s_max) = slot.into_inner().unwrap_or_else(|e| e.into_inner());
                    global_min = global_min.min(s_min);
                    global_max = global_max.max(s_max);
                }
            } else {
                drop(slots);
            }
            ok
        };

        if !completed {
            return None;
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

    /// Precomputed read-only screening tables shared across CPU worker threads in hybrid brick mode.
    #[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
    pub(crate) fn brick_cpu_ctx(&self, ctrl: &EvalControl) -> EspCpuBrickCtx {
        let exact = ctrl.exact;
        let acc = ctrl.screening;
        if exact {
            EspCpuBrickCtx {
                exact: true,
                r_fars: Vec::new(),
                tree: self.cluster_tree(ScreeningAccuracy::Exact),
                sigma: 0.0,
            }
        } else {
            let r_fars = self
                .multipole
                .nodes
                .iter()
                .map(|nd| nd.r_far(acc, self.multipole.n_active_approx, false))
                .collect();
            let tree = self.cluster_tree(acc);
            let sigma = self.screening_total_budget(acc);
            EspCpuBrickCtx {
                exact: false,
                r_fars,
                tree,
                sigma,
            }
        }
    }

    /// Evaluate a single <= 64-point spatial brick on the CPU using `Standard` brick screening.
    #[allow(dead_code)]
    pub(crate) fn eval_point_brick(&self, pts: &[[f64; 3]], out: &mut [f32]) {
        let len = pts.len().min(out.len()).min(ESP_BRICK_ITEMS);
        if len == 0 {
            return;
        }
        let ctrl = EvalControl::default();
        let ctx = self.brick_cpu_ctx(&ctrl);
        let mut scratch = EspBrickScratch::new();
        self.eval_packed_point_brick(&ctx, &pts[..len], len, &mut out[..len], &mut scratch);
    }

    /// Evaluate one 64-slot packed point brick (`real_len <= brick_pts.len() <= 64`) into `out[..real_len]`.
    #[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
    pub(crate) fn eval_packed_point_brick(
        &self,
        ctx: &EspCpuBrickCtx,
        brick_pts: &[[f64; 3]],
        real_len: usize,
        out: &mut [f32],
        scratch: &mut EspBrickScratch,
    ) {
        let n_eval = real_len.min(brick_pts.len()).min(out.len()).min(ESP_BRICK_ITEMS);
        if n_eval == 0 {
            return;
        }
        if ctx.exact {
            for (dst, &pt) in out[..n_eval].iter_mut().zip(&brick_pts[..n_eval]) {
                *dst = self.eval_point_exact(pt) as f32;
            }
            return;
        }
        let (lo, hi) = point_brick_aabb(brick_pts);
        self.eval_brick_screened(
            &brick_pts[..n_eval],
            lo,
            hi,
            &ctx.r_fars,
            &ctx.tree,
            ctx.sigma,
            &mut scratch.acc_buf,
            &mut scratch.f_buf,
            &mut scratch.r_buf,
            &mut scratch.tmp_buf,
        );
        for (dst, &val) in out[..n_eval].iter_mut().zip(&scratch.acc_buf[..n_eval]) {
            *dst = val as f32;
        }
    }

    /// Evaluate one 4-x-slab grid unit (`bx * 4 .. ((bx + 1) * 4).min(nx)`) into `out_slice`,
    /// returning `Some((min, max))` or `None` if cancelled via `ctrl`.
    #[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
    pub(crate) fn eval_grid_xbrick(
        &self,
        ctx: &EspCpuBrickCtx,
        spec: &GridSpec,
        bx: usize,
        ctrl: Option<&EvalControl>,
        out_slice: &mut [f32],
        scratch: &mut EspBrickScratch,
    ) -> Option<(f32, f32)> {
        const BRICK_DIM: usize = 4;
        let [nx, ny, nz] = spec.dims;
        let ny_nz = ny.checked_mul(nz)?;
        let i0 = bx.checked_mul(BRICK_DIM)?;
        if i0 >= nx {
            return Some((f32::INFINITY, f32::NEG_INFINITY));
        }
        let i1 = (i0 + BRICK_DIM).min(nx);
        let mut local_min = f32::INFINITY;
        let mut local_max = f32::NEG_INFINITY;

        if ctx.exact {
            let cancel_step = (ny / 16).max(1);
            for i in i0..i1 {
                let slab_off = (i - i0) * ny_nz;
                for j in 0..ny {
                    if j % cancel_step == 0 && ctrl.is_some_and(EvalControl::is_cancelled) {
                        return None;
                    }
                    let base = slab_off + j * nz;
                    for k in 0..nz {
                        let v = self.eval_point_exact(voxel_bohr(spec, i, j, k)) as f32;
                        out_slice[base + k] = v;
                        if v.is_finite() {
                            local_min = local_min.min(v);
                            local_max = local_max.max(v);
                        }
                    }
                }
            }
            return Some((local_min, local_max));
        }

        let cancel_step = (ny.div_ceil(BRICK_DIM) / 4).max(1);
        let mut cancelled = false;
        for_each_grid_brick_in_xslab(
            spec,
            i0,
            i1,
            ny_nz,
            |j_brick| {
                let c = j_brick.is_multiple_of(cancel_step)
                    && ctrl.is_some_and(EvalControl::is_cancelled);
                if c {
                    cancelled = true;
                }
                c
            },
            |m, brick_pts, brick_offs, lo, hi| {
                self.eval_brick_screened(
                    &brick_pts[..m],
                    lo,
                    hi,
                    &ctx.r_fars,
                    &ctx.tree,
                    ctx.sigma,
                    &mut scratch.acc_buf,
                    &mut scratch.f_buf,
                    &mut scratch.r_buf,
                    &mut scratch.tmp_buf,
                );
                for t in 0..m {
                    let v = scratch.acc_buf[t] as f32;
                    out_slice[brick_offs[t]] = v;
                    if v.is_finite() {
                        local_min = local_min.min(v);
                        local_max = local_max.max(v);
                    }
                }
                true
            },
        );
        if cancelled {
            None
        } else {
            Some((local_min, local_max))
        }
    }
}

#[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
pub(crate) struct EspCpuBrickCtx {
    exact: bool,
    r_fars: Vec<f32>,
    tree: Arc<EspClusterTree>,
    sigma: f64,
}

#[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
pub(crate) struct EspBrickScratch {
    acc_buf: [f64; ESP_BRICK_ITEMS],
    f_buf: [f64; MAX_L_SUM + 1],
    r_buf: [f64; MAX_HERMITE_LEN],
    tmp_buf: [f64; MAX_HERMITE_LEN],
}

impl EspBrickScratch {
    pub(crate) fn new() -> Self {
        Self {
            acc_buf: [0.0; ESP_BRICK_ITEMS],
            f_buf: [0.0; MAX_L_SUM + 1],
            r_buf: [0.0; MAX_HERMITE_LEN],
            tmp_buf: [0.0; MAX_HERMITE_LEN],
        }
    }
}

#[inline]
fn point_brick_aabb(pts: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in pts {
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
    }
    if !lo[0].is_finite() {
        lo = [0.0; 3];
        hi = [0.0; 3];
    }
    (lo, hi)
}

fn for_each_point_brick<F: FnMut(usize, &[[f64; 3]], [f64; 3], [f64; 3]) -> bool>(
    slice_pts: &[[f64; 3]],
    mut visit: F,
) {
    let mut off = 0usize;
    while off < slice_pts.len() {
        let b_len = (slice_pts.len() - off).min(ESP_BRICK_ITEMS);
        let pts = &slice_pts[off..off + b_len];
        let (lo, hi) = point_brick_aabb(pts);
        if !visit(off, pts, lo, hi) {
            return;
        }
        off += b_len;
    }
}

fn for_each_grid_brick_in_xslab<C, F>(
    spec: &GridSpec,
    i0: usize,
    i1: usize,
    ny_nz: usize,
    mut should_cancel_row: C,
    mut visit: F,
) where
    C: FnMut(usize) -> bool,
    F: FnMut(
        usize,
        &[[f64; 3]; ESP_BRICK_ITEMS],
        &[usize; ESP_BRICK_ITEMS],
        [f64; 3],
        [f64; 3],
    ) -> bool,
{
    const BRICK_DIM: usize = 4;
    let [_, ny, nz] = spec.dims;
    let mut brick_pts = [[0.0f64; 3]; ESP_BRICK_ITEMS];
    let mut brick_offs = [0usize; ESP_BRICK_ITEMS];
    let mut j0 = 0usize;
    while j0 < ny {
        if should_cancel_row(j0 / BRICK_DIM) {
            return;
        }
        let j1 = (j0 + BRICK_DIM).min(ny);
        let mut k0 = 0usize;
        while k0 < nz {
            let k1 = (k0 + BRICK_DIM).min(nz);
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            let mut m = 0usize;
            for i in i0..i1 {
                let i_base = (i - i0) * ny_nz;
                for j in j0..j1 {
                    let j_base = i_base + j * nz;
                    for k in k0..k1 {
                        let p = voxel_bohr(spec, i, j, k);
                        for a in 0..3 {
                            lo[a] = lo[a].min(p[a]);
                            hi[a] = hi[a].max(p[a]);
                        }
                        brick_pts[m] = p;
                        brick_offs[m] = j_base + k;
                        m += 1;
                    }
                }
            }
            if !lo[0].is_finite() {
                lo = [0.0; 3];
                hi = [0.0; 3];
            }
            if !visit(m, &brick_pts, &brick_offs, lo, hi) {
                return;
            }
            k0 += BRICK_DIM;
        }
        j0 += BRICK_DIM;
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
pub(crate) const fn hermite_len(l: usize) -> usize {
    (l + 1) * (l + 2) * (l + 3) / 6
}

/// Dense index for `(t, u, v)` grouped by `ord = t + u + v`.
#[inline]
pub(crate) const fn hermite_idx(t: usize, u: usize, v: usize) -> usize {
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
pub(crate) fn hermite_coulomb_r(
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
    fn esp_screening_retains_small_moments_of_tight_f_shell() {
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
            atoms: vec![Atom {
                s: "H".into(),
                p: [0.0; 3],
            }],
            coords_bohr: vec![center],
            nuclear_charges: vec![1.0],
            shells: vec![shell],
            nbf,
            n_alpha: 1,
            n_beta: 0,
            unrestricted: false,
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: Vec::new(),
        };
        let mut dm = vec![0.0; nbf * (nbf + 1) / 2];
        dm[0] = 1.0;
        let esp = EspEvaluator::new(&wf, &dm);
        let point = [0.0, 0.0, 0.049805873147651974];
        let exact = esp.eval_point_exact(point);
        for screening in [
            ScreeningAccuracy::Exact,
            ScreeningAccuracy::Standard,
            ScreeningAccuracy::Fast,
        ] {
            let ctrl = EvalControl {
                screening,
                ..Default::default()
            };
            let got = esp
                .eval_points_in_range(&[point], Some(&ctrl), (0, 1000))
                .unwrap()[0];
            assert!(
                crate::chem::probes::within_tolerance(ProbeKind::Esp, f64::from(got), exact),
                "{screening:?}: screened={got}, exact={exact}"
            );
        }
    }

    #[test]
    fn esp_screening_pure_nuclear_tree_includes_all_leaves_in_budget() {
        // 128 signed unit charges (16 Group-A + 16 Group-B balanced quadrupoles centered around
        // `x = 4.55` bohr) with zero basis shells (`n_active_approx == 1`, `nodes.len() == 128`).
        // Quadrupole moments cancel so `V_exact([0,0,0]) ~ 0.040 Ha`, while order-8 M2M truncation
        // errors add coherently (`~8.8e-4 Ha` at `[0,0,0]`, `> 3.6x` over ESP tolerance) if
        // `build_cluster_tree` divides by `n_active` (= 1) instead of `n_active.max(nodes.len())`.
        let mut atoms = Vec::with_capacity(128);
        let mut coords = Vec::with_capacity(128);
        let mut charges = Vec::with_capacity(128);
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
                atoms.push(Atom {
                    s: "H".into(),
                    p: [p[0] as f32, p[1] as f32, p[2] as f32],
                });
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
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: Vec::new(),
        };
        let esp = EspEvaluator::new(&wf, &[]);
        assert_eq!(esp.multipole.n_active_approx, 1);
        assert_eq!(esp.multipole.nodes.len(), 128);

        // Evaluate `[0, 0, 0]` both as a standalone probe ( matching single-point evaluation where
        // `brick_radius == 0` accepts the root cluster directly without `subtree_all_m2l_within_2`
        // descent) and inside a 64-point brick.
        let single = [[0.0, 0.0, 0.0]];
        let exact0 = esp.eval_point_exact(single[0]);
        for screening in [
            ScreeningAccuracy::Exact,
            ScreeningAccuracy::Standard,
            ScreeningAccuracy::Fast,
        ] {
            let ctrl = EvalControl {
                screening,
                ..Default::default()
            };
            let v0 = esp
                .eval_points_in_range(&single, Some(&ctrl), (0, 1000))
                .unwrap()[0];
            assert!(
                crate::chem::probes::within_tolerance(ProbeKind::Esp, f64::from(v0), exact0),
                "single-point {screening:?}: screened={v0}, exact={exact0}"
            );
        }

        let mut pts = Vec::with_capacity(64);
        for bx in 0..8 {
            for by in 0..8 {
                pts.push([0.0, (bx as f64 - 3.5) * 0.01, (by as f64 - 3.5) * 0.01]);
            }
        }
        let exacts: Vec<f64> = pts.iter().map(|&p| esp.eval_point_exact(p)).collect();
        for screening in [
            ScreeningAccuracy::Exact,
            ScreeningAccuracy::Standard,
            ScreeningAccuracy::Fast,
        ] {
            let ctrl = EvalControl {
                screening,
                ..Default::default()
            };
            let got = esp
                .eval_points_in_range(&pts, Some(&ctrl), (0, 1000))
                .unwrap();
            for (i, (&v, &exact)) in got.iter().zip(&exacts).enumerate() {
                assert!(
                    crate::chem::probes::within_tolerance(ProbeKind::Esp, f64::from(v), exact),
                    "{screening:?} pt {i} {:?}: screened={v}, exact={exact}",
                    pts[i]
                );
            }
        }
    }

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

    fn make_wf_six_center_spdf() -> Wavefunction {
        let coords = [
            [-2.4, -0.6, -0.3],
            [-1.3, 0.8, 0.4],
            [-0.2, -0.5, 0.9],
            [0.9, 0.7, -0.6],
            [1.8, -0.4, 0.2],
            [2.7, 0.5, -0.5],
        ];
        let charges = [6.0, 7.0, 8.0, 1.0, 16.0, 26.0];
        let symbols = ["C", "N", "O", "H", "S", "Fe"];
        let mut atoms = Vec::with_capacity(coords.len());
        let mut shells = Vec::new();
        for (i, &c) in coords.iter().enumerate() {
            atoms.push(Atom {
                s: symbols[i].into(),
                p: [c[0] as f32, c[1] as f32, c[2] as f32],
            });
            let l_pair = match i % 3 {
                0 => (0u8, 3u8),
                1 => (1u8, 2u8),
                _ => (0u8, 2u8),
            };
            shells.push(Shell::new(
                c,
                l_pair.0,
                true,
                ShellConvention::MoldenFlipFg,
                vec![3.2 + i as f64 * 0.2, 0.65],
                &[0.52, 0.58],
                true,
                true,
            ));
            shells.push(Shell::new(
                c,
                l_pair.1,
                true,
                ShellConvention::MoldenFlipFg,
                vec![1.9 + i as f64 * 0.15, 0.42],
                &[0.47, 0.63],
                true,
                true,
            ));
        }
        let nbf: usize = shells.iter().map(Shell::nbf).sum();
        let mut coefs0 = vec![0.0f64; nbf];
        let mut coefs1 = vec![0.0f64; nbf];
        for i in 0..nbf {
            coefs0[i] = ((i as f64 * 0.73 + 0.2).sin()) * 0.25;
            coefs1[i] = ((i as f64 * 1.19 - 0.5).cos()) * 0.25;
        }
        Wavefunction {
            atoms,
            coords_bohr: coords.to_vec(),
            nuclear_charges: charges.to_vec(),
            shells,
            nbf,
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
                    coefs: coefs0,
                },
                Orbital {
                    index_1based: 2,
                    energy_eh: -0.45,
                    occ: 2.0,
                    spin: Spin::Alpha,
                    sym: String::new(),
                    coefs: coefs1,
                },
            ],
            densities: Vec::new(),
        }
    }

    #[test]
    fn esp_evaluator_new_with_ctrl_cancels_cleanly_and_matches_serial() {
        let wf = make_wf_six_center_spdf();
        let dm = wf.total_density_lower_tri().unwrap();

        // 1. Pre-cancelled EvalControl returns None immediately.
        let pre_cancelled = EvalControl::default();
        pre_cancelled.cancel.store(true, Ordering::Relaxed);
        assert!(EspEvaluator::new_with_ctrl(&wf, &dm, Some(&pre_cancelled), (0, 150)).is_none());

        // 2. Multi-threaded (4) vs single-threaded (1) produce identical pairs and advance to 150.
        let ctrl_serial = EvalControl {
            threads: 1,
            ..EvalControl::default()
        };
        let ctrl_mt = EvalControl {
            threads: 4,
            ..EvalControl::default()
        };
        let ev_serial = EspEvaluator::new_with_ctrl(&wf, &dm, Some(&ctrl_serial), (0, 150))
            .expect("serial build should succeed");
        let ev_mt = EspEvaluator::new_with_ctrl(&wf, &dm, Some(&ctrl_mt), (0, 150))
            .expect("parallel build should succeed");
        assert_eq!(ctrl_serial.progress.load(Ordering::Relaxed), 150);
        assert_eq!(ctrl_mt.progress.load(Ordering::Relaxed), 150);
        assert_eq!(ev_serial.n_lo, ev_mt.n_lo);
        assert_eq!(ev_serial.pairs.len(), ev_mt.pairs.len());
        assert!(!ev_serial.pairs.is_empty());
        for (a, b) in ev_serial.pairs.iter().zip(&ev_mt.pairs) {
            assert_eq!(a.p, b.p);
            assert_eq!(a.gamma, b.gamma);
            assert_eq!(a.l_sum, b.l_sum);
            assert_eq!(a.atom_idx, b.atom_idx);
            assert_eq!(a.term_start, b.term_start);
            assert_eq!(a.term_count, b.term_count);
            let s = a.term_start as usize;
            let e = s + a.term_count as usize;
            assert_eq!(ev_serial.term_index[s..e], ev_mt.term_index[s..e]);
            assert_eq!(ev_serial.term_weight[s..e], ev_mt.term_weight[s..e]);
        }

        // 3. Mid-build cancellation via on_progress when progress >= 40 returns None cleanly.
        let mut mid_ctrl = EvalControl {
            threads: 1,
            ..EvalControl::default()
        };
        let p_ref = std::sync::Arc::clone(&mid_ctrl.progress);
        let c_ref = std::sync::Arc::clone(&mid_ctrl.cancel);
        mid_ctrl.on_progress = Some(std::sync::Arc::new(move || {
            if p_ref.load(Ordering::Relaxed) >= 40 {
                c_ref.store(true, Ordering::Relaxed);
            }
        }));
        assert!(EspEvaluator::new_with_ctrl(&wf, &dm, Some(&mid_ctrl), (0, 150)).is_none());
        assert!(mid_ctrl.cancel.load(Ordering::Relaxed));
        assert!(mid_ctrl.progress.load(Ordering::Relaxed) < 150);
    }

    #[test]
    fn eval_probes_exact_matches_eval_point_exact_and_packs_term_orders() {
        // 1. Verify angular_tier, hermite_ord_u16, and pack_term_index_ord round-trip.
        assert_eq!(NUM_ESP_TIERS, 4);
        for l in 0..=MAX_L_SUM {
            let expected_tier = match l {
                0..=2 => 0,
                3..=4 => 1,
                5..=8 => 2,
                _ => 3,
            };
            assert_eq!(angular_tier(l), expected_tier, "angular_tier({l})");
        }
        for ord in 0..=MAX_L_SUM {
            let lo = ord * (ord + 1) * (ord + 2) / 6;
            let hi = (ord + 1) * (ord + 2) * (ord + 3) / 6;
            for idx in lo..hi {
                let idx_u16 = idx as u16;
                let got_ord = hermite_ord_u16(idx_u16);
                assert_eq!(got_ord as usize, ord, "hermite_ord_u16({idx})");
                let packed = pack_term_index_ord(idx_u16, got_ord);
                assert_eq!(packed & 0xFFFF, idx as u32);
                assert_eq!(packed >> 16, ord as u32);
            }
        }

        // 2. Verify one-center shell pairs set atom_idx == Some(a) and two-center pairs set None.
        let mut wf = make_wf_six_center_spdf();
        // Heavy nuclear charges to stress large-magnitude nuclear/electronic cancellation.
        wf.nuclear_charges = vec![29.0, 47.0, 79.0, 1.0, 82.0, 26.0];
        let dm = wf.total_density_lower_tri().unwrap();
        let eval = EspEvaluator::new(&wf, &dm);
        let mut saw_one_center = false;
        let mut saw_two_center = false;
        for pr in &eval.pairs {
            match pr.atom_idx {
                Some(a) => {
                    saw_one_center = true;
                    let c = wf.coords_bohr[a as usize];
                    let dx = pr.p[0] - c[0];
                    let dy = pr.p[1] - c[1];
                    let dz = pr.p[2] - c[2];
                    assert!(
                        dx * dx + dy * dy + dz * dz < 1e-18,
                        "one-center pair atom_idx={a} has shifted center {:?} vs {c:?}",
                        pr.p
                    );
                }
                None => saw_two_center = true,
            }
        }
        assert!(saw_one_center && saw_two_center);

        // 3. Verify eval_probes_exact matches eval_point_exact to <= 1e-13 Ha across 32 points.
        let pts: Vec<[f64; 3]> = (0..32)
            .map(|i| {
                let t = i as f64 * 0.37;
                [
                    -3.0 + (i as f64) * 0.21,
                    t.sin() * 2.3,
                    t.cos() * 1.9,
                ]
            })
            .collect();
        let ctrl_mt = EvalControl {
            threads: 4,
            ..EvalControl::default()
        };
        let got = eval
            .eval_probes_exact(&pts, Some(&ctrl_mt))
            .expect("eval_probes_exact should succeed");
        assert_eq!(got.len(), pts.len());
        for (i, (&g, &pt)) in got.iter().zip(&pts).enumerate() {
            let exp = eval.eval_point_exact(pt);
            assert!(
                (g - exp).abs() <= 1e-13,
                "probe {i} mismatch: got={g:.17e}, exp={exp:.17e}, diff={:.3e}",
                (g - exp).abs()
            );
        }

        // Multi-chunk (> 2048 pairs) path check.
        let coords_big: Vec<[f64; 3]> = (0..6)
            .map(|i| [i as f64 * 0.7 - 1.75, (i % 2) as f64 * 0.35, (i % 3) as f64 * 0.2])
            .collect();
        let shells_big: Vec<Shell> = coords_big
            .iter()
            .flat_map(|&c| {
                [
                    Shell::new(c, 0, true, ShellConvention::Fchk, vec![5.0, 2.5, 1.2, 0.6, 0.3, 0.15], &[0.2; 6], true, true),
                    Shell::new(c, 1, true, ShellConvention::Fchk, vec![4.0, 2.0, 1.0, 0.5, 0.25, 0.12], &[0.2; 6], true, true),
                ]
            })
            .collect();
        let nbf_big: usize = shells_big.iter().map(Shell::nbf).sum();
        let wf_big = Wavefunction {
            atoms: (0..6).map(|_| Atom { s: "Fe".into(), p: [0.0; 3] }).collect(),
            coords_bohr: coords_big,
            nuclear_charges: vec![26.0, 79.0, 82.0, 47.0, 29.0, 6.0],
            shells: shells_big,
            nbf: nbf_big,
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
                coefs: (0..nbf_big).map(|i| ((i as f64 * 0.91).sin()) * 0.3).collect(),
            }],
            densities: Vec::new(),
        };
        let dm_big = wf_big.total_density_lower_tri().unwrap();
        let eval_big = EspEvaluator::new(&wf_big, &dm_big);
        assert!(eval_big.pairs.len() > 2048, "expected > 2048 pairs, got {}", eval_big.pairs.len());
        let got_big = eval_big
            .eval_probes_exact(&pts, Some(&ctrl_mt))
            .expect("multi-chunk eval_probes_exact should succeed");
        for (i, (&g, &pt)) in got_big.iter().zip(&pts).enumerate() {
            let exp = eval_big.eval_point_exact(pt);
            assert!(
                (g - exp).abs() <= 1e-13,
                "big probe {i} mismatch: got={g:.17e}, exp={exp:.17e}, diff={:.3e}",
                (g - exp).abs()
            );
        }
        assert_eq!(eval_big.eval_probes_exact(&[], Some(&ctrl_mt)), Some(Vec::new()));
        let cancelled = EvalControl::default();
        cancelled.cancel.store(true, Ordering::Relaxed);
        assert!(eval_big.eval_probes_exact(&pts, Some(&cancelled)).is_none());
    }

    #[test]
    fn count_brick_work_matches_instrumented_eval() {
        let wf = make_wf_six_center_spdf();
        let dm = wf.total_density_lower_tri().unwrap();
        let eval = EspEvaluator::new(&wf, &dm);

        let pts: Vec<[f64; 3]> = (0..300)
            .map(|i| {
                let t = i as f64 * 0.23;
                let r = 0.8 + (i as f64) * 0.08;
                [r * t.cos(), r * t.sin(), -4.0 + (i as f64) * 0.05]
            })
            .collect();

        let ctrl = EvalControl {
            screening: ScreeningAccuracy::Standard,
            ..EvalControl::default()
        };

        eval.reset_test_work_counts();
        let vals = eval
            .eval_points_in_range(&pts, Some(&ctrl), (0, 1000))
            .expect("screened eval_points_in_range should complete");
        assert_eq!(vals.len(), pts.len());
        let (inst_near, inst_far) = eval.test_work_counts();
        let (cnt_near, cnt_far) = eval.count_brick_work(&pts, ScreeningAccuracy::Standard);
        assert!(cnt_near > 0, "expected non-zero near pair evals");
        assert!(cnt_far > 0, "expected non-zero far node evals");
        assert_eq!((cnt_near, cnt_far), (inst_near, inst_far));

        let spec = GridSpec {
            origin: [-8.0, -8.0, -8.0],
            axes: [[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 2.5]],
            dims: [7, 6, 5],
        };
        eval.reset_test_work_counts();
        let _grid = eval
            .eval_on_grid_in_range(spec, "esp".into(), Some(&ctrl), (0, 1000))
            .expect("screened eval_on_grid_in_range should complete");
        let (g_inst_near, g_inst_far) = eval.test_work_counts();
        let (g_cnt_near, g_cnt_far) = eval.count_grid_brick_work(spec, ScreeningAccuracy::Standard);
        assert!(g_cnt_near > 0 && g_cnt_far > 0);
        assert_eq!((g_cnt_near, g_cnt_far), (g_inst_near, g_inst_far));
    }
}
