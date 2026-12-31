//! Two-tier error-bounded far-field multipole hierarchy (`L_mp = 6`), band-split `f64`
//! concentric nuclear pre-cancellation, and 30-bit Morton brick sorting for ESP evaluation.

use crate::chem::esp::{
    FACTORIAL, HermitePair, MAX_HERMITE_LEN, NUM_ESP_TIERS, angular_tier, hermite_idx,
};
use crate::chem::probes::ProbeKind;
use crate::chem::screening::{ScreeningAccuracy, f64_to_f32_up, screening_budget};
use std::collections::BTreeMap;
use std::f64::consts::PI;

pub(crate) const L_MP: usize = 6;
pub(crate) const MULTIPOLE_LEN: usize = 84;
pub(crate) const T_CUT: f64 = 42.0;
pub(crate) const T_CUT_EXACT: f64 = 45.0;
pub(crate) const GAMMA_DIRECT_MAX: f64 = 0.15;
pub(crate) const CELL_SIDE_BOHR: f64 = 1.5;
pub(crate) const MIN_TWOCENTER_MP_PAIRS: usize = 8;
pub(crate) const MIN_TWOCENTER_MP_TERMS: usize = 64;

const BAND_CORE_MIN: f64 = 8.0;
const BAND_TIGHT_MIN: f64 = 1.5;
const R_MIN_NUC_BOHR: f64 = 1e-4;
const SOURCE_QUANT_SCALE: f64 = 1e10;

/// One concentric atomic node, two-center bond-cell node, pure-nuclear node, or direct-diffuse
/// bucket inside [`EspMultipoleHierarchy`].
pub(crate) struct MultipoleNode {
    pub(crate) center: [f64; 3],
    pub(crate) nuc_charge: f64,
    pub(crate) gamma_min: f64,
    pub(crate) rho: f64,
    pub(crate) c_shift: f64,
    pub(crate) c_high: f64,
    pub(crate) max_ord: Option<u8>,
    pub(crate) moments: [f64; MULTIPOLE_LEN],
    pub(crate) tier_ranges: [(u32, u32); NUM_ESP_TIERS],
}

impl MultipoleNode {
    /// Certified far-field substitution cutoff radius (in Bohr), rounded upward to `f32`.
    /// Returns `f32::INFINITY` when the node must always be evaluated directly.
    pub(crate) fn r_far(
        &self,
        acc: ScreeningAccuracy,
        n_active: usize,
        force_direct_all: bool,
    ) -> f32 {
        if force_direct_all
            || self.c_shift.is_infinite()
            || self.gamma_min.is_nan()
            || self.gamma_min <= 0.0
        {
            return f32::INFINITY;
        }
        let r_min_nuc = if self.nuc_charge != 0.0 {
            R_MIN_NUC_BOHR
        } else {
            0.0
        };
        let c_rem = self.c_shift + self.c_high;
        if acc == ScreeningAccuracy::Exact {
            if self.rho != 0.0 || self.c_shift != 0.0 || self.c_high != 0.0 {
                return f32::INFINITY;
            }
            let r_exp = if self.gamma_min.is_finite() {
                (T_CUT_EXACT / self.gamma_min).sqrt()
            } else {
                0.0
            };
            return f64_to_f32_up(r_exp.max(r_min_nuc));
        }
        let r_exp = if self.gamma_min.is_finite() {
            (T_CUT / self.gamma_min).sqrt()
        } else {
            0.0
        };
        if c_rem == 0.0 {
            return f64_to_f32_up(r_exp.max(r_min_nuc));
        }
        let eps_mp = screening_budget(acc, ProbeKind::Esp);
        let sigma = eps_mp / (n_active.max(1) as f64);
        let high_floor = if self.c_high > 0.0 { 1.0 } else { 0.0 };
        let r_mp = (c_rem / sigma).powf(0.125);
        let r_bound = (self.rho + r_exp.max(high_floor).max(r_mp)).max(r_min_nuc);
        f64_to_f32_up(r_bound)
    }
}

/// Screening-independent two-tier multipole hierarchy over reordered `(tier, node_id)` pairs.
pub(crate) struct EspMultipoleHierarchy {
    pub(crate) nodes: Vec<MultipoleNode>,
    #[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
    pub(crate) tier_offsets: [usize; NUM_ESP_TIERS + 1],
    pub(crate) n_active_approx: usize,
}

#[inline]
fn gamma_band(gamma: f64) -> Option<u8> {
    if gamma.is_nan() || gamma < GAMMA_DIRECT_MAX {
        None
    } else if gamma >= BAND_CORE_MIN {
        Some(0)
    } else if gamma >= BAND_TIGHT_MIN {
        Some(1)
    } else {
        Some(2)
    }
}

#[inline]
fn ord_range(ord: usize) -> (usize, usize) {
    let lo = ord * (ord + 1) * (ord + 2) / 6;
    let hi = (ord + 1) * (ord + 2) * (ord + 3) / 6;
    (lo, hi)
}

#[inline]
fn compute_max_ord(moments: &[f64; MULTIPOLE_LEN]) -> Option<u8> {
    for ord in (0..=L_MP).rev() {
        let (lo, hi) = ord_range(ord);
        if moments[lo..hi].iter().any(|&v| v != 0.0) {
            return Some(ord as u8);
        }
    }
    None
}

#[inline]
fn dist_3d(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

struct TwoCenterSrc {
    p: [f64; 3],
    max_pair_offset: f64,
    l_max: usize,
    moments: [f64; MULTIPOLE_LEN],
    hi_moments: Option<Box<[f64; MAX_HERMITE_LEN]>>,
}

/// Build the screening-independent multipole hierarchy and reorder `(pairs, term_index, term_weight)`
/// contiguously by `(angular_tier in 0..4, node_id in 0..nodes.len())`.
pub(crate) fn build_multipole_hierarchy(
    nuc_coords: &[[f64; 3]],
    nuc_charges: &[f64],
    pairs: Vec<HermitePair>,
    term_index: &[u16],
    term_weight: &[f64],
) -> (EspMultipoleHierarchy, Vec<HermitePair>, Vec<u16>, Vec<f64>) {
    build_multipole_hierarchy_with_thresholds(
        nuc_coords,
        nuc_charges,
        pairs,
        term_index,
        term_weight,
        MIN_TWOCENTER_MP_PAIRS,
        MIN_TWOCENTER_MP_TERMS,
    )
}

/// Build the multipole hierarchy with explicit profitability thresholds for promoting a
/// two-center bond cell into a `MultipoleNode` (cells below both thresholds fold into the
/// always-near direct bucket).
pub(crate) fn build_multipole_hierarchy_with_thresholds(
    nuc_coords: &[[f64; 3]],
    nuc_charges: &[f64],
    pairs: Vec<HermitePair>,
    term_index: &[u16],
    term_weight: &[f64],
    min_twocenter_pairs: usize,
    min_twocenter_terms: usize,
) -> (EspMultipoleHierarchy, Vec<HermitePair>, Vec<u16>, Vec<f64>) {
    let n_atoms = nuc_coords.len().min(nuc_charges.len());
    let n_pairs = pairs.len();

    let mut one_center_groups: BTreeMap<(u32, u8), Vec<usize>> = BTreeMap::new();
    let mut atom_bands: Vec<[bool; 3]> = vec![[false; 3]; n_atoms];
    let mut two_center_groups: BTreeMap<(i64, i64, i64, u8), Vec<usize>> = BTreeMap::new();
    let mut direct_diffuse: Vec<usize> = Vec::new();

    for (pair_idx, pr) in pairs.iter().enumerate() {
        let Some(band) = gamma_band(pr.gamma) else {
            direct_diffuse.push(pair_idx);
            continue;
        };
        if let Some(a) = pr.atom_idx
            && (a as usize) < n_atoms
        {
            atom_bands[a as usize][band as usize] = true;
            one_center_groups.entry((a, band)).or_default().push(pair_idx);
        } else {
            let ix = (pr.p[0] / CELL_SIDE_BOHR).floor() as i64;
            let iy = (pr.p[1] / CELL_SIDE_BOHR).floor() as i64;
            let iz = (pr.p[2] / CELL_SIDE_BOHR).floor() as i64;
            two_center_groups
                .entry((ix, iy, iz, band))
                .or_default()
                .push(pair_idx);
        }
    }

    let mut q_rem: Vec<f64> = nuc_charges[..n_atoms].to_vec();
    let mut nodes: Vec<MultipoleNode> = Vec::new();
    let mut pair_node = vec![0u32; n_pairs];

    // 1. Isolated concentric one-center atomic nodes (rho = 0, band-split f64 nuclear pre-cancellation).
    for ((atom_u32, band), indices) in one_center_groups {
        let a = atom_u32 as usize;
        let center = nuc_coords[a];
        let mut gamma_min = f64::INFINITY;
        let mut q_elec = 0.0f64;
        let mut moments = [0.0f64; MULTIPOLE_LEN];
        let mut hi_moments: Option<Box<[f64; MAX_HERMITE_LEN]>> = None;
        let mut l_max = 0usize;

        let node_id = u32::try_from(nodes.len()).expect("ESP multipole node count exceeds u32::MAX");
        for &pair_idx in &indices {
            pair_node[pair_idx] = node_id;
            let pr = &pairs[pair_idx];
            gamma_min = gamma_min.min(pr.gamma);
            l_max = l_max.max(pr.l_sum);
            let f0_pref = 0.5 * (PI / pr.gamma).sqrt();
            let s = pr.term_start as usize;
            let e = s + pr.term_count as usize;
            for (&hi_u16, &w) in term_index[s..e].iter().zip(&term_weight[s..e]) {
                let hi = hi_u16 as usize;
                let contrib = f0_pref * w;
                if hi == 0 {
                    q_elec += contrib;
                } else if hi < MULTIPOLE_LEN {
                    moments[hi] -= contrib;
                } else {
                    let buf = hi_moments.get_or_insert_with(|| Box::new([0.0f64; MAX_HERMITE_LEN]));
                    buf[hi] -= contrib;
                }
            }
        }

        let is_final_band = ((band + 1) as usize..3).all(|b| !atom_bands[a][b]);
        let z_b = if is_final_band {
            let z = q_rem[a];
            q_rem[a] = 0.0;
            z
        } else if q_rem[a] > 0.0 {
            let z = q_elec.clamp(0.0, q_rem[a]);
            q_rem[a] -= z;
            z
        } else {
            0.0
        };
        moments[0] = z_b - q_elec;

        let mut c_high = 0.0f64;
        if let Some(buf) = hi_moments {
            for (k, &fac) in FACTORIAL.iter().enumerate().take(l_max + 1).skip(L_MP + 1) {
                let (lo, hi) = ord_range(k);
                let sum_abs: f64 = buf[lo..hi].iter().map(|v| v.abs()).sum();
                if sum_abs > 0.0 {
                    c_high += fac * sum_abs;
                }
            }
        }

        nodes.push(MultipoleNode {
            center,
            nuc_charge: z_b,
            gamma_min,
            rho: 0.0,
            c_shift: 0.0,
            c_high,
            max_ord: compute_max_ord(&moments),
            moments,
            tier_ranges: [(0, 0); NUM_ESP_TIERS],
        });
    }

    // 2. Pure-nuclear concentric nodes for atoms without any gamma >= 0.15 one-center pairs.
    for a in 0..n_atoms {
        let has_any_band = atom_bands[a][0] || atom_bands[a][1] || atom_bands[a][2];
        let z = q_rem[a];
        if !has_any_band && z != 0.0 {
            let mut moments = [0.0f64; MULTIPOLE_LEN];
            moments[0] = z;
            nodes.push(MultipoleNode {
                center: nuc_coords[a],
                nuc_charge: z,
                gamma_min: f64::INFINITY,
                rho: 0.0,
                c_shift: 0.0,
                c_high: 0.0,
                max_ord: Some(0),
                moments,
                tier_ranges: [(0, 0); NUM_ESP_TIERS],
            });
        }
    }

    // 3. Moment-weighted 1.5-bohr two-center bond cells (L_mp = 6).
    for indices in two_center_groups.into_values() {
        let cell_terms: usize = indices
            .iter()
            .map(|&i| pairs[i].term_count as usize)
            .sum();
        if indices.len() < min_twocenter_pairs && cell_terms < min_twocenter_terms {
            direct_diffuse.extend(indices);
            continue;
        }
        let node_id = u32::try_from(nodes.len()).expect("ESP multipole node count exceeds u32::MAX");
        let mut gamma_min = f64::INFINITY;
        let mut src_map: BTreeMap<(i64, i64, i64), TwoCenterSrc> = BTreeMap::new();

        for &pair_idx in &indices {
            pair_node[pair_idx] = node_id;
            let pr = &pairs[pair_idx];
            gamma_min = gamma_min.min(pr.gamma);
            let qkey = (
                (pr.p[0] * SOURCE_QUANT_SCALE).round() as i64,
                (pr.p[1] * SOURCE_QUANT_SCALE).round() as i64,
                (pr.p[2] * SOURCE_QUANT_SCALE).round() as i64,
            );
            let src = src_map.entry(qkey).or_insert_with(|| TwoCenterSrc {
                p: pr.p,
                max_pair_offset: 0.0,
                l_max: 0,
                moments: [0.0f64; MULTIPOLE_LEN],
                hi_moments: None,
            });
            src.max_pair_offset = src.max_pair_offset.max(dist_3d(pr.p, src.p));
            src.l_max = src.l_max.max(pr.l_sum);
            let f0_pref = 0.5 * (PI / pr.gamma).sqrt();
            let s = pr.term_start as usize;
            let e = s + pr.term_count as usize;
            for (&hi_u16, &w) in term_index[s..e].iter().zip(&term_weight[s..e]) {
                let hi = hi_u16 as usize;
                let contrib = -f0_pref * w;
                if hi < MULTIPOLE_LEN {
                    src.moments[hi] += contrib;
                } else {
                    let buf = src
                        .hi_moments
                        .get_or_insert_with(|| Box::new([0.0f64; MAX_HERMITE_LEN]));
                    buf[hi] += contrib;
                }
            }
        }

        let sources: Vec<TwoCenterSrc> = src_map.into_values().collect();
        let mut w_sum = 0.0f64;
        let mut weighted_p = [0.0f64; 3];
        let mut mean_p = [0.0f64; 3];
        for src in &sources {
            let ws: f64 = src.moments.iter().map(|v| v.abs()).sum();
            w_sum += ws;
            for a in 0..3 {
                weighted_p[a] += ws * src.p[a];
                mean_p[a] += src.p[a];
            }
        }
        let center = if sources.len() == 1 {
            sources[0].p
        } else if w_sum > 0.0 {
            [
                weighted_p[0] / w_sum,
                weighted_p[1] / w_sum,
                weighted_p[2] / w_sum,
            ]
        } else {
            let inv_n = 1.0 / (sources.len() as f64);
            [mean_p[0] * inv_n, mean_p[1] * inv_n, mean_p[2] * inv_n]
        };

        let mut moments = [0.0f64; MULTIPOLE_LEN];
        let mut rho = 0.0f64;
        let mut c_shift = 0.0f64;
        let mut c_high = 0.0f64;

        for src in &sources {
            let dx = src.p[0] - center[0];
            let dy = src.p[1] - center[1];
            let dz = src.p[2] - center[2];
            let rho_s = (dx * dx + dy * dy + dz * dz).sqrt() + src.max_pair_offset;
            rho = rho.max(rho_s);

            let l_cap = src.l_max.min(L_MP);
            if rho_s == 0.0 {
                for idx in 0..MULTIPOLE_LEN {
                    moments[idx] += src.moments[idx];
                }
            } else {
                let mut dpx = [1.0f64; L_MP + 1];
                let mut dpy = [1.0f64; L_MP + 1];
                let mut dpz = [1.0f64; L_MP + 1];
                for m in 1..=L_MP {
                    dpx[m] = dpx[m - 1] * dx / (m as f64);
                    dpy[m] = dpy[m - 1] * dy / (m as f64);
                    dpz[m] = dpz[m - 1] * dz / (m as f64);
                }
                for t_ord in 0..=l_cap {
                    let rem = L_MP - t_ord;
                    for t in (0..=t_ord).rev() {
                        for u in (0..=(t_ord - t)).rev() {
                            let v = t_ord - t - u;
                            let mv = src.moments[hermite_idx(t, u, v)];
                            if mv == 0.0 {
                                continue;
                            }
                            for a in 0..=rem {
                                let ma = mv * dpx[a];
                                for b in 0..=(rem - a) {
                                    let mab = ma * dpy[b];
                                    for c in 0..=(rem - a - b) {
                                        moments[hermite_idx(t + a, u + b, v + c)] += mab * dpz[c];
                                    }
                                }
                            }
                        }
                    }
                }

                let mut rho_pow = [1.0f64; L_MP + 2];
                for m in 1..=(L_MP + 1) {
                    rho_pow[m] = rho_pow[m - 1] * rho_s;
                }
                c_shift += src.moments[0].abs() * rho_pow[L_MP + 1];
                for k in 1..=l_cap {
                    let (lo, hi) = ord_range(k);
                    let sum_abs: f64 = src.moments[lo..hi].iter().map(|v| v.abs()).sum();
                    if sum_abs > 0.0 {
                        let fac_ratio = FACTORIAL[L_MP + 1] / FACTORIAL[L_MP + 1 - k];
                        c_shift += sum_abs * fac_ratio * rho_pow[L_MP + 1 - k];
                    }
                }
            }

            if let Some(buf) = &src.hi_moments {
                for (k, &fac) in FACTORIAL
                    .iter()
                    .enumerate()
                    .take(src.l_max + 1)
                    .skip(L_MP + 1)
                {
                    let (lo, hi) = ord_range(k);
                    let sum_abs: f64 = buf[lo..hi].iter().map(|v| v.abs()).sum();
                    if sum_abs > 0.0 {
                        c_high += fac * sum_abs;
                    }
                }
            }
        }

        nodes.push(MultipoleNode {
            center,
            nuc_charge: 0.0,
            gamma_min,
            rho,
            c_shift,
            c_high,
            max_ord: compute_max_ord(&moments),
            moments,
            tier_ranges: [(0, 0); NUM_ESP_TIERS],
        });
    }

    // 4. Dedicated always-near direct-diffuse bucket (gamma < 0.15).
    if !direct_diffuse.is_empty() {
        let node_id = u32::try_from(nodes.len()).expect("ESP multipole node count exceeds u32::MAX");
        let mut mean_p = [0.0f64; 3];
        for &pair_idx in &direct_diffuse {
            pair_node[pair_idx] = node_id;
            for a in 0..3 {
                mean_p[a] += pairs[pair_idx].p[a];
            }
        }
        let inv_n = 1.0 / (direct_diffuse.len() as f64);
        nodes.push(MultipoleNode {
            center: [mean_p[0] * inv_n, mean_p[1] * inv_n, mean_p[2] * inv_n],
            nuc_charge: 0.0,
            gamma_min: 0.0,
            rho: 0.0,
            c_shift: f64::INFINITY,
            c_high: 0.0,
            max_ord: None,
            moments: [0.0f64; MULTIPOLE_LEN],
            tier_ranges: [(0, 0); NUM_ESP_TIERS],
        });
    }

    // Reorder pairs and repack terms contiguously by (tier in 0..4, node_id in 0..nodes.len()).
    let n_nodes = nodes.len();
    let mut counts = vec![0usize; NUM_ESP_TIERS * n_nodes];
    for (idx, pr) in pairs.iter().enumerate() {
        let tier = angular_tier(pr.l_sum);
        let nid = pair_node[idx] as usize;
        counts[tier * n_nodes + nid] += 1;
    }

    let mut tier_offsets = [0usize; NUM_ESP_TIERS + 1];
    let mut write_pos = vec![0usize; NUM_ESP_TIERS * n_nodes];
    let mut cursor = 0usize;
    for tier in 0..NUM_ESP_TIERS {
        tier_offsets[tier] = cursor;
        for (nid, node) in nodes.iter_mut().enumerate() {
            let b = tier * n_nodes + nid;
            let c = counts[b];
            write_pos[b] = cursor;
            if c > 0 {
                let s = u32::try_from(cursor).expect("ESP pair count exceeds u32::MAX");
                let e = u32::try_from(cursor + c).expect("ESP pair count exceeds u32::MAX");
                node.tier_ranges[tier] = (s, e);
            }
            cursor += c;
        }
    }
    tier_offsets[NUM_ESP_TIERS] = cursor;
    debug_assert_eq!(cursor, n_pairs);

    let mut order = vec![0usize; n_pairs];
    for (idx, pr) in pairs.iter().enumerate() {
        let tier = angular_tier(pr.l_sum);
        let nid = pair_node[idx] as usize;
        let b = tier * n_nodes + nid;
        let dst = write_pos[b];
        order[dst] = idx;
        write_pos[b] = dst + 1;
    }

    let mut new_pairs = Vec::with_capacity(n_pairs);
    let mut new_term_index = Vec::with_capacity(term_index.len());
    let mut new_term_weight = Vec::with_capacity(term_weight.len());
    for orig_idx in order {
        let pr = &pairs[orig_idx];
        let old_s = pr.term_start as usize;
        let old_e = old_s + pr.term_count as usize;
        let new_s = u32::try_from(new_term_index.len())
            .expect("ESP Hermite term count exceeds u32::MAX");
        new_term_index.extend_from_slice(&term_index[old_s..old_e]);
        new_term_weight.extend_from_slice(&term_weight[old_s..old_e]);
        new_pairs.push(HermitePair {
            p: pr.p,
            gamma: pr.gamma,
            l_sum: pr.l_sum,
            term_start: new_s,
            term_count: pr.term_count,
            atom_idx: pr.atom_idx,
        });
    }

    let n_active_approx = nodes
        .iter()
        .filter(|n| n.c_shift.is_finite() && (n.c_shift + n.c_high) > 0.0)
        .count()
        .max(1);

    (
        EspMultipoleHierarchy {
            nodes,
            tier_offsets,
            n_active_approx,
        },
        new_pairs,
        new_term_index,
        new_term_weight,
    )
}

/// Evaluate the asymptotic multipole potential of `node` at Bohr point `c` using the
/// unit-vector recurrence with exact `(-1)^n (2n-1)!!` seeds.
pub(crate) fn eval_multipole_node_at(node: &MultipoleNode, c: [f64; 3]) -> f64 {
    let Some(max_ord_u8) = node.max_ord else {
        return 0.0;
    };
    let dx = node.center[0] - c[0];
    let dy = node.center[1] - c[1];
    let dz = node.center[2] - c[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    if r2 <= 1e-12 {
        return 0.0;
    }
    let inv_r = 1.0 / r2.sqrt();
    let max_ord = (max_ord_u8 as usize).min(L_MP);
    if max_ord == 0 {
        return node.moments[0] * inv_r;
    }

    let ux = dx * inv_r;
    let uy = dy * inv_r;
    let uz = dz * inv_r;

    if max_ord <= 2 {
        let inv_r2 = inv_r * inv_r;
        let s0 = node.moments[0];
        let s1 = -(node.moments[1] * ux + node.moments[2] * uy + node.moments[3] * uz);
        if max_ord == 1 {
            return s0 * inv_r + s1 * inv_r2;
        }
        let s2 = node.moments[4] * (3.0 * ux * ux - 1.0)
            + node.moments[5] * (3.0 * ux * uy)
            + node.moments[6] * (3.0 * ux * uz)
            + node.moments[7] * (3.0 * uy * uy - 1.0)
            + node.moments[8] * (3.0 * uy * uz)
            + node.moments[9] * (3.0 * uz * uz - 1.0);
        return s0 * inv_r + s1 * inv_r2 + s2 * (inv_r2 * inv_r);
    }

    const SEEDS: [f64; L_MP + 1] = [1.0, -1.0, 3.0, -15.0, 105.0, -945.0, 10_395.0];
    let mut out = [0.0f64; MULTIPOLE_LEN];
    let mut tmp = [0.0f64; MULTIPOLE_LEN];
    let mut prev_is_out = true;
    out[0] = SEEDS[max_ord];

    for n in (0..max_ord).rev() {
        let ord_lim = max_ord - n;
        let (prev, cur): (&[f64; MULTIPOLE_LEN], &mut [f64; MULTIPOLE_LEN]) = if prev_is_out {
            (&out, &mut tmp)
        } else {
            (&tmp, &mut out)
        };
        cur[0] = SEEDS[n];
        for ord in 1..=ord_lim {
            for t in (0..=ord).rev() {
                for u in (0..=(ord - t)).rev() {
                    let v = ord - t - u;
                    let val = if t > 0 {
                        let mut s = ux * prev[hermite_idx(t - 1, u, v)];
                        if t > 1 {
                            s += (t - 1) as f64 * prev[hermite_idx(t - 2, u, v)];
                        }
                        s
                    } else if u > 0 {
                        let mut s = uy * prev[hermite_idx(0, u - 1, v)];
                        if u > 1 {
                            s += (u - 1) as f64 * prev[hermite_idx(0, u - 2, v)];
                        }
                        s
                    } else {
                        let mut s = uz * prev[hermite_idx(0, 0, v - 1)];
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

    let t_buf = if prev_is_out { &out } else { &tmp };
    let mut acc = 0.0f64;
    let mut inv_r_pow = inv_r;
    for ord in 0..=max_ord {
        let (lo, hi) = ord_range(ord);
        let mut ord_sum = 0.0f64;
        for idx in lo..hi {
            let m = node.moments[idx];
            if m != 0.0 {
                ord_sum += m * t_buf[idx];
            }
        }
        acc += ord_sum * inv_r_pow;
        inv_r_pow *= inv_r;
    }
    acc
}

#[inline]
fn expand_bits_10(mut v: u32) -> u32 {
    v &= 0x3FF;
    v = (v | (v << 16)) & 0x0300_00FF;
    v = (v | (v << 8)) & 0x0300_F00F;
    v = (v | (v << 4)) & 0x030C_30C3;
    v = (v | (v << 2)) & 0x0924_9249;
    v
}

/// Sort `points_bohr` by 30-bit Z-order (10 bits/axis) and return `(sorted_points, orig_indices)`.
pub(crate) fn morton_sort_points(points_bohr: &[[f64; 3]]) -> (Vec<[f64; 3]>, Vec<usize>) {
    let n = points_bohr.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![points_bohr[0]], vec![0]);
    }

    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for p in points_bohr {
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            for a in 0..3 {
                mn[a] = mn[a].min(p[a]);
                mx[a] = mx[a].max(p[a]);
            }
        }
    }
    if !mn[0].is_finite() {
        return (points_bohr.to_vec(), (0..n).collect());
    }
    let span = [
        (mx[0] - mn[0]).max(1e-9),
        (mx[1] - mn[1]).max(1e-9),
        (mx[2] - mn[2]).max(1e-9),
    ];

    let mut keyed: Vec<(u32, usize)> = Vec::with_capacity(n);
    for (idx, p) in points_bohr.iter().enumerate() {
        let code = if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            let qx = (((p[0] - mn[0]) / span[0]).clamp(0.0, 1.0) * 1023.0).round() as u32;
            let qy = (((p[1] - mn[1]) / span[1]).clamp(0.0, 1.0) * 1023.0).round() as u32;
            let qz = (((p[2] - mn[2]) / span[2]).clamp(0.0, 1.0) * 1023.0).round() as u32;
            (expand_bits_10(qx) << 2) | (expand_bits_10(qy) << 1) | expand_bits_10(qz)
        } else {
            u32::MAX
        };
        keyed.push((code, idx));
    }
    keyed.sort_unstable_by_key(|&(code, idx)| (code, idx));

    let mut sorted = Vec::with_capacity(n);
    let mut orig_indices = Vec::with_capacity(n);
    for (_, orig_idx) in keyed {
        sorted.push(points_bohr[orig_idx]);
        orig_indices.push(orig_idx);
    }
    (sorted, orig_indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::Atom;
    use crate::chem::basis::{
        Orbital, OrbitalOccupationKind, Shell, ShellConvention, Spin, Wavefunction,
    };
    use crate::chem::esp::EspEvaluator;
    use crate::chem::orbital_eval::{EvalControl, GridSpec, voxel_bohr};
    use crate::chem::probes::ProbeKind;
    use crate::chem::screening::screening_budget;

    fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    fn next_lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn random_unit(state: &mut u64) -> [f64; 3] {
        let z = 2.0 * next_lcg(state) - 1.0;
        let phi = 2.0 * std::f64::consts::PI * next_lcg(state);
        let r = (1.0 - z * z).max(0.0).sqrt();
        [r * phi.cos(), r * phi.sin(), z]
    }

    fn make_cluster_wf() -> Wavefunction {
        // Two closely spaced centers inside one 1.5-bohr cell plus a third center
        // spanning s, p, d, f, h, i shells (l_sum = 0..=12) across core/tight/outer bands.
        let c0 = [-0.25, -0.15, 0.10];
        let c1 = [0.22, 0.18, -0.12];
        let c2 = [3.40, -1.20, 0.80];
        let shells = vec![
            Shell::new(c0, 0, true, ShellConvention::Fchk, vec![12.0, 2.5, 0.45], &[0.4, 0.4, 0.4], true, true),
            Shell::new(c0, 3, true, ShellConvention::Fchk, vec![3.0, 0.6], &[0.55, 0.55], true, true),
            Shell::new(c0, 6, true, ShellConvention::Fchk, vec![6.5], &[1.0], true, true),
            Shell::new(c1, 1, true, ShellConvention::Fchk, vec![9.0, 2.2, 0.50], &[0.45, 0.45, 0.4], true, true),
            Shell::new(c1, 5, true, ShellConvention::Fchk, vec![5.8], &[1.0], true, true),
            Shell::new(c2, 2, true, ShellConvention::Fchk, vec![10.0, 0.55], &[0.5, 0.5], true, true),
            Shell::new(c2, 6, true, ShellConvention::Fchk, vec![7.2], &[1.0], true, true),
        ];
        let nbf: usize = shells.iter().map(Shell::nbf).sum();
        let mut c_mo0 = vec![0.0; nbf];
        let mut c_mo1 = vec![0.0; nbf];
        for i in 0..nbf {
            c_mo0[i] = ((i as f64 * 0.71 + 0.3).sin()) * 0.28;
            c_mo1[i] = ((i as f64 * 1.29 - 0.4).cos()) * 0.22;
        }
        Wavefunction {
            atoms: vec![
                Atom { s: "C".into(), p: [0.0; 3] },
                Atom { s: "N".into(), p: [0.0; 3] },
                Atom { s: "O".into(), p: [0.0; 3] },
            ],
            coords_bohr: vec![c0, c1, c2],
            nuclear_charges: vec![6.0, 7.0, 8.0],
            shells,
            nbf,
            n_alpha: 2,
            n_beta: 2,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: vec![
                Orbital {
                    index_1based: 1,
                    energy_eh: -0.9,
                    occ: 2.0,
                    spin: Spin::Alpha,
                    sym: String::new(),
                    coefs: c_mo0,
                },
                Orbital {
                    index_1based: 2,
                    energy_eh: -0.4,
                    occ: 2.0,
                    spin: Spin::Alpha,
                    sym: String::new(),
                    coefs: c_mo1,
                },
            ],
            densities: Vec::new(),
        }
    }

    fn eval_node_exact_pairs_and_nuc(eval: &EspEvaluator, node: &MultipoleNode, pt: [f64; 3]) -> f64 {
        let mut v = 0.0;
        if node.nuc_charge != 0.0 {
            let r = dist(pt, node.center);
            if r > 1e-6 {
                v += node.nuc_charge / r;
            }
        }
        for &(s, e) in &node.tier_ranges {
            for k in s as usize..e as usize {
                v -= eval.eval_pair_at(k, pt);
            }
        }
        v
    }

    #[test]
    fn multipole_lagrange_bound_dominates_actual_error_across_s_to_i_clusters() {
        let wf = make_cluster_wf();
        let dm = wf.total_density_lower_tri().unwrap();
        let base_eval = EspEvaluator::new(&wf, &dm);
        let (h, pairs, term_index, term_weight) = build_multipole_hierarchy_with_thresholds(
            &base_eval.nuc_coords,
            &base_eval.nuc_charges,
            base_eval.pairs,
            &base_eval.term_index,
            &base_eval.term_weight,
            1,
            1,
        );
        let n_lo = h.tier_offsets[3];
        let eval = EspEvaluator {
            nuc_coords: base_eval.nuc_coords,
            nuc_charges: base_eval.nuc_charges,
            pairs,
            n_lo,
            term_index,
            term_weight,
            tier_offsets: h.tier_offsets,
            multipole: h,
        };
        let h = &eval.multipole;

        assert!(
            h.nodes.iter().any(|n| n.rho > 0.0 && n.c_shift > 0.0),
            "expected at least one shifted two-center bond cell node"
        );
        assert!(
            h.nodes.iter().any(|n| n.rho == 0.0 && n.c_shift == 0.0),
            "expected at least one concentric one-center node"
        );
        assert!(
            h.nodes.iter().any(|n| n.c_high > 0.0),
            "expected high-order (l_sum >= 7) terms in cluster"
        );
        assert_eq!(eval.n_lo, h.tier_offsets[3]);

        // Verify sparse two-center cells (< 8 pairs and < 64 terms) fold into direct always-near
        // under default build_multipole_hierarchy, while (1, 1) promotes them.
        let ca = [0.0, 0.0, 0.0];
        let cb = [0.6, 0.0, 0.0];
        let sparse_wf = Wavefunction {
            atoms: vec![
                Atom { s: "C".into(), p: [0.0; 3] },
                Atom { s: "C".into(), p: [0.0; 3] },
            ],
            coords_bohr: vec![ca, cb],
            nuclear_charges: vec![6.0, 6.0],
            shells: vec![
                Shell::new(ca, 0, true, ShellConvention::Fchk, vec![10.0], &[1.0], true, true),
                Shell::new(cb, 0, true, ShellConvention::Fchk, vec![10.0], &[1.0], true, true),
            ],
            nbf: 2,
            n_alpha: 0,
            n_beta: 0,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: Vec::new(),
        };
        let sparse_dm = [1.0, 0.5, 1.0];
        let sparse_default = EspEvaluator::new(&sparse_wf, &sparse_dm);
        assert!(
            !sparse_default
                .multipole
                .nodes
                .iter()
                .any(|n| n.nuc_charge == 0.0 && n.c_shift.is_finite()),
            "sparse 1-pair two-center cell must fold into always-near node by default"
        );
        let always_near = sparse_default
            .multipole
            .nodes
            .iter()
            .find(|n| n.c_shift.is_infinite())
            .expect("sparse two-center pair must fold into direct always-near node");
        assert!(
            always_near.tier_ranges.iter().map(|&(s, e)| e - s).sum::<u32>() == 1,
            "expected the 1 sparse two-center pair inside the always-near bucket"
        );
        let (sparse_promoted, ..) = build_multipole_hierarchy_with_thresholds(
            &sparse_default.nuc_coords,
            &sparse_default.nuc_charges,
            sparse_default.pairs,
            &sparse_default.term_index,
            &sparse_default.term_weight,
            1,
            1,
        );
        assert!(
            sparse_promoted
                .nodes
                .iter()
                .any(|n| n.nuc_charge == 0.0 && n.c_shift.is_finite()),
            "threshold (1, 1) must promote sparse two-center cell"
        );

        // Verify NaN gamma_min / non-zero rho hardening guards in r_far.
        let mut nan_node = MultipoleNode {
            center: [0.0; 3],
            nuc_charge: 0.0,
            gamma_min: f64::NAN,
            rho: 0.0,
            c_shift: 0.0,
            c_high: 0.0,
            max_ord: Some(0),
            moments: [0.0; MULTIPOLE_LEN],
            tier_ranges: [(0, 0); NUM_ESP_TIERS],
        };
        assert_eq!(
            nan_node.r_far(ScreeningAccuracy::Standard, 1, false),
            f32::INFINITY
        );
        assert_eq!(
            nan_node.r_far(ScreeningAccuracy::Exact, 1, false),
            f32::INFINITY
        );
        nan_node.gamma_min = 10.0;
        nan_node.rho = 0.25;
        assert_eq!(
            nan_node.r_far(ScreeningAccuracy::Exact, 1, false),
            f32::INFINITY
        );
        assert!(gamma_band(f64::NAN).is_none());

        // Verify closed-form scalar max_ord == 1 and max_ord == 2 fast paths match full recurrence.
        let mut m1 = [0.0; MULTIPOLE_LEN];
        m1[0] = 1.25;
        m1[1] = -0.7;
        m1[2] = 0.4;
        m1[3] = 0.9;
        let n1 = MultipoleNode {
            center: [0.2, -0.3, 0.1],
            nuc_charge: 0.0,
            gamma_min: 10.0,
            rho: 0.0,
            c_shift: 0.0,
            c_high: 0.0,
            max_ord: Some(1),
            moments: m1,
            tier_ranges: [(0, 0); NUM_ESP_TIERS],
        };
        let mut m2 = m1;
        m2[4] = 0.3;
        m2[5] = -0.25;
        m2[6] = 0.15;
        m2[7] = -0.45;
        m2[8] = 0.55;
        m2[9] = 0.2;
        let n2 = MultipoleNode {
            max_ord: Some(2),
            moments: m2,
            ..MultipoleNode {
                center: n1.center,
                nuc_charge: 0.0,
                gamma_min: 10.0,
                rho: 0.0,
                c_shift: 0.0,
                c_high: 0.0,
                max_ord: Some(2),
                moments: m2,
                tier_ranges: [(0, 0); NUM_ESP_TIERS],
            }
        };
        let n1_ref_pt = [5.1, -3.4, 2.7];
        let dx = n1.center[0] - n1_ref_pt[0];
        let dy = n1.center[1] - n1_ref_pt[1];
        let dz = n1.center[2] - n1_ref_pt[2];
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        let (ux, uy, uz) = (dx / r, dy / r, dz / r);
        let ref1 = m1[0] / r - (m1[1] * ux + m1[2] * uy + m1[3] * uz) / (r * r);
        let ref2 = ref1
            + (m2[4] * (3.0 * ux * ux - 1.0)
                + m2[5] * (3.0 * ux * uy)
                + m2[6] * (3.0 * ux * uz)
                + m2[7] * (3.0 * uy * uy - 1.0)
                + m2[8] * (3.0 * uy * uz)
                + m2[9] * (3.0 * uz * uz - 1.0))
                / (r * r * r);
        assert!((eval_multipole_node_at(&n1, n1_ref_pt) - ref1).abs() < 1e-15);
        assert!((eval_multipole_node_at(&n2, n1_ref_pt) - ref2).abs() < 1e-15);

        // Verify direct asymptotic tensor match to 1e-13 on single concentric node far away.
        let conc_node = h
            .nodes
            .iter()
            .find(|n| n.rho == 0.0 && n.c_shift == 0.0 && n.c_high == 0.0 && n.max_ord.is_some())
            .expect("expected low-l concentric node");
        let far_pt = [
            conc_node.center[0] + 18.0,
            conc_node.center[1] - 12.0,
            conc_node.center[2] + 9.0,
        ];
        let v_mp_far = eval_multipole_node_at(conc_node, far_pt);
        let v_ex_far = eval_node_exact_pairs_and_nuc(&eval, conc_node, far_pt);
        assert!(
            (v_mp_far - v_ex_far).abs() <= 1e-12,
            "concentric multipole vs exact mismatch: got {v_mp_far:.15e}, ex {v_ex_far:.15e}, diff {:.3e}",
            (v_mp_far - v_ex_far).abs()
        );

        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        for acc in [
            ScreeningAccuracy::Standard,
            ScreeningAccuracy::Fast,
            ScreeningAccuracy::Exact,
        ] {
            let budget = screening_budget(acc, ProbeKind::Esp);
            let mut sum_err = 0.0;
            for node in &h.nodes {
                let r_far = node.r_far(acc, h.n_active_approx, false) as f64;
                if !r_far.is_finite() {
                    continue;
                }
                let c_rem = node.c_shift + node.c_high;
                let mut worst_node_err = 0.0_f64;
                for sample in 0..24 {
                    let dir = random_unit(&mut rng);
                    let mult = if sample < 12 {
                        1.0 + 1e-6
                    } else {
                        1.0 + 2.5 * next_lcg(&mut rng)
                    };
                    let r = r_far * mult;
                    let pt = [
                        node.center[0] + r * dir[0],
                        node.center[1] + r * dir[1],
                        node.center[2] + r * dir[2],
                    ];
                    let v_mp = eval_multipole_node_at(node, pt);
                    let v_ex = eval_node_exact_pairs_and_nuc(&eval, node, pt);
                    let err = (v_mp - v_ex).abs();
                    worst_node_err = worst_node_err.max(err);
                    if acc != ScreeningAccuracy::Exact && c_rem > 0.0 {
                        let r_eff = r - node.rho;
                        let certified = c_rem / r_eff.powi(8);
                        assert!(
                            err <= certified + 1e-13,
                            "acc={acc:?}: actual err {err:.3e} > certified bound {certified:.3e} (r={r}, r_far={r_far}, rho={}, c_shift={}, c_high={})",
                            node.rho,
                            node.c_shift,
                            node.c_high
                        );
                    }
                }
                sum_err += worst_node_err;
            }
            if acc == ScreeningAccuracy::Exact {
                assert!(
                    sum_err <= 1e-11,
                    "Exact mode sum_nodes |err_node| = {sum_err:.3e} > 1e-11"
                );
            } else {
                assert!(
                    sum_err <= budget + 1e-12,
                    "acc={acc:?}: sum_nodes |err_node| = {sum_err:.3e} > budget {budget:.3e}"
                );
            }
        }
    }

    #[test]
    fn multipole_handles_ecp_ghost_and_bare_proton_charges() {
        // Review Focus #1:
        // ECP heavy center (Z_eff = 18.0, Q_elec ~ 18.4), ghost center (Z = 0.0, Q_elec ~ 1.2),
        // negative point charge (Z = -0.5, 0 shells), and bare proton (Z = +1.0, 0 shells).
        let c_ecp = [0.0, 0.0, 0.0];
        let c_ghost = [2.2, 0.3, -0.2];
        let c_neg = [-2.5, 0.8, 0.4];
        let c_proton = [1.4, -1.8, 0.9];

        let shells = vec![
            Shell::new(c_ecp, 0, true, ShellConvention::Fchk, vec![9.5], &[1.0], true, true),
            Shell::new(c_ecp, 1, true, ShellConvention::Fchk, vec![2.4], &[1.0], true, true),
            Shell::new(c_ecp, 0, true, ShellConvention::Fchk, vec![0.45], &[1.0], true, true),
            Shell::new(c_ghost, 0, true, ShellConvention::Fchk, vec![0.6], &[1.0], true, true),
        ];
        // nbf = 1 (s core) + 3 (p tight) + 1 (s outer) + 1 (s ghost) = 6
        let nbf = 6usize;
        let mut dm = vec![0.0f64; nbf * (nbf + 1) / 2];
        // Diagonal occupations on orthonormalized-like single-exponent blocks sum to Q_elec:
        // ECP center: 10.0 (core) + 6.0 (p tight) + 2.4 (outer) = 18.4; Ghost: 1.2.
        let set_d = |m: &mut [f64], i: usize, v: f64| m[i * (i + 1) / 2 + i] = v;
        set_d(&mut dm, 0, 10.0);
        set_d(&mut dm, 1, 2.0);
        set_d(&mut dm, 2, 2.0);
        set_d(&mut dm, 3, 2.0);
        set_d(&mut dm, 4, 2.4);
        set_d(&mut dm, 5, 1.2);
        // Add a small two-center overlap term between ECP outer s (4) and ghost s (5).
        dm[5 * 6 / 2 + 4] = 0.15;

        let wf = Wavefunction {
            atoms: vec![
                Atom { s: "Fe".into(), p: [0.0; 3] },
                Atom { s: "X".into(), p: [0.0; 3] },
                Atom { s: "Q".into(), p: [0.0; 3] },
                Atom { s: "H".into(), p: [0.0; 3] },
            ],
            coords_bohr: vec![c_ecp, c_ghost, c_neg, c_proton],
            nuclear_charges: vec![18.0, 0.0, -0.5, 1.0],
            shells,
            nbf,
            n_alpha: 0,
            n_beta: 0,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: Vec::new(),
        };
        let eval = EspEvaluator::new(&wf, &dm);

        // 1. Total nuclear charge conserved across all nodes within 1e-12.
        let sum_nuc: f64 = eval.multipole.nodes.iter().map(|n| n.nuc_charge).sum();
        let expected_nuc: f64 = wf.nuclear_charges.iter().sum();
        assert!(
            (sum_nuc - expected_nuc).abs() < 1e-12,
            "nuclear charge sum {sum_nuc} != {expected_nuc}"
        );

        // 2. Bare proton node has r_far >= 1e-4 and finite values matching eval_point_exact at d=0, 5e-7.
        let proton_node = eval
            .multipole
            .nodes
            .iter()
            .find(|n| dist(n.center, c_proton) < 1e-9 && n.nuc_charge > 0.0)
            .expect("expected pure-nuclear bare proton node");
        assert!(
            proton_node.r_far(ScreeningAccuracy::Standard, eval.multipole.n_active_approx, false)
                >= 1e-4
        );
        assert!(
            proton_node.r_far(ScreeningAccuracy::Exact, eval.multipole.n_active_approx, false)
                >= 1e-4
        );

        let pts = vec![
            c_proton,
            [c_proton[0] + 5e-7, c_proton[1], c_proton[2]],
            [c_proton[0] + 0.05, c_proton[1], c_proton[2]],
            [c_neg[0] + 5e-7, c_neg[1], c_neg[2]],
            [c_neg[0] + 2.0, c_neg[1] - 1.0, c_neg[2] + 0.5],
            [c_ghost[0] + 1.5, c_ghost[1] + 2.0, c_ghost[2]],
            [c_ecp[0] + 5.0, c_ecp[1] + 3.0, c_ecp[2] - 2.0],
            [10.0, -8.0, 6.0],
        ];

        for (acc, tol) in [
            (ScreeningAccuracy::Standard, 2e-5_f64),
            (ScreeningAccuracy::Fast, 1e-4_f64),
        ] {
            let ctrl = EvalControl {
                screening: acc,
                threads: 2,
                ..EvalControl::default()
            };
            let got = eval
                .eval_points(&pts, Some(&ctrl))
                .expect("screened point eval should finish");
            for (i, (&g, &pt)) in got.iter().zip(&pts).enumerate() {
                let ex = eval.eval_point_exact(pt);
                assert!(g.is_finite() && ex.is_finite(), "non-finite ESP at pt[{i}]");
                assert!(
                    (g as f64 - ex).abs() <= tol + 1e-5 * ex.abs(),
                    "acc={acc:?} pt[{i}] mismatch: got={g}, exact={ex}, diff={:.3e}",
                    (g as f64 - ex).abs()
                );
            }

            let spec = GridSpec {
                origin: [-3.5, -2.5, -1.5],
                axes: [[1.1, 0.05, 0.0], [0.0, 1.0, 0.08], [0.03, 0.0, 0.9]],
                dims: [6, 5, 5],
            };
            let grid = eval
                .eval_on_grid(spec, "ecp-test".into(), Some(&ctrl))
                .expect("screened grid eval should finish");
            for i in 0..spec.dims[0] {
                for j in 0..spec.dims[1] {
                    for k in 0..spec.dims[2] {
                        let idx = (i * spec.dims[1] + j) * spec.dims[2] + k;
                        let pt = voxel_bohr(&spec, i, j, k);
                        let ex = eval.eval_point_exact(pt);
                        let g = grid.data[idx];
                        assert!(g.is_finite() && ex.is_finite());
                        assert!(
                            (g as f64 - ex).abs() <= tol + 1e-5 * ex.abs(),
                            "acc={acc:?} grid({i},{j},{k}) mismatch: got={g}, exact={ex}, diff={:.3e}",
                            (g as f64 - ex).abs()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn morton_sort_points_groups_neighbors_and_handles_planar_or_single_point() {
        let cases: Vec<Vec<[f64; 3]>> = vec![
            vec![],
            vec![[3.5, -2.0, 7.25]],
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.75, 0.0, 0.0]],
            vec![
                [-2.0, -2.0, 5.0],
                [2.0, 2.0, 5.0],
                [-1.9, -1.9, 5.0],
                [1.9, 1.9, 5.0],
                [-2.0, 2.0, 5.0],
                [2.0, -2.0, 5.0],
            ],
            vec![
                [0.0, 0.0, 0.0],
                [10.0, 10.0, 10.0],
                [0.1, 0.1, 0.05],
                [9.9, 9.95, 9.9],
                [0.05, 0.2, 0.1],
                [10.0, 9.8, 9.85],
            ],
        ];
        for (case_idx, pts) in cases.iter().enumerate() {
            let (sorted, orig) = morton_sort_points(pts);
            assert_eq!(sorted.len(), pts.len(), "case {case_idx}");
            assert_eq!(orig.len(), pts.len(), "case {case_idx}");
            let mut seen = vec![false; pts.len()];
            for (s_idx, &o_idx) in orig.iter().enumerate() {
                assert!(!seen[o_idx], "duplicate orig idx {o_idx} in case {case_idx}");
                seen[o_idx] = true;
                assert_eq!(sorted[s_idx], pts[o_idx], "mismatch in case {case_idx}");
            }
            assert!(seen.into_iter().all(|v| v));
        }

        // Verify spatial locality: two clusters far apart should stay cleanly grouped.
        let mut pts = Vec::new();
        for i in 0..32 {
            let f = (i as f64) * 0.01;
            pts.push([f, f * 0.5, 0.0]);
            pts.push([50.0 + f, 50.0 + f * 0.5, 50.0]);
        }
        let (sorted, _) = morton_sort_points(&pts);
        let first_half_max_x = sorted[..32].iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        let second_half_min_x = sorted[32..].iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
        assert!(first_half_max_x < 1.0 && second_half_min_x > 49.0);
    }
}
