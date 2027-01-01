//! Two-tier error-bounded far-field multipole hierarchy (`L_mp = 6`), band-split `f64`
//! concentric nuclear pre-cancellation, and 30-bit Morton brick sorting for ESP evaluation.

use crate::chem::esp::{
    FACTORIAL, HermitePair, MAX_HERMITE_LEN, MAX_L_SUM, NUM_ESP_TIERS, angular_tier, hermite_idx,
    hermite_ord_u16,
};
use crate::chem::probes::ProbeKind;
use crate::chem::screening::{ScreeningAccuracy, f64_to_f32_up, screening_budget};
use std::collections::BTreeMap;
use std::f64::consts::PI;

pub(crate) const L_MP: usize = 6;
pub(crate) const MULTIPOLE_LEN: usize = 84;
pub(crate) const T_CUT: f64 = 42.0;
pub(crate) const T_CUT_EXACT: f64 = 45.0;
pub(crate) const T_MIN_PENETRATION: f64 = 14.0;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const ENVELOPE_SAFETY: f64 = 4.0;
pub(crate) const ENVELOPE_C: [f64; MAX_L_SUM + 1] = [
    3.2,
    3.4,
    6.9,
    21.0,
    81.0,
    390.0,
    2_300.0,
    16_000.0,
    120_000.0,
    990_000.0,
    9_300_000.0,
    95_000_000.0,
    1_100_000_000.0,
];
pub(crate) const BAND_RATIO: f64 = 3.0;
pub(crate) const GAMMA_BAND_BASE: f64 = 0.15;
pub(crate) const GAMMA_ALWAYS_NEAR: f64 = 0.005;
pub(crate) const DIFFUSE_CELL_SIDE_BOHR: f64 = 3.0;
pub(crate) const NUM_GAMMA_BANDS: usize = 16;
const DIFFUSE_BAND: u8 = NUM_GAMMA_BANDS as u8;
pub(crate) const CELL_SIDE_BOHR: f64 = 1.5;
pub(crate) const MIN_TWOCENTER_MP_PAIRS: usize = 8;
pub(crate) const MIN_TWOCENTER_MP_TERMS: usize = 64;
pub(crate) const MAX_BRICK_DIAG_BOHR: f64 = 2.5;
pub(crate) const MAX_BRICK_PADDING_FRACTION: f64 = 0.25;

/// Dimensionless certified upper bound on Gaussian-vs-point-multipole penetration error at
/// `t = gamma * r^2 >= T_MIN_PENETRATION` in `1 / r^{ord + 1}` moment units.
#[inline]
pub(crate) fn penetration_envelope(t: f64, ord: usize) -> f64 {
    debug_assert!(ord <= MAX_L_SUM);
    let two_t = 2.0 * t;
    ENVELOPE_C[ord] * (-t).exp() * (two_t.powi(ord as i32) / two_t.sqrt()) / FACTORIAL[ord]
}

#[inline]
pub(crate) fn node_penetration_error_at_t(
    ord_weight: &[f64; MAX_L_SUM + 1],
    gamma_min: f64,
    t: f64,
) -> f64 {
    let inv_r = (gamma_min / t).sqrt();
    let mut inv_r_pow = inv_r;
    let mut sum = 0.0f64;
    for (ord, &w) in ord_weight.iter().enumerate() {
        if w > 0.0 {
            sum += w * penetration_envelope(t, ord) * inv_r_pow;
        }
        inv_r_pow *= inv_r;
    }
    sum
}

/// Exact 1D positive-recurrence incomplete-gamma penetration bound valid for all
/// `t >= max(max_active_ord - 0.5, 1.5)` (monotonically decreasing in both `gamma >= gamma_min`
/// and `r_pair >= r`).
pub(crate) fn node_coarse_penetration_error_at_t(
    ord_weight: &[f64; MAX_L_SUM + 1],
    l_max: usize,
    gamma_min: f64,
    t: f64,
) -> f64 {
    let l = l_max.min(MAX_L_SUM);
    let mut h = [0.0f64; MAX_L_SUM + 1];
    h[0] = 1.0;
    for m in 1..=l {
        h[m] = 1.0 + ((m as f64 - 0.5) / t) * h[m - 1];
    }
    let exp_neg_t = (-t).exp();
    let mut seeds = [0.0f64; MAX_L_SUM + 1];
    let mut pow2 = 1.0f64;
    for n in 0..=l {
        seeds[n] = pow2 * (exp_neg_t / (2.0 * t)) * h[n];
        pow2 *= 2.0;
    }
    let r1 = t.sqrt();
    let mut b = [0.0f64; MAX_L_SUM + 1];
    b[0] = seeds[l];
    for n in (0..l).rev() {
        let max_ord = l - n;
        for ord in (1..=max_ord).rev() {
            let mut v = r1 * b[ord - 1];
            if ord > 1 {
                v += ((ord - 1) as f64) * b[ord - 2];
            }
            b[ord] = v;
        }
        b[0] = seeds[n];
    }
    let inv_f0_1 = 2.0 / PI.sqrt();
    let inv_r = (gamma_min / t).sqrt();
    let mut r1_pow = r1;
    let mut inv_r_pow = inv_r;
    let mut sum = 0.0f64;
    for ord in 0..=l {
        let w = ord_weight[ord];
        if w > 0.0 {
            let e_ord = b[ord] * r1_pow * inv_f0_1;
            sum += w * e_ord * inv_r_pow;
        }
        r1_pow *= r1;
        inv_r_pow *= inv_r;
    }
    sum
}

#[cfg(test)]
const LEGACY_BAND_CORE_MIN: f64 = 8.0;
#[cfg(test)]
const LEGACY_BAND_TIGHT_MIN: f64 = 1.5;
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
    pub(crate) ord_weight: [f64; MAX_L_SUM + 1],
    pub(crate) tier_ranges: [(u32, u32); NUM_ESP_TIERS],
}

impl MultipoleNode {
    #[cfg(test)]
    pub(crate) fn r_far_legacy(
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
        if acc == ScreeningAccuracy::Exact {
            let r_min_nuc = if self.nuc_charge != 0.0 {
                R_MIN_NUC_BOHR
            } else {
                0.0
            };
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
        let eps_mp = screening_budget(acc, ProbeKind::Esp);
        let sigma = eps_mp / (n_active.max(1) as f64);
        self.r_far_with_sigma(sigma)
    }

    /// Certified far-field substitution cutoff radius (in Bohr) for per-node tolerance `sigma > 0`,
    /// rounded upward to `f32`.
    pub(crate) fn r_far_with_sigma(&self, sigma: f64) -> f32 {
        if self.c_shift.is_infinite()
            || self.gamma_min.is_nan()
            || self.gamma_min <= 0.0
            || sigma <= 0.0
        {
            return f32::INFINITY;
        }
        let r_min_nuc = if self.nuc_charge != 0.0 {
            R_MIN_NUC_BOHR
        } else {
            0.0
        };
        let c_rem = self.c_shift + self.c_high;
        let r_pen = if self.gamma_min.is_finite() {
            let has_pen = self.ord_weight.iter().any(|&w| w > 0.0);
            let t_node = if !has_pen {
                // Legacy/synthetic node with zero ord_weight falls back to T_CUT if pairs exist, else 0.
                let has_pairs = self.tier_ranges.iter().any(|&(s, e)| s < e);
                if has_pairs { T_CUT } else { T_MIN_PENETRATION }
            } else {
                let err_at = |t: f64| -> f64 {
                    let pen = node_penetration_error_at_t(&self.ord_weight, self.gamma_min, t);
                    let mp = if c_rem > 0.0 {
                        let g_over_t = self.gamma_min / t;
                        c_rem * g_over_t.powi(4)
                    } else {
                        0.0
                    };
                    pen + mp
                };
                if err_at(T_MIN_PENETRATION) <= sigma {
                    T_MIN_PENETRATION
                } else if err_at(T_CUT) > sigma {
                    T_CUT
                } else {
                    let mut lo = T_MIN_PENETRATION;
                    let mut hi = T_CUT;
                    for _ in 0..40 {
                        let mid = 0.5 * (lo + hi);
                        if err_at(mid) <= sigma {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    hi
                }
            };
            (t_node / self.gamma_min).sqrt()
        } else {
            0.0
        };
        if c_rem == 0.0 {
            return f64_to_f32_up(r_pen.max(r_min_nuc));
        }
        let high_floor = if self.c_high > 0.0 { 1.0 } else { 0.0 };
        let r_mp = (c_rem / sigma).powf(0.125);
        let r_bound = (self.rho + r_pen.max(high_floor).max(r_mp)).max(r_min_nuc);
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
pub(crate) fn gamma_band(gamma: f64) -> Option<u8> {
    if gamma.is_nan() || gamma < GAMMA_BAND_BASE {
        return None;
    }
    let step = ((gamma / GAMMA_BAND_BASE).ln() / BAND_RATIO.ln())
        .floor()
        .clamp(0.0, (NUM_GAMMA_BANDS - 1) as f64) as u8;
    Some((NUM_GAMMA_BANDS as u8 - 1) - step)
}

#[cfg(test)]
#[inline]
fn gamma_band_legacy_3(gamma: f64) -> Option<u8> {
    if gamma.is_nan() || gamma < GAMMA_BAND_BASE {
        None
    } else if gamma >= LEGACY_BAND_CORE_MIN {
        Some(0)
    } else if gamma >= LEGACY_BAND_TIGHT_MIN {
        Some(1)
    } else {
        Some(2)
    }
}

#[inline]
pub(crate) fn ord_range(ord: usize) -> (usize, usize) {
    let lo = ord * (ord + 1) * (ord + 2) / 6;
    let hi = (ord + 1) * (ord + 2) * (ord + 3) / 6;
    (lo, hi)
}

#[inline]
pub(crate) fn compute_max_ord(moments: &[f64; MULTIPOLE_LEN]) -> Option<u8> {
    for ord in (0..=L_MP).rev() {
        let (lo, hi) = ord_range(ord);
        if moments[lo..hi].iter().any(|&v| v != 0.0) {
            return Some(ord as u8);
        }
    }
    None
}

#[inline]
pub(crate) fn dist_3d(a: [f64; 3], b: [f64; 3]) -> f64 {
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
    build_multipole_hierarchy_inner(
        nuc_coords,
        nuc_charges,
        pairs,
        term_index,
        term_weight,
        min_twocenter_pairs,
        min_twocenter_terms,
        true,
        true,
    )
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn build_multipole_hierarchy_legacy_3band(
    nuc_coords: &[[f64; 3]],
    nuc_charges: &[f64],
    pairs: Vec<HermitePair>,
    term_index: &[u16],
    term_weight: &[f64],
) -> (EspMultipoleHierarchy, Vec<HermitePair>, Vec<u16>, Vec<f64>) {
    build_multipole_hierarchy_inner(
        nuc_coords,
        nuc_charges,
        pairs,
        term_index,
        term_weight,
        MIN_TWOCENTER_MP_PAIRS,
        MIN_TWOCENTER_MP_TERMS,
        false,
        true,
    )
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn build_multipole_hierarchy_no_diffuse_cells(
    nuc_coords: &[[f64; 3]],
    nuc_charges: &[f64],
    pairs: Vec<HermitePair>,
    term_index: &[u16],
    term_weight: &[f64],
) -> (EspMultipoleHierarchy, Vec<HermitePair>, Vec<u16>, Vec<f64>) {
    build_multipole_hierarchy_inner(
        nuc_coords,
        nuc_charges,
        pairs,
        term_index,
        term_weight,
        MIN_TWOCENTER_MP_PAIRS,
        MIN_TWOCENTER_MP_TERMS,
        true,
        false,
    )
}

fn push_two_center_cell_node(
    nodes: &mut Vec<MultipoleNode>,
    pair_node: &mut [u32],
    pairs: &[HermitePair],
    term_index: &[u16],
    term_weight: &[f64],
    indices: &[usize],
) {
    let node_id = u32::try_from(nodes.len()).expect("ESP multipole node count exceeds u32::MAX");
    let mut gamma_min = f64::INFINITY;
    let mut ord_weight = [0.0f64; MAX_L_SUM + 1];
    let mut src_map: BTreeMap<(i64, i64, i64), TwoCenterSrc> = BTreeMap::new();

    for &pair_idx in indices {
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
            let ord = hermite_ord_u16(hi_u16) as usize;
            ord_weight[ord] += contrib.abs();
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

    let mut sources: Vec<TwoCenterSrc> = src_map.into_values().collect();
    for src in &mut sources {
        if src.l_max >= 2 {
            crate::chem::esp_tree::detrace_multipole_moments(&mut src.moments);
        }
    }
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
        crate::chem::esp_tree::shift_moments(&src.moments, [dx, dy, dz], l_cap, &mut moments);
        c_shift += crate::chem::esp_tree::m2m_c_shift(&src.moments, l_cap, rho_s);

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

    crate::chem::esp_tree::detrace_multipole_moments(&mut moments);
    nodes.push(MultipoleNode {
        center,
        nuc_charge: 0.0,
        gamma_min,
        rho,
        c_shift,
        c_high,
        max_ord: compute_max_ord(&moments),
        moments,
        ord_weight,
        tier_ranges: [(0, 0); NUM_ESP_TIERS],
    });
}

#[allow(clippy::too_many_arguments)]
fn build_multipole_hierarchy_inner(
    nuc_coords: &[[f64; 3]],
    nuc_charges: &[f64],
    pairs: Vec<HermitePair>,
    term_index: &[u16],
    term_weight: &[f64],
    min_twocenter_pairs: usize,
    min_twocenter_terms: usize,
    geometric_bands: bool,
    enable_diffuse_cells: bool,
) -> (EspMultipoleHierarchy, Vec<HermitePair>, Vec<u16>, Vec<f64>) {
    let n_atoms = nuc_coords.len().min(nuc_charges.len());
    let n_pairs = pairs.len();

    let mut one_center_groups: BTreeMap<(u32, u8), Vec<usize>> = BTreeMap::new();
    let mut atom_bands: Vec<u32> = vec![0u32; n_atoms];
    let mut spatial_two_center: BTreeMap<(i64, i64, i64), Vec<(u8, usize)>> = BTreeMap::new();
    let mut diffuse_two_center: BTreeMap<(i64, i64, i64), Vec<usize>> = BTreeMap::new();
    let mut direct_diffuse: Vec<usize> = Vec::new();

    for (pair_idx, pr) in pairs.iter().enumerate() {
        let band_opt = if geometric_bands {
            gamma_band(pr.gamma)
        } else {
            #[cfg(test)]
            {
                gamma_band_legacy_3(pr.gamma)
            }
            #[cfg(not(test))]
            {
                gamma_band(pr.gamma)
            }
        };
        if let Some(band) = band_opt {
            if let Some(a) = pr.atom_idx
                && (a as usize) < n_atoms
            {
                atom_bands[a as usize] |= 1u32 << band;
                one_center_groups.entry((a, band)).or_default().push(pair_idx);
            } else {
                let ix = (pr.p[0] / CELL_SIDE_BOHR).floor() as i64;
                let iy = (pr.p[1] / CELL_SIDE_BOHR).floor() as i64;
                let iz = (pr.p[2] / CELL_SIDE_BOHR).floor() as i64;
                spatial_two_center
                    .entry((ix, iy, iz))
                    .or_default()
                    .push((band, pair_idx));
            }
        } else if enable_diffuse_cells && pr.gamma.is_finite() && pr.gamma >= GAMMA_ALWAYS_NEAR {
            if let Some(a) = pr.atom_idx
                && (a as usize) < n_atoms
            {
                atom_bands[a as usize] |= 1u32 << DIFFUSE_BAND;
                one_center_groups
                    .entry((a, DIFFUSE_BAND))
                    .or_default()
                    .push(pair_idx);
            } else {
                let ix = (pr.p[0] / DIFFUSE_CELL_SIDE_BOHR).floor() as i64;
                let iy = (pr.p[1] / DIFFUSE_CELL_SIDE_BOHR).floor() as i64;
                let iz = (pr.p[2] / DIFFUSE_CELL_SIDE_BOHR).floor() as i64;
                diffuse_two_center
                    .entry((ix, iy, iz))
                    .or_default()
                    .push(pair_idx);
            }
        } else {
            direct_diffuse.push(pair_idx);
        }
    }

    let mut two_center_groups: BTreeMap<(i64, i64, i64, u8), Vec<usize>> = BTreeMap::new();
    let mut coarse_fallback_cells: BTreeMap<(i64, i64, i64), Vec<usize>> = BTreeMap::new();
    for ((ix, iy, iz), entries) in spatial_two_center {
        let cell_terms: usize = entries
            .iter()
            .map(|&(_, i)| pairs[i].term_count as usize)
            .sum();
        if entries.len() < min_twocenter_pairs && cell_terms < min_twocenter_terms {
            if enable_diffuse_cells {
                for (_, pair_idx) in entries {
                    let p = pairs[pair_idx].p;
                    let cx = (p[0] / DIFFUSE_CELL_SIDE_BOHR).floor() as i64;
                    let cy = (p[1] / DIFFUSE_CELL_SIDE_BOHR).floor() as i64;
                    let cz = (p[2] / DIFFUSE_CELL_SIDE_BOHR).floor() as i64;
                    coarse_fallback_cells
                        .entry((cx, cy, cz))
                        .or_default()
                        .push(pair_idx);
                }
            } else {
                direct_diffuse.extend(entries.into_iter().map(|(_, i)| i));
            }
            continue;
        }
        for (band, pair_idx) in entries {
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
        let mut ord_weight = [0.0f64; MAX_L_SUM + 1];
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
                let ord = hermite_ord_u16(hi_u16) as usize;
                ord_weight[ord] += contrib.abs();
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

        let higher_mask = if band >= 31 {
            0u32
        } else {
            !((1u32 << (band + 1)) - 1)
        };
        let is_final_band = (atom_bands[a] & higher_mask) == 0;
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

        if l_max >= 2 {
            crate::chem::esp_tree::detrace_multipole_moments(&mut moments);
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
            ord_weight,
            tier_ranges: [(0, 0); NUM_ESP_TIERS],
        });
    }

    // 2. Pure-nuclear concentric nodes for atoms without any gamma >= 0.15 one-center pairs.
    for a in 0..n_atoms {
        let has_any_band = atom_bands[a] != 0;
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
                ord_weight: [0.0; MAX_L_SUM + 1],
                tier_ranges: [(0, 0); NUM_ESP_TIERS],
            });
        }
    }

    // 3. Moment-weighted 1.5-bohr two-center bond cells (L_mp = 6), split by geometric band.
    for indices in two_center_groups.into_values() {
        push_two_center_cell_node(
            &mut nodes,
            &mut pair_node,
            &pairs,
            term_index,
            term_weight,
            &indices,
        );
    }

    // 3b. Coalesced 3.0-bohr fallback cells for sparse gamma >= 0.15 two-center pairs, plus
    // 3.0-bohr diffuse two-center cells for GAMMA_ALWAYS_NEAR <= gamma < GAMMA_BAND_BASE.
    let coarse_min_pairs = min_twocenter_pairs.min(2);
    for indices in coarse_fallback_cells.into_values() {
        let cell_terms: usize = indices
            .iter()
            .map(|&i| pairs[i].term_count as usize)
            .sum();
        if indices.len() < coarse_min_pairs && cell_terms < min_twocenter_terms {
            direct_diffuse.extend(indices);
        } else {
            push_two_center_cell_node(
                &mut nodes,
                &mut pair_node,
                &pairs,
                term_index,
                term_weight,
                &indices,
            );
        }
    }
    for indices in diffuse_two_center.into_values() {
        push_two_center_cell_node(
            &mut nodes,
            &mut pair_node,
            &pairs,
            term_index,
            term_weight,
            &indices,
        );
    }

    // 4. Dedicated always-near bucket for ultra-diffuse pairs (gamma < GAMMA_ALWAYS_NEAR) and
    // isolated 1-pair two-center cells.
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
            ord_weight: [0.0; MAX_L_SUM + 1],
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
        .filter(|n| {
            n.c_shift.is_finite()
                && ((n.c_shift + n.c_high) > 0.0 || n.ord_weight.iter().any(|&w| w > 0.0))
        })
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
#[inline]
pub(crate) fn eval_multipole_node_at(node: &MultipoleNode, c: [f64; 3]) -> f64 {
    eval_multipole_moments_at(node.center, node.max_ord, &node.moments, c)
}

pub(crate) fn eval_multipole_moments_at(
    center: [f64; 3],
    max_ord: Option<u8>,
    moments: &[f64; MULTIPOLE_LEN],
    c: [f64; 3],
) -> f64 {
    let Some(max_ord_u8) = max_ord else {
        return 0.0;
    };
    let dx = center[0] - c[0];
    let dy = center[1] - c[1];
    let dz = center[2] - c[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    if r2 <= 1e-12 {
        return 0.0;
    }
    let inv_r = 1.0 / r2.sqrt();
    let max_ord = (max_ord_u8 as usize).min(L_MP);
    if max_ord == 0 {
        return moments[0] * inv_r;
    }

    let ux = dx * inv_r;
    let uy = dy * inv_r;
    let uz = dz * inv_r;

    if max_ord <= 2 {
        let inv_r2 = inv_r * inv_r;
        let s0 = moments[0];
        let s1 = -(moments[1] * ux + moments[2] * uy + moments[3] * uz);
        if max_ord == 1 {
            return s0 * inv_r + s1 * inv_r2;
        }
        let s2 = moments[4] * (3.0 * ux * ux - 1.0)
            + moments[5] * (3.0 * ux * uy)
            + moments[6] * (3.0 * ux * uz)
            + moments[7] * (3.0 * uy * uy - 1.0)
            + moments[8] * (3.0 * uy * uz)
            + moments[9] * (3.0 * uz * uz - 1.0);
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
            let m = moments[idx];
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
#[cfg_attr(not(test), allow(dead_code))]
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

/// Partition `points_bohr` via outlier-isolating k-d median bisection into 64-slot bricks, then
/// priority-split the widest bricks across all octants within the 25% padding budget.
pub(crate) fn brick_pack_points(points_bohr: &[[f64; 3]]) -> (Vec<[f64; 3]>, Vec<u32>) {
    const BRICK_CAP: usize = 64;
    const MIN_SPLIT_LEN: usize = 16;

    #[inline]
    fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn brick_stats(
        pts: &[[f64; 3]],
        slice: &[usize],
        g_mean: [f64; 3],
    ) -> (f64, usize, [f64; 3], bool) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut sum = [0.0f64; 3];
        let mut fin_cnt = 0usize;
        let mut all_fin = true;
        for &idx in slice {
            let p = pts[idx];
            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                    sum[a] += p[a];
                }
                fin_cnt += 1;
            } else {
                all_fin = false;
            }
        }
        if lo[0] > hi[0] || fin_cnt == 0 {
            return (0.0, 0, [1.0, 0.0, 0.0], all_fin);
        }
        let spans = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let d2 = spans[0] * spans[0] + spans[1] * spans[1] + spans[2] * spans[2];
        let ax = if spans[0] >= spans[1] && spans[0] >= spans[2] {
            0
        } else if spans[1] >= spans[2] {
            1
        } else {
            2
        };
        let mut split_dir = [0.0f64; 3];
        split_dir[ax] = 1.0;
        let mut best_span = spans[ax];

        if all_fin && fin_cnt >= 4 {
            let inv_m = 1.0 / (fin_cnt as f64);
            let rv = [
                sum[0] * inv_m - g_mean[0],
                sum[1] * inv_m - g_mean[1],
                sum[2] * inv_m - g_mean[2],
            ];
            let r_len2 = dot3(rv, rv);
            if r_len2 > 1.0e-12 {
                let inv_rl = 1.0 / r_len2.sqrt();
                let u_rad = [rv[0] * inv_rl, rv[1] * inv_rl, rv[2] * inv_rl];
                let mut r_lo = f64::INFINITY;
                let mut r_hi = f64::NEG_INFINITY;
                for &idx in slice {
                    let pr = dot3(pts[idx], u_rad);
                    r_lo = r_lo.min(pr);
                    r_hi = r_hi.max(pr);
                }
                if (r_hi - r_lo) > best_span {
                    best_span = r_hi - r_lo;
                    split_dir = u_rad;
                }
            }
        }
        let _ = best_span;
        (d2, ax, split_dir, all_fin)
    }

    fn kd_build_initial(
        pts: &[[f64; 3]],
        indices: &mut [usize],
        g_mean: [f64; 3],
        pad_rem: &mut usize,
        bricks: &mut Vec<Vec<usize>>,
    ) {
        let m = indices.len();
        if m == 0 {
            return;
        }
        let (d2, ax, split_dir, all_fin) = brick_stats(pts, indices, g_mean);
        if m > 1 && all_fin && d2 > 400.0 && *pad_rem >= BRICK_CAP {
            indices.sort_unstable_by(|&ia, &ib| {
                pts[ia][ax]
                    .total_cmp(&pts[ib][ax])
                    .then_with(|| ia.cmp(&ib))
            });
            let span_ax = pts[indices[m - 1]][ax] - pts[indices[0]][ax];
            if span_ax > 20.0 {
                let mut best_gap = 0.0f64;
                let mut best_split = 0usize;
                for k in 0..(m - 1) {
                    let gap = pts[indices[k + 1]][ax] - pts[indices[k]][ax];
                    if gap > best_gap {
                        best_gap = gap;
                        best_split = k + 1;
                    }
                }
                if best_gap > 0.25 * span_ax && best_split > 0 && best_split < m {
                    let extra_pad = (best_split.div_ceil(BRICK_CAP)
                        + (m - best_split).div_ceil(BRICK_CAP))
                        * BRICK_CAP
                        - m.div_ceil(BRICK_CAP) * BRICK_CAP;
                    if extra_pad <= *pad_rem {
                        *pad_rem -= extra_pad;
                        kd_build_initial(pts, &mut indices[..best_split], g_mean, pad_rem, bricks);
                        kd_build_initial(pts, &mut indices[best_split..], g_mean, pad_rem, bricks);
                        return;
                    }
                }
            }
        }
        if m <= BRICK_CAP {
            bricks.push(indices.to_vec());
            return;
        }
        let n_bricks = m.div_ceil(BRICK_CAP);
        let mid = (n_bricks / 2) * BRICK_CAP;
        indices.select_nth_unstable_by(mid, |&ia, &ib| {
            dot3(pts[ia], split_dir)
                .total_cmp(&dot3(pts[ib], split_dir))
                .then_with(|| ia.cmp(&ib))
        });
        kd_build_initial(pts, &mut indices[..mid], g_mean, pad_rem, bricks);
        kd_build_initial(pts, &mut indices[mid..], g_mean, pad_rem, bricks);
    }

    let n = points_bohr.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    debug_assert!(n < u32::MAX as usize);

    let mut g_sum = [0.0f64; 3];
    let mut g_cnt = 0usize;
    for p in points_bohr {
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            g_sum[0] += p[0];
            g_sum[1] += p[1];
            g_sum[2] += p[2];
            g_cnt += 1;
        }
    }
    let g_mean = if g_cnt > 0 {
        let inv = 1.0 / (g_cnt as f64);
        [g_sum[0] * inv, g_sum[1] * inv, g_sum[2] * inv]
    } else {
        [0.0; 3]
    };

    let mut indices: Vec<usize> = (0..n).collect();
    let max_pad_slots = (MAX_BRICK_PADDING_FRACTION * (n as f64)).floor() as usize;
    let base_pad = n.div_ceil(BRICK_CAP) * BRICK_CAP - n;
    let pad_leaves = base_pad <= max_pad_slots;
    let mut pad_rem = if pad_leaves {
        max_pad_slots - base_pad
    } else {
        0
    };

    let mut bricks: Vec<Vec<usize>> =
        Vec::with_capacity(n.div_ceil(BRICK_CAP) + pad_rem / BRICK_CAP + 2);
    kd_build_initial(points_bohr, &mut indices, g_mean, &mut pad_rem, &mut bricks);

    let max_d2 = MAX_BRICK_DIAG_BOHR * MAX_BRICK_DIAG_BOHR;
    if pad_leaves && pad_rem >= BRICK_CAP {
        let mut meta: Vec<(f64, usize, [f64; 3], bool)> = bricks
            .iter()
            .map(|b| brick_stats(points_bohr, b, g_mean))
            .collect();
        while pad_rem >= BRICK_CAP {
            let mut worst_i = None;
            let mut worst_score = max_d2;
            for (bi, &(d2, _, _, all_fin)) in meta.iter().enumerate() {
                if bricks[bi].len() >= MIN_SPLIT_LEN {
                    let score = if all_fin { d2 } else { f64::INFINITY };
                    if score > worst_score {
                        worst_score = score;
                        worst_i = Some(bi);
                    }
                }
            }
            let Some(bi) = worst_i else {
                break;
            };
            pad_rem -= BRICK_CAP;
            let split_dir = meta[bi].2;
            let mid = bricks[bi].len() / 2;
            bricks[bi].select_nth_unstable_by(mid, |&ia, &ib| {
                dot3(points_bohr[ia], split_dir)
                    .total_cmp(&dot3(points_bohr[ib], split_dir))
                    .then_with(|| ia.cmp(&ib))
            });
            let right_half = bricks[bi].split_off(mid);
            meta[bi] = brick_stats(points_bohr, &bricks[bi], g_mean);
            let right_meta = brick_stats(points_bohr, &right_half, g_mean);
            bricks.push(right_half);
            meta.push(right_meta);
        }
    }

    let cap = if pad_leaves {
        bricks.len() * BRICK_CAP
    } else {
        n
    };
    let mut out_pts = Vec::with_capacity(cap);
    let mut out_orig = Vec::with_capacity(cap);
    for b in bricks {
        if b.is_empty() {
            continue;
        }
        let mut last_pt = [0.0f64; 3];
        let m = b.len();
        for idx in b {
            last_pt = points_bohr[idx];
            out_pts.push(last_pt);
            out_orig.push(idx as u32);
        }
        if pad_leaves && m < BRICK_CAP {
            for _ in 0..(BRICK_CAP - m) {
                out_pts.push(last_pt);
                out_orig.push(u32::MAX);
            }
        }
    }
    (out_pts, out_orig)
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
            tree_cache: std::sync::Mutex::new(None),
            #[cfg(test)]
            test_near_pair_evals: std::sync::atomic::AtomicU64::new(0),
            #[cfg(test)]
            test_far_node_evals: std::sync::atomic::AtomicU64::new(0),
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
            ord_weight: [0.0; MAX_L_SUM + 1],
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
            ord_weight: [0.0; MAX_L_SUM + 1],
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
                ord_weight: [0.0; MAX_L_SUM + 1],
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
                        let t_eff = (node.gamma_min * r_eff * r_eff).max(T_MIN_PENETRATION);
                        let certified = c_rem / r_eff.powi(8)
                            + node_penetration_error_at_t(&node.ord_weight, node.gamma_min, t_eff);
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

    fn unit_multipole_tensors_up_to_12(u: [f64; 3], l_max: usize) -> [f64; MAX_HERMITE_LEN] {
        let mut seeds = [1.0f64; MAX_L_SUM + 1];
        for n in 1..=l_max {
            seeds[n] = -((2 * n - 1) as f64) * seeds[n - 1];
        }
        let mut out = [0.0f64; MAX_HERMITE_LEN];
        let mut tmp = [0.0f64; MAX_HERMITE_LEN];
        let mut prev_is_out = true;
        out[0] = seeds[l_max];
        for n in (0..l_max).rev() {
            let ord_lim = l_max - n;
            let (prev, cur): (&[f64; MAX_HERMITE_LEN], &mut [f64; MAX_HERMITE_LEN]) =
                if prev_is_out {
                    (&out, &mut tmp)
                } else {
                    (&tmp, &mut out)
                };
            cur[0] = seeds[n];
            for ord in 1..=ord_lim {
                for t in (0..=ord).rev() {
                    for ui in (0..=(ord - t)).rev() {
                        let vi = ord - t - ui;
                        let val = if t > 0 {
                            let mut s = u[0] * prev[hermite_idx(t - 1, ui, vi)];
                            if t > 1 {
                                s += (t - 1) as f64 * prev[hermite_idx(t - 2, ui, vi)];
                            }
                            s
                        } else if ui > 0 {
                            let mut s = u[1] * prev[hermite_idx(0, ui - 1, vi)];
                            if ui > 1 {
                                s += (ui - 1) as f64 * prev[hermite_idx(0, ui - 2, vi)];
                            }
                            s
                        } else {
                            let mut s = u[2] * prev[hermite_idx(0, 0, vi - 1)];
                            if vi > 1 {
                                s += (vi - 1) as f64 * prev[hermite_idx(0, 0, vi - 2)];
                            }
                            s
                        };
                        cur[hermite_idx(t, ui, vi)] = val;
                    }
                }
            }
            prev_is_out = !prev_is_out;
        }
        if prev_is_out { out } else { tmp }
    }

    /// Cancellation-free Boys penetration tail `boys_exact[m] - boys_asymp[m] = -int_1^inf u^{2m} e^{-t u^2} du`
    /// for `t >= 14.0` via 32-step Legendre continued fraction + positive upward recurrence.
    fn boys_penetration_delta(m_max: usize, t: f64, out_delta: &mut [f64]) {
        let x = t.sqrt();
        let mut cf = x;
        for k in (1..=32).rev() {
            cf = x + (0.5 * k as f64) / cf;
        }
        let exp_mt = (-t).exp();
        let erfc_x = exp_mt / (PI.sqrt() * cf);
        let mut df = 0.5 * (PI / t).sqrt() * erfc_x;
        out_delta[0] = -df;
        let inv2t = 0.5 / t;
        for m in 0..m_max {
            df = ((2 * m + 1) as f64 * df + exp_mt) * inv2t;
            out_delta[m + 1] = -df;
        }
    }

    #[test]
    fn penetration_envelope_dominates_sweep() {
        // Cross-check cancellation-free `boys_penetration_delta` against `boys_series_exact - asymp` at t = 14.
        let mut b_ser = [0.0f64; MAX_L_SUM + 1];
        let mut b_del = [0.0f64; MAX_L_SUM + 1];
        crate::chem::boys::boys_series_exact(MAX_L_SUM, 14.0, &mut b_ser);
        boys_penetration_delta(MAX_L_SUM, 14.0, &mut b_del);
        let mut asym = 0.5 * (PI / 14.0).sqrt();
        for m in 0..=MAX_L_SUM {
            let direct_diff = b_ser[m] - asym;
            assert!(
                (direct_diff - b_del[m]).abs() <= 1e-7 * b_del[m].abs(),
                "m={m}: direct_diff={direct_diff:.6e} vs delta={:.6e}",
                b_del[m]
            );
            asym *= (2 * m + 1) as f64 / 28.0;
        }

        let mut dirs = Vec::with_capacity(26);
        for ix in -1..=1 {
            for iy in -1..=1 {
                for iz in -1..=1 {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let v = [ix as f64, iy as f64, iz as f64];
                    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                    dirs.push([v[0] / len, v[1] / len, v[2] / len]);
                }
            }
        }
        assert_eq!(dirs.len(), 26);

        let dir_tensors: Vec<[f64; MAX_HERMITE_LEN]> = dirs
            .iter()
            .map(|&u| unit_multipole_tensors_up_to_12(u, MAX_L_SUM))
            .collect();

        let mut max_ratios = [0.0f64; MAX_L_SUM + 1];
        let mut r_delta = [0.0f64; MAX_HERMITE_LEN];
        let mut r_exact = [0.0f64; MAX_HERMITE_LEN];
        let mut tmp_buf = [0.0f64; MAX_HERMITE_LEN];
        let mut delta_boys = [0.0f64; MAX_L_SUM + 1];
        let mut boys = [0.0f64; MAX_L_SUM + 1];

        for &gamma in &[0.2_f64, 1.0, 10.0, 100.0] {
            let f0_pref = 0.5 * (PI / gamma).sqrt();
            let mut step_idx = 0usize;
            while step_idx <= 184 {
                let t_arg = 14.0 + 0.25 * (step_idx as f64);
                step_idx += 1;
                boys_penetration_delta(MAX_L_SUM, t_arg, &mut delta_boys);
                let r = (t_arg / gamma).sqrt();

                for &u in &dirs {
                    // By linearity of McMurchie-Davidson recurrences in the Boys seeds,
                    // `hermite_coulomb_r(..., delta_boys)` equals `R_exact - R_point` without f64 cancellation.
                    crate::chem::esp::hermite_coulomb_r(
                        MAX_L_SUM,
                        gamma,
                        r * u[0],
                        r * u[1],
                        r * u[2],
                        &delta_boys,
                        &mut r_delta,
                        &mut tmp_buf,
                    );
                    let mut r_pow = r;
                    for (ord, (&fact, max_ratio)) in
                        FACTORIAL.iter().zip(max_ratios.iter_mut()).enumerate()
                    {
                        let base_shape =
                            (-t_arg).exp() * (2.0 * t_arg).powf(ord as f64 - 0.5) / fact;
                        let (lo, hi) = ord_range(ord);
                        for &rd in &r_delta[lo..hi] {
                            let err_scaled = (rd.abs() * r_pow) / f0_pref;
                            let ratio = err_scaled / base_shape;
                            if ratio > *max_ratio {
                                *max_ratio = ratio;
                            }
                        }
                        r_pow *= r;
                    }
                }
            }
        }

        eprintln!("Observed max penetration ratios (x{} safety):", ENVELOPE_SAFETY);
        for (ord, &mr) in max_ratios.iter().enumerate() {
            eprintln!("  ord={ord:2}: max_ratio={mr:.6e}, x4={:.6e}", mr * ENVELOPE_SAFETY);
        }

        for &gamma in &[0.2_f64, 1.0, 10.0, 100.0] {
            let f0_pref = 0.5 * (PI / gamma).sqrt();
            let mut step_idx = 0usize;
            while step_idx <= 184 {
                let t_arg = 14.0 + 0.25 * (step_idx as f64);
                step_idx += 1;
                boys_penetration_delta(MAX_L_SUM, t_arg, &mut delta_boys);
                crate::chem::esp::boys_vec(MAX_L_SUM, t_arg, &mut boys);
                let r = (t_arg / gamma).sqrt();
                for (d_idx, &u) in dirs.iter().enumerate() {
                    crate::chem::esp::hermite_coulomb_r(
                        MAX_L_SUM,
                        gamma,
                        r * u[0],
                        r * u[1],
                        r * u[2],
                        &delta_boys,
                        &mut r_delta,
                        &mut tmp_buf,
                    );
                    crate::chem::esp::hermite_coulomb_r(
                        MAX_L_SUM,
                        gamma,
                        r * u[0],
                        r * u[1],
                        r * u[2],
                        &boys,
                        &mut r_exact,
                        &mut tmp_buf,
                    );
                    let t_point = &dir_tensors[d_idx];
                    let mut r_pow = r;
                    for (ord, &fact) in FACTORIAL.iter().enumerate() {
                        let env = penetration_envelope(t_arg, ord);
                        let (lo, hi) = ord_range(ord);
                        for idx in lo..hi {
                            let err_scaled = (r_delta[idx].abs() * r_pow) / f0_pref;
                            assert!(
                                err_scaled <= env,
                                "ord={ord} idx={idx} gamma={gamma} t={t_arg}: err_scaled={err_scaled:.6e} > env={env:.6e}"
                            );
                            let direct_err =
                                ((r_exact[idx] * r_pow) / f0_pref - t_point[idx]).abs();
                            assert!(
                                direct_err <= env + 1e-12 * fact,
                                "ord={ord} idx={idx} gamma={gamma} t={t_arg}: direct_err={direct_err:.6e} > env={env:.6e}"
                            );
                        }
                        r_pow *= r;
                    }
                }
            }
        }
    }

    fn make_wf_ss() -> Wavefunction {
        let mut coords = Vec::new();
        let mut atoms = Vec::new();
        let mut charges = Vec::new();
        let mut shells = Vec::new();
        for k in 0..6 {
            let ang = (k as f64) * std::f64::consts::PI / 3.0;
            let p = [2.6 * ang.cos(), 2.6 * ang.sin(), if k % 2 == 0 { 0.35 } else { -0.35 }];
            coords.push(p);
            atoms.push(Atom { s: "C".into(), p: [0.0; 3] });
            charges.push(6.0);
            shells.push(Shell::new(p, 0, true, ShellConvention::Fchk, vec![12.0, 2.2, 0.45], &[0.5, 0.3, 0.2], true, true));
            shells.push(Shell::new(p, 1, true, ShellConvention::Fchk, vec![1.8, 0.42], &[0.6, 0.4], true, true));
        }
        let nbf: usize = shells.iter().map(Shell::nbf).sum();
        let mut orbitals = Vec::new();
        for mo in 0..6 {
            let coefs: Vec<f64> = (0..nbf)
                .map(|i| ((i * 5 + mo * 11 + 1) as f64 * 0.37).sin() * 0.22)
                .collect();
            orbitals.push(Orbital {
                index_1based: mo + 1,
                energy_eh: -0.6 + 0.05 * mo as f64,
                occ: 2.0,
                spin: Spin::Alpha,
                sym: String::new(),
                coefs,
            });
        }
        Wavefunction {
            atoms,
            coords_bohr: coords,
            nuclear_charges: charges,
            shells,
            nbf,
            n_alpha: 6,
            n_beta: 6,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals,
            densities: Vec::new(),
        }
    }

    #[test]
    fn r_far_never_exceeds_t_cut_radius() {
        for wf in [make_cluster_wf(), make_wf_ss()] {
            let dm = wf.total_density_lower_tri().unwrap();
            let eval = EspEvaluator::new(&wf, &dm);
            let n_act = eval.multipole.n_active_approx;
            for acc in [
                ScreeningAccuracy::Exact,
                ScreeningAccuracy::Standard,
                ScreeningAccuracy::Fast,
            ] {
                for (i, node) in eval.multipole.nodes.iter().enumerate() {
                    let rf_new = node.r_far(acc, n_act, false);
                    let rf_old = node.r_far_legacy(acc, n_act, false);
                    if rf_old.is_finite() {
                        assert!(
                            rf_new <= rf_old + 1e-5,
                            "node {i} acc={acc:?}: r_far_new={rf_new} > r_far_old={rf_old}"
                        );
                    } else {
                        assert!(!rf_new.is_finite());
                    }
                }
            }
        }
    }

    #[test]
    fn r_far_standard_shrinks_for_low_l_nodes() {
        let wf = make_wf_ss();
        let dm = wf.total_density_lower_tri().unwrap();
        let eval = EspEvaluator::new(&wf, &dm);
        let n_act = eval.multipole.n_active_approx;
        let mut ratios: Vec<f32> = eval
            .multipole
            .nodes
            .iter()
            .filter_map(|nd| {
                let r_old = nd.r_far_legacy(ScreeningAccuracy::Standard, n_act, false);
                let r_new = nd.r_far(ScreeningAccuracy::Standard, n_act, false);
                (r_old.is_finite() && r_old > 1e-3 && nd.rho == 0.0).then_some(r_new / r_old)
            })
            .collect();
        assert!(!ratios.is_empty());
        ratios.sort_by(f32::total_cmp);
        let median = ratios[ratios.len() / 2];
        assert!(
            median <= 0.80,
            "expected median r_far_new / r_far_old <= 0.80 on s/p nodes, got {median:.4}"
        );
    }

    #[test]
    fn near_pair_evals_reduced_by_new_cutoffs() {
        let wf = make_wf_ss();
        let dm = wf.total_density_lower_tri().unwrap();
        let eval = EspEvaluator::new(&wf, &dm);
        let spec = GridSpec {
            origin: [-9.0, -9.0, -7.0],
            axes: [[0.6, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.6]],
            dims: [31, 31, 24],
        };
        let (near_new, _) = eval.count_grid_brick_work(spec, ScreeningAccuracy::Standard);

        let n_act = eval.multipole.n_active_approx;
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
        let mut near_old = 0u64;
        let mut screenable_old = 0u64;
        let mut screenable_new = 0u64;
        for bx in (0..spec.dims[0]).step_by(4) {
            for by in (0..spec.dims[1]).step_by(4) {
                for bz in (0..spec.dims[2]).step_by(4) {
                    let x1 = (bx + 4).min(spec.dims[0]);
                    let y1 = (by + 4).min(spec.dims[1]);
                    let z1 = (bz + 4).min(spec.dims[2]);
                    let m = ((x1 - bx) * (y1 - by) * (z1 - bz)) as u64;
                    let lo = [
                        spec.origin[0] + bx as f64 * 0.6 - 1e-5,
                        spec.origin[1] + by as f64 * 0.6 - 1e-5,
                        spec.origin[2] + bz as f64 * 0.6 - 1e-5,
                    ];
                    let hi = [
                        spec.origin[0] + (x1 - 1) as f64 * 0.6 + 1e-5,
                        spec.origin[1] + (y1 - 1) as f64 * 0.6 + 1e-5,
                        spec.origin[2] + (z1 - 1) as f64 * 0.6 + 1e-5,
                    ];
                    for (nid, node) in eval.multipole.nodes.iter().enumerate() {
                        let rf_o = r_old[nid] as f64;
                        let rf_n = r_new[nid] as f64;
                        let d_min = crate::chem::screening::aabb_min_distance(node.center, lo, hi);
                        let np: u64 = node
                            .tier_ranges
                            .iter()
                            .map(|&(s, e)| e.saturating_sub(s) as u64)
                            .sum();
                        let work = m * np;
                        if !(rf_o.is_finite() && d_min >= rf_o) {
                            near_old += work;
                            if rf_o.is_finite() {
                                screenable_old += work;
                            }
                        }
                        if rf_n.is_finite() && d_min < rf_n {
                            screenable_new += work;
                        }
                    }
                }
            }
        }
        assert!(near_new < near_old, "total near_pair_evals must shrink");
        let scr_ratio = screenable_old as f64 / (screenable_new.max(1) as f64);
        assert!(
            scr_ratio >= 1.5,
            "expected screenable near_pair_evals reduction >= 1.5x, got {scr_ratio:.3}x (old={screenable_old}, new={screenable_new})"
        );
    }

    #[test]
    fn geometric_bands_conserve_nuclear_charge() {
        assert_eq!(gamma_band(0.14), None);
        assert_eq!(gamma_band(0.16), Some(15));
        assert_eq!(gamma_band(0.50), Some(14));
        assert_eq!(gamma_band(1.50), Some(13));
        assert_eq!(gamma_band(4.50), Some(12));
        assert_eq!(gamma_band(13.5), Some(11));
        assert_eq!(gamma_band(1.0e8), Some(0));

        let c0 = [0.0, 0.0, 0.0];
        let c1 = [2.4, -0.3, 0.2];
        let c2 = [-2.1, 1.1, -0.4];
        let c3 = [1.5, 2.0, -1.2];
        let c4 = [-1.2, -2.2, 0.8];
        let shells = vec![
            Shell::new(
                c0,
                0,
                true,
                ShellConvention::Fchk,
                vec![2500.0, 400.0, 65.0, 12.0, 2.3, 0.52, 0.18],
                &[0.1, 0.15, 0.2, 0.2, 0.15, 0.1, 0.1],
                true,
                true,
            ),
            Shell::new(c1, 1, true, ShellConvention::Fchk, vec![18.0, 3.1, 0.6], &[0.4, 0.35, 0.25], true, true),
            Shell::new(c2, 0, true, ShellConvention::Fchk, vec![1.1, 0.25], &[0.6, 0.4], true, true),
        ];
        let nbf: usize = shells.iter().map(Shell::nbf).sum();
        let mut dm = vec![0.0f64; nbf * (nbf + 1) / 2];
        for i in 0..nbf {
            dm[i * (i + 1) / 2 + i] = 1.8;
        }
        let ecp_heavy_wf = Wavefunction {
            atoms: vec![
                Atom { s: "Xe".into(), p: [0.0; 3] },
                Atom { s: "Fe".into(), p: [0.0; 3] },
                Atom { s: "X".into(), p: [0.0; 3] },
                Atom { s: "Q".into(), p: [0.0; 3] },
                Atom { s: "H".into(), p: [0.0; 3] },
            ],
            coords_bohr: vec![c0, c1, c2, c3, c4],
            nuclear_charges: vec![54.0, 16.0, 0.0, -0.75, 1.0],
            shells,
            nbf,
            n_alpha: 0,
            n_beta: 0,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: Vec::new(),
        };
        let eval_ecp = EspEvaluator::new(&ecp_heavy_wf, &dm);
        let sum_nuc: f64 = eval_ecp.multipole.nodes.iter().map(|n| n.nuc_charge).sum();
        let expected_nuc: f64 = ecp_heavy_wf.nuclear_charges.iter().sum();
        assert!(
            (sum_nuc - expected_nuc).abs() <= 1e-12,
            "ecp_heavy nuclear charge sum {sum_nuc} != {expected_nuc}"
        );

        for wf in [make_cluster_wf(), make_wf_ss()] {
            let d = wf.total_density_lower_tri().unwrap();
            let ev = EspEvaluator::new(&wf, &d);
            let got: f64 = ev.multipole.nodes.iter().map(|n| n.nuc_charge).sum();
            let exp: f64 = wf.nuclear_charges.iter().sum();
            assert!((got - exp).abs() <= 1e-12, "got {got} != {exp}");
        }
    }

    #[test]
    fn node_count_bounded() {
        for wf in [make_cluster_wf(), make_wf_ss()] {
            let dm = wf.total_density_lower_tri().unwrap();
            let eval = EspEvaluator::new(&wf, &dm);
            let n_atoms = wf.atoms.len();
            let n_one_center = eval
                .multipole
                .nodes
                .iter()
                .filter(|n| n.c_shift == 0.0 && n.rho == 0.0)
                .count();
            let n_other = eval.multipole.nodes.len() - n_one_center;
            assert!(
                n_one_center <= 16 * n_atoms,
                "one-center nodes {n_one_center} > 16 * {n_atoms}"
            );
            assert!(eval.multipole.nodes.len() <= 17 * n_atoms + n_other);
        }
    }

    #[test]
    fn diffuse_cells_keep_always_near_bucket_for_ultra_diffuse() {
        let ca = [0.0, 0.0, 0.0];
        let cb = [2.2, 0.1, -0.2];
        let shells = vec![
            Shell::new(ca, 0, true, ShellConvention::Fchk, vec![2.5, 0.6], &[0.6, 0.4], true, true),
            Shell::new(ca, 1, true, ShellConvention::Fchk, vec![1.2, 0.45], &[0.55, 0.45], true, true),
            Shell::new(ca, 0, true, ShellConvention::Fchk, vec![0.03], &[1.0], true, true),
            Shell::new(cb, 0, true, ShellConvention::Fchk, vec![2.4, 0.55], &[0.6, 0.4], true, true),
            Shell::new(cb, 1, true, ShellConvention::Fchk, vec![1.1, 0.40], &[0.55, 0.45], true, true),
            Shell::new(cb, 0, true, ShellConvention::Fchk, vec![0.035], &[1.0], true, true),
            // Ultra-diffuse s shell on ca: alpha = 0.0005 -> self-pair gamma = 0.001 < 0.005
            Shell::new(ca, 0, true, ShellConvention::Fchk, vec![0.0005], &[1.0], true, true),
        ];
        let nbf: usize = shells.iter().map(Shell::nbf).sum();
        let ultra_idx = nbf - 1;
        let mut dm = vec![0.0f64; nbf * (nbf + 1) / 2];
        for i in 0..ultra_idx {
            let row = i * (i + 1) / 2;
            dm[row + i] = 0.6;
            for j in 0..i {
                dm[row + j] = 0.08;
            }
        }
        // Only diagonal occupation on the ultra-diffuse basis function -> single gamma = 0.001 pair.
        dm[ultra_idx * (ultra_idx + 1) / 2 + ultra_idx] = 0.25;

        let wf = Wavefunction {
            atoms: vec![
                Atom { s: "C".into(), p: [0.0; 3] },
                Atom { s: "O".into(), p: [0.0; 3] },
            ],
            coords_bohr: vec![ca, cb],
            nuclear_charges: vec![6.0, 8.0],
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

        let always_near: Vec<&MultipoleNode> = eval
            .multipole
            .nodes
            .iter()
            .filter(|n| n.c_shift.is_infinite())
            .collect();
        assert_eq!(
            always_near.len(),
            1,
            "expected exactly one always-near node for gamma=0.001 shell, got {}",
            always_near.len()
        );
        let an = always_near[0];
        let mut an_pairs = Vec::new();
        for &(s, e) in &an.tier_ranges {
            for pair in &eval.pairs[s as usize..e as usize] {
                an_pairs.push(pair.gamma);
            }
        }
        assert_eq!(
            an_pairs.len(),
            1,
            "always-near node must contain only the ultra-diffuse shell's pair, got {an_pairs:?}"
        );
        assert!(
            (an_pairs[0] - 0.001).abs() < 1e-12,
            "expected gamma = 0.001 in always-near node, got {}",
            an_pairs[0]
        );

        let sum_nuc: f64 = eval.multipole.nodes.iter().map(|n| n.nuc_charge).sum();
        assert!((sum_nuc - 14.0).abs() <= 1e-12);
    }

    #[test]
    fn brick_pack_unpermutes_exactly() {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let n = 10_007usize;
        let mut pts = Vec::with_capacity(n);
        for _ in 0..n {
            let u = random_unit(&mut seed);
            let r = 2.0 + 10.0 * next_lcg(&mut seed);
            pts.push([u[0] * r, u[1] * r, u[2] * r]);
        }

        let (packed, orig) = brick_pack_points(&pts);
        assert_eq!(packed.len(), orig.len());
        assert!(
            packed.len() >= n && packed.len().is_multiple_of(64),
            "expected padded length >= {n} and multiple of 64, got {}",
            packed.len()
        );
        let pad_slots = packed.len() - n;
        assert!(
            (pad_slots as f64) <= MAX_BRICK_PADDING_FRACTION * (n as f64) + 1e-12,
            "padding fraction exceeded: pad={pad_slots}, n={n}"
        );

        let mut counts = vec![0u32; n];
        for brick_idx in 0..(packed.len() / 64) {
            let base = brick_idx * 64;
            let mut saw_pad = false;
            let mut last_real = [0.0f64; 3];
            for lane in 0..64 {
                let oi = orig[base + lane];
                if oi == u32::MAX {
                    assert!(lane > 0, "brick {brick_idx} cannot start with padding");
                    saw_pad = true;
                    assert_eq!(
                        packed[base + lane],
                        last_real,
                        "padding slot must repeat brick's last real point"
                    );
                } else {
                    assert!(
                        !saw_pad,
                        "real slot found after padding slot inside brick {brick_idx}"
                    );
                    let idx = oi as usize;
                    assert!(idx < n, "orig index {idx} out of bounds for n={n}");
                    counts[idx] += 1;
                    assert_eq!(packed[base + lane], pts[idx]);
                    last_real = packed[base + lane];
                }
            }
        }
        for (i, &c) in counts.iter().enumerate() {
            assert_eq!(c, 1, "original point {i} appeared {c} times");
        }
    }

    #[test]
    fn brick_pack_padding_bounded_and_degenerate_sets() {
        // 0. Empty
        let (p_empty, o_empty) = brick_pack_points(&[]);
        assert!(p_empty.is_empty() && o_empty.is_empty());

        // 1. All identical points (300)
        let identical = vec![[1.25, -0.75, 4.5]; 300];
        // 2. Planar 64x64 grid on z = 0
        let mut planar = Vec::with_capacity(64 * 64);
        for ix in 0..64 {
            for iy in 0..64 {
                planar.push([ix as f64 * 0.3, iy as f64 * 0.3, 0.0]);
            }
        }
        // 3. Tiny set (< 64 points): 5 points
        let tiny = [
            [0.0, 0.0, 0.0],
            [1.0, 0.5, -0.2],
            [-2.0, 1.5, 0.4],
            [0.3, -1.2, 3.1],
            [4.0, 4.0, -4.0],
        ];
        // 4. Molecule-scale cloud (1,024 points) + one extreme outlier at 1e4 bohr
        let mut seed = 0xD1B5_4A32_D192_ED03_u64;
        let mut with_outlier = Vec::with_capacity(1025);
        for _ in 0..1024 {
            let u = random_unit(&mut seed);
            with_outlier.push([u[0] * 4.5, u[1] * 3.8, u[2] * 5.1]);
        }
        with_outlier.push([1.0e4, -1.0e4, 1.0e4]);

        for (label, case_pts) in [
            ("identical_300", &identical[..]),
            ("planar_4096", &planar[..]),
            ("tiny_5", &tiny[..]),
            ("outlier_1e4", &with_outlier[..]),
        ] {
            let n = case_pts.len();
            let (packed, orig) = brick_pack_points(case_pts);
            assert_eq!(packed.len(), orig.len(), "{label}: len mismatch");
            assert!(packed.len() >= n, "{label}: packed shorter than input");
            if n >= 256 {
                assert!(
                    packed.len().is_multiple_of(64),
                    "{label}: expected multiple of 64 for n={n}, got {}",
                    packed.len()
                );
            }
            let pad_slots = packed.len() - n;
            let pad_frac = pad_slots as f64 / (n as f64);
            assert!(
                pad_frac <= MAX_BRICK_PADDING_FRACTION + 1e-12,
                "{label}: pad_frac={pad_frac:.4} > {MAX_BRICK_PADDING_FRACTION}"
            );
            let mut seen = vec![0u32; n];
            for (si, &oi) in orig.iter().enumerate() {
                if oi != u32::MAX {
                    let idx = oi as usize;
                    seen[idx] += 1;
                    assert_eq!(packed[si], case_pts[idx], "{label}: coord mismatch at {si}");
                }
            }
            assert!(
                seen.iter().all(|&c| c == 1),
                "{label}: failed exact un-permutation"
            );
        }

        // Verify the 1e4 outlier did not collapse molecule Morton resolution into huge bricks.
        let (packed_out, _) = brick_pack_points(&with_outlier);
        let mut diag_sum = 0.0f64;
        let mut n_bricks = 0usize;
        for brick in packed_out.chunks(64) {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for p in brick {
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
            let d = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2))
                .sqrt();
            // Exclude at most the single brick containing the 1e4 outlier if plain Morton fallback hit,
            // or verify overall mean brick diagonal stays well below 2000 bohr and median/molecule bricks <= 5 bohr.
            if d < 100.0 {
                diag_sum += d;
                n_bricks += 1;
            }
        }
        let mol_mean_diag = diag_sum / (n_bricks.max(1) as f64);
        assert_eq!(
            n_bricks,
            packed_out.len().div_ceil(64),
            "1e4 outlier was not isolated from molecule bricks"
        );
        assert!(
            n_bricks >= 16 && mol_mean_diag <= 8.5,
            "outlier collapsed molecule Morton bricks: n_bricks={n_bricks}, mol_mean_diag={mol_mean_diag:.3}"
        );
    }
}
