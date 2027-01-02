//! Order-`P_LOC` (`P_LOC = 6`, 84 coefficients) per-brick local Taylor expansions (M2L from far
//! multipole clusters and far leaf nodes around the brick center, and nested 3D Horner L2P per point).

use crate::chem::esp::{FACTORIAL, HermitePair, hermite_idx, hermite_ord_u16};
#[cfg(test)]
use crate::chem::esp_multipole::ord_range;
use crate::chem::esp_multipole::{L_MP, MULTIPOLE_LEN, MultipoleNode, dist_3d};

use crate::chem::esp_tree::{Cluster, EspClusterTree, compute_rotational_norms};
use crate::chem::probes::ProbeKind;
use crate::chem::screening::{ScreeningAccuracy, aabb_min_distance, f64_to_f32_up, screening_budget};
use std::f64::consts::PI;
use std::sync::OnceLock;
pub(crate) const P_LOC: usize = 6;
pub(crate) const LOCAL_KAPPA: f64 = 3.0;
pub(crate) const M2L_DERIV_MAX: usize = L_MP + P_LOC;
#[cfg(test)]
pub(crate) const M2L_TENSOR_LEN: usize = 455;
pub(crate) const M2L_BUDGET_SHARE: f64 = 0.25;
/// `1.04^-8 = 0.7307 <= 0.75`, guaranteeing a rejected-cluster far leaf evaluated at
/// `d_min >= LEAF_M2L_RFAR_FACTOR * r_far` consumes `<= 75%` of its node budget for penetration +
/// shift and leaves `>= 25%` free for M2L Taylor truncation.
pub(crate) const LEAF_M2L_RFAR_FACTOR: f64 = 1.04;

/// `(-1)^n * (2n - 1)!!` for `n = 0..=12` (`M2L_DERIV_MAX = L_MP + P_LOC`).
#[cfg(test)]
const SEEDS_12: [f64; M2L_DERIV_MAX + 1] = [
    1.0,
    -1.0,
    3.0,
    -15.0,
    105.0,
    -945.0,
    10_395.0,
    -135_135.0,
    2_027_025.0,
    -34_459_425.0,
    654_729_075.0,
    -13_749_310_575.0,
    316_234_143_225.0,
];

/// `(P_LOC + 1 + k)! / (P_LOC + 1)!` for `P_LOC = 6`, `k = 0..=6`.
const M2L_COMB_FAC: [f64; L_MP + 1] = [
    1.0,
    8.0,
    72.0,
    720.0,
    7_920.0,
    95_040.0,
    1_235_520.0,
];

#[derive(Clone, Copy, Debug)]
pub(crate) struct CompressedMoments {
    pub(crate) v0: [[f64; L_MP + 1]; L_MP + 1],
    pub(crate) v1: [[f64; L_MP]; L_MP],
}

impl Default for CompressedMoments {
    fn default() -> Self {
        Self {
            v0: [[0.0; L_MP + 1]; L_MP + 1],
            v1: [[0.0; L_MP]; L_MP],
        }
    }
}

impl CompressedMoments {
    pub(crate) fn from_moments(moments: &[f64; MULTIPOLE_LEN], max_ord: Option<u8>) -> Self {
        let Some(max_ord_u8) = max_ord else {
            return Self::default();
        };
        let l_cap = (max_ord_u8 as usize).min(L_MP);
        let mut buf = *moments;
        for v in (2..=l_cap).rev() {
            let rem_max = l_cap - v;
            for t in 0..=rem_max {
                for u in 0..=(rem_max - t) {
                    let val = buf[hermite_idx(t, u, v)];
                    if val != 0.0 {
                        buf[hermite_idx(t + 2, u, v - 2)] -= val;
                        buf[hermite_idx(t, u + 2, v - 2)] -= val;
                    }
                }
            }
        }
        let mut out = Self::default();
        for t in 0..=l_cap {
            for u in 0..=(l_cap - t) {
                out.v0[t][u] = buf[hermite_idx(t, u, 0)];
            }
        }
        if l_cap >= 1 {
            for t in 0..l_cap {
                for u in 0..(l_cap - t) {
                    out.v1[t][u] = buf[hermite_idx(t, u, 1)];
                }
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LocalRawAccum {
    pub(crate) center: [f64; 3],
    pub(crate) c0: [[f64; P_LOC + 1]; P_LOC + 1],
    pub(crate) c1: [[f64; P_LOC]; P_LOC],
    pub(crate) has_any: bool,
}

impl LocalRawAccum {
    #[inline]
    pub(crate) const fn new(center: [f64; 3]) -> Self {
        Self {
            center,
            c0: [[0.0; P_LOC + 1]; P_LOC + 1],
            c1: [[0.0; P_LOC]; P_LOC],
            has_any: false,
        }
    }

    pub(crate) fn accumulate_compressed(
        &mut self,
        src_center: [f64; 3],
        max_ord: Option<u8>,
        comp: &CompressedMoments,
    ) {
        let Some(max_ord_u8) = max_ord else {
            return;
        };
        let x = src_center[0] - self.center[0];
        let y = src_center[1] - self.center[1];
        let z = src_center[2] - self.center[2];
        let r2 = x * x + y * y + z * z;
        if r2 <= 1.0e-12 {
            return;
        }
        let inv_r2 = 1.0 / r2;
        let inv_r = inv_r2.sqrt();
        let l_max = (max_ord_u8 as usize).min(L_MP);
        let max_n = l_max + P_LOC;

        let mut d0 = [[0.0f64; M2L_DERIV_MAX + 1]; M2L_DERIV_MAX + 1];
        let mut d1 = [[0.0f64; M2L_DERIV_MAX + 1]; M2L_DERIV_MAX + 1];
        d0[0][0] = inv_r;
        for n in 1..=max_n {
            let term2 = if n >= 2 {
                ((n - 1) * (n - 1)) as f64 * d0[n - 2][0]
            } else {
                0.0
            };
            d0[n][0] = inv_r2 * (-((2 * n - 1) as f64) * x * d0[n - 1][0] - term2);
            for u in 1..=n {
                let t = n - u;
                let tx1 = if t >= 1 {
                    (2 * t) as f64 * x * d0[t - 1][u]
                } else {
                    0.0
                };
                let ty1 = ((2 * u - 1) as f64) * y * d0[t][u - 1];
                let tx2 = if t >= 2 {
                    (t * (t - 1)) as f64 * d0[t - 2][u]
                } else {
                    0.0
                };
                let ty2 = if u >= 2 {
                    ((u - 1) * (u - 1)) as f64 * d0[t][u - 2]
                } else {
                    0.0
                };
                d0[t][u] = -inv_r2 * (tx1 + ty1 + tx2 + ty2);
            }
        }

        d1[0][0] = -inv_r2 * z * d0[0][0];
        for m in 1..max_n {
            for u in 0..=m {
                let t = m - u;
                let tx1 = if t >= 1 {
                    (2 * t) as f64 * x * d1[t - 1][u]
                } else {
                    0.0
                };
                let ty1 = if u >= 1 {
                    (2 * u) as f64 * y * d1[t][u - 1]
                } else {
                    0.0
                };
                let tz0 = z * d0[t][u];
                let tx2 = if t >= 2 {
                    (t * (t - 1)) as f64 * d1[t - 2][u]
                } else {
                    0.0
                };
                let ty2 = if u >= 2 {
                    (u * (u - 1)) as f64 * d1[t][u - 2]
                } else {
                    0.0
                };
                d1[t][u] = -inv_r2 * (tx1 + ty1 + tz0 + tx2 + ty2);
            }
        }

        self.has_any = true;
        if l_max == 0 {
            let m0 = comp.v0[0][0];
            if m0 != 0.0 {
                let mut a = 0usize;
                while a <= P_LOC {
                    let len0 = P_LOC + 1 - a;
                    let mut b = 0usize;
                    while b < len0 {
                        self.c0[a][b] += m0 * d0[a][b];
                        b += 1;
                    }
                    a += 1;
                }
                let mut a1 = 0usize;
                while a1 < P_LOC {
                    let len1 = P_LOC - a1;
                    let mut b = 0usize;
                    while b < len1 {
                        self.c1[a1][b] += m0 * d1[a1][b];
                        b += 1;
                    }
                    a1 += 1;
                }
            }
            return;
        }

        let mut d2 = [[0.0f64; M2L_DERIV_MAX + 1]; M2L_DERIV_MAX + 1];
        let mut a2 = 0usize;
        while a2 <= max_n - 2 {
            let mut b2 = 0usize;
            while b2 <= max_n - 2 - a2 {
                d2[a2][b2] = -(d0[a2 + 2][b2] + d0[a2][b2 + 2]);
                b2 += 1;
            }
            a2 += 1;
        }

        let mut t = 0usize;
        while t <= l_max {
            let mut u = 0usize;
            while u <= l_max - t {
                let mv0 = comp.v0[t][u];
                if mv0 != 0.0 {
                    let mut a = 0usize;
                    while a <= P_LOC {
                        let len0 = P_LOC + 1 - a;
                        let src_row = &d0[t + a];
                        let dst_row = &mut self.c0[a];
                        let mut b = 0usize;
                        while b < len0 {
                            dst_row[b] += mv0 * src_row[u + b];
                            b += 1;
                        }
                        a += 1;
                    }
                    let mut a1 = 0usize;
                    while a1 < P_LOC {
                        let len1 = P_LOC - a1;
                        let src_row = &d1[t + a1];
                        let dst_row = &mut self.c1[a1];
                        let mut b = 0usize;
                        while b < len1 {
                            dst_row[b] += mv0 * src_row[u + b];
                            b += 1;
                        }
                        a1 += 1;
                    }
                }
                u += 1;
            }
            t += 1;
        }

        let mut t1 = 0usize;
        while t1 < l_max {
            let mut u1 = 0usize;
            while u1 < l_max - t1 {
                let mv1 = comp.v1[t1][u1];
                if mv1 != 0.0 {
                    let mut a = 0usize;
                    while a <= P_LOC {
                        let len0 = P_LOC + 1 - a;
                        let src_row = &d1[t1 + a];
                        let dst_row = &mut self.c0[a];
                        let mut b = 0usize;
                        while b < len0 {
                            dst_row[b] += mv1 * src_row[u1 + b];
                            b += 1;
                        }
                        a += 1;
                    }
                    let mut a1 = 0usize;
                    while a1 < P_LOC {
                        let len1 = P_LOC - a1;
                        let src_row = &d2[t1 + a1];
                        let dst_row = &mut self.c1[a1];
                        let mut b = 0usize;
                        while b < len1 {
                            dst_row[b] += mv1 * src_row[u1 + b];
                            b += 1;
                        }
                        a1 += 1;
                    }
                }
                u1 += 1;
            }
            t1 += 1;
        }
    }

    #[inline]
    pub(crate) fn merge_from(&mut self, other: &Self) {
        if !other.has_any {
            return;
        }
        self.has_any = true;
        for a in 0..=P_LOC {
            let len0 = P_LOC + 1 - a;
            for (d, &s) in self.c0[a][..len0].iter_mut().zip(&other.c0[a][..len0]) {
                *d += s;
            }
        }
        for a in 0..P_LOC {
            let len1 = P_LOC - a;
            for (d, &s) in self.c1[a][..len1].iter_mut().zip(&other.c1[a][..len1]) {
                *d += s;
            }
        }
    }

    pub(crate) fn finish_into(&self, local: &mut LocalExpansion) {
        if !self.has_any {
            return;
        }
        let mut raw = [0.0f64; MULTIPOLE_LEN];
        for a in 0..=P_LOC {
            for b in 0..=(P_LOC - a) {
                raw[hermite_idx(a, b, 0)] = self.c0[a][b];
            }
        }
        for a in 0..P_LOC {
            for b in 0..(P_LOC - a) {
                raw[hermite_idx(a, b, 1)] = self.c1[a][b];
            }
        }
        for c in 2..=P_LOC {
            let rem = P_LOC - c;
            for a in 0..=rem {
                for b in 0..=(rem - a) {
                    raw[hermite_idx(a, b, c)] =
                        -(raw[hermite_idx(a + 2, b, c - 2)] + raw[hermite_idx(a, b + 2, c - 2)]);
                }
            }
        }
        let pref = m2l_prefactors();
        for i in 0..MULTIPOLE_LEN {
            local.coeffs[i] += pref[i] * raw[i];
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LocalExpansion {
    pub(crate) center: [f64; 3],
    pub(crate) coeffs: [f64; MULTIPOLE_LEN],
}

impl LocalExpansion {
    #[inline]
    pub(crate) const fn new(center: [f64; 3]) -> Self {
        Self {
            center,
            coeffs: [0.0; MULTIPOLE_LEN],
        }
    }
}

fn m2l_prefactors() -> &'static [f64; MULTIPOLE_LEN] {
    static PREF: OnceLock<[f64; MULTIPOLE_LEN]> = OnceLock::new();
    PREF.get_or_init(|| {
        let mut out = [0.0f64; MULTIPOLE_LEN];
        for ord in 0..=P_LOC {
            let sgn = if ord % 2 == 0 { 1.0 } else { -1.0 };
            for a in (0..=ord).rev() {
                for b in (0..=(ord - a)).rev() {
                    let c = ord - a - b;
                    out[hermite_idx(a, b, c)] =
                        sgn / (FACTORIAL[a] * FACTORIAL[b] * FACTORIAL[c]);
                }
            }
        }
        out
    })
}

#[cfg(test)]
fn m2l_shift_table() -> &'static [[u16; MULTIPOLE_LEN]; MULTIPOLE_LEN] {
    static SHIFT: OnceLock<Box<[[u16; MULTIPOLE_LEN]; MULTIPOLE_LEN]>> = OnceLock::new();
    SHIFT.get_or_init(|| {
        let mut tab = Box::new([[0u16; MULTIPOLE_LEN]; MULTIPOLE_LEN]);
        for t_ord in 0..=L_MP {
            for t in (0..=t_ord).rev() {
                for u in (0..=(t_ord - t)).rev() {
                    let v = t_ord - t - u;
                    let m_idx = hermite_idx(t, u, v);
                    for a_ord in 0..=P_LOC {
                        for a in (0..=a_ord).rev() {
                            for b in (0..=(a_ord - a)).rev() {
                                let c = a_ord - a - b;
                                let a_idx = hermite_idx(a, b, c);
                                tab[m_idx][a_idx] = hermite_idx(t + a, u + b, v + c) as u16;
                            }
                        }
                    }
                }
            }
        }
        tab
    })
}

/// Packed recurrence step for `idx in 1..455`: `idx1 | (idx2 << 9) | (c2 << 18) | (axis << 22)`.
#[cfg(test)]
fn m2l_rec_steps() -> &'static [u32; M2L_TENSOR_LEN] {
    static STEPS: OnceLock<[u32; M2L_TENSOR_LEN]> = OnceLock::new();
    STEPS.get_or_init(|| {
        let mut out = [0u32; M2L_TENSOR_LEN];
        for ord in 1..=M2L_DERIV_MAX {
            for t in (0..=ord).rev() {
                for u in (0..=(ord - t)).rev() {
                    let v = ord - t - u;
                    let idx = hermite_idx(t, u, v);
                    let (axis, idx1, c2, idx2) = if t > 0 {
                        (
                            0u32,
                            hermite_idx(t - 1, u, v) as u32,
                            (t - 1) as u32,
                            if t > 1 { hermite_idx(t - 2, u, v) as u32 } else { 0 },
                        )
                    } else if u > 0 {
                        (
                            1u32,
                            hermite_idx(0, u - 1, v) as u32,
                            (u - 1) as u32,
                            if u > 1 { hermite_idx(0, u - 2, v) as u32 } else { 0 },
                        )
                    } else {
                        (
                            2u32,
                            hermite_idx(0, 0, v - 1) as u32,
                            (v - 1) as u32,
                            if v > 1 { hermite_idx(0, 0, v - 2) as u32 } else { 0 },
                        )
                    };
                    out[idx] = idx1 | (idx2 << 9) | (c2 << 18) | (axis << 22);
                }
            }
        }
        out
    })
}

#[cfg(test)]
#[inline]
const fn hermite_len_const(l: usize) -> usize {
    (l + 1) * (l + 2) * (l + 3) / 6
}

/// Accumulate arbitrary order-`<= L_MP` multipole moments `(center, max_ord, moments)` into `local`.
#[cfg(test)]
pub(crate) fn m2l_accumulate_moments(
    center: [f64; 3],
    max_ord: Option<u8>,
    moments: &[f64; MULTIPOLE_LEN],
    local: &mut LocalExpansion,
) {
    let Some(max_ord_u8) = max_ord else {
        return;
    };
    let dx = center[0] - local.center[0];
    let dy = center[1] - local.center[1];
    let dz = center[2] - local.center[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    if r2 <= 1.0e-12 {
        return;
    }
    let inv_r = 1.0 / r2.sqrt();
    let u_arr = [dx * inv_r, dy * inv_r, dz * inv_r];

    let l_max = (max_ord_u8 as usize).min(L_MP);
    let max_n = l_max + P_LOC;
    let steps = m2l_rec_steps();

    let mut buf_a = [0.0f64; M2L_TENSOR_LEN];
    let mut buf_b = [0.0f64; M2L_TENSOR_LEN];
    let mut prev_is_a = true;
    buf_a[0] = SEEDS_12[max_n];

    for n in (0..max_n).rev() {
        let ord_lim = max_n - n;
        let level_len = hermite_len_const(ord_lim);
        let (prev, cur): (&[f64; M2L_TENSOR_LEN], &mut [f64; M2L_TENSOR_LEN]) = if prev_is_a {
            (&buf_a, &mut buf_b)
        } else {
            (&buf_b, &mut buf_a)
        };
        cur[0] = SEEDS_12[n];
        for idx in 1..level_len {
            let code = steps[idx];
            let idx1 = (code & 511) as usize;
            let idx2 = ((code >> 9) & 511) as usize;
            let c2 = ((code >> 18) & 15) as f64;
            let ax = (code >> 22) as usize;
            cur[idx] = u_arr[ax] * prev[idx1] + c2 * prev[idx2];
        }
        prev_is_a = !prev_is_a;
    }

    let d_scaled: &mut [f64; M2L_TENSOR_LEN] = if prev_is_a { &mut buf_a } else { &mut buf_b };
    let mut inv_r_pow = inv_r;
    for ord in 0..=max_n {
        let lo = if ord == 0 { 0 } else { hermite_len_const(ord - 1) };
        let hi = hermite_len_const(ord);
        for slot in &mut d_scaled[lo..hi] {
            *slot *= inv_r_pow;
        }
        inv_r_pow *= inv_r;
    }

    let pref = m2l_prefactors();
    if l_max == 0 {
        let m0 = moments[0];
        if m0 != 0.0 {
            for i in 0..MULTIPOLE_LEN {
                local.coeffs[i] += pref[i] * (m0 * d_scaled[i]);
            }
        }
        return;
    }

    let mut raw = [0.0f64; MULTIPOLE_LEN];
    let shift_tab = m2l_shift_table();
    let (_, m_hi) = ord_range(l_max);
    for (m_idx, &mv) in moments[..m_hi].iter().enumerate() {
        if mv == 0.0 {
            continue;
        }
        let row = &shift_tab[m_idx];
        for (dst, &d_idx) in raw.iter_mut().zip(row.iter()) {
            *dst += mv * d_scaled[d_idx as usize];
        }
    }

    for i in 0..MULTIPOLE_LEN {
        local.coeffs[i] += pref[i] * raw[i];
    }
}

/// Accumulate `cluster`'s order-`<= L_MP` multipole field into `local`'s order-`P_LOC` Taylor
/// expansion around `local.center`, matching `eval_multipole_moments_at` / `eval_multipole_node_at`.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn m2l_accumulate(cluster: &Cluster, local: &mut LocalExpansion) {
    let comp = CompressedMoments::from_moments(&cluster.moments, cluster.max_ord);
    let mut raw = LocalRawAccum::new(local.center);
    raw.accumulate_compressed(cluster.center, cluster.max_ord, &comp);
    raw.finish_into(local);
}



/// Evaluate `local`'s order-`P_LOC` Taylor polynomial at target point `p` (Bohr) via nested 3D Horner.
pub(crate) fn l2p(local: &LocalExpansion, p: [f64; 3]) -> f64 {
    let dx = p[0] - local.center[0];
    let dy = p[1] - local.center[1];
    let dz = p[2] - local.center[2];
    let c = &local.coeffs;
    let mut hx = 0.0f64;
    for a in (0..=P_LOC).rev() {
        let b_max = P_LOC - a;
        let mut hy = 0.0f64;
        for b in (0..=b_max).rev() {
            let c_max = b_max - b;
            let mut hz = c[hermite_idx(a, b, c_max)];
            for cc in (0..c_max).rev() {
                hz = hz * dz + c[hermite_idx(a, b, cc)];
            }
            hy = hy * dy + hz;
        }
        hx = hx * dx + hy;
    }
    hx
}

fn norms_local_error_bound(
    center: [f64; 3],
    max_ord: Option<u8>,
    norms: &[f64; L_MP + 1],
    brick_center: [f64; 3],
    brick_radius: f64,
) -> f64 {
    let Some(max_ord_u8) = max_ord else {
        return 0.0;
    };
    if brick_radius <= 0.0 {
        return 0.0;
    }
    let r = dist_3d(center, brick_center);
    if r <= 1.0e-9 || brick_radius >= r {
        return f64::INFINITY;
    }
    let ratio = brick_radius / r;
    let ratio_p1 = ratio.powi((P_LOC + 1) as i32);
    let inv_r = 1.0 / r;
    let l_max = (max_ord_u8 as usize).min(L_MP);

    let mut total = 0.0f64;
    let mut inv_r_pow = inv_r;
    for k in 0..=l_max {
        let nk = norms[k];
        if nk > 0.0 {
            let geom_ratio = ((P_LOC + 2 + k) as f64 / ((P_LOC + 2) as f64)) * ratio;
            if geom_ratio >= 1.0 {
                return f64::INFINITY;
            }
            total += nk * M2L_COMB_FAC[k] * ratio_p1 * inv_r_pow / (1.0 - geom_ratio);
        }
        inv_r_pow *= inv_r;
    }
    total
}

/// Certified upper bound on `|l2p(local, p) - V_multipole(cluster, p)|` for any point `p` within
/// `|p - brick_center| <= brick_radius`, summing exact per-order derivative factors across
/// `k = 0..=max_ord` around `cluster.center`.
#[inline]
pub(crate) fn local_error_bound(
    cluster: &Cluster,
    brick_center: [f64; 3],
    brick_radius: f64,
) -> f64 {
    norms_local_error_bound(
        cluster.center,
        cluster.max_ord,
        &cluster.rot_norms,
        brick_center,
        brick_radius,
    )
}

pub(crate) const MAX_SUB_BRICKS: usize = 8;

/// Stack-allocated subdivision of a `<= 64`-point brick into up to 8 compact sub-bricks (`~8`
/// points each) so well-separated intermediate clusters and bond-cell leaves (`dist >= 3 * (r_sub + rho)`)
/// evaluate via `200 ns` harmonic M2L instead of `64 x 900 ns` direct multipole recurrences.
pub(crate) struct BrickSubPartition {
    pub(crate) n_subs: usize,
    pub(crate) perm: [u8; 64],
    pub(crate) ranges: [(u8, u8); MAX_SUB_BRICKS],
    pub(crate) centers: [[f64; 3]; MAX_SUB_BRICKS],
    pub(crate) radii: [f64; MAX_SUB_BRICKS],
}

impl BrickSubPartition {
    pub(crate) fn build(pts: &[[f64; 3]], enable: bool) -> Self {
        let mut perm = [0u8; 64];
        let m = pts.len().min(64);
        for (i, slot) in perm.iter_mut().enumerate().take(m) {
            *slot = i as u8;
        }
        let mut ranges = [(0u8, 0u8); MAX_SUB_BRICKS];
        let mut centers = [[0.0f64; 3]; MAX_SUB_BRICKS];
        let mut radii = [0.0f64; MAX_SUB_BRICKS];
        if !enable || m < 16 {
            return Self {
                n_subs: 0,
                perm,
                ranges,
                centers,
                radii,
            };
        }

        ranges[0] = (0, m as u8);
        let mut n_subs = 1usize;
        for _ in 0..3 {
            let cur_n = n_subs;
            let mut any_split = false;
            for si in 0..cur_n {
                if n_subs >= MAX_SUB_BRICKS {
                    break;
                }
                let (s_u8, e_u8) = ranges[si];
                let s = s_u8 as usize;
                let e = e_u8 as usize;
                if e - s < 12 {
                    continue;
                }
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                for &pi in &perm[s..e] {
                    let p = pts[pi as usize];
                    for a in 0..3 {
                        lo[a] = lo[a].min(p[a]);
                        hi[a] = hi[a].max(p[a]);
                    }
                }
                let sx = hi[0] - lo[0];
                let sy = hi[1] - lo[1];
                let sz = hi[2] - lo[2];
                let ax = if sx >= sy && sx >= sz {
                    0
                } else if sy >= sz {
                    1
                } else {
                    2
                };
                let mid_off = (e - s) / 2;
                perm[s..e].select_nth_unstable_by(mid_off, |&ia, &ib| {
                    pts[ia as usize][ax]
                        .total_cmp(&pts[ib as usize][ax])
                        .then_with(|| ia.cmp(&ib))
                });
                let mid = (s + mid_off) as u8;
                ranges[si] = (s_u8, mid);
                ranges[n_subs] = (mid, e_u8);
                n_subs += 1;
                any_split = true;
            }
            if !any_split {
                break;
            }
        }

        for si in 0..n_subs {
            let (s, e) = (ranges[si].0 as usize, ranges[si].1 as usize);
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for &pi in &perm[s..e] {
                let p = pts[pi as usize];
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
            let c = [
                0.5 * (lo[0] + hi[0]),
                0.5 * (lo[1] + hi[1]),
                0.5 * (lo[2] + hi[2]),
            ];
            let mut mr2 = 0.0f64;
            for &pi in &perm[s..e] {
                let p = pts[pi as usize];
                let dx = p[0] - c[0];
                let dy = p[1] - c[1];
                let dz = p[2] - c[2];
                mr2 = mr2.max(dx * dx + dy * dy + dz * dz);
            }
            centers[si] = c;
            radii[si] = mr2.sqrt() + 2.0e-5;
        }

        Self {
            n_subs,
            perm,
            ranges,
            centers,
            radii,
        }
    }

    #[inline]
    pub(crate) fn make_raws(&self) -> [LocalRawAccum; MAX_SUB_BRICKS] {
        std::array::from_fn(|si| LocalRawAccum::new(self.centers[si]))
    }

    #[inline]
    pub(crate) fn sub_indices(&self, si: usize) -> &[u8] {
        let (s, e) = self.ranges[si];
        &self.perm[s as usize..e as usize]
    }
}

/// Compute brick AABB center and true active-point bounding radius (`max |p - center| + 2e-5`).
#[inline]
pub(crate) fn point_brick_center_and_radius(
    pts: &[[f64; 3]],
    brick_lo: [f64; 3],
    brick_hi: [f64; 3],
) -> ([f64; 3], f64) {
    let center = [
        0.5 * (brick_lo[0] + brick_hi[0]),
        0.5 * (brick_lo[1] + brick_hi[1]),
        0.5 * (brick_lo[2] + brick_hi[2]),
    ];
    let mut max_r2 = 0.0f64;
    for p in pts {
        let dx = p[0] - center[0];
        let dy = p[1] - center[1];
        let dz = p[2] - center[2];
        max_r2 = max_r2.max(dx * dx + dy * dy + dz * dz);
    }
    let radius = if pts.is_empty() {
        0.0
    } else {
        max_r2.sqrt() + 2.0e-5
    };
    (center, radius)
}

#[inline]
pub(crate) fn cluster_m2l_budget(cluster: &Cluster, total_budget: f64) -> f64 {
    M2L_BUDGET_SHARE * cluster.m2l_weight_share * total_budget
}

/// Return `true` when an accepted far cluster satisfies both the `LOCAL_KAPPA` geometric
/// separation gate and its moment-proportional share of the `0.25 * total_budget` M2L budget.
#[inline]
pub(crate) fn cluster_is_m2l_eligible(
    cluster: &Cluster,
    brick_center: [f64; 3],
    brick_radius: f64,
    total_budget: f64,
) -> bool {
    if cluster.max_ord.is_none() || total_budget <= 0.0 || !cluster.r_far.is_finite() {
        return false;
    }
    let dist = dist_3d(cluster.center, brick_center);
    if dist < LOCAL_KAPPA * (brick_radius + cluster.rho) {
        return false;
    }
    local_error_bound(cluster, brick_center, brick_radius)
        <= cluster_m2l_budget(cluster, total_budget)
}

/// Return `true` when a rejected-cluster far `MultipoleNode` leaf (`max_ord >= 3`, `brick_len >= 16`,
/// `d_min >= 1.04 * r_far`) satisfies both `LOCAL_KAPPA` separation and its certified M2L budget.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn node_is_m2l_eligible(
    node: &MultipoleNode,
    node_rot_norms: &[f64; L_MP + 1],
    brick_len: usize,
    d_min: f64,
    r_far: f64,
    node_weight_share: f64,
    brick_center: [f64; 3],
    brick_radius: f64,
    total_budget: f64,
) -> bool {
    if brick_len < 4 || !node.max_ord.is_some_and(|o| o >= 3) || total_budget <= 0.0 || !r_far.is_finite() {
        return false;
    }
    let leaf_share = if d_min >= 1.091 * r_far {
        0.50
    } else if d_min >= LEAF_M2L_RFAR_FACTOR * r_far {
        M2L_BUDGET_SHARE
    } else {
        return false;
    };
    let dist = dist_3d(node.center, brick_center);
    if dist < LOCAL_KAPPA * (brick_radius + node.rho) {
        return false;
    }
    let budget = leaf_share * node_weight_share * total_budget;
    norms_local_error_bound(
        node.center,
        node.max_ord,
        node_rot_norms,
        brick_center,
        brick_radius,
    ) <= budget
}

#[inline]
fn aabb_max_distance(p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> f64 {
    let dx = (hi[0] - p[0]).abs().max((lo[0] - p[0]).abs());
    let dy = (hi[1] - p[1]).abs().max((lo[1] - p[1]).abs());
    let dz = (hi[2] - p[2]).abs().max((lo[2] - p[2]).abs());
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Populate per-cluster and per-node certified interval-bound metadata on `tree` so each brick can
/// compute a rigorous pointwise lower bound `|V_exact(p)| >= v_lb` in `O(visited tree nodes)`.
pub(crate) fn populate_tree_v_bounds(
    tree: &mut EspClusterTree,
    nodes: &[MultipoleNode],
    pairs: &[HermitePair],
    term_index: &[u16],
    term_weight: &[f64],
    acc: ScreeningAccuracy,
    n_active: usize,
) {
    use crate::chem::esp_multipole::node_coarse_penetration_error_at_t;

    if nodes.is_empty() || acc == ScreeningAccuracy::Exact {
        tree.cluster_comp_moments.clear();
        tree.node_comp_moments.clear();
        tree.cluster_v_bounds.clear();
        tree.node_v_bounds.clear();
        return;
    }
    tree.cluster_comp_moments = tree
        .clusters
        .iter()
        .map(|cl| CompressedMoments::from_moments(&cl.moments, cl.max_ord))
        .collect();
    tree.node_comp_moments = nodes
        .iter()
        .map(|nd| CompressedMoments::from_moments(&nd.moments, nd.max_ord))
        .collect();

    let mut g_half = [0.0f64; 13];
    g_half[0] = 1.0;
    g_half[1] = 1.0 / PI.sqrt();
    for k in 2..=12 {
        g_half[k] = 0.5 * ((k - 1) as f64) * g_half[k - 2];
    }

    let sigma =
        screening_budget(acc, ProbeKind::Esp) / (n_active.max(nodes.len()).max(1) as f64);

    tree.cluster_v_bounds.clear();
    tree.cluster_v_bounds.reserve(tree.clusters.len());
    for cl in &tree.clusters {
        let norms = compute_rotational_norms(&cl.moments);
        let d_ref = (cl.r_far as f64).max(1.0e-6);
        let mut d_pow = 1.0f64;
        let mut c2 = 0.0f64;
        let l_cap = cl.max_ord.map_or(0, usize::from).min(L_MP);
        for (k, &nk) in norms.iter().enumerate().take(l_cap + 1).skip(1) {
            if nk > 0.0 {
                c2 += nk * FACTORIAL[k] / d_pow;
            }
            if d_ref.is_finite() {
                d_pow *= d_ref;
            }
        }
        let err = 1.75 * (cl.leaf_count as f64) * sigma;
        tree.cluster_v_bounds
            .push([f64_to_f32_up(c2), f64_to_f32_up(err)]);
    }

    tree.node_v_bounds.clear();
    tree.node_v_bounds.reserve(nodes.len());
    for nd in nodes {
        let has_pairs = nd.tier_ranges.iter().any(|&(s, e)| s < e);
        if nd.nuc_charge == 0.0 && !has_pairs {
            tree.node_v_bounds.push([-1.0; 8]);
            continue;
        }
        let mut neg_sup = 0.0f64;
        let mut pos_sup = 0.0f64;
        for &(ts, te) in &nd.tier_ranges {
            for pr in &pairs[ts as usize..te as usize] {
                let two_sg = 2.0 * pr.gamma.max(1.0e-30).sqrt();
                let mut pow_2sg = [1.0f64; 13];
                for k in 1..=pr.l_sum.min(12) {
                    pow_2sg[k] = pow_2sg[k - 1] * two_sg;
                }
                let s = pr.term_start as usize;
                let e = s + pr.term_count as usize;
                for (&idx, &w) in term_index[s..e].iter().zip(&term_weight[s..e]) {
                    if w == 0.0 {
                        continue;
                    }
                    let ord = (hermite_ord_u16(idx) as usize).min(12);
                    let sup = w.abs() * pow_2sg[ord] * g_half[ord];
                    if ord == 0 {
                        if w > 0.0 {
                            neg_sup += sup;
                        } else {
                            pos_sup += sup;
                        }
                    } else {
                        neg_sup += sup;
                        pos_sup += sup;
                    }
                }
            }
        }

        let max_active_ord = nd
            .ord_weight
            .iter()
            .enumerate()
            .rev()
            .find(|&(_, &w)| w > 0.0)
            .map(|(o, _)| o);
        let invalid = nd.c_shift.is_infinite()
            || nd.gamma_min.is_nan()
            || nd.gamma_min <= 0.0
            || (has_pairs && max_active_ord.is_none() && nd.gamma_min.is_finite());

        if invalid {
            tree.node_v_bounds.push([
                f32::INFINITY,
                0.0,
                f64_to_f32_up(neg_sup),
                f64_to_f32_up(pos_sup),
                0.0,
                0.0,
                0.0,
                0.0,
            ]);
            continue;
        }

        let r_min_nuc = if nd.nuc_charge != 0.0 { 1.0e-4 } else { 0.0 };
        let high_floor = if nd.c_high > 0.0 { 1.0 } else { 0.0 };
        let rho_up = f64_to_f32_up(nd.rho);
        let (r_pen_min, half_gamma_down, a_pen_up) = if nd.gamma_min.is_finite() {
            if let Some(l_max) = max_active_ord {
                let t_min = ((l_max as f64) - 0.5).max(1.5);
                let p_tmin = node_coarse_penetration_error_at_t(
                    &nd.ord_weight,
                    l_max,
                    nd.gamma_min,
                    t_min,
                );
                let hg = ((0.5 * nd.gamma_min) as f32 * (1.0 - 4.0 * f32::EPSILON)).max(0.0);
                let ap = f64_to_f32_up(p_tmin * (0.5 * t_min).exp());
                ((t_min / nd.gamma_min).sqrt(), hg, ap)
            } else {
                (0.0, 0.0, 0.0)
            }
        } else {
            (0.0, 0.0, 0.0)
        };
        let r_min_valid =
            f64_to_f32_up(((rho_up as f64) + r_pen_min.max(high_floor).max(1.0e-4)).max(r_min_nuc));

        let norms = compute_rotational_norms(&nd.moments);
        let d_ref = (r_min_valid as f64).max(1.0e-6);
        let mut d_pow = 1.0f64;
        let mut c2 = 0.0f64;
        let l_cap = nd.max_ord.map_or(0, usize::from).min(L_MP);
        for (k, &nk) in norms.iter().enumerate().take(l_cap + 1).skip(1) {
            if nk > 0.0 {
                c2 += nk * FACTORIAL[k] / d_pow;
            }
            if d_ref.is_finite() {
                d_pow *= d_ref;
            }
        }
        let c_rem_up = f64_to_f32_up(nd.c_shift + nd.c_high);
        tree.node_v_bounds.push([
            r_min_valid,
            f64_to_f32_up(c2),
            f64_to_f32_up(neg_sup),
            f64_to_f32_up(pos_sup),
            rho_up,
            half_gamma_down,
            a_pen_up,
            c_rem_up,
        ]);
    }
}

/// Certified pointwise lower bound `v_lb >= 0` such that `|V_exact(p)| >= v_lb` for every point
/// `p` inside `[brick_lo, brick_hi]`, evaluated in `O(visited tree nodes)` via stackless DFS.
pub(crate) fn certified_brick_v_lower_bound(
    tree: &EspClusterTree,
    nodes: &[MultipoleNode],
    brick_lo: [f64; 3],
    brick_hi: [f64; 3],
) -> f64 {
    if tree.cluster_v_bounds.len() != tree.clusters.len()
        || tree.node_v_bounds.len() != nodes.len()
    {
        return 0.0;
    }
    let mut v_lo_sum = 0.0f64;
    let mut v_hi_sum = 0.0f64;

    let accum_leaf = |nid: usize, v_lo: &mut f64, v_hi: &mut f64| {
        let nb = tree.node_v_bounds[nid];
        if nb[0] < 0.0 {
            return;
        }
        let nd = &nodes[nid];
        let r_min_v = nb[0] as f64;
        let d_min = aabb_min_distance(nd.center, brick_lo, brick_hi);
        let d_max = aabb_max_distance(nd.center, brick_lo, brick_hi)
            .max(d_min)
            .max(1.0e-6);

        let mut near_lo = -(nb[2] as f64);
        let mut near_hi = nb[3] as f64;
        let z = nd.nuc_charge;
        if z > 0.0 {
            if d_min > 1.0e-6 {
                near_lo += z / d_max;
                near_hi += z / d_min;
            } else {
                near_hi = f64::INFINITY;
            }
        } else if z < 0.0 {
            if d_min > 1.0e-6 {
                near_lo += z / d_min;
                near_hi += z / d_max;
            } else {
                near_lo = f64::NEG_INFINITY;
            }
        }

        if r_min_v.is_finite() && d_min >= r_min_v {
            let d_min_pos = d_min.max(1.0e-6);
            let r_eff = (d_min - (nb[4] as f64)).max(1.0e-6);
            let r_eff2 = r_eff * r_eff;
            let r_eff4 = r_eff2 * r_eff2;
            let r_eff8 = r_eff4 * r_eff4;
            let pen_err = (nb[6] as f64) * (-(nb[5] as f64) * r_eff2).exp();
            let mp_err = (nb[7] as f64) / r_eff8;
            let rem = (nb[1] as f64) / (d_min_pos * d_min_pos) + pen_err + mp_err;
            let q0 = nd.moments[0];
            let (mp_lo, mp_hi) = if q0 >= 0.0 {
                (q0 / d_max - rem, q0 / d_min_pos + rem)
            } else {
                (q0 / d_min_pos - rem, q0 / d_max + rem)
            };
            *v_lo += mp_lo.max(near_lo);
            *v_hi += mp_hi.min(near_hi);
        } else {
            *v_lo += near_lo;
            *v_hi += near_hi;
        }
    };

    let mut idx = 0usize;
    let n = tree.clusters.len();
    while idx < n {
        let cl = &tree.clusters[idx];
        let rf = cl.r_far as f64;
        let d_min = aabb_min_distance(cl.center, brick_lo, brick_hi);
        if rf.is_finite() && d_min >= rf {
            let d_min_pos = d_min.max(1.0e-6);
            let d_max = aabb_max_distance(cl.center, brick_lo, brick_hi).max(d_min_pos);
            let q0 = cl.moments[0];
            let cb = tree.cluster_v_bounds[idx];
            let rem = (cb[0] as f64) / (d_min_pos * d_min_pos) + (cb[1] as f64);
            if q0 >= 0.0 {
                v_lo_sum += q0 / d_max - rem;
                v_hi_sum += q0 / d_min_pos + rem;
            } else {
                v_lo_sum += q0 / d_min_pos - rem;
                v_hi_sum += q0 / d_max + rem;
            }
            idx = (cl.escape as usize).max(idx + 1);
        } else if cl.is_leaf {
            let s = cl.first_leaf as usize;
            let e = s + cl.leaf_count as usize;
            for &nid in &tree.leaf_nodes[s..e] {
                accum_leaf(nid as usize, &mut v_lo_sum, &mut v_hi_sum);
            }
            idx += 1;
        } else {
            idx += 1;
        }
    }
    for &nid in &tree.direct_nodes {
        accum_leaf(nid as usize, &mut v_lo_sum, &mut v_hi_sum);
    }

    v_lo_sum.max(-v_hi_sum).max(0.0)
}

/// Precompute conservative `f32` GPU M2L metadata `([rho_up, nb0, nb1, nb2], [nb3, nb4, nb5, nb6])`
/// where `nb_k = ||M||_k * ((P_LOC + 1 + k)! / (P_LOC + 1)!) / cluster_m2l_budget(cluster, total_budget)`.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn cluster_gpu_m2l_meta(
    cluster: &Cluster,
    total_budget: f64,
) -> ([f32; 4], [f32; 4]) {
    let Some(max_ord_u8) = cluster.max_ord else {
        return ([f32::INFINITY, f32::INFINITY, 0.0, 0.0], [0.0; 4]);
    };
    if !cluster.r_far.is_finite() || total_budget <= 0.0 {
        return ([f32::INFINITY, f32::INFINITY, 0.0, 0.0], [0.0; 4]);
    }
    let budget = cluster_m2l_budget(cluster, total_budget).max(1.0e-30);
    let rho_up = f64_to_f32_up(cluster.rho);
    let l_max = (max_ord_u8 as usize).min(L_MP);
    let norms = &cluster.rot_norms;
    let mut nb = [0.0f32; L_MP + 1];
    for (k, slot) in nb.iter_mut().enumerate().take(l_max + 1) {
        let nk = norms[k];
        if nk > 0.0 {
            let ratio_scale = 16.0 / ((16 - k) as f64);
            *slot = f64_to_f32_up((nk * M2L_COMB_FAC[k] * ratio_scale) / budget);
        }
    }
    ([rho_up, nb[0], nb[1], nb[2]], [nb[3], nb[4], nb[5], nb[6]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::Atom;
    use crate::chem::basis::{
        DensityMatrix, OrbitalOccupationKind, Shell, ShellConvention, Wavefunction,
    };
    use crate::chem::esp::EspEvaluator;
    use crate::chem::esp_multipole::{
        MultipoleNode, compute_max_ord, eval_multipole_moments_at, eval_multipole_node_at,
    };
    use crate::chem::screening::ScreeningAccuracy;

    fn next_u64(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    fn next_f64(state: &mut u64) -> f64 {
        ((next_u64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn make_dummy_node(center: [f64; 3], moments: [f64; MULTIPOLE_LEN]) -> MultipoleNode {
        MultipoleNode {
            center,
            rho: 0.0,
            gamma_min: 1.0,
            nuc_charge: 0.0,
            moments,
            max_ord: compute_max_ord(&moments),
            c_shift: 0.0,
            c_high: 0.0,
            ord_weight: [0.0; 13],
            tier_ranges: [(0, 0); 4],
        }
    }

    #[test]
    fn harmonic_compressed_m2l_matches_reference() {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        for l_max in 0..=L_MP {
            for _ in 0..32 {
                let mut moments = [0.0f64; MULTIPOLE_LEN];
                let (_, hi) = ord_range(l_max);
                for slot in &mut moments[..hi] {
                    *slot = (next_f64(&mut seed) - 0.5) * 3.0;
                }
                let max_ord = compute_max_ord(&moments);
                let src_center = [
                    (next_f64(&mut seed) - 0.5) * 6.0,
                    (next_f64(&mut seed) - 0.5) * 6.0,
                    (next_f64(&mut seed) - 0.5) * 6.0,
                ];
                let dst_center = [
                    src_center[0] + 4.5 + next_f64(&mut seed) * 4.0,
                    src_center[1] - 3.5 - next_f64(&mut seed) * 3.0,
                    src_center[2] + 2.5 + next_f64(&mut seed) * 5.0,
                ];
                let mut ref_loc = LocalExpansion::new(dst_center);
                m2l_accumulate_moments(src_center, max_ord, &moments, &mut ref_loc);

                let comp = CompressedMoments::from_moments(&moments, max_ord);
                let mut raw = LocalRawAccum::new(dst_center);
                raw.accumulate_compressed(src_center, max_ord, &comp);
                let mut fast_loc = LocalExpansion::new(dst_center);
                raw.finish_into(&mut fast_loc);

                for idx in 0..MULTIPOLE_LEN {
                    let diff = (ref_loc.coeffs[idx] - fast_loc.coeffs[idx]).abs();
                    let scale = ref_loc.coeffs[idx].abs().max(1.0e-12);
                    assert!(
                        diff <= 1.0e-10 * scale,
                        "l_max={l_max} coeff {idx}: ref={:.6e}, fast={:.6e}, diff={diff:.3e}",
                        ref_loc.coeffs[idx],
                        fast_loc.coeffs[idx],
                    );
                }
            }
        }
    }

    #[test]
    fn l2p_matches_direct_multipole_within_bound() {
        let mut seed = 0x5EED_CAFE_2027_0402_u64;
        for trial in 0..512 {
            let brick_center = [
                (next_f64(&mut seed) - 0.5) * 8.0,
                (next_f64(&mut seed) - 0.5) * 8.0,
                (next_f64(&mut seed) - 0.5) * 8.0,
            ];
            let brick_radius = 0.15 + next_f64(&mut seed) * 1.15;
            let n_clusters = 1 + (trial % 4);
            let mut local = LocalExpansion::new(brick_center);
            let mut nodes_and_clusters: Vec<(MultipoleNode, Cluster)> =
                Vec::with_capacity(n_clusters);
            let mut total_bound = 0.0f64;

            for _ in 0..n_clusters {
                let l_max = (next_u64(&mut seed) as usize) % (L_MP + 1);
                let rho = if trial % 2 == 0 {
                    0.0
                } else {
                    next_f64(&mut seed) * 2.2
                };
                let min_dist = LOCAL_KAPPA * (brick_radius + rho);
                let dist = min_dist + 0.05 + next_f64(&mut seed) * 6.0;
                let cos_th = 2.0 * next_f64(&mut seed) - 1.0;
                let sin_th = (1.0 - cos_th * cos_th).max(0.0).sqrt();
                let phi = 2.0 * std::f64::consts::PI * next_f64(&mut seed);
                let cl_center = [
                    brick_center[0] + dist * sin_th * phi.cos(),
                    brick_center[1] + dist * sin_th * phi.sin(),
                    brick_center[2] + dist * cos_th,
                ];

                let mut moments = [0.0f64; MULTIPOLE_LEN];
                let (_, hi) = ord_range(l_max);
                for slot in &mut moments[..hi] {
                    *slot = (next_f64(&mut seed) - 0.5) * 4.0;
                }
                let (lo_l, _) = ord_range(l_max);
                if moments[lo_l].abs() < 0.25 {
                    moments[lo_l] = 0.75;
                }

                let node = make_dummy_node(cl_center, moments);
                let cluster = Cluster {
                    cluster_idx: 0,
                    center: cl_center,
                    rho,
                    r_far: 1.0,
                    moments,
                    rot_norms: compute_rotational_norms(&moments),
                    max_ord: node.max_ord,
                    m2l_weight_share: 1.0,
                    first_leaf: 0,
                    leaf_count: 1,
                    escape: 1,
                    is_leaf: true,
                };
                let bnd = local_error_bound(&cluster, brick_center, brick_radius);
                assert!(
                    bnd.is_finite() && bnd > 0.0,
                    "trial {trial}: expected positive finite local_error_bound, got {bnd}"
                );
                total_bound += bnd;
                m2l_accumulate(&cluster, &mut local);
                nodes_and_clusters.push((node, cluster));
            }

            for pt_k in 0..4 {
                let r_pt = brick_radius * (0.25 * (pt_k as f64 + 1.0));
                let cos_t = 2.0 * next_f64(&mut seed) - 1.0;
                let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
                let ph = 2.0 * std::f64::consts::PI * next_f64(&mut seed);
                let p = [
                    brick_center[0] + r_pt * sin_t * ph.cos(),
                    brick_center[1] + r_pt * sin_t * ph.sin(),
                    brick_center[2] + r_pt * cos_t,
                ];
                let approx = l2p(&local, p);
                let direct_nodes: f64 = nodes_and_clusters
                    .iter()
                    .map(|(nd, _)| eval_multipole_node_at(nd, p))
                    .sum();
                let direct_clusters: f64 = nodes_and_clusters
                    .iter()
                    .map(|(_, cl)| eval_multipole_moments_at(cl.center, cl.max_ord, &cl.moments, p))
                    .sum();
                assert!((direct_nodes - direct_clusters).abs() <= 1.0e-14);
                let err = (approx - direct_nodes).abs();
                assert!(
                    err <= total_bound + 1.0e-13,
                    "trial {trial} pt {pt_k}: |l2p - direct| = {err:.6e} > bound {total_bound:.6e} \
                     (approx={approx:.6e}, direct={direct_nodes:.6e})"
                );
            }
        }
    }

    #[test]
    fn local_expansion_skipped_when_not_separated() {
        let mut atoms = Vec::new();
        let mut coords = Vec::new();
        let mut charges = Vec::new();
        let mut shells = Vec::new();
        for ix in 0..4 {
            for iy in 0..4 {
                for iz in 0..4 {
                    let p = [ix as f64 * 5.5, iy as f64 * 5.5, iz as f64 * 5.5];
                    atoms.push(Atom {
                        s: "C".into(),
                        p: [p[0] as f32, p[1] as f32, p[2] as f32],
                    });
                    coords.push(p);
                    charges.push(6.0);
                    shells.push(Shell::new(
                        p,
                        0,
                        true,
                        ShellConvention::Fchk,
                        vec![12.0, 2.5],
                        &[0.6, 0.4],
                        true,
                        true,
                    ));
                    shells.push(Shell::new(
                        p,
                        1,
                        true,
                        ShellConvention::Fchk,
                        vec![1.8],
                        &[1.0],
                        true,
                        true,
                    ));
                }
            }
        }
        let nbf: usize = shells.iter().map(Shell::nbf).sum();
        let mut dm = vec![0.0f64; nbf * (nbf + 1) / 2];
        for i in 0..nbf {
            dm[i * (i + 1) / 2 + i] = 1.5;
        }
        let wf = Wavefunction {
            atoms,
            coords_bohr: coords,
            nuclear_charges: charges,
            shells,
            nbf,
            n_alpha: 64,
            n_beta: 64,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: vec![DensityMatrix {
                label: "Total SCF Density".into(),
                is_spin: false,
                lower_tri: dm,
            }],
        };
        let eval = EspEvaluator::new(&wf, &wf.densities[0].lower_tri);
        let tree = eval.cluster_tree(ScreeningAccuracy::Standard);
        assert!(
            tree.clusters.len() > 1,
            "expected multi-cluster tree for 64-atom lattice"
        );

        let root = &tree.clusters[0];
        let brick_radius = 0.8;
        let inside_center = [root.center[0] + 0.5 * root.rho, root.center[1], root.center[2]];
        let boundary_inside_center = [
            root.center[0] + LOCAL_KAPPA * (brick_radius + root.rho) * 0.98,
            root.center[1],
            root.center[2],
        ];
        assert!(
            !cluster_is_m2l_eligible(root, inside_center, brick_radius, 1.0),
            "brick inside cluster bounding sphere must skip M2L"
        );
        assert!(
            !cluster_is_m2l_eligible(root, boundary_inside_center, brick_radius, 1.0),
            "brick at 0.98 * LOCAL_KAPPA * (r_b + rho) must skip M2L"
        );

        let mut straddling_brick = Vec::with_capacity(64);
        for ix in 0..4 {
            for iy in 0..4 {
                for iz in 0..4 {
                    straddling_brick.push([
                        ix as f64 * 5.5,
                        iy as f64 * 5.5,
                        iz as f64 * 5.5,
                    ]);
                }
            }
        }
        assert_eq!(
            eval.count_brick_m2l_evals(&straddling_brick, ScreeningAccuracy::Standard),
            0,
            "brick straddling cluster bounding spheres must perform 0 M2L accumulations"
        );

        let mut separated_brick = Vec::with_capacity(64);
        for ix in 0..4 {
            for iy in 0..4 {
                for iz in 0..4 {
                    separated_brick.push([
                        65.0 + ix as f64 * 0.2,
                        65.0 + iy as f64 * 0.2,
                        65.0 + iz as f64 * 0.2,
                    ]);
                }
            }
        }
        let m2l_far = eval.count_brick_m2l_evals(&separated_brick, ScreeningAccuracy::Standard);
        assert!(
            m2l_far > 0,
            "well-separated compact brick must trigger M2L local expansion, got 0"
        );
    }

    #[test]
    fn certified_brick_v_lower_bound_never_exceeds_exact_potential() {
        let mut atoms = Vec::with_capacity(16);
        let mut coords = Vec::with_capacity(16);
        let mut charges = Vec::with_capacity(16);
        let mut shells = Vec::with_capacity(32);
        for idx in 0..16 {
            let p = [
                (idx % 4) as f64 * 2.5,
                ((idx / 4) % 2) as f64 * 2.5,
                (idx / 8) as f64 * 2.5,
            ];
            let z = if idx % 3 == 0 { 8.0 } else { 6.0 };
            atoms.push(Atom {
                s: if z > 7.0 { "O".into() } else { "C".into() },
                p: [p[0] as f32, p[1] as f32, p[2] as f32],
            });
            coords.push(p);
            charges.push(z);
            shells.push(Shell::new(
                p,
                0,
                true,
                ShellConvention::Fchk,
                vec![4.5, 0.35],
                &[0.55, 0.45],
                true,
                true,
            ));
            shells.push(Shell::new(
                p,
                1,
                true,
                ShellConvention::Fchk,
                vec![0.8],
                &[1.0],
                true,
                true,
            ));
        }
        let nbf: usize = shells.iter().map(Shell::nbf).sum();
        let mut tri = vec![0.0f64; nbf * (nbf + 1) / 2];
        for mu in 0..nbf {
            let row = mu * (mu + 1) / 2;
            tri[row + mu] = 0.55;
            for nu in 0..mu {
                let sign = if (mu + nu) % 2 == 0 { 1.0 } else { -1.0 };
                tri[row + nu] = sign * 0.08 / (1.0 + (mu - nu) as f64);
            }
        }
        let wf = Wavefunction {
            atoms,
            coords_bohr: coords.clone(),
            nuclear_charges: charges,
            shells,
            nbf,
            n_alpha: 16,
            n_beta: 16,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: vec![DensityMatrix {
                label: "Total SCF Density".into(),
                is_spin: false,
                lower_tri: tri,
            }],
        };
        let eval = EspEvaluator::new(&wf, &wf.densities[0].lower_tri);
        let tree = eval.cluster_tree(ScreeningAccuracy::Standard);

        // Test bricks overlapping a nucleus (`d_min == 0`), near-shell bricks, and far-field bricks.
        let test_origins = [
            [-0.1, -0.1, -0.1],
            [1.1, 1.1, 1.1],
            [9.5, 4.5, 4.5],
            [18.0, 14.0, 12.0],
            [-12.0, -8.0, 15.0],
        ];
        let mut saw_positive = false;
        for (bi, &orig) in test_origins.iter().enumerate() {
            let lo = orig;
            let hi = [orig[0] + 0.9, orig[1] + 0.9, orig[2] + 0.9];
            let v_lb = certified_brick_v_lower_bound(&tree, &eval.multipole.nodes, lo, hi);
            if v_lb > 1.0 {
                saw_positive = true;
            }
            for ix in 0..=2 {
                for iy in 0..=2 {
                    for iz in 0..=2 {
                        let p = [
                            lo[0] + 0.45 * (ix as f64),
                            lo[1] + 0.45 * (iy as f64),
                            lo[2] + 0.45 * (iz as f64),
                        ];
                        let v_ex = eval.eval_point_exact(p).abs();
                        assert!(
                            v_lb <= v_ex + 1.0e-5,
                            "brick {bi} pt {p:?}: certified v_lb={v_lb:.6e} exceeded |V_exact|={v_ex:.6e}"
                        );
                    }
                }
            }
        }
        assert!(
            saw_positive,
            "expected positive certified v_lb on net-charged far bricks"
        );
    }

    #[test]
    fn pure_nuclear_tree_v_bounds_use_all_node_budget_denominator() {
        let n_charges = 128usize;
        let mut atoms = Vec::with_capacity(n_charges);
        let mut coords = Vec::with_capacity(n_charges);
        let mut charges = Vec::with_capacity(n_charges);
        for i in 0..n_charges {
            let p = [
                (i % 4) as f64 * 0.25,
                ((i / 4) % 4) as f64 * 0.25,
                (i / 16) as f64 * 0.25,
            ];
            atoms.push(Atom {
                s: "H".into(),
                p: [p[0] as f32, p[1] as f32, p[2] as f32],
            });
            coords.push(p);
            charges.push(0.002);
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
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: Vec::new(),
        };
        let eval = EspEvaluator::new(&wf, &[]);
        assert_eq!(eval.multipole.n_active_approx, 1);
        assert_eq!(eval.multipole.nodes.len(), n_charges);

        let tree = eval.cluster_tree(ScreeningAccuracy::Fast);
        let lo = [20.0, 0.0, 0.0];
        let hi = [20.5, 0.5, 0.5];
        let v_lb = certified_brick_v_lower_bound(&tree, &eval.multipole.nodes, lo, hi);
        for ix in 0..=1 {
            for iy in 0..=1 {
                for iz in 0..=1 {
                    let p = [
                        lo[0] + 0.5 * (ix as f64),
                        lo[1] + 0.5 * (iy as f64),
                        lo[2] + 0.5 * (iz as f64),
                    ];
                    let v_ex = eval.eval_point_exact(p).abs();
                    assert!(
                        v_lb <= v_ex + 1.0e-5,
                        "certified v_lb={v_lb:.6e} exceeded |V_exact|={v_ex:.6e} at {p:?}"
                    );
                }
            }
        }
        assert!(
            v_lb > 0.010,
            "pure-nuclear cluster v_lb must divide sigma by all-node count (got v_lb={v_lb:.6e})"
        );
    }
}
