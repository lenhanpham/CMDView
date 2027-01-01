//! Depth-first multipole cluster tree (`L_mp = 6`) with M2M moment shifts, harmonic Laplacian
//! detracing, Bernstein-certified spherical order-7 remainder bounds, and stackless `escape`
//! traversal for sub-linear far-field ESP evaluation.

use crate::chem::esp::{FACTORIAL, hermite_idx};
use crate::chem::esp_local::CompressedMoments;
use crate::chem::esp_multipole::{
    L_MP, MULTIPOLE_LEN, MultipoleNode, T_CUT, T_MIN_PENETRATION, compute_max_ord, dist_3d,
    node_penetration_error_at_t, ord_range,
};
use crate::chem::probes::ProbeKind;
use crate::chem::screening::{
    ScreeningAccuracy, aabb_min_distance, f64_to_f32_up, screening_budget,
};
use std::sync::OnceLock;

pub(crate) const TREE_LEAF_MAX: usize = 4;

const ORD7_LEN: usize = 36;
const ORD8_LEN: usize = 45;
const T7_HEMI_DIRS: usize = 400;
/// Certified Bernstein trigonometric-polynomial covering factors on `S^2` for degrees `N = 7, 8`
/// sampled on 400 upper-hemisphere Fibonacci directions (800 antipodal directions by parity
/// `|P_N(-u)| == |P_N(u)|`, covering radius `theta_max = 0.1019` rad:
/// `N = 7`: `1 / (1 - 24.5 * theta_max^2) = 1.3408 <= 1.36`;
/// `N = 8`: `1 / (1 - 32.0 * theta_max^2) = 1.4977 <= 1.52`).
const BERNSTEIN_ORD7_SAFETY: f64 = 1.36;
const BERNSTEIN_ORD8_SAFETY: f64 = 1.52;
/// Cauchy-Schwarz rotational upper-bound ratios `max_{|u|=1} ||T_k(u)||_w / k!` for `k = 0..=6`.
const ROT_L2_SCALE: [f64; L_MP + 1] = [1.0, 1.0, 1.23, 1.09, 1.18, 1.06, 1.12];

#[derive(Clone, Debug)]
pub(crate) struct Cluster {
    pub(crate) cluster_idx: u32,
    pub(crate) center: [f64; 3],
    pub(crate) rho: f64,
    pub(crate) r_far: f32,
    pub(crate) moments: [f64; MULTIPOLE_LEN],
    pub(crate) rot_norms: [f64; L_MP + 1],
    pub(crate) max_ord: Option<u8>,
    pub(crate) m2l_weight_share: f64,
    pub(crate) first_leaf: u32,
    pub(crate) leaf_count: u32,
    pub(crate) escape: u32,
    pub(crate) is_leaf: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct EspClusterTree {
    pub(crate) clusters: Vec<Cluster>,
    pub(crate) leaf_nodes: Vec<u32>,
    pub(crate) direct_nodes: Vec<u32>,
    pub(crate) node_m2l_shares: Vec<f64>,
    pub(crate) node_rot_norms: Vec<[f64; L_MP + 1]>,
    pub(crate) cluster_comp_moments: Vec<CompressedMoments>,
    pub(crate) node_comp_moments: Vec<CompressedMoments>,
    pub(crate) cluster_v_bounds: Vec<[f32; 2]>,
    pub(crate) node_v_bounds: Vec<[f32; 8]>,
}

#[inline]
fn ord7_local_idx(a: usize, b: usize, c: usize) -> usize {
    debug_assert_eq!(a + b + c, L_MP + 1);
    let rem = (L_MP + 1) - a;
    (rem * (rem + 1)) / 2 + c
}

#[inline]
fn ord8_local_idx(a: usize, b: usize, c: usize) -> usize {
    debug_assert_eq!(a + b + c, L_MP + 2);
    let rem = (L_MP + 2) - a;
    (rem * (rem + 1)) / 2 + c
}

/// Project out harmonic-nullspace Laplacian traces (`T_{a+2,b,c} + T_{a,b+2,c} + T_{a,b,c+2} == 0`)
/// for orders `2..=L_MP`, preserving the exact multipole potential everywhere outside `r = 0`
/// while eliminating isotropic `s^2 / p^2 / d^2` norm inflation.
pub(crate) fn detrace_multipole_moments(moments: &mut [f64; MULTIPOLE_LEN]) {
    for ord in 2..=L_MP {
        let passes = if ord <= 3 { 1 } else { 10 };
        for _ in 0..passes {
            let sub = ord - 2;
            for a in (0..=sub).rev() {
                for b in (0..=(sub - a)).rev() {
                    let c = sub - a - b;
                    let ix = hermite_idx(a + 2, b, c);
                    let iy = hermite_idx(a, b + 2, c);
                    let iz = hermite_idx(a, b, c + 2);
                    let tr = (moments[ix] + moments[iy] + moments[iz]) / 3.0;
                    moments[ix] -= tr;
                    moments[iy] -= tr;
                    moments[iz] -= tr;
                }
            }
        }
        let (lo, hi) = ord_range(ord);
        let scale = moments[lo..hi]
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let eps = 1.0e-14 * scale.max(1.0);
        for v in &mut moments[lo..hi] {
            if v.abs() <= eps {
                *v = 0.0;
            }
        }
    }
}

struct HemisphereT78 {
    t7: [[f64; ORD7_LEN]; T7_HEMI_DIRS],
    t8: [[f64; ORD8_LEN]; T7_HEMI_DIRS],
}

fn t78_hemisphere_table() -> &'static HemisphereT78 {
    static TAB: OnceLock<Box<HemisphereT78>> = OnceLock::new();
    TAB.get_or_init(|| {
        const TOTAL_LEN_7: usize = 120;
        const TOTAL_LEN_8: usize = 165;
        const SEEDS_8: [f64; 9] = [
            1.0,
            -1.0,
            3.0,
            -15.0,
            105.0,
            -945.0,
            10_395.0,
            -135_135.0,
            2_027_025.0,
        ];
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        let mut table = Box::new(HemisphereT78 {
            t7: [[0.0f64; ORD7_LEN]; T7_HEMI_DIRS],
            t8: [[0.0f64; ORD8_LEN]; T7_HEMI_DIRS],
        });
        for dir_idx in 0..T7_HEMI_DIRS {
            let z = (dir_idx as f64 + 0.5) / (T7_HEMI_DIRS as f64);
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = golden * (dir_idx as f64);
            let ux = r * phi.cos();
            let uy = r * phi.sin();
            let uz = z;

            let mut cur = [0.0f64; TOTAL_LEN_8];
            cur[0] = SEEDS_8[8];
            for n in (0..8).rev() {
                let mut nxt = [0.0f64; TOTAL_LEN_8];
                nxt[0] = SEEDS_8[n];
                let ord_lim = 8 - n;
                for ord in 1..=ord_lim {
                    for t in (0..=ord).rev() {
                        for u in (0..=(ord - t)).rev() {
                            let v = ord - t - u;
                            let val = if t > 0 {
                                let mut s = ux * cur[hermite_idx(t - 1, u, v)];
                                if t > 1 {
                                    s += (t - 1) as f64 * cur[hermite_idx(t - 2, u, v)];
                                }
                                s
                            } else if u > 0 {
                                let mut s = uy * cur[hermite_idx(0, u - 1, v)];
                                if u > 1 {
                                    s += (u - 1) as f64 * cur[hermite_idx(0, u - 2, v)];
                                }
                                s
                            } else {
                                let mut s = uz * cur[hermite_idx(0, 0, v - 1)];
                                if v > 1 {
                                    s += (v - 1) as f64 * cur[hermite_idx(0, 0, v - 2)];
                                }
                                s
                            };
                            nxt[hermite_idx(t, u, v)] = val;
                        }
                    }
                }
                cur = nxt;
            }
            table.t7[dir_idx].copy_from_slice(&cur[MULTIPOLE_LEN..TOTAL_LEN_7]);
            table.t8[dir_idx].copy_from_slice(&cur[TOTAL_LEN_7..TOTAL_LEN_8]);
        }
        table
    })
}

fn certified_ord78_coeffs(
    ord7_moments: &[f64; ORD7_LEN],
    ord8_moments: &[f64; ORD8_LEN],
) -> (f64, f64) {
    let z7 = ord7_moments.iter().all(|&v| v == 0.0);
    let z8 = ord8_moments.iter().all(|&v| v == 0.0);
    if z7 && z8 {
        return (0.0, 0.0);
    }
    let tab = t78_hemisphere_table();
    let mut max7 = 0.0f64;
    let mut max8 = 0.0f64;
    for dir_idx in 0..T7_HEMI_DIRS {
        if !z7 {
            let row7 = &tab.t7[dir_idx];
            let mut dot7 = 0.0f64;
            for i in 0..ORD7_LEN {
                dot7 += ord7_moments[i] * row7[i];
            }
            max7 = max7.max(dot7.abs());
        }
        if !z8 {
            let row8 = &tab.t8[dir_idx];
            let mut dot8 = 0.0f64;
            for i in 0..ORD8_LEN {
                dot8 += ord8_moments[i] * row8[i];
            }
            max8 = max8.max(dot8.abs());
        }
    }
    (BERNSTEIN_ORD7_SAFETY * max7, BERNSTEIN_ORD8_SAFETY * max8)
}

/// Shift order-`<= l_cap` Cartesian multipole moments `src` by displacement
/// `d = src_center - dst_center` (`d` in Bohr) and accumulate into `dst` up to `L_MP = 6`.
pub(crate) fn shift_moments(
    src: &[f64; MULTIPOLE_LEN],
    d: [f64; 3],
    l_cap: usize,
    dst: &mut [f64; MULTIPOLE_LEN],
) {
    let l_cap = l_cap.min(L_MP);
    if d[0] == 0.0 && d[1] == 0.0 && d[2] == 0.0 {
        let (_, hi) = ord_range(l_cap);
        for (dst_v, &src_v) in dst[..hi].iter_mut().zip(&src[..hi]) {
            *dst_v += src_v;
        }
        return;
    }
    let mut dpx = [1.0f64; L_MP + 1];
    let mut dpy = [1.0f64; L_MP + 1];
    let mut dpz = [1.0f64; L_MP + 1];
    for m in 1..=L_MP {
        dpx[m] = dpx[m - 1] * d[0] / (m as f64);
        dpy[m] = dpy[m - 1] * d[1] / (m as f64);
        dpz[m] = dpz[m - 1] * d[2] / (m as f64);
    }
    for t_ord in 0..=l_cap {
        let rem = L_MP - t_ord;
        for t in (0..=t_ord).rev() {
            for u in (0..=(t_ord - t)).rev() {
                let v = t_ord - t - u;
                let mv = src[hermite_idx(t, u, v)];
                if mv == 0.0 {
                    continue;
                }
                for (a, &dxa) in dpx.iter().enumerate().take(rem + 1) {
                    let ma = mv * dxa;
                    for (b, &dyb) in dpy.iter().enumerate().take(rem - a + 1) {
                        let mab = ma * dyb;
                        for (c, &dzc) in dpz.iter().enumerate().take(rem - a - b + 1) {
                            dst[hermite_idx(t + a, u + b, v + c)] += mab * dzc;
                        }
                    }
                }
            }
        }
    }
}

#[inline]
pub(crate) fn m2m_c_shift(src: &[f64; MULTIPOLE_LEN], l_cap: usize, rho_s: f64) -> f64 {
    if rho_s == 0.0 {
        return 0.0;
    }
    let l_cap = l_cap.min(L_MP);
    let norms = compute_rotational_norms(src);
    let mut rho_pow = [1.0f64; L_MP + 2];
    for m in 1..=(L_MP + 1) {
        rho_pow[m] = rho_pow[m - 1] * rho_s;
    }
    let mut c_shift = norms[0] * rho_pow[L_MP + 1];
    for (k, &nk) in norms.iter().enumerate().take(l_cap + 1).skip(1) {
        if nk > 0.0 {
            let fac_ratio = FACTORIAL[L_MP + 1] / FACTORIAL[L_MP + 1 - k];
            c_shift += nk * fac_ratio * rho_pow[L_MP + 1 - k];
        }
    }
    c_shift
}

#[inline]
fn f32_safe_inclusion_radius(a: [f64; 3], b: [f64; 3], child_rfar: f32) -> f64 {
    let aq = [a[0] as f32 as f64, a[1] as f32 as f64, a[2] as f32 as f64];
    let bq = [b[0] as f32 as f64, b[1] as f32 as f64, b[2] as f32 as f64];
    let d = dist_3d(a, b).max(dist_3d(aq, bq));
    (d + child_rfar as f64) * (1.0 + 8.0 * (f32::EPSILON as f64)) + 2.0e-5
}

/// Certified upper bound on the M2M multipole translation error of `leaf_slice` around `center` at
/// target distance `r > max(dist)`: combines the Bernstein-certified order-7 harmonic tensor bound
/// (`c_ord7_eff / r^8`) with the convergent order-`>= 8` geometric series tail over detraced leaf
/// moments.
/// Certified total error (leaf Gaussian penetration + leaf internal source shift + cluster M2M
/// translation) when replacing `leaf_slice` by the cluster's order-`L_MP` point multipole at
/// target distance `r` from `cluster.center`.
fn cluster_total_error_at_r(
    ctx: &BuildCtx<'_>,
    leaf_slice: &[u32],
    leaf_dists: &[f64],
    c_ord7_eff: f64,
    c_ord8_eff: f64,
    r: f64,
) -> f64 {
    if r <= 1.0e-9 {
        return f64::INFINITY;
    }
    let r8 = r.powi((L_MP + 2) as i32);
    let mut err = c_ord7_eff / r8 + c_ord8_eff / (r8 * r);
    for (&nid_u32, &dist) in leaf_slice.iter().zip(leaf_dists.iter()) {
        let nid = nid_u32 as usize;
        let nd = &ctx.nodes[nid];
        let r_minus_d = r - dist;
        let r_eff = r_minus_d - nd.rho;
        if r_eff <= 1.0e-9 {
            return f64::INFINITY;
        }
        // 1. Leaf's own internal shift + high-order remainder at distance `r_minus_d`.
        let c_leaf = nd.c_shift + nd.c_high;
        if c_leaf > 0.0 {
            err += c_leaf / r_eff.powi((L_MP + 2) as i32);
        }
        // 2. Leaf's Gaussian penetration remainder at `t = gamma_min * r_eff^2`.
        if nd.gamma_min.is_finite() && nd.ord_weight.iter().any(|&w| w > 0.0) {
            let t = nd.gamma_min * r_eff * r_eff;
            if t < T_MIN_PENETRATION {
                return f64::INFINITY;
            }
            if t < T_CUT {
                err += node_penetration_error_at_t(&nd.ord_weight, nd.gamma_min, t);
            }
        }
        // 3. Order >= L_MP + 3 (= 9) M2M geometric series tail using Cauchy-Schwarz rotational norms.
        if dist > 0.0 {
            let x = dist / r;
            if x >= 1.0 {
                return f64::INFINITY;
            }
            let norms = &ctx.rot_norms[nid];
            let m0 = norms[0];
            if m0 > 0.0 {
                err += m0 * x.powi((L_MP + 3) as i32) / r_minus_d;
            }
            let l_cap = ctx.detraced_max_ord[nid].map_or(0, usize::from).min(L_MP);
            let mut x_pow = x.powi((L_MP + 2) as i32);
            let mut rmd_pow = r_minus_d * r_minus_d;
            for (k, &nk) in norms.iter().enumerate().take(l_cap + 1).skip(1) {
                if nk > 0.0 {
                    let fac_ratio = FACTORIAL[L_MP + 3] / FACTORIAL[L_MP + 3 - k];
                    err += nk * fac_ratio * x_pow / rmd_pow;
                }
                x_pow /= x;
                rmd_pow *= r_minus_d;
            }
        }
    }
    err
}

#[inline]
pub(crate) fn compute_rotational_norms(mom: &[f64; MULTIPOLE_LEN]) -> [f64; L_MP + 1] {
    let mut norms = [0.0f64; L_MP + 1];
    norms[0] = mom[0].abs();
    for k in 1..=L_MP {
        let mut s2 = 0.0f64;
        let mut l1 = 0.0f64;
        for t in (0..=k).rev() {
            for u in (0..=(k - t)).rev() {
                let v = k - t - u;
                let mv = mom[hermite_idx(t, u, v)];
                if mv != 0.0 {
                    l1 += mv.abs();
                    let mult = FACTORIAL[k] / (FACTORIAL[t] * FACTORIAL[u] * FACTORIAL[v]);
                    s2 += mult * mv * mv;
                }
            }
        }
        norms[k] = (ROT_L2_SCALE[k] * s2.sqrt()).min(l1);
    }
    norms
}

struct BuildCtx<'a> {
    nodes: &'a [MultipoleNode],
    detraced_moments: &'a [[f64; MULTIPOLE_LEN]],
    detraced_max_ord: &'a [Option<u8>],
    rot_norms: &'a [[f64; L_MP + 1]],
    node_weights: &'a [f64],
    total_weight: f64,
    sigma: f64,
}

fn compute_cluster_from_leaves(
    ctx: &BuildCtx<'_>,
    leaf_slice: &[u32],
    leaf_rfars: &[f32],
    degenerate_force_leaf_eval: bool,
) -> ([f64; 3], f64, f32, [f64; MULTIPOLE_LEN], Option<u8>, f64) {
    let mut w_sum = 0.0f64;
    let mut weighted_p = [0.0f64; 3];
    let mut mean_p = [0.0f64; 3];
    for &nid_u32 in leaf_slice {
        let nid = nid_u32 as usize;
        let nd = &ctx.nodes[nid];
        let ws: f64 = ctx.detraced_moments[nid].iter().map(|v| v.abs()).sum();
        w_sum += ws;
        for a in 0..3 {
            weighted_p[a] += ws * nd.center[a];
            mean_p[a] += nd.center[a];
        }
    }
    let center = if leaf_slice.len() == 1 {
        ctx.nodes[leaf_slice[0] as usize].center
    } else if w_sum > 0.0 {
        [
            weighted_p[0] / w_sum,
            weighted_p[1] / w_sum,
            weighted_p[2] / w_sum,
        ]
    } else {
        let inv_n = 1.0 / (leaf_slice.len() as f64);
        [mean_p[0] * inv_n, mean_p[1] * inv_n, mean_p[2] * inv_n]
    };

    let mut moments = [0.0f64; MULTIPOLE_LEN];
    let mut ord7_moments = [0.0f64; ORD7_LEN];
    let mut ord8_moments = [0.0f64; ORD8_LEN];
    let mut rho = 0.0f64;
    let mut max_dist = 0.0f64;
    let mut min_leaf_req = 0.0f64;
    let mut leaf_dists = Vec::with_capacity(leaf_slice.len());

    for (&nid_u32, &l_rfar) in leaf_slice.iter().zip(leaf_rfars.iter()) {
        let nid = nid_u32 as usize;
        let nd = &ctx.nodes[nid];
        let mom = &ctx.detraced_moments[nid];
        let d = [
            nd.center[0] - center[0],
            nd.center[1] - center[1],
            nd.center[2] - center[2],
        ];
        let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        leaf_dists.push(dist);
        max_dist = max_dist.max(dist);
        let rho_s = dist + nd.rho;
        rho = rho.max(rho_s);
        let l_cap = ctx.detraced_max_ord[nid].map_or(0, usize::from).min(L_MP);
        shift_moments(mom, d, l_cap, &mut moments);
        if dist > 0.0 {
            let mut dpx = [1.0f64; L_MP + 3];
            let mut dpy = [1.0f64; L_MP + 3];
            let mut dpz = [1.0f64; L_MP + 3];
            for m in 1..=(L_MP + 2) {
                dpx[m] = dpx[m - 1] * d[0] / (m as f64);
                dpy[m] = dpy[m - 1] * d[1] / (m as f64);
                dpz[m] = dpz[m - 1] * d[2] / (m as f64);
            }
            for t_ord in 0..=l_cap {
                let deg7 = (L_MP + 1) - t_ord;
                let deg8 = (L_MP + 2) - t_ord;
                for t in (0..=t_ord).rev() {
                    for u in (0..=(t_ord - t)).rev() {
                        let v = t_ord - t - u;
                        let mv = mom[hermite_idx(t, u, v)];
                        if mv == 0.0 {
                            continue;
                        }
                        for (a, &dxa) in dpx.iter().enumerate().take(deg7 + 1) {
                            let rem_bc = deg7 - a;
                            let ma = mv * dxa;
                            for (b, &dyb) in dpy.iter().enumerate().take(rem_bc + 1) {
                                let c = rem_bc - b;
                                ord7_moments[ord7_local_idx(t + a, u + b, v + c)] +=
                                    ma * dyb * dpz[c];
                            }
                        }
                        for (a, &dxa) in dpx.iter().enumerate().take(deg8 + 1) {
                            let rem_bc = deg8 - a;
                            let ma = mv * dxa;
                            for (b, &dyb) in dpy.iter().enumerate().take(rem_bc + 1) {
                                let c = rem_bc - b;
                                ord8_moments[ord8_local_idx(t + a, u + b, v + c)] +=
                                    ma * dyb * dpz[c];
                            }
                        }
                    }
                }
            }
        }
        min_leaf_req = min_leaf_req.max(f32_safe_inclusion_radius(nd.center, center, l_rfar));
    }

    detrace_multipole_moments(&mut moments);
    let max_ord = compute_max_ord(&moments);

    let r_far = if degenerate_force_leaf_eval {
        f32::INFINITY
    } else {
        let mut c_ord7_sph = 0.0f64;
        let mut c_ord8_sph = 0.0f64;
        for (&nid_u32, &dist) in leaf_slice.iter().zip(leaf_dists.iter()) {
            if dist == 0.0 {
                continue;
            }
            let nid = nid_u32 as usize;
            let norms = &ctx.rot_norms[nid];
            let d7 = dist.powi((L_MP + 1) as i32);
            c_ord7_sph += norms[0] * d7;
            c_ord8_sph += norms[0] * d7 * dist;
            let l_cap = ctx.detraced_max_ord[nid].map_or(0, usize::from).min(L_MP);
            for (k, &nk) in norms.iter().enumerate().take(l_cap + 1).skip(1) {
                if nk > 0.0 {
                    let d_rem = dist.powi((L_MP + 1 - k) as i32);
                    c_ord7_sph += nk * (FACTORIAL[L_MP + 1] / FACTORIAL[L_MP + 1 - k]) * d_rem;
                    c_ord8_sph +=
                        nk * (FACTORIAL[L_MP + 2] / FACTORIAL[L_MP + 2 - k]) * d_rem * dist;
                }
            }
        }
        let (b7, b8) = certified_ord78_coeffs(&ord7_moments, &ord8_moments);
        let c_ord7 = b7.min(c_ord7_sph);
        let c_ord8 = b8.min(c_ord8_sph);
        // Reserve 0.25 of the total screening budget for Task 2 M2L local expansion (`0.75 + 0.25 <= 1.0`).
        let cluster_budget = (0.75 * (leaf_slice.len() as f64) * ctx.sigma).max(1.0e-30);
        let r_floor = min_leaf_req.max(rho + 1.0e-5);
        let r_bound = if max_dist == 0.0
            || cluster_total_error_at_r(ctx, leaf_slice, &leaf_dists, c_ord7, c_ord8, r_floor)
                <= cluster_budget
        {
            r_floor
        } else {
            let mut lo = r_floor;
            let mut hi = (r_floor * 1.5).max(rho * 2.0 + 1.0);
            while cluster_total_error_at_r(ctx, leaf_slice, &leaf_dists, c_ord7, c_ord8, hi)
                > cluster_budget
            {
                hi *= 1.5;
            }
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if cluster_total_error_at_r(ctx, leaf_slice, &leaf_dists, c_ord7, c_ord8, mid)
                    <= cluster_budget
                {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            hi
        };
        f64_to_f32_up(r_bound)
    };

    let w_cluster: f64 = leaf_slice
        .iter()
        .map(|&nid| ctx.node_weights[nid as usize])
        .sum();
    let m2l_weight_share = (w_cluster / ctx.total_weight.max(1.0e-30)).clamp(0.0, 1.0);

    (center, rho, r_far, moments, max_ord, m2l_weight_share)
}

fn build_rec(
    items: &mut [(u32, f32)],
    ctx: &BuildCtx<'_>,
    degenerate_single_leaf: bool,
    clusters: &mut Vec<Cluster>,
    leaf_nodes: &mut Vec<u32>,
    leaf_rfars_all: &mut Vec<f32>,
) -> usize {
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for &(nid, _) in items.iter() {
        let p = ctx.nodes[nid as usize].center;
        for a in 0..3 {
            mn[a] = mn[a].min(p[a]);
            mx[a] = mx[a].max(p[a]);
        }
    }
    let spans = [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]];
    let max_span = spans[0].max(spans[1]).max(spans[2]);

    if items.len() == 1
        || degenerate_single_leaf
        || (items.len() <= TREE_LEAF_MAX && max_span <= 4.5)
    {
        items.sort_unstable_by_key(|&(nid, _)| nid);
        let first_leaf = leaf_nodes.len() as u32;
        let leaf_count = items.len() as u32;
        for &(nid, rf) in items.iter() {
            leaf_nodes.push(nid);
            leaf_rfars_all.push(rf);
        }
        let s = first_leaf as usize;
        let e = s + items.len();
        let (center, rho, r_far, moments, max_ord, m2l_weight_share) = compute_cluster_from_leaves(
            ctx,
            &leaf_nodes[s..e],
            &leaf_rfars_all[s..e],
            degenerate_single_leaf,
        );
        let rot_norms = compute_rotational_norms(&moments);
        let my_idx = clusters.len();
        clusters.push(Cluster {
            cluster_idx: my_idx as u32,
            center,
            rho,
            r_far,
            moments,
            rot_norms,
            max_ord,
            m2l_weight_share,
            first_leaf,
            leaf_count,
            escape: (my_idx + 1) as u32,
            is_leaf: true,
        });
        return my_idx;
    }

    let ax = if spans[0] >= spans[1] && spans[0] >= spans[2] {
        0
    } else if spans[1] >= spans[2] {
        1
    } else {
        2
    };
    let mid = if spans[ax] > 1.0e-6 {
        let pivot = 0.5 * (mn[ax] + mx[ax]);
        let mut split = 0usize;
        for i in 0..items.len() {
            if ctx.nodes[items[i].0 as usize].center[ax] <= pivot {
                items.swap(split, i);
                split += 1;
            }
        }
        if split == 0 || split == items.len() {
            let m = items.len() / 2;
            items.select_nth_unstable_by(m, |&(a, ra), &(b, rb)| {
                ctx.nodes[a as usize].center[ax]
                    .total_cmp(&ctx.nodes[b as usize].center[ax])
                    .then_with(|| ra.total_cmp(&rb))
                    .then_with(|| a.cmp(&b))
            });
            m
        } else {
            split
        }
    } else {
        let m = items.len() / 2;
        items.select_nth_unstable_by(m, |&(a, ra), &(b, rb)| {
            ra.total_cmp(&rb).then_with(|| a.cmp(&b))
        });
        m
    };

    let my_idx = clusters.len();
    clusters.push(Cluster {
        cluster_idx: my_idx as u32,
        center: [0.0; 3],
        rho: 0.0,
        r_far: f32::INFINITY,
        moments: [0.0; MULTIPOLE_LEN],
        rot_norms: [0.0; L_MP + 1],
        max_ord: None,
        m2l_weight_share: 0.0,
        first_leaf: 0,
        leaf_count: 0,
        escape: 0,
        is_leaf: false,
    });

    let left_idx = build_rec(
        &mut items[..mid],
        ctx,
        false,
        clusters,
        leaf_nodes,
        leaf_rfars_all,
    );
    let right_idx = build_rec(
        &mut items[mid..],
        ctx,
        false,
        clusters,
        leaf_nodes,
        leaf_rfars_all,
    );
    let escape = clusters.len() as u32;
    let first_leaf = clusters[left_idx].first_leaf;
    let leaf_count = clusters[left_idx].leaf_count + clusters[right_idx].leaf_count;
    let s = first_leaf as usize;
    let e = s + leaf_count as usize;
    let (center, rho, r_far, moments, max_ord, m2l_weight_share) =
        compute_cluster_from_leaves(ctx, &leaf_nodes[s..e], &leaf_rfars_all[s..e], false);
    let rot_norms = compute_rotational_norms(&moments);

    clusters[my_idx] = Cluster {
        cluster_idx: my_idx as u32,
        center,
        rho,
        r_far,
        moments,
        rot_norms,
        max_ord,
        m2l_weight_share,
        first_leaf,
        leaf_count,
        escape,
        is_leaf: false,
    };
    my_idx
}

/// Build a stackless DFS cluster tree over far-capable `MultipoleNode`s (`max_ord.is_some()` and
/// finite `r_far`), keeping `max_ord == None` and infinite-`r_far` nodes in `direct_nodes`.
pub(crate) fn build_cluster_tree(
    nodes: &[MultipoleNode],
    acc: ScreeningAccuracy,
    n_active: usize,
) -> EspClusterTree {
    if acc == ScreeningAccuracy::Exact {
        return EspClusterTree {
            clusters: Vec::new(),
            leaf_nodes: Vec::new(),
            direct_nodes: (0..nodes.len() as u32).collect(),
            node_m2l_shares: vec![0.0; nodes.len()],
            node_rot_norms: vec![[0.0; L_MP + 1]; nodes.len()],
            cluster_comp_moments: Vec::new(),
            node_comp_moments: Vec::new(),
            cluster_v_bounds: Vec::new(),
            node_v_bounds: Vec::new(),

        };
    }

    let mut detraced_moments = Vec::with_capacity(nodes.len());
    let mut detraced_max_ord = Vec::with_capacity(nodes.len());
    let mut rot_norms = Vec::with_capacity(nodes.len());
    let mut far_capable: Vec<(u32, f32)> = Vec::with_capacity(nodes.len());
    let mut direct_nodes: Vec<u32> = Vec::new();

    for (idx, nd) in nodes.iter().enumerate() {
        let mut mom = nd.moments;
        if nd.max_ord.is_some_and(|o| o >= 2) {
            detrace_multipole_moments(&mut mom);
        }
        let eff_ord = if nd.max_ord.is_some() {
            compute_max_ord(&mom)
        } else {
            None
        };
        rot_norms.push(compute_rotational_norms(&mom));
        detraced_moments.push(mom);
        detraced_max_ord.push(eff_ord);

        let rf = nd.r_far(acc, n_active, false);
        if nd.max_ord.is_some() && rf.is_finite() {
            far_capable.push((idx as u32, rf));
        } else {
            direct_nodes.push(idx as u32);
        }
    }

    if far_capable.is_empty() {
        return EspClusterTree {
            clusters: Vec::new(),
            leaf_nodes: Vec::new(),
            direct_nodes,
            node_m2l_shares: vec![0.0; nodes.len()],
            node_rot_norms: vec![[0.0; L_MP + 1]; nodes.len()],
            cluster_comp_moments: Vec::new(),
            node_comp_moments: Vec::new(),
            cluster_v_bounds: Vec::new(),
            node_v_bounds: Vec::new(),

        };
    }

    let inv_n_active = 1.0 / (n_active.max(nodes.len()).max(1) as f64);
    let node_weights = vec![1.0f64; nodes.len()];
    let total_weight = n_active.max(nodes.len()).max(1) as f64;
    let node_m2l_shares = vec![inv_n_active; nodes.len()];

    let degenerate_single_leaf = far_capable.len() <= TREE_LEAF_MAX;
    let sigma = screening_budget(acc, ProbeKind::Esp) / (n_active.max(1) as f64);
    let ctx = BuildCtx {
        nodes,
        detraced_moments: &detraced_moments,
        detraced_max_ord: &detraced_max_ord,
        rot_norms: &rot_norms,
        node_weights: &node_weights,
        total_weight,
        sigma,
    };
    let mut clusters = Vec::with_capacity((far_capable.len() / 2).max(1) + 8);
    let mut leaf_nodes = Vec::with_capacity(far_capable.len());
    let mut leaf_rfars = Vec::with_capacity(far_capable.len());

    // Isolate the top 18% largest-r_far diffuse/long-range nodes into a second DFS subtree on
    // large systems so long-range diffuse cells never block the primary 82% octree while keeping
    // spatial node density high.
    if !degenerate_single_leaf && far_capable.len() >= 8 * TREE_LEAF_MAX {
        far_capable.sort_unstable_by(|&(na, ra), &(nb, rb)| {
            ra.total_cmp(&rb).then_with(|| na.cmp(&nb))
        });
        let split = (far_capable.len() * 82) / 100;
        build_rec(
            &mut far_capable[..split],
            &ctx,
            false,
            &mut clusters,
            &mut leaf_nodes,
            &mut leaf_rfars,
        );
        build_rec(
            &mut far_capable[split..],
            &ctx,
            false,
            &mut clusters,
            &mut leaf_nodes,
            &mut leaf_rfars,
        );
    } else {
        build_rec(
            &mut far_capable,
            &ctx,
            degenerate_single_leaf,
            &mut clusters,
            &mut leaf_nodes,
            &mut leaf_rfars,
        );
    }

    EspClusterTree {
        clusters,
        leaf_nodes,
        direct_nodes,
        node_m2l_shares,
        node_rot_norms: rot_norms,
        cluster_comp_moments: Vec::new(),
        node_comp_moments: Vec::new(),
        cluster_v_bounds: Vec::new(),
        node_v_bounds: Vec::new(),
    }
}

/// Traverse `tree` stacklessly for brick `[brick_lo, brick_hi]`, splitting accepted far clusters
/// into M2L-eligible (`on_m2l`) vs direct (`on_far_direct`), descending accepted internal clusters
/// whose bounding radius `rho` exceeds `LOCAL_KAPPA` when their smaller children can pass M2L.
#[allow(clippy::too_many_arguments)]
fn subtree_all_m2l_within_2(
    clusters: &[Cluster],
    idx: usize,
    depth_rem: u8,
    brick_center: [f64; 3],
    brick_radius: f64,
    total_budget: f64,
) -> bool {
    use crate::chem::esp_local::cluster_is_m2l_eligible;

    let Some(cl) = clusters.get(idx) else {
        return false;
    };
    if cluster_is_m2l_eligible(cl, brick_center, brick_radius, total_budget) {
        return true;
    }
    if depth_rem == 0 || cl.is_leaf {
        return false;
    }
    let left = idx + 1;
    let Some(left_cl) = clusters.get(left) else {
        return false;
    };
    let right = left_cl.escape as usize;
    if right >= cl.escape as usize || right <= left {
        return false;
    }
    subtree_all_m2l_within_2(
        clusters,
        left,
        depth_rem - 1,
        brick_center,
        brick_radius,
        total_budget,
    ) && subtree_all_m2l_within_2(
        clusters,
        right,
        depth_rem - 1,
        brick_center,
        brick_radius,
        total_budget,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn for_each_far_m2l_and_near(
    tree: &EspClusterTree,
    brick_lo: [f64; 3],
    brick_hi: [f64; 3],
    brick_center: [f64; 3],
    brick_radius: f64,
    total_budget: f64,
    mut on_m2l: impl FnMut(&Cluster),
    mut on_far_direct: impl FnMut(&Cluster),
    mut near_leaf: impl FnMut(u32),
) {
    use crate::chem::esp_local::cluster_is_m2l_eligible;

    let mut idx = 0usize;
    let n = tree.clusters.len();
    while idx < n {
        let cl = &tree.clusters[idx];
        let rf = cl.r_far as f64;
        if rf.is_finite() && aabb_min_distance(cl.center, brick_lo, brick_hi) >= rf {
            if total_budget > 0.0
                && cluster_is_m2l_eligible(cl, brick_center, brick_radius, total_budget)
            {
                on_m2l(cl);
                idx = (cl.escape as usize).max(idx + 1);
            } else if total_budget > 0.0
                && !cl.is_leaf
                && subtree_all_m2l_within_2(
                    &tree.clusters,
                    idx,
                    2,
                    brick_center,
                    brick_radius,
                    total_budget,
                )
            {
                idx += 1;
            } else {
                on_far_direct(cl);
                idx = (cl.escape as usize).max(idx + 1);
            }
        } else if cl.is_leaf {
            let start = cl.first_leaf as usize;
            let end = start + cl.leaf_count as usize;
            for &nid in &tree.leaf_nodes[start..end] {
                near_leaf(nid);
            }
            idx += 1;
        } else {
            idx += 1;
        }
    }
    for &nid in &tree.direct_nodes {
        near_leaf(nid);
    }
}

/// Traverse `tree` stacklessly for brick `[brick_lo, brick_hi]` without M2L subdivision: invoke
/// `far` on each accepted cluster, and invoke `near_leaf` on every `MultipoleNode` index belonging
/// to a rejected leaf cluster or `direct_nodes`.
#[allow(dead_code)]
pub(crate) fn for_each_far_and_near(
    tree: &EspClusterTree,
    brick_lo: [f64; 3],
    brick_hi: [f64; 3],
    mut far: impl FnMut(&Cluster),
    near_leaf: impl FnMut(u32),
) {
    for_each_far_m2l_and_near(
        tree,
        brick_lo,
        brick_hi,
        [0.0; 3],
        0.0,
        0.0,
        |_| {},
        &mut far,
        near_leaf,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::esp::{MAX_L_SUM, NUM_ESP_TIERS};
    use crate::chem::esp_multipole::eval_multipole_moments_at;

    fn dummy_node(
        center: [f64; 3],
        q: f64,
        max_ord: Option<u8>,
        c_shift: f64,
    ) -> MultipoleNode {
        let mut moments = [0.0f64; MULTIPOLE_LEN];
        moments[0] = q;
        if let Some(ord) = max_ord
            && ord >= 1
        {
            moments[1] = 0.25;
        }
        MultipoleNode {
            center,
            nuc_charge: q.max(0.0),
            gamma_min: 2.0,
            rho: 0.0,
            c_shift,
            c_high: 0.0,
            max_ord,
            moments,
            ord_weight: [0.0; MAX_L_SUM + 1],
            tier_ranges: [(0, 0); NUM_ESP_TIERS],
        }
    }

    #[test]
    fn max_ord_none_and_infinite_rfar_nodes_kept_in_direct_nodes() {
        let nodes = vec![
            dummy_node([0.0, 0.0, 0.0], 1.0, Some(0), 0.0),
            dummy_node([2.5, 0.0, 0.0], 0.0, None, 0.0),
            dummy_node([5.0, 0.0, 0.0], -0.8, Some(1), 0.0),
            dummy_node([7.5, 0.0, 0.0], 1.2, Some(2), f64::INFINITY),
            dummy_node([10.0, 0.0, 0.0], 0.5, Some(1), 0.0),
            dummy_node([12.5, 0.0, 0.0], -0.4, Some(0), 0.0),
            dummy_node([15.0, 0.0, 0.0], 0.9, Some(1), 0.0),
            dummy_node([17.5, 0.0, 0.0], -0.6, Some(0), 0.0),
        ];
        let tree = build_cluster_tree(&nodes, ScreeningAccuracy::Standard, 6);
        assert_eq!(
            tree.direct_nodes,
            vec![1, 3],
            "expected nodes 1 (max_ord=None) and 3 (infinite r_far) in direct_nodes"
        );
        assert!(
            tree.clusters.len() >= 3,
            "expected multi-cluster tree over 6 far-capable nodes, got {}",
            tree.clusters.len()
        );
        let mut leaves = tree.leaf_nodes.clone();
        leaves.sort_unstable();
        assert_eq!(leaves, vec![0, 2, 4, 5, 6, 7]);
    }

    #[test]
    fn harmonic_detrace_preserves_potential_and_eliminates_isotropic_trace() {
        let mut seed = 0x243F_6A88_85A3_08D3_u64;
        let mut next = || -> f64 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        let mut raw = [0.0f64; MULTIPOLE_LEN];
        for v in &mut raw {
            *v = next();
        }
        let mut detraced = raw;
        detrace_multipole_moments(&mut detraced);

        for _ in 0..64 {
            let pt = [3.0 + 4.0 * next(), -2.5 + 3.0 * next(), 4.0 + 2.0 * next()];
            let v_raw = eval_multipole_moments_at([0.0; 3], Some(6), &raw, pt);
            let v_det = eval_multipole_moments_at([0.0; 3], Some(6), &detraced, pt);
            assert!(
                (v_raw - v_det).abs() <= 1.0e-13 * v_raw.abs().max(1.0),
                "detraced multipole differed: raw={v_raw}, det={v_det}"
            );
        }

        let mut iso = [0.0f64; MULTIPOLE_LEN];
        iso[hermite_idx(2, 0, 0)] = -0.45;
        iso[hermite_idx(0, 2, 0)] = -0.45;
        iso[hermite_idx(0, 0, 2)] = -0.45;
        detrace_multipole_moments(&mut iso);
        assert_eq!(compute_max_ord(&iso), None);
    }
}
