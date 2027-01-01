//! Rys polynomial quadrature (`n = 1..=7` roots, supporting up to `l_sum = 12` `i-i` shell pairs):
//! pure-`std` `f64` discretized Stieltjes on 200-point Gauss-Legendre nodes + implicit-shift
//! symmetric tridiagonal QL (Golub-Welsch), cubic Hermite `Δt = 0.05` tabulation on `[0, 45]`,
//! and register-friendly 1D factorized Hermite Coulomb evaluation.

use crate::chem::esp::{MAX_HERMITE_LEN, MAX_L_SUM, hermite_idx};
use std::f64::consts::PI;
use std::sync::OnceLock;

pub(crate) const RYS_MAX_ROOTS: usize = 7;
pub(crate) const RYS_DT: f64 = 0.05;
pub(crate) const RYS_T_MAX: f64 = 45.0;
pub(crate) const RYS_GRID_STEPS: usize = 900;
pub(crate) const RYS_GRID_LEN: usize = RYS_GRID_STEPS + 1;
/// Total root channels across `n = 1..=7`: `1 + 2 + 3 + 4 + 5 + 6 + 7 = 28`.
#[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
pub(crate) const RYS_TOTAL_CHANNELS: usize = (RYS_MAX_ROOTS * (RYS_MAX_ROOTS + 1)) / 2;

const GL_NODES: usize = 200;
/// Exact `f32` split of `RYS_DT = 0.05 = 13107 / 262144 + 7.62939453125e-7` (`13107 * 900 < 2^24`,
/// so `k as f32 * RYS_DT_HI_F32` is bit-exact for all `k in 0..=900`).
#[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
pub(crate) const RYS_DT_HI_F32: f32 = 13_107.0 / 262_144.0;
#[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
pub(crate) const RYS_DT_LO_F32: f32 = (RYS_DT - (13_107.0 / 262_144.0)) as f32;

/// Return starting channel index (`0..28`) for `n`-point Rys quadrature (`1 <= n <= 7`).
#[inline]
pub(crate) const fn rys_channel_base(n: usize) -> usize {
    debug_assert!(n >= 1 && n <= RYS_MAX_ROOTS);
    (n * (n - 1)) / 2
}

struct GaussLegendre200 {
    xi: [f64; GL_NODES],
    w: [f64; GL_NODES],
}

fn gl_200_unit() -> &'static GaussLegendre200 {
    static GL: OnceLock<Box<GaussLegendre200>> = OnceLock::new();
    GL.get_or_init(|| {
        let mut xi = [0.0f64; GL_NODES];
        let mut w = [0.0f64; GL_NODES];
        let half = GL_NODES / 2;
        let n_f = GL_NODES as f64;
        for k in 0..half {
            let mut z = (PI * ((k as f64) + 0.75) / (n_f + 0.5)).cos();
            let mut dp = 0.0f64;
            for _ in 0..16 {
                let mut p0 = 1.0f64;
                let mut p1 = z;
                for j in 1..GL_NODES {
                    let jf = j as f64;
                    let p2 = ((2.0 * jf + 1.0) * z * p1 - jf * p0) / (jf + 1.0);
                    p0 = p1;
                    p1 = p2;
                }
                dp = n_f * (z * p1 - p0) / (z * z - 1.0);
                let dz = p1 / dp;
                z -= dz;
                if dz.abs() <= 1.0e-15 {
                    break;
                }
            }
            let wg = 2.0 / ((1.0 - z * z) * dp * dp);
            let lo_idx = k;
            let hi_idx = GL_NODES - 1 - k;
            xi[lo_idx] = 0.5 * (1.0 - z);
            xi[hi_idx] = 0.5 * (1.0 + z);
            w[lo_idx] = 0.5 * wg;
            w[hi_idx] = 0.5 * wg;
        }
        Box::new(GaussLegendre200 { xi, w })
    })
}

/// Implicit-shift QL eigensolver for a symmetric tridiagonal matrix with diagonal `d[0..n]`
/// and off-diagonal `e[0..n-1]` (`e[n-1] == 0`), updating `z0[0..n]` (initialized to `[1, 0, ..]`)
/// with the first row of the orthogonal eigenvector matrix.
fn sym_tridiag_ql_first_row(n: usize, d: &mut [f64], e: &mut [f64], z0: &mut [f64]) {
    if n <= 1 {
        return;
    }
    e[n - 1] = 0.0;
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= 1.0e-15 * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            debug_assert!(iter <= 64, "Rys QL iteration did not converge");
            if iter > 64 {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = g.hypot(1.0);
            let denom = g + if g >= 0.0 { r } else { -r };
            g = d[m] - d[l] + e[l] / denom;
            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p = 0.0f64;
            let mut i = m;
            while i > l {
                i -= 1;
                let f = s * e[i];
                let b = c * e[i];
                let ri = f.hypot(g);
                e[i + 1] = ri;
                if ri == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / ri;
                c = g / ri;
                g = d[i + 1] - p;
                let rr = (d[i] - g) * s + 2.0 * c * b;
                p = s * rr;
                d[i + 1] = g + p;
                g = c * rr - b;

                let z_ip1 = z0[i + 1];
                let z_i = z0[i];
                z0[i + 1] = s * z_i + c * z_ip1;
                z0[i] = c * z_i - s * z_ip1;
            }
            if e[l + 1] == 0.0 && i > l {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
}

/// Compute `(gamma0, alpha[0..n_max], beta[0..n_max])` of the monic Rys orthogonal polynomials
/// on `[0, 1]` with weight `e^{-t u^2}` via 200-node Gauss-Legendre discretized Stieltjes.
/// Because the three-term recurrence coefficients `(alpha_k, beta_k)` are independent of target
/// order `n <= n_max`, leading slices `alpha[..n], beta[..n]` give the exact Jacobi matrix for
/// every `1 <= n <= n_max`.
fn stieltjes_jacobi(
    n_max: usize,
    t: f64,
) -> (f64, [f64; RYS_MAX_ROOTS], [f64; RYS_MAX_ROOTS]) {
    let gl = gl_200_unit();
    let u_cut = if t > 90.25 {
        (9.5 / t.sqrt()).min(1.0)
    } else {
        1.0
    };

    let mut x_q = [0.0f64; GL_NODES];
    let mut w_q = [0.0f64; GL_NODES];
    let mut gamma0 = 0.0f64;
    for q in 0..GL_NODES {
        let u = u_cut * gl.xi[q];
        let x = u * u;
        let w = u_cut * gl.w[q] * (-t * x).exp();
        x_q[q] = x;
        w_q[q] = w;
        gamma0 += w;
    }

    let mut pi_prev = [0.0f64; GL_NODES];
    let mut pi_curr = [1.0f64; GL_NODES];
    let mut alpha = [0.0f64; RYS_MAX_ROOTS];
    let mut beta = [0.0f64; RYS_MAX_ROOTS];
    let mut gamma_k = gamma0;
    let mut beta2_prev = 0.0f64;

    for k in 0..n_max {
        let mut num = 0.0f64;
        for q in 0..GL_NODES {
            let p = pi_curr[q];
            num += w_q[q] * x_q[q] * (p * p);
        }
        let ak = num / gamma_k;
        alpha[k] = ak;

        if k + 1 < n_max {
            let mut gamma_next = 0.0f64;
            for q in 0..GL_NODES {
                let p_next = (x_q[q] - ak) * pi_curr[q] - beta2_prev * pi_prev[q];
                pi_prev[q] = pi_curr[q];
                pi_curr[q] = p_next;
                gamma_next += w_q[q] * (p_next * p_next);
            }
            let b2 = (gamma_next / gamma_k).max(0.0);
            beta[k] = b2.sqrt();
            beta2_prev = b2;
            gamma_k = gamma_next;
        }
    }
    (gamma0, alpha, beta)
}

fn solve_rys_from_jacobi(
    n: usize,
    gamma0: f64,
    alpha_src: &[f64; RYS_MAX_ROOTS],
    beta_src: &[f64; RYS_MAX_ROOTS],
    roots_u2: &mut [f64],
    weights: &mut [f64],
) {
    let mut alpha = [0.0f64; RYS_MAX_ROOTS];
    let mut beta = [0.0f64; RYS_MAX_ROOTS];
    alpha[..n].copy_from_slice(&alpha_src[..n]);
    if n > 1 {
        beta[..(n - 1)].copy_from_slice(&beta_src[..(n - 1)]);
    }
    let mut z0 = [0.0f64; RYS_MAX_ROOTS];
    z0[0] = 1.0;
    sym_tridiag_ql_first_row(n, &mut alpha[..n], &mut beta[..n], &mut z0[..n]);

    let mut pairs = [(0.0f64, 0.0f64); RYS_MAX_ROOTS];
    for i in 0..n {
        pairs[i] = (alpha[i], gamma0 * z0[i] * z0[i]);
    }
    pairs[..n].sort_by(|a, b| a.0.total_cmp(&b.0));
    for i in 0..n {
        roots_u2[i] = pairs[i].0;
        weights[i] = pairs[i].1;
    }
}

/// Exact `f64` `n`-point Rys quadrature roots `u_i^2 in (0, 1)` (sorted ascending) and positive
/// weights `w_i` for `∫_0^1 P(u^2) e^{-t u^2} du`.
/// Note: allows slightly negative `t` (`t >= -0.01`) solely for smooth central-difference
/// derivatives at `t = 0`.
pub(crate) fn rys_roots_weights(n: usize, t: f64, roots_u2: &mut [f64], weights: &mut [f64]) {
    assert!((1..=RYS_MAX_ROOTS).contains(&n));
    assert!(roots_u2.len() >= n && weights.len() >= n);
    let (gamma0, alpha, beta) = stieltjes_jacobi(n, t);
    solve_rys_from_jacobi(n, gamma0, &alpha, &beta, roots_u2, weights);
}

pub(crate) struct RysTable {
    /// Per-channel (`0..28`) and grid node (`0..=900`): `[u2, du2_dt, w, dw_dt]`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) nodes: Vec<[[f64; 4]; RYS_GRID_LEN]>,
    /// Packed GPU cubic-Hermite interval coefficients (`vec4<f32>` pairs `[u2_c0..c3]`, `[w_c0..c3]`
    /// for `k = 0..=900` across all 28 channels: `((channel * 901) + k) * 2`).
    #[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
    pub(crate) gpu_coeffs: Vec<[f32; 4]>,
}

impl RysTable {
    /// Evaluate `n`-root Rys `(u_i^2, w_i)` at `t >= 0` using `f64` cubic Hermite interpolation on
    /// `[0, RYS_T_MAX)` and `T = RYS_T_MAX` asymptotic scaling (`u^2 ∝ 1/T`, `w ∝ 1/sqrt(T)`) above.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn eval_f64(&self, n: usize, t: f64, roots_u2: &mut [f64], weights: &mut [f64]) {
        let tc = t.max(0.0);
        let base_ch = rys_channel_base(n);
        if tc >= RYS_T_MAX {
            let ratio = RYS_T_MAX / tc;
            let sqrt_ratio = ratio.sqrt();
            for i in 0..n {
                let row = self.nodes[base_ch + i][RYS_GRID_STEPS];
                roots_u2[i] = row[0] * ratio;
                weights[i] = row[2] * sqrt_ratio;
            }
            return;
        }
        let tf = tc / RYS_DT;
        let k = (tf.floor() as usize).min(RYS_GRID_STEPS - 1);
        let s = (tc - (k as f64) * RYS_DT) / RYS_DT;
        for i in 0..n {
            let ch = &self.nodes[base_ch + i];
            let p0 = ch[k];
            let p1 = ch[k + 1];
            roots_u2[i] = cubic_hermite(p0[0], p0[1] * RYS_DT, p1[0], p1[1] * RYS_DT, s);
            weights[i] = cubic_hermite(p0[2], p0[3] * RYS_DT, p1[2], p1[3] * RYS_DT, s);
        }
    }

    /// Evaluate `n`-root Rys `(u_i^2, w_i)` using the exact `f32` GPU interval table (`gpu_coeffs`)
    /// and Cody-Waite two-constant range reduction (`RYS_DT_HI_F32` + `RYS_DT_LO_F32`).
    #[cfg(test)]
    pub(crate) fn eval_gpu_f32(&self, n: usize, t: f32, roots_u2: &mut [f32], weights: &mut [f32]) {
        let tc = t.max(0.0);
        let base_ch = rys_channel_base(n);
        let t_max_f32 = RYS_T_MAX as f32;
        let (k, u, scale2, scale) = if tc >= t_max_f32 {
            let ratio = t_max_f32 / tc;
            (RYS_GRID_STEPS, 0.0f32, ratio, ratio.sqrt())
        } else {
            let kf = (tc * 20.0).floor().min((RYS_GRID_STEPS - 1) as f32);
            let ki = kf as usize;
            let rem = (tc - kf * RYS_DT_HI_F32) - kf * RYS_DT_LO_F32;
            (ki, (rem * 20.0).clamp(0.0, 1.0) - 0.5, 1.0f32, 1.0f32)
        };
        let s = u;
        for i in 0..n {
            let idx = ((base_ch + i) * RYS_GRID_LEN + k) * 2;
            let cu = self.gpu_coeffs[idx];
            let cw = self.gpu_coeffs[idx + 1];
            let u2_val = ((cu[3] * s + cu[2]) * s + cu[1]) * s + cu[0];
            let w_val = ((cw[3] * s + cw[2]) * s + cw[1]) * s + cw[0];
            roots_u2[i] = u2_val * scale2;
            weights[i] = w_val * scale;
        }
    }
}

#[inline]
fn cubic_hermite(y0: f64, m0: f64, y1: f64, m1: f64, s: f64) -> f64 {
    let c0 = y0;
    let c1 = m0;
    let c2 = 3.0 * (y1 - y0) - 2.0 * m0 - m1;
    let c3 = 2.0 * (y0 - y1) + m0 + m1;
    ((c3 * s + c2) * s + c1) * s + c0
}

#[inline]
#[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
fn cubic_hermite_coeffs_f32(y0: f64, m0: f64, y1: f64, m1: f64) -> [f32; 4] {
    // Midpoint-centered polynomial in `u = s - 0.5 in [-0.5, 0.5]` to minimize f32 Horner rounding.
    let d0 = 0.5 * (y0 + y1) + 0.125 * (m0 - m1);
    let d1 = 1.5 * (y1 - y0) - 0.25 * (m0 + m1);
    let d2 = 0.5 * (m1 - m0);
    let d3 = 2.0 * (y0 - y1) + m0 + m1;
    [d0 as f32, d1 as f32, d2 as f32, d3 as f32]
}

/// Lazily initialized global Rys quadrature table (`OnceLock`).
#[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
pub(crate) fn rys_table() -> &'static RysTable {
    static TAB: OnceLock<RysTable> = OnceLock::new();
    TAB.get_or_init(|| {
        const H_FD: f64 = 5.0e-4;
        let mut nodes = vec![[[0.0f64; 4]; RYS_GRID_LEN]; RYS_TOTAL_CHANNELS];

        let mut u0 = [0.0f64; RYS_MAX_ROOTS];
        let mut w0 = [0.0f64; RYS_MAX_ROOTS];
        let mut up1 = [0.0f64; RYS_MAX_ROOTS];
        let mut wp1 = [0.0f64; RYS_MAX_ROOTS];
        let mut up2 = [0.0f64; RYS_MAX_ROOTS];
        let mut wp2 = [0.0f64; RYS_MAX_ROOTS];
        let mut um1 = [0.0f64; RYS_MAX_ROOTS];
        let mut wm1 = [0.0f64; RYS_MAX_ROOTS];
        let mut um2 = [0.0f64; RYS_MAX_ROOTS];
        let mut wm2 = [0.0f64; RYS_MAX_ROOTS];

        let inv_12h = 1.0 / (12.0 * H_FD);
        #[allow(clippy::needless_range_loop)]
        for k in 0..RYS_GRID_LEN {
            let tk = (k as f64) * RYS_DT;
            let j0 = stieltjes_jacobi(RYS_MAX_ROOTS, tk);
            let jp1 = stieltjes_jacobi(RYS_MAX_ROOTS, tk + H_FD);
            let jp2 = stieltjes_jacobi(RYS_MAX_ROOTS, tk + 2.0 * H_FD);
            let jm1 = stieltjes_jacobi(RYS_MAX_ROOTS, tk - H_FD);
            let jm2 = stieltjes_jacobi(RYS_MAX_ROOTS, tk - 2.0 * H_FD);
            for n in 1..=RYS_MAX_ROOTS {
                let base = rys_channel_base(n);
                solve_rys_from_jacobi(n, j0.0, &j0.1, &j0.2, &mut u0[..n], &mut w0[..n]);
                solve_rys_from_jacobi(n, jp1.0, &jp1.1, &jp1.2, &mut up1[..n], &mut wp1[..n]);
                solve_rys_from_jacobi(n, jp2.0, &jp2.1, &jp2.2, &mut up2[..n], &mut wp2[..n]);
                solve_rys_from_jacobi(n, jm1.0, &jm1.1, &jm1.2, &mut um1[..n], &mut wm1[..n]);
                solve_rys_from_jacobi(n, jm2.0, &jm2.1, &jm2.2, &mut um2[..n], &mut wm2[..n]);
                for i in 0..n {
                    let du = (-up2[i] + 8.0 * up1[i] - 8.0 * um1[i] + um2[i]) * inv_12h;
                    let dw = (-wp2[i] + 8.0 * wp1[i] - 8.0 * wm1[i] + wm2[i]) * inv_12h;
                    nodes[base + i][k] = [u0[i], du, w0[i], dw];
                }
            }
        }

        let mut gpu_coeffs = Vec::with_capacity(RYS_TOTAL_CHANNELS * RYS_GRID_LEN * 2);
        for ch_nodes in &nodes {
            for k in 0..RYS_GRID_STEPS {
                let p0 = ch_nodes[k];
                let p1 = ch_nodes[k + 1];
                gpu_coeffs.push(cubic_hermite_coeffs_f32(
                    p0[0],
                    p0[1] * RYS_DT,
                    p1[0],
                    p1[1] * RYS_DT,
                ));
                gpu_coeffs.push(cubic_hermite_coeffs_f32(
                    p0[2],
                    p0[3] * RYS_DT,
                    p1[2],
                    p1[3] * RYS_DT,
                ));
            }
            let p_end = ch_nodes[RYS_GRID_STEPS];
            gpu_coeffs.push([p_end[0] as f32, 0.0, 0.0, 0.0]);
            gpu_coeffs.push([p_end[2] as f32, 0.0, 0.0, 0.0]);
        }

        RysTable { nodes, gpu_coeffs }
    })
}

/// Evaluate Hermite Coulomb auxiliary integrals `R^0_{t,u,v}(gamma, d)` for all `t + u + v <= l`
/// via `n = floor(l / 2) + 1`-point Rys quadrature (`R_tuv = Σ_i w_i g_t(X) g_u(Y) g_v(Z)`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn hermite_coulomb_r_rys(
    l: usize,
    gamma: f64,
    d: [f64; 3],
    out: &mut [f64; MAX_HERMITE_LEN],
) {
    let l_cap = l.min(MAX_L_SUM);
    let hlen = (l_cap + 1) * (l_cap + 2) * (l_cap + 3) / 6;
    out[..hlen].fill(0.0);

    let n = l_cap / 2 + 1;
    let t_arg = gamma * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    let mut u2 = [0.0f64; RYS_MAX_ROOTS];
    let mut w = [0.0f64; RYS_MAX_ROOTS];
    rys_roots_weights(n, t_arg, &mut u2[..n], &mut w[..n]);

    let mut gx = [0.0f64; MAX_L_SUM + 1];
    let mut gy = [0.0f64; MAX_L_SUM + 1];
    let mut gz = [0.0f64; MAX_L_SUM + 1];

    for r_idx in 0..n {
        let s = -2.0 * gamma * u2[r_idx];
        let wr = w[r_idx];
        gx[0] = 1.0;
        gy[0] = 1.0;
        gz[0] = 1.0;
        if l_cap >= 1 {
            gx[1] = s * d[0];
            gy[1] = s * d[1];
            gz[1] = s * d[2];
            for k in 1..l_cap {
                let kf = k as f64;
                gx[k + 1] = s * (d[0] * gx[k] + kf * gx[k - 1]);
                gy[k + 1] = s * (d[1] * gy[k] + kf * gy[k - 1]);
                gz[k + 1] = s * (d[2] * gz[k] + kf * gz[k - 1]);
            }
        }
        for ord in 0..=l_cap {
            for t in (0..=ord).rev() {
                let wx_gx = wr * gx[t];
                let rem = ord - t;
                for u in (0..=rem).rev() {
                    let v = rem - u;
                    out[hermite_idx(t, u, v)] += wx_gx * gy[u] * gz[v];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::boys::boys_series_exact;
    use crate::chem::esp::{hermite_coulomb_r, hermite_len};

    #[test]
    fn rys_reproduces_boys_moments() {
        let mut t_samples = vec![
            0.0, 1.0e-10, 1.0e-6, 1.0e-3, 0.0125, 0.05, 0.37, 1.25, 4.8, 12.3, 24.9, 39.975,
            44.975, 45.0, 45.025, 52.5, 60.0,
        ];
        for k in 0..=120 {
            t_samples.push(0.5 * (k as f64));
        }

        let mut u2 = [0.0f64; RYS_MAX_ROOTS];
        let mut w = [0.0f64; RYS_MAX_ROOTS];
        let mut f_ref = [0.0f64; 2 * RYS_MAX_ROOTS];

        for n in 1..=RYS_MAX_ROOTS {
            for &t in &t_samples {
                rys_roots_weights(n, t, &mut u2[..n], &mut w[..n]);
                for i in 0..n {
                    assert!(
                        u2[i] > 0.0 && u2[i] < 1.0 && w[i] > 0.0,
                        "n={n} t={t}: invalid root/weight u2={} w={}",
                        u2[i],
                        w[i]
                    );
                    if i > 0 {
                        assert!(u2[i] > u2[i - 1], "n={n} t={t}: roots not strictly sorted");
                    }
                }
                boys_series_exact(2 * n - 1, t, &mut f_ref[..2 * n]);
                for (m, &fm_exact) in f_ref[..2 * n].iter().enumerate() {
                    let mut quad = 0.0f64;
                    for i in 0..n {
                        quad += w[i] * u2[i].powi(m as i32);
                    }
                    let err = (quad - fm_exact).abs();
                    assert!(
                        err <= 1.0e-12 * fm_exact.abs().max(1.0e-30),
                        "n={n} t={t} m={m}: quad={quad:.15e} exact={fm_exact:.15e} err={err:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    fn rys_r_matches_recurrence_all_l() {
        let dirs: [[f64; 3]; 4] = [
            [0.62, -0.48, 0.620_322_496_770_833],
            [-0.91, 0.29, -0.2963106478005811],
            [1.0, 0.0, 0.0],
            [0.33, 0.77, -0.5458937625582472],
        ];
        let mut t_vals = vec![
            0.0, 1.0e-8, 1.0e-4, 0.023, 0.19, 0.85, 2.7, 7.4, 15.6, 29.8, 44.98, 45.0, 45.05, 60.0,
        ];
        for k in 1..=30 {
            t_vals.push(2.0 * (k as f64));
        }

        let mut boys = [0.0f64; MAX_L_SUM + 1];
        let mut r_ref = [0.0f64; MAX_HERMITE_LEN];
        let mut tmp = [0.0f64; MAX_HERMITE_LEN];
        let mut r_rys = [0.0f64; MAX_HERMITE_LEN];

        for &gamma in &[0.35_f64, 2.4, 18.0] {
            for &t in &t_vals {
                let r_len = (t / gamma).sqrt();
                for &u in &dirs {
                    let d = [r_len * u[0], r_len * u[1], r_len * u[2]];
                    let t_eff = gamma * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                    boys_series_exact(MAX_L_SUM, t_eff, &mut boys);
                    for l in 0..=MAX_L_SUM {
                        hermite_coulomb_r(
                            l,
                            gamma,
                            d[0],
                            d[1],
                            d[2],
                            &boys[..=l],
                            &mut r_ref,
                            &mut tmp,
                        );
                        hermite_coulomb_r_rys(l, gamma, d, &mut r_rys);
                        let hlen = hermite_len(l);
                        let max_mag = r_ref[..hlen]
                            .iter()
                            .fold(0.0f64, |acc, &v| acc.max(v.abs()))
                            .max(1.0e-30);
                        for idx in 0..hlen {
                            let diff = (r_rys[idx] - r_ref[idx]).abs();
                            let tol = 1.0e-10 * r_ref[idx].abs().max(1.0e-2 * max_mag);
                            assert!(
                                diff <= tol,
                                "l={l} gamma={gamma} t={t} idx={idx}: rys={:.12e} ref={:.12e} diff={diff:.3e} tol={tol:.3e}",
                                r_rys[idx],
                                r_ref[idx],
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rys_table_interpolation_f32_accuracy() {
        let tab = rys_table();
        let mut t_samples = Vec::with_capacity(1810);
        for k in 0..900 {
            t_samples.push((k as f64 + 0.37) * RYS_DT);
            t_samples.push((k as f64 + 0.50) * RYS_DT);
        }
        t_samples.extend_from_slice(&[
            0.0, 1.0e-6, 0.001, 44.95, 44.99, 45.0, 45.01, 45.5, 50.0, 60.0,
        ]);

        let mut u2_ex32 = [0.0f64; RYS_MAX_ROOTS];
        let mut w_ex32 = [0.0f64; RYS_MAX_ROOTS];
        let mut u2_f64 = [0.0f64; RYS_MAX_ROOTS];
        let mut w_f64 = [0.0f64; RYS_MAX_ROOTS];
        let mut u2_f32 = [0.0f32; RYS_MAX_ROOTS];
        let mut w_f32 = [0.0f32; RYS_MAX_ROOTS];

        for n in 1..=RYS_MAX_ROOTS {
            for &t in &t_samples {
                let t32 = t as f32;
                let t32_f64 = t32 as f64;
                rys_roots_weights(n, t32_f64, &mut u2_ex32[..n], &mut w_ex32[..n]);
                tab.eval_f64(n, t, &mut u2_f64[..n], &mut w_f64[..n]);
                tab.eval_gpu_f32(n, t32, &mut u2_f32[..n], &mut w_f32[..n]);

                let mut f_ref64 = [0.0f64; 2 * RYS_MAX_ROOTS];
                let mut f_ref32 = [0.0f64; 2 * RYS_MAX_ROOTS];
                boys_series_exact(2 * n - 1, t, &mut f_ref64[..2 * n]);
                boys_series_exact(2 * n - 1, t32_f64, &mut f_ref32[..2 * n]);

                let mut u2_ref32 = [0.0f64; RYS_MAX_ROOTS];
                let mut w_ref32 = [0.0f64; RYS_MAX_ROOTS];
                tab.eval_f64(n, t32_f64, &mut u2_ref32[..n], &mut w_ref32[..n]);
                for i in 0..n {
                    assert!(
                        u2_f32[i] > 0.0 && w_f32[i] > 0.0,
                        "f32 table n={n} t={t} i={i}: non-positive root/weight u2={} w={}",
                        u2_f32[i],
                        w_f32[i]
                    );
                    // Verify f32 GPU evaluation vs f64 table/asymptotic model everywhere in [0, 60].
                    let rel_u_model =
                        ((u2_f32[i] as f64) - u2_ref32[i]).abs() / u2_ref32[i].abs().max(1.0e-12);
                    let rel_w_model =
                        ((w_f32[i] as f64) - w_ref32[i]).abs() / w_ref32[i].abs().max(1.0e-12);
                    assert!(
                        rel_u_model <= 2.0e-7 && rel_w_model <= 2.0e-7,
                        "f32 vs f64 table n={n} t={t} i={i}: rel_u={rel_u_model:.3e} rel_w={rel_w_model:.3e}"
                    );
                    // On the [0, RYS_T_MAX] interpolation domain (and for n <= 6 on [0, 60]),
                    // individual roots/weights also match finite-[0, 1] Stieltjes to <= 2e-7.
                    // For n = 7 at t > 45, outermost weights (w_6 ~ 2e-11) are 1e-10 of F_0(t), so
                    // normalize weight difference against max(|w_i|, 1e-3 * F_0(t)) while moments
                    // below verify full quadrature accuracy across all m < 2n.
                    let (u_scale, w_scale) = if t32_f64 <= RYS_T_MAX || n <= 6 {
                        (u2_ex32[i].abs().max(1.0e-12), w_ex32[i].abs().max(1.0e-12))
                    } else {
                        (
                            u2_ex32[i].abs().max(1.0e-3),
                            w_ex32[i].abs().max(1.0e-2 * f_ref32[0]),
                        )
                    };
                    let rel_u = ((u2_f32[i] as f64) - u2_ex32[i]).abs() / u_scale;
                    let rel_w = ((w_f32[i] as f64) - w_ex32[i]).abs() / w_scale;
                    let rw_tol = if t32_f64 <= RYS_T_MAX || n <= 6 {
                        2.0e-7
                    } else {
                        1.5e-6
                    };
                    assert!(
                        rel_u <= rw_tol && rel_w <= rw_tol,
                        "f32 table root/weight n={n} t={t} i={i}: rel_u={rel_u:.3e} rel_w={rel_w:.3e} tol={rw_tol:.3e}"
                    );
                }
                for m in 0..(2 * n) {
                    let tab64_m: f64 = (0..n).map(|i| w_f64[i] * u2_f64[i].powi(m as i32)).sum();
                    let tab32_m: f64 = (0..n)
                        .map(|i| (w_f32[i] as f64) * (u2_f32[i] as f64).powi(m as i32))
                        .sum();
                    let rel64 =
                        (tab64_m - f_ref64[m]).abs() / f_ref64[m].abs().max(1.0e-30);
                    let rel32 =
                        (tab32_m - f_ref32[m]).abs() / f_ref32[m].abs().max(1.0e-30);
                    assert!(
                        rel64 <= 2.0e-7,
                        "f64 table n={n} t={t} m={m}: tab={tab64_m:.10e} exact={:.10e} rel={rel64:.3e}",
                        f_ref64[m]
                    );
                    // Condition number of `w * u2^m` with respect to 1-ULP f32 root/weight rounding is `m + 1`.
                    let mom32_tol = 2.0e-7 + ((m + 1) as f64) * (f32::EPSILON as f64);
                    assert!(
                        rel32 <= mom32_tol,
                        "f32 table n={n} t={t} m={m}: tab={tab32_m:.10e} exact={:.10e} rel={rel32:.3e} tol={mom32_tol:.3e}",
                        f_ref32[m]
                    );
                }
            }
        }
    }
}
