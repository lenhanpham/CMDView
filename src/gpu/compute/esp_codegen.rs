//! Straight-line WGSL code generator for dense, register-resident Hermite Coulomb recurrences
//! (`l <= 4`, Tiers 0 and 1).

use crate::chem::esp::{hermite_idx, hermite_len};
use std::fmt::Write;

fn double_factorial_odd(n: usize) -> u64 {
    (1..=n).map(|k| (2 * k - 1) as u64).product()
}

/// Emit `fn eval_pair_l{l}(d: vec3<f32>, gamma: f32, w_base: u32, boys: array<f32, {l+1}>) -> f32`
/// reading dense zero-padded scale-invariant weights from `weight_array[w_base + i]`.
pub(crate) fn gen_pair_eval_wgsl_from(l: usize, weight_array: &str) -> String {
    let mut out = String::with_capacity(512 + hermite_len(l) * 96);
    let lp1 = l + 1;
    let _ = writeln!(
        out,
        "fn eval_pair_l{l}(d: vec3<f32>, gamma: f32, w_base: u32, boys: array<f32, {lp1}>) -> f32 {{"
    );
    let _ = writeln!(out, "    let dist2 = dot(d, d);");
    let _ = writeln!(out, "    let dist = sqrt(dist2);");
    let _ = writeln!(out, "    let inv_dist = select(0.0, 1.0 / dist, dist > 1e-6);");
    let _ = writeln!(out, "    let t_arg = gamma * dist2;");
    let _ = writeln!(out, "    let is_asymp = t_arg >= BOYS_T_MAX_F32;");
    let _ = writeln!(out, "    let s2g = sqrt(2.0 * max(gamma, 1e-37));");
    let _ = writeln!(out, "    let inv_s2g = 1.0 / s2g;");
    let _ = writeln!(out, "    let asymp_f0 = 1.25331414 * inv_dist * inv_s2g;");

    if l == 0 {
        let _ = writeln!(out, "    let r_0_0 = select(boys[0], asymp_f0, is_asymp);");
        let _ = writeln!(out, "    return {weight_array}[w_base + 0u] * r_0_0;");
        let _ = writeln!(out, "}}");
        return out;
    }

    let _ = writeln!(out, "    let ds = d * select(s2g, inv_dist, is_asymp);");
    let _ = writeln!(out, "    let p_step = select(1.0, inv_dist * inv_s2g, is_asymp);");
    let _ = writeln!(out, "    let p_0 = 1.0;");
    for ord in 1..=l {
        let prev = ord - 1;
        let _ = writeln!(out, "    let p_{ord} = p_{prev} * p_step;");
    }

    for n in 0..=l {
        let df = double_factorial_odd(n) as f64;
        let sign = if n % 2 == 0 { "" } else { "-" };
        let _ = writeln!(
            out,
            "    let s_{n} = {sign}select(boys[{n}], {df:.1} * asymp_f0, is_asymp);"
        );
    }

    let _ = writeln!(out, "    let r_{l}_0 = s_{l};");
    for n in (0..l).rev() {
        let max_ord = l - n;
        let np1 = n + 1;
        let _ = writeln!(out, "    let r_{n}_0 = s_{n};");
        for ord in 1..=max_ord {
            for t in (0..=ord).rev() {
                for u in (0..=(ord - t)).rev() {
                    let v = ord - t - u;
                    let hi = hermite_idx(t, u, v);
                    let rhs = if t > 0 {
                        let hi1 = hermite_idx(t - 1, u, v);
                        if t > 1 {
                            let hi2 = hermite_idx(t - 2, u, v);
                            let c = (t - 1) as f64;
                            format!("ds.x * r_{np1}_{hi1} + {c:.1} * r_{np1}_{hi2}")
                        } else {
                            format!("ds.x * r_{np1}_{hi1}")
                        }
                    } else if u > 0 {
                        let hi1 = hermite_idx(0, u - 1, v);
                        if u > 1 {
                            let hi2 = hermite_idx(0, u - 2, v);
                            let c = (u - 1) as f64;
                            format!("ds.y * r_{np1}_{hi1} + {c:.1} * r_{np1}_{hi2}")
                        } else {
                            format!("ds.y * r_{np1}_{hi1}")
                        }
                    } else {
                        let hi1 = hermite_idx(0, 0, v - 1);
                        if v > 1 {
                            let hi2 = hermite_idx(0, 0, v - 2);
                            let c = (v - 1) as f64;
                            format!("ds.z * r_{np1}_{hi1} + {c:.1} * r_{np1}_{hi2}")
                        } else {
                            format!("ds.z * r_{np1}_{hi1}")
                        }
                    };
                    if n == 0 {
                        let _ = writeln!(out, "    let r_0_{hi} = ({rhs}) * p_{ord};");
                    } else {
                        let _ = writeln!(out, "    let r_{n}_{hi} = {rhs};");
                    }
                }
            }
        }
    }

    let hlen = hermite_len(l);
    let _ = writeln!(out, "    var sum = {weight_array}[w_base + 0u] * r_0_0;");
    for i in 1..hlen {
        let _ = writeln!(out, "    sum = sum + {weight_array}[w_base + {i}u] * r_0_{i};");
    }
    let _ = writeln!(out, "    return sum;");
    let _ = writeln!(out, "}}");
    out
}

/// Emit `fn eval_pair_l{l}` reading dense weights from `@binding(6) wts`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn gen_pair_eval_wgsl(l: usize) -> String {
    gen_pair_eval_wgsl_from(l, "wts")
}

fn gen_boys_fixed_wgsl(l: usize) -> String {
    let mut out = String::with_capacity(512);
    let lp1 = l + 1;
    let zeros = std::iter::repeat_n("0.0", lp1).collect::<Vec<_>>().join(", ");
    let _ = writeln!(out, "fn boys_for_l{l}(t: f32) -> array<f32, {lp1}> {{");
    let _ = writeln!(out, "    if (t >= BOYS_T_MAX_F32) {{");
    let _ = writeln!(out, "        return array<f32, {lp1}>({zeros});");
    let _ = writeln!(out, "    }}");
    if l == 0 {
        let _ = writeln!(out, "    return array<f32, 1>(boys_table_f0(t));");
        let _ = writeln!(out, "}}");
        return out;
    }
    let _ = writeln!(out, "    let tc = max(t, 0.0);");
    let _ = writeln!(out, "    let k = min(u32(round(tc * 20.0)), BOYS_TAB_MAX_K);");
    let _ = writeln!(out, "    let delta = f32(k) * 0.05 - tc;");
    let _ = writeln!(out, "    let base = k * BOYS_TAB_M + {l}u;");
    let _ = writeln!(out, "    var f_{l} = boys_tab[base + 5u] * (1.0 / 120.0);");
    let _ = writeln!(out, "    f_{l} = f_{l} * delta + boys_tab[base + 4u] * (1.0 / 24.0);");
    let _ = writeln!(out, "    f_{l} = f_{l} * delta + boys_tab[base + 3u] * (1.0 / 6.0);");
    let _ = writeln!(out, "    f_{l} = f_{l} * delta + boys_tab[base + 2u] * 0.5;");
    let _ = writeln!(out, "    f_{l} = f_{l} * delta + boys_tab[base + 1u];");
    let _ = writeln!(out, "    f_{l} = f_{l} * delta + boys_tab[base];");
    let _ = writeln!(out, "    let exp_mt = exp(-tc);");
    let _ = writeln!(out, "    let two_t = 2.0 * tc;");
    for m in (0..l).rev() {
        let mp1 = m + 1;
        let denom = (2 * m + 1) as f64;
        let _ = writeln!(
            out,
            "    let f_{m} = (two_t * f_{mp1} + exp_mt) * (1.0 / {denom:.1});"
        );
    }
    let elems = (0..=l).map(|m| format!("f_{m}")).collect::<Vec<_>>().join(", ");
    let _ = writeln!(out, "    return array<f32, {lp1}>({elems});");
    let _ = writeln!(out, "}}");
    out
}

/// Emit fixed-order Boys helpers plus `fn eval_pair_dense(p_gamma, info, c) -> f32` dispatching
/// `l in l_min..=l_max` via a `switch`.
pub(crate) fn gen_tier_dispatch_wgsl(l_min: usize, l_max: usize) -> String {
    assert!(l_min <= l_max, "invalid angular range {l_min}..={l_max}");
    let mut out = String::new();
    for l in l_min..=l_max {
        out.push_str(&gen_boys_fixed_wgsl(l));
        out.push('\n');
    }
    let _ = writeln!(
        out,
        "fn eval_pair_dense(p_gamma: vec4<f32>, info: vec4<u32>, c: vec3<f32>) -> f32 {{"
    );
    let _ = writeln!(out, "    let d = p_gamma.xyz - c;");
    let _ = writeln!(out, "    let gamma = p_gamma.w;");
    let _ = writeln!(out, "    let t_arg = gamma * dot(d, d);");
    let _ = writeln!(out, "    let w_base = info.x;");
    if l_min == l_max {
        let _ = writeln!(
            out,
            "    return eval_pair_l{l_min}(d, gamma, w_base, boys_for_l{l_min}(t_arg));"
        );
    } else {
        let _ = writeln!(out, "    let l = clamp(info.z, {l_min}u, {l_max}u);");
        let _ = writeln!(out, "    switch (l) {{");
        for l in l_min..l_max {
            let _ = writeln!(
                out,
                "        case {l}u: {{ return eval_pair_l{l}(d, gamma, w_base, boys_for_l{l}(t_arg)); }}"
            );
        }
        let _ = writeln!(
            out,
            "        default: {{ return eval_pair_l{l_max}(d, gamma, w_base, boys_for_l{l_max}(t_arg)); }}"
        );
        let _ = writeln!(out, "    }}");
    }
    let _ = writeln!(out, "}}");
    out
}

/// Emit the complete generated WGSL block (`eval_pair_l*` + Boys helpers + `eval_pair_dense`)
/// for `l in l_min..=l_max`.
pub(crate) fn gen_tier_block_wgsl_from(
    l_min: usize,
    l_max: usize,
    weight_array: &str,
) -> String {
    let mut out = String::new();
    for l in l_min..=l_max {
        out.push_str(&gen_pair_eval_wgsl_from(l, weight_array));
        out.push('\n');
    }
    out.push_str(&gen_tier_dispatch_wgsl(l_min, l_max));
    out
}

/// Emit the complete generated WGSL block reading tiled dense weights from `wg_w`.
pub(crate) fn gen_tier_block_wgsl(l_min: usize, l_max: usize) -> String {
    gen_tier_block_wgsl_from(l_min, l_max, "wg_w")
}

/// Emit `fn eval_l2p(p: vec3<f32>, center: vec3<f32>) -> f32` evaluating the order-`p_loc`
/// Taylor local expansion in `wg_local[0..hermite_len(p_loc)]` via constant-index nested 3D Horner.
pub(crate) fn gen_l2p_wgsl(p_loc: usize) -> String {
    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "fn eval_l2p(p: vec3<f32>, center: vec3<f32>) -> f32 {{");
    let _ = writeln!(out, "    let d = p - center;");
    for a in (0..=p_loc).rev() {
        let b_max = p_loc - a;
        for b in (0..=b_max).rev() {
            let c_max = b_max - b;
            let idx_top = hermite_idx(a, b, c_max);
            if c_max == 0 {
                let _ = writeln!(out, "    let hz_{a}_{b} = wg_local[{idx_top}u];");
            } else {
                let _ = writeln!(out, "    var hz_{a}_{b} = wg_local[{idx_top}u];");
                for c in (0..c_max).rev() {
                    let idx = hermite_idx(a, b, c);
                    let _ = writeln!(
                        out,
                        "    hz_{a}_{b} = hz_{a}_{b} * d.z + wg_local[{idx}u];"
                    );
                }
            }
        }
        if b_max == 0 {
            let _ = writeln!(out, "    let hy_{a} = hz_{a}_0;");
        } else {
            let _ = writeln!(out, "    var hy_{a} = hz_{a}_{b_max};");
            for b in (0..b_max).rev() {
                let _ = writeln!(out, "    hy_{a} = hy_{a} * d.y + hz_{a}_{b};");
            }
        }
    }
    if p_loc == 0 {
        let _ = writeln!(out, "    return hy_0;");
    } else {
        let _ = writeln!(out, "    var hx = hy_{p_loc};");
        for a in (0..p_loc).rev() {
            let _ = writeln!(out, "    hx = hx * d.x + hy_{a};");
        }
        let _ = writeln!(out, "    return hx;");
    }
    let _ = writeln!(out, "}}");
    out
}

/// Write the Rys 1D polynomial preamble and root loop header up to `gx_0..gx_{l_max}`,
/// `gy_0..gy_{l_max}`, `gz_0..gz_{l_max}` in scalar registers.
fn write_rys_loop_head(out: &mut String, l_max: usize, dynamic_l: bool) {
    use crate::chem::rys::{
        RYS_DT_HI_F32, RYS_DT_LO_F32, RYS_GRID_LEN, RYS_GRID_STEPS, rys_channel_base,
    };

    let _ = writeln!(out, "    let dist2 = dot(d, d);");
    let _ = writeln!(out, "    let dist = sqrt(dist2);");
    let _ = writeln!(out, "    let g_pos = max(gamma, 1e-37);");
    let _ = writeln!(out, "    let sqrt_g = sqrt(g_pos);");
    let _ = writeln!(out, "    let sqrt_t = sqrt_g * dist;");
    let _ = writeln!(out, "    let is_asymp = sqrt_t >= 6.7082039;");
    let _ = writeln!(out, "    var k_idx = {RYS_GRID_STEPS}u;");
    let _ = writeln!(out, "    var s_arg = 0.0;");
    let _ = writeln!(out, "    var scale = 1.0;");
    let _ = writeln!(out, "    var scale2 = 1.0;");
    let _ = writeln!(out, "    var d_eff = vec3<f32>(0.0);");
    let _ = writeln!(out, "    if (is_asymp) {{");
    let _ = writeln!(out, "        scale = 6.7082039 / max(sqrt_t, 6.7082039);");
    let _ = writeln!(out, "        scale2 = scale * scale;");
    let _ = writeln!(
        out,
        "        let inv_dist = select(0.0, 1.0 / dist, dist > 1e-12);"
    );
    let _ = writeln!(out, "        d_eff = (9.4868330 * scale * inv_dist) * d;");
    let _ = writeln!(out, "    }} else {{");
    let _ = writeln!(out, "        let t_arg = sqrt_t * sqrt_t;");
    let _ = writeln!(
        out,
        "        let kf = min(floor(t_arg * 20.0), {:.1});",
        (RYS_GRID_STEPS - 1) as f64
    );
    let _ = writeln!(out, "        k_idx = u32(kf);");
    let _ = writeln!(
        out,
        "        let rem = (t_arg - kf * {RYS_DT_HI_F32:.9e}) - kf * {RYS_DT_LO_F32:.9e};"
    );
    let _ = writeln!(out, "        s_arg = clamp(rem * 20.0, 0.0, 1.0) - 0.5;");
    let _ = writeln!(out, "        d_eff = (1.41421356 * sqrt_g) * d;");
    let _ = writeln!(out, "    }}");
    if dynamic_l {
        let _ = writeln!(out, "    let n_roots = (l >> 1u) + 1u;");
        let _ = writeln!(out, "    let ch_base = (n_roots * (n_roots - 1u)) >> 1u;");
    } else {
        let n_roots = l_max / 2 + 1;
        let ch_base = rys_channel_base(n_roots);
        let _ = writeln!(out, "    let n_roots = {n_roots}u;");
        let _ = writeln!(out, "    let ch_base = {ch_base}u;");
    }
    let _ = writeln!(out, "    var total_sum = 0.0;");
    let _ = writeln!(out, "    for (var ri = 0u; ri < n_roots; ri = ri + 1u) {{");
    let _ = writeln!(
        out,
        "        let tab_idx = ((ch_base + ri) * {RYS_GRID_LEN}u + k_idx) * 2u;"
    );
    let _ = writeln!(out, "        let cu = rys_tab[tab_idx];");
    let _ = writeln!(out, "        let cw = rys_tab[tab_idx + 1u];");
    let _ = writeln!(
        out,
        "        let u2_val = ((cu.w * s_arg + cu.z) * s_arg + cu.y) * s_arg + cu.x;"
    );
    let _ = writeln!(
        out,
        "        let w_val = ((cw.w * s_arg + cw.z) * s_arg + cw.y) * s_arg + cw.x;"
    );
    let _ = writeln!(out, "        let q = -u2_val * scale2;");
    let _ = writeln!(out, "        let b_vec = (-u2_val) * d_eff;");
    let _ = writeln!(out, "        let w_root = w_val * scale;");
    let _ = writeln!(out, "        let gx_0 = 1.0;");
    let _ = writeln!(out, "        let gy_0 = 1.0;");
    let _ = writeln!(out, "        let gz_0 = 1.0;");
    if l_max >= 1 {
        let _ = writeln!(out, "        let gx_1 = b_vec.x;");
        let _ = writeln!(out, "        let gy_1 = b_vec.y;");
        let _ = writeln!(out, "        let gz_1 = b_vec.z;");
        for k in 1..l_max {
            let kp1 = k + 1;
            let km1 = k - 1;
            let kf = k as f64;
            let _ = writeln!(out, "        let q_{k} = {kf:.1} * q;");
            let _ = writeln!(
                out,
                "        let gx_{kp1} = b_vec.x * gx_{k} + q_{k} * gx_{km1};"
            );
            let _ = writeln!(
                out,
                "        let gy_{kp1} = b_vec.y * gy_{k} + q_{k} * gy_{km1};"
            );
            let _ = writeln!(
                out,
                "        let gz_{kp1} = b_vec.z * gz_{k} + q_{k} * gz_{km1};"
            );
        }
    }
}

/// Write pure immutable `let` contractions for all terms with `t + u + v <= l_base` into `var root_sum`.
fn write_rys_base_contraction(out: &mut String, l_base: usize, weight_array: &str) {
    for t in 0..=l_base {
        let u_max = l_base - t;
        let _ = write!(out, "        let bt_{t} = ");
        for u in 0..=u_max {
            if u > 0 {
                let _ = write!(out, " + ");
            }
            let v_max = u_max - u;
            let hi0 = hermite_idx(t, u, 0);
            if v_max == 0 {
                if u == 0 {
                    let _ = write!(out, "{weight_array}[w_base + {hi0}u]");
                } else {
                    let _ = write!(out, "gy_{u} * {weight_array}[w_base + {hi0}u]");
                }
            } else {
                if u > 0 {
                    let _ = write!(out, "gy_{u} * (");
                } else {
                    let _ = write!(out, "(");
                }
                let _ = write!(out, "{weight_array}[w_base + {hi0}u]");
                for v in 1..=v_max {
                    let hi = hermite_idx(t, u, v);
                    let _ = write!(out, " + {weight_array}[w_base + {hi}u] * gz_{v}");
                }
                let _ = write!(out, ")");
            }
        }
        let _ = writeln!(out, ";");
    }
    let _ = write!(out, "        var root_sum = bt_0");
    for t in 1..=l_base {
        let _ = write!(out, " + gx_{t} * bt_{t}");
    }
    let _ = writeln!(out, ";");
}

/// Write a single homogeneous order shell (`t + u + v == ord`) inside `if (l >= {ord}u)` using
/// immutable `let` bindings so higher `l` shares all lower-order Hermite indices (`0..hermite_len(ord-1)`).
fn write_rys_order_shell(out: &mut String, ord: usize, weight_array: &str) {
    let _ = writeln!(out, "        if (l >= {ord}u) {{");
    for t in 0..=ord {
        let rem = ord - t;
        let _ = write!(out, "            let sh_{ord}_{t} = ");
        for u in 0..=rem {
            if u > 0 {
                let _ = write!(out, " + ");
            }
            let v = rem - u;
            let hi = hermite_idx(t, u, v);
            match (u, v) {
                (0, 0) => {
                    let _ = write!(out, "{weight_array}[w_base + {hi}u]");
                }
                (0, _) => {
                    let _ = write!(out, "{weight_array}[w_base + {hi}u] * gz_{v}");
                }
                (_, 0) => {
                    let _ = write!(out, "gy_{u} * {weight_array}[w_base + {hi}u]");
                }
                _ => {
                    let _ = write!(out, "(gy_{u} * gz_{v}) * {weight_array}[w_base + {hi}u]");
                }
            }
        }
        let _ = writeln!(out, ";");
    }
    let _ = write!(out, "            root_sum = root_sum + sh_{ord}_0");
    for t in 1..=ord {
        let _ = write!(out, " + gx_{t} * sh_{ord}_{t}");
    }
    let _ = writeln!(out, ";");
    let _ = writeln!(out, "        }}");
}

/// Emit constant-index Rys-quadrature WGSL function `fn eval_pair_rys_l{l}` (`l in 5..=12`)
/// reading dense zero-padded scale-invariant weights from `weight_array[w_base + i]` and cubic
/// Hermite root/weight coefficients from `@binding(12) rys_tab: array<vec4<f32>>`.
pub(crate) fn gen_pair_eval_rys_wgsl_from(l: usize, weight_array: &str) -> String {
    let mut out = String::with_capacity(1024 + hermite_len(l) * 32);
    let _ = writeln!(
        out,
        "fn eval_pair_rys_l{l}(d: vec3<f32>, gamma: f32, w_base: u32) -> f32 {{"
    );
    write_rys_loop_head(&mut out, l, false);
    write_rys_base_contraction(&mut out, l, weight_array);
    let _ = writeln!(out, "        total_sum = total_sum + w_root * root_sum;");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "    return total_sum;");
    let _ = writeln!(out, "}}");
    out
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn gen_pair_eval_rys_wgsl(l: usize) -> String {
    gen_pair_eval_rys_wgsl_from(l, "wts")
}

/// Emit the compact graded-order Rys-quadrature WGSL tier block (`eval_pair_rys_l{l_max}` +
/// `eval_pair_dense`) for `l in l_min..=l_max` reading tiled dense weights from `wg_w`.
/// Exploits `hermite_idx`'s total-order grading so `ord <= l_min` is emitted once and each higher
/// order shell `ord in (l_min + 1)..=l_max` is gated on `l >= ord`, cutting Tier-3 HLSL AST size
/// and DX12 FXC compile time by two orders of magnitude while keeping 100% scalar-register evaluation.
pub(crate) fn gen_rys_tier_block_wgsl(l_min: usize, l_max: usize) -> String {
    let mut out = String::with_capacity(1024 + hermite_len(l_max) * 36);
    let _ = writeln!(
        out,
        "fn eval_pair_rys_l{l_max}(d: vec3<f32>, gamma: f32, w_base: u32, l: u32) -> f32 {{"
    );
    write_rys_loop_head(&mut out, l_max, true);
    write_rys_base_contraction(&mut out, l_min, "wg_w");
    for ord in (l_min + 1)..=l_max {
        write_rys_order_shell(&mut out, ord, "wg_w");
    }
    let _ = writeln!(out, "        total_sum = total_sum + w_root * root_sum;");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "    return total_sum;");
    let _ = writeln!(out, "}}");
    out.push('\n');
    let _ = writeln!(
        out,
        "fn eval_pair_dense(p_gamma: vec4<f32>, info: vec4<u32>, c: vec3<f32>) -> f32 {{"
    );
    let _ = writeln!(out, "    let d = p_gamma.xyz - c;");
    let _ = writeln!(out, "    let gamma = p_gamma.w;");
    let _ = writeln!(out, "    let w_base = info.x;");
    let _ = writeln!(out, "    let l = clamp(info.z, {l_min}u, {l_max}u);");
    let _ = writeln!(out, "    return eval_pair_rys_l{l_max}(d, gamma, w_base, l);");
    let _ = writeln!(out, "}}");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::esp::hermite_len;

    fn is_non_storage_array_base(
        fun: &naga::Function,
        types: &naga::UniqueArena<naga::Type>,
        mut base: naga::Handle<naga::Expression>,
    ) -> bool {
        loop {
            match fun.expressions[base] {
                naga::Expression::GlobalVariable(_) => return false,
                naga::Expression::LocalVariable(lv) => {
                    return matches!(
                        types[fun.local_variables[lv].ty].inner,
                        naga::TypeInner::Array { .. }
                    );
                }
                naga::Expression::FunctionArgument(idx) => {
                    return matches!(
                        types[fun.arguments[idx as usize].ty].inner,
                        naga::TypeInner::Array { .. }
                    );
                }
                naga::Expression::Compose { ty, .. } => {
                    return matches!(types[ty].inner, naga::TypeInner::Array { .. });
                }
                naga::Expression::Load { pointer } => {
                    base = pointer;
                }
                _ => return false,
            }
        }
    }

    #[test]
    fn generated_eval_has_constant_indices_only() {
        for l in 0..=4 {
            let fn_src = gen_pair_eval_wgsl(l);
            let wrapped = format!(
                "const PI: f32 = 3.14159265;\n\
                 const BOYS_T_MAX_F32: f32 = 45.0;\n\
                 @group(0) @binding(6) var<storage, read> wts: array<f32>;\n\
                 {fn_src}\n"
            );
            let module = naga::front::wgsl::parse_str(&wrapped).unwrap_or_else(|e| {
                panic!(
                    "gen_pair_eval_wgsl({l}) failed to parse:\n{}\nsource:\n{wrapped}",
                    e.emit_to_string(&wrapped)
                )
            });
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("gen_pair_eval_wgsl({l}) failed validation: {e:?}"));

            let fn_name = format!("eval_pair_l{l}");
            let (_, fun) = module
                .functions
                .iter()
                .find(|(_, f)| f.name.as_deref() == Some(fn_name.as_str()))
                .unwrap_or_else(|| panic!("missing generated function {fn_name} for l={l}"));

            for (_, lv) in fun.local_variables.iter() {
                assert!(
                    !matches!(module.types[lv.ty].inner, naga::TypeInner::Array { .. }),
                    "{fn_name} declared a function-local array variable {:?}",
                    lv.name
                );
            }

            for (_, expr) in fun.expressions.iter() {
                if let naga::Expression::Access { base, index } = *expr
                    && is_non_storage_array_base(fun, &module.types, base)
                {
                    assert!(
                        matches!(fun.expressions[index], naga::Expression::Literal(_)),
                        "{fn_name} has non-constant Expression::Access into local/arg array"
                    );
                }
            }
        }
    }

    #[test]
    fn generated_eval_let_count_matches_hermite_sizes() {
        for l in 0..=4 {
            let src = gen_pair_eval_wgsl(l);
            let count = src
                .lines()
                .filter(|line| line.trim_start().starts_with("let r_"))
                .count();
            let expected: usize = (0..=l).map(|n| hermite_len(l - n)).sum();
            assert_eq!(
                count, expected,
                "l={l}: expected {expected} `let r_` statements, got {count}"
            );
        }
    }

    #[test]
    fn generated_rys_has_constant_indices_only() {
        for l in 5..=12 {
            let fn_name = format!("eval_pair_rys_l{l}");
            let fn_src = gen_pair_eval_rys_wgsl(l);
            assert!(
                fn_src.contains(&format!("fn {fn_name}(")),
                "gen_pair_eval_rys_wgsl({l}) must define {fn_name}"
            );
            let wrapped = format!(
                "@group(0) @binding(6) var<storage, read> wts: array<f32>;\n\
                 @group(0) @binding(12) var<storage, read> rys_tab: array<vec4<f32>>;\n\
                 {fn_src}\n"
            );
            let module = naga::front::wgsl::parse_str(&wrapped).unwrap_or_else(|e| {
                panic!(
                    "generated Rys WGSL for l={l} failed to parse:\n{}\nsource:\n{wrapped}",
                    e.emit_to_string(&wrapped)
                )
            });
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("generated Rys WGSL for l={l} failed validation: {e:?}"));

            let (_, fun) = module
                .functions
                .iter()
                .find(|(_, f)| f.name.as_deref() == Some(fn_name.as_str()))
                .unwrap_or_else(|| panic!("missing generated function {fn_name} for l={l}"));

            for (_, lv) in fun.local_variables.iter() {
                assert!(
                    !matches!(module.types[lv.ty].inner, naga::TypeInner::Array { .. }),
                    "{fn_name} declared a function-local array variable {:?}",
                    lv.name
                );
            }

            for (_, expr) in fun.expressions.iter() {
                if let naga::Expression::Access { base, index } = *expr
                    && is_non_storage_array_base(fun, &module.types, base)
                {
                    assert!(
                        matches!(fun.expressions[index], naga::Expression::Literal(_)),
                        "{fn_name} has non-constant Expression::Access into local/arg array"
                    );
                }
            }
        }
    }

    #[test]
    fn generated_l2p_horner_parses_and_uses_constant_indices() {
        let fn_src = gen_l2p_wgsl(6);
        assert!(
            fn_src.contains("fn eval_l2p("),
            "gen_l2p_wgsl(6) must emit fn eval_l2p"
        );
        let wrapped = format!(
            "var<workgroup> wg_local: array<f32, 84>;\n{fn_src}\n"
        );
        let module = naga::front::wgsl::parse_str(&wrapped).unwrap_or_else(|e| {
            panic!(
                "gen_l2p_wgsl(6) failed to parse:\n{}\nsource:\n{wrapped}",
                e.emit_to_string(&wrapped)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("gen_l2p_wgsl(6) failed validation: {e:?}"));

        let (_, fun) = module
            .functions
            .iter()
            .find(|(_, f)| f.name.as_deref() == Some("eval_l2p"))
            .expect("missing eval_l2p");
        for (_, lv) in fun.local_variables.iter() {
            assert!(
                !matches!(module.types[lv.ty].inner, naga::TypeInner::Array { .. }),
                "eval_l2p declared a local array variable {:?}",
                lv.name
            );
        }
        let mut const_accesses = 0usize;
        for (_, expr) in fun.expressions.iter() {
            match *expr {
                naga::Expression::Access { index, .. } => {
                    assert!(
                        matches!(fun.expressions[index], naga::Expression::Literal(_)),
                        "eval_l2p used non-literal Expression::Access ({:?})",
                        fun.expressions[index]
                    );
                    const_accesses += 1;
                }
                naga::Expression::AccessIndex { .. } => {
                    const_accesses += 1;
                }
                _ => {}
            }
        }
        assert!(
            const_accesses >= 84,
            "expected >= 84 constant AccessIndex operations on wg_local/vec3, got {const_accesses}"
        );
    }
}
