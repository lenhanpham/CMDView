// GPU compute shader for analytic molecular electrostatic potential (ESP) at arbitrary Bohr points
// or on a coordinate-free 3D grid slab, using scale-invariant pre-contracted McMurchie-Davidson
// Hermite Coulomb pairs and Boys functions F_0..F_{MAX_L}.
//
// Scale invariance: packed term weights store D_tilde_{t,u,v} = D_{t,u,v} * (2*gamma)^(ord/2) so
// tight high-l primitives never underflow f32. On-device recurrences evaluate R_hat^n_{t,u,v} =
// beta^(-(2n+t+u+v)) * R^n_{t,u,v} with:
//   - T < 42:  beta = sqrt(2*gamma), R_hat^n_{0,0,0} = (-1)^n * F_n(T)
//   - T >= 42: beta = 1 / r,         R_hat^n_{0,0,0} = (-1)^n * (2n-1)!! * F_0(T),
//              contracted with (1 / sqrt(2*T))^ord = (inv_r * inv_sqrt_2g)^ord.

struct EspUniform {
    // [n_items, n_nuc, pair_begin, pair_end]
    counts: vec4<u32>,
    // [flags, 0, 0, 0]; bit 0 = include nuclear term, bit 1 = accumulate into out_esp
    flags: vec4<u32>,
    // Grid geometry used by cs_esp_grid (zeroed for cs_esp_points)
    origin_slab: vec4<f32>,
    ax0: vec4<f32>,
    ax1: vec4<f32>,
    ax2: vec4<f32>,
    // [slab_nx, ny, nz, 0]
    dims: vec4<u32>,
};

struct GpuNucleus {
    // [x, y, z, charge]
    pos_q: vec4<f32>,
};

struct GpuHermitePair {
    // [px, py, pz, gamma]
    p_gamma: vec4<f32>,
    // [term_start, term_count, l_sum, 0]
    info: vec4<u32>,
};

struct GpuHermiteTerm {
    // dense Hermite index into r_a / r_b
    index: u32,
    // scale-invariant weight D_{t,u,v} * (2*gamma)^(ord/2)
    weight: f32,
};

@group(0) @binding(0) var<uniform> u_esp: EspUniform;
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> nuclei: array<GpuNucleus>;
@group(0) @binding(3) var<storage, read> pairs: array<GpuHermitePair>;
@group(0) @binding(4) var<storage, read> terms: array<GpuHermiteTerm>;
@group(0) @binding(5) var<storage, read_write> out_esp: array<f32>;

const MAX_L: u32 = 8u;
const MAX_L_PLUS_1: u32 = MAX_L + 1u;
const MAX_R: u32 = 165u;
const WG_POINTS: u32 = 64u;
const WG_GRID_Z: u32 = 4u;

const PI: f32 = 3.14159265;
const SQRT_PI: f32 = 1.77245385;

fn hermite_len(ord: u32) -> u32 {
    return ((ord + 1u) * (ord + 2u) * (ord + 3u)) / 6u;
}

fn hermite_ord(hi: u32) -> u32 {
    var ord = 0u;
    for (var step = 0u; step < MAX_L; step = step + 1u) {
        if (hi < hermite_len(ord)) {
            break;
        }
        ord = ord + 1u;
    }
    return ord;
}

fn hermite_idx(t: u32, u: u32, v: u32) -> u32 {
    let ord = t + u + v;
    let base = (ord * (ord + 1u) * (ord + 2u)) / 6u;
    let rem = ord - t;
    return base + (rem * (rem + 1u)) / 2u + v;
}

fn erfc_large(x: f32) -> f32 {
    var cf = x;
    for (var k = 16; k >= 1; k = k - 1) {
        cf = x + (0.5 * f32(k)) / cf;
    }
    return exp(-x * x) / (SQRT_PI * cf);
}

fn boys_f0(t: f32, inv_r: f32, gamma: f32) -> f32 {
    if (t < 1e-5) {
        return 1.0 - t / 3.0 + t * t * 0.1;
    }
    if (t >= 26.0) {
        return 0.5 * SQRT_PI * inv_r * inverseSqrt(gamma);
    }
    if (t < 14.0) {
        var sum = 1.0;
        var term = 1.0;
        let two_t = 2.0 * t;
        for (var k = 1u; k < 64u; k = k + 1u) {
            term = term * (two_t / f32(2u * k + 1u));
            sum = sum + term;
            if (term < 1e-7 * sum) {
                break;
            }
        }
        return exp(-t) * sum;
    }
    let sq = sqrt(t);
    return 0.5 * sqrt(PI / t) * (1.0 - erfc_large(sq));
}

fn boys_vec(m_max: u32, t: f32, out_f: ptr<function, array<f32, MAX_L_PLUS_1>>) {
    if (t < 1e-5) {
        let t2 = t * t;
        for (var m = 0u; m <= m_max; m = m + 1u) {
            let d = f32(2u * m + 1u);
            (*out_f)[m] = 1.0 / d - t / (d + 2.0) + (0.5 * t2) / (d + 4.0);
        }
        return;
    }
    if (t >= 42.0) {
        (*out_f)[0] = 0.5 * sqrt(PI / t);
        let inv2t = 0.5 / t;
        for (var m = 0u; m < m_max; m = m + 1u) {
            (*out_f)[m + 1u] = f32(2u * m + 1u) * (*out_f)[m] * inv2t;
        }
        return;
    }
    let exp_mt = exp(-t);
    if (t < 18.0) {
        var sum = 1.0 / f32(2u * m_max + 1u);
        var term = sum;
        let two_t = 2.0 * t;
        for (var k = 1u; k < 96u; k = k + 1u) {
            term = term * (two_t / f32(2u * (m_max + k) + 1u));
            sum = sum + term;
            if (term < 1e-7 * sum) {
                break;
            }
        }
        (*out_f)[m_max] = exp_mt * sum;
        for (var m = m_max; m >= 1u; m = m - 1u) {
            (*out_f)[m - 1u] = (two_t * (*out_f)[m] + exp_mt) / f32(2u * m - 1u);
        }
    } else {
        let sq = sqrt(t);
        (*out_f)[0] = 0.5 * sqrt(PI / t) * (1.0 - erfc_large(sq));
        let inv2t = 0.5 / t;
        for (var m = 0u; m < m_max; m = m + 1u) {
            (*out_f)[m + 1u] = (f32(2u * m + 1u) * (*out_f)[m] - exp_mt) * inv2t;
        }
    }
}

fn eval_esp_at(c: vec3<f32>) -> f32 {
    let n_nuc = u_esp.counts.y;
    let pair_begin = u_esp.counts.z;
    let pair_end = u_esp.counts.w;
    let include_nuc = (u_esp.flags.x & 1u) != 0u;

    var v_nuc = 0.0;
    var nuc_comp = 0.0;
    if (include_nuc) {
        for (var i = 0u; i < n_nuc; i = i + 1u) {
            let nq = nuclei[i].pos_q;
            if (nq.w == 0.0) {
                continue;
            }
            let d = length(c - nq.xyz);
            if (d > 1e-6) {
                let y = nq.w / d - nuc_comp;
                let s = v_nuc + y;
                nuc_comp = (s - v_nuc) - y;
                v_nuc = s;
            }
        }
    }

    var v_elec = 0.0;
    var elec_comp = 0.0;
    var f_buf: array<f32, MAX_L_PLUS_1>;
    var seeds: array<f32, MAX_L_PLUS_1>;
    var pow_scale: array<f32, MAX_L_PLUS_1>;
    var r_a: array<f32, MAX_R>;
    var r_b: array<f32, MAX_R>;

    for (var pi = pair_begin; pi < pair_end; pi = pi + 1u) {
        let pr = pairs[pi];
        let d = pr.p_gamma.xyz - c;
        let gamma = pr.p_gamma.w;
        let r2 = dot(d, d);
        let t_arg = gamma * r2;
        let l = min(pr.info.z, MAX_L);

        var contrib = 0.0;
        if (l == 0u) {
            let inv_r = select(0.0, inverseSqrt(r2), r2 > 0.0);
            contrib = terms[pr.info.x].weight * boys_f0(t_arg, inv_r, gamma);
        } else {
            var ds = vec3<f32>(0.0);
            pow_scale[0] = 1.0;

            if (t_arg >= 42.0) {
                // Asymptotic regime: beta = 1 / r keeps seeds finite for any gamma and r > 0.
                let inv_r = inverseSqrt(r2);
                ds = d * inv_r;
                let f0 = 0.5 * SQRT_PI * inv_r * inverseSqrt(gamma);
                seeds[0] = f0;
                for (var n = 1u; n <= l; n = n + 1u) {
                    seeds[n] = -f32(2u * n - 1u) * seeds[n - 1u];
                }
                let inv_s2t = inv_r * inverseSqrt(2.0 * gamma);
                for (var ord = 1u; ord <= l; ord = ord + 1u) {
                    pow_scale[ord] = pow_scale[ord - 1u] * inv_s2t;
                }
            } else {
                // Small/moderate T: beta = sqrt(2 * gamma) keeps seeds in [-1, 1] and |ds| < 9.2.
                let s2g = sqrt(2.0 * gamma);
                ds = d * s2g;
                boys_vec(l, t_arg, &f_buf);
                var sign = 1.0;
                for (var n = 0u; n <= l; n = n + 1u) {
                    seeds[n] = sign * f_buf[n];
                    sign = -sign;
                }
                for (var ord = 1u; ord <= l; ord = ord + 1u) {
                    pow_scale[ord] = 1.0;
                }
            }

            var prev_is_a = true;
            r_a[0] = seeds[l];

            for (var n_rev = 0u; n_rev < l; n_rev = n_rev + 1u) {
                let n = l - 1u - n_rev;
                let max_ord = l - n;
                if (prev_is_a) {
                    r_b[0] = seeds[n];
                    for (var ord = 1u; ord <= max_ord; ord = ord + 1u) {
                        for (var t_rev = 0u; t_rev <= ord; t_rev = t_rev + 1u) {
                            let ti = ord - t_rev;
                            let rem = ord - ti;
                            for (var u_rev = 0u; u_rev <= rem; u_rev = u_rev + 1u) {
                                let ui = rem - u_rev;
                                let vi = rem - ui;
                                var val = 0.0;
                                if (ti > 0u) {
                                    val = ds.x * r_a[hermite_idx(ti - 1u, ui, vi)];
                                    if (ti > 1u) {
                                        val = val + f32(ti - 1u) * r_a[hermite_idx(ti - 2u, ui, vi)];
                                    }
                                } else if (ui > 0u) {
                                    val = ds.y * r_a[hermite_idx(0u, ui - 1u, vi)];
                                    if (ui > 1u) {
                                        val = val + f32(ui - 1u) * r_a[hermite_idx(0u, ui - 2u, vi)];
                                    }
                                } else {
                                    val = ds.z * r_a[hermite_idx(0u, 0u, vi - 1u)];
                                    if (vi > 1u) {
                                        val = val + f32(vi - 1u) * r_a[hermite_idx(0u, 0u, vi - 2u)];
                                    }
                                }
                                r_b[hermite_idx(ti, ui, vi)] = val;
                            }
                        }
                    }
                } else {
                    r_a[0] = seeds[n];
                    for (var ord = 1u; ord <= max_ord; ord = ord + 1u) {
                        for (var t_rev = 0u; t_rev <= ord; t_rev = t_rev + 1u) {
                            let ti = ord - t_rev;
                            let rem = ord - ti;
                            for (var u_rev = 0u; u_rev <= rem; u_rev = u_rev + 1u) {
                                let ui = rem - u_rev;
                                let vi = rem - ui;
                                var val = 0.0;
                                if (ti > 0u) {
                                    val = ds.x * r_b[hermite_idx(ti - 1u, ui, vi)];
                                    if (ti > 1u) {
                                        val = val + f32(ti - 1u) * r_b[hermite_idx(ti - 2u, ui, vi)];
                                    }
                                } else if (ui > 0u) {
                                    val = ds.y * r_b[hermite_idx(0u, ui - 1u, vi)];
                                    if (ui > 1u) {
                                        val = val + f32(ui - 1u) * r_b[hermite_idx(0u, ui - 2u, vi)];
                                    }
                                } else {
                                    val = ds.z * r_b[hermite_idx(0u, 0u, vi - 1u)];
                                    if (vi > 1u) {
                                        val = val + f32(vi - 1u) * r_b[hermite_idx(0u, 0u, vi - 2u)];
                                    }
                                }
                                r_a[hermite_idx(ti, ui, vi)] = val;
                            }
                        }
                    }
                }
                prev_is_a = !prev_is_a;
            }

            let t0 = pr.info.x;
            let tc = pr.info.y;
            var term_comp = 0.0;
            for (var k = 0u; k < tc; k = k + 1u) {
                let tm = terms[t0 + k];
                let hi = tm.index;
                let rv = select(r_b[hi], r_a[hi], prev_is_a);
                let ord = hermite_ord(hi);
                let tv = tm.weight * (rv * pow_scale[ord]);
                let yc = tv - term_comp;
                let sc = contrib + yc;
                term_comp = (sc - contrib) - yc;
                contrib = sc;
            }
        }

        let y = contrib - elec_comp;
        let s = v_elec + y;
        elec_comp = (s - v_elec) - y;
        v_elec = s;
    }

    return v_nuc - v_elec;
}

@compute @workgroup_size(WG_POINTS, 1, 1)
fn cs_esp_points(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_esp.counts.x) {
        return;
    }
    let val = eval_esp_at(points[idx].xyz);
    if ((u_esp.flags.x & 2u) != 0u) {
        out_esp[idx] = out_esp[idx] + val;
    } else {
        out_esp[idx] = val;
    }
}

@compute @workgroup_size(4, 4, WG_GRID_Z)
fn cs_esp_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slab_nx = u_esp.dims.x;
    let ny = u_esp.dims.y;
    let nz = u_esp.dims.z;
    if (gid.x >= slab_nx || gid.y >= ny || gid.z >= nz) {
        return;
    }
    let fi = u_esp.origin_slab.w + f32(gid.x);
    let fj = f32(gid.y);
    let fk = f32(gid.z);
    let c = u_esp.origin_slab.xyz
        + fi * u_esp.ax0.xyz
        + fj * u_esp.ax1.xyz
        + fk * u_esp.ax2.xyz;
    let idx = (gid.x * ny + gid.y) * nz + gid.z;
    let val = eval_esp_at(c);
    if ((u_esp.flags.x & 2u) != 0u) {
        out_esp[idx] = out_esp[idx] + val;
    } else {
        out_esp[idx] = val;
    }
}
