// GPU compute shader for analytic molecular electrostatic potential (ESP) at arbitrary Bohr points
// using pre-contracted McMurchie-Davidson Hermite Coulomb pairs and Boys functions F_0..F_8.

struct EspUniform {
    // [n_points, n_nuc, n_pairs, 0]
    counts: vec4<u32>,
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
    // packed = (t << 16) | (u << 8) | v
    packed_tuv: u32,
    weight: f32,
};

@group(0) @binding(0) var<uniform> u_esp: EspUniform;
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> nuclei: array<GpuNucleus>;
@group(0) @binding(3) var<storage, read> pairs: array<GpuHermitePair>;
@group(0) @binding(4) var<storage, read> terms: array<GpuHermiteTerm>;
@group(0) @binding(5) var<storage, read_write> out_esp: array<f32>;

const PI: f32 = 3.14159265;
const SQRT_PI: f32 = 1.77245385;

fn hermite_idx(t: u32, u: u32, v: u32) -> u32 {
    let ord = t + u + v;
    let base = (ord * (ord + 1u) * (ord + 2u)) / 6u;
    let rem = ord - t;
    return base + (rem * (rem + 1u)) / 2u + v;
}

fn erfc_large(x: f32) -> f32 {
    var cf = x;
    for (var k = 12; k >= 1; k = k - 1) {
        cf = x + (0.5 * f32(k)) / cf;
    }
    return exp(-x * x) / (SQRT_PI * cf);
}

fn boys_f0(t: f32) -> f32 {
    if (t < 1e-5) {
        return 1.0 - t / 3.0 + t * t * 0.1;
    }
    if (t >= 26.0) {
        return 0.5 * sqrt(PI / t);
    }
    if (t < 14.0) {
        var sum = 1.0;
        var term = 1.0;
        let two_t = 2.0 * t;
        for (var k = 1u; k < 44u; k = k + 1u) {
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

fn boys_vec(m_max: u32, t: f32, out_f: ptr<function, array<f32, 9>>) {
    if (t < 1e-5) {
        for (var m = 0u; m <= m_max; m = m + 1u) {
            let d = f32(2u * m + 1u);
            (*out_f)[m] = 1.0 / d - t / (d + 2.0);
        }
        return;
    }
    if (t >= 26.0) {
        (*out_f)[0] = 0.5 * sqrt(PI / t);
        let inv2t = 0.5 / t;
        for (var m = 0u; m < m_max; m = m + 1u) {
            (*out_f)[m + 1u] = f32(2u * m + 1u) * (*out_f)[m] * inv2t;
        }
        return;
    }
    let exp_mt = exp(-t);
    if (t < 14.0) {
        var sum = 1.0 / f32(2u * m_max + 1u);
        var term = sum;
        let two_t = 2.0 * t;
        for (var k = 1u; k < 56u; k = k + 1u) {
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

@compute @workgroup_size(64, 1, 1)
fn cs_esp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_esp.counts.x) {
        return;
    }

    let c = points[idx].xyz;
    let n_nuc = u_esp.counts.y;
    let n_pairs = u_esp.counts.z;

    var v_nuc = 0.0;
    for (var i = 0u; i < n_nuc; i = i + 1u) {
        let nq = nuclei[i].pos_q;
        if (nq.w == 0.0) {
            continue;
        }
        let d = length(c - nq.xyz);
        if (d > 1e-6) {
            v_nuc = v_nuc + nq.w / d;
        }
    }

    var v_elec = 0.0;
    var comp = 0.0;
    var f_buf: array<f32, 9>;
    var r_a: array<f32, 165>;
    var r_b: array<f32, 165>;

    for (var pi = 0u; pi < n_pairs; pi = pi + 1u) {
        let pr = pairs[pi];
        let d = pr.p_gamma.xyz - c;
        let gamma = pr.p_gamma.w;
        let r2 = dot(d, d);
        let t_arg = gamma * r2;
        let l = min(pr.info.z, 8u);

        var contrib = 0.0;
        if (l == 0u) {
            contrib = terms[pr.info.x].weight * boys_f0(t_arg);
        } else {
            boys_vec(l, t_arg, &f_buf);
            let neg2g = -2.0 * gamma;
            var pow_n2g: array<f32, 9>;
            pow_n2g[0] = 1.0;
            for (var n = 1u; n <= l; n = n + 1u) {
                pow_n2g[n] = pow_n2g[n - 1u] * neg2g;
            }

            var prev_is_a = true;
            r_a[0] = pow_n2g[l] * f_buf[l];

            for (var n_rev = 0u; n_rev < l; n_rev = n_rev + 1u) {
                let n = l - 1u - n_rev;
                let max_ord = l - n;
                if (prev_is_a) {
                    r_b[0] = pow_n2g[n] * f_buf[n];
                    for (var ord = 1u; ord <= max_ord; ord = ord + 1u) {
                        for (var t_rev = 0u; t_rev <= ord; t_rev = t_rev + 1u) {
                            let ti = ord - t_rev;
                            let rem = ord - ti;
                            for (var u_rev = 0u; u_rev <= rem; u_rev = u_rev + 1u) {
                                let ui = rem - u_rev;
                                let vi = rem - ui;
                                var val = 0.0;
                                if (ti > 0u) {
                                    val = d.x * r_a[hermite_idx(ti - 1u, ui, vi)];
                                    if (ti > 1u) {
                                        val = val + f32(ti - 1u) * r_a[hermite_idx(ti - 2u, ui, vi)];
                                    }
                                } else if (ui > 0u) {
                                    val = d.y * r_a[hermite_idx(0u, ui - 1u, vi)];
                                    if (ui > 1u) {
                                        val = val + f32(ui - 1u) * r_a[hermite_idx(0u, ui - 2u, vi)];
                                    }
                                } else {
                                    val = d.z * r_a[hermite_idx(0u, 0u, vi - 1u)];
                                    if (vi > 1u) {
                                        val = val + f32(vi - 1u) * r_a[hermite_idx(0u, 0u, vi - 2u)];
                                    }
                                }
                                r_b[hermite_idx(ti, ui, vi)] = val;
                            }
                        }
                    }
                } else {
                    r_a[0] = pow_n2g[n] * f_buf[n];
                    for (var ord = 1u; ord <= max_ord; ord = ord + 1u) {
                        for (var t_rev = 0u; t_rev <= ord; t_rev = t_rev + 1u) {
                            let ti = ord - t_rev;
                            let rem = ord - ti;
                            for (var u_rev = 0u; u_rev <= rem; u_rev = u_rev + 1u) {
                                let ui = rem - u_rev;
                                let vi = rem - ui;
                                var val = 0.0;
                                if (ti > 0u) {
                                    val = d.x * r_b[hermite_idx(ti - 1u, ui, vi)];
                                    if (ti > 1u) {
                                        val = val + f32(ti - 1u) * r_b[hermite_idx(ti - 2u, ui, vi)];
                                    }
                                } else if (ui > 0u) {
                                    val = d.y * r_b[hermite_idx(0u, ui - 1u, vi)];
                                    if (ui > 1u) {
                                        val = val + f32(ui - 1u) * r_b[hermite_idx(0u, ui - 2u, vi)];
                                    }
                                } else {
                                    val = d.z * r_b[hermite_idx(0u, 0u, vi - 1u)];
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
            for (var k = 0u; k < tc; k = k + 1u) {
                let tm = terms[t0 + k];
                let ti = (tm.packed_tuv >> 16u) & 255u;
                let ui = (tm.packed_tuv >> 8u) & 255u;
                let vi = tm.packed_tuv & 255u;
                let hi = hermite_idx(ti, ui, vi);
                let rv = select(r_b[hi], r_a[hi], prev_is_a);
                contrib = contrib + tm.weight * rv;
            }
        }

        let y = contrib - comp;
        let s = v_elec + y;
        comp = (s - v_elec) - y;
        v_elec = s;
    }

    out_esp[idx] = v_nuc - v_elec;
}
