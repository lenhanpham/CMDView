// GPU compute shader for error-bounded multipole far-field ESP and angular-tiered
// near-field McMurchie-Davidson Hermite Coulomb evaluation.
//
// Accumulation uses exact 96-bit signed fixed-point arithmetic (scale = 2^48,
// range +-2^47 Ha, resolution 3.55e-15 Ha), converted once at output to a
// non-overlapping `vec2<f32>` = (hi, lo) pair. Integer accumulation avoids
// fast-math algebraic reassociation of error-free float transforms across GPU
// compilers while preserving full cancellation accuracy for large heavy-atom
// potentials.
// Distance and asymptotic Boys terms use IEEE `1.0 / sqrt(r2)` and precomputed
// `asymp_f0_pref = 0.5 * sqrt(pi / gamma)` packed in `GpuHermitePair.info.w`.
//
// Scale invariance: packed term weights store D_tilde_{t,u,v} = D_{t,u,v} * (2*gamma)^(ord/2)
// and packed indices store `(ord << 16) | hi`.
//
// Every pass computes the identical canonical 64-item brick AABB (`64` Morton-sorted points
// or `4x4x4` grid voxels with `z0 = gid.z & ~3u`, padded outward by `1e-5` bohr) so
// `Multipole` and `Tier 0..=3` form a strict partition of unity even when Tier 3 runs
// at `WG_POINTS = 32` / `WG_GRID_Z = 2`.

struct EspUniform {
    // [n_items, n_nodes (or node_begin), pair_begin, pair_end]
    counts: vec4<u32>,
    // [flags, node_end, tier, 0]; flags bit 2 (4u) = flat-range mode (skip node filtering)
    flags: vec4<u32>,
    // Grid geometry used by *_grid entry points (zeroed for *_points)
    origin_slab: vec4<f32>,
    ax0: vec4<f32>,
    ax1: vec4<f32>,
    ax2: vec4<f32>,
    // [slab_nx, ny, nz, 0]
    dims: vec4<u32>,
};

struct GpuMultipoleNode {
    // [cx, cy, cz, r_far]
    center_rfar: vec4<f32>,
    nuc_charge: f32,
    max_ord: u32,
    moment_offset: u32,
    flags: u32,
};

struct GpuHermitePair {
    // [px, py, pz, gamma]
    p_gamma: vec4<f32>,
    // [term_start, term_count, l_sum, asymp_f0_pref_bits]
    info: vec4<u32>,
};

struct GpuHermiteTerm {
    // (ord << 16) | hi
    index_ord: u32,
    // scale-invariant weight D_{t,u,v} * (2*gamma)^(ord/2)
    weight: f32,
};

@group(0) @binding(0) var<uniform> u_esp: EspUniform;
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> nodes: array<GpuMultipoleNode>;
@group(0) @binding(3) var<storage, read> node_tier_ranges: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> pairs: array<GpuHermitePair>;
@group(0) @binding(5) var<storage, read_write> out_esp: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> terms: array<GpuHermiteTerm>;
@group(0) @binding(7) var<storage, read> moments: array<f32>;

const MAX_L: u32 = 8u;
const MAX_L_PLUS_1: u32 = MAX_L + 1u;
const MAX_R: u32 = 165u;
const WG_POINTS: u32 = 64u;
const WG_GRID_Z: u32 = 4u;

const PI: f32 = 3.14159265;
const FAR_FINITE_LIMIT: f32 = 3.402823e38;
const INF_POS: f32 = 3.4028234e38;

// Total module-wide workgroup storage: ~6.5 KiB (< 8 KiB, well under 16 KiB WebGPU limit).
var<workgroup> wg_nodes: array<GpuMultipoleNode, 64>;
var<workgroup> wg_ranges: array<vec2<u32>, 64>;
var<workgroup> wg_range_count: u32;
var<workgroup> wg_pairs: array<GpuHermitePair, 64>;
var<workgroup> wg_bmin: array<vec3<f32>, 64>;
var<workgroup> wg_bmax: array<vec3<f32>, 64>;
var<workgroup> wg_brick_lo: vec3<f32>;
var<workgroup> wg_brick_hi: vec3<f32>;

// Exact 96-bit signed fixed-point accumulator: value = (w2*2^64 + w1*2^32 + w0) * 2^-48.
struct Fx96 {
    w0: u32,
    w1: u32,
    w2: u32,
    ovf: u32,
};

fn fx_zero() -> Fx96 {
    return Fx96(0u, 0u, 0u, 0u);
}

fn fx_add_fx(a: Fx96, b: Fx96) -> Fx96 {
    let s0 = a.w0 + b.w0;
    let carry0 = select(0u, 1u, s0 < a.w0);
    let s1a = a.w1 + b.w1;
    let c1a = select(0u, 1u, s1a < a.w1);
    let s1 = s1a + carry0;
    let c1b = select(0u, 1u, s1 < s1a);
    let s2 = a.w2 + b.w2 + c1a + c1b;
    let sign_same = ((a.w2 ^ b.w2) & 0x80000000u) == 0u;
    let sign_flip = ((a.w2 ^ s2) & 0x80000000u) != 0u;
    let ovf = select(a.ovf | b.ovf, 1u, sign_same && sign_flip);
    return Fx96(s0, s1, s2, ovf);
}

fn fx_add_f32(acc: Fx96, x: f32) -> Fx96 {
    let ux = bitcast<u32>(x);
    let exp = (ux >> 23u) & 0xFFu;
    if (exp == 0xFFu) {
        return Fx96(acc.w0, acc.w1, acc.w2, 1u);
    }
    if (exp == 0u) {
        return acc;
    }
    let bit_pos = i32(exp) - 102;
    if (bit_pos <= -24) {
        return acc;
    }
    if (bit_pos >= 72) {
        return Fx96(acc.w0, acc.w1, acc.w2, 1u);
    }
    let mant = (ux & 0x7FFFFFu) | 0x800000u;
    var m0 = 0u;
    var m1 = 0u;
    var m2 = 0u;
    if (bit_pos < 0) {
        m0 = mant >> u32(-bit_pos);
    } else if (bit_pos < 32) {
        let sh = u32(bit_pos);
        m0 = mant << sh;
        if (sh != 0u) {
            m1 = mant >> (32u - sh);
        }
    } else if (bit_pos < 64) {
        let sh = u32(bit_pos - 32);
        m1 = mant << sh;
        if (sh != 0u) {
            m2 = mant >> (32u - sh);
        }
    } else {
        m2 = mant << u32(bit_pos - 64);
    }
    if ((m2 & 0x80000000u) != 0u) {
        return Fx96(acc.w0, acc.w1, acc.w2, 1u);
    }
    if ((ux & 0x80000000u) != 0u) {
        m0 = ~m0 + 1u;
        let c0 = select(0u, 1u, m0 == 0u);
        m1 = ~m1 + c0;
        let c1 = select(0u, 1u, c0 == 1u && m1 == 0u);
        m2 = ~m2 + c1;
    }
    return fx_add_fx(acc, Fx96(m0, m1, m2, 0u));
}

fn fx_msb(m0: u32, m1: u32, m2: u32) -> i32 {
    if (m2 != 0u) {
        return 64 + i32(firstLeadingBit(m2));
    }
    if (m1 != 0u) {
        return 32 + i32(firstLeadingBit(m1));
    }
    if (m0 != 0u) {
        return i32(firstLeadingBit(m0));
    }
    return -1;
}

fn fx_extract_f32_top24(m0: u32, m1: u32, m2: u32, msb: i32) -> f32 {
    let shift = msb - 23;
    if (shift <= 0) {
        return f32(m0) * bitcast<f32>(79u << 23u);
    }
    let word_idx = shift >> 5;
    let bit_off = u32(shift & 31);
    var lo_w = select(m1, m0, word_idx == 0);
    lo_w = select(lo_w, m2, word_idx == 2);
    var hi_w = select(m2, m1, word_idx == 0);
    hi_w = select(hi_w, 0u, word_idx == 2);
    var top24 = lo_w >> bit_off;
    if (bit_off != 0u) {
        top24 = top24 | (hi_w << (32u - bit_off));
    }
    top24 = top24 & 0xFFFFFFu;
    return f32(top24) * bitcast<f32>(u32(shift + 79) << 23u);
}

fn fx_to_df32(acc: Fx96) -> vec2<f32> {
    if (acc.ovf != 0u) {
        return vec2<f32>(bitcast<f32>(0x7FC00000u), 0.0);
    }
    let neg = (acc.w2 & 0x80000000u) != 0u;
    var m0 = acc.w0;
    var m1 = acc.w1;
    var m2 = acc.w2;
    if (neg) {
        m0 = ~m0 + 1u;
        let c0 = select(0u, 1u, m0 == 0u);
        m1 = ~m1 + c0;
        let c1 = select(0u, 1u, c0 == 1u && m1 == 0u);
        m2 = ~m2 + c1;
    }
    let msb = fx_msb(m0, m1, m2);
    if (msb < 0) {
        return vec2<f32>(0.0, 0.0);
    }
    let hi_mag = fx_extract_f32_top24(m0, m1, m2, msb);
    let shift = msb - 23;
    var lo_mag = 0.0;
    if (shift > 0) {
        var r0 = m0;
        var r1 = m1;
        var r2 = m2;
        if (shift < 32) {
            r0 = m0 & ((1u << u32(shift)) - 1u);
            r1 = 0u;
            r2 = 0u;
        } else if (shift < 64) {
            r1 = m1 & ((1u << u32(shift - 32)) - 1u);
            r2 = 0u;
        } else {
            r2 = m2 & ((1u << u32(shift - 64)) - 1u);
        }
        let msb2 = fx_msb(r0, r1, r2);
        if (msb2 >= 0) {
            lo_mag = fx_extract_f32_top24(r0, r1, r2, msb2);
        }
    }
    let sgn = select(1.0, -1.0, neg);
    return vec2<f32>(sgn * hi_mag, sgn * lo_mag);
}

fn hermite_idx(t: u32, u: u32, v: u32) -> u32 {
    let ord = t + u + v;
    let base = (ord * (ord + 1u) * (ord + 2u)) / 6u;
    let rem = ord - t;
    return base + (rem * (rem + 1u)) / 2u + v;
}

fn aabb_min_dist(c: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    let dx = max(max(lo.x - c.x, c.x - hi.x), 0.0);
    let dy = max(max(lo.y - c.y, c.y - hi.y), 0.0);
    let dz = max(max(lo.z - c.z, c.z - hi.z), 0.0);
    return sqrt(dx * dx + dy * dy + dz * dz);
}

fn node_is_far(node: GpuMultipoleNode, brick_lo: vec3<f32>, brick_hi: vec3<f32>) -> bool {
    let r_far = node.center_rfar.w;
    if (r_far >= FAR_FINITE_LIMIT) {
        return false;
    }
    return aabb_min_dist(node.center_rfar.xyz, brick_lo, brick_hi) >= r_far;
}

fn load_canonical_point_brick(gid_x: u32, lid: u32, n_items: u32) {
    let base = gid_x & ~63u;
    let end = min(base + 64u, n_items);
    var lo = vec3<f32>(INF_POS);
    var hi = vec3<f32>(-INF_POS);
    var i = base + lid;
    if (i < end) {
        let p = points[i].xyz;
        lo = min(lo, p);
        hi = max(hi, p);
    }
    if (WG_POINTS < 64u) {
        i = base + lid + WG_POINTS;
        if (i < end) {
            let p = points[i].xyz;
            lo = min(lo, p);
            hi = max(hi, p);
        }
    }
    wg_bmin[lid] = lo;
    wg_bmax[lid] = hi;
    workgroupBarrier();
    for (var stride = WG_POINTS >> 1u; stride > 0u; stride = stride >> 1u) {
        if (lid < stride) {
            wg_bmin[lid] = min(wg_bmin[lid], wg_bmin[lid + stride]);
            wg_bmax[lid] = max(wg_bmax[lid], wg_bmax[lid + stride]);
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        if (end > base) {
            wg_brick_lo = wg_bmin[0] - vec3<f32>(1e-5);
            wg_brick_hi = wg_bmax[0] + vec3<f32>(1e-5);
        } else {
            wg_brick_lo = vec3<f32>(0.0);
            wg_brick_hi = vec3<f32>(0.0);
        }
    }
    workgroupBarrier();
}

fn load_canonical_grid_brick(gid: vec3<u32>, lid: u32) {
    if (lid == 0u) {
        let slab_nx = u_esp.dims.x;
        let ny = u_esp.dims.y;
        let nz = u_esp.dims.z;
        let bx0 = gid.x & ~3u;
        let by0 = gid.y & ~3u;
        let bz0 = gid.z & ~3u;
        let bx1 = min(bx0 + 4u, slab_nx);
        let by1 = min(by0 + 4u, ny);
        let bz1 = min(bz0 + 4u, nz);
        if (bx0 < bx1 && by0 < by1 && bz0 < bz1) {
            let x_lo = u_esp.origin_slab.w + f32(bx0);
            let x_hi = u_esp.origin_slab.w + f32(bx1 - 1u);
            let y_lo = f32(by0);
            let y_hi = f32(by1 - 1u);
            let z_lo = f32(bz0);
            let z_hi = f32(bz1 - 1u);
            var lo = vec3<f32>(INF_POS);
            var hi = vec3<f32>(-INF_POS);
            for (var cx = 0u; cx < 2u; cx = cx + 1u) {
                let fx = select(x_lo, x_hi, cx == 1u);
                for (var cy = 0u; cy < 2u; cy = cy + 1u) {
                    let fy = select(y_lo, y_hi, cy == 1u);
                    for (var cz = 0u; cz < 2u; cz = cz + 1u) {
                        let fz = select(z_lo, z_hi, cz == 1u);
                        let p = u_esp.origin_slab.xyz
                            + fx * u_esp.ax0.xyz
                            + fy * u_esp.ax1.xyz
                            + fz * u_esp.ax2.xyz;
                        lo = min(lo, p);
                        hi = max(hi, p);
                    }
                }
            }
            wg_brick_lo = lo - vec3<f32>(1e-5);
            wg_brick_hi = hi + vec3<f32>(1e-5);
        } else {
            wg_brick_lo = vec3<f32>(0.0);
            wg_brick_hi = vec3<f32>(0.0);
        }
    }
    workgroupBarrier();
}

fn filter_near_ranges_tile(n0: u32, tile_n: u32, part_start: u32, part_end: u32, tier: u32) {
    var m = 0u;
    for (var i = 0u; i < tile_n; i = i + 1u) {
        let nd = wg_nodes[i];
        if (!node_is_far(nd, wg_brick_lo, wg_brick_hi)) {
            let tr = node_tier_ranges[(n0 + i) * 4u + tier];
            if (tr.x < tr.y && tr.x < part_end && tr.y > part_start) {
                let lo = max(tr.x, part_start) - part_start;
                let hi = min(tr.y, part_end) - part_start;
                if (lo < hi) {
                    wg_ranges[m] = vec2<u32>(lo, hi);
                    m = m + 1u;
                }
            }
        }
    }
    for (var i = 1u; i < m; i = i + 1u) {
        let key = wg_ranges[i];
        var j = i;
        while (j > 0u && wg_ranges[j - 1u].x > key.x) {
            wg_ranges[j] = wg_ranges[j - 1u];
            j = j - 1u;
        }
        wg_ranges[j] = key;
    }
    var merged = 0u;
    for (var i = 0u; i < m; i = i + 1u) {
        let cur = wg_ranges[i];
        if (merged > 0u && cur.x <= wg_ranges[merged - 1u].y) {
            wg_ranges[merged - 1u].y = max(wg_ranges[merged - 1u].y, cur.y);
        } else {
            wg_ranges[merged] = cur;
            merged = merged + 1u;
        }
    }
    wg_range_count = merged;
}

fn erfc_large(x: f32) -> f32 {
    var cf = x;
    for (var k = 16; k >= 1; k = k - 1) {
        cf = x + (0.5 * f32(k)) / cf;
    }
    return exp(-x * x) / (sqrt(PI) * cf);
}

fn boys_f0(t: f32, asymp_f0: f32) -> f32 {
    if (t < 1e-4) {
        let t2 = t * t;
        return 1.0 - t / 3.0 + t2 * 0.1 - (t2 * t) / 42.0;
    }
    if (t >= 30.0) {
        return asymp_f0;
    }
    if (t < 14.0) {
        var sum = 1.0;
        var comp = 0.0;
        var term = 1.0;
        let two_t = 2.0 * t;
        for (var k = 1u; k < 112u; k = k + 1u) {
            term = term * (two_t / f32(2u * k + 1u));
            let y = term - comp;
            let s = sum + y;
            comp = (s - sum) - y;
            sum = s;
            if (term < 1e-8 * sum) {
                break;
            }
        }
        return exp(-t) * sum;
    }
    let sq = sqrt(t);
    return 0.5 * sqrt(PI / t) * (1.0 - erfc_large(sq));
}

fn boys_f012(t: f32) -> vec3<f32> {
    if (t < 1e-4) {
        let t2 = t * t;
        let t3 = t2 * t;
        let f0 = 1.0 - t / 3.0 + t2 * 0.1 - t3 / 42.0;
        let f1 = (1.0 / 3.0) - t * 0.2 + t2 / 14.0 - t3 / 54.0;
        let f2 = 0.2 - t / 7.0 + t2 / 18.0 - t3 / 66.0;
        return vec3<f32>(f0, f1, f2);
    }
    let exp_mt = exp(-t);
    let two_t = 2.0 * t;
    if (t < 18.0) {
        var sum = 0.2;
        var comp = 0.0;
        var term = 0.2;
        for (var k = 1u; k < 112u; k = k + 1u) {
            term = term * (two_t / f32(2u * (2u + k) + 1u));
            let y = term - comp;
            let s = sum + y;
            comp = (s - sum) - y;
            sum = s;
            if (term < 1e-8 * sum) {
                break;
            }
        }
        let f2 = exp_mt * sum;
        let f1 = (two_t * f2 + exp_mt) / 3.0;
        let f0 = two_t * f1 + exp_mt;
        return vec3<f32>(f0, f1, f2);
    }
    let sq = sqrt(t);
    let f0 = 0.5 * sqrt(PI / t) * (1.0 - erfc_large(sq));
    let inv2t = 0.5 / t;
    let f1 = (f0 - exp_mt) * inv2t;
    let f2 = (3.0 * f1 - exp_mt) * inv2t;
    return vec3<f32>(f0, f1, f2);
}

fn boys_vec(m_max: u32, t: f32, out_f: ptr<function, array<f32, MAX_L_PLUS_1>>) {
    if (t < 1e-4) {
        let t2 = t * t;
        let t3 = t2 * t;
        for (var m = 0u; m <= m_max; m = m + 1u) {
            let d = f32(2u * m + 1u);
            (*out_f)[m] = 1.0 / d - t / (d + 2.0) + (0.5 * t2) / (d + 4.0) - (t3 / 6.0) / (d + 6.0);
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
    let two_t = 2.0 * t;
    if (t < 18.0) {
        var sum = 1.0 / f32(2u * m_max + 1u);
        var comp = 0.0;
        var term = sum;
        for (var k = 1u; k < 112u; k = k + 1u) {
            term = term * (two_t / f32(2u * (m_max + k) + 1u));
            let y = term - comp;
            let s = sum + y;
            comp = (s - sum) - y;
            sum = s;
            if (term < 1e-8 * sum) {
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

fn eval_multipole_node_high(off: u32, max_ord: u32, u: vec3<f32>, inv_r: f32) -> Fx96 {
    var mp_seeds: array<f32, 7>;
    mp_seeds[0] = 1.0;
    mp_seeds[1] = -1.0;
    mp_seeds[2] = 3.0;
    mp_seeds[3] = -15.0;
    mp_seeds[4] = 105.0;
    mp_seeds[5] = -945.0;
    mp_seeds[6] = 10395.0;

    var buf_a: array<f32, 84>;
    var buf_b: array<f32, 84>;
    var prev_is_a = true;
    buf_a[0] = mp_seeds[max_ord];

    for (var n_rev = 0u; n_rev < max_ord; n_rev = n_rev + 1u) {
        let n = max_ord - 1u - n_rev;
        let ord_lim = max_ord - n;
        if (prev_is_a) {
            buf_b[0] = mp_seeds[n];
            for (var ord = 1u; ord <= ord_lim; ord = ord + 1u) {
                for (var t_rev = 0u; t_rev <= ord; t_rev = t_rev + 1u) {
                    let ti = ord - t_rev;
                    let rem = ord - ti;
                    for (var u_rev = 0u; u_rev <= rem; u_rev = u_rev + 1u) {
                        let ui = rem - u_rev;
                        let vi = rem - ui;
                        var val = 0.0;
                        if (ti > 0u) {
                            val = u.x * buf_a[hermite_idx(ti - 1u, ui, vi)];
                            if (ti > 1u) {
                                val = val + f32(ti - 1u) * buf_a[hermite_idx(ti - 2u, ui, vi)];
                            }
                        } else if (ui > 0u) {
                            val = u.y * buf_a[hermite_idx(0u, ui - 1u, vi)];
                            if (ui > 1u) {
                                val = val + f32(ui - 1u) * buf_a[hermite_idx(0u, ui - 2u, vi)];
                            }
                        } else {
                            val = u.z * buf_a[hermite_idx(0u, 0u, vi - 1u)];
                            if (vi > 1u) {
                                val = val + f32(vi - 1u) * buf_a[hermite_idx(0u, 0u, vi - 2u)];
                            }
                        }
                        buf_b[hermite_idx(ti, ui, vi)] = val;
                    }
                }
            }
        } else {
            buf_a[0] = mp_seeds[n];
            for (var ord = 1u; ord <= ord_lim; ord = ord + 1u) {
                for (var t_rev = 0u; t_rev <= ord; t_rev = t_rev + 1u) {
                    let ti = ord - t_rev;
                    let rem = ord - ti;
                    for (var u_rev = 0u; u_rev <= rem; u_rev = u_rev + 1u) {
                        let ui = rem - u_rev;
                        let vi = rem - ui;
                        var val = 0.0;
                        if (ti > 0u) {
                            val = u.x * buf_b[hermite_idx(ti - 1u, ui, vi)];
                            if (ti > 1u) {
                                val = val + f32(ti - 1u) * buf_b[hermite_idx(ti - 2u, ui, vi)];
                            }
                        } else if (ui > 0u) {
                            val = u.y * buf_b[hermite_idx(0u, ui - 1u, vi)];
                            if (ui > 1u) {
                                val = val + f32(ui - 1u) * buf_b[hermite_idx(0u, ui - 2u, vi)];
                            }
                        } else {
                            val = u.z * buf_b[hermite_idx(0u, 0u, vi - 1u)];
                            if (vi > 1u) {
                                val = val + f32(vi - 1u) * buf_b[hermite_idx(0u, 0u, vi - 2u)];
                            }
                        }
                        buf_a[hermite_idx(ti, ui, vi)] = val;
                    }
                }
            }
        }
        prev_is_a = !prev_is_a;
    }

    var acc = fx_zero();
    var inv_r_pow = inv_r;
    for (var ord = 0u; ord <= max_ord; ord = ord + 1u) {
        let lo = (ord * (ord + 1u) * (ord + 2u)) / 6u;
        let hi = ((ord + 1u) * (ord + 2u) * (ord + 3u)) / 6u;
        var ord_sum = 0.0;
        for (var idx = lo; idx < hi; idx = idx + 1u) {
            let m = moments[off + idx];
            if (m != 0.0) {
                let tv = select(buf_b[idx], buf_a[idx], prev_is_a);
                ord_sum = ord_sum + m * tv;
            }
        }
        acc = fx_add_f32(acc, ord_sum * inv_r_pow);
        inv_r_pow = inv_r_pow * inv_r;
    }
    return acc;
}

fn eval_multipole_node(node: GpuMultipoleNode, c: vec3<f32>) -> Fx96 {
    let max_ord = node.max_ord;
    if (max_ord > 6u) {
        return fx_zero();
    }
    let d = node.center_rfar.xyz - c;
    let r2 = dot(d, d);
    let r = sqrt(r2);
    if (r <= 1e-6) {
        return fx_zero();
    }
    let inv_r = 1.0 / r;
    let off = node.moment_offset;
    if (max_ord == 0u) {
        return fx_add_f32(fx_zero(), moments[off] * inv_r);
    }

    let u = d * inv_r;
    if (max_ord >= 3u) {
        return eval_multipole_node_high(off, max_ord, u, inv_r);
    }

    let inv_r2 = inv_r * inv_r;
    var acc = fx_add_f32(fx_zero(), moments[off] * inv_r);
    let s1 = -(moments[off + 1u] * u.x + moments[off + 2u] * u.y + moments[off + 3u] * u.z);
    acc = fx_add_f32(acc, s1 * inv_r2);
    if (max_ord == 1u) {
        return acc;
    }
    let s2 = moments[off + 4u] * (3.0 * u.x * u.x - 1.0)
        + moments[off + 5u] * (3.0 * u.x * u.y)
        + moments[off + 6u] * (3.0 * u.x * u.z)
        + moments[off + 7u] * (3.0 * u.y * u.y - 1.0)
        + moments[off + 8u] * (3.0 * u.y * u.z)
        + moments[off + 9u] * (3.0 * u.z * u.z - 1.0);
    return fx_add_f32(acc, s2 * (inv_r2 * inv_r));
}

fn eval_multipole_acc(c: vec3<f32>, lid: u32, wg_threads: u32, is_active: bool) -> vec2<f32> {
    let n_nodes = u_esp.flags.y;
    var acc = fx_zero();
    for (var n0 = 0u; n0 < n_nodes; n0 = n0 + 64u) {
        let tile_n = min(64u, n_nodes - n0);
        for (var i = lid; i < tile_n; i = i + wg_threads) {
            wg_nodes[i] = nodes[n0 + i];
        }
        workgroupBarrier();
        if (is_active) {
            for (var i = 0u; i < tile_n; i = i + 1u) {
                let nd = wg_nodes[i];
                if (node_is_far(nd, wg_brick_lo, wg_brick_hi)) {
                    if (nd.max_ord <= 6u) {
                        acc = fx_add_fx(acc, eval_multipole_node(nd, c));
                    }
                } else if (nd.nuc_charge != 0.0) {
                    let dc = c - nd.center_rfar.xyz;
                    let r = sqrt(dot(dc, dc));
                    if (r > 1e-6) {
                        acc = fx_add_f32(acc, nd.nuc_charge / r);
                    }
                }
            }
        }
        workgroupBarrier();
    }
    return fx_to_df32(acc);
}

// Register-only Tier-0 evaluator (l_sum <= 2): zero dynamically indexed private arrays.
fn eval_pair_tier0(pr: GpuHermitePair, c: vec3<f32>) -> f32 {
    let d = pr.p_gamma.xyz - c;
    let gamma = pr.p_gamma.w;
    let r2 = dot(d, d);
    let r = sqrt(r2);
    let inv_r = select(0.0, 1.0 / r, r > 1e-6);
    let t_arg = gamma * r2;
    let l = min(pr.info.z, 2u);
    let asymp_f0 = bitcast<f32>(pr.info.w) * inv_r;

    if (l == 0u) {
        return terms[pr.info.x].weight * boys_f0(t_arg, asymp_f0);
    }

    var ds = vec3<f32>(0.0);
    var s0 = 0.0;
    var s1 = 0.0;
    var s2 = 0.0;
    var p1 = 1.0;
    var p2 = 1.0;
    if (t_arg >= 42.0) {
        let inv_s2t = inv_r / sqrt(2.0 * gamma);
        ds = d * inv_r;
        s0 = asymp_f0;
        s1 = -asymp_f0;
        s2 = 3.0 * asymp_f0;
        p1 = inv_s2t;
        p2 = inv_s2t * inv_s2t;
    } else {
        let s2g = sqrt(2.0 * gamma);
        ds = d * s2g;
        let fv = boys_f012(t_arg);
        s0 = fv.x;
        s1 = -fv.y;
        s2 = fv.z;
    }

    var r0 = s0;
    var r1 = 0.0;
    var r2v = 0.0;
    var r3 = 0.0;
    var r4 = 0.0;
    var r5 = 0.0;
    var r6 = 0.0;
    var r7 = 0.0;
    var r8 = 0.0;
    var r9 = 0.0;
    if (l == 1u) {
        r1 = ds.x * s1 * p1;
        r2v = ds.y * s1 * p1;
        r3 = ds.z * s1 * p1;
    } else {
        let b0 = s1;
        let b1 = ds.x * s2;
        let b2 = ds.y * s2;
        let b3 = ds.z * s2;
        r1 = ds.x * b0 * p1;
        r2v = ds.y * b0 * p1;
        r3 = ds.z * b0 * p1;
        r4 = (ds.x * b1 + b0) * p2;
        r5 = (ds.x * b2) * p2;
        r6 = (ds.x * b3) * p2;
        r7 = (ds.y * b2 + b0) * p2;
        r8 = (ds.y * b3) * p2;
        r9 = (ds.z * b3 + b0) * p2;
    }

    let t0 = pr.info.x;
    let tc = pr.info.y;
    var contrib = 0.0;
    var comp = 0.0;
    for (var k = 0u; k < tc; k = k + 1u) {
        let tm = terms[t0 + k];
        let hi = tm.index_ord & 0xFFFFu;
        var rv = 0.0;
        switch (hi) {
            case 0u: { rv = r0; }
            case 1u: { rv = r1; }
            case 2u: { rv = r2v; }
            case 3u: { rv = r3; }
            case 4u: { rv = r4; }
            case 5u: { rv = r5; }
            case 6u: { rv = r6; }
            case 7u: { rv = r7; }
            case 8u: { rv = r8; }
            case 9u: { rv = r9; }
            default: { rv = 0.0; }
        }
        let y = tm.weight * rv - comp;
        let s = contrib + y;
        comp = (s - contrib) - y;
        contrib = s;
    }
    return contrib;
}

// Compact tiered evaluator for Tiers 1-3 (MAX_L = 4/8/12, MAX_R = 35/165/455).
fn eval_pair_tier(pr: GpuHermitePair, c: vec3<f32>) -> f32 {
    let d = pr.p_gamma.xyz - c;
    let gamma = pr.p_gamma.w;
    let r2 = dot(d, d);
    let r = sqrt(r2);
    let inv_r = select(0.0, 1.0 / r, r > 1e-6);
    let t_arg = gamma * r2;
    let l = min(pr.info.z, MAX_L);
    let asymp_f0 = bitcast<f32>(pr.info.w) * inv_r;

    if (l == 0u) {
        return terms[pr.info.x].weight * boys_f0(t_arg, asymp_f0);
    }

    var f_buf: array<f32, MAX_L_PLUS_1>;
    var seeds: array<f32, MAX_L_PLUS_1>;
    var pow_scale: array<f32, MAX_L_PLUS_1>;
    var r_a: array<f32, MAX_R>;
    var r_b: array<f32, MAX_R>;

    var ds = vec3<f32>(0.0);
    pow_scale[0] = 1.0;

    if (t_arg >= 42.0) {
        ds = d * inv_r;
        seeds[0] = asymp_f0;
        for (var n = 1u; n <= l; n = n + 1u) {
            seeds[n] = -f32(2u * n - 1u) * seeds[n - 1u];
        }
        let inv_s2t = inv_r / sqrt(2.0 * gamma);
        for (var ord = 1u; ord <= l; ord = ord + 1u) {
            pow_scale[ord] = pow_scale[ord - 1u] * inv_s2t;
        }
    } else {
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
    var contrib = 0.0;
    var comp = 0.0;
    for (var k = 0u; k < tc; k = k + 1u) {
        let tm = terms[t0 + k];
        let hi = tm.index_ord & 0xFFFFu;
        let ord = tm.index_ord >> 16u;
        let rv = select(r_b[hi], r_a[hi], prev_is_a);
        let y = tm.weight * (rv * pow_scale[ord]) - comp;
        let s = contrib + y;
        comp = (s - contrib) - y;
        contrib = s;
    }
    return contrib;
}

fn eval_tier0_acc(c: vec3<f32>, lid: u32, wg_threads: u32, is_active: bool) -> vec2<f32> {
    let node_begin = u_esp.counts.y;
    let pair_begin = u_esp.counts.z;
    let pair_end = u_esp.counts.w;
    let node_end = u_esp.flags.y;
    let tier = u_esp.flags.z;
    let flat_mode = (u_esp.flags.x & 4u) != 0u;

    var acc = fx_zero();
    if (flat_mode) {
        let total_pairs = pair_end - pair_begin;
        for (var p0 = 0u; p0 < total_pairs; p0 = p0 + 64u) {
            let count = min(64u, total_pairs - p0);
            for (var i = lid; i < count; i = i + wg_threads) {
                wg_pairs[i] = pairs[pair_begin + p0 + i];
            }
            workgroupBarrier();
            if (is_active) {
                for (var k = 0u; k < count; k = k + 1u) {
                    acc = fx_add_f32(acc, -eval_pair_tier0(wg_pairs[k], c));
                }
            }
            workgroupBarrier();
        }
        return fx_to_df32(acc);
    }

    for (var n0 = node_begin; n0 < node_end; n0 = n0 + 64u) {
        let tile_n = min(64u, node_end - n0);
        for (var i = lid; i < tile_n; i = i + wg_threads) {
            wg_nodes[i] = nodes[n0 + i];
        }
        workgroupBarrier();
        if (lid == 0u) {
            filter_near_ranges_tile(n0, tile_n, pair_begin, pair_end, tier);
        }
        workgroupBarrier();
        let m = workgroupUniformLoad(&wg_range_count);
        for (var ri = 0u; ri < m; ri = ri + 1u) {
            let rg = workgroupUniformLoad(&wg_ranges[ri]);
            let r_len = rg.y - rg.x;
            for (var p0 = 0u; p0 < r_len; p0 = p0 + 64u) {
                let count = min(64u, r_len - p0);
                for (var i = lid; i < count; i = i + wg_threads) {
                    wg_pairs[i] = pairs[rg.x + p0 + i];
                }
                workgroupBarrier();
                if (is_active) {
                    for (var k = 0u; k < count; k = k + 1u) {
                        acc = fx_add_f32(acc, -eval_pair_tier0(wg_pairs[k], c));
                    }
                }
                workgroupBarrier();
            }
        }
    }
    return fx_to_df32(acc);
}

fn eval_tier_acc(c: vec3<f32>, lid: u32, wg_threads: u32, is_active: bool) -> vec2<f32> {
    let node_begin = u_esp.counts.y;
    let pair_begin = u_esp.counts.z;
    let pair_end = u_esp.counts.w;
    let node_end = u_esp.flags.y;
    let tier = u_esp.flags.z;
    let flat_mode = (u_esp.flags.x & 4u) != 0u;

    var acc = fx_zero();
    if (flat_mode) {
        if (is_active) {
            for (var pi = pair_begin; pi < pair_end; pi = pi + 1u) {
                acc = fx_add_f32(acc, -eval_pair_tier(pairs[pi], c));
            }
        }
        return fx_to_df32(acc);
    }

    for (var n0 = node_begin; n0 < node_end; n0 = n0 + 64u) {
        let tile_n = min(64u, node_end - n0);
        for (var i = lid; i < tile_n; i = i + wg_threads) {
            wg_nodes[i] = nodes[n0 + i];
        }
        workgroupBarrier();
        if (lid == 0u) {
            filter_near_ranges_tile(n0, tile_n, pair_begin, pair_end, tier);
        }
        workgroupBarrier();
        let m = wg_range_count;
        if (is_active) {
            for (var ri = 0u; ri < m; ri = ri + 1u) {
                let rg = wg_ranges[ri];
                for (var pi = rg.x; pi < rg.y; pi = pi + 1u) {
                    acc = fx_add_f32(acc, -eval_pair_tier(pairs[pi], c));
                }
            }
        }
        workgroupBarrier();
    }
    return fx_to_df32(acc);
}

@compute @workgroup_size(WG_POINTS, 1, 1)
fn cs_esp_multipole_points(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let idx = gid.x;
    let n_items = u_esp.counts.x;
    let is_active = idx < n_items;
    var c = vec3<f32>(0.0);
    if (is_active) {
        c = points[idx].xyz;
    }
    load_canonical_point_brick(gid.x, lid, n_items);
    let acc = eval_multipole_acc(c, lid, WG_POINTS, is_active);
    if (is_active) {
        out_esp[idx] = acc;
    }
}

@compute @workgroup_size(4, 4, WG_GRID_Z)
fn cs_esp_multipole_grid(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let slab_nx = u_esp.dims.x;
    let ny = u_esp.dims.y;
    let nz = u_esp.dims.z;
    let is_active = gid.x < slab_nx && gid.y < ny && gid.z < nz;
    let c = u_esp.origin_slab.xyz
        + (u_esp.origin_slab.w + f32(gid.x)) * u_esp.ax0.xyz
        + f32(gid.y) * u_esp.ax1.xyz
        + f32(gid.z) * u_esp.ax2.xyz;
    load_canonical_grid_brick(gid, lid);
    let acc = eval_multipole_acc(c, lid, 16u * WG_GRID_Z, is_active);
    if (is_active) {
        let idx = (gid.x * ny + gid.y) * nz + gid.z;
        out_esp[idx] = acc;
    }
}

@compute @workgroup_size(WG_POINTS, 1, 1)
fn cs_esp_tier0_points(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let idx = gid.x;
    let n_items = u_esp.counts.x;
    let is_active = idx < n_items;
    var c = vec3<f32>(0.0);
    if (is_active) {
        c = points[idx].xyz;
    }
    load_canonical_point_brick(gid.x, lid, n_items);
    let acc = eval_tier0_acc(c, lid, WG_POINTS, is_active);
    if (is_active) {
        out_esp[idx] = acc;
    }
}

@compute @workgroup_size(4, 4, WG_GRID_Z)
fn cs_esp_tier0_grid(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let slab_nx = u_esp.dims.x;
    let ny = u_esp.dims.y;
    let nz = u_esp.dims.z;
    let is_active = gid.x < slab_nx && gid.y < ny && gid.z < nz;
    let c = u_esp.origin_slab.xyz
        + (u_esp.origin_slab.w + f32(gid.x)) * u_esp.ax0.xyz
        + f32(gid.y) * u_esp.ax1.xyz
        + f32(gid.z) * u_esp.ax2.xyz;
    load_canonical_grid_brick(gid, lid);
    let acc = eval_tier0_acc(c, lid, 16u * WG_GRID_Z, is_active);
    if (is_active) {
        let idx = (gid.x * ny + gid.y) * nz + gid.z;
        out_esp[idx] = acc;
    }
}

@compute @workgroup_size(WG_POINTS, 1, 1)
fn cs_esp_tier_points(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let idx = gid.x;
    let n_items = u_esp.counts.x;
    let is_active = idx < n_items;
    var c = vec3<f32>(0.0);
    if (is_active) {
        c = points[idx].xyz;
    }
    load_canonical_point_brick(gid.x, lid, n_items);
    let acc = eval_tier_acc(c, lid, WG_POINTS, is_active);
    if (is_active) {
        out_esp[idx] = acc;
    }
}

@compute @workgroup_size(4, 4, WG_GRID_Z)
fn cs_esp_tier_grid(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let slab_nx = u_esp.dims.x;
    let ny = u_esp.dims.y;
    let nz = u_esp.dims.z;
    let is_active = gid.x < slab_nx && gid.y < ny && gid.z < nz;
    let c = u_esp.origin_slab.xyz
        + (u_esp.origin_slab.w + f32(gid.x)) * u_esp.ax0.xyz
        + f32(gid.y) * u_esp.ax1.xyz
        + f32(gid.z) * u_esp.ax2.xyz;
    load_canonical_grid_brick(gid, lid);
    let acc = eval_tier_acc(c, lid, 16u * WG_GRID_Z, is_active);
    if (is_active) {
        let idx = (gid.x * ny + gid.y) * nz + gid.z;
        out_esp[idx] = acc;
    }
}
