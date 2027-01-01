// GPU compute shader for error-bounded multipole far-field ESP and angular-tiered
// near-field McMurchie-Davidson Hermite Coulomb evaluation.
//
// Accumulation uses exact 96-bit signed fixed-point arithmetic (scale = 2^48,
// range +-2^47 Ha, resolution 3.55e-15 Ha) packed in native `vec4<u32>`
// (`(w0, w1, w2, ovf)`), converted once at output to a non-overlapping
// `vec2<f32>` = (hi, lo) pair. Integer accumulation avoids fast-math algebraic
// reassociation of error-free float transforms across GPU compilers while
// preserving full cancellation accuracy for large heavy-atom potentials.
// Distance and asymptotic Boys terms use IEEE `1.0 / sqrt(r2)` and precomputed
// `asymp_f0_pref = 0.5 * sqrt(pi / gamma)` packed in `GpuHermitePair.info.w`.
//
// Scale invariance: packed term weights store D_tilde_{t,u,v} = D_{t,u,v} * (2*gamma)^(ord/2)
// and packed indices store `(ord << 16) | hi`.
//
// Every pass runs at 64 invocations (`64x1x1` points or `4x4x4` grid voxels) in uniform
// control flow, computes the canonical 64-item brick AABB once per workgroup (padded outward by
// `1e-5` bohr), builds a shared near-node list in `NEAR_CAP = 512` windows, and cooperatively
// tiles near-field pairs (`PAIR_TILE = 64`) and dense Tier 0-1 weights (`wg_w`) in `<= 16 KiB`
// of `var<workgroup>` memory.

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

@group(0) @binding(0) var<uniform> u_esp: EspUniform;
// --- BEGIN ESP_POINTS_BINDING ---
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
// --- END ESP_POINTS_BINDING ---
@group(0) @binding(2) var<storage, read> nodes: array<GpuMultipoleNode>;
// --- BEGIN ESP_TIER_BINDINGS ---
@group(0) @binding(3) var<storage, read> node_tier_ranges: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> pairs: array<GpuHermitePair>;
@group(0) @binding(6) var<storage, read> wts: array<f32>;
// --- END ESP_TIER_BINDINGS ---
@group(0) @binding(5) var<storage, read_write> out_esp: array<vec2<f32>>;
// --- BEGIN ESP_MP_BINDINGS ---
struct GpuCluster {
    center_rfar: vec4<f32>,
    escape_leaf: vec4<u32>,
    moment_leaves: vec4<u32>,
    m2l_a: vec4<f32>,
    m2l_b: vec4<f32>,
};

@group(0) @binding(7) var<storage, read> moments: array<f32>;
@group(0) @binding(10) var<storage, read> clusters: array<GpuCluster>;
@group(0) @binding(11) var<storage, read> cluster_moments: array<f32>;
// --- END ESP_MP_BINDINGS ---
@group(0) @binding(8) var<storage, read_write> acc_fx: array<vec4<u32>>;
// --- BEGIN ESP_BOYS_BINDING ---
@group(0) @binding(9) var<storage, read> boys_tab: array<f32>;
// --- END ESP_BOYS_BINDING ---
// --- BEGIN ESP_RYS_BINDING ---
@group(0) @binding(12) var<storage, read> rys_tab: array<vec4<f32>>;
// --- END ESP_RYS_BINDING ---

const WG_POINTS: u32 = 64u;
const WG_GRID_Z: u32 = 4u;
const PAIR_TILE: u32 = 64u;
const NEAR_CAP: u32 = 512u;

var<workgroup> wg_near: array<u32, NEAR_CAP>;
var<workgroup> wg_near_count: atomic<u32>;
var<workgroup> wg_count_uniform: u32;
// --- BEGIN ESP_TIER_WG ---
var<workgroup> wg_pair_pg: array<vec4<f32>, PAIR_TILE>;
var<workgroup> wg_pair_info: array<vec4<u32>, PAIR_TILE>;
var<workgroup> wg_pair_range: vec2<u32>;
// --- END ESP_TIER_WG ---
// --- BEGIN ESP_DENSE_WG ---
const WMAX: u32 = 10u;
const WG_W_LEN: u32 = PAIR_TILE * WMAX;
var<workgroup> wg_w: array<f32, WG_W_LEN>;
// --- END ESP_DENSE_WG ---

const PI: f32 = 3.14159265;
const FAR_FINITE_LIMIT: f32 = 3.402823e38;
const INF_POS: f32 = 3.4028234e38;

// --- BEGIN ESP_FX96_SECTION ---
// Exact 96-bit signed fixed-point accumulator in `vec4<u32>` = (w0, w1, w2, ovf):
// value = (w2*2^64 + w1*2^32 + w0) * 2^-48.
fn fx_zero() -> vec4<u32> {
    return vec4<u32>(0u, 0u, 0u, 0u);
}

fn fx_add_fx(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let s0 = a.x + b.x;
    let carry0 = select(0u, 1u, s0 < a.x);
    let s1a = a.y + b.y;
    let c1a = select(0u, 1u, s1a < a.y);
    let s1 = s1a + carry0;
    let c1b = select(0u, 1u, s1 < s1a);
    let s2 = a.z + b.z + c1a + c1b;
    let sign_same = ((a.z ^ b.z) & 0x80000000u) == 0u;
    let sign_flip = ((a.z ^ s2) & 0x80000000u) != 0u;
    let ovf = select(a.w | b.w, 1u, sign_same && sign_flip);
    return vec4<u32>(s0, s1, s2, ovf);
}

fn fx_add_f32(acc: vec4<u32>, x: f32) -> vec4<u32> {
    let ux = bitcast<u32>(x);
    let exp = (ux >> 23u) & 0xFFu;
    if (exp == 0xFFu) {
        return vec4<u32>(acc.x, acc.y, acc.z, 1u);
    }
    if (exp == 0u) {
        return acc;
    }
    let bit_pos = i32(exp) - 102;
    if (bit_pos <= -24) {
        return acc;
    }
    if (bit_pos >= 72) {
        return vec4<u32>(acc.x, acc.y, acc.z, 1u);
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
        return vec4<u32>(acc.x, acc.y, acc.z, 1u);
    }
    if ((ux & 0x80000000u) != 0u) {
        m0 = ~m0 + 1u;
        let c0 = select(0u, 1u, m0 == 0u);
        m1 = ~m1 + c0;
        let c1 = select(0u, 1u, c0 == 1u && m1 == 0u);
        m2 = ~m2 + c1;
    }
    return fx_add_fx(acc, vec4<u32>(m0, m1, m2, 0u));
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

fn fx_to_df32(acc: vec4<u32>) -> vec2<f32> {
    if (acc.w != 0u) {
        return vec2<f32>(bitcast<f32>(0x7FC00000u), 0.0);
    }
    let neg = (acc.z & 0x80000000u) != 0u;
    var m0 = acc.x;
    var m1 = acc.y;
    var m2 = acc.z;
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
// --- END ESP_FX96_SECTION ---

fn load_near_count_wg(lid: u32) -> u32 {
    if (lid == 0u) {
        wg_count_uniform = atomicLoad(&wg_near_count);
    }
    return workgroupUniformLoad(&wg_count_uniform);
}

fn esp_load_acc(idx: u32) -> vec4<u32> {
    if ((u_esp.flags.x & 8u) != 0u) {
        return acc_fx[idx];
    }
    return fx_zero();
}

fn esp_finish_acc(idx: u32, acc: vec4<u32>) {
    if ((u_esp.flags.x & 16u) != 0u) {
        acc_fx[idx] = acc;
    } else {
        out_esp[idx] = fx_to_df32(acc);
    }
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

fn node_is_far_rfar(center_rfar: vec4<f32>, brick_lo: vec3<f32>, brick_hi: vec3<f32>) -> bool {
    let r_far = center_rfar.w;
    if (r_far >= FAR_FINITE_LIMIT) {
        return false;
    }
    return aabb_min_dist(center_rfar.xyz, brick_lo, brick_hi) >= r_far;
}

// --- BEGIN ESP_POINTS_HELPER ---
var<workgroup> wg_lo: array<vec3<f32>, 64>;
var<workgroup> wg_hi: array<vec3<f32>, 64>;
var<workgroup> wg_brick_lo: vec3<f32>;
var<workgroup> wg_brick_hi: vec3<f32>;

fn compute_canonical_point_brick_wg(
    lid: u32,
    is_active: bool,
    c: vec3<f32>,
    out_lo: ptr<function, vec3<f32>>,
    out_hi: ptr<function, vec3<f32>>,
) {
    wg_lo[lid] = select(vec3<f32>(INF_POS), c, is_active);
    wg_hi[lid] = select(vec3<f32>(-INF_POS), c, is_active);
    workgroupBarrier();
    if (lid < 32u) {
        wg_lo[lid] = min(wg_lo[lid], wg_lo[lid + 32u]);
        wg_hi[lid] = max(wg_hi[lid], wg_hi[lid + 32u]);
    }
    workgroupBarrier();
    if (lid < 16u) {
        wg_lo[lid] = min(wg_lo[lid], wg_lo[lid + 16u]);
        wg_hi[lid] = max(wg_hi[lid], wg_hi[lid + 16u]);
    }
    workgroupBarrier();
    if (lid < 8u) {
        wg_lo[lid] = min(wg_lo[lid], wg_lo[lid + 8u]);
        wg_hi[lid] = max(wg_hi[lid], wg_hi[lid + 8u]);
    }
    workgroupBarrier();
    if (lid < 4u) {
        wg_lo[lid] = min(wg_lo[lid], wg_lo[lid + 4u]);
        wg_hi[lid] = max(wg_hi[lid], wg_hi[lid + 4u]);
    }
    workgroupBarrier();
    if (lid < 2u) {
        wg_lo[lid] = min(wg_lo[lid], wg_lo[lid + 2u]);
        wg_hi[lid] = max(wg_hi[lid], wg_hi[lid + 2u]);
    }
    workgroupBarrier();
    if (lid == 0u) {
        let lo0 = min(wg_lo[0], wg_lo[1]);
        let hi0 = max(wg_hi[0], wg_hi[1]);
        let has_any = lo0.x <= hi0.x;
        wg_brick_lo = select(vec3<f32>(0.0), lo0 - vec3<f32>(1e-5), has_any);
        wg_brick_hi = select(vec3<f32>(0.0), hi0 + vec3<f32>(1e-5), has_any);
    }
    *out_lo = workgroupUniformLoad(&wg_brick_lo);
    *out_hi = workgroupUniformLoad(&wg_brick_hi);
}
// --- END ESP_POINTS_HELPER ---

// --- BEGIN ESP_GRID_HELPER ---
fn compute_canonical_grid_brick(
    gid: vec3<u32>,
    out_lo: ptr<function, vec3<f32>>,
    out_hi: ptr<function, vec3<f32>>,
) {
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
        let orig = u_esp.origin_slab.xyz;
        let ax0 = u_esp.ax0.xyz;
        let ax1 = u_esp.ax1.xyz;
        let ax2 = u_esp.ax2.xyz;
        let x0v = x_lo * ax0;
        let x1v = x_hi * ax0;
        let y0v = y_lo * ax1;
        let y1v = y_hi * ax1;
        let z0v = z_lo * ax2;
        let z1v = z_hi * ax2;
        let lo = orig + min(x0v, x1v) + min(y0v, y1v) + min(z0v, z1v);
        let hi = orig + max(x0v, x1v) + max(y0v, y1v) + max(z0v, z1v);
        *out_lo = lo - vec3<f32>(1e-5);
        *out_hi = hi + vec3<f32>(1e-5);
    } else {
        *out_lo = vec3<f32>(0.0);
        *out_hi = vec3<f32>(0.0);
    }
}
// --- END ESP_GRID_HELPER ---

// --- BEGIN ESP_BOYS_COMMON ---
const BOYS_TAB_M: u32 = 18u;
const BOYS_TAB_MAX_K: u32 = 900u;
const BOYS_T_MAX_F32: f32 = 45.0;

fn boys_table_f0(t: f32) -> f32 {
    let tc = max(t, 0.0);
    if (tc >= BOYS_T_MAX_F32) {
        return 0.5 * sqrt(PI / tc);
    }
    let k = min(u32(round(tc * 20.0)), BOYS_TAB_MAX_K);
    let delta = f32(k) * 0.05 - tc;
    let base = k * BOYS_TAB_M;
    var f = boys_tab[base + 5u] * (1.0 / 120.0);
    f = f * delta + boys_tab[base + 4u] * (1.0 / 24.0);
    f = f * delta + boys_tab[base + 3u] * (1.0 / 6.0);
    f = f * delta + boys_tab[base + 2u] * 0.5;
    f = f * delta + boys_tab[base + 1u];
    return f * delta + boys_tab[base];
}
// --- END ESP_BOYS_COMMON ---

// --- BEGIN ESP_PAIR_COMMON ---
fn load_dense_weight(idx: u32) -> f32 {
    return wts[idx];
}

// --- BEGIN ESP_DENSE_FALLBACK ---
fn eval_pair_dense(p_gamma: vec4<f32>, info: vec4<u32>, c: vec3<f32>) -> f32 {
    let d = p_gamma.xyz - c;
    let t_arg = p_gamma.w * dot(d, d);
    return wg_w[info.x] + 0.0 * t_arg;
}
// --- END ESP_DENSE_FALLBACK ---
// --- ESP_GENERATED_PAIR_EVAL ---
// --- END ESP_PAIR_COMMON ---

// --- BEGIN ESP_DENSE_ACC_SECTION ---
// --- BEGIN ESP_TILE_WSPAN_LOAD ---
fn load_tile_weight_span_wg(lid: u32, tile_len: u32) -> vec2<u32> {
    let w_base_0 = wg_pair_info[0].x;
    let last_inf = wg_pair_info[tile_len - 1u];
    return vec2<u32>(w_base_0, (last_inf.x + last_inf.y) - w_base_0);
}
// --- END ESP_TILE_WSPAN_LOAD ---
fn eval_tier_dense_acc(
    acc_in: vec4<u32>,
    c: vec3<f32>,
    brick_lo: vec3<f32>,
    brick_hi: vec3<f32>,
    lid: u32,
    is_active: bool,
) -> vec4<u32> {
    let node_begin = u_esp.counts.y;
    let pair_begin = u_esp.counts.z;
    let pair_end = u_esp.counts.w;
    let node_end = u_esp.flags.y;
    let tier = u_esp.flags.z;
    let flat_mode = (u_esp.flags.x & 4u) != 0u;

    var acc = acc_in;
    if (flat_mode) {
        for (var tile_start = pair_begin; tile_start < pair_end; tile_start = tile_start + PAIR_TILE) {
            let tile_len = min(PAIR_TILE, pair_end - tile_start);
            if (lid < tile_len) {
                let src_p = pairs[tile_start + lid];
                wg_pair_pg[lid] = src_p.p_gamma;
                wg_pair_info[lid] = src_p.info;
            }
            workgroupBarrier();
            let wspan = load_tile_weight_span_wg(lid, tile_len);
            let w_base_0 = wspan.x;
            let w_total = wspan.y;
            for (var wi = lid; wi < w_total; wi = wi + 64u) {
                wg_w[wi] = load_dense_weight(w_base_0 + wi);
            }
            workgroupBarrier();
            if (is_active) {
                var node_sum = 0.0;
                for (var k = 0u; k < tile_len; k = k + 1u) {
                    let pg = wg_pair_pg[k];
                    var inf = wg_pair_info[k];
                    inf.x = inf.x - w_base_0;
                    node_sum = node_sum + eval_pair_dense(pg, inf, c);
                }
                acc = fx_add_f32(acc, -node_sum);
            }
            workgroupBarrier();
        }
    } else {
        for (var win_start = node_begin; win_start < node_end; win_start = win_start + NEAR_CAP) {
            if (lid == 0u) {
                atomicStore(&wg_near_count, 0u);
            }
            workgroupBarrier();
            let win_end = min(win_start + NEAR_CAP, node_end);
            for (var ni = win_start + lid; ni < win_end; ni = ni + 64u) {
                let tr = node_tier_ranges[ni * 4u + tier];
                if (tr.x < tr.y && tr.x < pair_end && tr.y > pair_begin) {
                    if (!node_is_far_rfar(nodes[ni].center_rfar, brick_lo, brick_hi)) {
                        let slot = atomicAdd(&wg_near_count, 1u);
                        wg_near[slot] = ni;
                    }
                }
            }
            workgroupBarrier();
            let near_cnt = load_near_count_wg(lid);
            for (var ni_idx = 0u; ni_idx < near_cnt; ni_idx = ni_idx + 1u) {
                if (lid == 0u) {
                    let ni = wg_near[ni_idx];
                    let tr = node_tier_ranges[ni * 4u + tier];
                    let lo = max(tr.x, pair_begin) - pair_begin;
                    let hi = min(tr.y, pair_end) - pair_begin;
                    wg_pair_range = vec2<u32>(lo, hi);
                }
                let pr = workgroupUniformLoad(&wg_pair_range);
                var node_sum = 0.0;
                for (var tile_start = pr.x; tile_start < pr.y; tile_start = tile_start + PAIR_TILE) {
                    let tile_len = min(PAIR_TILE, pr.y - tile_start);
                    if (lid < tile_len) {
                        let src_p = pairs[tile_start + lid];
                        wg_pair_pg[lid] = src_p.p_gamma;
                        wg_pair_info[lid] = src_p.info;
                    }
                    workgroupBarrier();
                    let wspan = load_tile_weight_span_wg(lid, tile_len);
                    let w_base_0 = wspan.x;
                    let w_total = wspan.y;
                    for (var wi = lid; wi < w_total; wi = wi + 64u) {
                        wg_w[wi] = load_dense_weight(w_base_0 + wi);
                    }
                    workgroupBarrier();
                    if (is_active) {
                        for (var k = 0u; k < tile_len; k = k + 1u) {
                            let pg = wg_pair_pg[k];
                            var inf = wg_pair_info[k];
                            inf.x = inf.x - w_base_0;
                            node_sum = node_sum + eval_pair_dense(pg, inf, c);
                        }
                    }
                    workgroupBarrier();
                }
                if (is_active) {
                    acc = fx_add_f32(acc, -node_sum);
                }
            }
            workgroupBarrier();
        }
    }
    return acc;
}
// --- END ESP_DENSE_ACC_SECTION ---

// --- BEGIN ESP_MULTIPOLE_SECTION ---
// --- BEGIN ESP_NEAR_COUNT_LEAF_LOAD ---
fn load_near_count_leaf_wg(lid: u32) -> u32 {
    return load_near_count_wg(lid);
}
// --- END ESP_NEAR_COUNT_LEAF_LOAD ---
fn mp_seed(n: u32) -> f32 {
    switch (n) {
        case 0u: { return 1.0; }
        case 1u: { return -1.0; }
        case 2u: { return 3.0; }
        case 3u: { return -15.0; }
        case 4u: { return 105.0; }
        case 5u: { return -945.0; }
        default: { return 10395.0; }
    }
}

fn eval_multipole_node_high(
    off: u32,
    max_ord: u32,
    u: vec3<f32>,
    inv_r: f32,
    acc: ptr<function, vec4<u32>>,
) {
    let m_ord = clamp(max_ord, 3u, 6u);
    var buf: array<f32, 84>;
    buf[0] = mp_seed(m_ord);

    for (var n_rev = 0u; n_rev < m_ord; n_rev = n_rev + 1u) {
        let n = m_ord - 1u - n_rev;
        let ord_lim = m_ord - n;
        for (var ord_rev = 0u; ord_rev < ord_lim; ord_rev = ord_rev + 1u) {
            let ord = ord_lim - ord_rev;
            for (var t_rev = 0u; t_rev <= ord; t_rev = t_rev + 1u) {
                let ti = ord - t_rev;
                let rem = ord - ti;
                for (var u_rev = 0u; u_rev <= rem; u_rev = u_rev + 1u) {
                    let ui = rem - u_rev;
                    let vi = rem - ui;
                    var val = 0.0;
                    if (ti > 0u) {
                        val = u.x * buf[hermite_idx(ti - 1u, ui, vi)];
                        if (ti > 1u) {
                            val = val + f32(ti - 1u) * buf[hermite_idx(ti - 2u, ui, vi)];
                        }
                    } else if (ui > 0u) {
                        val = u.y * buf[hermite_idx(0u, ui - 1u, vi)];
                        if (ui > 1u) {
                            val = val + f32(ui - 1u) * buf[hermite_idx(0u, ui - 2u, vi)];
                        }
                    } else {
                        val = u.z * buf[hermite_idx(0u, 0u, vi - 1u)];
                        if (vi > 1u) {
                            val = val + f32(vi - 1u) * buf[hermite_idx(0u, 0u, vi - 2u)];
                        }
                    }
                    buf[hermite_idx(ti, ui, vi)] = val;
                }
            }
        }
        buf[0] = mp_seed(n);
    }

    var node_sum = 0.0;
    var inv_r_pow = inv_r;
    for (var ord = 0u; ord <= m_ord; ord = ord + 1u) {
        let lo = (ord * (ord + 1u) * (ord + 2u)) / 6u;
        let hi = ((ord + 1u) * (ord + 2u) * (ord + 3u)) / 6u;
        var ord_sum = 0.0;
        for (var idx = lo; idx < hi; idx = idx + 1u) {
            let m = moments[off + idx];
            if (m != 0.0) {
                ord_sum = ord_sum + m * buf[idx];
            }
        }
        node_sum = node_sum + ord_sum * inv_r_pow;
        inv_r_pow = inv_r_pow * inv_r;
    }
    *acc = fx_add_f32(*acc, node_sum);
}

fn eval_multipole_node(
    center: vec3<f32>,
    max_ord: u32,
    off: u32,
    c: vec3<f32>,
    acc: ptr<function, vec4<u32>>,
) {
    let d = center - c;
    let r = sqrt(dot(d, d));
    if (r <= 1e-6 || max_ord > 6u) {
        return;
    }
    let inv_r = 1.0 / r;
    if (max_ord == 0u) {
        *acc = fx_add_f32(*acc, moments[off] * inv_r);
        return;
    }
    let u = d * inv_r;
    if (max_ord >= 3u) {
        eval_multipole_node_high(off, max_ord, u, inv_r, acc);
        return;
    }
    let inv_r2 = inv_r * inv_r;
    let s1 = -(moments[off + 1u] * u.x + moments[off + 2u] * u.y + moments[off + 3u] * u.z);
    var node_sum = moments[off] * inv_r + s1 * inv_r2;
    if (max_ord == 2u) {
        let s2 = moments[off + 4u] * (3.0 * u.x * u.x - 1.0)
            + moments[off + 5u] * (3.0 * u.x * u.y)
            + moments[off + 6u] * (3.0 * u.x * u.z)
            + moments[off + 7u] * (3.0 * u.y * u.y - 1.0)
            + moments[off + 8u] * (3.0 * u.y * u.z)
            + moments[off + 9u] * (3.0 * u.z * u.z - 1.0);
        node_sum = node_sum + s2 * (inv_r2 * inv_r);
    }
    *acc = fx_add_f32(*acc, node_sum);
}

fn eval_cluster_multipole_high(
    off: u32,
    max_ord: u32,
    u: vec3<f32>,
    inv_r: f32,
    acc: ptr<function, vec4<u32>>,
) {
    let m_ord = clamp(max_ord, 3u, 6u);
    var buf: array<f32, 84>;
    buf[0] = mp_seed(m_ord);

    for (var n_rev = 0u; n_rev < m_ord; n_rev = n_rev + 1u) {
        let n = m_ord - 1u - n_rev;
        let ord_lim = m_ord - n;
        for (var ord_rev = 0u; ord_rev < ord_lim; ord_rev = ord_rev + 1u) {
            let ord = ord_lim - ord_rev;
            for (var t_rev = 0u; t_rev <= ord; t_rev = t_rev + 1u) {
                let ti = ord - t_rev;
                let rem = ord - ti;
                for (var u_rev = 0u; u_rev <= rem; u_rev = u_rev + 1u) {
                    let ui = rem - u_rev;
                    let vi = rem - ui;
                    var val = 0.0;
                    if (ti > 0u) {
                        val = u.x * buf[hermite_idx(ti - 1u, ui, vi)];
                        if (ti > 1u) {
                            val = val + f32(ti - 1u) * buf[hermite_idx(ti - 2u, ui, vi)];
                        }
                    } else if (ui > 0u) {
                        val = u.y * buf[hermite_idx(0u, ui - 1u, vi)];
                        if (ui > 1u) {
                            val = val + f32(ui - 1u) * buf[hermite_idx(0u, ui - 2u, vi)];
                        }
                    } else {
                        val = u.z * buf[hermite_idx(0u, 0u, vi - 1u)];
                        if (vi > 1u) {
                            val = val + f32(vi - 1u) * buf[hermite_idx(0u, 0u, vi - 2u)];
                        }
                    }
                    buf[hermite_idx(ti, ui, vi)] = val;
                }
            }
        }
        buf[0] = mp_seed(n);
    }

    var node_sum = 0.0;
    var inv_r_pow = inv_r;
    for (var ord = 0u; ord <= m_ord; ord = ord + 1u) {
        let lo = (ord * (ord + 1u) * (ord + 2u)) / 6u;
        let hi = ((ord + 1u) * (ord + 2u) * (ord + 3u)) / 6u;
        var ord_sum = 0.0;
        for (var idx = lo; idx < hi; idx = idx + 1u) {
            let m = cluster_moments[off + idx];
            if (m != 0.0) {
                ord_sum = ord_sum + m * buf[idx];
            }
        }
        node_sum = node_sum + ord_sum * inv_r_pow;
        inv_r_pow = inv_r_pow * inv_r;
    }
    *acc = fx_add_f32(*acc, node_sum);
}

fn eval_cluster_multipole(
    center: vec3<f32>,
    max_ord: u32,
    off: u32,
    c: vec3<f32>,
    acc: ptr<function, vec4<u32>>,
) {
    let d = center - c;
    let r = sqrt(dot(d, d));
    if (r <= 1e-6 || max_ord > 6u) {
        return;
    }
    let inv_r = 1.0 / r;
    if (max_ord == 0u) {
        *acc = fx_add_f32(*acc, cluster_moments[off] * inv_r);
        return;
    }
    let u = d * inv_r;
    if (max_ord >= 3u) {
        eval_cluster_multipole_high(off, max_ord, u, inv_r, acc);
        return;
    }
    let inv_r2 = inv_r * inv_r;
    let s1 = -(cluster_moments[off + 1u] * u.x
        + cluster_moments[off + 2u] * u.y
        + cluster_moments[off + 3u] * u.z);
    var node_sum = cluster_moments[off] * inv_r + s1 * inv_r2;
    if (max_ord == 2u) {
        let s2 = cluster_moments[off + 4u] * (3.0 * u.x * u.x - 1.0)
            + cluster_moments[off + 5u] * (3.0 * u.x * u.y)
            + cluster_moments[off + 6u] * (3.0 * u.x * u.z)
            + cluster_moments[off + 7u] * (3.0 * u.y * u.y - 1.0)
            + cluster_moments[off + 8u] * (3.0 * u.y * u.z)
            + cluster_moments[off + 9u] * (3.0 * u.z * u.z - 1.0);
        node_sum = node_sum + s2 * (inv_r2 * inv_r);
    }
    *acc = fx_add_f32(*acc, node_sum);
}

const M2L_CAP: u32 = 128u;
var<workgroup> wg_t0: array<f32, 455>;
var<workgroup> wg_t1: array<f32, 455>;
var<workgroup> wg_local: array<f32, 84>;
var<workgroup> wg_m2l: array<u32, M2L_CAP>;
var<workgroup> wg_rad: array<f32, 64>;
var<workgroup> wg_brick_rad: f32;
var<workgroup> wg_budget_scale: f32;
var<workgroup> wg_mp_ctrl4: vec4<u32>;
var<workgroup> wg_m2l_hdr: vec4<f32>;
var<workgroup> wg_m2l_meta: vec2<u32>;

fn mp_seed12(n: u32) -> f32 {
    switch (n) {
        case 0u: { return 1.0; }
        case 1u: { return -1.0; }
        case 2u: { return 3.0; }
        case 3u: { return -15.0; }
        case 4u: { return 105.0; }
        case 5u: { return -945.0; }
        case 6u: { return 10395.0; }
        case 7u: { return -135135.0; }
        case 8u: { return 2027025.0; }
        case 9u: { return -34459425.0; }
        case 10u: { return 654729075.0; }
        case 11u: { return -13749310575.0; }
        default: { return 316234143225.0; }
    }
}

fn inv_fact6(n: u32) -> f32 {
    switch (n) {
        case 0u, 1u: { return 1.0; }
        case 2u: { return 0.5; }
        case 3u: { return 1.0 / 6.0; }
        case 4u: { return 1.0 / 24.0; }
        case 5u: { return 1.0 / 120.0; }
        default: { return 1.0 / 720.0; }
    }
}

fn decode_hermite_tuv(idx: u32) -> vec4<u32> {
    if (idx == 0u) {
        return vec4<u32>(0u, 0u, 0u, 0u);
    }
    var lo_o = select(1u, 7u, idx >= 84u);
    var hi_o = select(6u, 12u, idx >= 84u);
    let m2 = (lo_o + hi_o + 1u) >> 1u;
    let b2 = (m2 * (m2 + 1u) * (m2 + 2u)) / 6u;
    lo_o = select(lo_o, m2, idx >= b2);
    hi_o = select(m2 - 1u, hi_o, idx >= b2);
    let m3 = (lo_o + hi_o + 1u) >> 1u;
    let b3 = (m3 * (m3 + 1u) * (m3 + 2u)) / 6u;
    lo_o = select(lo_o, m3, idx >= b3);
    hi_o = select(m3 - 1u, hi_o, idx >= b3);
    let m4 = (lo_o + hi_o + 1u) >> 1u;
    let b4 = (m4 * (m4 + 1u) * (m4 + 2u)) / 6u;
    let ord = select(lo_o, m4, idx >= b4);
    let base = (ord * (ord + 1u) * (ord + 2u)) / 6u;
    let off = idx - base;
    let rem = u32((sqrt(f32(8u * off + 1u) + 0.25) - 1.0) * 0.5);
    let t = ord - rem;
    let v = off - (rem * (rem + 1u)) / 2u;
    let u = rem - v;
    return vec4<u32>(t, u, v, ord);
}

// --- BEGIN ESP_L2P_FALLBACK ---
fn eval_l2p(p: vec3<f32>, center: vec3<f32>) -> f32 {
    let d = p - center;
    return wg_local[0] + 0.0 * (d.x + d.y + d.z);
}
// --- END ESP_L2P_FALLBACK ---
// --- ESP_GENERATED_L2P ---

fn aabb_min_dist_wgsl(p: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    let d = max(max(lo - p, p - hi), vec3<f32>(0.0));
    return length(d);
}

fn aabb_max_dist_wgsl(p: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    let d = max(abs(hi - p), abs(lo - p));
    return length(d);
}

fn compute_brick_budget_scale_wgsl(
    n_clusters: u32,
    v_base: u32,
    brick_lo: vec3<f32>,
    brick_hi: vec3<f32>,
) -> f32 {
    if (v_base <= 1u) {
        return 1.0;
    }
    let node_v_base = v_base + n_clusters * 2u;
    var v_lo = 0.0;
    var v_hi = 0.0;
    var c_idx = 0u;
    for (var step = 0u; step < n_clusters; step = step + 1u) {
        if (c_idx >= n_clusters) {
            break;
        }
        let cl = clusters[c_idx];
        let is_leaf = (cl.escape_leaf.w & 1u) != 0u;
        if (node_is_far_rfar(cl.center_rfar, brick_lo, brick_hi)) {
            let d_min = max(aabb_min_dist_wgsl(cl.center_rfar.xyz, brick_lo, brick_hi), 1e-6);
            let d_max = max(aabb_max_dist_wgsl(cl.center_rfar.xyz, brick_lo, brick_hi), d_min);
            let q0 = cluster_moments[cl.moment_leaves.x];
            let cb_off = v_base + c_idx * 2u;
            let rem = cluster_moments[cb_off] / (d_min * d_min) + cluster_moments[cb_off + 1u];
            v_lo = v_lo + select(q0 / d_min - rem, q0 / d_max - rem, q0 >= 0.0);
            v_hi = v_hi + select(q0 / d_max + rem, q0 / d_min + rem, q0 >= 0.0);
            c_idx = max(cl.escape_leaf.x, c_idx + 1u);
        } else if (is_leaf) {
            let lc = min(cl.escape_leaf.z, 4u);
            for (var li = 0u; li < lc; li = li + 1u) {
                var nid = cl.escape_leaf.y;
                if (li == 1u) {
                    nid = cl.moment_leaves.y;
                } else if (li == 2u) {
                    nid = cl.moment_leaves.z;
                } else if (li == 3u) {
                    nid = cl.moment_leaves.w;
                }
                let nb_off = node_v_base + nid * 8u;
                let r_min_v = cluster_moments[nb_off];
                if (r_min_v >= 0.0) {
                    let nd = nodes[nid];
                    let d_min_raw = aabb_min_dist_wgsl(nd.center_rfar.xyz, brick_lo, brick_hi);
                    let d_max = max(
                        aabb_max_dist_wgsl(nd.center_rfar.xyz, brick_lo, brick_hi),
                        max(d_min_raw, 1e-6),
                    );
                    var near_lo = -cluster_moments[nb_off + 2u];
                    var near_hi = cluster_moments[nb_off + 3u];
                    let z = nd.nuc_charge;
                    if (z > 0.0) {
                        if (d_min_raw > 1e-6) {
                            near_lo = near_lo + z / d_max;
                            near_hi = near_hi + z / d_min_raw;
                        } else {
                            near_hi = 1e30;
                        }
                    } else if (z < 0.0) {
                        if (d_min_raw > 1e-6) {
                            near_lo = near_lo + z / d_min_raw;
                            near_hi = near_hi + z / d_max;
                        } else {
                            near_lo = -1e30;
                        }
                    }
                    if (r_min_v < FAR_FINITE_LIMIT && d_min_raw >= r_min_v) {
                        let d_min_pos = max(d_min_raw, 1e-6);
                        let r_eff = max(d_min_raw - cluster_moments[nb_off + 4u], 1e-6);
                        let r_eff2 = r_eff * r_eff;
                        let r_eff4 = r_eff2 * r_eff2;
                        let r_eff8 = r_eff4 * r_eff4;
                        let pen_err =
                            cluster_moments[nb_off + 6u] * exp(-cluster_moments[nb_off + 5u] * r_eff2);
                        let mp_err = cluster_moments[nb_off + 7u] / r_eff8;
                        let rem = cluster_moments[nb_off + 1u] / (d_min_pos * d_min_pos)
                            + pen_err
                            + mp_err;
                        let q0 = moments[nd.moment_offset];
                        let mp_lo = select(q0 / d_min_pos - rem, q0 / d_max - rem, q0 >= 0.0);
                        let mp_hi = select(q0 / d_max + rem, q0 / d_min_pos + rem, q0 >= 0.0);
                        v_lo = v_lo + max(mp_lo, near_lo);
                        v_hi = v_hi + min(mp_hi, near_hi);
                    } else {
                        v_lo = v_lo + near_lo;
                        v_hi = v_hi + near_hi;
                    }
                }
            }
            c_idx = c_idx + 1u;
        } else {
            c_idx = c_idx + 1u;
        }
    }
    let v_lb = max(max(v_lo, -v_hi), 0.0);
    return 1.0 + 5.0 * v_lb;
}

fn cluster_is_m2l_wgsl(
    c_idx: u32,
    brick_center: vec3<f32>,
    brick_radius: f32,
    budget_scale: f32,
) -> bool {
    let cl = clusters[c_idx];
    let cl_ord = (cl.escape_leaf.w >> 8u) & 0xFFu;
    if (cl_ord > 6u) {
        return false;
    }
    let rho_up = cl.m2l_a.x;
    if (rho_up >= FAR_FINITE_LIMIT) {
        return false;
    }
    let dist_bc = length(cl.center_rfar.xyz - brick_center);
    if (dist_bc < 3.0 * (brick_radius + rho_up) || dist_bc <= brick_radius + 1e-6) {
        return false;
    }
    if (brick_radius <= 0.0) {
        return true;
    }
    let ratio = brick_radius / dist_bc;
    let r2 = ratio * ratio;
    let r4 = r2 * r2;
    let ratio7 = r4 * r2 * ratio;
    let inv_d = 1.0 / (dist_bc - brick_radius);
    var h = cl.m2l_b.w;
    h = h * inv_d + cl.m2l_b.z;
    h = h * inv_d + cl.m2l_b.y;
    h = h * inv_d + cl.m2l_b.x;
    h = h * inv_d + cl.m2l_a.w;
    h = h * inv_d + cl.m2l_a.z;
    h = (h * inv_d + cl.m2l_a.y) * inv_d;
    return (h * ratio7) <= budget_scale;
}

fn cluster_m2l_d1_wgsl(
    c_idx: u32,
    n_clusters: u32,
    brick_center: vec3<f32>,
    brick_radius: f32,
    budget_scale: f32,
) -> bool {
    if (cluster_is_m2l_wgsl(c_idx, brick_center, brick_radius, budget_scale)) {
        return true;
    }
    let cl = clusters[c_idx];
    if ((cl.escape_leaf.w & 1u) != 0u) {
        return false;
    }
    let left_idx = c_idx + 1u;
    if (left_idx >= n_clusters) {
        return false;
    }
    let right_idx = clusters[left_idx].escape_leaf.x;
    if (right_idx >= cl.escape_leaf.x || right_idx >= n_clusters || right_idx <= left_idx) {
        return false;
    }
    return cluster_is_m2l_wgsl(left_idx, brick_center, brick_radius, budget_scale)
        && cluster_is_m2l_wgsl(right_idx, brick_center, brick_radius, budget_scale);
}

fn cluster_children_all_m2l_d2_wgsl(
    c_idx: u32,
    n_clusters: u32,
    brick_center: vec3<f32>,
    brick_radius: f32,
    budget_scale: f32,
) -> bool {
    let cl = clusters[c_idx];
    if ((cl.escape_leaf.w & 1u) != 0u) {
        return false;
    }
    let left_idx = c_idx + 1u;
    if (left_idx >= n_clusters) {
        return false;
    }
    let right_idx = clusters[left_idx].escape_leaf.x;
    if (right_idx >= cl.escape_leaf.x || right_idx >= n_clusters || right_idx <= left_idx) {
        return false;
    }
    return cluster_m2l_d1_wgsl(left_idx, n_clusters, brick_center, brick_radius, budget_scale)
        && cluster_m2l_d1_wgsl(right_idx, n_clusters, brick_center, brick_radius, budget_scale);
}

fn eval_multipole_acc(
    acc_in: vec4<u32>,
    c: vec3<f32>,
    brick_lo: vec3<f32>,
    brick_hi: vec3<f32>,
    lid: u32,
    is_active: bool,
) -> vec4<u32> {
    let n_clusters = u_esp.counts.y;
    let n_nodes = u_esp.flags.y;
    var acc = acc_in;

    if (n_clusters > 0u) {
        let brick_center = 0.5 * (brick_lo + brick_hi);
        wg_rad[lid] = select(0.0, length(c - brick_center) + 2e-5, is_active);
        for (var li_init = lid; li_init < 84u; li_init = li_init + 64u) {
            wg_local[li_init] = 0.0;
        }
        workgroupBarrier();
        if (lid < 32u) {
            wg_rad[lid] = max(wg_rad[lid], wg_rad[lid + 32u]);
        }
        workgroupBarrier();
        if (lid < 16u) {
            wg_rad[lid] = max(wg_rad[lid], wg_rad[lid + 16u]);
        }
        workgroupBarrier();
        if (lid < 8u) {
            wg_rad[lid] = max(wg_rad[lid], wg_rad[lid + 8u]);
        }
        workgroupBarrier();
        if (lid < 4u) {
            wg_rad[lid] = max(wg_rad[lid], wg_rad[lid + 4u]);
        }
        workgroupBarrier();
        if (lid < 2u) {
            wg_rad[lid] = max(wg_rad[lid], wg_rad[lid + 2u]);
        }
        workgroupBarrier();
        let m2l_v_off = u_esp.counts.w;
        let enable_m2l = m2l_v_off != 0u;
        if (lid == 0u) {
            wg_brick_rad = max(wg_rad[0], wg_rad[1]);
            wg_budget_scale = select(
                1.0,
                compute_brick_budget_scale_wgsl(n_clusters, m2l_v_off, brick_lo, brick_hi),
                enable_m2l,
            );
        }
        let brick_radius = workgroupUniformLoad(&wg_brick_rad);
        let budget_scale = workgroupUniformLoad(&wg_budget_scale);
        var any_m2l = false;

        var cur = 0u;
        for (var round = 0u; round < n_clusters; round = round + 1u) {
            if (cur >= n_clusters) {
                break;
            }
            if (lid == 0u) {
                var cnt = 0u;
                var m2l_cnt = 0u;
                var c_idx = cur;
                for (var step = 0u; step < n_clusters; step = step + 1u) {
                    if (c_idx >= n_clusters || cnt + 4u > NEAR_CAP || m2l_cnt >= M2L_CAP) {
                        break;
                    }
                    let cl = clusters[c_idx];
                    let flags = cl.escape_leaf.w;
                    let is_leaf = (flags & 1u) != 0u;
                    let cl_ord = (flags >> 8u) & 0xFFu;
                    if (node_is_far_rfar(cl.center_rfar, brick_lo, brick_hi)) {
                        var descend_m2l = false;
                        if (cl_ord <= 6u) {
                            let use_m2l = enable_m2l
                                && cluster_is_m2l_wgsl(
                                    c_idx,
                                    brick_center,
                                    brick_radius,
                                    budget_scale,
                                );
                            if (!use_m2l && enable_m2l && !is_leaf) {
                                descend_m2l = cluster_children_all_m2l_d2_wgsl(
                                    c_idx,
                                    n_clusters,
                                    brick_center,
                                    brick_radius,
                                    budget_scale,
                                );
                            }
                            if (use_m2l) {
                                wg_m2l[m2l_cnt] = c_idx;
                                m2l_cnt = m2l_cnt + 1u;
                            } else if (!descend_m2l) {
                                wg_near[cnt] = (c_idx << 2u) | 2u;
                                cnt = cnt + 1u;
                            }
                        }
                        if (descend_m2l) {
                            c_idx = c_idx + 1u;
                        } else {
                            c_idx = max(cl.escape_leaf.x, c_idx + 1u);
                        }
                    } else if (is_leaf) {
                        let lc = min(cl.escape_leaf.z, 4u);
                        for (var li = 0u; li < lc; li = li + 1u) {
                            var nid = cl.escape_leaf.y;
                            if (li == 1u) {
                                nid = cl.moment_leaves.y;
                            } else if (li == 2u) {
                                nid = cl.moment_leaves.z;
                            } else if (li == 3u) {
                                nid = cl.moment_leaves.w;
                            }
                            let nd = nodes[nid];
                            if (node_is_far_rfar(nd.center_rfar, brick_lo, brick_hi)) {
                                if (nd.max_ord <= 6u) {
                                    wg_near[cnt] = (nid << 2u) | 1u;
                                    cnt = cnt + 1u;
                                }
                            } else if (nd.nuc_charge != 0.0) {
                                wg_near[cnt] = nid << 2u;
                                cnt = cnt + 1u;
                            }
                        }
                        c_idx = c_idx + 1u;
                    } else {
                        c_idx = c_idx + 1u;
                    }
                }
                wg_mp_ctrl4 = vec4<u32>(cnt, m2l_cnt, c_idx, 0u);
            }
            let ctrl = workgroupUniformLoad(&wg_mp_ctrl4);
            let cnt = ctrl.x;
            let m2l_cnt = ctrl.y;
            cur = ctrl.z;
            if (m2l_cnt > 0u) {
                any_m2l = true;
            }

            for (var mi = 0u; mi < m2l_cnt; mi = mi + 1u) {
                if (lid == 0u) {
                    let m_cl = clusters[wg_m2l[mi]];
                    let d0 = m_cl.center_rfar.xyz - brick_center;
                    let r0 = max(length(d0), 1e-6);
                    let inv_r0 = 1.0 / r0;
                    wg_m2l_hdr = vec4<f32>(d0 * inv_r0, inv_r0);
                    wg_m2l_meta = vec2<u32>(
                        (m_cl.escape_leaf.w >> 8u) & 0xFFu,
                        m_cl.moment_leaves.x,
                    );
                }
                let hdr = workgroupUniformLoad(&wg_m2l_hdr);
                let m2l_inf = workgroupUniformLoad(&wg_m2l_meta);
                let cl_ord = min(m2l_inf.x, 6u);
                let max_n = cl_ord + 6u;
                let u_vec = hdr.xyz;
                let inv_r0 = hdr.w;

                if (lid == 0u) {
                    wg_t0[0] = mp_seed12(max_n);
                }
                workgroupBarrier();

                for (var step_lv = 0u; step_lv < max_n; step_lv = step_lv + 1u) {
                    let n_lv = max_n - 1u - step_lv;
                    let ord_lim = step_lv + 1u;
                    let level_len = ((ord_lim + 1u) * (ord_lim + 2u) * (ord_lim + 3u)) / 6u;
                    let from_t0 = (step_lv & 1u) == 0u;
                    if (lid == 0u) {
                        var s0 = mp_seed12(n_lv);
                        if (n_lv == 0u) {
                            s0 = s0 * inv_r0;
                        }
                        if (from_t0) {
                            wg_t1[0] = s0;
                        } else {
                            wg_t0[0] = s0;
                        }
                    }
                    for (var tidx = 1u + lid; tidx < level_len; tidx = tidx + 64u) {
                        let tuvx = decode_hermite_tuv(tidx);
                        let ti = tuvx.x;
                        let ui = tuvx.y;
                        let vi = tuvx.z;
                        let t_ord_i = tuvx.w;
                        var val = 0.0;
                        if (ti > 0u) {
                            let i1 = hermite_idx(ti - 1u, ui, vi);
                            val = u_vec.x * select(wg_t1[i1], wg_t0[i1], from_t0);
                            if (ti > 1u) {
                                let i2 = hermite_idx(ti - 2u, ui, vi);
                                val = val + f32(ti - 1u) * select(wg_t1[i2], wg_t0[i2], from_t0);
                            }
                        } else if (ui > 0u) {
                            let i1 = hermite_idx(0u, ui - 1u, vi);
                            val = u_vec.y * select(wg_t1[i1], wg_t0[i1], from_t0);
                            if (ui > 1u) {
                                let i2 = hermite_idx(0u, ui - 2u, vi);
                                val = val + f32(ui - 1u) * select(wg_t1[i2], wg_t0[i2], from_t0);
                            }
                        } else {
                            let i1 = hermite_idx(0u, 0u, vi - 1u);
                            val = u_vec.z * select(wg_t1[i1], wg_t0[i1], from_t0);
                            if (vi > 1u) {
                                let i2 = hermite_idx(0u, 0u, vi - 2u);
                                val = val + f32(vi - 1u) * select(wg_t1[i2], wg_t0[i2], from_t0);
                            }
                        }
                        if (n_lv == 0u) {
                            var scale = inv_r0;
                            for (var p = 0u; p < t_ord_i; p = p + 1u) {
                                scale = scale * inv_r0;
                            }
                            val = val * scale;
                        }
                        if (from_t0) {
                            wg_t1[tidx] = val;
                        } else {
                            wg_t0[tidx] = val;
                        }
                    }
                    workgroupBarrier();
                }

                let final_in_t0 = (max_n & 1u) == 0u;
                let mom_off = m2l_inf.y;
                for (var li_acc = lid; li_acc < 84u; li_acc = li_acc + 64u) {
                    let abc = decode_hermite_tuv(li_acc);
                    let a_i = abc.x;
                    let b_i = abc.y;
                    let c_i = abc.z;
                    let sgn = select(1.0, -1.0, (abc.w & 1u) != 0u);
                    let pref = sgn * inv_fact6(a_i) * inv_fact6(b_i) * inv_fact6(c_i);
                    var sum_l = 0.0;
                    for (var mo = 0u; mo <= cl_ord; mo = mo + 1u) {
                        for (var mt_r = 0u; mt_r <= mo; mt_r = mt_r + 1u) {
                            let mt = mo - mt_r;
                            let mrem = mo - mt;
                            for (var mu_r = 0u; mu_r <= mrem; mu_r = mu_r + 1u) {
                                let mu = mrem - mu_r;
                                let mv = mrem - mu;
                                let m_val = cluster_moments[mom_off + hermite_idx(mt, mu, mv)];
                                if (m_val != 0.0) {
                                    let d_idx = hermite_idx(mt + a_i, mu + b_i, mv + c_i);
                                    let dv = select(wg_t1[d_idx], wg_t0[d_idx], final_in_t0);
                                    sum_l = sum_l + m_val * dv;
                                }
                            }
                        }
                    }
                    wg_local[li_acc] = wg_local[li_acc] + pref * sum_l;
                }
                workgroupBarrier();
            }

            if (is_active) {
                for (var k = 0u; k < cnt; k = k + 1u) {
                    let item = wg_near[k];
                    let tag = item & 3u;
                    let id = item >> 2u;
                    if (tag == 2u) {
                        let cl = clusters[id];
                        let cl_ord = (cl.escape_leaf.w >> 8u) & 0xFFu;
                        eval_cluster_multipole(cl.center_rfar.xyz, cl_ord, cl.moment_leaves.x, c, &acc);
                    } else {
                        let nd = nodes[id];
                        if (tag == 1u) {
                            eval_multipole_node(nd.center_rfar.xyz, nd.max_ord, nd.moment_offset, c, &acc);
                        } else {
                            let dc = c - nd.center_rfar.xyz;
                            let r = sqrt(dot(dc, dc));
                            if (r > 1e-6) {
                                acc = fx_add_f32(acc, nd.nuc_charge / r);
                            }
                        }
                    }
                }
            }
            workgroupBarrier();
        }
        if (any_m2l && is_active) {
            acc = fx_add_f32(acc, eval_l2p(c, brick_center));
        }
        return acc;
    }

    for (var win_start = 0u; win_start < n_nodes; win_start = win_start + NEAR_CAP) {
        if (lid == 0u) {
            atomicStore(&wg_near_count, 0u);
        }
        workgroupBarrier();
        let win_end = min(win_start + NEAR_CAP, n_nodes);
        for (var ni = win_start + lid; ni < win_end; ni = ni + 64u) {
            let nd = nodes[ni];
            if (node_is_far_rfar(nd.center_rfar, brick_lo, brick_hi)) {
                if (nd.max_ord <= 6u) {
                    let slot = atomicAdd(&wg_near_count, 1u);
                    wg_near[slot] = (ni << 1u) | 1u;
                }
            } else if (nd.nuc_charge != 0.0) {
                let slot = atomicAdd(&wg_near_count, 1u);
                wg_near[slot] = ni << 1u;
            }
        }
        workgroupBarrier();
        let cnt = load_near_count_leaf_wg(lid);
        if (is_active) {
            for (var k = 0u; k < cnt; k = k + 1u) {
                let tagged = wg_near[k];
                let ni = tagged >> 1u;
                let nd = nodes[ni];
                if ((tagged & 1u) != 0u) {
                    eval_multipole_node(nd.center_rfar.xyz, nd.max_ord, nd.moment_offset, c, &acc);
                } else {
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
    return acc;
}

// --- BEGIN ESP_MP_POINTS_EP ---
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
    var brick_lo = vec3<f32>(0.0);
    var brick_hi = vec3<f32>(0.0);
    compute_canonical_point_brick_wg(lid, is_active, c, &brick_lo, &brick_hi);
    var acc = fx_zero();
    if (is_active) {
        acc = esp_load_acc(idx);
    }
    acc = eval_multipole_acc(acc, c, brick_lo, brick_hi, lid, is_active);
    if (is_active) {
        esp_finish_acc(idx, acc);
    }
}
// --- END ESP_MP_POINTS_EP ---

// --- BEGIN ESP_MP_GRID_EP ---
@compute @workgroup_size(4, 4, WG_GRID_Z)
fn cs_esp_multipole_grid(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let slab_nx = u_esp.dims.x;
    let ny = u_esp.dims.y;
    let nz = u_esp.dims.z;
    let is_active = gid.x < slab_nx && gid.y < ny && gid.z < nz;
    var brick_lo = vec3<f32>(0.0);
    var brick_hi = vec3<f32>(0.0);
    compute_canonical_grid_brick(gid, &brick_lo, &brick_hi);
    let c = u_esp.origin_slab.xyz
        + (u_esp.origin_slab.w + f32(gid.x)) * u_esp.ax0.xyz
        + f32(gid.y) * u_esp.ax1.xyz
        + f32(gid.z) * u_esp.ax2.xyz;
    let idx = (gid.x * ny + gid.y) * nz + gid.z;
    var acc = fx_zero();
    if (is_active) {
        acc = esp_load_acc(idx);
    }
    acc = eval_multipole_acc(acc, c, brick_lo, brick_hi, lid, is_active);
    if (is_active) {
        esp_finish_acc(idx, acc);
    }
}
// --- END ESP_MP_GRID_EP ---
// --- END ESP_MULTIPOLE_SECTION ---

// --- BEGIN ESP_TIER0_SECTION ---
// --- BEGIN ESP_T0_POINTS_EP ---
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
    var brick_lo = vec3<f32>(0.0);
    var brick_hi = vec3<f32>(0.0);
    compute_canonical_point_brick_wg(lid, is_active, c, &brick_lo, &brick_hi);
    var acc = fx_zero();
    if (is_active) {
        acc = esp_load_acc(idx);
    }
    acc = eval_tier_dense_acc(acc, c, brick_lo, brick_hi, lid, is_active);
    if (is_active) {
        esp_finish_acc(idx, acc);
    }
}
// --- END ESP_T0_POINTS_EP ---

// --- BEGIN ESP_T0_GRID_EP ---
@compute @workgroup_size(4, 4, WG_GRID_Z)
fn cs_esp_tier0_grid(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let slab_nx = u_esp.dims.x;
    let ny = u_esp.dims.y;
    let nz = u_esp.dims.z;
    let is_active = gid.x < slab_nx && gid.y < ny && gid.z < nz;
    var brick_lo = vec3<f32>(0.0);
    var brick_hi = vec3<f32>(0.0);
    compute_canonical_grid_brick(gid, &brick_lo, &brick_hi);
    let c = u_esp.origin_slab.xyz
        + (u_esp.origin_slab.w + f32(gid.x)) * u_esp.ax0.xyz
        + f32(gid.y) * u_esp.ax1.xyz
        + f32(gid.z) * u_esp.ax2.xyz;
    let idx = (gid.x * ny + gid.y) * nz + gid.z;
    var acc = fx_zero();
    if (is_active) {
        acc = esp_load_acc(idx);
    }
    acc = eval_tier_dense_acc(acc, c, brick_lo, brick_hi, lid, is_active);
    if (is_active) {
        esp_finish_acc(idx, acc);
    }
}
// --- END ESP_T0_GRID_EP ---
// --- END ESP_TIER0_SECTION ---

// --- BEGIN ESP_TIER_HIGH_SECTION ---
// --- BEGIN ESP_TH_POINTS_EP ---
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
    var brick_lo = vec3<f32>(0.0);
    var brick_hi = vec3<f32>(0.0);
    compute_canonical_point_brick_wg(lid, is_active, c, &brick_lo, &brick_hi);
    var acc = fx_zero();
    if (is_active) {
        acc = esp_load_acc(idx);
    }
    acc = eval_tier_dense_acc(acc, c, brick_lo, brick_hi, lid, is_active);
    if (is_active) {
        esp_finish_acc(idx, acc);
    }
}
// --- END ESP_TH_POINTS_EP ---

// --- BEGIN ESP_TH_GRID_EP ---
@compute @workgroup_size(4, 4, WG_GRID_Z)
fn cs_esp_tier_grid(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let slab_nx = u_esp.dims.x;
    let ny = u_esp.dims.y;
    let nz = u_esp.dims.z;
    let is_active = gid.x < slab_nx && gid.y < ny && gid.z < nz;
    var brick_lo = vec3<f32>(0.0);
    var brick_hi = vec3<f32>(0.0);
    compute_canonical_grid_brick(gid, &brick_lo, &brick_hi);
    let c = u_esp.origin_slab.xyz
        + (u_esp.origin_slab.w + f32(gid.x)) * u_esp.ax0.xyz
        + f32(gid.y) * u_esp.ax1.xyz
        + f32(gid.z) * u_esp.ax2.xyz;
    let idx = (gid.x * ny + gid.y) * nz + gid.z;
    var acc = fx_zero();
    if (is_active) {
        acc = esp_load_acc(idx);
    }
    acc = eval_tier_dense_acc(acc, c, brick_lo, brick_hi, lid, is_active);
    if (is_active) {
        esp_finish_acc(idx, acc);
    }
}
// --- END ESP_TH_GRID_EP ---
// --- END ESP_TIER_HIGH_SECTION ---
