// GPU compute Monte Carlo path tracer (`@compute @workgroup_size(8, 8, 1)`):
// Shares exact SAH BVH (`BvhNode`, `PrimRef`), primitives (`RtSphere`, `RtCylinder`, `RtTriangle`),
// Live-mode Headlight atom/bond/surface parity when `!uses_pbr()`, 19 noise-free PBR materials
// (incl. procedural Wood/Marble/Brushed, glass refraction, and metallic inter-atom reflections),
// 16 volumetric surface `RtSurfaceMat` slots (`FrontLayer` / `AllLayers`), soft area shadows, DOF, and exact background resolve.

struct MaterialGpu {
    p0: vec4<f32>, // [metallic, roughness, clearcoat, sheen]
    p1: vec4<f32>, // [transmission, ior, anisotropy, iridescence]
    p2: vec4<f32>, // [wrap_diffuse, pattern_scale, pattern_kind, cel_bands]
    p3: vec4<f32>, // [tint_r, tint_g, tint_b, use_tint]
    p4: vec4<f32>, // [unlit, 0, 0, 0]
};

struct RtSurfaceMat {
    light_a: vec4<f32>, // [opacity, ambient, diffuse, specular]
    light_b: vec4<f32>, // [shininess, rim_strength, cel_bands, all_layers]
};

struct PathTraceUniform {
    cam_right: vec4<f32>,      // xyz=right, w=k_ortho
    cam_up: vec4<f32>,         // xyz=up, w=pan_x
    cam_fwd: vec4<f32>,        // xyz=fwd, w=pan_y
    dims_tile: vec4<u32>,      // [full_w, full_h, tile_x, tile_y]
    tile_samp: vec4<u32>,      // [tile_w, tile_h, sample_start, sample_count]
    flags_bounces: vec4<u32>,  // [max_bounces, is_persp, transparent_bg, mode_flags]
    dof_exp: vec4<f32>,        // [cam_dist, dof_aperture, dof_focus_dist, exposure]
    bg0: vec4<f32>,            // [r, g, b, shadow_softness]
    bg1: vec4<f32>,            // [r, g, b, num_prims]
    light_dir: array<vec4<f32>, 4>,
    light_col: array<vec4<f32>, 4>,
    ambient_sky: vec4<f32>,
    ambient_ground: vec4<f32>,
    mats: array<MaterialGpu, 20>,
    surf_mats: array<RtSurfaceMat, 16>,
};

struct BvhNode {
    bmin: vec3<f32>,
    left_or_first: u32,
    bmax: vec3<f32>,
    count: u32,
};

struct PrimRef {
    kind: u32,
    index: u32,
};

struct RtSphere {
    pos: vec3<f32>,
    radius: f32,
    color: vec3<f32>,
    mat_id: u32,
};

struct RtCylinder {
    a: vec3<f32>,
    radius: f32,
    b: vec3<f32>,
    mat_id: u32,
    color_a: vec3<f32>,
    flags: u32,
    color_b: vec3<f32>,
    _pad: f32,
};

struct RtTriangle {
    v0_op: vec4<f32>,
    v1_mat: vec4<f32>,
    v2_pad: vec4<f32>,
    n0_r: vec4<f32>,
    n1_g: vec4<f32>,
    n2_b: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_pt: PathTraceUniform;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> prim_refs: array<PrimRef>;
@group(0) @binding(3) var<storage, read> spheres: array<RtSphere>;
@group(0) @binding(4) var<storage, read> cylinders: array<RtCylinder>;
@group(0) @binding(5) var<storage, read> triangles: array<RtTriangle>;
@group(0) @binding(6) var<storage, read_write> accum_buf: array<vec4<f32>>;

const PI: f32 = 3.14159265;
const TAU: f32 = 6.28318530;

struct Hit {
    hit: bool,
    t: f32,
    pos: vec3<f32>,
    normal: vec3<f32>,
    albedo: vec3<f32>,
    mat_id: u32,
    prim_kind: u32,
    prim_idx: u32,
};

fn pow3_clamped(x: f32) -> f32 {
    let c = clamp(x, 0.0, 1.0);
    return c * c * c;
}

fn pow5_clamped(x: f32) -> f32 {
    let c = clamp(x, 0.0, 1.0);
    let c2 = c * c;
    return c2 * c2 * c;
}

fn safe_pow(base: f32, exp: f32) -> f32 {
    let b = max(base, 0.0);
    return select(0.0, pow(max(b, 1e-6), exp), b > 1e-6);
}

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(fallback, v * inverseSqrt(max(l2, 1e-12)), l2 > 1e-12);
}

fn to_view_dir(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(u_pt.cam_right.xyz, v),
        dot(u_pt.cam_up.xyz, v),
        dot(u_pt.cam_fwd.xyz, v),
    );
}

fn unpack_rgb_u32(c: u32) -> vec3<f32> {
    return vec3<f32>(
        f32((c >> 16u) & 255u) / 255.0,
        f32((c >> 8u) & 255u) / 255.0,
        f32(c & 255u) / 255.0,
    );
}

fn pcg_next(state: ptr<function, u32>) -> f32 {
    let s = (*state) * 747796405u + 2891336453u;
    *state = s;
    let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    let res = (word >> 22u) ^ word;
    return f32(res) * (1.0 / 4294967296.0);
}

fn pcg_seed(x: u32, y: u32, sample_idx: u32) -> u32 {
    var h = x * 73856093u ^ y * 19349663u ^ (sample_idx * 83492791u + 0x9e3779b9u);
    h = (h ^ (h >> 16u)) * 0x45d9f3bu;
    return h ^ (h >> 16u);
}

fn srgb_to_linear_vec(c: vec3<f32>) -> vec3<f32> {
    let cc = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = cc / 12.92;
    let hi = pow(max((cc + vec3<f32>(0.055)) / 1.055, vec3<f32>(1e-6)), vec3<f32>(2.4));
    return select(hi, lo, cc <= vec3<f32>(0.04045));
}

fn sample_disk(rng: ptr<function, u32>) -> vec2<f32> {
    let r = sqrt(pcg_next(rng));
    let phi = pcg_next(rng) * TAU;
    return vec2<f32>(r * cos(phi), r * sin(phi));
}

fn sample_unit_sphere(rng: ptr<function, u32>) -> vec3<f32> {
    let z = 1.0 - 2.0 * pcg_next(rng);
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = pcg_next(rng) * TAU;
    return vec3<f32>(r * cos(phi), r * sin(phi), z);
}

fn make_onb_t(n: vec3<f32>) -> vec3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.92);
    return safe_normalize(cross(up, n), vec3<f32>(1.0, 0.0, 0.0));
}

fn sample_cosine_hemi(n: vec3<f32>, rng: ptr<function, u32>) -> vec3<f32> {
    let d = sample_disk(rng);
    let dz = sqrt(max(1.0 - dot(d, d), 0.0));
    let t = make_onb_t(n);
    let b = cross(n, t);
    return safe_normalize(t * d.x + b * d.y + n * dz, n);
}

fn hash3(p: vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let nx00 = mix(hash3(i + vec3<f32>(0.0, 0.0, 0.0)), hash3(i + vec3<f32>(1.0, 0.0, 0.0)), u.x);
    let nx10 = mix(hash3(i + vec3<f32>(0.0, 1.0, 0.0)), hash3(i + vec3<f32>(1.0, 1.0, 0.0)), u.x);
    let nx01 = mix(hash3(i + vec3<f32>(0.0, 0.0, 1.0)), hash3(i + vec3<f32>(1.0, 0.0, 1.0)), u.x);
    let nx11 = mix(hash3(i + vec3<f32>(0.0, 1.0, 1.0)), hash3(i + vec3<f32>(1.0, 1.0, 1.0)), u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

fn fbm3(p: vec3<f32>) -> f32 {
    var v = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i = 0; i < 3; i = i + 1) {
        v = v + amp * noise3(q);
        q = q * 2.03 + vec3<f32>(13.1, 7.7, 5.3);
        amp = amp * 0.5;
    }
    return v;
}

fn intersect_aabb(ro: vec3<f32>, inv_rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_max: f32) -> f32 {
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let mn = min(t0, t1);
    let mx = max(t0, t1);
    let tmin = max(max(mn.x, mn.y), max(mn.z, 0.0));
    let tmax = min(min(mx.x, mx.y), min(mx.z, t_max));
    return select(1e30, tmin, tmax >= tmin);
}

fn intersect_prim(pr: PrimRef, ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> Hit {
    var res: Hit;
    res.hit = false;
    res.t = t_max;
    res.pos = vec3<f32>(0.0);
    res.normal = vec3<f32>(0.0, 0.0, 1.0);
    res.albedo = vec3<f32>(1.0);
    res.mat_id = 0u;
    res.prim_kind = 0u;
    res.prim_idx = pr.index;

    if (pr.kind == 0u) {
        let s = spheres[pr.index];
        let oc = ro - s.pos;
        let b = dot(oc, rd);
        let c = dot(oc, oc) - s.radius * s.radius;
        let disc = b * b - c;
        if (disc < 0.0) {
            return res;
        }
        let sd = sqrt(disc);
        var t = -b - sd;
        if (t < t_min || t > t_max) {
            t = -b + sd;
            if (t < t_min || t > t_max) {
                return res;
            }
        }
        let pos = ro + rd * t;
        res.hit = true;
        res.t = t;
        res.pos = pos;
        res.normal = (pos - s.pos) / max(s.radius, 1e-5);
        res.albedo = s.color;
        res.mat_id = s.mat_id;
        res.prim_kind = 0u;
        return res;
    }

    if (pr.kind == 1u) {
        let cy = cylinders[pr.index];
        let ba = cy.b - cy.a;
        let baba = dot(ba, ba);
        if (baba < 1e-8) {
            return res;
        }
        let oa = ro - cy.a;
        let bard = dot(ba, rd);
        let baoa = dot(ba, oa);
        let rdoa = dot(rd, oa);
        let oaoa = dot(oa, oa);
        let rad = select(cy.radius, cy.radius * 0.65, (cy.flags & 1u) != 0u);
        let a_q = baba - bard * bard;
        let b_q = baba * rdoa - baoa * bard;
        let c_q = baba * oaoa - baoa * baoa - rad * rad * baba;
        let h = b_q * b_q - a_q * c_q;
        if (h < 0.0 || abs(a_q) < 1e-9) {
            return res;
        }
        let sh = sqrt(h);
        let t = (-b_q - sh) / a_q;
        let y = baoa + t * bard;
        if (y > 0.0 && y < baba && t >= t_min && t <= t_max) {
            let pos = ro + rd * t;
            let frac = y / baba;
            let axis_p = cy.a + ba * frac;
            res.hit = true;
            res.t = t;
            res.pos = pos;
            res.normal = safe_normalize(pos - axis_p, vec3<f32>(0.0, 0.0, 1.0));
            res.albedo = select(cy.color_b, cy.color_a, frac < 0.5);
            res.mat_id = cy.mat_id;
            res.prim_kind = 1u;
            return res;
        }
        if (abs(bard) > 1e-7) {
            let cap_y = select(baba, 0.0, y <= 0.0);
            let t_cap = (cap_y - baoa) / bard;
            if (t_cap >= t_min && t_cap <= t_max && abs(b_q + a_q * t_cap) < sh) {
                let pos = ro + rd * t_cap;
                let sgn = select(1.0, -1.0, y <= 0.0);
                res.hit = true;
                res.t = t_cap;
                res.pos = pos;
                res.normal = safe_normalize(ba, vec3<f32>(0.0, 0.0, 1.0)) * sgn;
                res.albedo = select(cy.color_b, cy.color_a, y <= 0.0);
                res.mat_id = cy.mat_id;
                res.prim_kind = 2u;
                return res;
            }
        }
        return res;
    }

    // Triangle (pr.kind == 2u)
    let tr = triangles[pr.index];
    let v0 = tr.v0_op.xyz;
    let v1 = tr.v1_mat.xyz;
    let v2 = tr.v2_pad.xyz;
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let hv = cross(rd, e2);
    let det = dot(e1, hv);
    if (abs(det) < 1e-7) {
        return res;
    }
    let inv_det = 1.0 / det;
    let sv = ro - v0;
    let u = inv_det * dot(sv, hv);
    if (u < 0.0 || u > 1.0) {
        return res;
    }
    let qv = cross(sv, e1);
    let v = inv_det * dot(rd, qv);
    if (v < 0.0 || u + v > 1.0) {
        return res;
    }
    let t = inv_det * dot(e2, qv);
    if (t < t_min || t > t_max) {
        return res;
    }
    let w = 1.0 - u - v;
    var n_raw = tr.n0_r.xyz * w + tr.n1_g.xyz * u + tr.n2_b.xyz * v;
    if (tr.v2_pad.w > 0.5) {
        n_raw = cross(e1, e2);
    }
    var n = safe_normalize(n_raw, vec3<f32>(0.0, 0.0, 1.0));
    if (dot(n, rd) > 0.0) {
        n = -n;
    }
    let c0 = unpack_rgb_u32(u32(tr.n0_r.w));
    let c1 = unpack_rgb_u32(u32(tr.n1_g.w));
    let c2 = unpack_rgb_u32(u32(tr.n2_b.w));
    res.hit = true;
    res.t = t;
    res.pos = ro + rd * t;
    res.normal = n;
    res.albedo = c0 * w + c1 * u + c2 * v;
    res.mat_id = u32(tr.v1_mat.w);
    res.prim_kind = 3u;
    return res;
}

fn trace_bvh(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max_in: f32, include_surfaces: bool) -> Hit {
    var best: Hit;
    best.hit = false;
    best.t = t_max_in;
    best.pos = vec3<f32>(0.0);
    best.normal = vec3<f32>(0.0, 0.0, 1.0);
    best.albedo = vec3<f32>(1.0);
    best.mat_id = 0u;
    best.prim_kind = 0u;
    best.prim_idx = 0u;

    if (u_pt.bg1.w < 0.5) {
        return best;
    }

    let inv_rd = vec3<f32>(
        select(1e8, 1.0 / rd.x, abs(rd.x) > 1e-8),
        select(1e8, 1.0 / rd.y, abs(rd.y) > 1e-8),
        select(1e8, 1.0 / rd.z, abs(rd.z) > 1e-8),
    );

    var stack: array<u32, 32>;
    var sp = 0u;
    stack[0] = 0u;
    sp = 1u;
    var t_max = t_max_in;

    while (sp > 0u) {
        sp = sp - 1u;
        let node = bvh_nodes[stack[sp]];
        if (intersect_aabb(ro, inv_rd, node.bmin, node.bmax, t_max) >= t_max) {
            continue;
        }
        if (node.count > 0u) {
            let first = node.left_or_first;
            for (var i = 0u; i < node.count; i = i + 1u) {
                let pr = prim_refs[first + i];
                if (!include_surfaces && pr.kind == 2u) {
                    continue;
                }
                let h = intersect_prim(pr, ro, rd, t_min, t_max);
                if (h.hit) {
                    t_max = h.t;
                    best = h;
                }
            }
        } else {
            let left = node.left_or_first;
            let right = left + 1u;
            let dl = intersect_aabb(ro, inv_rd, bvh_nodes[left].bmin, bvh_nodes[left].bmax, t_max);
            let dr = intersect_aabb(ro, inv_rd, bvh_nodes[right].bmin, bvh_nodes[right].bmax, t_max);
            if (dl < dr) {
                if (dr < t_max && sp < 32u) { stack[sp] = right; sp = sp + 1u; }
                if (dl < t_max && sp < 32u) { stack[sp] = left; sp = sp + 1u; }
            } else {
                if (dl < t_max && sp < 32u) { stack[sp] = left; sp = sp + 1u; }
                if (dr < t_max && sp < 32u) { stack[sp] = right; sp = sp + 1u; }
            }
        }
    }
    return best;
}

fn shadow_transmittance_atoms(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> f32 {
    if (u_pt.bg1.w < 0.5) {
        return 1.0;
    }
    let inv_rd = vec3<f32>(
        select(1e8, 1.0 / rd.x, abs(rd.x) > 1e-8),
        select(1e8, 1.0 / rd.y, abs(rd.y) > 1e-8),
        select(1e8, 1.0 / rd.z, abs(rd.z) > 1e-8),
    );
    var stack: array<u32, 32>;
    var sp = 1u;
    stack[0] = 0u;

    while (sp > 0u) {
        sp = sp - 1u;
        let node = bvh_nodes[stack[sp]];
        if (intersect_aabb(ro, inv_rd, node.bmin, node.bmax, t_max) >= t_max) {
            continue;
        }
        if (node.count > 0u) {
            let first = node.left_or_first;
            for (var i = 0u; i < node.count; i = i + 1u) {
                let pr = prim_refs[first + i];
                if (pr.kind == 2u) {
                    continue;
                }
                let h = intersect_prim(pr, ro, rd, t_min, t_max);
                if (h.hit) {
                    return 0.0;
                }
            }
        } else {
            let left = node.left_or_first;
            if (sp + 2u <= 32u) {
                stack[sp] = left;
                stack[sp + 1u] = left + 1u;
                sp = sp + 2u;
            }
        }
    }
    return 1.0;
}

fn eval_studio_env(dir: vec3<f32>, rough: f32) -> vec3<f32> {
    let sky = u_pt.ambient_sky.rgb;
    let gnd = u_pt.ambient_ground.rgb;
    let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    var env = mix(gnd * 0.55, sky * 0.95, t);
    let box_sharp = mix(28.0, 2.5, rough * rough);
    let sb1 = safe_pow(max(dot(dir, normalize(vec3<f32>(-0.45, 0.72, 0.52))), 0.0), box_sharp);
    let sb2 = safe_pow(max(dot(dir, normalize(vec3<f32>(0.68, 0.35, 0.64))), 0.0), box_sharp * 0.7);
    let horizon = exp(-abs(dir.y) * mix(9.0, 2.0, rough));
    env = env + vec3<f32>(1.0, 0.98, 0.95) * (sb1 * 1.45 + sb2 * 0.75) + sky * horizon * 0.28;
    return env * u_pt.ambient_ground.w;
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tile_w = u_pt.tile_samp.x;
    let tile_h = u_pt.tile_samp.y;
    if (gid.x >= tile_w || gid.y >= tile_h) {
        return;
    }

    let px = u_pt.dims_tile.z + gid.x;
    let py = u_pt.dims_tile.w + gid.y;
    let full_w = f32(u_pt.dims_tile.x);
    let full_h = f32(u_pt.dims_tile.y);
    let sample_start = u_pt.tile_samp.z;
    let sample_count = u_pt.tile_samp.w;
    let max_bounces = min(u_pt.flags_bounces.x, 6u);
    let is_persp = u_pt.flags_bounces.y != 0u;
    let mode_flags = u_pt.flags_bounces.w;
    let surface_use_rig = (mode_flags & 256u) != 0u;
    let use_pbr = (mode_flags & 512u) != 0u;
    let cam_fixed = (mode_flags & 1024u) != 0u;
    let cast_shadows = (mode_flags & 2048u) != 0u;
    let use_ao = (mode_flags & 4096u) != 0u;

    let cam_right = u_pt.cam_right.xyz;
    let cam_up = u_pt.cam_up.xyz;
    let cam_fwd = u_pt.cam_fwd.xyz;
    let k_ortho = max(u_pt.cam_right.w, 1e-5);
    let pan_x = u_pt.cam_up.w;
    let pan_y = u_pt.cam_fwd.w;
    let cam_dist = u_pt.dof_exp.x;
    let aperture = u_pt.dof_exp.y;
    let focus_dist = u_pt.dof_exp.z;
    let sun_ang = 0.02 + clamp(u_pt.bg0.w, 0.0, 1.0) * 0.22;

    var sum_pbr_hdr = vec3<f32>(0.0);
    var sum_pbr_w = 0.0;
    var sum_surf_srgb = vec3<f32>(0.0);
    var sum_bg_w = 0.0;

    for (var si = 0u; si < sample_count; si = si + 1u) {
        let s_idx = sample_start + si;
        var rng = pcg_seed(px, py, s_idx);
        let jx = pcg_next(&rng);
        let jy = pcg_next(&rng);
        let sx = f32(px) + jx;
        let sy = f32(py) + jy;

        let vx = (sx - (full_w * 0.5 + pan_x)) / k_ortho;
        let vy = ((full_h * 0.5 + pan_y) - sy) / k_ortho;

        var ro: vec3<f32>;
        var rd: vec3<f32>;
        if (!is_persp) {
            ro = cam_right * vx + cam_up * vy + cam_fwd * cam_dist;
            rd = -cam_fwd;
        } else {
            ro = cam_fwd * cam_dist;
            let aim = cam_right * vx + cam_up * vy;
            rd = safe_normalize(aim - ro, -cam_fwd);
        }
        if (aperture > 1e-4) {
            let dk = sample_disk(&rng);
            let f_dist = max(cam_dist + focus_dist, 0.5);
            let fp = ro + rd * f_dist;
            ro = ro + (cam_right * dk.x + cam_up * dk.y) * aperture;
            rd = safe_normalize(fp - ro, rd);
        }

        var rem_trans = 1.0;
        var surf_srgb = vec3<f32>(0.0);
        var pbr_hdr = vec3<f32>(0.0);
        var pbr_w = 0.0;
        var bg_w = 0.0;
        var seen_front_layer = false;
        var primary_atom_hit: Hit;
        primary_atom_hit.hit = false;
        var need_atom_trace = true;

        // 1. Deterministic primary-ray 3D surface compositing
        for (var surf_step = 0u; surf_step < 16u; surf_step = surf_step + 1u) {
            let hs = trace_bvh(ro, rd, 0.0015, 1e5, true);
            if (!hs.hit) {
                bg_w = rem_trans;
                need_atom_trace = false;
                break;
            }
            if (hs.mat_id < 100u) {
                primary_atom_hit = hs;
                break;
            }

            let code = hs.mat_id - 100u;
            let mat_slot = min(code & 15u, 15u);
            let sm = u_pt.surf_mats[mat_slot];
            let opacity = sm.light_a.x;
            let all_layers = sm.light_b.w > 0.5;
            let is_translucent = opacity < 0.995;

            if (is_translucent && !all_layers) {
                if (seen_front_layer) {
                    ro = hs.pos + rd * 0.003;
                    continue;
                }
                seen_front_layer = true;
            }

            var n_v = safe_normalize(to_view_dir(hs.normal), vec3<f32>(0.0, 0.0, 1.0));
            if (n_v.z < 0.0) {
                n_v = -n_v;
            }
            let fresnel = pow3_clamped(1.0 - n_v.z);

            let ambient = sm.light_a.y;
            let diffuse = sm.light_a.z;
            let specular = sm.light_a.w;
            let shininess = max(sm.light_b.x, 1.0);
            let rim_strength = sm.light_b.y;
            let cel_bands = sm.light_b.z;
            let alpha_hit = select(
                1.0,
                clamp(opacity + rim_strength * (1.0 - opacity) * fresnel, 0.0, 1.0),
                is_translucent,
            );
            let w_hit = rem_trans * alpha_hit;

            if (!surface_use_rig) {
                let l1 = vec3<f32>(-0.3713907, 0.4332891, 0.8211252);
                let h1 = vec3<f32>(-0.1946814, 0.2271283, 0.9542039);
                let ndotl1 = max(dot(n_v, l1), 0.0);
                var diff = 0.72 * ndotl1 + 0.28 * n_v.z;
                if (cel_bands > 0.5) {
                    diff = clamp((floor(diff * cel_bands) + 0.5) / cel_bands, 0.18, 1.0);
                }
                let ndoth = clamp(dot(n_v, h1), 0.0, 1.0);
                var spec = 0.0;
                if (specular > 0.001 && ndoth > 0.01) {
                    spec = specular * safe_pow(ndoth, shininess);
                }
                let lit = ambient + diffuse * diff;
                let rim_glow = rim_strength * 0.28 * fresnel;
                let sc = clamp(hs.albedo * lit + vec3<f32>(spec + rim_glow), vec3<f32>(0.0), vec3<f32>(1.0));
                surf_srgb = surf_srgb + sc * w_hit;
            } else {
                let albedo_lin = srgb_to_linear_vec(hs.albedo);
                let v_dir = -rd;
                let shadow_o = hs.pos + hs.normal * 0.004;
                var lo = vec3<f32>(0.0);
                for (var li = 0; li < 4; li = li + 1) {
                    let l_int = u_pt.light_col[li].w;
                    if (l_int <= 0.001) {
                        continue;
                    }
                    let l_base = safe_normalize(u_pt.light_dir[li].xyz, vec3<f32>(0.0, 0.0, 1.0));
                    var ndotl = max(dot(hs.normal, l_base), 0.0);
                    if (cel_bands > 0.5) {
                        ndotl = clamp((floor(ndotl * cel_bands) + 0.5) / cel_bands, 0.15, 1.0);
                    }
                    if (ndotl <= 0.0001) {
                        continue;
                    }
                    var vis = 1.0;
                    if (cast_shadows) {
                        let dk = sample_disk(&rng);
                        let lt = make_onb_t(l_base);
                        let lb = cross(l_base, lt);
                        let l_jit = safe_normalize(l_base + (lt * dk.x + lb * dk.y) * sun_ang, l_base);
                        vis = shadow_transmittance_atoms(shadow_o, l_jit, 0.002, 1e4);
                    }
                    if (vis <= 0.001) {
                        continue;
                    }
                    var spec_term = 0.0;
                    if (specular > 0.001) {
                        let h_vec = safe_normalize(l_base + v_dir, hs.normal);
                        let ndoth = clamp(dot(hs.normal, h_vec), 0.0, 1.0);
                        if (ndoth > 0.01) {
                            spec_term = specular * 0.45 * safe_pow(ndoth, shininess);
                        }
                    }
                    let l_col = u_pt.light_col[li].rgb * l_int;
                    lo = lo + (albedo_lin * (diffuse * 0.48) + vec3<f32>(spec_term)) * l_col * ndotl * vis;
                }
                let hemi_t = clamp(n_v.y * 0.5 + 0.5, 0.0, 1.0);
                let hemi = mix(u_pt.ambient_ground.rgb, u_pt.ambient_sky.rgb, hemi_t) * u_pt.ambient_sky.w;
                let rim_glow = u_pt.ambient_sky.rgb * (rim_strength * 0.28 * fresnel * (0.4 + 0.6 * u_pt.ambient_ground.w));
                let shdr = lo + albedo_lin * hemi * (0.45 + ambient * 1.1) + rim_glow;
                pbr_hdr = pbr_hdr + shdr * w_hit;
                pbr_w = pbr_w + w_hit;
            }

            rem_trans = rem_trans * (1.0 - alpha_hit);
            if (rem_trans < 0.004) {
                need_atom_trace = false;
                break;
            }
            ro = hs.pos + rd * 0.003;
        }

        // 2. Atom, bond, vibration arrow, and unit cell shading (volumetric surfaces excluded from shadow/bounce rays)
        if (need_atom_trace && rem_trans >= 0.004) {
            if (!use_pbr) {
                // Default Headlight + Plastic fast path: exact 1:1 visual parity with Live mode
                var ha: Hit;
                if (primary_atom_hit.hit) {
                    ha = primary_atom_hit;
                } else {
                    ha = trace_bvh(ro, rd, 0.0015, 1e5, false);
                }
                if (ha.hit) {
                    let n_v = safe_normalize(to_view_dir(ha.normal), vec3<f32>(0.0, 0.0, 1.0));
                    var factor = 1.0;
                    if (ha.prim_kind == 0u) {
                        let hx = n_v.x + 0.35;
                        let hy = -n_v.y + 0.35;
                        let light = hx * hx + hy * hy;
                        let gloss = max(1.0 - light * 6.0, 0.0);
                        factor = max(1.25 - 0.4 * light, 0.55) + 0.5 * gloss * gloss;
                    } else if (ha.prim_kind == 2u) {
                        factor = 0.9;
                    } else {
                        let cy = cylinders[ha.prim_idx];
                        let ba = cy.b - cy.a;
                        let ax = dot(cam_right, ba);
                        let ay = dot(cam_up, ba);
                        let len_xy = length(vec2<f32>(ax, ay));
                        var across = 0.0;
                        if (len_xy > 1e-5) {
                            across = clamp(abs((-ay / len_xy) * n_v.x + (ax / len_xy) * n_v.y), 0.0, 1.0);
                        } else {
                            across = clamp(length(n_v.xy), 0.0, 1.0);
                        }
                        factor = 1.15 - 0.55 * across * across;
                    }
                    surf_srgb = surf_srgb + clamp(ha.albedo * factor, vec3<f32>(0.0), vec3<f32>(1.0)) * rem_trans;
                } else {
                    bg_w = bg_w + rem_trans;
                }
            } else {
                var throughput = vec3<f32>(1.0);
                var rad = vec3<f32>(0.0);
                var hit_atom_primary = false;
                var prev_rough = 0.25;
                var bounce = 0u;

                while (bounce <= max_bounces) {
                    var h: Hit;
                    if (bounce == 0u && primary_atom_hit.hit) {
                        h = primary_atom_hit;
                        primary_atom_hit.hit = false;
                    } else {
                        h = trace_bvh(ro, rd, 0.0015, 1e5, false);
                    }
                    if (!h.hit) {
                        if (bounce == 0u && !hit_atom_primary) {
                            bg_w = bg_w + rem_trans;
                        } else {
                            let env_d = select(rd, safe_normalize(to_view_dir(rd), vec3<f32>(0.0, 0.0, 1.0)), cam_fixed);
                            rad = rad + throughput * eval_studio_env(env_d, prev_rough);
                        }
                        break;
                    }

                    if (bounce == 0u) {
                        hit_atom_primary = true;
                    }

                    let mat = u_pt.mats[min(h.mat_id, 19u)];
                    let metallic = mat.p0.x;
                    var rough = clamp(mat.p0.y, 0.04, 1.0);
                    let clearcoat = mat.p0.z;
                    let sheen = mat.p0.w;
                    let transmission = mat.p1.x;
                    let ior = max(mat.p1.y, 1.05);
                    let iridescence = mat.p1.w;
                    let wrap_diff = mat.p2.x;
                    let pat_scale = mat.p2.y;
                    let pat_kind = u32(mat.p2.z);
                    let cel_bands = mat.p2.w;
                    let use_tint = mat.p3.w > 0.5;
                    let unlit = mat.p4.x > 0.5;

                    var albedo = srgb_to_linear_vec(select(h.albedo, mat.p3.rgb, use_tint));
                    if (pat_kind == 1u) {
                        let streak = noise3(vec3<f32>(h.pos.x * pat_scale * 0.4, h.pos.y * pat_scale * 5.0, h.pos.z * pat_scale * 0.4));
                        rough = clamp(rough + (streak - 0.5) * 0.16, 0.06, 0.95);
                        albedo = albedo * (0.90 + 0.18 * streak);
                    } else if (pat_kind == 2u) {
                        let q = h.pos * pat_scale;
                        let grain = fbm3(q * vec3<f32>(1.0, 0.25, 1.0));
                        let ring_dist = length(q.xz) * 3.8 + grain * 2.4;
                        let ring = 0.5 + 0.5 * sin(ring_dist * TAU);
                        let dark_wood = albedo * vec3<f32>(0.42, 0.28, 0.18);
                        let light_wood = mix(albedo, vec3<f32>(0.76, 0.52, 0.28), 0.55);
                        albedo = mix(dark_wood, light_wood, safe_pow(ring, 0.7));
                        rough = clamp(rough + (1.0 - ring) * 0.15, 0.15, 0.95);
                    } else if (pat_kind == 3u) {
                        let q = h.pos * pat_scale;
                        let turb = fbm3(q * 2.2);
                        let vein = abs(sin((q.x + q.y * 0.7 + turb * 2.8) * PI));
                        let mask = pow5_clamped(1.0 - vein);
                        albedo = mix(mix(albedo, vec3<f32>(0.92, 0.91, 0.89), 0.45), albedo * 0.22, mask);
                    }
                    prev_rough = rough;

                    let v_dir = -rd;
                    let front_face = dot(rd, h.normal) < 0.0;
                    let n = select(-h.normal, h.normal, front_face);
                    let ndotv = clamp(dot(n, v_dir), 0.001, 1.0);

                    if (unlit) {
                        rad = rad + throughput * albedo;
                        break;
                    }

                    let shadow_o = h.pos + n * 0.004;

                    if (transmission > 0.2) {
                        if (front_face) {
                            let a_g = max(rough * rough, 0.002);
                            let a2_g = a_g * a_g;
                            for (var li = 0; li < 4; li = li + 1) {
                                let l_int = u_pt.light_col[li].w;
                                if (l_int <= 0.001) {
                                    continue;
                                }
                                let l_base = safe_normalize(u_pt.light_dir[li].xyz, vec3<f32>(0.0, 0.0, 1.0));
                                let ndotl = max(dot(n, l_base), 0.0);
                                if (ndotl <= 0.0001) {
                                    continue;
                                }
                                let hv_g = safe_normalize(l_base + v_dir, n);
                                let ndoth_g = clamp(dot(n, hv_g), 0.0, 1.0);
                                let denom_g = ndoth_g * ndoth_g * (a2_g - 1.0) + 1.0;
                                let d_ggx_g = a2_g / max(PI * denom_g * denom_g, 1e-5);
                                let glint = min(d_ggx_g * 0.06, 4.0) * ndotl;
                                rad = rad + throughput * (u_pt.light_col[li].rgb * (l_int * glint));
                            }
                        }
                        let eta = select(ior, 1.0 / ior, front_face);
                        let f0g = ((1.0 - ior) / (1.0 + ior)) * ((1.0 - ior) / (1.0 + ior));
                        let fres = f0g + (1.0 - f0g) * pow5_clamped(1.0 - ndotv);
                        let sin2_t = eta * eta * (1.0 - ndotv * ndotv);
                        if (sin2_t > 1.0 || pcg_next(&rng) < fres) {
                            let refl = reflect(rd, n);
                            rd = safe_normalize(refl + sample_unit_sphere(&rng) * (rough * rough * 0.35), refl);
                            ro = h.pos + n * 0.003;
                        } else {
                            let cos_t = sqrt(max(1.0 - sin2_t, 0.0));
                            let refr = eta * rd + (eta * ndotv - cos_t) * n;
                            rd = safe_normalize(refr + sample_unit_sphere(&rng) * (rough * rough * 0.25), refr);
                            ro = h.pos - n * 0.003;
                            throughput = throughput * (vec3<f32>(0.35) + 0.65 * albedo);
                        }
                        bounce = bounce + 1u;
                        continue;
                    }

                    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
                    let a = rough * rough;
                    let a2 = max(a * a, 1e-5);
                    let k_g = (rough + 1.0) * (rough + 1.0) * 0.125;

                    for (var li = 0; li < 4; li = li + 1) {
                        let l_int = u_pt.light_col[li].w;
                        if (l_int <= 0.001) {
                            continue;
                        }
                        let l_base = safe_normalize(u_pt.light_dir[li].xyz, vec3<f32>(0.0, 0.0, 1.0));
                        var ndotl = max((dot(n, l_base) + wrap_diff) / (1.0 + wrap_diff), 0.0);
                        if (cel_bands > 0.5) {
                            ndotl = clamp((floor(ndotl * cel_bands) + 0.5) / cel_bands, 0.15, 1.0);
                        }
                        if (ndotl <= 0.0001) {
                            continue;
                        }
                        var vis = 1.0;
                        if (cast_shadows) {
                            let dk = sample_disk(&rng);
                            let lt = make_onb_t(l_base);
                            let lb = cross(l_base, lt);
                            let l_jit = safe_normalize(l_base + (lt * dk.x + lb * dk.y) * sun_ang, l_base);
                            vis = shadow_transmittance_atoms(shadow_o, l_jit, 0.002, 1e4);
                        }
                        if (vis <= 0.001) {
                            continue;
                        }
                        let hv = safe_normalize(l_base + v_dir, n);
                        let ndoth = clamp(dot(n, hv), 0.0, 1.0);
                        let vdoth = clamp(dot(v_dir, hv), 0.0, 1.0);
                        let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
                        let d_ggx = a2 / max(PI * denom * denom, 1e-5);
                        let g = (ndotv / (ndotv * (1.0 - k_g) + k_g)) * (ndotl / (ndotl * (1.0 - k_g) + k_g));
                        let f = f0 + (vec3<f32>(1.0) - f0) * pow5_clamped(1.0 - vdoth);
                        let spec = (d_ggx * g) * f / max(4.0 * ndotv * ndotl, 0.001);
                        let diff = (vec3<f32>(1.0) - f) * (1.0 - metallic) * albedo / PI;
                        var cc = 0.0;
                        if (clearcoat > 0.01) {
                            let cd = ndoth * ndoth * (0.0036 - 1.0) + 1.0;
                            cc = (0.0036 / max(PI * cd * cd, 1e-5)) * 0.18 * clearcoat;
                        }
                        rad = rad + throughput * (diff + spec + vec3<f32>(cc)) * (u_pt.light_col[li].rgb * l_int) * ndotl * vis;
                    }

                    let n_env = select(n, safe_normalize(to_view_dir(n), vec3<f32>(0.0, 0.0, 1.0)), cam_fixed);
                    let hemi_t = clamp(n_env.y * 0.5 + 0.5, 0.0, 1.0);
                    let hemi = mix(u_pt.ambient_ground.rgb, u_pt.ambient_sky.rgb, hemi_t) * u_pt.ambient_sky.w;

                    let schlick_v = pow5_clamped(1.0 - ndotv);
                    let f_max_d = clamp(0.04 + (1.0 - rough) * 0.16 + clearcoat * 0.10, 0.04, 0.28);
                    let f_env_d = 0.04 + (f_max_d - 0.04) * schlick_v;
                    let f_max_m = max(vec3<f32>(1.0 - rough * 0.35), f0);
                    let f_env_m = f0 + (f_max_m - f0) * schlick_v;
                    let f_env = mix(vec3<f32>(f_env_d), f_env_m, metallic);

                    if (metallic < 0.99) {
                        var ao_tint = vec3<f32>(1.0);
                        if (bounce == 0u && (use_ao || cast_shadows)) {
                            let d_ao = sample_cosine_hemi(n, &rng);
                            let h_ao = trace_bvh(shadow_o, d_ao, 0.002, 3.2, false);
                            if (h_ao.hit) {
                                let occ = clamp(1.0 - h_ao.t / 3.2, 0.0, 1.0);
                                let ao_f = 1.0 - 0.32 * occ;
                                let bleed = srgb_to_linear_vec(h_ao.albedo) * 0.75 + vec3<f32>(0.25);
                                ao_tint = ao_f * mix(vec3<f32>(1.0), bleed, 0.30 * occ);
                            }
                        }
                        let kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);
                        rad = rad + throughput * kd_env * albedo * hemi * ao_tint;
                    }

                    let grazing = pow3_clamped(1.0 - ndotv);
                    if (sheen > 0.01) {
                        rad = rad + throughput * mix(albedo, vec3<f32>(1.0), 0.45) * sheen * grazing * 0.65;
                    }
                    if (iridescence > 0.01) {
                        let ph = (1.0 - ndotv) * TAU;
                        let iri = vec3<f32>(0.5 + 0.5 * cos(ph), 0.5 + 0.5 * cos(ph + 2.094), 0.5 + 0.5 * cos(ph + 4.188));
                        rad = rad + throughput * iri * iridescence * grazing * 0.55;
                    }

                    let refl_w = reflect(rd, n);
                    if (metallic > 0.05 && bounce < max_bounces) {
                        let next_d = safe_normalize(refl_w + sample_unit_sphere(&rng) * (rough * rough * 0.45), refl_w);
                        if (dot(next_d, n) > 0.0) {
                            throughput = throughput * f_env;
                            ro = shadow_o;
                            rd = next_d;
                            bounce = bounce + 1u;
                            continue;
                        }
                    }
                    let refl_env = select(refl_w, safe_normalize(to_view_dir(refl_w), vec3<f32>(0.0, 0.0, 1.0)), cam_fixed);
                    rad = rad + throughput * f_env * eval_studio_env(refl_env, rough);
                    break;
                }

                if (hit_atom_primary) {
                    pbr_hdr = pbr_hdr + rad * rem_trans;
                    pbr_w = pbr_w + rem_trans;
                }
            }
        }

        if (all(pbr_hdr >= vec3<f32>(0.0)) && all(pbr_hdr <= vec3<f32>(64.0))) {
            sum_pbr_hdr = sum_pbr_hdr + pbr_hdr;
            sum_pbr_w = sum_pbr_w + clamp(pbr_w, 0.0, 1.0);
        }
        if (all(surf_srgb >= vec3<f32>(0.0)) && all(surf_srgb <= vec3<f32>(4.0))) {
            sum_surf_srgb = sum_surf_srgb + surf_srgb;
        }
        sum_bg_w = sum_bg_w + clamp(bg_w, 0.0, 1.0);
    }

    let base = (gid.y * tile_w + gid.x) * 2u;
    let v0 = vec4<f32>(sum_pbr_hdr, sum_pbr_w);
    let v1 = vec4<f32>(sum_surf_srgb, sum_bg_w);
    if (sample_start == 0u) {
        accum_buf[base] = v0;
        accum_buf[base + 1u] = v1;
    } else {
        accum_buf[base] = accum_buf[base] + v0;
        accum_buf[base + 1u] = accum_buf[base + 1u] + v1;
    }
}
