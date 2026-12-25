// GPU compute Monte Carlo path tracer (`@compute @workgroup_size(8, 8, 1)`):
// Shares exact SAH BVH (`BvhNode`, `PrimRef`), primitives (`RtSphere`, `RtCylinder`, `RtTriangle`),
// 19 PBR materials (incl. procedural Wood/Marble/Brushed & glass refraction), 4-light NEE soft area shadows,
// multi-bounce indirect illumination, thin-lens DOF, and transparent background alpha coverage with `cpu_tracer.rs`.

struct MaterialGpu {
    p0: vec4<f32>, // [metallic, roughness, clearcoat, sheen]
    p1: vec4<f32>, // [transmission, ior, anisotropy, iridescence]
    p2: vec4<f32>, // [wrap_diffuse, pattern_scale, pattern_kind, cel_bands]
    p3: vec4<f32>, // [tint_r, tint_g, tint_b, use_tint]
    p4: vec4<f32>, // [unlit, 0, 0, 0]
};

struct PathTraceUniform {
    cam_right: vec4<f32>,      // xyz=right, w=k_ortho
    cam_up: vec4<f32>,         // xyz=up, w=pan_x
    cam_fwd: vec4<f32>,        // xyz=fwd, w=pan_y
    dims_tile: vec4<u32>,      // [full_w, full_h, tile_x, tile_y]
    tile_samp: vec4<u32>,      // [tile_w, tile_h, sample_start, sample_count]
    flags_bounces: vec4<u32>,  // [max_bounces, is_persp, transparent_bg, bg_mode]
    dof_exp: vec4<f32>,        // [cam_dist, dof_aperture, dof_focus_dist, exposure]
    bg0: vec4<f32>,            // [r, g, b, shadow_softness]
    bg1: vec4<f32>,            // [r, g, b, num_prims]
    light_dir: array<vec4<f32>, 4>,
    light_col: array<vec4<f32>, 4>,
    ambient_sky: vec4<f32>,
    ambient_ground: vec4<f32>,
    mats: array<MaterialGpu, 20>,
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

struct Hit {
    hit: bool,
    t: f32,
    pos: vec3<f32>,
    normal: vec3<f32>,
    albedo: vec3<f32>,
    mat_id: u32,
    opacity: f32,
};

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
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn sample_disk(rng: ptr<function, u32>) -> vec2<f32> {
    let r = sqrt(pcg_next(rng));
    let phi = pcg_next(rng) * 6.2831853;
    return vec2<f32>(r * cos(phi), r * sin(phi));
}

fn sample_unit_sphere(rng: ptr<function, u32>) -> vec3<f32> {
    let z = 1.0 - 2.0 * pcg_next(rng);
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = pcg_next(rng) * 6.2831853;
    return vec3<f32>(r * cos(phi), r * sin(phi), z);
}

fn make_onb_t(n: vec3<f32>) -> vec3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.92);
    return normalize(cross(up, n));
}

fn sample_cosine_hemi(n: vec3<f32>, rng: ptr<function, u32>) -> vec3<f32> {
    let d = sample_disk(rng);
    let dz = sqrt(max(1.0 - dot(d, d), 0.0));
    let t = make_onb_t(n);
    let b = cross(n, t);
    return normalize(t * d.x + b * d.y + n * dz);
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
    res.opacity = 1.0;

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
        res.opacity = 1.0;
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
            res.normal = normalize(pos - axis_p);
            res.albedo = select(cy.color_b, cy.color_a, frac < 0.5);
            res.mat_id = cy.mat_id;
            res.opacity = 1.0;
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
                res.normal = normalize(ba) * sgn;
                res.albedo = select(cy.color_b, cy.color_a, y <= 0.0);
                res.mat_id = cy.mat_id;
                res.opacity = 1.0;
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
    var n = normalize(tr.n0_r.xyz * w + tr.n1_g.xyz * u + tr.n2_b.xyz * v);
    if (dot(n, rd) > 0.0) {
        n = -n;
    }
    res.hit = true;
    res.t = t;
    res.pos = ro + rd * t;
    res.normal = n;
    res.albedo = vec3<f32>(tr.n0_r.w, tr.n1_g.w, tr.n2_b.w);
    res.mat_id = u32(tr.v1_mat.w);
    res.opacity = tr.v0_op.w;
    return res;
}

fn trace_scene(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max_in: f32) -> Hit {
    var best: Hit;
    best.hit = false;
    best.t = t_max_in;
    best.pos = vec3<f32>(0.0);
    best.normal = vec3<f32>(0.0, 0.0, 1.0);
    best.albedo = vec3<f32>(1.0);
    best.mat_id = 0u;
    best.opacity = 1.0;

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
                let h = intersect_prim(prim_refs[first + i], ro, rd, t_min, t_max);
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

fn shadow_transmittance(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> f32 {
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
    var trans = 1.0;

    while (sp > 0u) {
        sp = sp - 1u;
        let node = bvh_nodes[stack[sp]];
        if (intersect_aabb(ro, inv_rd, node.bmin, node.bmax, t_max) >= t_max) {
            continue;
        }
        if (node.count > 0u) {
            let first = node.left_or_first;
            for (var i = 0u; i < node.count; i = i + 1u) {
                let h = intersect_prim(prim_refs[first + i], ro, rd, t_min, t_max);
                if (h.hit) {
                    if (h.opacity >= 0.99) {
                        return 0.0;
                    }
                    trans = trans * (1.0 - h.opacity * 0.75);
                    if (trans < 0.02) {
                        return 0.0;
                    }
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
    return trans;
}

fn eval_bg(uv: vec2<f32>) -> vec3<f32> {
    let mode = u_pt.flags_bounces.w;
    if (mode == 3u) {
        return vec3<f32>(0.0);
    }
    let a = srgb_to_linear_vec(u_pt.bg0.rgb);
    let b = srgb_to_linear_vec(u_pt.bg1.rgb);
    if (mode == 1u) {
        return mix(a, b, clamp(uv.y, 0.0, 1.0));
    }
    if (mode == 2u) {
        let d = length((uv - vec2<f32>(0.5, 0.5)) * 1.5);
        return mix(a, b, clamp(d * d, 0.0, 1.0));
    }
    return a;
}

fn eval_env_dome(dir: vec3<f32>) -> vec3<f32> {
    let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    let sb1 = pow(max(dot(dir, normalize(vec3<f32>(-0.45, 0.72, 0.52))), 0.0), 12.0);
    let sb2 = pow(max(dot(dir, normalize(vec3<f32>(0.68, 0.35, 0.64))), 0.0), 8.0);
    let s = u_pt.ambient_sky.w * 1.2 + u_pt.ambient_ground.w * 0.45;
    return mix(u_pt.ambient_ground.rgb, u_pt.ambient_sky.rgb, t) * s
        + vec3<f32>(1.0, 0.98, 0.95) * (sb1 * 0.8 + sb2 * 0.4);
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
    let transparent_bg = u_pt.flags_bounces.z != 0u;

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

    var sum_rgb = vec3<f32>(0.0);
    var sum_a = 0.0;

    for (var si = 0u; si < sample_count; si = si + 1u) {
        let s_idx = sample_start + si;
        var rng = pcg_seed(px, py, s_idx);
        let jx = pcg_next(&rng);
        let jy = pcg_next(&rng);
        let sx = f32(px) + jx;
        let sy = f32(py) + jy;
        let uv = vec2<f32>(sx / full_w, sy / full_h);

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
            rd = normalize(aim - ro);
        }
        if (aperture > 1e-4) {
            let dk = sample_disk(&rng);
            let f_dist = max(cam_dist + focus_dist, 0.5);
            let fp = ro + rd * f_dist;
            ro = ro + (cam_right * dk.x + cam_up * dk.y) * aperture;
            rd = normalize(fp - ro);
        }

        var throughput = vec3<f32>(1.0);
        var rad = vec3<f32>(0.0);
        var hit_primary = false;

        for (var bounce = 0u; bounce <= max_bounces; bounce = bounce + 1u) {
            let h = trace_scene(ro, rd, 0.0015, 1e5);
            if (!h.hit) {
                if (bounce == 0u) {
                    if (!transparent_bg) {
                        rad = eval_bg(uv);
                    }
                } else {
                    rad = rad + throughput * eval_env_dome(rd);
                }
                break;
            }
            if (bounce == 0u) {
                hit_primary = true;
            }
            if (h.opacity < 0.99 && pcg_next(&rng) > h.opacity) {
                ro = h.pos + rd * 0.004;
                continue;
            }

            let mat = u_pt.mats[min(h.mat_id, 19u)];
            let metallic = mat.p0.x;
            var rough = clamp(mat.p0.y, 0.03, 1.0);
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
                let g = noise3(vec3<f32>(h.pos.x * pat_scale * 6.0, h.pos.y * pat_scale * 0.8, h.pos.z * pat_scale * 6.0));
                rough = clamp(rough + (g - 0.5) * 0.14, 0.06, 0.85);
                albedo = albedo * (0.90 + 0.20 * g);
            } else if (pat_kind == 2u) {
                let q = h.pos * pat_scale;
                let warp = fbm3(q * 1.3) * 2.2;
                let ring = sin(length(q.xz) * 4.5 + warp) * 0.5 + 0.5;
                let grain = pow(ring, 1.6);
                let w_col = mix(albedo, vec3<f32>(0.34, 0.20, 0.10), 0.40);
                albedo = w_col * (0.45 + 0.75 * grain);
            } else if (pat_kind == 3u) {
                let q = h.pos * pat_scale;
                let turb = fbm3(q * 2.2);
                let vein = abs(sin((q.x + q.y * 0.7 + turb * 2.8) * PI));
                let mask = pow(1.0 - vein, 5.0);
                albedo = mix(mix(albedo, vec3<f32>(0.92, 0.91, 0.89), 0.45), albedo * 0.22, mask);
            }

            let v_dir = -rd;
            let front_face = dot(rd, h.normal) < 0.0;
            let n = select(-h.normal, h.normal, front_face);
            let ndotv = clamp(dot(n, v_dir), 0.001, 1.0);

            if (unlit) {
                rad = rad + throughput * albedo;
                break;
            }

            if (transmission > 0.2) {
                let eta = select(ior, 1.0 / ior, front_face);
                let f0g = ((1.0 - ior) / (1.0 + ior)) * ((1.0 - ior) / (1.0 + ior));
                let fres = f0g + (1.0 - f0g) * pow(1.0 - ndotv, 5.0);
                let sin2_t = eta * eta * (1.0 - ndotv * ndotv);
                if (sin2_t > 1.0 || pcg_next(&rng) < fres) {
                    let refl = reflect(rd, n);
                    rd = normalize(refl + sample_unit_sphere(&rng) * (rough * rough * 0.35));
                    ro = h.pos + n * 0.003;
                } else {
                    let cos_t = sqrt(max(1.0 - sin2_t, 0.0));
                    let refr = eta * rd + (eta * ndotv - cos_t) * n;
                    rd = normalize(refr + sample_unit_sphere(&rng) * (rough * rough * 0.25));
                    ro = h.pos - n * 0.003;
                    throughput = throughput * (vec3<f32>(0.25) + 0.75 * albedo);
                }
                continue;
            }

            let f0 = mix(vec3<f32>(0.04), albedo, metallic);
            let a = rough * rough;
            let a2 = max(a * a, 1e-5);
            let shadow_o = h.pos + n * 0.004;

            for (var li = 0; li < 4; li = li + 1) {
                let l_int = u_pt.light_col[li].w;
                if (l_int <= 0.001) {
                    continue;
                }
                let l_base = normalize(u_pt.light_dir[li].xyz);
                let dk = sample_disk(&rng);
                let lt = make_onb_t(l_base);
                let lb = cross(l_base, lt);
                let l_dir = normalize(l_base + (lt * dk.x + lb * dk.y) * sun_ang);
                var ndotl = max((dot(n, l_dir) + wrap_diff) / (1.0 + wrap_diff), 0.0);
                if (cel_bands > 0.5) {
                    ndotl = (floor(ndotl * cel_bands) + 0.5) / cel_bands;
                }
                if (ndotl <= 0.0001) {
                    continue;
                }
                let vis = shadow_transmittance(shadow_o, l_dir, 0.002, 1e4);
                if (vis <= 0.001) {
                    continue;
                }
                let hv = normalize(l_dir + v_dir);
                let ndoth = max(dot(n, hv), 0.0);
                let vdoth = max(dot(v_dir, hv), 0.0);
                let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
                let d_ggx = a2 / max(PI * denom * denom, 1e-5);
                let k_g = (rough + 1.0) * (rough + 1.0) * 0.125;
                let g = (ndotv / (ndotv * (1.0 - k_g) + k_g)) * (ndotl / (ndotl * (1.0 - k_g) + k_g));
                let f = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdoth, 5.0);
                let spec = (d_ggx * g) * f / max(4.0 * ndotv * ndotl, 0.001);
                let diff = (vec3<f32>(1.0) - f) * (1.0 - metallic) * albedo / PI;
                var cc = 0.0;
                if (clearcoat > 0.01) {
                    let cd = ndoth * ndoth * (0.0036 - 1.0) + 1.0;
                    cc = (0.0036 / max(PI * cd * cd, 1e-5)) * 0.18 * clearcoat;
                }
                rad = rad + throughput * (diff + spec + vec3<f32>(cc)) * (u_pt.light_col[li].rgb * l_int) * ndotl * vis;
            }

            let grazing = pow(1.0 - ndotv, 3.0);
            if (sheen > 0.01) {
                rad = rad + throughput * mix(albedo, vec3<f32>(1.0), 0.45) * sheen * grazing * 0.35;
            }
            if (iridescence > 0.01) {
                let ph = (1.0 - ndotv) * 6.2831853;
                let iri = vec3<f32>(0.5 + 0.5 * cos(ph), 0.5 + 0.5 * cos(ph + 2.094), 0.5 + 0.5 * cos(ph + 4.188));
                rad = rad + throughput * iri * iridescence * grazing * 0.35;
            }

            if (bounce == max_bounces) {
                break;
            }

            let f_avg = mix(0.04, 0.85, metallic) + clearcoat * 0.18;
            let spec_prob = clamp(f_avg + (1.0 - f_avg) * pow(1.0 - ndotv, 5.0), 0.08, 0.92);
            if (pcg_next(&rng) < spec_prob) {
                let refl = reflect(rd, n);
                let next_d = normalize(refl + sample_unit_sphere(&rng) * (rough * rough * 0.85));
                if (dot(next_d, n) <= 0.0) {
                    break;
                }
                let tint = mix(vec3<f32>(1.0), albedo, metallic);
                throughput = min(throughput * tint * (0.72 / max(spec_prob, 0.15)), vec3<f32>(2.0));
                rd = next_d;
            } else {
                let next_d = sample_cosine_hemi(n, &rng);
                throughput = min(throughput * albedo * ((1.0 - metallic) / max(1.0 - spec_prob, 0.15)), vec3<f32>(2.0));
                rd = next_d;
            }
            ro = shadow_o;
        }

        sum_rgb = sum_rgb + rad;
        sum_a = sum_a + select(0.0, 1.0, hit_primary || !transparent_bg);
    }

    let idx = gid.y * tile_w + gid.x;
    if (sample_start == 0u) {
        accum_buf[idx] = vec4<f32>(sum_rgb, sum_a);
    } else {
        accum_buf[idx] = accum_buf[idx] + vec4<f32>(sum_rgb, sum_a);
    }
}
