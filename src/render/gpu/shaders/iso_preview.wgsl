// Live GPU 3D-texture isosurface ray-march preview shader (active while dragging the Isovalue slider).
// Samples an `R32Float` 3D volume texture via manual trilinear `textureLoad` (universally supported
// without `FLOAT32_FILTERABLE`), respects exact scene depth occlusion, supports triclinic grids,
// orthographic & perspective cameras, and shades with matching Blinn-Phong + Fresnel rim.

struct CameraUniform {
    rot_row0: vec4<f32>,
    rot_row1: vec4<f32>,
    rot_row2: vec4<f32>,
    viewport_k_ratio: vec4<f32>,
    pan_z_srgb: vec4<f32>,
    proj_misc: vec4<f32>,
    jitter_sample: vec4<f32>,
};

struct MaterialGpu {
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    p3: vec4<f32>,
    p4: vec4<f32>,
};

struct SceneLightUniform {
    light_dir: array<vec4<f32>, 4>,
    light_col: array<vec4<f32>, 4>,
    ambient_sky: vec4<f32>,
    ambient_ground: vec4<f32>,
    shadow_row0: vec4<f32>,
    shadow_row1: vec4<f32>,
    shadow_row2: vec4<f32>,
    shadow_params: vec4<f32>,
    mats: array<MaterialGpu, 20>,
};

struct IsoPreviewUniform {
    // [origin_world_x, origin_world_y, origin_world_z, iso_val]
    origin_iso: vec4<f32>,
    // World-to-grid-index 3x3 matrix rows (maps `p_world - origin_world` -> `(i, j, k)`)
    inv_row0: vec4<f32>,
    inv_row1: vec4<f32>,
    inv_row2: vec4<f32>,
    // [nx, ny, nz, lobe_mode] (0=Both, 1=Positive, 2=Negative)
    dims_lobe: vec4<f32>,
    // [pos_r, pos_g, pos_b, opacity]
    pos_col_op: vec4<f32>,
    // [neg_r, neg_g, neg_b, rim_strength]
    neg_col_rim: vec4<f32>,
    // [ambient, diffuse, specular, shininess]
    shading: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_cam: CameraUniform;
@group(0) @binding(1) var<uniform> u_light: SceneLightUniform;
@group(0) @binding(2) var t_shadow: texture_depth_2d;
@group(0) @binding(3) var s_shadow: sampler_comparison;
@group(1) @binding(0) var<uniform> u_iso: IsoPreviewUniform;
@group(1) @binding(1) var t_vol: texture_3d<f32>;
@group(1) @binding(2) var t_depth: texture_depth_2d;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var pts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(pts[vid], 0.0, 1.0);
    return out;
}

fn srgb_to_linear_vec(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn inv_aces_tonemap(y: vec3<f32>) -> vec3<f32> {
    let yc = clamp(y, vec3<f32>(0.0), vec3<f32>(0.995));
    let a = vec3<f32>(2.51) - 2.43 * yc;
    let b = vec3<f32>(0.03) - 0.59 * yc;
    let disc = max(b * b + 0.56 * a * yc, vec3<f32>(0.0));
    return max((-b + sqrt(disc)) / (2.0 * a), vec3<f32>(0.0));
}

fn sample_shadow(world_p: vec3<f32>, n_world: vec3<f32>, frag_xy: vec2<f32>) -> f32 {
    let ext = max(u_light.shadow_params.x, 1.0);
    let zr = max(u_light.shadow_params.y, 1.0);
    let softness = u_light.shadow_params.z;
    let p_bias = world_p + n_world * 0.05;
    let lx = dot(u_light.shadow_row0.xyz, p_bias);
    let ly = dot(u_light.shadow_row1.xyz, p_bias);
    let lz = dot(u_light.shadow_row2.xyz, p_bias);
    let uv = vec2<f32>(lx / ext * 0.5 + 0.5, 0.5 - ly / ext * 0.5);
    let ref_z = clamp(0.5 - lz / zr - 0.0028, 0.0001, 0.9999);
    if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99) {
        return 1.0;
    }
    let ang = fract(sin(dot(frag_xy, vec2<f32>(12.9898, 78.233)) + u_cam.jitter_sample.z * 1.618) * 43758.5453) * 6.2831853;
    let ca = cos(ang);
    let sa = sin(ang);
    let rad = 0.0009 + softness * 0.0038;
    var taps = array<vec2<f32>, 8>(
        vec2<f32>(-0.70,  0.12),
        vec2<f32>( 0.65, -0.25),
        vec2<f32>(-0.18, -0.78),
        vec2<f32>( 0.22,  0.76),
        vec2<f32>(-0.45,  0.55),
        vec2<f32>( 0.50,  0.48),
        vec2<f32>(-0.52, -0.45),
        vec2<f32>( 0.44, -0.58),
    );
    var vis = 0.0;
    for (var i = 0; i < 8; i = i + 1) {
        let o = taps[i];
        let ro = vec2<f32>(o.x * ca - o.y * sa, o.x * sa + o.y * ca) * rad;
        vis = vis + textureSampleCompareLevel(t_shadow, s_shadow, uv + ro, ref_z);
    }
    return vis * 0.125;
}

// Texture stores (x = k, y = j, z = i) matching ScalarGrid's contiguous k-major memory layout.
fn sample_grid(g: vec3<f32>, max_i: vec3<i32>) -> f32 {
    let gf = floor(g);
    let f = g - gf;
    let i0 = clamp(vec3<i32>(gf), vec3<i32>(0), max_i);
    let i1 = min(i0 + vec3<i32>(1), max_i);

    let v000 = textureLoad(t_vol, vec3<i32>(i0.z, i0.y, i0.x), 0).r;
    let v100 = textureLoad(t_vol, vec3<i32>(i0.z, i0.y, i1.x), 0).r;
    let v010 = textureLoad(t_vol, vec3<i32>(i0.z, i1.y, i0.x), 0).r;
    let v110 = textureLoad(t_vol, vec3<i32>(i0.z, i1.y, i1.x), 0).r;
    let v001 = textureLoad(t_vol, vec3<i32>(i1.z, i0.y, i0.x), 0).r;
    let v101 = textureLoad(t_vol, vec3<i32>(i1.z, i0.y, i1.x), 0).r;
    let v011 = textureLoad(t_vol, vec3<i32>(i1.z, i1.y, i0.x), 0).r;
    let v111 = textureLoad(t_vol, vec3<i32>(i1.z, i1.y, i1.x), 0).r;

    let x00 = mix(v000, v100, f.x);
    let x10 = mix(v010, v110, f.x);
    let x01 = mix(v001, v101, f.x);
    let x11 = mix(v011, v111, f.x);
    let y0 = mix(x00, x10, f.y);
    let y1 = mix(x01, x11, f.y);
    return mix(y0, y1, f.z);
}

fn world_to_grid(pw: vec3<f32>) -> vec3<f32> {
    let d = pw - u_iso.origin_iso.xyz;
    return vec3<f32>(
        dot(u_iso.inv_row0.xyz, d),
        dot(u_iso.inv_row1.xyz, d),
        dot(u_iso.inv_row2.xyz, d),
    );
}

fn dir_world_to_grid(dw: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(u_iso.inv_row0.xyz, dw),
        dot(u_iso.inv_row1.xyz, dw),
        dot(u_iso.inv_row2.xyz, dw),
    );
}

fn eval_signed_iso(val: f32, iso: f32, lobe_mode: u32) -> vec2<f32> {
    // Returns (signed_distance_to_nearest_iso, sign_flag: +1 or -1)
    if (lobe_mode == 1u) {
        return vec2<f32>(val - iso, 1.0);
    }
    if (lobe_mode == 2u) {
        return vec2<f32>(-val - iso, -1.0);
    }
    // Both lobes: positive if val >= 0, negative if val < 0
    return vec2<f32>(abs(val) - iso, select(-1.0, 1.0, val >= 0.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let w = u_cam.viewport_k_ratio.x;
    let h = u_cam.viewport_k_ratio.y;
    let k_ortho = max(u_cam.viewport_k_ratio.z, 1e-5);
    let pan_x = u_cam.pan_z_srgb.x;
    let pan_y = u_cam.pan_z_srgb.y;
    let z_range = u_cam.pan_z_srgb.z;
    let is_persp = u_cam.proj_misc.x > 0.5;
    let cam_dist = select(z_range * 0.48, u_cam.proj_misc.y, is_persp);

    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), vec2<i32>(i32(w) - 1, i32(h) - 1));
    let scene_depth = textureLoad(t_depth, px, 0);
    let scene_vz = (0.5 - scene_depth) * z_range;

    let right = u_cam.rot_row0.xyz;
    let up = u_cam.rot_row1.xyz;
    let fwd = u_cam.rot_row2.xyz;

    let vx = (in.pos.x - (w * 0.5 + pan_x)) / k_ortho;
    let vy = ((h * 0.5 + pan_y) - in.pos.y) / k_ortho;

    var ro_w: vec3<f32>;
    var rd_w: vec3<f32>;
    if (!is_persp) {
        ro_w = right * vx + up * vy + fwd * cam_dist;
        rd_w = -fwd;
    } else {
        ro_w = fwd * cam_dist;
        rd_w = normalize(right * vx + up * vy - ro_w);
    }

    let ro_g = world_to_grid(ro_w);
    let rd_g = dir_world_to_grid(rd_w);
    let g_max = u_iso.dims_lobe.xyz - vec3<f32>(1.001);
    let inv_rd = vec3<f32>(
        select(1e8, 1.0 / rd_g.x, abs(rd_g.x) > 1e-8),
        select(1e8, 1.0 / rd_g.y, abs(rd_g.y) > 1e-8),
        select(1e8, 1.0 / rd_g.z, abs(rd_g.z) > 1e-8),
    );
    let t0v = (vec3<f32>(0.0) - ro_g) * inv_rd;
    let t1v = (g_max - ro_g) * inv_rd;
    let tmin_v = min(t0v, t1v);
    let tmax_v = max(t0v, t1v);
    let t_enter = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
    let t_exit = min(min(tmax_v.x, tmax_v.y), tmax_v.z);
    if (t_exit <= t_enter) {
        discard;
    }

    let max_i = vec3<i32>(u_iso.dims_lobe.xyz) - vec3<i32>(1);
    let iso = max(u_iso.origin_iso.w, 1e-6);
    let lobe_mode = u32(u_iso.dims_lobe.w + 0.5);

    let steps = 80;
    let dt = (t_exit - t_enter) / f32(steps);
    var t_prev = t_enter;
    var f_prev = eval_signed_iso(sample_grid(ro_g + rd_g * t_prev, max_i), iso, lobe_mode);
    var hit = false;
    var t_hit = t_enter;
    var hit_sign = 1.0;

    for (var s = 1; s <= steps; s = s + 1) {
        let t_cur = t_enter + f32(s) * dt;
        // Stop marching behind opaque scene geometry
        let pw_cur = ro_w + rd_w * t_cur;
        let vz_cur = dot(fwd, pw_cur);
        if (scene_depth < 0.9995 && vz_cur < scene_vz) {
            break;
        }
        let f_cur = eval_signed_iso(sample_grid(ro_g + rd_g * t_cur, max_i), iso, lobe_mode);
        if ((f_prev.x < 0.0 && f_cur.x >= 0.0) || (f_prev.x >= 0.0 && f_cur.x < 0.0)) {
            // 4-step bisection root refinement
            var lo = t_prev;
            var hi = t_cur;
            var flo = f_prev.x;
            for (var b = 0; b < 4; b = b + 1) {
                let mid = 0.5 * (lo + hi);
                let fm = eval_signed_iso(sample_grid(ro_g + rd_g * mid, max_i), iso, lobe_mode).x;
                if ((flo < 0.0 && fm < 0.0) || (flo >= 0.0 && fm >= 0.0)) {
                    lo = mid;
                    flo = fm;
                } else {
                    hi = mid;
                }
            }
            t_hit = 0.5 * (lo + hi);
            hit_sign = eval_signed_iso(sample_grid(ro_g + rd_g * t_hit, max_i), iso, lobe_mode).y;
            hit = true;
            break;
        }
        t_prev = t_cur;
        f_prev = f_cur;
    }

    if (!hit) {
        discard;
    }

    let pw_hit = ro_w + rd_w * t_hit;
    let vz_hit = dot(fwd, pw_hit);
    if (scene_depth < 0.9995 && vz_hit < scene_vz) {
        discard;
    }

    // Central-difference gradient normal in grid space -> world space -> view space
    let g_hit = ro_g + rd_g * t_hit;
    let eps = 0.75;
    let gx = sample_grid(g_hit + vec3<f32>(eps, 0.0, 0.0), max_i) - sample_grid(g_hit - vec3<f32>(eps, 0.0, 0.0), max_i);
    let gy = sample_grid(g_hit + vec3<f32>(0.0, eps, 0.0), max_i) - sample_grid(g_hit - vec3<f32>(0.0, eps, 0.0), max_i);
    let gz = sample_grid(g_hit + vec3<f32>(0.0, 0.0, eps), max_i) - sample_grid(g_hit - vec3<f32>(0.0, 0.0, eps), max_i);
    let grad_g = vec3<f32>(gx, gy, gz);
    // Transform covector gradient via transpose(inv_mat)
    let n_w = vec3<f32>(
        u_iso.inv_row0.x * grad_g.x + u_iso.inv_row1.x * grad_g.y + u_iso.inv_row2.x * grad_g.z,
        u_iso.inv_row0.y * grad_g.x + u_iso.inv_row1.y * grad_g.y + u_iso.inv_row2.y * grad_g.z,
        u_iso.inv_row0.z * grad_g.x + u_iso.inv_row1.z * grad_g.y + u_iso.inv_row2.z * grad_g.z,
    );
    var n_v = vec3<f32>(dot(right, n_w), dot(up, n_w), dot(fwd, n_w));
    let nl = length(n_v);
    if (nl > 1e-6) {
        n_v = n_v / nl;
    } else {
        n_v = vec3<f32>(0.0, 0.0, 1.0);
    }
    if (n_v.z < 0.0) {
        n_v = -n_v;
    }

    let f = clamp(1.0 - n_v.z, 0.0, 1.0);
    let fresnel = f * f * f;
    let base_col = select(u_iso.neg_col_rim.rgb, u_iso.pos_col_op.rgb, hit_sign >= 0.0);

    let sflags = u32(u_light.shadow_params.w);
    let use_shadows = (sflags & 1u) != 0u;
    let use_pbr = (sflags & 2u) != 0u;
    let hdr_out = (sflags & 4u) != 0u;
    let surface_use_rig = (sflags & 8u) != 0u;

    var rgb: vec3<f32>;
    if (!surface_use_rig) {
        let l1 = vec3<f32>(-0.3713907, 0.4332891, 0.8211252);
        let h1 = vec3<f32>(-0.1946814, 0.2271283, 0.9542039);
        let diff = 0.72 * max(dot(n_v, l1), 0.0) + 0.28 * n_v.z;
        let ndoth = max(dot(n_v, h1), 0.0);
        let spec = u_iso.shading.z * pow(ndoth, max(u_iso.shading.w, 1.0));
        let lit = u_iso.shading.x + u_iso.shading.y * diff;
        let rim = u_iso.neg_col_rim.w * 0.28 * fresnel;
        rgb = clamp(base_col * lit + vec3<f32>(spec + rim), vec3<f32>(0.0), vec3<f32>(1.0));
        if (use_pbr && hdr_out) {
            rgb = inv_aces_tonemap(srgb_to_linear_vec(rgb));
        } else if (u_cam.pan_z_srgb.w > 0.5) {
            rgb = srgb_to_linear_vec(rgb);
        }
    } else {
        let albedo = srgb_to_linear_vec(base_col);
        let n_world = normalize(right * n_v.x + up * n_v.y + fwd * n_v.z);
        var sh = 1.0;
        if (use_shadows) {
            sh = sample_shadow(pw_hit, n_world, in.pos.xy);
        }
        let v_dir = vec3<f32>(0.0, 0.0, 1.0);
        let shininess = max(u_iso.shading.w, 1.0);
        var lo = vec3<f32>(0.0);
        for (var li = 0; li < 4; li = li + 1) {
            let l_int = u_light.light_col[li].w;
            if (l_int <= 0.001) {
                continue;
            }
            let l_dir = normalize(u_light.light_dir[li].xyz);
            let l_col = u_light.light_col[li].rgb * l_int;
            let ndotl = max(dot(n_v, l_dir), 0.0);
            let shadow_factor = select(1.0, sh, li == 0);
            if (ndotl > 0.0001) {
                var contrib = albedo * (u_iso.shading.y * 0.48) * l_col * ndotl * shadow_factor;
                if (u_iso.shading.z > 0.001) {
                    let h_vec = normalize(l_dir + v_dir);
                    let ndoth = max(dot(n_v, h_vec), 0.0);
                    if (ndoth > 0.01) {
                        contrib = contrib + l_col * (u_iso.shading.z * 0.45 * pow(ndoth, shininess)) * ndotl * shadow_factor;
                    }
                }
                lo = lo + contrib;
            }
        }
        let hemi = mix(u_light.ambient_ground.rgb, u_light.ambient_sky.rgb, clamp(n_v.y * 0.5 + 0.5, 0.0, 1.0)) * u_light.ambient_sky.w;
        let rim = u_light.ambient_sky.rgb * (u_iso.neg_col_rim.w * 0.28 * fresnel * (0.4 + 0.6 * u_light.ambient_ground.w));
        rgb = lo + albedo * hemi * (0.45 + u_iso.shading.x * 1.1) + rim;
        if (!hdr_out) {
            rgb = (rgb * (2.51 * rgb + 0.03)) / (rgb * (2.43 * rgb + 0.59) + 0.14);
            rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
            if (u_cam.pan_z_srgb.w < 0.5) {
                rgb = pow(rgb, vec3<f32>(1.0 / 2.2));
            }
        }
    }

    let op = u_iso.pos_col_op.w;
    let alpha = select(1.0, clamp(op + u_iso.neg_col_rim.w * (1.0 - op) * fresnel, 0.0, 1.0), op < 0.995);
    return vec4<f32>(rgb, alpha);
}
