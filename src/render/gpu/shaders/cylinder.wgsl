// Ray-cast 3D cylinder & cone impostor shader:
// - Orthographic AND Perspective projection with Halton jitter
// - Exact frag_depth in shared linear view depth
// - Legacy Headlight parity mode AND full PBR mode (matching sphere.wgsl materials, lights, wood/marble/brushed, soft shadows).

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

@group(0) @binding(0)
var<uniform> u_cam: CameraUniform;

@group(0) @binding(1)
var<uniform> u_light: SceneLightUniform;

@group(0) @binding(2)
var t_shadow: texture_depth_2d;

@group(0) @binding(3)
var s_shadow: sampler_comparison;

struct VsIn {
    @location(0) a_pos: vec3<f32>,
    @location(1) radius: f32,
    @location(2) b_pos: vec3<f32>,
    @location(3) off_world: f32,
    @location(4) side: vec3<f32>,
    @location(5) flags: u32,
    @location(6) color_a: u32,
    @location(7) color_b: u32,
    @location(8) min_px_w: f32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) frag_px: vec2<f32>,
    @location(1) @interpolate(flat) a_px: vec3<f32>,
    @location(2) @interpolate(flat) b_px: vec3<f32>,
    @location(3) @interpolate(flat) half_px: f32,
    @location(4) @interpolate(flat) color_a: vec3<f32>,
    @location(5) @interpolate(flat) color_b: vec3<f32>,
    @location(6) @interpolate(flat) flags: u32,
    @location(7) @interpolate(flat) a_world: vec3<f32>,
    @location(8) @interpolate(flat) b_world: vec3<f32>,
    @location(9) @interpolate(flat) k_eff: f32,
};

fn unpack_u32_rgb(c: u32) -> vec3<f32> {
    return vec3<f32>(
        f32((c >> 16u) & 255u) / 255.0,
        f32((c >> 8u) & 255u) / 255.0,
        f32(c & 255u) / 255.0,
    );
}

fn srgb_to_linear_vec(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn hash3(p: vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453123);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let nx00 = mix(hash3(i), hash3(i + vec3<f32>(1.0, 0.0, 0.0)), u.x);
    let nx10 = mix(hash3(i + vec3<f32>(0.0, 1.0, 0.0)), hash3(i + vec3<f32>(1.0, 1.0, 0.0)), u.x);
    let nx01 = mix(hash3(i + vec3<f32>(0.0, 0.0, 1.0)), hash3(i + vec3<f32>(1.0, 0.0, 1.0)), u.x);
    let nx11 = mix(hash3(i + vec3<f32>(0.0, 1.0, 1.0)), hash3(i + vec3<f32>(1.0, 1.0, 1.0)), u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

fn eval_studio_env(dir: vec3<f32>, rough: f32) -> vec3<f32> {
    let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    var env = mix(u_light.ambient_ground.rgb * 0.55, u_light.ambient_sky.rgb * 0.95, t);
    let box_sharp = mix(28.0, 2.5, rough * rough);
    let sb1 = pow(max(dot(dir, normalize(vec3<f32>(-0.45, 0.72, 0.52))), 0.0), box_sharp);
    let sb2 = pow(max(dot(dir, normalize(vec3<f32>(0.68, 0.35, 0.64))), 0.0), box_sharp * 0.7);
    return (env + vec3<f32>(1.0, 0.98, 0.95) * (sb1 * 1.45 + sb2 * 0.75)) * u_light.ambient_ground.w;
}

fn sample_shadow(world_p: vec3<f32>, n_world: vec3<f32>, frag_xy: vec2<f32>) -> f32 {
    let ext = max(u_light.shadow_params.x, 1.0);
    let zr = max(u_light.shadow_params.y, 1.0);
    let softness = u_light.shadow_params.z;
    let p_bias = world_p + n_world * 0.04;
    let lx = dot(u_light.shadow_row0.xyz, p_bias);
    let ly = dot(u_light.shadow_row1.xyz, p_bias);
    let lz = dot(u_light.shadow_row2.xyz, p_bias);
    let uv = vec2<f32>(lx / ext * 0.5 + 0.5, 0.5 - ly / ext * 0.5);
    let ref_z = clamp(0.5 - lz / zr - 0.0024, 0.0001, 0.9999);
    if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99) {
        return 1.0;
    }
    let ang = fract(sin(dot(frag_xy, vec2<f32>(12.9898, 78.233)) + u_cam.jitter_sample.z * 1.618) * 43758.5453) * 6.2831853;
    let ca = cos(ang);
    let sa = sin(ang);
    let rad = (0.0009 + softness * 0.0038);
    var taps = array<vec2<f32>, 4>(
        vec2<f32>(-0.70,  0.18),
        vec2<f32>( 0.68, -0.22),
        vec2<f32>(-0.20, -0.74),
        vec2<f32>( 0.24,  0.72),
    );
    var vis = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let o = taps[i];
        let ro = vec2<f32>(o.x * ca - o.y * sa, o.x * sa + o.y * ca) * rad;
        vis = vis + textureSampleCompareLevel(t_shadow, s_shadow, uv + ro, ref_z);
    }
    return vis * 0.25;
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: VsIn) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0,  1.0),
    );
    let corner = corners[vid];
    let w = u_cam.viewport_k_ratio.x;
    let h = u_cam.viewport_k_ratio.y;
    let k_ortho = u_cam.viewport_k_ratio.z;
    let ratio = u_cam.viewport_k_ratio.w;
    let pan_x = u_cam.pan_z_srgb.x;
    let pan_y = u_cam.pan_z_srgb.y;
    let is_persp = u_cam.proj_misc.x > 0.5;
    let cam_dist = u_cam.proj_misc.y;

    let va = vec3<f32>(
        dot(u_cam.rot_row0.xyz, inst.a_pos),
        dot(u_cam.rot_row1.xyz, inst.a_pos),
        dot(u_cam.rot_row2.xyz, inst.a_pos),
    );
    let vb = vec3<f32>(
        dot(u_cam.rot_row0.xyz, inst.b_pos),
        dot(u_cam.rot_row1.xyz, inst.b_pos),
        dot(u_cam.rot_row2.xyz, inst.b_pos),
    );

    var ka = k_ortho;
    var kb = k_ortho;
    if (is_persp) {
        ka = k_ortho * (cam_dist / max(cam_dist - va.z, 0.5));
        kb = k_ortho * (cam_dist / max(cam_dist - vb.z, 0.5));
    }
    let k_mid = 0.5 * (ka + kb);

    var a_px = vec3<f32>(
        w * 0.5 + pan_x + va.x * ka + u_cam.jitter_sample.x,
        h * 0.5 + pan_y - va.y * ka + u_cam.jitter_sample.y,
        va.z * k_mid,
    );
    var b_px = vec3<f32>(
        w * 0.5 + pan_x + vb.x * kb + u_cam.jitter_sample.x,
        h * 0.5 + pan_y - vb.y * kb + u_cam.jitter_sample.y,
        vb.z * k_mid,
    );

    let dxy = b_px.xy - a_px.xy;
    let l2d = length(dxy);
    if (abs(inst.off_world) > 1e-5) {
        let vside = vec3<f32>(
            dot(u_cam.rot_row0.xyz, inst.side),
            dot(u_cam.rot_row1.xyz, inst.side),
            dot(u_cam.rot_row2.xyz, inst.side),
        );
        var perp = vec2<f32>(1.0, 0.0);
        if (l2d > 1e-3) {
            perp = vec2<f32>(-dxy.y / l2d, dxy.x / l2d);
        } else {
            let sl = length(vside.xy);
            if (sl > 1e-3) {
                perp = vec2<f32>(vside.x / sl, -vside.y / sl);
            }
        }
        if (perp.x * vside.x - perp.y * vside.y < 0.0) {
            perp = -perp;
        }
        let shift = perp * (inst.off_world * k_mid);
        a_px = vec3<f32>(a_px.xy + shift, a_px.z);
        b_px = vec3<f32>(b_px.xy + shift, b_px.z);
    }

    var half_px: f32;
    if ((inst.flags & 8u) != 0u) {
        half_px = max(inst.radius * ratio, inst.min_px_w * 0.5);
    } else {
        half_px = max(inst.radius * k_mid, inst.min_px_w * 0.5 * ratio);
    }
    let pad = half_px + 1.5;

    var dir2 = vec2<f32>(1.0, 0.0);
    if (l2d > 1e-3) {
        dir2 = dxy / l2d;
    }
    let perp2 = vec2<f32>(-dir2.y, dir2.x);

    let p0 = a_px.xy - dir2 * pad;
    let p1 = b_px.xy + dir2 * pad;
    let sx_sy = mix(p0, p1, corner.x) + perp2 * (corner.y * pad);

    let ndc_x = (sx_sy.x / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (sx_sy.y / h) * 2.0;

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.frag_px = sx_sy;
    out.a_px = a_px;
    out.b_px = b_px;
    out.half_px = half_px;
    out.color_a = unpack_u32_rgb(inst.color_a);
    out.color_b = unpack_u32_rgb(inst.color_b);
    out.flags = inst.flags;
    out.a_world = inst.a_pos;
    out.b_world = inst.b_pos;
    out.k_eff = k_mid;
    return out;
}

fn in_dative_dash(t: f32) -> bool {
    return (t >= 0.03 && t <= 0.11)
        || (t >= 0.17 && t <= 0.25)
        || (t >= 0.31 && t <= 0.39)
        || (t >= 0.46 && t <= 0.54)
        || (t >= 0.61 && t <= 0.69)
        || (t >= 0.75 && t <= 0.83)
        || (t >= 0.89 && t <= 0.97);
}

fn in_aromatic_dash(t: f32) -> bool {
    return (t >= 0.125 && t <= 0.275)
        || (t >= 0.400 && t <= 0.600)
        || (t >= 0.725 && t <= 0.875);
}

struct FsOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let d = in.b_px - in.a_px;
    let len3 = length(d);
    if (len3 < 1e-4) {
        discard;
    }
    let u = d / len3;
    let uxy2 = u.x * u.x + u.y * u.y;
    let uxy = sqrt(uxy2);
    let q = in.frag_px - in.a_px.xy;
    let is_cone = (in.flags & 32u) != 0u;
    let is_flat = (in.flags & 16u) != 0u;
    let dash_mode = in.flags & 3u;

    var pz: f32;
    var s_hit: f32;
    var d_perp: f32;
    var signed_perp = 0.0;
    var local_half = in.half_px;
    var is_cap = false;

    if (uxy > 1e-4) {
        signed_perp = (q.x * u.y - q.y * u.x) / uxy;
        d_perp = abs(signed_perp);
        let s_xy = q.x * u.x + q.y * u.y;
        if (is_cone) {
            let t_approx = clamp(s_xy / max(len3 * uxy2, 1e-4), 0.0, 1.0);
            local_half = max(in.half_px * (1.0 - t_approx), 0.2);
        }
        if (d_perp > local_half + 0.5) {
            discard;
        }
        let h_rad = sqrt(max(local_half * local_half - d_perp * d_perp, 0.0)) / uxy;
        let c_mid = u.z * s_xy / uxy2;
        let c_min = c_mid - h_rad;
        let c_max = c_mid + h_rad;
        if (abs(u.z) > 1e-4) {
            let z0 = -s_xy / u.z;
            let z1 = (len3 - s_xy) / u.z;
            let p_min = min(z0, z1);
            let p_max = max(z0, z1);
            let end_margin = min(c_max - p_min, p_max - c_min) * abs(u.z) * uxy;
            if (end_margin + 0.5 <= 0.0) {
                discard;
            }
            let qz = clamp(c_max, p_min, p_max);
            pz = in.a_px.z + qz;
            s_hit = s_xy + qz * u.z;
            is_cap = p_max < c_max;
        } else {
            let end_margin = min(s_xy, len3 - s_xy);
            if (end_margin + 0.5 <= 0.0) {
                discard;
            }
            pz = in.a_px.z + c_max;
            s_hit = s_xy;
        }
    } else {
        d_perp = length(q);
        if (d_perp > local_half + 0.5) {
            discard;
        }
        if (in.b_px.z >= in.a_px.z) {
            pz = in.b_px.z;
            s_hit = len3;
        } else {
            pz = in.a_px.z;
            s_hit = 0.0;
        }
        is_cap = true;
    }

    let t_axial = clamp(s_hit / len3, 0.0, 1.0);
    if (dash_mode == 1u && !in_dative_dash(t_axial)) {
        discard;
    }
    if (dash_mode == 2u && !in_aromatic_dash(t_axial)) {
        discard;
    }

    let mid = len3 * 0.5;
    var mix_t: f32;
    if (uxy > 1e-4) {
        mix_t = clamp((s_hit - mid) * uxy + 0.5, 0.0, 1.0);
    } else {
        mix_t = select(0.0, 1.0, s_hit >= mid);
    }
    let base_col = mix(in.color_a, in.color_b, mix_t);

    let sflags = u32(u_light.shadow_params.w);
    let use_shadows = (sflags & 1u) != 0u;
    let use_pbr = (sflags & 2u) != 0u;
    let hdr_out = (sflags & 4u) != 0u;

    var col: vec3<f32>;

    if (is_flat) {
        col = select(base_col, srgb_to_linear_vec(base_col), hdr_out || u_cam.pan_z_srgb.w > 0.5);
    } else if (!use_pbr) {
        if (is_cap) {
            col = base_col * 0.9;
        } else {
            let across = min(d_perp / max(local_half, 1e-4), 1.0);
            col = clamp(base_col * (1.15 - 0.55 * across * across), vec3<f32>(0.0), vec3<f32>(1.0));
        }
        if (!hdr_out && u_cam.pan_z_srgb.w > 0.5) {
            col = srgb_to_linear_vec(col);
        }
    } else {
        // Reconstruct true 3D view-space cylinder normal
        var n_view = vec3<f32>(0.0, 0.0, 1.0);
        if (!is_cap && uxy > 1e-4) {
            let perp_s = vec2<f32>(u.y / uxy, -u.x / uxy); // screen-space radial axis (+X right, +Y down)
            let radial_frac = clamp(signed_perp / max(local_half, 1e-4), -1.0, 1.0);
            let out_z = sqrt(max(1.0 - radial_frac * radial_frac, 0.0));
            // Convert screen perp (+Y down) into view space (+Y up)
            let n_xy = vec2<f32>(perp_s.x, -perp_s.y) * radial_frac;
            let u_view = vec3<f32>(u.x, -u.y, u.z);
            let n_raw = vec3<f32>(n_xy.x, n_xy.y, out_z);
            n_view = normalize(n_raw - u_view * dot(n_raw, u_view));
            if (n_view.z < 0.0) {
                n_view = -n_view;
            }
        }

        let mat_id = min((in.flags >> 8u) & 63u, 19u);
        let mat = u_light.mats[mat_id];
        let metallic = mat.p0.x;
        let rough = clamp(mat.p0.y, 0.04, 1.0);
        let clearcoat = mat.p0.z;
        let sheen = mat.p0.w;
        let transmission = mat.p1.x;
        let iridescence = mat.p1.w;
        let wrap_diff = mat.p2.x;
        let pat_scale = mat.p2.y;
        let pat_kind = u32(mat.p2.z);
        let cel_bands = mat.p2.w;
        let use_tint = mat.p3.w > 0.5;
        let unlit = mat.p4.x > 0.5;

        let n_world = normalize(
            u_cam.rot_row0.xyz * n_view.x +
            u_cam.rot_row1.xyz * n_view.y +
            u_cam.rot_row2.xyz * n_view.z
        );
        let p_world = mix(in.a_world, in.b_world, t_axial) + n_world * (local_half / max(in.k_eff, 1e-4));

        var albedo = srgb_to_linear_vec(select(base_col, mat.p3.rgb, use_tint));
        var eff_rough = rough;

        if (pat_kind == 1u) {
            let s = noise3(p_world * pat_scale * vec3<f32>(0.5, 4.0, 0.5));
            eff_rough = clamp(rough + (s - 0.5) * 0.14, 0.06, 0.95);
            albedo = albedo * (0.90 + 0.16 * s);
        } else if (pat_kind == 2u) {
            let q = p_world * pat_scale;
            let ring = 0.5 + 0.5 * sin((length(q.xz) * 3.8 + noise3(q) * 2.0) * 6.2831853);
            albedo = mix(albedo * vec3<f32>(0.42, 0.28, 0.18), mix(albedo, vec3<f32>(0.76, 0.52, 0.28), 0.55), pow(ring, 0.7));
        } else if (pat_kind == 3u) {
            let q = p_world * pat_scale;
            let vein = pow(1.0 - abs(sin((q.x + q.y * 0.7 + noise3(q * 2.0) * 2.4) * 3.14159)), 5.0);
            albedo = mix(mix(albedo, vec3<f32>(0.92, 0.91, 0.89), 0.45), albedo * 0.22, vein);
        }

        if (unlit) {
            col = albedo;
        } else {
            let v_dir = vec3<f32>(0.0, 0.0, 1.0);
            let ndotv = max(n_view.z, 0.001);
            let f0 = mix(vec3<f32>(0.04), albedo, metallic);
            let a_ggx = eff_rough * eff_rough;
            let a2 = a_ggx * a_ggx;

            var sh = 1.0;
            if (use_shadows) {
                sh = sample_shadow(p_world, n_world, in.clip_pos.xy);
            }

            var lo = vec3<f32>(0.0);
            for (var li = 0; li < 4; li = li + 1) {
                let l_int = u_light.light_col[li].w;
                if (l_int <= 0.001) {
                    continue;
                }
                let l_dir = normalize(u_light.light_dir[li].xyz);
                let l_col = u_light.light_col[li].rgb * l_int;
                var ndotl = max((dot(n_view, l_dir) + wrap_diff) / (1.0 + wrap_diff), 0.0);
                if (cel_bands > 0.5) {
                    ndotl = clamp((floor(ndotl * cel_bands) + 0.5) / cel_bands, 0.15, 1.0);
                }
                let shadow_factor = select(1.0, sh, li == 0);
                if (ndotl > 0.0001) {
                    let h_vec = normalize(l_dir + v_dir);
                    let ndoth = max(dot(n_view, h_vec), 0.0);
                    let vdoth = max(dot(v_dir, h_vec), 0.0);
                    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
                    let d_ggx = a2 / max(3.14159265 * denom * denom, 1e-5);
                    let k_g = (eff_rough + 1.0) * (eff_rough + 1.0) * 0.125;
                    let g = (ndotv / (ndotv * (1.0 - k_g) + k_g)) * (ndotl / (ndotl * (1.0 - k_g) + k_g));
                    let f_sch = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdoth, 5.0);
                    let spec = (d_ggx * g) * f_sch / max(4.0 * ndotv * ndotl, 0.001);
                    let kd = (vec3<f32>(1.0) - f_sch) * (1.0 - metallic) * (1.0 - transmission * 0.65);
                    var contrib = (kd * albedo / 3.14159265 + spec) * l_col * ndotl * shadow_factor;
                    if (clearcoat > 0.01) {
                        let cd = ndoth * ndoth * (0.0036 - 1.0) + 1.0;
                        contrib = contrib + l_col * (0.0036 / max(3.14159265 * cd * cd, 1e-5)) * 0.18 * clearcoat * ndotl * shadow_factor;
                    }
                    lo = lo + contrib;
                }
            }
            let hemi = mix(u_light.ambient_ground.rgb, u_light.ambient_sky.rgb, clamp(n_view.y * 0.5 + 0.5, 0.0, 1.0)) * u_light.ambient_sky.w;
            let env_spec = eval_studio_env(reflect(-v_dir, n_view), eff_rough);
            let fres = f0 + (max(vec3<f32>(1.0 - eff_rough), f0) - f0) * pow(1.0 - ndotv, 5.0);
            let kd_env = (vec3<f32>(1.0) - fres) * (1.0 - metallic) * (1.0 - transmission * 0.55);
            col = lo + kd_env * albedo * hemi + fres * env_spec;

            let grazing = pow(1.0 - ndotv, 3.0);
            if (sheen > 0.01) {
                col = col + mix(albedo, vec3<f32>(1.0), 0.45) * sheen * grazing * 0.65;
            }
            if (iridescence > 0.01) {
                let phase = (1.0 - ndotv) * 6.2831853;
                let iri = vec3<f32>(0.5 + 0.5 * cos(phase), 0.5 + 0.5 * cos(phase + 2.094), 0.5 + 0.5 * cos(phase + 4.188));
                col = col + iri * iridescence * grazing * 0.55;
            }
            if (transmission > 0.01) {
                col = mix(albedo * 0.55 + env_spec * 0.35, env_spec * 1.15 + albedo * 0.25, pow(1.0 - ndotv, 2.5));
            }
        }

        if (!hdr_out) {
            col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
            col = clamp(col, vec3<f32>(0.0), vec3<f32>(1.0));
            if (u_cam.pan_z_srgb.w < 0.5) {
                col = pow(col, vec3<f32>(1.0 / 2.2));
            }
        }
    }

    let k = max(in.k_eff, 1e-5);
    let z_range = u_cam.pan_z_srgb.z;
    let depth = clamp(0.5 - (pz / k) / z_range, 0.0001, 0.9999);

    var out: FsOut;
    out.color = vec4<f32>(col, 1.0);
    out.depth = depth;
    return out;
}
