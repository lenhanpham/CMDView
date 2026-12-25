// HDR post-processing & presentation shader:
// - Pass A (`fs_post`): Background (Solid / VerticalGradient / RadialVignette / Transparent),
//   depth-based 12-tap SSAO, depth-cue fog, and depth-discontinuity scene outlines -> accum buffer.
// - Pass B (`fs_present`): Exposure, ACES filmic tone mapping (in PBR mode), FXAA (on single-sample
//   interactive frames), and optional sRGB gamma encoding for non-sRGB swapchains.

struct PostUniform {
    // [width, height, z_range_ang, k_px_per_ang]
    view: vec4<f32>,
    // [bg_r, bg_g, bg_b, bg_mode] (0=solid, 1=vgrad, 2=vignette, 3=transparent)
    bg0: vec4<f32>,
    // [bg2_r, bg2_g, bg2_b, exposure]
    bg1: vec4<f32>,
    // [outline_r, outline_g, outline_b, outline_width_px]
    outline: vec4<f32>,
    // [depth_cue_strength, sample_index, flags_mask, ratio]
    // flags: bit0=use_pbr, bit1=ao, bit2=outlines, bit3=depth_cue, bit4=target_is_srgb, bit5=fxaa
    misc: vec4<f32>,
};

@group(0) @binding(0)
var t_color: texture_2d<f32>;

@group(0) @binding(1)
var t_depth: texture_depth_2d;

@group(0) @binding(2)
var<uniform> u_post: PostUniform;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var uv = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uv[vid];
    return out;
}

fn srgb_to_linear_vec(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn linear_to_srgb_vec(c: vec3<f32>) -> vec3<f32> {
    let cl = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = cl * 12.92;
    let hi = 1.055 * pow(cl, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, cl <= vec3<f32>(0.0031308));
}

fn eval_bg(uv: vec2<f32>, linear_out: bool) -> vec4<f32> {
    let mode = u32(u_post.bg0.w + 0.5);
    if (mode == 3u) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    var c0 = u_post.bg0.rgb;
    var c1 = u_post.bg1.rgb;
    var rgb = c0;
    if (mode == 1u) {
        rgb = mix(c0, c1, clamp(uv.y, 0.0, 1.0));
    } else if (mode == 2u) {
        let d = length((uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.5, 1.5));
        rgb = mix(c0, c1, clamp(d * d, 0.0, 1.0));
    }
    if (linear_out) {
        rgb = srgb_to_linear_vec(rgb);
    }
    return vec4<f32>(rgb, 1.0);
}

fn load_depth_clamped(p: vec2<i32>, dims: vec2<i32>) -> f32 {
    let c = clamp(p, vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
    return textureLoad(t_depth, c, 0);
}

fn load_color_clamped(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    let c = clamp(p, vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
    return textureLoad(t_color, c, 0);
}

fn depth_to_vz(d: f32) -> f32 {
    return (0.5 - d) * u_post.view.z;
}

@fragment
fn fs_post(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(i32(u_post.view.x), i32(u_post.view.y));
    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
    let flags = u32(u_post.misc.z + 0.5);
    let use_pbr = (flags & 1u) != 0u;
    let use_ao = (flags & 2u) != 0u;
    let use_outlines = (flags & 4u) != 0u;
    let use_depth_cue = (flags & 8u) != 0u;

    let scene = textureLoad(t_color, px, 0);
    let d0 = textureLoad(t_depth, px, 0);
    let bg = eval_bg(in.uv, use_pbr);

    if (d0 >= 0.9999 && scene.a <= 0.001) {
        return bg;
    }

    var rgb = scene.rgb;
    var alpha = scene.a;
    // Composite transparent scene edges over background if alpha < 1
    if (alpha < 0.999) {
        rgb = rgb + bg.rgb * (1.0 - alpha);
        alpha = max(alpha, bg.a);
    }

    if (use_pbr && d0 < 0.9999) {
        let vz0 = depth_to_vz(d0);
        let k = max(u_post.view.w, 1.0);
        let ratio = max(u_post.misc.w, 1.0);

        // 1. Depth-based 12-tap Vogel-disk Screen-Space Ambient Occlusion
        if (use_ao) {
            let rad_ang = 1.65;
            let rad_px = clamp(rad_ang * k, 4.0 * ratio, 42.0 * ratio);
            let sample_idx = u_post.misc.y;
            let rot = fract(sin(dot(in.pos.xy, vec2<f32>(12.9898, 78.233)) + sample_idx * 2.39996) * 43758.5453) * 6.2831853;
            var occ = 0.0;
            var weight_sum = 0.0;
            for (var i = 0; i < 12; i = i + 1) {
                let fi = f32(i) + 0.5;
                let r_frac = sqrt(fi / 12.0);
                let theta = fi * 2.3999632 + rot;
                let off = vec2<i32>(round(vec2<f32>(cos(theta), sin(theta)) * (r_frac * rad_px)));
                let ds = load_depth_clamped(px + off, dims);
                if (ds < 0.9999) {
                    let dz = depth_to_vz(ds) - vz0;
                    let dist_xy = (r_frac * rad_px) / k;
                    let range_w = smoothstep(rad_ang * 1.4, 0.0, abs(dz));
                    if (dz > 0.08) {
                        let angle_occ = dz / sqrt(dz * dz + dist_xy * dist_xy + 0.05);
                        occ = occ + angle_occ * range_w;
                    }
                    weight_sum = weight_sum + 1.0;
                } else {
                    weight_sum = weight_sum + 0.5;
                }
            }
            let ao = clamp(1.0 - (occ / max(weight_sum, 1.0)) * 1.15, 0.28, 1.0);
            rgb = rgb * ao;
        }

        // 2. Depth cue (atmospheric fog toward background for back atoms)
        if (use_depth_cue) {
            let strength = clamp(u_post.misc.x, 0.0, 1.0);
            let fog_span = max(u_post.view.z * 0.28, 4.0);
            let back_dist = clamp((-vz0) / fog_span + 0.15, 0.0, 1.0);
            let fog_f = clamp(back_dist * strength * 0.85, 0.0, 0.88);
            rgb = mix(rgb, bg.rgb, fog_f);
        }

        // 3. Silhouette & depth-discontinuity outlines
        if (use_outlines) {
            let ow = max(i32(round(u_post.outline.w)), 1);
            let thresh_ang = max(0.45, 7.5 / k);
            var edge = 0.0;
            var dirs = array<vec2<i32>, 8>(
                vec2<i32>( 1,  0), vec2<i32>(-1,  0),
                vec2<i32>( 0,  1), vec2<i32>( 0, -1),
                vec2<i32>( 1,  1), vec2<i32>(-1,  1),
                vec2<i32>( 1, -1), vec2<i32>(-1, -1),
            );
            for (var i = 0; i < 8; i = i + 1) {
                let ds = load_depth_clamped(px + dirs[i] * ow, dims);
                if (ds >= 0.9999) {
                    edge = 1.0;
                } else {
                    let dz = vz0 - depth_to_vz(ds);
                    if (dz > thresh_ang) {
                        edge = max(edge, smoothstep(thresh_ang, thresh_ang * 1.8, dz));
                    }
                }
            }
            if (edge > 0.01) {
                let oc = srgb_to_linear_vec(u_post.outline.rgb);
                rgb = mix(rgb, oc, clamp(edge * 0.88, 0.0, 1.0));
            }
        }
    }

    return vec4<f32>(rgb, alpha);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn luma_of(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

fn map_pixel(c: vec3<f32>, use_pbr: bool, exposure: f32) -> vec3<f32> {
    if (use_pbr) {
        return aces_tonemap(max(c, vec3<f32>(0.0)) * exposure);
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_present(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(i32(u_post.view.x), i32(u_post.view.y));
    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
    let flags = u32(u_post.misc.z + 0.5);
    let use_pbr = (flags & 1u) != 0u;
    let target_is_srgb = (flags & 16u) != 0u;
    let use_fxaa = (flags & 32u) != 0u;
    let exposure = max(u_post.bg1.w, 0.05);

    let center_raw = load_color_clamped(px, dims);
    var col = map_pixel(center_raw.rgb, use_pbr, exposure);

    // Lightweight luma-adaptive edge smoothing on single-sample PBR interactive frames
    if (use_pbr && use_fxaa) {
        let c_n = map_pixel(load_color_clamped(px + vec2<i32>(0, -1), dims).rgb, true, exposure);
        let c_s = map_pixel(load_color_clamped(px + vec2<i32>(0,  1), dims).rgb, true, exposure);
        let c_w = map_pixel(load_color_clamped(px + vec2<i32>(-1, 0), dims).rgb, true, exposure);
        let c_e = map_pixel(load_color_clamped(px + vec2<i32>( 1, 0), dims).rgb, true, exposure);

        let l_c = luma_of(linear_to_srgb_vec(col));
        let l_n = luma_of(linear_to_srgb_vec(c_n));
        let l_s = luma_of(linear_to_srgb_vec(c_s));
        let l_w = luma_of(linear_to_srgb_vec(c_w));
        let l_e = luma_of(linear_to_srgb_vec(c_e));

        let l_min = min(l_c, min(min(l_n, l_s), min(l_w, l_e)));
        let l_max = max(l_c, max(max(l_n, l_s), max(l_w, l_e)));
        let contrast = l_max - l_min;
        if (contrast > max(0.06, l_max * 0.14)) {
            let avg = (c_n + c_s + c_w + c_e) * 0.25;
            let l_avg = (l_n + l_s + l_w + l_e) * 0.25;
            let subpix = clamp(abs(l_avg - l_c) / max(contrast, 1e-4), 0.0, 1.0);
            let blend = subpix * subpix * 0.42;
            col = mix(col, avg, blend);
        }
    }

    // Encode for the swapchain format:
    // - In PBR mode, `col` is linear [0..1]: convert to sRGB only if swapchain is non-sRGB.
    // - In legacy Headlight mode, `col` is already sRGB [0..1]: convert to linear only if swapchain IS sRGB.
    if (use_pbr) {
        if (!target_is_srgb) {
            col = linear_to_srgb_vec(col);
        }
    } else if (target_is_srgb) {
        col = srgb_to_linear_vec(col);
    }

    return vec4<f32>(col, center_raw.a);
}
