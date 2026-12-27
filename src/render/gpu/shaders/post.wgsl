// HDR post-processing & presentation shader:
// - Pass A (`fs_post`): Background (Solid / VerticalGradient / RadialVignette / Transparent),
//   depth-based 12-tap SSAO, exposure + ACES filmic tone mapping on 3D scene radiance only
//   (keeping the selected background color exact), depth-cue fog, and scene outlines -> accum buffer.
// - Pass B (`fs_present`): FXAA (on single-sample interactive frames) and optional sRGB gamma
//   encoding for non-sRGB swapchains.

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

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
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
    let exposure = max(u_post.bg1.w, 0.05);

    let scene = textureLoad(t_color, px, 0);
    let d0 = textureLoad(t_depth, px, 0);
    let bg_srgb = eval_bg(in.uv, false);

    if (d0 >= 0.9999 && scene.a <= 0.001) {
        return bg_srgb;
    }

    var rgb = scene.rgb;
    var alpha = scene.a;

    if (use_pbr) {
        let bg = eval_bg(in.uv, true);
        // 1. Depth-based 12-tap Vogel-disk Screen-Space Ambient Occlusion (in linear HDR space)
        if (use_ao && d0 < 0.9999) {
            let vz0 = depth_to_vz(d0);
            let k = max(u_post.view.w, 1.0);
            let ratio = max(u_post.misc.w, 1.0);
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

        // Apply exposure & ACES filmic tone mapping ONLY to the 3D scene radiance,
        // keeping the selected background color (e.g. pure White #FFFFFF) exact and un-darkened.
        if (alpha < 0.999) {
            let unpremul = rgb / max(alpha, 1e-4);
            let mapped = aces_tonemap(max(unpremul, vec3<f32>(0.0)) * exposure);
            rgb = mapped * alpha + bg.rgb * (1.0 - alpha);
            alpha = max(alpha, bg.a);
        } else {
            rgb = aces_tonemap(max(rgb, vec3<f32>(0.0)) * exposure);
        }

        if (d0 < 0.9999) {
            let vz0 = depth_to_vz(d0);
            let k = max(u_post.view.w, 1.0);

            // 2. Depth cue (atmospheric fog toward exact background color for back atoms)
            if (use_depth_cue) {
                let strength = clamp(u_post.misc.x, 0.0, 1.0);
                let fog_span = max(u_post.view.z * 0.28, 4.0);
                let back_dist = clamp((-vz0) / fog_span + 0.15, 0.0, 1.0);
                let fog_f = clamp(back_dist * strength * 0.85, 0.0, 0.88);
                rgb = mix(rgb, bg.rgb, fog_f);
            }

            // 3. Smooth slope-aware silhouette & depth-discontinuity outlines
            if (use_outlines) {
                let width = clamp(u_post.outline.w, 0.5, 4.5);
                let rad = clamp(i32(ceil(width + 0.5)), 1, 5);
                let max_d = width + 0.75;
                let thresh_ang = max(0.45, 7.5 / k);

                let dl = load_depth_clamped(px + vec2<i32>(-1,  0), dims);
                let dr = load_depth_clamped(px + vec2<i32>( 1,  0), dims);
                let du = load_depth_clamped(px + vec2<i32>( 0, -1), dims);
                let dd = load_depth_clamped(px + vec2<i32>( 0,  1), dims);
                var sx = 0.0;
                var sy = 0.0;
                if (dl < 0.9999 && dr < 0.9999) {
                    sx = min(abs(vz0 - depth_to_vz(dl)), abs(depth_to_vz(dr) - vz0));
                }
                if (du < 0.9999 && dd < 0.9999) {
                    sy = min(abs(vz0 - depth_to_vz(du)), abs(depth_to_vz(dd) - vz0));
                }
                let slope_ang = sqrt(sx * sx + sy * sy);

                var min_d = 100.0;
                for (var dy = -5; dy <= 5; dy = dy + 1) {
                    if (abs(dy) > rad) {
                        continue;
                    }
                    for (var dx = -5; dx <= 5; dx = dx + 1) {
                        if (abs(dx) > rad || (dx == 0 && dy == 0)) {
                            continue;
                        }
                        let dist = sqrt(f32(dx * dx + dy * dy));
                        if (dist > max_d || dist >= min_d) {
                            continue;
                        }
                        let ds = load_depth_clamped(px + vec2<i32>(dx, dy), dims);
                        if (ds >= 0.9999) {
                            min_d = dist;
                        } else {
                            let dz = vz0 - depth_to_vz(ds);
                            let slope_thresh = max(thresh_ang, dist * slope_ang * 1.85 + thresh_ang * 0.5);
                            if (dz > slope_thresh) {
                                min_d = dist;
                            }
                        }
                    }
                }
                let cov = clamp(width + 0.5 - min_d, 0.0, 1.0);
                let edge = cov * cov * (3.0 - 2.0 * cov);
                if (edge > 0.01) {
                    let oc = srgb_to_linear_vec(u_post.outline.rgb);
                    rgb = mix(rgb, oc, clamp(edge * 0.85, 0.0, 1.0));
                }
            }
        }

        // Always output perceptual sRGB [0..1] into the 16-bit float post/accum buffer so
        // post-tonemap Headlight surfaces, RGSS sample accumulation, and FXAA behave identically.
        rgb = linear_to_srgb_vec(rgb);
    } else if (alpha < 0.999) {
        // Legacy Headlight mode: composite transparent scene edges over sRGB background
        rgb = rgb + bg_srgb.rgb * (1.0 - alpha);
        alpha = max(alpha, bg_srgb.a);
    }

    return vec4<f32>(rgb, alpha);
}

@fragment
fn fs_blit(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(i32(u_post.view.x), i32(u_post.view.y));
    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
    return load_color_clamped(px, dims);
}

fn fxaa_luma(c: vec3<f32>) -> f32 {
    let cl = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return dot(cl, vec3<f32>(0.299, 0.587, 0.114));
}

fn load_luma(p: vec2<i32>, dims: vec2<i32>) -> f32 {
    return fxaa_luma(load_color_clamped(p, dims).rgb);
}

@fragment
fn fs_present(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(i32(u_post.view.x), i32(u_post.view.y));
    let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
    let flags = u32(u_post.misc.z + 0.5);
    let target_is_srgb = (flags & 16u) != 0u;
    let use_fxaa = (flags & 32u) != 0u;

    let center_raw = load_color_clamped(px, dims);
    var col = clamp(center_raw.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    var out_a = clamp(center_raw.a, 0.0, 1.0);

    // Contour-tracing FXAA 3.11 on single-sample frames (active in both Headlight and PBR modes)
    if (use_fxaa) {
        let l_m = fxaa_luma(col);
        let l_n = load_luma(px + vec2<i32>( 0, -1), dims);
        let l_s = load_luma(px + vec2<i32>( 0,  1), dims);
        let l_w = load_luma(px + vec2<i32>(-1,  0), dims);
        let l_e = load_luma(px + vec2<i32>( 1,  0), dims);

        let l_min = min(l_m, min(min(l_n, l_s), min(l_w, l_e)));
        let l_max = max(l_m, max(max(l_n, l_s), max(l_w, l_e)));
        let l_range = l_max - l_min;

        if (l_range >= max(0.0312, l_max * 0.125)) {
            let l_nw = load_luma(px + vec2<i32>(-1, -1), dims);
            let l_ne = load_luma(px + vec2<i32>( 1, -1), dims);
            let l_sw = load_luma(px + vec2<i32>(-1,  1), dims);
            let l_se = load_luma(px + vec2<i32>( 1,  1), dims);

            let edge_h = abs((l_nw + l_ne) - 2.0 * l_n)
                + 2.0 * abs((l_w + l_e) - 2.0 * l_m)
                + abs((l_sw + l_se) - 2.0 * l_s);
            let edge_v = abs((l_nw + l_sw) - 2.0 * l_w)
                + 2.0 * abs((l_n + l_s) - 2.0 * l_m)
                + abs((l_ne + l_se) - 2.0 * l_e);
            let is_horiz = edge_h >= edge_v;

            let l_pos = select(l_e, l_s, is_horiz);
            let l_neg = select(l_w, l_n, is_horiz);
            let g_pos = abs(l_pos - l_m);
            let g_neg = abs(l_neg - l_m);
            let is_neg_steeper = g_neg >= g_pos;

            let grad_scaled = 0.25 * max(g_pos, g_neg);
            let l_edge_avg = 0.5 * (l_m + select(l_pos, l_neg, is_neg_steeper));
            let perp = select(
                vec2<i32>(select(1, -1, is_neg_steeper), 0),
                vec2<i32>(0, select(1, -1, is_neg_steeper)),
                is_horiz,
            );
            let tang = select(vec2<i32>(0, 1), vec2<i32>(1, 0), is_horiz);

            var steps = array<i32, 10>(1, 1, 1, 1, 1, 2, 2, 2, 4, 4);
            var off_n = 0;
            var off_p = 0;
            var done_n = false;
            var done_p = false;
            var end_n = 0.0;
            var end_p = 0.0;
            for (var i = 0; i < 10; i = i + 1) {
                let st = steps[i];
                if (!done_n) {
                    off_n = off_n + st;
                    let pn = px - tang * off_n;
                    end_n = 0.5 * (load_luma(pn, dims) + load_luma(pn + perp, dims)) - l_edge_avg;
                    done_n = abs(end_n) >= grad_scaled;
                }
                if (!done_p) {
                    off_p = off_p + st;
                    let pp = px + tang * off_p;
                    end_p = 0.5 * (load_luma(pp, dims) + load_luma(pp + perp, dims)) - l_edge_avg;
                    done_p = abs(end_p) >= grad_scaled;
                }
                if (done_n && done_p) {
                    break;
                }
            }

            let dist_n = max(f32(off_n) - 0.5, 0.5);
            let dist_p = max(f32(off_p) - 0.5, 0.5);
            let span = max(dist_n + dist_p, 1.0);
            let near_n = dist_n < dist_p;
            let dist_min = min(dist_n, dist_p);
            let l_m_lt_avg = l_m < l_edge_avg;
            let good_span = select((end_p < 0.0) != l_m_lt_avg, (end_n < 0.0) != l_m_lt_avg, near_n);
            let edge_blend = select(0.0, max(0.5 - dist_min / span, 0.0), good_span);

            let l_avg_3x3 = (2.0 * (l_n + l_s + l_w + l_e) + (l_nw + l_ne + l_sw + l_se)) / 12.0;
            let subpix_a = clamp(abs(l_avg_3x3 - l_m) / max(l_range, 1e-4), 0.0, 1.0);
            let subpix_b = (-2.0 * subpix_a + 3.0) * subpix_a * subpix_a;
            let subpix_blend = subpix_b * subpix_b * 0.75;

            let final_blend = max(edge_blend, subpix_blend);
            if (final_blend > 0.001) {
                let nb = load_color_clamped(px + perp, dims);
                col = mix(col, clamp(nb.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), final_blend);
                out_a = mix(out_a, clamp(nb.a, 0.0, 1.0), final_blend);
            }
        }
    }

    // `hdr_accum` always stores perceptual sRGB [0..1]: convert to linear only for sRGB swapchains.
    if (target_is_srgb) {
        col = srgb_to_linear_vec(col);
    }

    return vec4<f32>(col, out_a);
}
