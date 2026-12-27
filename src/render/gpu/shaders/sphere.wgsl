// Ray-cast 3D sphere impostor shader:
// - Orthographic AND Perspective projection with Halton subpixel jitter
// - Exact frag_depth in shared linear view depth
// - Legacy Headlight mode (1:1 CPU parity) AND full PBR mode:
//   GGX metallic-roughness, clearcoat, velvet sheen, pearl iridescence, wrapped diffuse (candy),
//   anisotropic brushed metal, glass Fresnel, cel bands, unlit flat, 3D object-space procedural
//   Wood / Marble / Brushed patterns, analytic studio/sky environment IBL, 4-light rig, and PCF soft shadows.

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
    // [metallic, roughness, clearcoat, sheen]
    p0: vec4<f32>,
    // [transmission, ior, anisotropy, iridescence]
    p1: vec4<f32>,
    // [wrap_diffuse, pattern_scale, pattern_kind, cel_bands]
    p2: vec4<f32>,
    // [tint_r, tint_g, tint_b, use_tint]
    p3: vec4<f32>,
    // [unlit, 0, 0, 0]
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
    // [shadow_extent, shadow_z_range, shadow_softness, flags_mask] (bit 0: shadows, bit 1: use_pbr, bit 2: hdr_output)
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
    @location(0) pos: vec3<f32>,
    @location(1) radius: f32,
    @location(2) color: vec3<f32>,
    @location(3) flags: u32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) @interpolate(flat) r_px: f32,
    @location(2) @interpolate(flat) vc: vec3<f32>,
    @location(3) @interpolate(flat) r_world: f32,
    @location(4) @interpolate(flat) color: vec3<f32>,
    @location(5) @interpolate(flat) flags: u32,
    @location(6) @interpolate(flat) world_pos: vec3<f32>,
};

fn srgb_to_linear_vec(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn hash3(p: vec3<f32>) -> f32 {
    let h = dot(p, vec3<f32>(127.1, 311.7, 74.7));
    return fract(sin(h) * 43758.5453123);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash3(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash3(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash3(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash3(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash3(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash3(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash3(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash3(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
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

fn eval_studio_env(dir: vec3<f32>, rough: f32) -> vec3<f32> {
    let sky = u_light.ambient_sky.rgb;
    let gnd = u_light.ambient_ground.rgb;
    let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    var env = mix(gnd * 0.55, sky * 0.95, t);
    // Crisp studio softbox strips for glossy/metal/chrome reflections
    let box_sharp = mix(28.0, 2.5, rough * rough);
    let sb1 = pow(max(dot(dir, normalize(vec3<f32>(-0.45, 0.72, 0.52))), 0.0), box_sharp);
    let sb2 = pow(max(dot(dir, normalize(vec3<f32>(0.68, 0.35, 0.64))), 0.0), box_sharp * 0.7);
    let horizon = exp(-abs(dir.y) * mix(9.0, 2.0, rough));
    env = env + vec3<f32>(1.0, 0.98, 0.95) * (sb1 * 1.45 + sb2 * 0.75) + sky * horizon * 0.28;
    return env * u_light.ambient_ground.w;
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
    let ref_z = clamp(0.5 - lz / zr - 0.0022, 0.0001, 0.9999);
    if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99) {
        return 1.0;
    }
    // 8-tap rotated Poisson PCF for soft contact shadows
    let ang = fract(sin(dot(frag_xy, vec2<f32>(12.9898, 78.233)) + u_cam.jitter_sample.z * 1.618) * 43758.5453) * 6.2831853;
    let ca = cos(ang);
    let sa = sin(ang);
    let rad = (0.0009 + softness * 0.0038);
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

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: VsIn) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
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

    let vx = dot(u_cam.rot_row0.xyz, inst.pos);
    let vy = dot(u_cam.rot_row1.xyz, inst.pos);
    let vz = dot(u_cam.rot_row2.xyz, inst.pos);

    var k = k_ortho;
    if (is_persp) {
        let dist_z = max(cam_dist - vz, 0.5);
        k = k_ortho * (cam_dist / dist_z);
    }

    var r_px = inst.radius * k;
    if ((inst.flags & 4u) != 0u) {
        r_px = max(r_px, 0.5 * ratio);
    }
    if ((inst.flags & 8u) != 0u) {
        r_px = max(1.4 * ratio, 1.0);
    }
    let r_world = r_px / max(k, 1e-5);

    let pad = r_px + 1.0;
    let cx = w * 0.5 + pan_x + vx * k + u_cam.jitter_sample.x;
    let cy = h * 0.5 + pan_y - vy * k + u_cam.jitter_sample.y;
    let sx = cx + corner.x * pad;
    let sy = cy - corner.y * pad;

    let ndc_x = (sx / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (sy / h) * 2.0;

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.local_px = vec2<f32>(corner.x * pad, -corner.y * pad);
    out.r_px = r_px;
    out.vc = vec3<f32>(vx, vy, vz);
    out.r_world = r_world;
    out.color = inst.color;
    out.flags = inst.flags;
    out.world_pos = inst.pos;
    return out;
}

struct FsOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main(in: VsOut) -> FsOut {
    if (in.r_px < 0.001) {
        discard;
    }
    let d2 = dot(in.local_px, in.local_px);
    let d = sqrt(d2);
    if (d > max(in.r_px, 0.5)) {
        discard;
    }

    let k_ortho = max(u_cam.viewport_k_ratio.z, 1e-5);
    let ratio = u_cam.viewport_k_ratio.w;
    let z_range = u_cam.pan_z_srgb.z;
    let inv_r = 1.0 / max(in.r_px, 1e-4);

    let nx = in.local_px.x * inv_r;
    let ny = -in.local_px.y * inv_r;
    let nz = sqrt(max(1.0 - nx * nx - ny * ny, 0.0));
    let n_view = normalize(vec3<f32>(nx, ny, nz));

    let v_hit_z = in.vc.z + in.r_world * nz;
    let depth = clamp(0.5 - v_hit_z / z_range, 0.0001, 0.9999);

    let sflags = u32(u_light.shadow_params.w);
    let use_shadows = (sflags & 1u) != 0u;
    let use_pbr = (sflags & 2u) != 0u;
    let hdr_out = (sflags & 4u) != 0u;
    let surface_use_rig = (sflags & 8u) != 0u;

    let picked = (in.flags & 1u) != 0u;
    let outlined = (in.flags & 2u) != 0u;
    let is_dot = (in.flags & 8u) != 0u;
    let shade_pbr = select(use_pbr, surface_use_rig, is_dot);

    var col: vec3<f32>;

    if (!shade_pbr) {
        // Legacy Headlight fast path (exact CPU parity)
        let hx = in.local_px.x * inv_r + 0.35;
        let hy = in.local_px.y * inv_r + 0.35;
        let light = hx * hx + hy * hy;
        let gloss = max(1.0 - light * 6.0, 0.0);
        let factor = max(1.25 - 0.4 * light, 0.55) + 0.5 * gloss * gloss;
        col = clamp(in.color * factor, vec3<f32>(0.0), vec3<f32>(1.0));
        var rim = 0.0;
        if (picked) {
            rim = 3.0 * ratio;
        } else if (outlined) {
            rim = 1.2 * ratio;
        }
        if (rim > 0.0) {
            let edge = clamp(d - (in.r_px - rim) + 0.5, 0.0, 1.0);
            if (edge > 0.0) {
                let rim_col = select(in.color * 0.45, vec3<f32>(0.9607843, 0.61960787, 0.043137256), picked);
                col = mix(col, rim_col, edge);
            }
        }
        if (!hdr_out && u_cam.pan_z_srgb.w > 0.5) {
            col = srgb_to_linear_vec(col);
        }
    } else {
        // Full PBR metallic-roughness + clearcoat + sheen + iridescence + procedural Wood/Marble/Brushed + shadows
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

        // Reconstruct object-space surface point (world coords) so procedural textures rotate rigidly with molecule
        let n_world = normalize(
            u_cam.rot_row0.xyz * n_view.x +
            u_cam.rot_row1.xyz * n_view.y +
            u_cam.rot_row2.xyz * n_view.z
        );
        let p_world = in.world_pos + n_world * in.r_world;

        var albedo = srgb_to_linear_vec(select(in.color, mat.p3.rgb, use_tint));
        var eff_rough = rough;

        if (pat_kind == 1u) {
            // Brushed metal micro-streaks in object space
            let streak = noise3(vec3<f32>(p_world.x * pat_scale * 0.4, p_world.y * pat_scale * 5.0, p_world.z * pat_scale * 0.4));
            eff_rough = clamp(rough + (streak - 0.5) * 0.16, 0.06, 0.95);
            albedo = albedo * (0.90 + 0.18 * streak);
        } else if (pat_kind == 2u) {
            // 3D Procedural Wood (rings + fine grain)
            let q = p_world * pat_scale;
            let grain = fbm3(q * vec3<f32>(1.0, 0.25, 1.0));
            let ring_dist = length(q.xz) * 3.8 + grain * 2.4;
            let ring = 0.5 + 0.5 * sin(ring_dist * 6.2831853);
            let dark_wood = albedo * vec3<f32>(0.42, 0.28, 0.18);
            let light_wood = mix(albedo, vec3<f32>(0.76, 0.52, 0.28), 0.55);
            albedo = mix(dark_wood, light_wood, pow(ring, 0.7));
            eff_rough = clamp(rough + (1.0 - ring) * 0.15, 0.15, 0.95);
        } else if (pat_kind == 3u) {
            // 3D Procedural Marble veins
            let q = p_world * pat_scale;
            let turb = fbm3(q * 2.2);
            let vein = abs(sin((q.x + q.y * 0.7 + turb * 2.8) * 3.14159));
            let vein_mask = pow(1.0 - vein, 5.0);
            albedo = mix(mix(albedo, vec3<f32>(0.92, 0.91, 0.89), 0.45), albedo * 0.22, vein_mask);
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
                let raw_ndotl = dot(n_view, l_dir);
                var ndotl = max((raw_ndotl + wrap_diff) / (1.0 + wrap_diff), 0.0);
                if (cel_bands > 0.5) {
                    ndotl = clamp((floor(ndotl * cel_bands) + 0.5) / cel_bands, 0.15, 1.0);
                }
                let shadow_factor = select(1.0, sh, li == 0);
                if (ndotl > 0.0001) {
                    let h_vec = normalize(l_dir + v_dir);
                    let ndoth = max(dot(n_view, h_vec), 0.0);
                    let vdoth = max(dot(v_dir, h_vec), 0.0);
                    // GGX NDF
                    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
                    let d_ggx = a2 / max(3.14159265 * denom * denom, 1e-5);
                    // Schlick-GGX geometry
                    let k_g = (eff_rough + 1.0) * (eff_rough + 1.0) * 0.125;
                    let g1v = ndotv / (ndotv * (1.0 - k_g) + k_g);
                    let g1l = ndotl / (ndotl * (1.0 - k_g) + k_g);
                    let f_sch = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdoth, 5.0);
                    let spec = (d_ggx * g1v * g1l) * f_sch / max(4.0 * ndotv * ndotl, 0.001);
                    let kd = (vec3<f32>(1.0) - f_sch) * (1.0 - metallic) * (1.0 - transmission * 0.65);
                    var contrib = (kd * albedo / 3.14159265 + spec) * l_col * ndotl * shadow_factor;
                    // Clearcoat lobe
                    if (clearcoat > 0.01) {
                        let cc_a2 = 0.0036;
                        let cd = ndoth * ndoth * (cc_a2 - 1.0) + 1.0;
                        let cc_spec = (cc_a2 / max(3.14159265 * cd * cd, 1e-5)) * 0.18 * clearcoat;
                        contrib = contrib + l_col * cc_spec * ndotl * shadow_factor;
                    }
                    lo = lo + contrib;
                }
            }

            // Analytic hemisphere ambient + studio reflection IBL
            let hemi_t = clamp(n_view.y * 0.5 + 0.5, 0.0, 1.0);
            let hemi = mix(u_light.ambient_ground.rgb, u_light.ambient_sky.rgb, hemi_t) * u_light.ambient_sky.w;
            let refl_dir = reflect(-v_dir, n_view);
            let env_spec = eval_studio_env(refl_dir, eff_rough);
            let fres = f0 + (max(vec3<f32>(1.0 - eff_rough), f0) - f0) * pow(1.0 - ndotv, 5.0);
            let kd_env = (vec3<f32>(1.0) - fres) * (1.0 - metallic) * (1.0 - transmission * 0.55);

            col = lo + kd_env * albedo * hemi + fres * env_spec;

            // Velvet sheen & pearl iridescence
            let grazing = pow(1.0 - ndotv, 3.0);
            if (sheen > 0.01) {
                col = col + mix(albedo, vec3<f32>(1.0), 0.45) * sheen * grazing * 0.65;
            }
            if (iridescence > 0.01) {
                let phase = (1.0 - ndotv) * 6.2831853;
                let iri = vec3<f32>(0.5 + 0.5 * cos(phase), 0.5 + 0.5 * cos(phase + 2.094), 0.5 + 0.5 * cos(phase + 4.188));
                col = col + iri * iridescence * grazing * 0.55;
            }
            // Glass Fresnel edge glow & bright interior tint
            if (transmission > 0.01) {
                let glass_f = pow(1.0 - ndotv, 2.5);
                col = mix(albedo * 0.55 + env_spec * 0.35, env_spec * 1.15 + albedo * 0.25, glass_f);
            }
        }

        // Picked atom highlight rim (amber #f59e0b in linear space)
        if (picked) {
            let rim = 3.0 * ratio;
            let edge = clamp(d - (in.r_px - rim) + 0.5, 0.0, 1.0);
            if (edge > 0.0) {
                col = mix(col, vec3<f32>(0.913, 0.342, 0.003), edge);
            }
        }

        if (!hdr_out) {
            // Simple filmic tone map + optional gamma for Tier B direct swapchain output
            col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
            col = clamp(col, vec3<f32>(0.0), vec3<f32>(1.0));
            if (u_cam.pan_z_srgb.w < 0.5) {
                col = pow(col, vec3<f32>(1.0 / 2.2));
            }
        }
    }

    var out: FsOut;
    out.color = vec4<f32>(col, 1.0);
    out.depth = depth;
    return out;
}
