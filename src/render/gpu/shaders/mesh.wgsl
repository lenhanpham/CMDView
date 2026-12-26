// Volumetric isosurface mesh shader: two-sided shading (legacy Headlight parity AND full 4-light
// Render & Camera lighting rig + 8-tap rotated-Poisson PCF soft shadows), Fresnel rim, cel bands,
// flat shading, opaque + surface-ID/depth packing, FrontLayer transparency, WBOIT AllLayers, and wireframe.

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
    // [shadow_extent, shadow_z_range, shadow_softness, flags_mask] (bit 0: shadows, bit 1: use_pbr, bit 2: hdr_output)
    shadow_params: vec4<f32>,
    mats: array<MaterialGpu, 20>,
};

struct SurfaceMatUniform {
    // [opacity, ambient, diffuse, specular]
    light_a: vec4<f32>,
    // [shininess, rim_strength, cel_bands, flat_shading]
    light_b: vec4<f32>,
    // [surface_id_norm, is_transparent, is_all_layers, mesh_overlay]
    flags: vec4<f32>,
    // [outline_r, outline_g, outline_b, outline_width_px]
    outline_rgba: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u_cam: CameraUniform;

@group(0) @binding(1)
var<uniform> u_light: SceneLightUniform;

@group(0) @binding(2)
var t_shadow: texture_depth_2d;

@group(0) @binding(3)
var s_shadow: sampler_comparison;

@group(1) @binding(0)
var<uniform> u_mat: SurfaceMatUniform;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) _pad0: f32,
    @location(2) nrm: vec3<f32>,
    @location(3) color_rgb: u32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) view_pos: vec3<f32>,
    @location(1) view_nrm: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) world_pos: vec3<f32>,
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

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let w = u_cam.viewport_k_ratio.x;
    let h = u_cam.viewport_k_ratio.y;
    let k = u_cam.viewport_k_ratio.z;
    let pan_x = u_cam.pan_z_srgb.x;
    let pan_y = u_cam.pan_z_srgb.y;
    let z_range = u_cam.pan_z_srgb.z;

    let vp = vec3<f32>(
        dot(u_cam.rot_row0.xyz, in.pos),
        dot(u_cam.rot_row1.xyz, in.pos),
        dot(u_cam.rot_row2.xyz, in.pos),
    );
    let vn = vec3<f32>(
        dot(u_cam.rot_row0.xyz, in.nrm),
        dot(u_cam.rot_row1.xyz, in.nrm),
        dot(u_cam.rot_row2.xyz, in.nrm),
    );

    var k_eff = k;
    if (u_cam.proj_misc.x > 0.5) {
        let dist_z = max(u_cam.proj_misc.y - vp.z, 0.5);
        k_eff = k * (u_cam.proj_misc.y / dist_z);
    }

    let sx = w * 0.5 + pan_x + vp.x * k_eff + u_cam.jitter_sample.x;
    let sy = h * 0.5 + pan_y - vp.y * k_eff + u_cam.jitter_sample.y;
    let ndc_x = (sx / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (sy / h) * 2.0;
    let depth = clamp(0.5 - vp.z / z_range, 0.0001, 0.9999);

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, depth, 1.0);
    out.view_pos = vp;
    out.view_nrm = vn;
    out.color = unpack_u32_rgb(in.color_rgb);
    out.world_pos = in.pos;
    return out;
}

fn shade_surface(in: VsOut) -> vec4<f32> {
    var n = in.view_nrm;
    if (u_mat.light_b.w > 0.5) {
        let dx = dpdx(in.view_pos);
        let dy = dpdy(in.view_pos);
        n = cross(dx, dy);
    }
    let nlen = length(n);
    if (nlen > 1e-6) {
        n = n / nlen;
    } else {
        n = vec3<f32>(0.0, 0.0, 1.0);
    }
    if (n.z < 0.0) {
        n = -n;
    }

    let f = clamp(1.0 - n.z, 0.0, 1.0);
    let fresnel = f * f * f;

    let opacity = u_mat.light_a.x;
    let ambient = u_mat.light_a.y;
    let diffuse = u_mat.light_a.z;
    let specular = u_mat.light_a.w;
    let shininess = max(u_mat.light_b.x, 1.0);
    let rim_strength = u_mat.light_b.y;
    let cel_bands = u_mat.light_b.z;

    let sflags = u32(u_light.shadow_params.w);
    let use_shadows = (sflags & 1u) != 0u;
    let use_pbr = (sflags & 2u) != 0u;
    let hdr_out = (sflags & 4u) != 0u;
    let surface_use_rig = (sflags & 8u) != 0u;

    var rgb: vec3<f32>;

    if (!surface_use_rig) {
        // Headlight surface shading (identical across Plastic and all other atom/bond materials)
        let l1 = vec3<f32>(-0.3713907, 0.4332891, 0.8211252);
        let h1 = vec3<f32>(-0.1946814, 0.2271283, 0.9542039);

        let ndotl1 = max(dot(n, l1), 0.0);
        let ndotl2 = n.z;
        var diff = 0.72 * ndotl1 + 0.28 * ndotl2;
        if (cel_bands > 0.5) {
            diff = clamp((floor(diff * cel_bands) + 0.5) / cel_bands, 0.18, 1.0);
        }
        let ndoth = max(dot(n, h1), 0.0);
        var spec = 0.0;
        if (specular > 0.001 && ndoth > 0.01) {
            spec = specular * pow(ndoth, shininess);
        }

        let lit = ambient + diffuse * diff;
        let rim_glow = rim_strength * 0.28 * fresnel;
        rgb = clamp(in.color * lit + vec3<f32>(spec + rim_glow), vec3<f32>(0.0), vec3<f32>(1.0));
        if (use_pbr && hdr_out) {
            rgb = inv_aces_tonemap(srgb_to_linear_vec(rgb));
        } else if (u_cam.pan_z_srgb.w > 0.5) {
            rgb = srgb_to_linear_vec(rgb);
        }
    } else {
        // Full 4-light Render & Camera lighting rig + hemisphere ambient + soft shadows
        let albedo = srgb_to_linear_vec(in.color);
        let n_world = normalize(
            u_cam.rot_row0.xyz * n.x +
            u_cam.rot_row1.xyz * n.y +
            u_cam.rot_row2.xyz * n.z
        );
        var sh = 1.0;
        if (use_shadows) {
            sh = sample_shadow(in.world_pos, n_world, in.clip_pos.xy);
        }

        let v_dir = vec3<f32>(0.0, 0.0, 1.0);
        var lo = vec3<f32>(0.0);
        for (var li = 0; li < 4; li = li + 1) {
            let l_int = u_light.light_col[li].w;
            if (l_int <= 0.001) {
                continue;
            }
            let l_dir = normalize(u_light.light_dir[li].xyz);
            let l_col = u_light.light_col[li].rgb * l_int;
            var ndotl = max(dot(n, l_dir), 0.0);
            if (cel_bands > 0.5) {
                ndotl = clamp((floor(ndotl * cel_bands) + 0.5) / cel_bands, 0.15, 1.0);
            }
            let shadow_factor = select(1.0, sh, li == 0);
            if (ndotl > 0.0001) {
                var contrib = albedo * (diffuse * 0.48) * l_col * ndotl * shadow_factor;
                if (specular > 0.001) {
                    let h_vec = normalize(l_dir + v_dir);
                    let ndoth = max(dot(n, h_vec), 0.0);
                    if (ndoth > 0.01) {
                        contrib = contrib + l_col * (specular * 0.45 * pow(ndoth, shininess)) * ndotl * shadow_factor;
                    }
                }
                lo = lo + contrib;
            }
        }

        let hemi_t = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
        let hemi = mix(u_light.ambient_ground.rgb, u_light.ambient_sky.rgb, hemi_t) * u_light.ambient_sky.w;
        let rim_glow = u_light.ambient_sky.rgb * (rim_strength * 0.28 * fresnel * (0.4 + 0.6 * u_light.ambient_ground.w));
        rgb = lo + albedo * hemi * (0.45 + ambient * 1.1) + rim_glow;

        if (!hdr_out) {
            rgb = (rgb * (2.51 * rgb + 0.03)) / (rgb * (2.43 * rgb + 0.59) + 0.14);
            rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
            if (u_cam.pan_z_srgb.w < 0.5) {
                rgb = pow(rgb, vec3<f32>(1.0 / 2.2));
            }
        }
    }

    var alpha = 1.0;
    if (opacity < 0.995) {
        alpha = clamp(opacity + rim_strength * (1.0 - opacity) * fresnel, 0.0, 1.0);
    }
    return vec4<f32>(rgb, alpha);
}

fn pack_id_depth(depth: f32, alpha: f32) -> vec4<f32> {
    // Pack 16-bit normalized depth (1.0 - depth = closer is larger) into (g, b)
    let z16 = clamp(floor((1.0 - depth) * 65535.0 + 0.5), 0.0, 65535.0);
    let z_hi = floor(z16 / 256.0) / 255.0;
    let z_lo = (z16 - floor(z16 / 256.0) * 256.0) / 255.0;
    return vec4<f32>(u_mat.flags.x, z_hi, z_lo, alpha);
}

struct OpaqueOut {
    @location(0) color: vec4<f32>,
    @location(1) id_depth: vec4<f32>,
};

@fragment
fn fs_opaque(in: VsOut) -> OpaqueOut {
    let shaded = shade_surface(in);
    var out: OpaqueOut;
    out.color = vec4<f32>(shaded.rgb, 1.0);
    out.id_depth = pack_id_depth(in.clip_pos.z, 1.0);
    return out;
}

@fragment
fn fs_front_layer(in: VsOut) -> OpaqueOut {
    let shaded = shade_surface(in);
    var out: OpaqueOut;
    out.color = vec4<f32>(shaded.rgb * shaded.a, shaded.a);
    out.id_depth = pack_id_depth(in.clip_pos.z, shaded.a);
    return out;
}

struct OitOut {
    @location(0) accum: vec4<f32>,
    @location(1) reveal: vec4<f32>,
};

@fragment
fn fs_oit_all(in: VsOut) -> OitOut {
    let shaded = shade_surface(in);
    let a = shaded.a;
    // Depth-weighted McGuire-Bavoil OIT weight (front layers dominate cleanly without triangle sort)
    let z_factor = max(0.05, 1.0 - in.clip_pos.z);
    let w = clamp(a * z_factor * z_factor * 12.0, 0.01, 64.0);
    var out: OitOut;
    out.accum = vec4<f32>(shaded.rgb * a * w, a * w);
    out.reveal = vec4<f32>(a, 0.0, 0.0, 0.0);
    return out;
}

@fragment
fn fs_wireframe(in: VsOut) -> @location(0) vec4<f32> {
    var col = in.color;
    if (u_cam.pan_z_srgb.w > 0.5) {
        col = srgb_to_linear_vec(col);
    }
    return vec4<f32>(col, 1.0);
}
