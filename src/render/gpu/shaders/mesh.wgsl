// Volumetric isosurface mesh shader: two-sided Blinn-Phong, Fresnel rim, cel bands, flat shading,
// opaque + surface-ID/depth packing, FrontLayer transparency, WBOIT AllLayers, and wireframe.

struct CameraUniform {
    rot_row0: vec4<f32>,
    rot_row1: vec4<f32>,
    rot_row2: vec4<f32>,
    viewport_k_ratio: vec4<f32>,
    pan_z_srgb: vec4<f32>,
    proj_misc: vec4<f32>,
    jitter_sample: vec4<f32>,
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

    // Match CPU mesh_raster.rs key light & halfway vectors exactly
    let l1 = vec3<f32>(-0.3713907, 0.4332891, 0.8211252);
    let h1 = vec3<f32>(-0.1946814, 0.2271283, 0.9542039);

    let ndotl1 = max(dot(n, l1), 0.0);
    let ndotl2 = n.z;
    var diff = 0.72 * ndotl1 + 0.28 * ndotl2;
    let cel_bands = u_mat.light_b.z;
    if (cel_bands > 0.5) {
        diff = clamp((floor(diff * cel_bands) + 0.5) / cel_bands, 0.18, 1.0);
    }
    let ndoth = max(dot(n, h1), 0.0);
    let specular = u_mat.light_a.w;
    let shininess = max(u_mat.light_b.x, 1.0);
    var spec = 0.0;
    if (specular > 0.001 && ndoth > 0.01) {
        spec = specular * pow(ndoth, shininess);
    }

    let f = clamp(1.0 - n.z, 0.0, 1.0);
    let fresnel = f * f * f;

    let opacity = u_mat.light_a.x;
    let ambient = u_mat.light_a.y;
    let diffuse = u_mat.light_a.z;
    let rim_strength = u_mat.light_b.y;

    let lit = ambient + diffuse * diff;
    let rim_glow = rim_strength * 0.28 * fresnel;
    var rgb = clamp(in.color * lit + vec3<f32>(spec + rim_glow), vec3<f32>(0.0), vec3<f32>(1.0));
    if (u_cam.pan_z_srgb.w > 0.5) {
        rgb = srgb_to_linear_vec(rgb);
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
