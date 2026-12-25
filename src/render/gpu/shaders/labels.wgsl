// Instanced GPU glyph-atlas labels (depth-tested on atom sphere fronts + live X/Y/Z axes triad letters).

struct CameraUniform {
    rot_row0: vec4<f32>,
    rot_row1: vec4<f32>,
    rot_row2: vec4<f32>,
    viewport_k_ratio: vec4<f32>,
    pan_z_srgb: vec4<f32>,
    proj_misc: vec4<f32>,
    jitter_sample: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u_cam: CameraUniform;

@group(1) @binding(0)
var t_atlas: texture_2d<f32>;

@group(1) @binding(1)
var s_atlas: sampler;

struct VsIn {
    @location(0) atom_pos: vec3<f32>,
    @location(1) atom_r: f32,
    @location(2) label_r: f32,
    @location(3) offset_em: vec2<f32>,
    @location(4) size_em: vec2<f32>,
    @location(5) uv_rect: vec4<f32>,
    @location(6) color_rgb: u32,
    @location(7) flags: u32,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) local_px: vec2<f32>,
    @location(2) @interpolate(flat) atom_r_px: f32,
    @location(3) @interpolate(flat) vc_z: f32,
    @location(4) @interpolate(flat) color: vec3<f32>,
    @location(5) @interpolate(flat) is_axis: u32,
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
fn vs_main(@builtin(vertex_index) vid: u32, inst: VsIn) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vid];
    let w = u_cam.viewport_k_ratio.x;
    let h = u_cam.viewport_k_ratio.y;
    let k = u_cam.viewport_k_ratio.z;
    let ratio = u_cam.viewport_k_ratio.w;
    let pan_x = u_cam.pan_z_srgb.x;
    let pan_y = u_cam.pan_z_srgb.y;
    let unit = u_cam.proj_misc.w;

    let axis_id = inst.flags & 3u;
    var out: VsOut;
    out.uv = mix(inst.uv_rect.xy, inst.uv_rect.zw, corner);
    var col = unpack_u32_rgb(inst.color_rgb);
    let col_is_linear = select(u_cam.pan_z_srgb.w, u_cam.jitter_sample.w, axis_id != 0u);
    if (col_is_linear > 0.5) {
        col = srgb_to_linear_vec(col);
    }
    out.color = col;

    if (axis_id != 0u) {
        // Live rotating X/Y/Z axis triad letter
        var axis_dir: vec3<f32>;
        if (axis_id == 1u) {
            axis_dir = vec3<f32>(u_cam.rot_row0.x, -u_cam.rot_row1.x, u_cam.rot_row2.x);
        } else if (axis_id == 2u) {
            axis_dir = vec3<f32>(u_cam.rot_row0.y, -u_cam.rot_row1.y, u_cam.rot_row2.y);
        } else {
            axis_dir = vec3<f32>(u_cam.rot_row0.z, -u_cam.rot_row1.z, u_cam.rot_row2.z);
        }
        let origin = vec2<f32>(60.0 * unit, h - 60.0 * unit);
        let center = origin + axis_dir.xy * (51.0 * unit);
        let cap_px = 10.5 * unit;
        let glyph_tl = center + inst.offset_em * cap_px;
        let pos_px = glyph_tl + corner * (inst.size_em * cap_px);
        let ndc_x = (pos_px.x / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - (pos_px.y / h) * 2.0;
        let z = clamp(0.004 - axis_dir.z * 0.002, 0.0005, 0.009);
        out.clip_pos = vec4<f32>(ndc_x, ndc_y, z, 1.0);
        out.local_px = vec2<f32>(0.0, 0.0);
        out.atom_r_px = 1.0;
        out.vc_z = 0.0;
        out.is_axis = 1u;
        return out;
    }

    let vx = dot(u_cam.rot_row0.xyz, inst.atom_pos);
    let vy = dot(u_cam.rot_row1.xyz, inst.atom_pos);
    let vz = dot(u_cam.rot_row2.xyz, inst.atom_pos);

    var k_eff = k;
    if (u_cam.proj_misc.x > 0.5) {
        let dist_z = max(u_cam.proj_misc.y - vz, 0.5);
        k_eff = k * (u_cam.proj_misc.y / dist_z);
    }

    var atom_r_px = inst.atom_r * k_eff;
    if ((inst.flags & 4u) != 0u) {
        atom_r_px = max(atom_r_px, 0.5 * ratio);
    }
    let label_r_px = inst.label_r * k_eff;
    // Scale cap height proportionally to label_r (matching CPU text_on_ball)
    let cap_px = clamp(label_r_px, 0.0, 220.0);
    if (label_r_px < 2.5 || cap_px < 2.5) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 1.0, 1.0);
        out.local_px = vec2<f32>(0.0, 0.0);
        out.atom_r_px = 0.0;
        out.vc_z = vz;
        out.is_axis = 0u;
        return out;
    }

    let cx = w * 0.5 + pan_x + vx * k_eff + u_cam.jitter_sample.x;
    let cy = h * 0.5 + pan_y - vy * k_eff + u_cam.jitter_sample.y;
    let glyph_tl = vec2<f32>(cx, cy) + inst.offset_em * cap_px;
    let pos_px = glyph_tl + corner * (inst.size_em * cap_px);

    let ndc_x = (pos_px.x / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (pos_px.y / h) * 2.0;

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.local_px = pos_px - vec2<f32>(cx, cy);
    out.atom_r_px = atom_r_px;
    out.vc_z = vz;
    out.is_axis = 0u;
    return out;
}

struct FsOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let alpha = textureSample(t_atlas, s_atlas, in.uv).r;
    if (alpha < 0.04) {
        discard;
    }

    var out: FsOut;
    out.color = vec4<f32>(in.color, alpha);
    if (in.is_axis != 0u) {
        out.depth = in.clip_pos.z;
    } else {
        let k = max(u_cam.viewport_k_ratio.z, 1e-5);
        let z_range = u_cam.pan_z_srgb.z;
        let r2 = in.atom_r_px * in.atom_r_px;
        let d2 = dot(in.local_px, in.local_px);
        let dz_px = sqrt(max(r2 - d2, 0.0));
        let v_hit_z = in.vc_z + (dz_px + 0.25) / k;
        out.depth = clamp(0.5 - v_hit_z / z_range, 0.0001, 0.9999);
    }
    return out;
}
