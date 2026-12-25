// GPU 3D-oriented axes triad (X red, Y green, Z blue) in the bottom-left corner, updated purely from CameraUniform.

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

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) color: vec3<f32>,
};

fn srgb_to_linear_vec(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // 9 segments (3 axes x [shaft, barb-, barb+]), 6 vertices per segment = 54 vertices
    let seg_id = vid / 6u;
    let local_v = vid % 6u;
    let axis_id = seg_id / 3u;
    let part_id = seg_id % 3u;

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0,  1.0),
    );
    let corner = corners[local_v];

    var axis_dir: vec3<f32>;
    var col: vec3<f32>;
    if (axis_id == 0u) {
        axis_dir = vec3<f32>(u_cam.rot_row0.x, -u_cam.rot_row1.x, u_cam.rot_row2.x);
        col = vec3<f32>(0.8392157, 0.15294118, 0.15686275); // #d62728
    } else if (axis_id == 1u) {
        axis_dir = vec3<f32>(u_cam.rot_row0.y, -u_cam.rot_row1.y, u_cam.rot_row2.y);
        col = vec3<f32>(0.17254902, 0.627451, 0.17254902); // #2ca02c
    } else {
        axis_dir = vec3<f32>(u_cam.rot_row0.z, -u_cam.rot_row1.z, u_cam.rot_row2.z);
        col = vec3<f32>(0.12156863, 0.30980393, 0.8392157); // #1f4fd6
    }

    let w = u_cam.viewport_k_ratio.x;
    let h = u_cam.viewport_k_ratio.y;
    let unit = u_cam.proj_misc.w;
    let origin = vec2<f32>(60.0 * unit, h - 60.0 * unit);
    let tip = origin + axis_dir.xy * (40.0 * unit);

    var p0 = origin;
    var p1 = tip;
    var half_w = 1.5 * unit;
    if (part_id == 1u) {
        let back = vec2<f32>(
            tip.x - (axis_dir.x * 9.0 - axis_dir.y * 5.0) * unit,
            tip.y - (axis_dir.y * 9.0 + axis_dir.x * 5.0) * unit,
        );
        p0 = tip;
        p1 = back;
        half_w = 1.25 * unit;
    } else if (part_id == 2u) {
        let back = vec2<f32>(
            tip.x - (axis_dir.x * 9.0 + axis_dir.y * 5.0) * unit,
            tip.y - (axis_dir.y * 9.0 - axis_dir.x * 5.0) * unit,
        );
        p0 = tip;
        p1 = back;
        half_w = 1.25 * unit;
    }

    let seg = p1 - p0;
    let seg_len = length(seg);
    var dir2 = vec2<f32>(1.0, 0.0);
    if (seg_len > 1e-3) {
        dir2 = seg / seg_len;
    }
    let perp2 = vec2<f32>(-dir2.y, dir2.x);
    let pos_px = mix(p0, p1, corner.x) + perp2 * (corner.y * half_w);

    let ndc_x = (pos_px.x / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (pos_px.y / h) * 2.0;
    // Small dedicated depth range [0.002 .. 0.008] so axes sort accurately among themselves on top of 3D
    let z = clamp(0.005 - axis_dir.z * 0.0025, 0.001, 0.009);

    if (u_cam.jitter_sample.w > 0.5) {
        col = srgb_to_linear_vec(col);
    }

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, z, 1.0);
    out.color = col;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
