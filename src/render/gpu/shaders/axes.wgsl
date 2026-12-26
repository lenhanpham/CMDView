// GPU 3D-oriented axes triad (X red, Y green, Z blue) + 3D origin hub in the bottom-left corner.
// Rendered with back-to-front depth sorting and an exact analytic pixel-space SDF for razor-sharp
// anti-aliased shafts, rounded arrowheads, and hub at every angle and DPI scale.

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
    @location(0) local_uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec3<f32>,
    // params = (len_px, unit_px, axis_z, prim_kind: 0.0 = axis arrow, 1.0 = origin hub)
    @location(2) @interpolate(flat) params: vec4<f32>,
};

fn srgb_to_linear_vec(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // 4 depth-sorted primitives (3 axes + central origin hub), 6 vertices per quad = 24 vertices
    let slot_id = vid / 6u;
    let local_v = vid % 6u;

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0,  1.0),
    );
    let corner = corners[local_v];

    let d0 = vec3<f32>(u_cam.rot_row0.x, -u_cam.rot_row1.x, u_cam.rot_row2.x);
    let d1 = vec3<f32>(u_cam.rot_row0.y, -u_cam.rot_row1.y, u_cam.rot_row2.y);
    let d2 = vec3<f32>(u_cam.rot_row0.z, -u_cam.rot_row1.z, u_cam.rot_row2.z);

    // 4-element sorting network: ascending Z (farthest back drawn first, closest drawn last)
    // IDs: 0 = X axis, 1 = Y axis, 2 = Z axis, 3 = origin hub (z = 0.0)
    var order = array<u32, 4>(0u, 1u, 2u, 3u);
    var zs = array<f32, 4>(d0.z, d1.z, d2.z, 0.0);
    if (zs[0] > zs[1]) {
        let tu = order[0]; order[0] = order[1]; order[1] = tu;
        let tz = zs[0]; zs[0] = zs[1]; zs[1] = tz;
    }
    if (zs[2] > zs[3]) {
        let tu = order[2]; order[2] = order[3]; order[3] = tu;
        let tz = zs[2]; zs[2] = zs[3]; zs[3] = tz;
    }
    if (zs[0] > zs[2]) {
        let tu = order[0]; order[0] = order[2]; order[2] = tu;
        let tz = zs[0]; zs[0] = zs[2]; zs[2] = tz;
    }
    if (zs[1] > zs[3]) {
        let tu = order[1]; order[1] = order[3]; order[3] = tu;
        let tz = zs[1]; zs[1] = zs[3]; zs[3] = tz;
    }
    if (zs[1] > zs[2]) {
        let tu = order[1]; order[1] = order[2]; order[2] = tu;
        let tz = zs[1]; zs[1] = zs[2]; zs[2] = tz;
    }

    let prim_id = order[min(slot_id, 3u)];
    let w = u_cam.viewport_k_ratio.x;
    let h = u_cam.viewport_k_ratio.y;
    let unit = u_cam.proj_misc.w;
    let origin = vec2<f32>(60.0 * unit, h - 60.0 * unit);

    var out: VsOut;
    if (prim_id == 3u) {
        // Origin hub sphere quad centered on `origin`
        let pad = 4.5 * unit;
        let u = (corner.x * 2.0 - 1.0) * pad;
        let v = corner.y * pad;
        let pos_px = origin + vec2<f32>(u, v);
        let ndc_x = (pos_px.x / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - (pos_px.y / h) * 2.0;
        out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.005, 1.0);
        out.local_uv = vec2<f32>(u, v);
        out.color = vec3<f32>(0.36, 0.42, 0.50);
        out.params = vec4<f32>(0.0, unit, 0.0, 1.0);
        return out;
    }

    var axis_dir: vec3<f32>;
    var col: vec3<f32>;
    if (prim_id == 0u) {
        axis_dir = d0;
        col = vec3<f32>(0.8392157, 0.15294118, 0.15686275); // #d62728
    } else if (prim_id == 1u) {
        axis_dir = d1;
        col = vec3<f32>(0.17254902, 0.627451, 0.17254902); // #2ca02c
    } else {
        axis_dir = d2;
        col = vec3<f32>(0.12156863, 0.30980393, 0.8392157); // #1f4fd6
    }

    let delta = axis_dir.xy * (40.0 * unit);
    let seg_len = length(delta);
    var dir2 = vec2<f32>(1.0, 0.0);
    if (seg_len > 1e-4) {
        dir2 = delta / seg_len;
    }
    let perp2 = vec2<f32>(-dir2.y, dir2.x);

    let pad = 8.0 * unit;
    let u = mix(-pad, seg_len + pad, corner.x);
    let v = corner.y * pad;
    let pos_px = origin + dir2 * u + perp2 * v;

    let ndc_x = (pos_px.x / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - (pos_px.y / h) * 2.0;

    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.005, 1.0);
    out.local_uv = vec2<f32>(u, v);
    out.color = col;
    out.params = vec4<f32>(seg_len, unit, axis_dir.z, 0.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let unit = max(in.params.y, 0.5);

    if (in.params.w > 0.5) {
        // Smooth 3D-shaded central origin hub sphere
        let r_hub = 2.6 * unit;
        let r_px = length(in.local_uv);
        let d = r_px - r_hub;
        let alpha = 1.0 - smoothstep(-0.72, 0.72, d);
        if (alpha <= 0.004) {
            discard;
        }
        let nxy = in.local_uv / max(r_hub, 1.0);
        let nz = sqrt(max(1.0 - dot(nxy, nxy), 0.0));
        let nrm = normalize(vec3<f32>(nxy.x, -nxy.y, nz));
        let light = normalize(vec3<f32>(-0.45, 0.55, 0.70));
        let diff = max(dot(nrm, light), 0.0);
        let spec = pow(max(dot(nrm, normalize(light + vec3<f32>(0.0, 0.0, 1.0))), 0.0), 24.0);
        var c = clamp(in.color * (0.58 + 0.58 * diff) + vec3<f32>(0.24 * spec), vec3<f32>(0.0), vec3<f32>(1.0));
        if (u_cam.jitter_sample.w > 0.5) {
            c = srgb_to_linear_vec(c);
        }
        return vec4<f32>(c, alpha);
    }

    let len_px = in.params.x;
    let dz = in.params.z;
    let u = in.local_uv.x;
    let v = in.local_uv.y;
    let av = abs(v);

    // Rounded capsule shaft
    let r_shaft = 1.55 * unit;
    let head_len = min(10.5 * unit, len_px * 0.65);
    let head_hw = 4.2 * unit * clamp(len_px / (12.0 * unit), 0.35, 1.0);
    let shaft_end = max(len_px - head_len * 0.78, 0.0);
    let u_clamped = clamp(u, 0.0, shaft_end);
    let d_shaft = length(vec2<f32>(u - u_clamped, v)) - r_shaft;

    // Exact analytic SDF of symmetric solid arrowhead with softly rounded corners
    var d = d_shaft;
    if (len_px >= 2.5 * unit && head_len > 1.0) {
        let base_u = len_px - head_len;
        let e = vec2<f32>(-head_len, head_hw);
        let p = vec2<f32>(u - len_px, av);
        let t = clamp(dot(p, e) / max(dot(e, e), 1e-6), 0.0, 1.0);
        let dist_slant = length(p - e * t);
        let n_slant = normalize(vec2<f32>(head_hw, head_len));
        let s_slant = dot(p, n_slant);

        let dist_base = length(vec2<f32>(u - base_u, max(av - head_hw, 0.0)));
        let s_base = base_u - u;

        let inside = (s_slant <= 0.0) && (s_base <= 0.0);
        let d_tri = select(min(dist_slant, dist_base), max(s_slant, s_base), inside) - 0.35 * unit;
        d = min(d_shaft, d_tri);
    }

    let alpha = 1.0 - smoothstep(-0.72, 0.72, d);
    if (alpha <= 0.004) {
        discard;
    }

    // Subtle cylindrical highlight across the shaft/head + gentle 3D depth shading
    let cross_t = clamp(-v / max(r_shaft * 1.4, 1.0), -1.0, 1.0);
    let cyl_shade = 0.94 + 0.14 * cross_t;
    let depth_shade = mix(0.80, 1.06, clamp(dz * 0.5 + 0.5, 0.0, 1.0));
    var c = clamp(in.color * (cyl_shade * depth_shade), vec3<f32>(0.0), vec3<f32>(1.0));
    if (u_cam.jitter_sample.w > 0.5) {
        c = srgb_to_linear_vec(c);
    }
    return vec4<f32>(c, alpha);
}
