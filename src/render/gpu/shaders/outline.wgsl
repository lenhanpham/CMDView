// Screen-space silhouette and lobe-boundary outline pass for volumetric isosurfaces.

struct OutlineUniform {
    // [viewport_w, viewport_h, z_thresh_norm, srgb_output]
    params: vec4<f32>,
    // Up to 16 surface outline specs (1-based surface_id -> index id-1): [r, g, b, width_px] (width_px == 0 => disabled)
    specs: array<vec4<f32>, 16>,
};

@group(0) @binding(0)
var t_id_depth: texture_2d<f32>;

@group(0) @binding(1)
var<uniform> u_out: OutlineUniform;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn srgb_to_linear_vec(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = select(-1.0, 3.0, vid == 1u);
    let y = select(-1.0, 3.0, vid == 2u);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

fn unpack_z(s: vec4<f32>) -> f32 {
    return (s.g * 255.0 * 256.0 + s.b * 255.0) / 65535.0;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let w = i32(u_out.params.x);
    let h = i32(u_out.params.y);
    let z_thresh = u_out.params.z;
    let p = vec2<i32>(i32(in.pos.x), i32(in.pos.y));
    let center = textureLoad(t_id_depth, p, 0);
    let id = i32(floor(center.r * 255.0 + 0.5));
    if (id <= 0 || id > 16 || center.a < 0.004) {
        discard;
    }
    let spec = u_out.specs[id - 1];
    if (spec.w <= 0.05) {
        discard;
    }
    let rad = clamp(i32(round(spec.w)), 1, 4);
    let my_z = unpack_z(center);
    var is_edge = false;

    for (var dy = -4; dy <= 4; dy = dy + 1) {
        if (abs(dy) > rad || is_edge) {
            continue;
        }
        let ny = p.y + dy;
        for (var dx = -4; dx <= 4; dx = dx + 1) {
            if (abs(dx) > rad || (dx == 0 && dy == 0) || is_edge) {
                continue;
            }
            if (dx * dx + dy * dy > rad * rad + 1) {
                continue;
            }
            let nx = p.x + dx;
            if (nx < 0 || ny < 0 || nx >= w || ny >= h) {
                is_edge = true;
                continue;
            }
            let nb = textureLoad(t_id_depth, vec2<i32>(nx, ny), 0);
            let nid = i32(floor(nb.r * 255.0 + 0.5));
            let nb_z = unpack_z(nb);
            if (nid != id) {
                if (nid == 0 || my_z >= nb_z - z_thresh * 0.25) {
                    is_edge = true;
                }
            } else if ((my_z - nb_z) > z_thresh) {
                is_edge = true;
            }
        }
    }

    if (!is_edge) {
        discard;
    }
    var col = spec.rgb;
    if (u_out.params.w > 0.5) {
        col = srgb_to_linear_vec(col);
    }
    return vec4<f32>(col, 0.86);
}
