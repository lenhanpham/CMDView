// Smooth, anti-aliased screen-space silhouette and lobe-boundary outline pass for volumetric isosurfaces.
// Uses continuous Euclidean distance-to-edge + smoothstep coverage feathering and local depth-slope
// compensation so grazing curved lobes never produce blocky speckles.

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

fn load_id_z(p: vec2<i32>, w: i32, h: i32) -> vec2<f32> {
    if (p.x < 0 || p.y < 0 || p.x >= w || p.y >= h) {
        return vec2<f32>(0.0, 0.0);
    }
    let s = textureLoad(t_id_depth, p, 0);
    let sid = floor(s.r * 255.0 + 0.5);
    return vec2<f32>(sid, unpack_z(s));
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

    let width = clamp(spec.w, 0.4, 4.5);
    let rad = clamp(i32(ceil(width + 0.5)), 1, 5);
    let max_dist = width + 0.75;
    let my_z = unpack_z(center);
    let id_f = f32(id);

    // Estimate smooth local depth slope using min-magnitude one-sided differences so steep curved
    // lobes don't trigger false speckles while real lobe-overlap creases remain crisp.
    let nl = load_id_z(p + vec2<i32>(-1,  0), w, h);
    let nr = load_id_z(p + vec2<i32>( 1,  0), w, h);
    let nu = load_id_z(p + vec2<i32>( 0, -1), w, h);
    let nd = load_id_z(p + vec2<i32>( 0,  1), w, h);
    var slope_x = 0.0;
    var slope_y = 0.0;
    if (nl.x == id_f && nr.x == id_f) {
        slope_x = min(abs(my_z - nl.y), abs(nr.y - my_z));
    }
    if (nu.x == id_f && nd.x == id_f) {
        slope_y = min(abs(my_z - nu.y), abs(nd.y - my_z));
    }
    let local_slope = sqrt(slope_x * slope_x + slope_y * slope_y);

    var min_dist = 100.0;

    for (var dy = -5; dy <= 5; dy = dy + 1) {
        if (abs(dy) > rad) {
            continue;
        }
        let ny = p.y + dy;
        for (var dx = -5; dx <= 5; dx = dx + 1) {
            if (abs(dx) > rad || (dx == 0 && dy == 0)) {
                continue;
            }
            let dist = sqrt(f32(dx * dx + dy * dy));
            if (dist > max_dist || dist >= min_dist) {
                continue;
            }
            let nx = p.x + dx;
            if (nx < 0 || ny < 0 || nx >= w || ny >= h) {
                min_dist = dist;
                continue;
            }
            let nb = textureLoad(t_id_depth, vec2<i32>(nx, ny), 0);
            let nid = i32(floor(nb.r * 255.0 + 0.5));
            let nb_z = unpack_z(nb);
            if (nid != id) {
                if (nid == 0 || my_z >= nb_z - z_thresh * 0.25) {
                    min_dist = dist;
                }
            } else {
                let slope_thresh = max(z_thresh, dist * local_slope * 1.85 + z_thresh * 0.5);
                if ((my_z - nb_z) > slope_thresh) {
                    min_dist = dist;
                }
            }
        }
    }

    let cov = clamp(width + 0.5 - min_dist, 0.0, 1.0);
    let smooth_cov = cov * cov * (3.0 - 2.0 * cov);
    let out_alpha = smooth_cov * 0.85;
    if (out_alpha <= 0.005) {
        discard;
    }

    var col = spec.rgb;
    if (u_out.params.w > 0.5) {
        col = srgb_to_linear_vec(col);
    }
    return vec4<f32>(col, out_alpha);
}
