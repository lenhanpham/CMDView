// Depth-only shadow-map impostor shader (spheres & cylinders rendered from key-light orthographic frustum).

struct ShadowCameraUniform {
    light_row0: vec4<f32>,
    light_row1: vec4<f32>,
    light_row2: vec4<f32>,
    // [extent_ang, z_range_ang, 0, 0]
    params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u_sh: ShadowCameraUniform;

struct SphereIn {
    @location(0) pos: vec3<f32>,
    @location(1) radius: f32,
    @location(2) color: vec3<f32>,
    @location(3) flags: u32,
};

struct SphereOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) @interpolate(flat) lz: f32,
    @location(2) @interpolate(flat) r: f32,
};

@vertex
fn vs_sphere(@builtin(vertex_index) vid: u32, inst: SphereIn) -> SphereOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[vid];
    let lx = dot(u_sh.light_row0.xyz, inst.pos);
    let ly = dot(u_sh.light_row1.xyz, inst.pos);
    let lz = dot(u_sh.light_row2.xyz, inst.pos);
    let ext = max(u_sh.params.x, 1.0);
    let r = max(inst.radius, 0.04);

    let ndc_x = (lx + corner.x * r) / ext;
    let ndc_y = (ly + corner.y * r) / ext;

    var out: SphereOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.local = corner;
    out.lz = lz;
    out.r = r;
    return out;
}

@fragment
fn fs_sphere(in: SphereOut) -> @builtin(frag_depth) f32 {
    let d2 = dot(in.local, in.local);
    if (d2 > 1.0) {
        discard;
    }
    let z_hit = in.lz + in.r * sqrt(max(1.0 - d2, 0.0));
    return clamp(0.5 - z_hit / max(u_sh.params.y, 1.0), 0.0001, 0.9999);
}

struct CylIn {
    @location(0) a_pos: vec3<f32>,
    @location(1) radius: f32,
    @location(2) b_pos: vec3<f32>,
    @location(3) off_world: f32,
    @location(4) side: vec3<f32>,
    @location(5) flags: u32,
    @location(6) color_a: u32,
    @location(7) color_b: u32,
    @location(8) min_px_w: f32,
};

struct CylOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) frag_lxy: vec2<f32>,
    @location(1) @interpolate(flat) a_l: vec3<f32>,
    @location(2) @interpolate(flat) b_l: vec3<f32>,
    @location(3) @interpolate(flat) rad: f32,
    @location(4) @interpolate(flat) flags: u32,
};

@vertex
fn vs_cylinder(@builtin(vertex_index) vid: u32, inst: CylIn) -> CylOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0, -1.0),
        vec2<f32>(1.0,  1.0),
        vec2<f32>(0.0,  1.0),
    );
    let corner = corners[vid];
    let ext = max(u_sh.params.x, 1.0);

    // Skip unit-cell wireframe lines (bit 3) from casting shadows
    if ((inst.flags & 8u) != 0u) {
        var skip: CylOut;
        skip.clip_pos = vec4<f32>(2.0, 2.0, 1.0, 1.0);
        skip.frag_lxy = vec2<f32>(0.0);
        skip.a_l = vec3<f32>(0.0);
        skip.b_l = vec3<f32>(0.0);
        skip.rad = 0.0;
        skip.flags = inst.flags;
        return skip;
    }

    let la = vec3<f32>(
        dot(u_sh.light_row0.xyz, inst.a_pos),
        dot(u_sh.light_row1.xyz, inst.a_pos),
        dot(u_sh.light_row2.xyz, inst.a_pos),
    );
    let lb = vec3<f32>(
        dot(u_sh.light_row0.xyz, inst.b_pos),
        dot(u_sh.light_row1.xyz, inst.b_pos),
        dot(u_sh.light_row2.xyz, inst.b_pos),
    );
    let r = max(inst.radius, 0.03);
    let dxy = lb.xy - la.xy;
    let l2d = length(dxy);
    var dir2 = vec2<f32>(1.0, 0.0);
    if (l2d > 1e-4) {
        dir2 = dxy / l2d;
    }
    let perp2 = vec2<f32>(-dir2.y, dir2.x);
    let p0 = la.xy - dir2 * r;
    let p1 = lb.xy + dir2 * r;
    let lxy = mix(p0, p1, corner.x) + perp2 * (corner.y * r);

    var out: CylOut;
    out.clip_pos = vec4<f32>(lxy.x / ext, lxy.y / ext, 0.5, 1.0);
    out.frag_lxy = lxy;
    out.a_l = la;
    out.b_l = lb;
    out.rad = r;
    out.flags = inst.flags;
    return out;
}

@fragment
fn fs_cylinder(in: CylOut) -> @builtin(frag_depth) f32 {
    if (in.rad <= 0.001) {
        discard;
    }
    let d = in.b_l - in.a_l;
    let l2 = dot(d.xy, d.xy);
    var t = 0.0;
    if (l2 > 1e-6) {
        t = clamp(dot(in.frag_lxy - in.a_l.xy, d.xy) / l2, 0.0, 1.0);
    }
    let closest = in.a_l.xy + d.xy * t;
    let dist = length(in.frag_lxy - closest);
    if (dist > in.rad) {
        discard;
    }
    let dz = sqrt(max(in.rad * in.rad - dist * dist, 0.0));
    let z_hit = mix(in.a_l.z, in.b_l.z, t) + dz;
    return clamp(0.5 - z_hit / max(u_sh.params.y, 1.0), 0.0001, 0.9999);
}

struct SurfIn {
    @location(0) pos: vec3<f32>,
    @location(1) _pad0: f32,
    @location(2) nrm: vec3<f32>,
    @location(3) color_rgb: u32,
};

@vertex
fn vs_surface(in: SurfIn) -> @builtin(position) vec4<f32> {
    let lx = dot(u_sh.light_row0.xyz, in.pos);
    let ly = dot(u_sh.light_row1.xyz, in.pos);
    let lz = dot(u_sh.light_row2.xyz, in.pos);
    let ext = max(u_sh.params.x, 1.0);
    let z = clamp(0.5 - lz / max(u_sh.params.y, 1.0), 0.0001, 0.9999);
    return vec4<f32>(lx / ext, ly / ext, z, 1.0);
}
