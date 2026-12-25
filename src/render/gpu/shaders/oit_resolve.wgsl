// Fullscreen resolve pass for Weighted Blended Order-Independent Transparency (AllLayers mode).

@group(0) @binding(0)
var t_accum: texture_2d<f32>;

@group(0) @binding(1)
var t_reveal: texture_2d<f32>;

@group(0) @binding(2)
var s_nearest: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = select(-1.0, 3.0, vid == 1u);
    let y = select(-1.0, 3.0, vid == 2u);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let reveal = textureSample(t_reveal, s_nearest, in.uv).r;
    if (reveal >= 0.999) {
        discard;
    }
    let accum = textureSample(t_accum, s_nearest, in.uv);
    let avg_rgb = accum.rgb / max(accum.a, 1e-4);
    let alpha = clamp(1.0 - reveal, 0.0, 1.0);
    return vec4<f32>(avg_rgb * alpha, alpha);
}
