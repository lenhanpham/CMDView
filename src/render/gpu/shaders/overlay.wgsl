// Fullscreen UI overlay composite shader (premultiplied RGBA, gamma-space exact match with CPU).

struct OverlayUniform {
    srgb_output: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0)
var t_overlay: texture_2d<f32>;

@group(0) @binding(1)
var s_overlay: sampler;

@group(0) @binding(2)
var<uniform> u_overlay: OverlayUniform;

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
    // Top-left UV (0, 0) maps to NDC (-1, +1)
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

fn srgb_channel_to_linear(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sample = textureSample(t_overlay, s_overlay, in.uv);
    if (u_overlay.srgb_output == 0u || sample.a <= 0.0001) {
        return sample;
    }
    let straight = clamp(sample.rgb / sample.a, vec3<f32>(0.0), vec3<f32>(1.0));
    let lin = vec3<f32>(
        srgb_channel_to_linear(straight.r),
        srgb_channel_to_linear(straight.g),
        srgb_channel_to_linear(straight.b),
    );
    return vec4<f32>(lin * sample.a, sample.a);
}
