//! Phép toán màu RGB 0x00RRGGBB cho bộ dựng hình CPU.

pub(crate) fn scale_rgb(c: u32, f: u32) -> u32 {
    let part = |s: u32| (((c >> s & 255) * f + 127) / 255) << s;
    part(16) | part(8) | part(0)
}

pub(crate) fn add_rgb(a: u32, b: u32) -> u32 {
    let part = |s: u32| ((a >> s & 255) + (b >> s & 255)).min(255) << s;
    part(16) | part(8) | part(0)
}

pub(crate) fn lerp(a: u32, b: u32, t: f32) -> u32 {
    let part = |s: u32| {
        (((a >> s & 255) as f32 * (1.0 - t) + (b >> s & 255) as f32 * t) as u32) << s
    };
    part(16) | part(8) | part(0)
}

pub(crate) fn shade(c: u32, f: f32) -> u32 {
    let part = |s: u32| (((c >> s & 255) as f32 * f) as u32).min(255) << s;
    part(16) | part(8) | part(0)
}
