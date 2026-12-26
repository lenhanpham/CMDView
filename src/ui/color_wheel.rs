//! Reusable continuous HSV color wheel & brightness gradient bar UI primitive.

use crate::render::Canvas;
use crate::ui::layout::{px, Rect};
use crate::ui::rect;

/// Convert `0xRRGGBB` to `(hue_deg [0..360), sat [0..=1], val [0..=1])`.
pub(crate) fn rgb_to_hsv(rgb: u32) -> (f32, f32, f32) {
    let r = ((rgb >> 16) & 0xff) as f32 / 255.0;
    let g = ((rgb >> 8) & 0xff) as f32 / 255.0;
    let b = (rgb & 0xff) as f32 / 255.0;
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let h = if d <= 1e-6 {
        0.0
    } else if (max - r).abs() <= 1e-6 {
        60.0 * (((g - b) / d).rem_euclid(6.0))
    } else if (max - g).abs() <= 1e-6 {
        60.0 * (((b - r) / d) + 2.0)
    } else {
        60.0 * (((r - g) / d) + 4.0)
    };
    let s = if max <= 1e-6 { 0.0 } else { d / max };
    (h.rem_euclid(360.0), s.clamp(0.0, 1.0), max.clamp(0.0, 1.0))
}

/// Convert `(hue_deg [0..360), sat [0..=1], val [0..=1])` to `0xRRGGBB`.
pub(crate) fn hsv_to_rgb(h: f32, s: f32, v: f32) -> u32 {
    let h = h.rem_euclid(360.0);
    let s = s.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0);
    let c = v * s;
    let x = c * (1.0 - (((h / 60.0) % 2.0) - 1.0).abs());
    let m = v - c;
    let (rf, gf, bf) = if h < 60.0 {
        (c, x, 0.0)
    } else if h < 120.0 {
        (x, c, 0.0)
    } else if h < 180.0 {
        (0.0, c, x)
    } else if h < 240.0 {
        (0.0, x, c)
    } else if h < 300.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    let r = ((rf + m) * 255.0).round().clamp(0.0, 255.0) as u32;
    let g = ((gf + m) * 255.0).round().clamp(0.0, 255.0) as u32;
    let b = ((bf + m) * 255.0).round().clamp(0.0, 255.0) as u32;
    (r << 16) | (g << 8) | b
}

#[inline]
fn blend_rgb(bg: u32, fg: u32, alpha: f32) -> u32 {
    let a = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    let br = ((bg >> 16) & 0xff) as f32;
    let bgc = ((bg >> 8) & 0xff) as f32;
    let bb = (bg & 0xff) as f32;
    let fr = ((fg >> 16) & 0xff) as f32;
    let fgc = ((fg >> 8) & 0xff) as f32;
    let fb = (fg & 0xff) as f32;
    let r = (br * inv + fr * a).round().clamp(0.0, 255.0) as u32;
    let g = (bgc * inv + fgc * a).round().clamp(0.0, 255.0) as u32;
    let b = (bb * inv + fb * a).round().clamp(0.0, 255.0) as u32;
    (r << 16) | (g << 8) | b
}

/// Paint an anti-aliased continuous HSV color wheel disc and selection reticle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_hsv_wheel(
    canvas: &mut Canvas,
    cx: f32,
    cy: f32,
    rad: f32,
    hue: f32,
    sat: f32,
    val: f32,
    bg_col: u32,
    scale: f32,
) {
    let border_w = 1.25 * scale;
    let outer_r = rad + border_w;
    let x0 = ((cx - outer_r - 2.0).floor() as i32).max(0);
    let x1 = ((cx + outer_r + 2.0).ceil() as i32).min(canvas.w - 1);
    let y0 = ((cy - outer_r - 2.0).floor() as i32).max(0);
    let y1 = ((cy + outer_r + 2.0).ceil() as i32).min(canvas.h - 1);
    let wheel_v = val.max(0.14);

    for y in y0..=y1 {
        let dy = y as f32 + 0.5 - cy;
        for x in x0..=x1 {
            let dx = x as f32 + 0.5 - cx;
            let dist = dx.hypot(dy);
            if dist > outer_r + 1.0 {
                continue;
            }
            let sat_p = (dist / rad).clamp(0.0, 1.0);
            let hue_p = dy.atan2(dx).to_degrees().rem_euclid(360.0);
            let disc_col = hsv_to_rgb(hue_p, sat_p, wheel_v);
            if dist <= rad - 0.6 {
                canvas.set(x, y, disc_col);
            } else {
                let inner_a = ((rad + 0.6 - dist) / 1.2).clamp(0.0, 1.0);
                let outer_a = ((outer_r + 0.6 - dist) / 1.2).clamp(0.0, 1.0);
                let c = blend_rgb(bg_col, 0x94a3b8, outer_a);
                let c = blend_rgb(c, disc_col, inner_a);
                canvas.set(x, y, c);
            }
        }
    }

    let ang = hue.to_radians();
    let rx = cx + sat.clamp(0.0, 1.0) * rad * ang.cos();
    let ry = cy + sat.clamp(0.0, 1.0) * rad * ang.sin();
    let cur_rgb = hsv_to_rgb(hue, sat, val);
    canvas.circle_2d(rx, ry, 6.8 * scale, 0x0f172a, 0x0f172a);
    canvas.circle_2d(rx, ry, 5.4 * scale, 0xffffff, 0xffffff);
    canvas.circle_2d(rx, ry, 3.6 * scale, cur_rgb, cur_rgb);
}

/// Paint a horizontal brightness/value gradient slider bar with draggable handle.
pub(crate) fn paint_value_bar(
    canvas: &mut Canvas,
    vr: Rect,
    hue: f32,
    sat: f32,
    val: f32,
    dragging: bool,
    scale: f32,
) {
    let inner_x0 = vr.0 + 1;
    let inner_x1 = (vr.0 + vr.2 - 1).max(inner_x0 + 1);
    let inner_y0 = vr.1 + 1;
    let inner_y1 = (vr.1 + vr.3 - 1).max(inner_y0 + 1);
    let span = (inner_x1 - inner_x0).max(1) as f32;
    for x in inner_x0..inner_x1 {
        let t = ((x - inner_x0) as f32 / span).clamp(0.0, 1.0);
        let col = hsv_to_rgb(hue, sat, t);
        for y in inner_y0..inner_y1 {
            canvas.set(x, y, col);
        }
    }
    canvas.rounded_rect(vr.0, vr.1, vr.2, vr.3, 4.0 * scale, 0x000000, 0x94a3b8, 0.0);

    let vx = inner_x0 as f32 + val.clamp(0.0, 1.0) * span;
    let vy = vr.1 as f32 + vr.3 as f32 * 0.5;
    let ring = if dragging { 0x2563eb } else { 0x0f172a };
    let cur_rgb = hsv_to_rgb(hue, sat, val);
    canvas.circle_2d(vx, vy, 7.2 * scale, ring, ring);
    canvas.circle_2d(vx, vy, 5.6 * scale, 0xffffff, 0xffffff);
    canvas.circle_2d(vx, vy, 3.8 * scale, cur_rgb, cur_rgb);
}

/// Hit test the color wheel disc (with slight rim margin for easy edge grabbing).
pub(crate) fn hit_wheel(cx: f32, cy: f32, rad: f32, pt: (f32, f32), scale: f32) -> bool {
    (pt.0 - cx).hypot(pt.1 - cy) <= rad + 6.0 * scale
}

/// Convert pointer position to `(hue_deg, sat)` relative to a wheel centered at `(cx, cy)`.
pub(crate) fn wheel_hs_from_point(cx: f32, cy: f32, rad: f32, pt: (f32, f32), prev_hue: f32) -> (f32, f32) {
    let dx = pt.0 - cx;
    let dy = pt.1 - cy;
    let dist = dx.hypot(dy);
    let sat = (dist / rad.max(1.0)).clamp(0.0, 1.0);
    let hue = if dist > 1e-3 {
        dy.atan2(dx).to_degrees().rem_euclid(360.0)
    } else {
        prev_hue
    };
    (hue, sat)
}

/// Hit test the horizontal brightness/value bar (with slight margin for easy thumb grabbing).
pub(crate) fn hit_value_bar(vr: Rect, pt: (f32, f32), scale: f32) -> bool {
    let pad = px(4, scale);
    let expanded = (vr.0 - pad, vr.1 - pad, vr.2 + 2 * pad, vr.3 + 2 * pad);
    rect::contains(expanded, pt)
}

/// Map pointer X coordinate to normalized value `[0.0, 1.0]` along the brightness bar.
pub(crate) fn value_from_x(vr: Rect, mx: f32) -> f32 {
    let span = (vr.2 - 2).max(1) as f32;
    ((mx - (vr.0 + 1) as f32) / span).clamp(0.0, 1.0)
}
