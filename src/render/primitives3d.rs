//! Các hình khối 3D kiểm tra độ sâu: hình cầu, hình trụ, đoạn thẳng 3D và nhãn trên mặt cầu.

use super::color::{lerp, shade};
use super::Canvas;
use font8x8::UnicodeFonts;

impl Canvas<'_> {
    /// Hình cầu 3D: tính độ sâu mặt trước z = cz + sqrt(r² - d²) tại từng điểm ảnh
    pub(crate) fn ball(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        r: f32,
        color: u32,
        picked: bool,
        outlined: bool,
        rim_scale: f32,
    ) {
        if r < 1e-3 {
            return;
        }
        let rim = if picked {
            3.0 * rim_scale
        } else if outlined {
            1.2 * rim_scale
        } else {
            0.0
        };
        let r2 = r * r;
        let soft_z = (r * 0.25).min(0.5);
        for py in ((y - r - 1.0) as i32).max(0)..((y + r + 2.0) as i32).min(self.h) {
            let dy = py as f32 + 0.5 - y;
            // Chỉ duyệt đoạn của hàng này nằm trong hình tròn
            let span = ((r + 1.0).powi(2) - dy * dy).max(0.0).sqrt();
            for px in ((x - span) as i32).max(0)..((x + span + 1.0) as i32).min(self.w) {
                let dx = px as f32 + 0.5 - x;
                let d2 = dx * dx + dy * dy;
                let d = d2.sqrt();
                let cover = r - d + 0.5;
                if cover <= 0.0 {
                    continue;
                }
                let pz = z + (r2 - d2).max(0.0).sqrt();
                let i = (py * self.w + px) as usize;
                if pz <= self.buf.z[i] - soft_z {
                    continue;
                }
                let (hx, hy) = (dx / r + 0.35, dy / r + 0.35);
                let light = hx * hx + hy * hy;
                let gloss = (1.0 - light * 6.0).max(0.0);
                let mut c = shade(color, (1.25 - 0.4 * light).max(0.55) + 0.5 * gloss * gloss);
                let edge = (d - (r - rim) + 0.5).clamp(0.0, 1.0);
                if edge > 0.0 {
                    let rim_color = if picked { 0xf59e0b } else { shade(color, 0.45) };
                    c = lerp(c, rim_color, edge);
                }
                self.plot(px, py, pz, c, cover, soft_z);
            }
        }
    }

    /// Liên kết dạng hình trụ 3D từ `a` tới `b`: phần nằm trong quả cầu có z nhỏ hơn nên tự động bị ẩn
    pub(crate) fn cylinder(&mut self, a: [f32; 3], b: [f32; 3], width: f32, color_a: u32, color_b: u32) {
        let (dx, dy, dz) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        let length = (dx * dx + dy * dy + dz * dz).sqrt();
        if length < 1e-5 {
            return;
        }
        let (ux, uy, uz) = (dx / length, dy / length, dz / length);
        let uxy2 = ux * ux + uy * uy;
        let uxy = uxy2.sqrt();
        let half = width * 0.5;
        let half2 = half * half;
        let reach = half + 1.0;
        let soft_z = (half * 0.5).min(0.5);
        let mid = length * 0.5;
        let top = ((a[1].min(b[1]) - reach) as i32).max(0);
        let bottom = ((a[1].max(b[1]) + reach + 1.0) as i32).min(self.h);
        for py in top..bottom {
            let y = py as f32 + 0.5;
            // Phần của đoạn thẳng đủ gần hàng này
            let (mut t0, mut t1) = (0.0f32, 1.0f32);
            if dy.abs() > 1e-3 {
                let (u, v) = ((y - reach - a[1]) / dy, (y + reach - a[1]) / dy);
                t0 = u.min(v).max(0.0);
                t1 = u.max(v).min(1.0);
                if t0 > t1 {
                    t0 = t0.min(1.0);
                    t1 = t0;
                }
            }
            let (xa, xb) = (a[0] + dx * t0, a[0] + dx * t1);
            let left = ((xa.min(xb) - reach) as i32).max(0);
            let right = ((xa.max(xb) + reach + 1.0) as i32).min(self.w);
            for px in left..right {
                let x = px as f32 + 0.5;
                let (qx, qy) = (x - a[0], y - a[1]);
                let (pz, s_hit, d_perp, cover, is_cap) = if uxy > 1e-4 {
                    let d_perp = (qx * uy - qy * ux).abs() / uxy;
                    let cover_side = half - d_perp + 0.5;
                    if cover_side <= 0.0 {
                        continue;
                    }
                    let s_xy = qx * ux + qy * uy;
                    let h = (half2 - d_perp * d_perp).max(0.0).sqrt() / uxy;
                    let c_mid = uz * s_xy / uxy2;
                    let (c_min, c_max) = (c_mid - h, c_mid + h);
                    if uz.abs() > 1e-4 {
                        let (z0, z1) = (-s_xy / uz, (length - s_xy) / uz);
                        let (p_min, p_max) = (z0.min(z1), z0.max(z1));
                        let end_margin = (c_max - p_min).min(p_max - c_min) * uz.abs() * uxy;
                        let cover_end = end_margin + 0.5;
                        if cover_end <= 0.0 {
                            continue;
                        }
                        let qz = c_max.clamp(p_min, p_max);
                        (a[2] + qz, s_xy + qz * uz, d_perp, cover_side.min(cover_end), p_max < c_max)
                    } else {
                        let cover_end = s_xy.min(length - s_xy) + 0.5;
                        if cover_end <= 0.0 {
                            continue;
                        }
                        (a[2] + c_max, s_xy, d_perp, cover_side.min(cover_end), false)
                    }
                } else {
                    // Trụ hướng thẳng dọc trục Z: hình chiếu là hình tròn mặt cắt
                    let d_perp = qx.hypot(qy);
                    let cover = half - d_perp + 0.5;
                    if cover <= 0.0 {
                        continue;
                    }
                    let (pz, s_hit) = if b[2] >= a[2] { (b[2], length) } else { (a[2], 0.0) };
                    (pz, s_hit, d_perp, cover, true)
                };

                let i = (py * self.w + px) as usize;
                if pz <= self.buf.z[i] - soft_z {
                    continue;
                }

                let base = if color_a == color_b {
                    color_a
                } else {
                    let mix = if uxy > 1e-4 {
                        ((s_hit - mid) * uxy + 0.5).clamp(0.0, 1.0)
                    } else if s_hit >= mid {
                        1.0
                    } else {
                        0.0
                    };
                    lerp(color_a, color_b, mix)
                };
                let shaded = if is_cap {
                    shade(base, 0.9)
                } else {
                    let across = (d_perp / half).min(1.0);
                    shade(base, 1.15 - 0.55 * across * across)
                };
                self.plot(px, py, pz, shaded, cover, soft_z);
            }
        }
    }

    /// Đoạn thẳng 3D khử răng cưa theo bộ đệm độ sâu (dùng cho khung ô mạng đơn vị)
    pub(crate) fn line_3d(&mut self, a: [f32; 3], b: [f32; 3], width: f32, color: u32) {
        let (dx, dy, dz) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        let l2 = dx * dx + dy * dy;
        let half = width * 0.5;
        let reach = half + 1.0;
        let top = ((a[1].min(b[1]) - reach) as i32).max(0);
        let bottom = ((a[1].max(b[1]) + reach + 1.0) as i32).min(self.h);
        for py in top..bottom {
            let y = py as f32 + 0.5;
            let (mut t0, mut t1) = (0.0f32, 1.0f32);
            if dy.abs() > 1e-3 {
                let (u, v) = ((y - reach - a[1]) / dy, (y + reach - a[1]) / dy);
                t0 = u.min(v).max(0.0);
                t1 = u.max(v).min(1.0);
                if t0 > t1 {
                    t0 = t0.min(1.0);
                    t1 = t0;
                }
            }
            let (xa, xb) = (a[0] + dx * t0, a[0] + dx * t1);
            let left = ((xa.min(xb) - reach) as i32).max(0);
            let right = ((xa.max(xb) + reach + 1.0) as i32).min(self.w);
            for px in left..right {
                let x = px as f32 + 0.5;
                let (d, pz) = if l2 > 1e-6 {
                    let t = (((x - a[0]) * dx + (y - a[1]) * dy) / l2).clamp(0.0, 1.0);
                    let d = (x - (a[0] + dx * t)).hypot(y - (a[1] + dy * t));
                    (d, a[2] + dz * t)
                } else {
                    ((x - a[0]).hypot(y - a[1]), a[2].max(b[2]))
                };
                let cover = half - d + 0.5;
                if cover <= 0.0 {
                    continue;
                }
                self.plot(px, py, pz, color, cover.min(1.0), 0.5);
            }
        }
    }

    /// Vẽ chữ gắn trên bề mặt trước của quả cầu 3D (bị che khuất nếu nằm sau nguyên tử/liên kết khác)
    pub(crate) fn text_on_ball(
        &mut self,
        x: i32,
        y: i32,
        text: &str,
        color: u32,
        scale: i32,
        cx: f32,
        cy: f32,
        cz: f32,
        r: f32,
    ) {
        let r2 = r * r;
        for (n, ch) in text.chars().enumerate() {
            let Some(glyph) = font8x8::BASIC_FONTS.get(ch) else {
                continue;
            };
            for (row, bits) in glyph.iter().enumerate() {
                for col in 0..8 {
                    if bits >> col & 1 == 0 {
                        continue;
                    }
                    for k in 0..scale * scale {
                        let px = x + (n as i32 * 8 + col) * scale + k % scale;
                        let py = y + row as i32 * scale + k / scale;
                        if px < 0 || py < 0 || px >= self.w || py >= self.h {
                            continue;
                        }
                        let (dx, dy) = (px as f32 + 0.5 - cx, py as f32 + 0.5 - cy);
                        let pz = cz + (r2 - (dx * dx + dy * dy)).max(0.0).sqrt() + 0.05;
                        self.plot(px, py, pz, color, 1.0, 0.0);
                    }
                }
            }
        }
    }
}
