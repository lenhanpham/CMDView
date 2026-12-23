//! Các phần tử 2D phủ lên trên (đoạn thẳng khử răng cưa, hình tròn biểu đồ, hộp chữ nhật và văn bản).

use super::color::{lerp, shade};
use super::Canvas;
use font8x8::UnicodeFonts;

impl Canvas<'_> {
    /// Đoạn thẳng 2D khử răng cưa vẽ đè lên khung hình đã hoàn thiện (dùng cho trục tọa độ)
    pub(crate) fn line_2d(&mut self, a: (f32, f32), b: (f32, f32), width: f32, color: u32) {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let half = width / 2.0;
        let reach = half + 1.0;
        let len2 = (dx * dx + dy * dy).max(1e-6);
        let top = ((a.1.min(b.1) - reach) as i32).max(0);
        let bottom = ((a.1.max(b.1) + reach + 1.0) as i32).min(self.h);
        for py in top..bottom {
            let y = py as f32 + 0.5;
            let (mut t0, mut t1) = (0.0f32, 1.0f32);
            if dy.abs() > 1e-3 {
                let (u, v) = ((y - reach - a.1) / dy, (y + reach - a.1) / dy);
                t0 = u.min(v).max(0.0);
                t1 = u.max(v).min(1.0);
                if t0 > t1 {
                    t0 = t0.min(1.0);
                    t1 = t0;
                }
            }
            let (xa, xb) = (a.0 + dx * t0, a.0 + dx * t1);
            let left = ((xa.min(xb) - reach) as i32).max(0);
            let right = ((xa.max(xb) + reach + 1.0) as i32).min(self.w);
            for px in left..right {
                let x = px as f32 + 0.5;
                let t = (((x - a.0) * dx + (y - a.1) * dy) / len2).clamp(0.0, 1.0);
                let (ex, ey) = (x - a.0 - dx * t, y - a.1 - dy * t);
                let cover = (half - (ex * ex + ey * ey).sqrt() + 0.5).clamp(0.0, 1.0);
                if cover <= 0.0 {
                    continue;
                }
                let across = (((x - a.0) * dy - (y - a.1) * dx).abs() / len2.sqrt() / half).min(1.0);
                let c = shade(color, 1.15 - 0.55 * across * across);
                let i = (py * self.w + px) as usize;
                self.px[i] = lerp(self.px[i], c, cover);
            }
        }
    }

    /// Vẽ hình tròn 2D khử răng cưa có viền (dùng cho các điểm dữ liệu trên biểu đồ)
    pub(crate) fn circle_2d(&mut self, cx: f32, cy: f32, r: f32, fill: u32, border: u32) {
        let reach = r + 1.5;
        for py in ((cy - reach) as i32).max(0)..((cy + reach + 1.0) as i32).min(self.h) {
            let dy = py as f32 + 0.5 - cy;
            for px in ((cx - reach) as i32).max(0)..((cx + reach + 1.0) as i32).min(self.w) {
                let dx = px as f32 + 0.5 - cx;
                let d = dx.hypot(dy);
                let cover = (r + 0.5 - d).clamp(0.0, 1.0);
                if cover <= 0.0 {
                    continue;
                }
                let edge = (d - (r - 1.2) + 0.5).clamp(0.0, 1.0);
                let c = if edge > 0.0 { lerp(fill, border, edge) } else { fill };
                let i = (py * self.w + px) as usize;
                self.px[i] = lerp(self.px[i], c, cover);
            }
        }
    }

    /// Vẽ hộp chữ nhật bán trong suốt có viền mảnh (dùng cho bảng thông tin)
    pub(crate) fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, fill: u32, border: u32, alpha: f32) {
        let (x0, y0) = (x.max(0), y.max(0));
        let (x1, y1) = ((x + w).min(self.w), (y + h).min(self.h));
        for py in y0..y1 {
            let on_y = py == y || py == y + h - 1;
            for px in x0..x1 {
                let on_x = px == x || px == x + w - 1;
                let i = (py * self.w + px) as usize;
                self.px[i] = if on_x || on_y {
                    border
                } else {
                    lerp(self.px[i], fill, alpha)
                };
            }
        }
    }

    /// Vẽ hộp chữ nhật bo góc khử răng cưa với viền mảnh 1 px (đồng nhất độ mờ `alpha` cho cả nền và viền)
    pub(crate) fn rounded_rect(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        radius: f32,
        fill: u32,
        border: u32,
        alpha: f32,
    ) {
        if w <= 0 || h <= 0 {
            return;
        }
        let r = radius.max(0.0).min(w as f32 * 0.5).min(h as f32 * 0.5);
        let cx = x as f32 + w as f32 * 0.5;
        let cy = y as f32 + h as f32 * 0.5;
        let hx = w as f32 * 0.5 - r;
        let hy = h as f32 * 0.5 - r;
        let (x0, y0) = ((x - 1).max(0), (y - 1).max(0));
        let (x1, y1) = ((x + w + 1).min(self.w), (y + h + 1).min(self.h));
        for py in y0..y1 {
            let dy = (py as f32 + 0.5 - cy).abs() - hy;
            let qy = dy.max(0.0);
            for px in x0..x1 {
                let dx = (px as f32 + 0.5 - cx).abs() - hx;
                let sd = dx.max(0.0).hypot(qy) + dx.max(dy).min(0.0) - r;
                let cover = (0.5 - sd).clamp(0.0, 1.0);
                if cover <= 0.0 {
                    continue;
                }
                let edge = (sd + 1.5).clamp(0.0, 1.0);
                let c = if edge > 0.0 { lerp(fill, border, edge) } else { fill };
                let i = (py * self.w + px) as usize;
                self.px[i] = lerp(self.px[i], c, cover * alpha);
            }
        }
    }

    /// Đo chiều rộng (pixel) của chuỗi văn bản thường (`text`) tại hệ số tỷ lệ `scale` (hỗ trợ DPI lẻ như 1.25, 1.5)
    pub(crate) fn measure_text(text: &str, scale: f32) -> i32 {
        Self::measure_text_ui(text, 12.0 * scale, false)
    }

    /// Đo chiều rộng (pixel) của chuỗi văn bản UI tại cỡ chữ `px_size` (em-height)
    pub(crate) fn measure_text_ui(text: &str, px_size: f32, bold: bool) -> i32 {
        super::font::measure_text(text, px_size, bold).ceil() as i32
    }

    /// Vẽ văn bản mượt (TrueType khử răng cưa, tự lùi về font8x8 nếu thiếu phông hệ thống).
    /// Tọa độ `y` tương thích quy ước cũ (mép trên hộp chữ cao `8 * scale`), tự căn giữa theo `cap_height`.
    pub(crate) fn text(&mut self, x: i32, y: i32, text: &str, color: u32, scale: f32) {
        let cy = y + (4.0 * scale).round() as i32;
        self.text_ui(x, cy, text, color, 12.0 * scale, false, 1.0);
    }

    /// Vẽ văn bản mượt căn giữa theo chiều dọc quanh `y_center` tại cỡ `px_size`, hỗ trợ `bold` và `alpha`.
    pub(crate) fn text_ui(
        &mut self,
        x: i32,
        y_center: i32,
        text: &str,
        color: u32,
        px_size: f32,
        bold: bool,
        alpha: f32,
    ) {
        let a = alpha.clamp(0.0, 1.0);
        if a <= 0.0 || text.is_empty() {
            return;
        }
        if let Some(glyphs) = super::font::layout_glyphs(text, px_size, bold) {
            let cap_h = super::font::cap_height(px_size, bold);
            let base_y = (y_center as f32 + cap_h * 0.5).round() as i32;
            for (gx_f, g) in glyphs {
                if g.w <= 0 || g.h <= 0 {
                    continue;
                }
                let x0 = x + gx_f.round() as i32 + g.xmin;
                let y0 = base_y + g.ymin;
                for row in 0..g.h {
                    let py = y0 + row;
                    if py < 0 || py >= self.h {
                        continue;
                    }
                    let row_off = (row * g.w) as usize;
                    let dst_row = (py * self.w) as usize;
                    for col in 0..g.w {
                        let cov = g.alpha[row_off + col as usize];
                        if cov == 0 {
                            continue;
                        }
                        let px = x0 + col;
                        if px < 0 || px >= self.w {
                            continue;
                        }
                        let eff = (cov as f32 / 255.0) * a;
                        let i = dst_row + px as usize;
                        self.px[i] = if eff >= 0.999 {
                            color
                        } else {
                            lerp(self.px[i], color, eff)
                        };
                    }
                }
            }
            return;
        }
        // Fallback sang font8x8 nếu hệ thống không có phông TrueType
        let s = (px_size / 12.0).round().max(1.0) as i32;
        self.text_8x8_fallback(x, y_center - 4 * s, text, color, a, s);
    }

    fn text_8x8_fallback(&mut self, x: i32, y: i32, text: &str, color: u32, alpha: f32, scale: i32) {
        let mut cursor = x;
        for ch in text.chars() {
            if ch == ' ' {
                cursor += 4 * scale;
                continue;
            }
            let Some(glyph) = font8x8::BASIC_FONTS.get(ch) else {
                continue;
            };
            let (mut min_c, mut max_c) = (8i32, -1i32);
            for &bits in &glyph {
                for col in 0..8 {
                    if bits >> col & 1 != 0 {
                        min_c = min_c.min(col);
                        max_c = max_c.max(col);
                    }
                }
            }
            if max_c < min_c {
                cursor += 4 * scale;
                continue;
            }
            for (row, &bits) in glyph.iter().enumerate() {
                for col in min_c..=max_c {
                    if bits >> col & 1 == 0 {
                        continue;
                    }
                    let gx = cursor + (col - min_c) * scale;
                    let gy = y + row as i32 * scale;
                    for dy in 0..scale {
                        for dx in 0..scale {
                            let (px, py) = (gx + dx, gy + dy);
                            if px >= 0 && py >= 0 && px < self.w && py < self.h {
                                let i = (py * self.w + px) as usize;
                                self.px[i] = if alpha >= 0.999 {
                                    color
                                } else {
                                    lerp(self.px[i], color, alpha)
                                };
                            }
                        }
                    }
                }
            }
            cursor += (max_c - min_c + 2) * scale;
        }
    }
}
