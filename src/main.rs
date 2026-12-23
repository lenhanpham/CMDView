#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
// Vẽ hoàn toàn bằng CPU (softbuffer): không cần OpenGL, DirectX hay driver GPU
mod bonds;
mod dcd;
mod elements;
mod export;
mod formats;
mod trajectory;
mod vibrations;
use bonds::{Bond, Method};
use font8x8::UnicodeFonts;
use std::{num::NonZeroU32, path::{Path, PathBuf}, rc::Rc, time::{Duration, Instant}};
use trajectory::{CalcKind, EnergyUnit, Program, Trajectory};
use vibrations::Vibrations;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, ModifiersState, NamedKey};
use winit::window::{Icon, Window, WindowId};

#[derive(Clone)]
struct Atom { s: String, p: [f32; 3] }

/// (màu, bán kính cộng hóa trị, bán kính van der Waals)
fn element(s: &str) -> (u32, f32, f32) {
    elements::TABLE.iter().find(|e| e.0 == s).map_or(elements::UNKNOWN, |e| (e.1, e.2, e.3))
}
fn is_metal(s: &str) -> bool {
    !["H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Ge", "As", "Se", "Br", "Kr",
      "Sb", "Te", "I", "Xe", "At", "Rn"].contains(&s)
}
/// Chấp nhận "CL", "cr1" hoặc số hiệu nguyên tử "24"; D (deuteri) coi như H
fn symbol(raw: &str) -> String {
    if let Ok(z) = raw.parse::<usize>() {
        if let Some(e) = elements::TABLE.get(z.wrapping_sub(1)) { return e.0.to_string(); }
    }
    let name: String = raw.chars().take_while(|c| c.is_alphabetic()).enumerate()
        .map(|(i, c)| if i == 0 { c.to_ascii_uppercase() } else { c.to_ascii_lowercase() })
        .collect();
    if name == "D" { "H".into() } else { name }
}
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn len(a: [f32; 3]) -> f32 { dot(a, a).sqrt() }


const MAX_ZOOM: f32 = 8.0;
const STRIDES: [usize; 7] = [1, 2, 5, 10, 50, 100, 500];

/// Bộ đệm độ sâu và lớp viền bán trong suốt phía trước (tái sử dụng giữa các khung hình)
#[derive(Default)]
struct Buffers {
    z: Vec<f32>,
    fg_px: Vec<u32>,
    fg_cov: Vec<u8>,
    fg_z: Vec<f32>,
}

impl Buffers {
    fn reset(&mut self, len: usize) {
        if self.z.len() != len {
            self.z.resize(len, f32::NEG_INFINITY);
            self.fg_px.resize(len, 0);
            self.fg_cov.resize(len, 0);
            self.fg_z.resize(len, f32::NEG_INFINITY);
        }
        self.z.fill(f32::NEG_INFINITY);
        self.fg_cov.fill(0);
    }
}

/// Vẽ 3D theo độ sâu tại từng điểm ảnh (z lớn hơn = gần người nhìn hơn).
/// Lớp đặc gần nhất nằm trong `px`/`z`, lớp viền bán trong suốt phía trước nằm trong `fg_*` để khử răng cưa.
struct Canvas<'a> { px: &'a mut [u32], buf: &'a mut Buffers, w: i32, h: i32 }

impl Canvas<'_> {
    fn set(&mut self, x: i32, y: i32, color: u32) {
        if x >= 0 && y >= 0 && x < self.w && y < self.h {
            self.px[(y * self.w + x) as usize] = color;
        }
    }
    /// Ghi một điểm ảnh 3D với độ sâu `z`, độ phủ `cover` và vùng giao cắt mượt `soft_z`
    fn plot(&mut self, x: i32, y: i32, z: f32, color: u32, cover: f32, soft_z: f32) {
        let i = (y * self.w + x) as usize;
        let bg_z = self.buf.z[i];
        let z_cov = if soft_z > 0.0 && bg_z.is_finite() {
            let dz = z - bg_z;
            if dz <= -soft_z { return; }
            if dz >= soft_z { 1.0 } else { (dz / (2.0 * soft_z) + 0.5).clamp(0.0, 1.0) }
        } else {
            if z <= bg_z { return; }
            1.0
        };

        if cover >= 1.0 {
            if z_cov >= 1.0 {
                self.px[i] = color;
                self.buf.z[i] = z;
                if self.buf.fg_cov[i] > 0 && z >= self.buf.fg_z[i] {
                    self.buf.fg_cov[i] = 0;
                }
            } else {
                self.px[i] = lerp(self.px[i], color, z_cov);
                if z > bg_z {
                    self.buf.z[i] = z;
                    if self.buf.fg_cov[i] > 0 && z >= self.buf.fg_z[i] {
                        self.buf.fg_cov[i] = 0;
                    }
                }
            }
            return;
        }

        let a = ((cover * z_cov).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
        if a == 0 { return; }
        let old_cov = self.buf.fg_cov[i] as u32;
        if old_cov == 0 {
            self.buf.fg_px[i] = scale_rgb(color, a);
            self.buf.fg_cov[i] = a as u8;
            self.buf.fg_z[i] = z;
        } else if z > self.buf.fg_z[i] {
            // Viền mới nằm phía trước viền cũ: new OVER old
            let keep = 255 - a;
            self.buf.fg_px[i] = add_rgb(scale_rgb(color, a), scale_rgb(self.buf.fg_px[i], keep));
            self.buf.fg_cov[i] = (a + (old_cov * keep + 127) / 255).min(255) as u8;
            self.buf.fg_z[i] = z;
        } else {
            // Viền mới nằm phía sau viền cũ: new UNDER old
            let add = (a * (255 - old_cov) + 127) / 255;
            if add == 0 { return; }
            self.buf.fg_px[i] = add_rgb(self.buf.fg_px[i], scale_rgb(color, add));
            self.buf.fg_cov[i] = (old_cov + add).min(255) as u8;
        }
    }
    /// Ghép lớp viền khử răng cưa lên lớp nền 3D đã vẽ
    fn resolve(&mut self) {
        for i in 0..self.px.len() {
            let cov = self.buf.fg_cov[i] as u32;
            if cov == 0 { continue; }
            self.px[i] = add_rgb(self.buf.fg_px[i], scale_rgb(self.px[i], 255 - cov));
        }
    }
    /// Hình cầu 3D: tính độ sâu mặt trước z = cz + sqrt(r² - d²) tại từng điểm ảnh
    fn ball(&mut self, x: f32, y: f32, z: f32, r: f32, color: u32, picked: bool, outlined: bool, rim_scale: f32) {
        if r < 1e-3 { return; }
        let rim = if picked { 3.0 * rim_scale } else if outlined { 1.2 * rim_scale } else { 0.0 };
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
                if cover <= 0.0 { continue; }
                let pz = z + (r2 - d2).max(0.0).sqrt();
                let i = (py * self.w + px) as usize;
                if pz <= self.buf.z[i] - soft_z { continue; }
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
    fn cylinder(&mut self, a: [f32; 3], b: [f32; 3], width: f32, color_a: u32, color_b: u32) {
        let (dx, dy, dz) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        let length = (dx * dx + dy * dy + dz * dz).sqrt();
        if length < 1e-5 { return; }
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
                if t0 > t1 { t0 = t0.min(1.0); t1 = t0; }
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
                    if cover_side <= 0.0 { continue; }
                    let s_xy = qx * ux + qy * uy;
                    let h = (half2 - d_perp * d_perp).max(0.0).sqrt() / uxy;
                    let c_mid = uz * s_xy / uxy2;
                    let (c_min, c_max) = (c_mid - h, c_mid + h);
                    if uz.abs() > 1e-4 {
                        let (z0, z1) = (-s_xy / uz, (length - s_xy) / uz);
                        let (p_min, p_max) = (z0.min(z1), z0.max(z1));
                        let end_margin = (c_max - p_min).min(p_max - c_min) * uz.abs() * uxy;
                        let cover_end = end_margin + 0.5;
                        if cover_end <= 0.0 { continue; }
                        let qz = c_max.clamp(p_min, p_max);
                        (a[2] + qz, s_xy + qz * uz, d_perp, cover_side.min(cover_end), p_max < c_max)
                    } else {
                        let cover_end = s_xy.min(length - s_xy) + 0.5;
                        if cover_end <= 0.0 { continue; }
                        (a[2] + c_max, s_xy, d_perp, cover_side.min(cover_end), false)
                    }
                } else {
                    // Trụ hướng thẳng dọc trục Z: hình chiếu là hình tròn mặt cắt
                    let d_perp = qx.hypot(qy);
                    let cover = half - d_perp + 0.5;
                    if cover <= 0.0 { continue; }
                    let (pz, s_hit) = if b[2] >= a[2] { (b[2], length) } else { (a[2], 0.0) };
                    (pz, s_hit, d_perp, cover, true)
                };

                let i = (py * self.w + px) as usize;
                if pz <= self.buf.z[i] - soft_z { continue; }

                let base = if color_a == color_b {
                    color_a
                } else {
                    let mix = if uxy > 1e-4 {
                        ((s_hit - mid) * uxy + 0.5).clamp(0.0, 1.0)
                    } else {
                        if s_hit >= mid { 1.0 } else { 0.0 }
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
    fn line_3d(&mut self, a: [f32; 3], b: [f32; 3], width: f32, color: u32) {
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
                if t0 > t1 { t0 = t0.min(1.0); t1 = t0; }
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
                if cover <= 0.0 { continue; }
                self.plot(px, py, pz, color, cover.min(1.0), 0.5);
            }
        }
    }
    /// Đoạn thẳng 2D khử răng cưa vẽ đè lên khung hình đã hoàn thiện (dùng cho trục tọa độ)
    fn line_2d(&mut self, a: (f32, f32), b: (f32, f32), width: f32, color: u32) {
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
                if t0 > t1 { t0 = t0.min(1.0); t1 = t0; }
            }
            let (xa, xb) = (a.0 + dx * t0, a.0 + dx * t1);
            let left = ((xa.min(xb) - reach) as i32).max(0);
            let right = ((xa.max(xb) + reach + 1.0) as i32).min(self.w);
            for px in left..right {
                let x = px as f32 + 0.5;
                let t = (((x - a.0) * dx + (y - a.1) * dy) / len2).clamp(0.0, 1.0);
                let (ex, ey) = (x - a.0 - dx * t, y - a.1 - dy * t);
                let cover = (half - (ex * ex + ey * ey).sqrt() + 0.5).clamp(0.0, 1.0);
                if cover <= 0.0 { continue; }
                let across = (((x - a.0) * dy - (y - a.1) * dx).abs() / len2.sqrt() / half).min(1.0);
                let c = shade(color, 1.15 - 0.55 * across * across);
                let i = (py * self.w + px) as usize;
                self.px[i] = lerp(self.px[i], c, cover);
            }
        }
    }
    /// Vẽ chữ gắn trên bề mặt trước của quả cầu 3D (bị che khuất nếu nằm sau nguyên tử/liên kết khác)
    fn text_on_ball(&mut self, x: i32, y: i32, text: &str, color: u32, scale: i32, cx: f32, cy: f32, cz: f32, r: f32) {
        let r2 = r * r;
        for (n, ch) in text.chars().enumerate() {
            let Some(glyph) = font8x8::BASIC_FONTS.get(ch) else { continue };
            for (row, bits) in glyph.iter().enumerate() {
                for col in 0..8 {
                    if bits >> col & 1 == 0 { continue; }
                    for k in 0..scale * scale {
                        let px = x + (n as i32 * 8 + col) * scale + k % scale;
                        let py = y + row as i32 * scale + k / scale;
                        if px < 0 || py < 0 || px >= self.w || py >= self.h { continue; }
                        let (dx, dy) = (px as f32 + 0.5 - cx, py as f32 + 0.5 - cy);
                        let pz = cz + (r2 - (dx * dx + dy * dy)).max(0.0).sqrt() + 0.05;
                        self.plot(px, py, pz, color, 1.0, 0.0);
                    }
                }
            }
        }
    }
    /// Vẽ hình tròn 2D khử răng cưa có viền (dùng cho các điểm dữ liệu trên biểu đồ)
    fn circle_2d(&mut self, cx: f32, cy: f32, r: f32, fill: u32, border: u32) {
        let reach = r + 1.5;
        for py in ((cy - reach) as i32).max(0)..((cy + reach + 1.0) as i32).min(self.h) {
            let dy = py as f32 + 0.5 - cy;
            for px in ((cx - reach) as i32).max(0)..((cx + reach + 1.0) as i32).min(self.w) {
                let dx = px as f32 + 0.5 - cx;
                let d = dx.hypot(dy);
                let cover = (r + 0.5 - d).clamp(0.0, 1.0);
                if cover <= 0.0 { continue; }
                let edge = (d - (r - 1.2) + 0.5).clamp(0.0, 1.0);
                let c = if edge > 0.0 { lerp(fill, border, edge) } else { fill };
                let i = (py * self.w + px) as usize;
                self.px[i] = lerp(self.px[i], c, cover);
            }
        }
    }
    /// Vẽ hộp chữ nhật bán trong suốt có viền mảnh (dùng cho bảng thông tin)
    fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, fill: u32, border: u32, alpha: f32) {
        let (x0, y0) = (x.max(0), y.max(0));
        let (x1, y1) = ((x + w).min(self.w), (y + h).min(self.h));
        for py in y0..y1 {
            let on_y = py == y || py == y + h - 1;
            for px in x0..x1 {
                let on_x = px == x || px == x + w - 1;
                let i = (py * self.w + px) as usize;
                self.px[i] = if on_x || on_y { border } else { lerp(self.px[i], fill, alpha) };
            }
        }
    }
    fn text(&mut self, x: i32, y: i32, text: &str, color: u32, scale: i32) {
        for (n, ch) in text.chars().enumerate() {
            let Some(glyph) = font8x8::BASIC_FONTS.get(ch) else { continue };
            for (row, bits) in glyph.iter().enumerate() {
                for col in 0..8 {
                    if bits >> col & 1 == 0 { continue; }
                    for k in 0..scale * scale {
                        self.set(x + (n as i32 * 8 + col) * scale + k % scale, y + row as i32 * scale + k / scale, color);
                    }
                }
            }
        }
    }
}

fn scale_rgb(c: u32, f: u32) -> u32 {
    let part = |s: u32| (((c >> s & 255) * f + 127) / 255) << s;
    part(16) | part(8) | part(0)
}

fn add_rgb(a: u32, b: u32) -> u32 {
    let part = |s: u32| ((a >> s & 255) + (b >> s & 255)).min(255) << s;
    part(16) | part(8) | part(0)
}

fn lerp(a: u32, b: u32, t: f32) -> u32 {
    let part = |s: u32| (((a >> s & 255) as f32 * (1.0 - t) + (b >> s & 255) as f32 * t) as u32) << s;
    part(16) | part(8) | part(0)
}

fn shade(c: u32, f: f32) -> u32 {
    let part = |s: u32| (((c >> s & 255) as f32 * f) as u32).min(255) << s;
    part(16) | part(8) | part(0)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Style { BallAndStick, Sphere, Stick }

struct PlotLayout {
    plot_r: (i32, i32, i32, i32),
    prev_r: (i32, i32, i32, i32),
    play_r: (i32, i32, i32, i32),
    next_r: (i32, i32, i32, i32),
    stride_minus_r: (i32, i32, i32, i32),
    stride_plus_r: (i32, i32, i32, i32),
    unit_r: (i32, i32, i32, i32),
    csv_r: (i32, i32, i32, i32),
}

struct VibLayout {
    play_r: (i32, i32, i32, i32),
    minus_r: (i32, i32, i32, i32),
    plus_r: (i32, i32, i32, i32),
    vec_r: (i32, i32, i32, i32),
    ir_r: (i32, i32, i32, i32),
    csv_r: (i32, i32, i32, i32),
    coords_r: (i32, i32, i32, i32),
    scale_lbl_x: i32,
    scale_r: (i32, i32, i32, i32),
    table_top: i32,
    row_h: i32,
}

struct IrLayout {
    plot_r: (i32, i32, i32, i32),
    grid_r: (i32, i32, i32, i32),
    sticks_r: (i32, i32, i32, i32),
    mode_r: (i32, i32, i32, i32),
    png_r: (i32, i32, i32, i32),
    csv_r: (i32, i32, i32, i32),
}

struct ExportBoxLayout {
    box_r: (i32, i32, i32, i32),
    field_r: (i32, i32, i32, i32),
    ok_r: (i32, i32, i32, i32),
    cancel_r: (i32, i32, i32, i32),
}

struct TrajBoxLayout {
    box_r: (i32, i32, i32, i32),
    field_r: [(i32, i32, i32, i32); 3],
    ok_r: (i32, i32, i32, i32),
    cancel_r: (i32, i32, i32, i32),
}

enum PendingTraj {
    Dcd(PathBuf),
    Indexed(Trajectory),
}

struct TrajPrompt {
    program: Program,
    path: PathBuf,
    natom: usize,
    total_frames: usize,
    pending: PendingTraj,
    fields: [TextInput; 3], // 0: Start frame, 1: Stop frame, 2: Interval
    focused: usize,
}

/// Ô nhập số hỗ trợ con trỏ trái/phải, bôi đen bằng chuột hoặc Shift+phím mũi tên, Ctrl+A, Backspace, Delete
struct TextInput {
    text: String,
    cursor: usize,
    anchor: usize,
    dragging: bool,
    select_all_on_up: bool,
    last_click: Option<(Instant, f32)>,
    allow_dot: bool,
    max_len: usize,
}

impl TextInput {
    fn new_selected(text: String, allow_dot: bool, max_len: usize) -> Self {
        let len = text.len();
        Self {
            text,
            cursor: len,
            anchor: 0,
            dragging: false,
            select_all_on_up: false,
            last_click: None,
            allow_dot,
            max_len,
        }
    }

    fn sel_range(&self) -> (usize, usize) {
        (self.anchor.min(self.cursor), self.anchor.max(self.cursor))
    }

    fn has_selection(&self) -> bool {
        self.anchor != self.cursor
    }

    fn select_all(&mut self) {
        self.anchor = 0;
        self.cursor = self.text.len();
    }

    fn delete_selection(&mut self) -> bool {
        let (s0, s1) = self.sel_range();
        if s0 < s1 {
            self.text.drain(s0..s1);
            self.cursor = s0;
            self.anchor = s0;
            true
        } else {
            false
        }
    }

    fn char_index_at(&self, mouse_x: f32, field_x: i32, scale: i32) -> usize {
        let tx = (field_x + 6 * scale) as f32;
        let cw = (8 * scale) as f32;
        ((mouse_x - tx) / cw).round().clamp(0.0, self.text.len() as f32) as usize
    }

    fn mouse_down(&mut self, mouse_x: f32, field_x: i32, scale: i32, just_opened: bool) {
        let now = Instant::now();
        let is_double = !just_opened
            && self.last_click.is_some_and(|(t, px)| {
                now.duration_since(t) <= Duration::from_millis(400) && (mouse_x - px).abs() <= 6.0 * scale as f32
            });
        if is_double {
            self.select_all();
            self.dragging = false;
            self.select_all_on_up = false;
            self.last_click = None;
            return;
        }
        let idx = self.char_index_at(mouse_x, field_x, scale);
        self.anchor = idx;
        self.cursor = idx;
        self.dragging = true;
        self.select_all_on_up = just_opened;
        self.last_click = Some((now, mouse_x));
    }

    fn mouse_move(&mut self, mouse_x: f32, field_x: i32, scale: i32) -> bool {
        if !self.dragging { return false; }
        let idx = self.char_index_at(mouse_x, field_x, scale);
        if idx != self.cursor {
            self.cursor = idx;
            if idx != self.anchor {
                self.select_all_on_up = false;
            }
            true
        } else {
            false
        }
    }

    fn mouse_up(&mut self) {
        if self.dragging {
            self.dragging = false;
            if self.select_all_on_up && self.cursor == self.anchor {
                self.select_all();
            }
            self.select_all_on_up = false;
        }
    }

    fn handle_key(&mut self, key: &Key, mods: ModifiersState) -> bool {
        self.last_click = None;
        let shift = mods.shift_key();
        match key.as_ref() {
            Key::Named(NamedKey::ArrowLeft) => {
                if shift {
                    self.cursor = self.cursor.saturating_sub(1);
                } else if self.has_selection() {
                    let s = self.sel_range().0;
                    self.cursor = s;
                    self.anchor = s;
                } else {
                    self.cursor = self.cursor.saturating_sub(1);
                    self.anchor = self.cursor;
                }
                true
            }
            Key::Named(NamedKey::ArrowRight) => {
                if shift {
                    self.cursor = (self.cursor + 1).min(self.text.len());
                } else if self.has_selection() {
                    let e = self.sel_range().1;
                    self.cursor = e;
                    self.anchor = e;
                } else {
                    self.cursor = (self.cursor + 1).min(self.text.len());
                    self.anchor = self.cursor;
                }
                true
            }
            Key::Named(NamedKey::Home) => {
                self.cursor = 0;
                if !shift { self.anchor = 0; }
                true
            }
            Key::Named(NamedKey::End) => {
                self.cursor = self.text.len();
                if !shift { self.anchor = self.cursor; }
                true
            }
            Key::Character("\u{0001}") => {
                self.select_all();
                true
            }
            Key::Character("a" | "A") if mods.control_key() => {
                self.select_all();
                true
            }
            Key::Named(NamedKey::Backspace) => {
                if !self.delete_selection() && self.cursor > 0 {
                    self.text.remove(self.cursor - 1);
                    self.cursor -= 1;
                    self.anchor = self.cursor;
                }
                true
            }
            Key::Named(NamedKey::Delete) => {
                if !self.delete_selection() && self.cursor < self.text.len() {
                    self.text.remove(self.cursor);
                    self.anchor = self.cursor;
                }
                true
            }
            Key::Character(s) if s.len() == 1 => {
                let ch = s.as_bytes()[0];
                if ch.is_ascii_digit() || (self.allow_dot && ch == b'.') {
                    let (s0, s1) = self.sel_range();
                    if ch == b'.' && (self.text[..s0].contains('.') || self.text[s1..].contains('.')) {
                        return true;
                    }
                    let new_len = self.text.len() - (s1 - s0) + 1;
                    if new_len <= self.max_len {
                        self.delete_selection();
                        self.text.insert(self.cursor, ch as char);
                        self.cursor += 1;
                        self.anchor = self.cursor;
                    }
                    true
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn paint(&self, canvas: &mut Canvas, r: (i32, i32, i32, i32), scale: i32) {
        canvas.rect(r.0, r.1, r.2, r.3, 0xffffff, 0x2563eb, 1.0);
        let tx = r.0 + 6 * scale;
        let ty = r.1 + (r.3 - 8 * scale) / 2;
        let (s0, s1) = self.sel_range();
        if s0 < s1 {
            let sx = tx + s0 as i32 * 8 * scale;
            let sw = (s1 - s0) as i32 * 8 * scale;
            let sy = (ty - 2 * scale).max(r.1 + 1);
            let sh = (12 * scale).min(r.3 - 2);
            canvas.rect(sx, sy, sw, sh, 0x2563eb, 0x2563eb, 1.0);
            canvas.text(tx, ty, &self.text[..s0], 0x0f172a, scale);
            canvas.text(sx, ty, &self.text[s0..s1], 0xffffff, scale);
            canvas.text(sx + sw, ty, &self.text[s1..], 0x0f172a, scale);
        } else {
            canvas.text(tx, ty, &self.text, 0x0f172a, scale);
            let cx = (tx + self.cursor as i32 * 8 * scale - scale).clamp(r.0 + 2, r.0 + r.2 - 3);
            let cy = (ty - 2 * scale).max(r.1 + 1);
            let ch = (12 * scale).min(r.3 - 2);
            canvas.rect(cx, cy, (2 * scale).max(1), ch, 0x0f172a, 0x0f172a, 1.0);
        }
    }
}

struct App {
    window: Option<Rc<Window>>,
    surface: Option<softbuffer::Surface<Rc<Window>, Rc<Window>>>,
    plot_window: Option<Rc<Window>>,
    plot_surface: Option<softbuffer::Surface<Rc<Window>, Rc<Window>>>,
    plot_mouse: (f32, f32),
    plot_size: (i32, i32),
    plot_hover: Option<usize>,
    plot_dragging: bool,
    want_plot_window: bool,
    trajectory: Option<Trajectory>,
    trajectory_path: Option<PathBuf>,
    frame_buf: Vec<[f32; 3]>,
    step_label: Option<String>,
    current_step: usize,
    stride_idx: usize,
    energy_unit: EnergyUnit,
    playing: bool,
    next_frame: Option<Instant>,
    vib_window: Option<Rc<Window>>,
    vib_surface: Option<softbuffer::Surface<Rc<Window>, Rc<Window>>>,
    vib_mouse: (f32, f32),
    vib_size: (i32, i32),
    vib_hover: Option<usize>,
    vib_scroll: usize,
    want_vib_window: bool,
    vibrations: Option<Vibrations>,
    vib_mode: Option<usize>,
    vib_playing: bool,
    vib_amp: f32,
    vib_phase: f32,
    vib_last_tick: Option<Instant>,
    vib_vectors: bool,
    vib_scale_factor: f32,
    vib_scale_input: Option<TextInput>,
    ir_window: Option<Rc<Window>>,
    ir_surface: Option<softbuffer::Surface<Rc<Window>, Rc<Window>>>,
    ir_mouse: (f32, f32),
    ir_size: (i32, i32),
    ir_transmittance: bool,
    ir_show_sticks: bool,
    ir_show_grid: bool,
    want_ir_window: bool,
    atoms: Vec<Atom>,
    bonds: Vec<Bond>,
    pairs: Vec<(usize, usize)>,
    grid_head: Vec<u32>,
    grid_next: Vec<u32>,
    grid_cell: Vec<[i32; 3]>,
    file_bonds: formats::FileBonds,
    cell: Option<[f64; 6]>,
    show_cell: bool,
    method: Method,
    kekule: bool,
    view: Vec<(f32, f32, f32, f32)>, // x, y, độ sâu, bán kính
    rot: [[f32; 3]; 3],
    zoom: f32,
    pan: (f32, f32),
    size: f32,
    pick: Vec<usize>,
    show_h: bool,
    symbols: bool, // tên nguyên tố (phím L)
    numbers: bool,
    axes: bool,   // trục tọa độ (phím A) // số thứ tự (phím N)
    style: Style,
    show_menu: bool,
    show_info: bool,
    mouse: (f32, f32),
    drag: Option<MouseButton>,
    moved: f32,
    mods: ModifiersState,
    message: String,
    buf: Buffers,
    last_k: f32,
    last_size: (i32, i32),
    last_bond_click: Option<(usize, Instant)>,
    source_path: Option<PathBuf>,
    origin: [f32; 3],
    export_dpi: u32,
    export_prompt: Option<TextInput>,
    traj_prompt: Option<TrajPrompt>,
    error_prompt: Option<Vec<String>>,
}

impl App {
    fn new() -> Self {
        let mut a = App {
            window: None, surface: None,
            plot_window: None, plot_surface: None, plot_mouse: (0.0, 0.0), plot_size: (680, 420), plot_hover: None,
            plot_dragging: false, want_plot_window: false, trajectory: None, trajectory_path: None,
            frame_buf: vec![], step_label: None, current_step: 0, stride_idx: 0, energy_unit: EnergyUnit::KcalMol,
            playing: false, next_frame: None,
            vib_window: None, vib_surface: None, vib_mouse: (0.0, 0.0), vib_size: (540, 520), vib_hover: None,
            vib_scroll: 0, want_vib_window: false, vibrations: None, vib_mode: None, vib_playing: false,
            vib_amp: 0.45, vib_phase: 0.0, vib_last_tick: None, vib_vectors: false,
            vib_scale_factor: 1.0, vib_scale_input: None,
            ir_window: None, ir_surface: None, ir_mouse: (0.0, 0.0), ir_size: (680, 400),
            ir_transmittance: false, ir_show_sticks: true, ir_show_grid: true, want_ir_window: false,
            atoms: vec![], bonds: vec![], pairs: vec![], grid_head: vec![], grid_next: vec![], grid_cell: vec![],
            file_bonds: vec![], cell: None, show_cell: true, method: Method::Valence, kekule: false, view: vec![],
            rot: [[0.0; 3]; 3], zoom: 1.0, pan: (0.0, 0.0), size: 1.0, pick: vec![],
            show_h: true, symbols: false, numbers: false, axes: true, style: Style::BallAndStick, show_menu: true, show_info: false, mouse: (0.0, 0.0), drag: None,
            moved: 0.0, mods: ModifiersState::empty(), message: "Drag and drop a coordinate file (xyz, pdb, mol, sdf, mol2, cif, log, out) into the window".into(),
            buf: Buffers::default(), last_k: 1.0, last_size: (900, 700), last_bond_click: None,
            source_path: None, origin: [0.0; 3], export_dpi: 300, export_prompt: None, traj_prompt: None, error_prompt: None,
        };
        a.reset();
        a
    }
    fn reset(&mut self) {
        self.rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        self.zoom = 1.0;
        self.pan = (0.0, 0.0);
        self.pick.clear();
    }
    fn stride(&self) -> usize {
        STRIDES[self.stride_idx]
    }
    fn change_stride(&mut self, delta: isize) {
        let next = (self.stride_idx as isize + delta).clamp(0, STRIDES.len() as isize - 1) as usize;
        self.stride_idx = next;
    }
    fn open(&mut self, path: &Path) {
        if formats::format_id(path) == "dcd" {
            self.open_dcd(path);
            return;
        }
        let Some(formats::Structure { mut atoms, bonds: file_bonds, cell }) = formats::open(path) else {
            self.message = format!("Failed to read file: {}", path.display());
            return;
        };
        // Tâm quay: nguyên tử kim loại đầu tiên, nếu không có thì tâm hình học
        let n = atoms.len() as f32;
        let center = atoms.iter().find(|a| is_metal(&a.s)).map(|a| a.p).unwrap_or_else(|| {
            atoms.iter().fold([0.0; 3], |c, a| [c[0] + a.p[0] / n, c[1] + a.p[1] / n, c[2] + a.p[2] / n])
        });
        for a in &mut atoms { a.p = sub(a.p, center); }
        self.origin = center;
        self.source_path = Some(path.to_path_buf());
        self.trajectory = None;
        self.trajectory_path = None;
        self.traj_prompt = None;
        self.error_prompt = None;
        self.step_label = None;
        self.current_step = 0;
        self.stride_idx = 0;
        self.playing = false;
        self.plot_dragging = false;
        self.want_plot_window = false;
        self.plot_hover = None;
        self.vibrations = None;
        self.vib_mode = None;
        self.vib_playing = false;
        self.vib_scroll = 0;
        self.vib_hover = None;
        self.vib_scale_factor = 1.0;
        self.vib_scale_input = None;
        self.want_vib_window = false;
        self.want_ir_window = false;
        self.cell = cell;
        self.size = atoms.iter().map(|a| len(a.p)).fold(1.0, f32::max) + 1.0;
        self.message = format!("{}: {} atoms", path.display(), atoms.len());
        self.atoms = atoms;
        self.rebuild_pairs();
        // Ưu tiên bậc liên kết có sẵn trong file; thiếu H thì dùng độ dài
        self.method = if !file_bonds.is_empty() { Method::File }
            else if self.atoms.iter().any(|a| a.s == "H") { Method::Valence }
            else { Method::Length };
        self.file_bonds = file_bonds;
        self.perceive();
        self.reset();

        // Nếu là quỹ đạo đa khung hình XYZ hoặc PDB (>= 2 khung), mở hộp thoại chọn khoảng khung hình giống DCD
        let fmt = formats::format_id(path);
        if matches!(fmt.as_str(), "xyz" | "pdb" | "ent") {
            if let Some(traj) = Trajectory::from_file(path) {
                self.open_traj_prompt_indexed(path, traj);
            }
        }
    }
    fn open_traj_prompt_indexed(&mut self, path: &Path, traj: Trajectory) {
        let program = traj.program;
        let natom = traj.natom;
        let total = traj.len();
        let kind_name = match program {
            Program::Xyz => "XYZ",
            Program::Pdb => "PDB",
            _ => "Trajectory",
        };
        self.show_info = false;
        self.export_prompt = None;
        self.traj_prompt = Some(TrajPrompt {
            program,
            path: path.to_path_buf(),
            natom,
            total_frames: total,
            pending: PendingTraj::Indexed(traj),
            fields: [
                TextInput::new_selected("1".into(), false, 9),
                TextInput::new_selected(total.to_string(), false, 9),
                TextInput::new_selected("1".into(), false, 9),
            ],
            focused: 0,
        });
        self.message = format!(
            "{kind_name} trajectory ready ({natom} atoms, {total} frames): set Start, Stop, Interval and press Enter or click Load"
        );
    }
    fn show_dcd_error(&mut self, msg: &str) {
        self.message = msg.to_string();
        self.show_info = false;
        self.export_prompt = None;
        self.traj_prompt = None;
        // Wrap long error messages into <= 52-char lines for the modal box
        let mut lines = Vec::new();
        for paragraph in msg.split('\n') {
            let mut cur = String::new();
            for word in paragraph.split_whitespace() {
                if !cur.is_empty() && cur.chars().count() + 1 + word.chars().count() > 52 {
                    lines.push(std::mem::take(&mut cur));
                }
                if !cur.is_empty() {
                    cur.push(' ');
                }
                cur.push_str(word);
            }
            if !cur.is_empty() {
                lines.push(cur);
            }
        }
        self.error_prompt = Some(lines);
        if let Some(w) = &self.plot_window {
            w.set_title(&format!("CMDView — DCD Trajectory | {msg}"));
        }
    }

    fn open_dcd(&mut self, path: &Path) {
        if self.atoms.is_empty() {
            self.show_dcd_error(
                "DCD files contain coordinates only. Please drag and drop a supported coordinate file (XYZ, PDB, MOL/SDF, MOL2, CIF, Gaussian/ORCA output) first, then drop the DCD.",
            );
            return;
        }
        let hdr = match Trajectory::probe_dcd(path, self.atoms.len()) {
            Ok(h) => h,
            Err(e) => {
                self.show_dcd_error(&e);
                return;
            }
        };
        self.show_info = false;
        self.export_prompt = None;
        self.traj_prompt = Some(TrajPrompt {
            program: Program::Dcd,
            path: path.to_path_buf(),
            natom: hdr.natom,
            total_frames: hdr.n_frames,
            pending: PendingTraj::Dcd(path.to_path_buf()),
            fields: [
                TextInput::new_selected("1".into(), false, 9),
                TextInput::new_selected(hdr.n_frames.to_string(), false, 9),
                TextInput::new_selected("1".into(), false, 9),
            ],
            focused: 0,
        });
        self.message = format!(
            "DCD ready ({} atoms, {} frames): set Start, Stop, Interval and press Enter or click Load",
            hdr.natom, hdr.n_frames
        );
    }

    fn attach_indexed_traj(&mut self, path: &Path, mut traj: Trajectory, start_frame: usize, stop_frame: usize, interval: usize) {
        traj.apply_range(start_frame, stop_frame, interval);
        let prog_name = match traj.program {
            Program::Xyz => "XYZ",
            Program::Pdb => "PDB",
            _ => "Trajectory",
        };
        let natom = traj.natom;
        let n_frames = traj.len();
        let range_tag = traj.range.filter(|r| r.is_sliced()).map_or_else(String::new, |r| {
            format!(" [{}..={}, step {}]", r.start_frame, r.stop_frame, r.interval)
        });
        self.trajectory = Some(traj);
        self.trajectory_path = None;
        self.stride_idx = 0;
        self.playing = false;
        self.plot_dragging = false;
        self.plot_hover = None;
        self.select_step(0);
        self.want_plot_window = true;
        if let Some(w) = &self.plot_window {
            w.set_title(&format!("CMDView — {prog_name} Trajectory ({natom} atoms, {n_frames} frames{range_tag})"));
        }
        let _ = path;
    }

    fn attach_dcd(&mut self, path: &Path, start_frame: usize, stop_frame: usize, interval: usize) {
        let symbols: Vec<String> = self.atoms.iter().map(|a| a.s.clone()).collect();
        let mut traj = match Trajectory::from_dcd_range(path, symbols, start_frame, stop_frame, interval) {
            Ok(t) => t,
            Err(e) => {
                self.message = e;
                if let Some(w) = &self.plot_window {
                    w.set_title(&format!("CMDView — DCD Trajectory | {}", self.message));
                }
                return;
            }
        };
        let natom = traj.natom;
        let n_frames = traj.len();
        let range_tag = traj.range.filter(|r| r.is_sliced()).map_or_else(String::new, |r| {
            format!(" [{}..={}, step {}]", r.start_frame, r.stop_frame, r.interval)
        });
        self.frame_buf.resize(natom, [0.0; 3]);
        let extras = match traj.load_frame(0, &mut self.frame_buf) {
            Ok(ex) => ex,
            Err(e) => {
                self.message = e;
                return;
            }
        };
        // Dừng dao động nếu đang chạy và căn tâm quay theo khung hình đầu tiên trong khoảng chọn
        self.vib_playing = false;
        self.vib_mode = None;
        let nf = natom as f32;
        let center = self.atoms.iter().enumerate()
            .find(|(_, a)| is_metal(&a.s))
            .map(|(i, _)| self.frame_buf[i])
            .unwrap_or_else(|| {
                self.frame_buf.iter().fold([0.0; 3], |c, p| [c[0] + p[0] / nf, c[1] + p[1] / nf, c[2] + p[2] / nf])
            });
        self.origin = center;
        for (a, &p) in self.atoms.iter_mut().zip(&self.frame_buf) {
            a.p = sub(p, center);
        }
        self.size = self.atoms.iter().map(|a| len(a.p)).fold(1.0, f32::max) + 1.0;
        if extras.cell.is_some() {
            self.cell = extras.cell;
        }
        self.trajectory = Some(traj);
        self.trajectory_path = Some(path.to_path_buf());
        self.step_label = extras.label;
        self.current_step = 0;
        self.stride_idx = 0;
        self.playing = false;
        self.plot_dragging = false;
        self.plot_hover = None;
        self.want_plot_window = true;
        self.pick.retain(|&i| i < self.atoms.len());
        self.rebuild_pairs();
        self.perceive();
        self.message = format!("DCD Trajectory 1/{n_frames}{range_tag} ({natom} atoms): {}", path.display());
        if let Some(w) = &self.plot_window {
            w.set_title(&format!("CMDView — DCD Trajectory ({natom} atoms, {n_frames} frames{range_tag})"));
        }
    }
    fn rebuild_pairs(&mut self) {
        self.pairs.clear();
        let n = self.atoms.len();
        if n <= 1 { return; }
        let check_pair = |a: &Atom, b: &Atom| -> bool {
            if a.s == "H" && b.s == "H" { return false; }
            let h = a.s == "H" || b.s == "H";
            let metal = is_metal(&a.s) || is_metal(&b.s);
            // Ngưỡng = tổng bán kính cộng hóa trị + dung sai (M–H chặt hơn)
            let tolerance = if !metal { 0.4 } else if h { 0.2 } else { 0.45 };
            let max = element(&a.s).1 + element(&b.s).1 + tolerance;
            let d = len(sub(a.p, b.p));
            d > 0.4 && d < max
        };
        if n <= 64 {
            for i in 0..n {
                for j in i + 1..n {
                    if check_pair(&self.atoms[i], &self.atoms[j]) {
                        self.pairs.push((i, j));
                    }
                }
            }
            return;
        }

        // Lưới băm không gian O(N) tái sử dụng bộ nhớ (không cấp phát HashMap)
        let max_cov = self.atoms.iter().map(|a| element(&a.s).1).fold(0.5f32, f32::max);
        let inv_cell = 1.0 / (2.0 * max_cov + 0.45).max(2.0);
        let table_size = (n * 2).next_power_of_two();
        let mask = (table_size - 1) as u32;
        self.grid_head.resize(table_size, u32::MAX);
        self.grid_head.fill(u32::MAX);
        self.grid_next.resize(n, u32::MAX);
        self.grid_cell.resize(n, [0; 3]);

        #[inline]
        fn hash_cell(c: [i32; 3], mask: u32) -> usize {
            let h = (c[0] as u32).wrapping_mul(73_856_093)
                ^ (c[1] as u32).wrapping_mul(19_349_663)
                ^ (c[2] as u32).wrapping_mul(83_492_791);
            (h & mask) as usize
        }

        for i in 0..n {
            let p = self.atoms[i].p;
            let c = [
                (p[0] * inv_cell).floor() as i32,
                (p[1] * inv_cell).floor() as i32,
                (p[2] * inv_cell).floor() as i32,
            ];
            self.grid_cell[i] = c;
            let bucket = hash_cell(c, mask);
            self.grid_next[i] = self.grid_head[bucket];
            self.grid_head[bucket] = i as u32;
        }

        for i in 0..n {
            let [cx, cy, cz] = self.grid_cell[i];
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let nc = [cx + dx, cy + dy, cz + dz];
                        let mut cur = self.grid_head[hash_cell(nc, mask)];
                        while cur != u32::MAX {
                            let j = cur as usize;
                            cur = self.grid_next[j];
                            if j <= i || self.grid_cell[j] != nc {
                                continue;
                            }
                            if check_pair(&self.atoms[i], &self.atoms[j]) {
                                self.pairs.push((i, j));
                            }
                        }
                    }
                }
            }
        }
        self.pairs.sort_unstable();
    }
    fn perceive(&mut self) {
        self.bonds = bonds::perceive(&self.atoms, &self.pairs, &self.file_bonds, self.method);
        self.last_bond_click = None;
    }
    fn rotate(&mut self, ax: f32, ay: f32) {
        let (s, c) = ax.sin_cos();
        let (t, d) = ay.sin_cos();
        let m = [[d, t * s, t * c], [0.0, c, -s], [-t, d * s, d * c]];
        let old = self.rot;
        for i in 0..3 {
            for j in 0..3 {
                self.rot[i][j] = (0..3).map(|k| m[i][k] * old[k][j]).sum();
            }
        }
    }
    fn measure(&self) -> String {
        let name = |i: usize| format!("{}{}", self.atoms[i].s, i + 1);
        let p = |i: usize| self.atoms[i].p;
        match self.pick[..] {
            [a] => format!("Selected {}", name(a)),
            [a, b] => format!("{}–{}: {:.3} Å", name(a), name(b), len(sub(p(a), p(b)))),
            [a, b, c] => {
                let (u, v) = (sub(p(a), p(b)), sub(p(c), p(b)));
                let angle = (dot(u, v) / len(u) / len(v)).clamp(-1.0, 1.0).acos().to_degrees();
                format!("Angle {}–{}–{}: {:.2}°", name(a), name(b), name(c), angle)
            }
            [a, b, c, d] => {
                let (b1, b2, b3) = (sub(p(b), p(a)), sub(p(c), p(b)), sub(p(d), p(c)));
                let (n1, n2) = (cross(b1, b2), cross(b2, b3));
                let l2 = len(b2).max(1e-6);
                let y = dot(cross(n1, n2), [b2[0] / l2, b2[1] / l2, b2[2] / l2]);
                let dihedral = y.atan2(dot(n1, n2)).to_degrees();
                format!("Dihedral {}–{}–{}–{}: {:.2}°", name(a), name(b), name(c), name(d), dihedral)
            }
            _ => String::new(),
        }
    }

    fn visible(&self, i: usize) -> bool { self.show_h || self.atoms[i].s != "H" }

    fn draw(&mut self) {
        let (Some(window), Some(mut surface)) = (self.window.clone(), self.surface.take()) else { return };
        let size = window.inner_size();
        if let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) {
            surface.resize(w, h).expect("failed to resize drawing surface");
            let mut buffer = surface.buffer_mut().expect("failed to acquire drawing buffer");
            buffer.fill(0xffffff);
            let mut buf = std::mem::take(&mut self.buf);
            buf.reset(buffer.len());
            let mut canvas = Canvas { px: &mut buffer, buf: &mut buf, w: w.get() as i32, h: h.get() as i32 };
            self.paint(&mut canvas);
            self.buf = buf;
            buffer.present().expect("failed to present buffer");
        }
        self.surface = Some(surface);
        let info = if self.pick.is_empty() { self.message.clone() } else { self.measure() };
        window.set_title(&format!("CMDView | {info}"));
    }

    fn scale(&self) -> i32 {
        self.window.as_ref().map_or(1.0, |x| x.scale_factor()).round().max(1.0) as i32
    }

    fn menu_items(&self) -> [(String, Option<bool>); 14] {
        let method = match self.method {
            Method::Valence => "Valence",
            Method::Length => "Length",
            Method::Single => "Single",
            Method::File => "from file",
        };
        let style = match self.style {
            Style::BallAndStick => "S: Ball & Stick",
            Style::Sphere => "S: Sphere",
            Style::Stick => "S: Stick",
        };
        [
            ("H: Show H".to_string(), Some(self.show_h)),
            ("L: Name".to_string(), Some(self.symbols)),
            ("N: Number".to_string(), Some(self.numbers)),
            (style.to_string(), None),
            ("A: Axes".to_string(), Some(self.axes)),
            ("R: Reset".to_string(), None),
            (format!("B: {method}"), None),
            ("K: Kekule".to_string(), Some(self.kekule)),
            ("T: Trajectory".to_string(), Some(self.want_plot_window)),
            ("V: Vibrations".to_string(), Some(self.want_vib_window)),
            ("P: Export PNG".to_string(), None),
            ("E: Save Coords".to_string(), None),
            ("U: Unit Cell".to_string(), Some(self.show_cell && self.cell.is_some())),
            ("I: Info".to_string(), Some(self.show_info)),
        ]
    }

    fn cycle_style(&mut self) {
        self.style = match self.style {
            Style::BallAndStick => Style::Sphere,
            Style::Sphere => Style::Stick,
            Style::Stick => Style::BallAndStick,
        };
    }

    fn cycle_method(&mut self) {
        self.method = match self.method {
            Method::Valence => Method::Length,
            Method::Length => Method::Single,
            Method::Single if !self.file_bonds.is_empty() => Method::File,
            Method::Single | Method::File => Method::Valence,
        };
        self.perceive();
    }

    fn add_bond(&mut self) {
        let [a, b] = self.pick[..] else { return };
        if a == b { return; }
        let exists = self.bonds.iter().any(|x| (x.a == a && x.b == b) || (x.a == b && x.b == a));
        if !exists {
            self.bonds.push(Bond { a, b, order: 1, aromatic: false, dative: false, side: [0.0; 3] });
        }
        self.pick.clear();
        self.last_bond_click = None;
    }

    fn trigger_menu(&mut self, index: usize) {
        match index {
            0 => self.show_h = !self.show_h,
            1 => self.symbols = !self.symbols,
            2 => self.numbers = !self.numbers,
            3 => self.cycle_style(),
            4 => self.axes = !self.axes,
            5 => self.reset(),
            6 => self.cycle_method(),
            7 => self.kekule = !self.kekule,
            8 => self.toggle_energy_plot(),
            9 => self.toggle_vibrations(),
            10 => self.open_export_prompt(),
            11 => self.save_coordinates(),
            12 => self.show_cell = !self.show_cell,
            13 => self.show_info = !self.show_info,
            _ => {}
        }
    }

    fn toggle_energy_plot(&mut self) {
        if self.trajectory.is_none() {
            let Some(src_path) = self.source_path.clone() else {
                self.message = "No multi-step trajectory found in this file".into();
                return;
            };
            let Some(traj) = Trajectory::from_file(&src_path) else {
                self.message = "No multi-step trajectory found in this file".into();
                return;
            };
            // Với quỹ đạo XYZ/PDB nhiều khung hình, mở hộp thoại chọn khoảng khung hình (Start/Stop/Interval)
            if matches!(traj.program, Program::Xyz | Program::Pdb) {
                self.open_traj_prompt_indexed(&src_path, traj);
                return;
            }
            // Gaussian/ORCA mở sẵn bước cuối trong cửa sổ Energy Evolution
            let start_idx = if traj.has_energy { traj.len() - 1 } else { 0 };
            self.trajectory = Some(traj);
            self.select_step(start_idx);
            self.want_plot_window = true;
            return;
        }
        self.want_plot_window = !self.want_plot_window;
        if !self.want_plot_window {
            self.playing = false;
        }
    }

    fn select_step(&mut self, idx: usize) {
        let Some(traj) = self.trajectory.as_mut() else { return };
        let total = traj.len();
        if idx >= total { return; }
        let natom = traj.natom;
        self.frame_buf.resize(natom, [0.0; 3]);
        let extras = match traj.load_frame(idx, &mut self.frame_buf) {
            Ok(ex) => ex,
            Err(e) => {
                self.message = e;
                self.playing = false;
                return;
            }
        };
        let has_energy = traj.has_energy;
        let kind_title = traj.kind.title();
        let ref_e = traj.min_energy_eh();
        let energy_eh = traj.energy(idx);
        let label = extras.label.or_else(|| traj.label(idx).map(String::from));
        let need_rebuild_atoms = self.atoms.len() != natom;
        if need_rebuild_atoms {
            self.atoms = traj.symbols.iter().map(|s| Atom { s: s.clone(), p: [0.0; 3] }).collect();
        }
        let origin = self.origin;
        for (a, &p) in self.atoms.iter_mut().zip(&self.frame_buf) {
            a.p = sub(p, origin);
        }
        if extras.cell.is_some() {
            self.cell = extras.cell;
        }
        self.vib_playing = false;
        self.vib_mode = None;
        self.current_step = idx;
        self.step_label = label;
        let tag = self.step_label.as_deref().map(|l| format!(" [{l}]")).unwrap_or_default();
        let stride = self.stride();
        let stride_tag = if stride > 1 { format!(" (x{stride})") } else { String::new() };
        self.message = if !has_energy {
            format!("{} {}/{}{}{}", kind_title, idx + 1, total, tag, stride_tag)
        } else {
            let rel = self.energy_unit.convert(energy_eh, ref_e);
            match self.energy_unit {
                EnergyUnit::Hartree => format!(
                    "{} {}/{}{} | E = {:.6} Eh",
                    kind_title, idx + 1, total, tag, energy_eh
                ),
                _ => format!(
                    "{} {}/{}{} | E = {:.6} Eh | dE = {:+.2} {}",
                    kind_title, idx + 1, total, tag, energy_eh, rel, self.energy_unit.label()
                ),
            }
        };
        self.pick.retain(|&i| i < self.atoms.len());
        self.rebuild_pairs();
        self.perceive();
    }

    fn step_by(&mut self, delta: isize) {
        let Some(traj) = &self.trajectory else { return };
        let n = traj.len() as isize;
        if n == 0 { return; }
        let stride = self.stride() as isize;
        let next = (self.current_step as isize + delta * stride).clamp(0, n - 1) as usize;
        self.select_step(next);
    }

    fn plot_scale(&self) -> i32 {
        self.plot_window.as_ref().map_or(1.0, |w| w.scale_factor()).round().max(1.0) as i32
    }

    /// Bố cục cửa sổ biểu đồ năng lượng / quỹ đạo (gồm nút chọn bước nhảy stride)
    fn plot_layout(&self, w: i32, h: i32, scale: i32) -> PlotLayout {
        let header_h = 46 * scale;
        let btn_h = 22 * scale;
        let btn_y = 12 * scale;
        let csv_w = 40 * scale;
        let unit_w = 74 * scale;
        let stride_btn_w = 20 * scale;
        let stride_lbl_w = 36 * scale;
        let play_w = 50 * scale;
        let step_w = 22 * scale;
        let gap = 4 * scale;
        let csv_r = (w - 10 * scale - csv_w, btn_y, csv_w, btn_h);
        let unit_r = (csv_r.0 - gap - unit_w, btn_y, unit_w, btn_h);
        let stride_plus_r = (unit_r.0 - gap - stride_btn_w, btn_y, stride_btn_w, btn_h);
        let stride_minus_r = (stride_plus_r.0 - stride_lbl_w - stride_btn_w, btn_y, stride_btn_w, btn_h);
        let next_r = (stride_minus_r.0 - gap - step_w, btn_y, step_w, btn_h);
        let play_r = (next_r.0 - gap - play_w, btn_y, play_w, btn_h);
        let prev_r = (play_r.0 - gap - step_w, btn_y, step_w, btn_h);

        let left = 92 * scale;
        let right = 24 * scale;
        let top = header_h + 24 * scale;
        let bottom = 42 * scale;
        let plot_r = (left, top, (w - left - right).max(60 * scale), (h - top - bottom).max(60 * scale));
        PlotLayout { plot_r, prev_r, play_r, next_r, stride_minus_r, stride_plus_r, unit_r, csv_r }
    }

    fn export_trajectory_csv(&mut self) {
        let Some(traj) = &self.trajectory else { return };
        let path_hint = self.trajectory_path.as_deref().or(self.source_path.as_deref());
        let Some(path) = export::pick_save_path(export::SaveDialog::Csv, path_hint) else {
            return;
        };
        let msg = match export::save_trajectory_csv(&path, traj) {
            Ok(()) => format!("Exported CSV: {}", path.display()),
            Err(e) => e,
        };
        if let Some(w) = &self.plot_window {
            w.set_title(&format!("CMDView — Energy Evolution | {msg}"));
        }
        self.message = msg;
    }

    fn plot_y_bounds(&self, traj: &Trajectory) -> (f64, f64) {
        let ref_e = traj.min_energy_eh();
        let y_a = self.energy_unit.convert(traj.min_energy_eh(), ref_e);
        let y_b = self.energy_unit.convert(traj.max_energy_eh(), ref_e);
        let (y_min, y_max) = (y_a.min(y_b), y_a.max(y_b));
        let y_span = (y_max - y_min).max(1e-9);
        let y_pad = y_span * 0.08;
        (y_min - y_pad, y_max + y_pad)
    }

    /// Tọa độ màn hình (px, py) O(1) cho điểm thứ `i` trên biểu đồ (không cấp phát bộ nhớ)
    fn plot_screen_pos(&self, traj: &Trajectory, plot_r: (i32, i32, i32, i32), i: usize) -> (f32, f32) {
        let n = traj.len();
        let (x_min, x_max) = traj.x_bounds();
        let x_span = (x_max - x_min).max(1e-9);
        let (y0, y1) = self.plot_y_bounds(traj);
        let (px0, py0, pw, ph) = (plot_r.0 as f64, plot_r.1 as f64, plot_r.2 as f64, plot_r.3 as f64);
        let margin_x = pw * 0.04;
        let inner_w = (pw - 2.0 * margin_x).max(1.0);
        let fx = if n <= 1 { 0.5 } else { (traj.x_val(i) - x_min) / x_span };
        let fy = if !traj.has_energy {
            0.5
        } else {
            let y = self.energy_unit.convert(traj.energy(i), traj.min_energy_eh());
            (y - y0) / (y1 - y0)
        };
        ((px0 + margin_x + fx * inner_w) as f32, (py0 + ph - fy * ph) as f32)
    }

    /// Tọa độ màn hình (px, py) của từng điểm dữ liệu (dùng cho quỹ đạo vừa/nhỏ & kiểm thử)
    #[cfg(test)]
    fn plot_point_coords(&self, plot_r: (i32, i32, i32, i32)) -> Vec<(f32, f32)> {
        let Some(traj) = &self.trajectory else { return vec![] };
        (0..traj.len()).map(|i| self.plot_screen_pos(traj, plot_r, i)).collect()
    }

    fn paint_plot(&self, canvas: &mut Canvas, scale: i32) {
        let (w, h) = (canvas.w, canvas.h);
        let lay = self.plot_layout(w, h, scale);
        let plot_r = lay.plot_r;
        let header_h = 46 * scale;
        canvas.rect(0, 0, w, header_h, 0xf8fafc, 0xcbd5e1, 1.0);

        let Some(traj) = &self.trajectory else {
            canvas.text(16 * scale, 18 * scale, "No trajectory loaded", 0x475569, scale);
            return;
        };
        let n = traj.len();
        if n == 0 { return; }
        let prog = match traj.program {
            Program::Gaussian => "Gaussian",
            Program::Orca => "ORCA",
            Program::Xyz => "XYZ",
            Program::Pdb => "PDB",
            Program::Dcd => "DCD",
        };
        let title = format!("{} {} ({n} pts)", prog, traj.kind.title());
        canvas.text(12 * scale, 8 * scale, &title, 0x0f172a, scale);

        let idx = self.current_step.min(n - 1);
        let ref_e = traj.min_energy_eh();
        let energy_eh = traj.energy(idx);
        let rel = self.energy_unit.convert(energy_eh, ref_e);
        let lbl_ref = self.step_label.as_deref().or_else(|| traj.label(idx));
        let tag = lbl_ref.map(|l| format!(" [{l}]")).unwrap_or_default();
        let stride = self.stride();
        let stride_tag = if stride > 1 { format!(" (stride x{stride})") } else { String::new() };
        let status = if !traj.has_energy {
            format!("Frame {}/{}{}{}", idx + 1, n, tag, stride_tag)
        } else {
            match self.energy_unit {
                EnergyUnit::Hartree => format!("Pt {}/{}{} | E={:.6} Eh", idx + 1, n, tag, energy_eh),
                _ => format!("Pt {}/{}{} | dE={:+.2} {}", idx + 1, n, tag, rel, self.energy_unit.label()),
            }
        };
        canvas.text(12 * scale, 26 * scale, &status, 0x334155, scale);

        // Các nút điều khiển trên thanh tiêu đề
        let draw_btn = |canvas: &mut Canvas, r: (i32, i32, i32, i32), label: &str, active: bool| {
            let (bg, border, fg) = if active {
                (0x2563eb, 0x1d4ed8, 0xffffff)
            } else {
                (0xe2e8f0, 0x94a3b8, 0x1e293b)
            };
            canvas.rect(r.0, r.1, r.2, r.3, bg, border, 1.0);
            let tw = label.chars().count() as i32 * 8 * scale;
            canvas.text(r.0 + (r.2 - tw) / 2, r.1 + (r.3 - 8 * scale) / 2, label, fg, scale);
        };
        draw_btn(canvas, lay.prev_r, "<", false);
        draw_btn(canvas, lay.play_r, if self.playing { "Pause" } else { "Play" }, self.playing);
        draw_btn(canvas, lay.next_r, ">", false);
        draw_btn(canvas, lay.stride_minus_r, "-", false);
        let stride_txt = format!("x{stride}");
        let sx = lay.stride_minus_r.0 + lay.stride_minus_r.2
            + (36 * scale - stride_txt.len() as i32 * 8 * scale) / 2;
        canvas.text(sx, lay.stride_minus_r.1 + (lay.stride_minus_r.3 - 8 * scale) / 2, &stride_txt, 0x334155, scale);
        draw_btn(canvas, lay.stride_plus_r, "+", false);
        draw_btn(canvas, lay.unit_r, self.energy_unit.label(), false);
        draw_btn(canvas, lay.csv_r, "CSV", false);

        // Khung vùng vẽ biểu đồ
        canvas.rect(plot_r.0, plot_r.1, plot_r.2, plot_r.3, 0xffffff, 0x94a3b8, 1.0);

        let (y0, y1) = self.plot_y_bounds(traj);

        // Đường lưới ngang + nhãn trục Y (5 mức; với quỹ đạo không có năng lượng chỉ hiện đường thẳng ngang)
        for k in 0..=4 {
            let frac = k as f64 / 4.0;
            let py = plot_r.1 + plot_r.3 - (frac * plot_r.3 as f64).round() as i32;
            if k > 0 && k < 4 {
                canvas.line_2d(
                    ((plot_r.0 + 1) as f32, py as f32),
                    ((plot_r.0 + plot_r.2 - 1) as f32, py as f32),
                    scale as f32,
                    0xe2e8f0,
                );
            }
            if traj.has_energy {
                let val = y0 + frac * (y1 - y0);
                let lbl = match self.energy_unit {
                    EnergyUnit::Hartree => format!("{val:.4}"),
                    _ => format!("{val:.2}"),
                };
                let tw = lbl.chars().count() as i32 * 8 * scale;
                canvas.text((plot_r.0 - 6 * scale - tw).max(4), py - 4 * scale, &lbl, 0x475569, scale);
            } else if k == 2 {
                let lbl = "N/A";
                let tw = lbl.chars().count() as i32 * 8 * scale;
                canvas.text((plot_r.0 - 6 * scale - tw).max(4), py - 4 * scale, lbl, 0x94a3b8, scale);
            }
        }

        // Nhãn trục X (tối đa 6 mốc)
        let ticks = n.min(6);
        for t in 0..ticks {
            let i = if ticks <= 1 { 0 } else { t * (n - 1) / (ticks - 1) };
            let px = self.plot_screen_pos(traj, plot_r, i).0 as i32;
            if t > 0 && t + 1 < ticks {
                canvas.line_2d(
                    (px as f32, (plot_r.1 + 1) as f32),
                    (px as f32, (plot_r.1 + plot_r.3 - 1) as f32),
                    scale as f32,
                    0xf1f5f9,
                );
            }
            let xv = traj.x_val(i);
            let lbl = if traj.kind == CalcKind::Irc && xv.fract().abs() > 1e-4 {
                format!("{xv:.2}")
            } else {
                format!("{}", traj.step(i))
            };
            let tw = lbl.chars().count() as i32 * 8 * scale;
            canvas.text(px - tw / 2, plot_r.1 + plot_r.3 + 6 * scale, &lbl, 0x475569, scale);
        }

        // Tiêu đề trục X và đơn vị trục Y
        let x_title_w = traj.x_label.chars().count() as i32 * 8 * scale;
        canvas.text(
            plot_r.0 + (plot_r.2 - x_title_w) / 2,
            h - 14 * scale,
            &traj.x_label,
            0x334155,
            scale,
        );
        let y_title = if !traj.has_energy {
            "Energy (omitted)"
        } else {
            match self.energy_unit {
                EnergyUnit::Hartree => "E (Eh)",
                EnergyUnit::KcalMol => "dE (kcal/mol)",
                EnergyUnit::KjMol => "dE (kJ/mol)",
            }
        };
        canvas.text(8 * scale, plot_r.1 - 18 * scale, y_title, 0x334155, scale);

        // Đường gióng dọc tại điểm đang chọn
        let active_p = self.plot_screen_pos(traj, plot_r, idx);
        canvas.line_2d(
            (active_p.0, (plot_r.1 + 1) as f32),
            (active_p.0, (plot_r.1 + plot_r.3 - 1) as f32),
            scale as f32,
            0xfde68a,
        );

        // Đường nối giữa các điểm năng lượng (rút gọn theo cột điểm ảnh khi số khung hình > chiều rộng vùng vẽ)
        let lw = 2.0 * scale as f32;
        if !traj.has_energy {
            if n >= 2 {
                let p0 = self.plot_screen_pos(traj, plot_r, 0);
                let p1 = self.plot_screen_pos(traj, plot_r, n - 1);
                canvas.line_2d(p0, p1, lw, 0x2563eb);
            }
        } else if n <= (plot_r.2 as usize).max(1) {
            let mut prev = self.plot_screen_pos(traj, plot_r, 0);
            for i in 1..n {
                let cur = self.plot_screen_pos(traj, plot_r, i);
                canvas.line_2d(prev, cur, lw, 0x2563eb);
                prev = cur;
            }
        } else {
            let cols = (plot_r.2 as usize).max(1);
            let mut prev_out: Option<(f32, f32)> = None;
            for c in 0..cols {
                let i0 = c * n / cols;
                let i1 = (((c + 1) * n) / cols).max(i0 + 1).min(n);
                let p_first = self.plot_screen_pos(traj, plot_r, i0);
                let (mut y_lo, mut y_hi) = (p_first.1, p_first.1);
                let mut x_mid = p_first.0;
                for i in (i0 + 1)..i1 {
                    let p = self.plot_screen_pos(traj, plot_r, i);
                    y_lo = y_lo.min(p.1);
                    y_hi = y_hi.max(p.1);
                    x_mid = p.0;
                }
                if let Some(prev) = prev_out {
                    canvas.line_2d(prev, p_first, lw, 0x2563eb);
                }
                if (y_hi - y_lo) > 0.5 {
                    canvas.line_2d((x_mid, y_lo), (x_mid, y_hi), lw, 0x2563eb);
                }
                prev_out = Some(self.plot_screen_pos(traj, plot_r, i1 - 1));
            }
        }

        // Chỉ vẽ chấm cho từng điểm khi số khung hình <= 500
        if n <= 500 {
            for i in 0..n {
                if i == idx { continue; }
                let (cx, cy) = self.plot_screen_pos(traj, plot_r, i);
                let hovered = self.plot_hover == Some(i);
                let (r, fill, border) = if hovered {
                    (5.2 * scale as f32, 0x0ea5e9, 0x0369a1)
                } else {
                    (3.8 * scale as f32, 0x2563eb, 0xffffff)
                };
                canvas.circle_2d(cx, cy, r, fill, border);
            }
        } else if let Some(hi) = self.plot_hover.filter(|&h| h < n && h != idx) {
            let (cx, cy) = self.plot_screen_pos(traj, plot_r, hi);
            canvas.circle_2d(cx, cy, 5.2 * scale as f32, 0x0ea5e9, 0x0369a1);
        }
        canvas.circle_2d(active_p.0, active_p.1, 6.0 * scale as f32, 0xf59e0b, 0x92400e);
    }

    fn nearest_plot_point(&self, max_dist: f32, allow_x_fallback: bool) -> Option<usize> {
        let traj = self.trajectory.as_ref()?;
        let n = traj.len();
        if n == 0 { return None; }
        let scale = self.plot_scale();
        let plot_r = self.plot_layout(self.plot_size.0, self.plot_size.1, scale).plot_r;
        let (mx, my) = self.plot_mouse;
        if mx < plot_r.0 as f32 || mx > (plot_r.0 + plot_r.2) as f32
            || my < plot_r.1 as f32 || my > (plot_r.1 + plot_r.3) as f32
        {
            return None;
        }
        if n == 1 {
            return Some(0);
        }
        let pw = plot_r.2 as f64;
        let margin_x = pw * 0.04;
        let inner_w = (pw - 2.0 * margin_x).max(1.0);
        let frac = ((mx as f64 - (plot_r.0 as f64 + margin_x)) / inner_w).clamp(0.0, 1.0);

        // Với quỹ đạo không có năng lượng hoặc rất dài: tính trực tiếp O(1) theo hoành độ chuột
        if !traj.has_energy || n > 2000 {
            let est = (frac * (n - 1) as f64).round() as usize;
            let (cx, cy) = self.plot_screen_pos(traj, plot_r, est);
            let d = (cx - mx).hypot(cy - my);
            if allow_x_fallback || d <= max_dist {
                return Some(est);
            }
            return None;
        }

        let mut best_i = 0usize;
        let mut best_d = f32::INFINITY;
        let mut best_x_i = 0usize;
        let mut best_dx = f32::INFINITY;
        for i in 0..n {
            let (cx, cy) = self.plot_screen_pos(traj, plot_r, i);
            let d = (cx - mx).hypot(cy - my);
            if d < best_d {
                best_d = d;
                best_i = i;
            }
            let dx = (cx - mx).abs();
            if dx < best_dx {
                best_dx = dx;
                best_x_i = i;
            }
        }
        if best_d <= max_dist {
            Some(best_i)
        } else if allow_x_fallback {
            Some(best_x_i)
        } else {
            None
        }
    }

    fn click_plot(&mut self) -> bool {
        let scale = self.plot_scale();
        let lay = self.plot_layout(self.plot_size.0, self.plot_size.1, scale);
        let (mx, my) = self.plot_mouse;
        let in_rect = |r: (i32, i32, i32, i32)| {
            mx >= r.0 as f32 && mx < (r.0 + r.2) as f32 && my >= r.1 as f32 && my < (r.1 + r.3) as f32
        };
        if in_rect(lay.prev_r) {
            self.playing = false;
            self.step_by(-1);
            return true;
        }
        if in_rect(lay.next_r) {
            self.playing = false;
            self.step_by(1);
            return true;
        }
        if in_rect(lay.play_r) {
            self.playing = !self.playing;
            self.next_frame = self.playing.then(|| Instant::now() + Duration::from_millis(140));
            return true;
        }
        if in_rect(lay.stride_minus_r) {
            self.change_stride(-1);
            return true;
        }
        if in_rect(lay.stride_plus_r) {
            self.change_stride(1);
            return true;
        }
        if in_rect(lay.unit_r) {
            self.energy_unit = self.energy_unit.next();
            let idx = self.current_step;
            self.select_step(idx);
            return true;
        }
        if in_rect(lay.csv_r) {
            self.export_trajectory_csv();
            return true;
        }
        if in_rect(lay.plot_r) {
            if let Some(i) = self.nearest_plot_point(18.0 * scale as f32, true) {
                self.playing = false;
                self.select_step(i);
                return true;
            }
        }
        false
    }

    fn draw_plot(&mut self) {
        let (Some(window), Some(mut surface)) = (self.plot_window.clone(), self.plot_surface.take()) else { return };
        let size = window.inner_size();
        if let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) {
            self.plot_size = (w.get() as i32, h.get() as i32);
            surface.resize(w, h).expect("failed to resize plot surface");
            let mut buffer = surface.buffer_mut().expect("failed to acquire plot buffer");
            buffer.fill(0xffffff);
            let mut buf = Buffers::default();
            let scale = self.plot_scale();
            let mut canvas = Canvas { px: &mut buffer, buf: &mut buf, w: w.get() as i32, h: h.get() as i32 };
            self.paint_plot(&mut canvas, scale);
            buffer.present().expect("failed to present plot buffer");
        }
        self.plot_surface = Some(surface);
    }

    fn sync_subwindows(&mut self, el: &ActiveEventLoop) {
        if self.want_plot_window && self.trajectory.is_some() {
            if self.plot_window.is_none() {
                let title = match &self.trajectory {
                    Some(t) if matches!(t.program, Program::Dcd | Program::Xyz | Program::Pdb) => {
                        let kind = match t.program {
                            Program::Dcd => "DCD",
                            Program::Xyz => "XYZ",
                            Program::Pdb => "PDB",
                            _ => "Trajectory",
                        };
                        let rtag = t.range.filter(|r| r.is_sliced()).map_or_else(String::new, |r| {
                            format!(" [{}..={}, step {}]", r.start_frame, r.stop_frame, r.interval)
                        });
                        format!("CMDView — {kind} Trajectory ({} atoms, {} frames{rtag})", t.natom, t.len())
                    }
                    _ => "CMDView — Energy Evolution".to_string(),
                };
                let attrs = Window::default_attributes()
                    .with_title(title)
                    .with_inner_size(LogicalSize::new(680, 420))
                    .with_window_icon(Icon::from_rgba(include_bytes!("../assets/icon.rgba").to_vec(), 64, 64).ok());
                if let Ok(win) = el.create_window(attrs) {
                    let win = Rc::new(win);
                    if let Ok(ctx) = softbuffer::Context::new(win.clone()) {
                        if let Ok(surf) = softbuffer::Surface::new(&ctx, win.clone()) {
                            self.plot_surface = Some(surf);
                            win.request_redraw();
                            self.plot_window = Some(win);
                        }
                    }
                }
            }
        } else if self.plot_window.is_some() {
            self.plot_surface = None;
            self.plot_window = None;
            self.playing = false;
        }

        if self.want_vib_window && self.vibrations.is_some() {
            if self.vib_window.is_none() {
                let attrs = Window::default_attributes()
                    .with_title("CMDView — Vibrational Frequencies")
                    .with_inner_size(LogicalSize::new(540, 520))
                    .with_window_icon(Icon::from_rgba(include_bytes!("../assets/icon.rgba").to_vec(), 64, 64).ok());
                if let Ok(win) = el.create_window(attrs) {
                    let win = Rc::new(win);
                    if let Ok(ctx) = softbuffer::Context::new(win.clone()) {
                        if let Ok(surf) = softbuffer::Surface::new(&ctx, win.clone()) {
                            self.vib_surface = Some(surf);
                            win.request_redraw();
                            self.vib_window = Some(win);
                        }
                    }
                }
            }
        } else if self.vib_window.is_some() {
            self.vib_surface = None;
            self.vib_window = None;
            self.stop_vibration_and_restore();
            self.want_ir_window = false;
        }

        if self.want_ir_window && self.vibrations.is_some() {
            if self.ir_window.is_none() {
                let attrs = Window::default_attributes()
                    .with_title("CMDView — IR Spectrum")
                    .with_inner_size(LogicalSize::new(680, 400))
                    .with_window_icon(Icon::from_rgba(include_bytes!("../assets/icon.rgba").to_vec(), 64, 64).ok());
                if let Ok(win) = el.create_window(attrs) {
                    let win = Rc::new(win);
                    if let Ok(ctx) = softbuffer::Context::new(win.clone()) {
                        if let Ok(surf) = softbuffer::Surface::new(&ctx, win.clone()) {
                            self.ir_surface = Some(surf);
                            win.request_redraw();
                            self.ir_window = Some(win);
                        }
                    }
                }
            }
        } else if self.ir_window.is_some() {
            self.ir_surface = None;
            self.ir_window = None;
        }
    }

    fn request_redraw_all(&self) {
        if let Some(w) = &self.window { w.request_redraw(); }
        if let Some(w) = &self.plot_window { w.request_redraw(); }
        if let Some(w) = &self.vib_window { w.request_redraw(); }
        if let Some(w) = &self.ir_window { w.request_redraw(); }
    }

    // ========================================================================
    // Tần số dao động (Chemcraft-style) và cửa sổ phổ IR
    // ========================================================================

    fn toggle_vibrations(&mut self) {
        if self.vibrations.is_none() {
            let loaded = self.source_path.as_deref().and_then(Vibrations::from_file);
            let Some(vib) = loaded else {
                self.message = "No vibrational frequency data found in this file".into();
                return;
            };
            self.vibrations = Some(vib);
            self.vib_scroll = 0;
            self.want_vib_window = true;
            return;
        }
        self.want_vib_window = !self.want_vib_window;
        if !self.want_vib_window {
            self.stop_vibration_and_restore();
            self.want_ir_window = false;
        }
    }

    fn restore_vib_equilibrium(&mut self) {
        if let Some(vib) = &self.vibrations {
            self.atoms = vib.base_atoms.iter().map(|a| Atom { s: a.s.clone(), p: sub(a.p, self.origin) }).collect();
            self.pick.retain(|&i| i < self.atoms.len());
            self.rebuild_pairs();
            self.perceive();
        }
    }

    fn stop_vibration_and_restore(&mut self) {
        let was_active = self.vib_mode.is_some() || self.vib_playing;
        self.vib_playing = false;
        self.vib_mode = None;
        self.vib_phase = 0.0;
        self.vib_last_tick = None;
        self.vib_scale_input = None;
        if was_active {
            self.restore_vib_equilibrium();
        }
    }

    fn update_vib_message(&mut self) {
        let (Some(vib), Some(idx)) = (&self.vibrations, self.vib_mode) else { return };
        let Some(m) = vib.modes.get(idx) else { return };
        let scaled = m.freq_cm1 * self.vib_scale_factor;
        let ir = m.ir_intensity.map(|v| format!(" | IR: {v:.1} km/mol")).unwrap_or_default();
        let imag = if scaled < 0.0 { " [imag]" } else { "" };
        let sf = if (self.vib_scale_factor - 1.0).abs() > 1e-4 {
            format!(" [x{:.4}]", self.vib_scale_factor)
        } else {
            String::new()
        };
        self.message = format!("Mode #{}: {:.2} cm-1 ({}){}{}{}", m.index, scaled, m.symmetry, imag, sf, ir);
    }

    fn commit_vib_scale(&mut self) {
        if let Some(inp) = self.vib_scale_input.take() {
            if let Ok(val) = inp.text.trim().parse::<f32>() {
                if val.is_finite() && val > 0.0 {
                    self.vib_scale_factor = val.clamp(0.10, 5.00);
                }
            }
        }
        self.update_vib_message();
    }

    fn handle_vib_scale_key(&mut self, key: &Key) -> bool {
        let Some(input) = self.vib_scale_input.as_mut() else { return false };
        match key.as_ref() {
            Key::Named(NamedKey::Enter) => self.commit_vib_scale(),
            Key::Named(NamedKey::Escape) => {
                self.vib_scale_input = None;
            }
            _ => {
                input.handle_key(key, self.mods);
            }
        }
        true
    }

    fn select_vib_mode(&mut self, idx: usize) {
        let Some(vib) = &self.vibrations else { return };
        if idx >= vib.modes.len() { return; }
        let mode_changed = self.vib_mode != Some(idx);
        self.playing = false;
        self.vib_mode = Some(idx);
        self.vib_playing = true;
        self.vib_phase = 0.0;
        self.vib_last_tick = Some(Instant::now());

        self.update_vib_message();

        // Cuộn bảng để dòng đang chọn luôn nằm trong vùng nhìn thấy
        let visible = self.vib_visible_rows();
        if visible > 0 {
            if idx < self.vib_scroll {
                self.vib_scroll = idx;
            } else if idx >= self.vib_scroll + visible {
                self.vib_scroll = idx + 1 - visible;
            }
        }
        let need_restore = mode_changed || self.atoms.len() != self.vibrations.as_ref().map_or(0, |v| v.base_atoms.len());
        if need_restore {
            self.restore_vib_equilibrium();
        }
        self.apply_vib_frame();
    }

    fn toggle_vib_play(&mut self) {
        if self.vib_mode.is_none() {
            self.select_vib_mode(0);
        } else {
            self.vib_playing = !self.vib_playing;
            self.vib_last_tick = self.vib_playing.then(Instant::now);
        }
    }

    fn apply_vib_frame(&mut self) {
        let (Some(vib), Some(idx)) = (&self.vibrations, self.vib_mode) else { return };
        let Some(mode) = vib.modes.get(idx) else { return };
        if self.atoms.len() != vib.base_atoms.len() || mode.disp.len() != vib.base_atoms.len() {
            return;
        }
        let s = self.vib_phase.sin() * self.vib_amp;
        for i in 0..vib.base_atoms.len() {
            let b = sub(vib.base_atoms[i].p, self.origin);
            let d = mode.disp[i];
            self.atoms[i].p = [b[0] + s * d[0], b[1] + s * d[1], b[2] + s * d[2]];
        }
    }

    fn vib_scale(&self) -> i32 {
        self.vib_window.as_ref().map_or(1.0, |w| w.scale_factor()).round().max(1.0) as i32
    }

    fn vib_visible_rows(&self) -> usize {
        let scale = self.vib_scale();
        let table_top = 74 * scale;
        let row_h = 20 * scale;
        ((self.vib_size.1 - table_top).max(0) / row_h) as usize
    }

    fn vib_layout(&self, _w: i32, _h: i32, scale: i32) -> VibLayout {
        let by = 26 * scale;
        let bh = 22 * scale;
        let gap = 6 * scale;
        let play_r = (10 * scale, by, 54 * scale, bh);
        let minus_r = (play_r.0 + play_r.2 + gap, by, 22 * scale, bh);
        let amp_lbl_w = 52 * scale;
        let plus_r = (minus_r.0 + minus_r.2 + amp_lbl_w, by, 22 * scale, bh);
        let vec_r = (plus_r.0 + plus_r.2 + gap * 2, by, 44 * scale, bh);
        let ir_r = (vec_r.0 + vec_r.2 + gap, by, 38 * scale, bh);
        let csv_r = (ir_r.0 + ir_r.2 + gap, by, 42 * scale, bh);
        let coords_r = (csv_r.0 + csv_r.2 + gap, by, 54 * scale, bh);
        let scale_lbl_x = coords_r.0 + coords_r.2 + 12 * scale;
        let scale_r = (scale_lbl_x + 50 * scale, by, 76 * scale, bh);
        VibLayout {
            play_r,
            minus_r,
            plus_r,
            vec_r,
            ir_r,
            csv_r,
            coords_r,
            scale_lbl_x,
            scale_r,
            table_top: 74 * scale,
            row_h: 20 * scale,
        }
    }

    fn export_vibrations_csv(&mut self) {
        let Some(vib) = &self.vibrations else { return };
        let Some(path) = export::pick_save_path(export::SaveDialog::VibCsv, self.source_path.as_deref()) else {
            return;
        };
        let msg = match export::save_vibrations_csv(&path, vib, self.vib_scale_factor) {
            Ok(()) => format!("Exported CSV: {}", path.display()),
            Err(e) => e,
        };
        if let Some(w) = &self.vib_window {
            w.set_title(&format!("CMDView — Vibrational Frequencies | {msg}"));
        }
        self.message = msg;
    }

    fn paint_vib(&self, canvas: &mut Canvas, scale: i32) {
        let (w, h) = (canvas.w, canvas.h);
        let lay = self.vib_layout(w, h, scale);
        canvas.rect(0, 0, w, 54 * scale, 0xf8fafc, 0xcbd5e1, 1.0);

        let Some(vib) = &self.vibrations else {
            canvas.text(12 * scale, 16 * scale, "No vibrational data", 0x475569, scale);
            return;
        };
        let prog = match vib.program { Program::Gaussian => "Gaussian", Program::Orca => "ORCA", _ => "" };
        let imag = vib.imaginary_count();
        let header = if imag > 0 {
            format!("{prog} Vibrations ({} modes, {imag} imag)", vib.modes.len())
        } else {
            format!("{prog} Vibrations ({} modes)", vib.modes.len())
        };
        canvas.text(10 * scale, 8 * scale, &header, 0x0f172a, scale);

        let draw_btn = |canvas: &mut Canvas, r: (i32, i32, i32, i32), label: &str, active: bool| {
            let (bg, border, fg) = if active {
                (0x2563eb, 0x1d4ed8, 0xffffff)
            } else {
                (0xe2e8f0, 0x94a3b8, 0x1e293b)
            };
            canvas.rect(r.0, r.1, r.2, r.3, bg, border, 1.0);
            let tw = label.chars().count() as i32 * 8 * scale;
            canvas.text(r.0 + (r.2 - tw) / 2, r.1 + (r.3 - 8 * scale) / 2, label, fg, scale);
        };
        draw_btn(canvas, lay.play_r, if self.vib_playing { "Pause" } else { "Play" }, self.vib_playing);
        draw_btn(canvas, lay.minus_r, "-", false);
        let amp_txt = format!("{:.2}A", self.vib_amp);
        let amp_x = lay.minus_r.0 + lay.minus_r.2 + (52 * scale - amp_txt.len() as i32 * 8 * scale) / 2;
        canvas.text(amp_x, lay.minus_r.1 + (lay.minus_r.3 - 8 * scale) / 2, &amp_txt, 0x334155, scale);
        draw_btn(canvas, lay.plus_r, "+", false);
        draw_btn(canvas, lay.vec_r, "Vec", self.vib_vectors);
        draw_btn(canvas, lay.ir_r, "IR", self.want_ir_window);
        draw_btn(canvas, lay.csv_r, "CSV", false);
        draw_btn(canvas, lay.coords_r, "Coords", false);

        // Ô nhập hệ số hiệu chỉnh tần số (Scale factor, mặc định 1.0000)
        canvas.text(lay.scale_lbl_x, lay.scale_r.1 + (lay.scale_r.3 - 8 * scale) / 2, "Scale:", 0x334155, scale);
        if let Some(inp) = &self.vib_scale_input {
            inp.paint(canvas, lay.scale_r, scale);
        } else {
            canvas.rect(lay.scale_r.0, lay.scale_r.1, lay.scale_r.2, lay.scale_r.3, 0xffffff, 0x94a3b8, 1.0);
            let scale_txt = format!("{:.4}", self.vib_scale_factor);
            canvas.text(lay.scale_r.0 + 6 * scale, lay.scale_r.1 + (lay.scale_r.3 - 8 * scale) / 2, &scale_txt, 0x0f172a, scale);
        }

        // Thanh tiêu đề cột bảng tần số
        canvas.rect(0, 54 * scale, w, 20 * scale, 0xe2e8f0, 0xcbd5e1, 1.0);
        let (c_idx, c_freq, c_sym, c_ir) = (12 * scale, 64 * scale, 210 * scale, 300 * scale);
        let hdr_y = 60 * scale;
        canvas.text(c_idx, hdr_y, "#", 0x1e293b, scale);
        canvas.text(c_freq, hdr_y, "Freq (cm-1)", 0x1e293b, scale);
        canvas.text(c_sym, hdr_y, "Sym", 0x1e293b, scale);
        canvas.text(c_ir, hdr_y, "IR (km/mol)", 0x1e293b, scale);

        let visible = ((h - lay.table_top).max(0) / lay.row_h) as usize;
        let max_scroll = vib.modes.len().saturating_sub(visible);
        let scroll = self.vib_scroll.min(max_scroll);

        for slot in 0..visible {
            let idx = scroll + slot;
            if idx >= vib.modes.len() { break; }
            let m = &vib.modes[idx];
            let ry = lay.table_top + slot as i32 * lay.row_h;
            let selected = self.vib_mode == Some(idx);
            let hovered = self.vib_hover == Some(idx);
            let bg = if selected {
                0xdbeafe
            } else if hovered {
                0xe0f2fe
            } else if idx % 2 == 0 {
                0xffffff
            } else {
                0xf8fafc
            };
            canvas.rect(0, ry, w, lay.row_h, bg, 0xe2e8f0, 1.0);
            if selected {
                canvas.rect(0, ry, 4 * scale, lay.row_h, 0x2563eb, 0x2563eb, 1.0);
            }
            let ty = ry + (lay.row_h - 8 * scale) / 2;
            let scaled_f = m.freq_cm1 * self.vib_scale_factor;
            let fg = if scaled_f < 0.0 { 0xdc2626 } else { 0x0f172a };
            canvas.text(c_idx, ty, &format!("{}", m.index), 0x475569, scale);
            let freq_s = if scaled_f < 0.0 {
                format!("{:8.2} i", scaled_f)
            } else {
                format!("{:8.2}", scaled_f)
            };
            canvas.text(c_freq, ty, &freq_s, fg, scale);
            canvas.text(c_sym, ty, &m.symmetry, 0x334155, scale);
            let ir_s = m.ir_intensity.map(|v| format!("{v:8.2}")).unwrap_or_else(|| "     -".into());
            canvas.text(c_ir, ty, &ir_s, 0x475569, scale);
        }

        // Thanh cuộn dọc mảnh bên phải nếu danh sách dài hơn khung hiển thị
        if vib.modes.len() > visible && visible > 0 {
            let track_h = (h - lay.table_top).max(1);
            let thumb_h = ((visible as f32 / vib.modes.len() as f32) * track_h as f32).max(20.0 * scale as f32) as i32;
            let thumb_y = lay.table_top + ((scroll as f32 / max_scroll.max(1) as f32) * (track_h - thumb_h) as f32) as i32;
            canvas.rect(w - 8 * scale, lay.table_top, 8 * scale, track_h, 0xf1f5f9, 0xe2e8f0, 1.0);
            canvas.rect(w - 7 * scale, thumb_y, 6 * scale, thumb_h, 0x94a3b8, 0x64748b, 1.0);
        }
    }

    fn vib_mouse_down(&mut self) -> bool {
        let scale = self.vib_scale();
        let lay = self.vib_layout(self.vib_size.0, self.vib_size.1, scale);
        let (mx, my) = self.vib_mouse;
        let in_scale = mx >= lay.scale_r.0 as f32
            && mx < (lay.scale_r.0 + lay.scale_r.2) as f32
            && my >= lay.scale_r.1 as f32
            && my < (lay.scale_r.1 + lay.scale_r.3) as f32;
        if in_scale {
            let just_opened = self.vib_scale_input.is_none();
            let inp = self.vib_scale_input.get_or_insert_with(|| {
                TextInput::new_selected(format!("{:.4}", self.vib_scale_factor), true, 7)
            });
            inp.mouse_down(mx, lay.scale_r.0, scale, just_opened);
            return true;
        }
        false
    }

    fn vib_mouse_move(&mut self) -> bool {
        let scale = self.vib_scale();
        let lay = self.vib_layout(self.vib_size.0, self.vib_size.1, scale);
        if let Some(inp) = self.vib_scale_input.as_mut() {
            if inp.dragging {
                return inp.mouse_move(self.vib_mouse.0, lay.scale_r.0, scale);
            }
        }
        let hover = if self.vib_mouse.1 >= lay.table_top as f32 {
            let idx = self.vib_scroll + ((self.vib_mouse.1 as i32 - lay.table_top) / lay.row_h) as usize;
            self.vibrations.as_ref().filter(|v| idx < v.modes.len()).map(|_| idx)
        } else {
            None
        };
        if hover != self.vib_hover {
            self.vib_hover = hover;
            return true;
        }
        false
    }

    fn vib_mouse_up(&mut self) -> bool {
        if let Some(inp) = self.vib_scale_input.as_mut() {
            if inp.dragging {
                inp.mouse_up();
                return true;
            }
        }
        self.click_vib()
    }

    fn click_vib(&mut self) -> bool {
        let scale = self.vib_scale();
        let lay = self.vib_layout(self.vib_size.0, self.vib_size.1, scale);
        let (mx, my) = self.vib_mouse;
        let in_rect = |r: (i32, i32, i32, i32)| {
            mx >= r.0 as f32 && mx < (r.0 + r.2) as f32 && my >= r.1 as f32 && my < (r.1 + r.3) as f32
        };
        if in_rect(lay.scale_r) {
            if self.vib_scale_input.is_none() {
                self.vib_scale_input = Some(TextInput::new_selected(format!("{:.4}", self.vib_scale_factor), true, 7));
            }
            return true;
        }
        let mut changed = false;
        if self.vib_scale_input.is_some() {
            self.commit_vib_scale();
            changed = true;
        }
        if in_rect(lay.play_r) {
            self.toggle_vib_play();
            return true;
        }
        if in_rect(lay.minus_r) {
            self.vib_amp = (self.vib_amp - 0.10).clamp(0.10, 1.20);
            self.apply_vib_frame();
            return true;
        }
        if in_rect(lay.plus_r) {
            self.vib_amp = (self.vib_amp + 0.10).clamp(0.10, 1.20);
            self.apply_vib_frame();
            return true;
        }
        if in_rect(lay.vec_r) {
            self.vib_vectors = !self.vib_vectors;
            if self.vib_vectors && self.vib_mode.is_none() {
                self.select_vib_mode(0);
            }
            return true;
        }
        if in_rect(lay.ir_r) {
            self.want_ir_window = !self.want_ir_window;
            return true;
        }
        if in_rect(lay.csv_r) {
            self.export_vibrations_csv();
            return true;
        }
        if in_rect(lay.coords_r) {
            self.save_coordinates();
            if let Some(w) = &self.vib_window {
                w.set_title(&format!("CMDView — Vibrational Frequencies | {}", self.message));
            }
            return true;
        }
        if my >= lay.table_top as f32 {
            let slot = ((my as i32 - lay.table_top) / lay.row_h) as usize;
            let idx = self.vib_scroll + slot;
            if self.vibrations.as_ref().is_some_and(|v| idx < v.modes.len()) {
                self.select_vib_mode(idx);
                return true;
            }
        }
        changed
    }

    fn draw_vib(&mut self) {
        let (Some(window), Some(mut surface)) = (self.vib_window.clone(), self.vib_surface.take()) else { return };
        let size = window.inner_size();
        if let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) {
            self.vib_size = (w.get() as i32, h.get() as i32);
            surface.resize(w, h).expect("failed to resize vibrations surface");
            let mut buffer = surface.buffer_mut().expect("failed to acquire vibrations buffer");
            buffer.fill(0xffffff);
            let mut buf = Buffers::default();
            let scale = self.vib_scale();
            let mut canvas = Canvas { px: &mut buffer, buf: &mut buf, w: w.get() as i32, h: h.get() as i32 };
            self.paint_vib(&mut canvas, scale);
            buffer.present().expect("failed to present vibrations buffer");
        }
        self.vib_surface = Some(surface);
    }

    // ========================================================================
    // Cửa sổ Phổ IR (Lorentzian + vạch phổ, trục số sóng đảo ngược 4000 -> 0 cm⁻¹)
    // ========================================================================

    fn ir_scale(&self) -> i32 {
        self.ir_window.as_ref().map_or(1.0, |w| w.scale_factor()).round().max(1.0) as i32
    }

    fn ir_layout(&self, w: i32, h: i32, scale: i32) -> IrLayout {
        let header_h = 46 * scale;
        let btn_h = 22 * scale;
        let btn_y = 12 * scale;
        let gap = 6 * scale;
        let csv_w = 38 * scale;
        let png_w = 38 * scale;
        let mode_w = 68 * scale;
        let sticks_w = 56 * scale;
        let grid_w = 42 * scale;
        let csv_r = (w - 12 * scale - csv_w, btn_y, csv_w, btn_h);
        let png_r = (csv_r.0 - gap - png_w, btn_y, png_w, btn_h);
        let mode_r = (png_r.0 - gap - mode_w, btn_y, mode_w, btn_h);
        let sticks_r = (mode_r.0 - gap - sticks_w, btn_y, sticks_w, btn_h);
        let grid_r = (sticks_r.0 - gap - grid_w, btn_y, grid_w, btn_h);
        let left = 72 * scale;
        let right = 24 * scale;
        let top = header_h + 24 * scale;
        let bottom = 42 * scale;
        let plot_r = (left, top, (w - left - right).max(80 * scale), (h - top - bottom).max(80 * scale));
        IrLayout { plot_r, grid_r, sticks_r, mode_r, png_r, csv_r }
    }

    fn ir_wavenumber_range(&self) -> (f32, f32) {
        let sf = self.vib_scale_factor;
        let max_f = self.vibrations.as_ref()
            .map(|v| v.modes.iter().map(|m| m.freq_cm1 * sf).fold(0.0f32, f32::max))
            .unwrap_or(4000.0);
        let hi = (((max_f + 200.0) / 500.0).ceil() * 500.0).max(4000.0);
        (0.0, hi)
    }

    fn paint_ir(&self, canvas: &mut Canvas, scale: i32) {
        let (w, h) = (canvas.w, canvas.h);
        let lay = self.ir_layout(w, h, scale);
        let plot_r = lay.plot_r;
        canvas.rect(0, 0, w, 46 * scale, 0xf8fafc, 0xcbd5e1, 1.0);

        let Some(vib) = &self.vibrations else {
            canvas.text(12 * scale, 16 * scale, "No IR spectrum data", 0x475569, scale);
            return;
        };
        let sf = self.vib_scale_factor;
        let prog = match vib.program { Program::Gaussian => "Gaussian", Program::Orca => "ORCA", _ => "" };
        let title = if (sf - 1.0).abs() > 1e-4 {
            format!("{prog} IR Spectrum (x{sf:.4}, FWHM 24 cm-1)")
        } else {
            format!("{prog} IR Spectrum (FWHM 24 cm-1)")
        };
        canvas.text(12 * scale, 8 * scale, &title, 0x0f172a, scale);
        let subtitle = if let Some(idx) = self.vib_mode {
            let m = &vib.modes[idx];
            let ir_s = m.ir_intensity.map(|v| format!(" | IR={v:.1} km/mol")).unwrap_or_default();
            format!("Mode #{}: {:.1} cm-1 ({}){}", m.index, m.freq_cm1 * sf, m.symmetry, ir_s)
        } else {
            "Click any peak to animate mode".to_string()
        };
        canvas.text(12 * scale, 26 * scale, &subtitle, 0x334155, scale);

        let draw_btn = |canvas: &mut Canvas, r: (i32, i32, i32, i32), label: &str, active: bool| {
            let (bg, border, fg) = if active {
                (0x2563eb, 0x1d4ed8, 0xffffff)
            } else {
                (0xe2e8f0, 0x94a3b8, 0x1e293b)
            };
            canvas.rect(r.0, r.1, r.2, r.3, bg, border, 1.0);
            let tw = label.chars().count() as i32 * 8 * scale;
            canvas.text(r.0 + (r.2 - tw) / 2, r.1 + (r.3 - 8 * scale) / 2, label, fg, scale);
        };
        draw_btn(canvas, lay.grid_r, "Grid", self.ir_show_grid);
        draw_btn(canvas, lay.sticks_r, "Sticks", self.ir_show_sticks);
        draw_btn(canvas, lay.mode_r, if self.ir_transmittance { "Trans %" } else { "Absorb" }, false);
        draw_btn(canvas, lay.png_r, "PNG", false);
        draw_btn(canvas, lay.csv_r, "CSV", false);

        canvas.rect(plot_r.0, plot_r.1, plot_r.2, plot_r.3, 0xffffff, 0x94a3b8, 1.0);

        let (nu_min, nu_max) = self.ir_wavenumber_range();
        let fwhm = 24.0f32;
        let samples = plot_r.2.max(200) as usize;
        let mut curve: Vec<(f32, f32)> = Vec::with_capacity(samples + 1);
        let mut y_max = vib.modes.iter()
            .filter(|m| m.freq_cm1 * sf > 0.0)
            .map(|m| vib.ir_intensity_at(m.freq_cm1 * sf, fwhm, sf))
            .fold(0.0f32, f32::max);
        for s in 0..=samples {
            let frac = s as f32 / samples as f32;
            // Trục số sóng chuẩn hóa học: cao bên trái (4000) -> thấp bên phải (0)
            let nu = nu_max - frac * (nu_max - nu_min);
            let inten = vib.ir_intensity_at(nu, fwhm, sf);
            y_max = y_max.max(inten);
            curve.push((nu, inten));
        }
        let y_scale_max = (y_max * 1.12).max(1.0);

        let nu_to_x = |nu: f32| -> f32 {
            let frac = ((nu_max - nu) / (nu_max - nu_min)).clamp(0.0, 1.0);
            plot_r.0 as f32 + frac * plot_r.2 as f32
        };
        let val_to_y = |inten: f32| -> f32 {
            let frac = (inten / y_scale_max).clamp(0.0, 1.0);
            if self.ir_transmittance {
                // Transmittance: nền 100% ở trên, đỉnh chỉa xuống dưới (tối đa 88% hấp thụ)
                plot_r.1 as f32 + (0.06 + frac * 0.88) * plot_r.3 as f32
            } else {
                // Absorption: nền 0 ở dưới, đỉnh chỉa lên trên
                plot_r.1 as f32 + plot_r.3 as f32 - frac * plot_r.3 as f32
            }
        };

        // Lưới ngang (hoặc vạch chia ngắn khi ẩn lưới) + nhãn trục Y
        for k in 0..=4 {
            let frac = k as f32 / 4.0;
            let py = plot_r.1 + plot_r.3 - (frac * plot_r.3 as f32).round() as i32;
            if k > 0 && k < 4 {
                if self.ir_show_grid {
                    canvas.line_2d(
                        ((plot_r.0 + 1) as f32, py as f32),
                        ((plot_r.0 + plot_r.2 - 1) as f32, py as f32),
                        scale as f32,
                        0xe2e8f0,
                    );
                } else {
                    canvas.line_2d(
                        ((plot_r.0 - 4 * scale) as f32, py as f32),
                        (plot_r.0 as f32, py as f32),
                        scale as f32,
                        0x64748b,
                    );
                }
            }
            let lbl = if self.ir_transmittance {
                format!("{:.0}%", frac * 100.0)
            } else {
                format!("{:.0}", frac * y_scale_max)
            };
            let tw = lbl.chars().count() as i32 * 8 * scale;
            canvas.text((plot_r.0 - 6 * scale - tw).max(4), py - 4 * scale, &lbl, 0x475569, scale);
        }

        // Nhãn trục X (bội của 500 cm⁻¹) + lưới dọc hoặc vạch chia ngắn
        let mut nu = nu_min;
        while nu <= nu_max + 1.0 {
            let px = nu_to_x(nu) as i32;
            if nu > nu_min && nu < nu_max {
                if self.ir_show_grid {
                    canvas.line_2d(
                        (px as f32, (plot_r.1 + 1) as f32),
                        (px as f32, (plot_r.1 + plot_r.3 - 1) as f32),
                        scale as f32,
                        0xf1f5f9,
                    );
                } else {
                    canvas.line_2d(
                        (px as f32, (plot_r.1 + plot_r.3) as f32),
                        (px as f32, (plot_r.1 + plot_r.3 + 4 * scale) as f32),
                        scale as f32,
                        0x64748b,
                    );
                }
            }
            let lbl = format!("{:.0}", nu);
            let tw = lbl.chars().count() as i32 * 8 * scale;
            canvas.text(px - tw / 2, plot_r.1 + plot_r.3 + 6 * scale, &lbl, 0x475569, scale);
            nu += 500.0;
        }
        let x_title = "Wavenumber (cm-1)";
        let x_tw = x_title.len() as i32 * 8 * scale;
        canvas.text(plot_r.0 + (plot_r.2 - x_tw) / 2, h - 14 * scale, x_title, 0x334155, scale);
        let y_title = if self.ir_transmittance {
            "Transmittance (%)"
        } else if vib.has_ir_intensities() {
            "IR Inten (km/mol)"
        } else {
            "Rel. Intensity"
        };
        canvas.text(8 * scale, plot_r.1 - 18 * scale, y_title, 0x334155, scale);

        // Vạch phổ dọc (stick spectrum) cho từng mode dương (có thể ẩn qua nút Sticks)
        if self.ir_show_sticks {
            let base_y = val_to_y(0.0);
            for (i, m) in vib.modes.iter().enumerate() {
                let f = m.freq_cm1 * sf;
                if f <= 0.0 { continue; }
                let inten = m.ir_intensity.unwrap_or(1.0).max(0.0);
                let x = nu_to_x(f);
                let y = val_to_y(inten);
                let selected = self.vib_mode == Some(i);
                let (col, lw) = if selected { (0xf59e0b, 2.5 * scale as f32) } else { (0x94a3b8, scale as f32) };
                canvas.line_2d((x, base_y), (x, y), lw, col);
            }
        }

        // Đường phổ Lorentzian liên tục
        let pts: Vec<(f32, f32)> = curve.iter().map(|&(nu, inten)| (nu_to_x(nu), val_to_y(inten))).collect();
        for seg in pts.windows(2) {
            canvas.line_2d(seg[0], seg[1], 1.8 * scale as f32, 0x2563eb);
        }

        // Chấm cam nổi bật tại mode đang chọn
        if let Some(idx) = self.vib_mode {
            let f = vib.modes[idx].freq_cm1 * sf;
            if f > 0.0 {
                let x = nu_to_x(f);
                let y = val_to_y(vib.ir_intensity_at(f, fwhm, sf));
                canvas.circle_2d(x, y, 5.0 * scale as f32, 0xf59e0b, 0x92400e);
            }
        }
    }

    fn export_ir_png(&mut self) {
        if self.vibrations.is_none() { return; }
        let Some(path) = export::pick_save_path(export::SaveDialog::IrPng, self.source_path.as_deref()) else {
            return;
        };
        let (w, h) = (1600i32, 960i32);
        let mut px = vec![0xffffffu32; (w * h) as usize];
        let mut buf = Buffers::default();
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
        self.paint_ir(&mut canvas, 2);
        let msg = match export::save_png(&path, w as u32, h as u32, &px, 300) {
            Ok(()) => format!("Exported IR PNG: {}", path.display()),
            Err(e) => e,
        };
        if let Some(win) = &self.ir_window {
            win.set_title(&format!("CMDView — IR Spectrum | {msg}"));
        }
        self.message = msg;
    }

    fn click_ir(&mut self) -> bool {
        let scale = self.ir_scale();
        let lay = self.ir_layout(self.ir_size.0, self.ir_size.1, scale);
        let (mx, my) = self.ir_mouse;
        let in_rect = |r: (i32, i32, i32, i32)| {
            mx >= r.0 as f32 && mx < (r.0 + r.2) as f32 && my >= r.1 as f32 && my < (r.1 + r.3) as f32
        };
        if in_rect(lay.grid_r) {
            self.ir_show_grid = !self.ir_show_grid;
            return true;
        }
        if in_rect(lay.sticks_r) {
            self.ir_show_sticks = !self.ir_show_sticks;
            return true;
        }
        if in_rect(lay.mode_r) {
            self.ir_transmittance = !self.ir_transmittance;
            return true;
        }
        if in_rect(lay.png_r) {
            self.export_ir_png();
            return true;
        }
        if in_rect(lay.csv_r) {
            self.export_vibrations_csv();
            return true;
        }
        if in_rect(lay.plot_r) {
            let (nu_min, nu_max) = self.ir_wavenumber_range();
            let frac = ((mx - lay.plot_r.0 as f32) / lay.plot_r.2.max(1) as f32).clamp(0.0, 1.0);
            let clicked_nu = nu_max - frac * (nu_max - nu_min);
            let sf = self.vib_scale_factor;
            let best = self.vibrations.as_ref().and_then(|v| {
                v.modes.iter().enumerate()
                    .filter(|(_, m)| m.freq_cm1 * sf > 0.0)
                    .min_by(|(_, a), (_, b)| (a.freq_cm1 * sf - clicked_nu).abs().total_cmp(&(b.freq_cm1 * sf - clicked_nu).abs()))
                    .map(|(i, _)| i)
            });
            if let Some(idx) = best {
                self.select_vib_mode(idx);
                return true;
            }
        }
        false
    }

    fn draw_ir(&mut self) {
        let (Some(window), Some(mut surface)) = (self.ir_window.clone(), self.ir_surface.take()) else { return };
        let size = window.inner_size();
        if let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) {
            self.ir_size = (w.get() as i32, h.get() as i32);
            surface.resize(w, h).expect("failed to resize IR surface");
            let mut buffer = surface.buffer_mut().expect("failed to acquire IR buffer");
            buffer.fill(0xffffff);
            let mut buf = Buffers::default();
            let scale = self.ir_scale();
            let mut canvas = Canvas { px: &mut buffer, buf: &mut buf, w: w.get() as i32, h: h.get() as i32 };
            self.paint_ir(&mut canvas, scale);
            buffer.present().expect("failed to present IR buffer");
        }
        self.ir_surface = Some(surface);
    }

    fn menu_toggle_rect(&self) -> (i32, i32, i32, i32) {
        let scale = self.scale();
        (8, 6 * scale, 20 * scale, 16 * scale)
    }

    fn menu_top(&self) -> i32 {
        26 * self.scale()
    }

    fn click_menu(&mut self) -> bool {
        let scale = self.scale();
        let (mx, my) = self.mouse;
        let (tx, ty, tw, th) = self.menu_toggle_rect();
        if mx >= (tx - 2 * scale) as f32
            && mx <= (tx + tw + 2 * scale) as f32
            && my >= (ty - 2 * scale) as f32
            && my <= (ty + th + 2 * scale) as f32
        {
            self.show_menu = !self.show_menu;
            return true;
        }
        if !self.show_menu { return false; }
        let top = self.menu_top();
        let items = self.menu_items();
        for (row, (label, _)) in items.iter().enumerate() {
            let y0 = (top + row as i32 * 12 * scale - 2 * scale) as f32;
            let y1 = y0 + (12 * scale) as f32;
            let x0 = 4.0;
            let x1 = (12 + label.chars().count() as i32 * 8 * scale) as f32;
            if mx >= x0 && mx <= x1 && my >= y0 && my < y1 {
                self.trigger_menu(row);
                return true;
            }
        }
        false
    }

    fn info_box(&self) -> (i32, i32, i32, i32, Vec<String>) {
        let scale = self.scale();
        let mut lines = vec![
            format!("{} v{}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")),
            "Chemistry, Materials & Drug Discovery View".to_string(),
            "Developer: Le Nhan Pham".to_string(),
            "GitHub: github.com/lenhanpham/CMDView".to_string(),
        ];
        if let Some(p) = &self.source_path {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !name.is_empty() {
                lines.push(format!("Topology: {name} ({} atoms)", self.atoms.len()));
            }
        }
        if let Some(p) = &self.trajectory_path {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !name.is_empty() {
                let n = self.trajectory.as_ref().map_or(0, Trajectory::len);
                let range_str = self
                    .trajectory
                    .as_ref()
                    .and_then(|t| t.range)
                    .filter(|r| r.is_sliced())
                    .map(|r| format!("/{} frames, {}..={} step {}", r.total_frames, r.start_frame, r.stop_frame, r.interval))
                    .unwrap_or_else(|| " frames".to_string());
                lines.push(format!("DCD: {name} ({n}{range_str}, matched by atom order)"));
            }
        } else if let Some(traj) = &self.trajectory {
            if let Some(r) = traj.range {
                let kind = match traj.program {
                    Program::Xyz => "XYZ",
                    Program::Pdb => "PDB",
                    _ => "Trajectory",
                };
                if r.is_sliced() {
                    lines.push(format!(
                        "{kind} Trajectory: {}/{} frames, {}..={} step {}",
                        traj.len(), r.total_frames, r.start_frame, r.stop_frame, r.interval
                    ));
                } else {
                    lines.push(format!("{kind} Trajectory: {} frames", traj.len()));
                }
            }
        }
        if let Some(traj) = &self.trajectory {
            if let Some(info) = &traj.dcd_info {
                if !info.title.is_empty() {
                    let t: String = info.title.chars().take(68).collect();
                    lines.push(format!("DCD title: {t}"));
                }
                if info.delta > 0.0 {
                    lines.push(format!("DCD timestep: {:.4} AKMA (~{:.2} fs)", info.delta, info.delta * 48.88821));
                }
                if info.nset_mismatch {
                    lines.push(format!(
                        "Note: DCD header NSET={} differs from actual frames={}",
                        info.nset_header,
                        traj.len()
                    ));
                }
            }
            if let Some(note) = &traj.truncated_note {
                lines.push(format!("Note: {note}"));
            }
        }
        if let Some([a, b, c, al, be, ga]) = self.cell {
            lines.push(format!("Unit Cell: a={a:.3} b={b:.3} c={c:.3} A | {al:.1} {be:.1} {ga:.1} deg"));
        }
        lines.push("(Click outside or press I / Esc to close)".to_string());
        let max_chars = lines.iter().map(|s| s.chars().count()).max().unwrap_or(0) as i32;
        let pad_x = 14 * scale;
        let pad_y = 12 * scale;
        let line_h = 14 * scale;
        let box_w = max_chars * 8 * scale + pad_x * 2;
        let box_h = lines.len() as i32 * line_h + pad_y * 2 - 4 * scale;
        let bx = (self.last_size.0 - box_w) / 2;
        let by = (self.last_size.1 - box_h) / 2;
        (bx, by, box_w, box_h, lines)
    }

    fn in_info_box(&self) -> bool {
        let (bx, by, box_w, box_h, _) = self.info_box();
        let (mx, my) = self.mouse;
        mx >= bx as f32 && mx < (bx + box_w) as f32 && my >= by as f32 && my < (by + box_h) as f32
    }

    fn export_dims(&self, dpi: u32) -> (i32, i32, f32) {
        let (base_w, base_h) = (self.last_size.0.max(300), self.last_size.1.max(200));
        let dpi = dpi.clamp(36, 2400);
        let mut ratio = dpi as f32 / 96.0;
        let long = base_w.max(base_h) as f32;
        if long * ratio > 10_000.0 {
            ratio = 10_000.0 / long;
        }
        let out_w = (base_w as f32 * ratio).round().max(100.0) as i32;
        let out_h = (base_h as f32 * ratio).round().max(100.0) as i32;
        (out_w, out_h, ratio)
    }

    fn parsed_prompt_dpi(&self) -> u32 {
        self.export_prompt
            .as_ref()
            .and_then(|inp| inp.text.trim().parse::<u32>().ok())
            .filter(|&d| d > 0)
            .unwrap_or(300)
            .clamp(36, 2400)
    }

    fn export_box(&self) -> ExportBoxLayout {
        let scale = self.scale();
        let box_w = 340 * scale;
        let box_h = 114 * scale;
        let bx = (self.last_size.0 - box_w) / 2;
        let by = (self.last_size.1 - box_h) / 2;
        let btn_w = 88 * scale;
        let btn_h = 24 * scale;
        let btn_y = by + box_h - btn_h - 12 * scale;
        let field_r = (bx + 158 * scale, by + 29 * scale, 96 * scale, 18 * scale);
        let ok_r = (bx + box_w - btn_w * 2 - 22 * scale, btn_y, btn_w, btn_h);
        let cancel_r = (bx + box_w - btn_w - 12 * scale, btn_y, btn_w, btn_h);
        ExportBoxLayout { box_r: (bx, by, box_w, box_h), field_r, ok_r, cancel_r }
    }

    fn open_export_prompt(&mut self) {
        if self.atoms.is_empty() {
            self.message = "No structure loaded to export".into();
            return;
        }
        self.show_info = false;
        self.traj_prompt = None;
        self.export_prompt = Some(TextInput::new_selected(self.export_dpi.to_string(), false, 4));
    }

    fn confirm_export_prompt(&mut self) {
        let dpi = self.parsed_prompt_dpi();
        self.export_dpi = dpi;
        self.export_prompt = None;
        self.export_image(dpi);
    }

    fn handle_export_prompt_key(&mut self, key: &Key) -> bool {
        let Some(input) = self.export_prompt.as_mut() else { return false };
        match key.as_ref() {
            Key::Named(NamedKey::Enter) => self.confirm_export_prompt(),
            Key::Named(NamedKey::Escape) => {
                self.export_prompt = None;
            }
            _ => {
                input.handle_key(key, self.mods);
            }
        }
        true
    }

    fn export_mouse_down(&mut self) -> bool {
        if self.export_prompt.is_none() { return false; }
        let scale = self.scale();
        let lay = self.export_box();
        let (mx, my) = self.mouse;
        let in_field = mx >= lay.field_r.0 as f32
            && mx < (lay.field_r.0 + lay.field_r.2) as f32
            && my >= lay.field_r.1 as f32
            && my < (lay.field_r.1 + lay.field_r.3) as f32;
        if in_field {
            if let Some(inp) = self.export_prompt.as_mut() {
                inp.mouse_down(mx, lay.field_r.0, scale, false);
            }
            return true;
        }
        false
    }

    fn export_mouse_move(&mut self) -> bool {
        let scale = self.scale();
        let lay = self.export_box();
        if let Some(inp) = self.export_prompt.as_mut() {
            if inp.dragging {
                return inp.mouse_move(self.mouse.0, lay.field_r.0, scale);
            }
        }
        false
    }

    fn export_mouse_up(&mut self) -> bool {
        if let Some(inp) = self.export_prompt.as_mut() {
            if inp.dragging {
                inp.mouse_up();
                return true;
            }
        }
        false
    }

    fn parsed_traj_range(&self) -> (usize, usize, usize, usize) {
        let Some(p) = &self.traj_prompt else { return (1, 1, 1, 1) };
        let total = p.total_frames.max(1);
        let start = p.fields[0].text.trim().parse::<usize>().ok().filter(|&v| v > 0).unwrap_or(1).clamp(1, total);
        let stop = p.fields[1].text.trim().parse::<usize>().ok().filter(|&v| v > 0).unwrap_or(total).clamp(start, total);
        let interval = p.fields[2].text.trim().parse::<usize>().ok().filter(|&v| v > 0).unwrap_or(1);
        let count = (stop - start) / interval + 1;
        (start, stop, interval, count)
    }

    fn traj_box(&self) -> TrajBoxLayout {
        let scale = self.scale();
        let box_w = 396 * scale;
        let box_h = 188 * scale;
        let bx = (self.last_size.0 - box_w) / 2;
        let by = (self.last_size.1 - box_h) / 2;
        let fx = bx + 178 * scale;
        let fw = 112 * scale;
        let fh = 18 * scale;
        let field_r = [
            (fx, by + 54 * scale, fw, fh),
            (fx, by + 80 * scale, fw, fh),
            (fx, by + 106 * scale, fw, fh),
        ];
        let btn_w = 88 * scale;
        let btn_h = 24 * scale;
        let btn_y = by + box_h - btn_h - 12 * scale;
        let ok_r = (bx + box_w - btn_w * 2 - 22 * scale, btn_y, btn_w, btn_h);
        let cancel_r = (bx + box_w - btn_w - 12 * scale, btn_y, btn_w, btn_h);
        TrajBoxLayout { box_r: (bx, by, box_w, box_h), field_r, ok_r, cancel_r }
    }

    fn confirm_traj_prompt(&mut self) {
        let (start, stop, interval, _) = self.parsed_traj_range();
        let Some(prompt) = self.traj_prompt.take() else { return };
        match prompt.pending {
            PendingTraj::Dcd(path) => self.attach_dcd(&path, start, stop, interval),
            PendingTraj::Indexed(traj) => self.attach_indexed_traj(&prompt.path, traj, start, stop, interval),
        }
    }

    fn handle_traj_prompt_key(&mut self, key: &Key) -> bool {
        if self.traj_prompt.is_none() { return false; }
        match key.as_ref() {
            Key::Named(NamedKey::Enter) => self.confirm_traj_prompt(),
            Key::Named(NamedKey::Escape) => {
                self.traj_prompt = None;
            }
            Key::Named(NamedKey::Tab) => {
                if let Some(p) = self.traj_prompt.as_mut() {
                    p.focused = if self.mods.shift_key() { (p.focused + 2) % 3 } else { (p.focused + 1) % 3 };
                    let f = &mut p.fields[p.focused];
                    f.anchor = 0;
                    f.cursor = f.text.len();
                }
            }
            Key::Named(NamedKey::ArrowDown) => {
                if let Some(p) = self.traj_prompt.as_mut() {
                    p.focused = (p.focused + 1) % 3;
                    let f = &mut p.fields[p.focused];
                    f.anchor = 0;
                    f.cursor = f.text.len();
                }
            }
            Key::Named(NamedKey::ArrowUp) => {
                if let Some(p) = self.traj_prompt.as_mut() {
                    p.focused = (p.focused + 2) % 3;
                    let f = &mut p.fields[p.focused];
                    f.anchor = 0;
                    f.cursor = f.text.len();
                }
            }
            _ => {
                if let Some(p) = self.traj_prompt.as_mut() {
                    p.fields[p.focused].handle_key(key, self.mods);
                }
            }
        }
        true
    }

    fn traj_mouse_down(&mut self) -> bool {
        if self.traj_prompt.is_none() { return false; }
        let scale = self.scale();
        let lay = self.traj_box();
        let (mx, my) = self.mouse;
        for (i, &fr) in lay.field_r.iter().enumerate() {
            if mx >= fr.0 as f32 && mx < (fr.0 + fr.2) as f32 && my >= fr.1 as f32 && my < (fr.1 + fr.3) as f32 {
                if let Some(p) = self.traj_prompt.as_mut() {
                    let switched = p.focused != i;
                    p.focused = i;
                    p.fields[i].mouse_down(mx, fr.0, scale, switched);
                }
                return true;
            }
        }
        false
    }

    fn traj_mouse_move(&mut self) -> bool {
        if self.traj_prompt.is_none() { return false; }
        let scale = self.scale();
        let lay = self.traj_box();
        if let Some(p) = self.traj_prompt.as_mut() {
            let inp = &mut p.fields[p.focused];
            if inp.dragging {
                return inp.mouse_move(self.mouse.0, lay.field_r[p.focused].0, scale);
            }
        }
        false
    }

    fn traj_mouse_up(&mut self) -> bool {
        if let Some(p) = self.traj_prompt.as_mut() {
            let inp = &mut p.fields[p.focused];
            if inp.dragging {
                inp.mouse_up();
                return true;
            }
        }
        false
    }

    /// Kết xuất ảnh độ phân giải cao theo mật độ `dpi` (mặc định 300 DPI), không kèm thanh menu hay khung chọn
    fn render_publication(&mut self, dpi: u32) -> (u32, u32, Vec<u32>) {
        let (out_w, out_h, ratio) = self.export_dims(dpi);
        let pub_scale = (self.scale() as f32 * ratio).round().max(1.0) as i32;

        let mut px = vec![0xffffffu32; (out_w * out_h) as usize];
        let mut buf = Buffers::default();
        buf.reset(px.len());
        let saved_view = std::mem::take(&mut self.view);
        {
            let mut canvas = Canvas { px: &mut px, buf: &mut buf, w: out_w, h: out_h };
            self.paint_scene(&mut canvas, pub_scale, ratio, true);
        }
        self.view = saved_view;
        (out_w as u32, out_h as u32, px)
    }

    fn export_image(&mut self, dpi: u32) {
        if self.atoms.is_empty() {
            self.message = "No structure loaded to export".into();
            return;
        }
        let Some(path) = export::pick_save_path(export::SaveDialog::Png, self.source_path.as_deref()) else {
            return;
        };
        let dpi = dpi.clamp(36, 2400);
        let (w, h, px) = self.render_publication(dpi);
        self.message = match export::save_png(&path, w, h, &px, dpi) {
            Ok(()) => format!("Exported PNG ({w}x{h}, {dpi} DPI): {}", path.display()),
            Err(e) => e,
        };
    }

    fn save_coordinates(&mut self) {
        if self.atoms.is_empty() {
            self.message = "No structure loaded to save".into();
            return;
        }
        let Some(path) = export::pick_save_path(export::SaveDialog::Structure, self.source_path.as_deref()) else {
            return;
        };
        self.message = match export::save_structure(&path, &self.atoms, &self.bonds, self.origin) {
            Ok(()) => format!("Saved coordinates: {}", path.display()),
            Err(e) => e,
        };
    }

    fn paint(&mut self, canvas: &mut Canvas) {
        let scale = self.scale();
        self.paint_scene(canvas, scale, 1.0, false);
    }

    fn paint_scene(&mut self, canvas: &mut Canvas, scale: i32, ratio: f32, for_export: bool) {
        let (w, h) = (canvas.w as f32, canvas.h as f32);
        let k = w.min(h) / 2.0 / self.size * self.zoom;
        if !for_export {
            self.last_k = k;
            self.last_size = (canvas.w, canvas.h);
        }
        let (pan_x, pan_y) = (self.pan.0 * ratio, self.pan.1 * ratio);
        self.view = self.atoms.iter().map(|a| {
            let v = self.rot.map(|row| dot(row, a.p));
            let (_, cov, vdw) = element(&a.s);
            let r = match self.style {
                Style::BallAndStick => k * cov * 0.4,
                Style::Sphere => k * vdw,
                Style::Stick => (k * 0.08).max(0.5 * ratio),
            };
            (w / 2.0 + pan_x + v[0] * k, h / 2.0 + pan_y - v[1] * k, v[2] * k, r)
        }).collect();
        // Vẽ tất cả nguyên tử trước (từ xa tới gần), sau đó vẽ các liên kết trụ 3D theo bộ đệm độ sâu
        let mut atoms: Vec<usize> = (0..self.view.len()).filter(|&i| self.visible(i)).collect();
        atoms.sort_by(|&a, &b| self.view[a].2.total_cmp(&self.view[b].2));
        let outlined = self.style != Style::Stick;
        for &i in &atoms {
            let (x, y, z, r) = self.view[i];
            let color = element(&self.atoms[i].s).0;
            let picked = !for_export && self.pick.contains(&i);
            canvas.ball(x, y, z, r, color, picked, outlined, ratio);
        }
        if self.style != Style::Sphere {
            let mut bond_order: Vec<usize> = (0..self.bonds.len())
                .filter(|&n| self.visible(self.bonds[n].a) && self.visible(self.bonds[n].b))
                .collect();
            bond_order.sort_by(|&m, &n| {
                let zm = self.view[self.bonds[m].a].2 + self.view[self.bonds[m].b].2;
                let zn = self.view[self.bonds[n].a].2 + self.view[self.bonds[n].b].2;
                zm.total_cmp(&zn)
            });
            for n in bond_order {
                let bond = &self.bonds[n];
                let (va, vb) = (self.view[bond.a], self.view[bond.b]);
                let (ca, cb) = (element(&self.atoms[bond.a].s).0, element(&self.atoms[bond.b].s).0);
                let (dx, dy, dz) = (vb.0 - va.0, vb.1 - va.1, vb.2 - va.2);
                // Pháp tuyến trên màn hình vuông góc với trục liên kết, hướng về phía `side`
                let side = self.rot.map(|row| dot(row, bond.side));
                let l = dx.hypot(dy);
                let (mut nx, mut ny) = if l > 1e-3 {
                    (-dy / l, dx / l)
                } else {
                    let sl = side[0].hypot(side[1]);
                    if sl > 1e-3 { (side[0] / sl, -side[1] / sl) } else { (1.0, 0.0) }
                };
                if nx * side[0] - ny * side[1] < 0.0 { (nx, ny) = (-nx, -ny); }
                let mut stroke = |off: f32, width: f32, from: f32, to: f32, c0: u32, c1: u32| {
                    let p = |t: f32| [va.0 + dx * t + nx * off * k, va.1 + dy * t + ny * off * k, va.2 + dz * t];
                    canvas.cylinder(p(from), p(to), (k * width).max(1.0), c0, c1);
                };
                if bond.dative {
                    // Liên kết cho-nhận / trạng thái chuyển tiếp: dạng nét đứt dọc trục 3D
                    const DASHES: [(f32, f32); 7] = [
                        (0.03, 0.11), (0.17, 0.25), (0.31, 0.39), (0.46, 0.54),
                        (0.61, 0.69), (0.75, 0.83), (0.89, 0.97),
                    ];
                    for (from, to) in DASHES {
                        let (c0, c1) = if to <= 0.5 { (ca, ca) } else if from >= 0.5 { (cb, cb) } else { (ca, cb) };
                        stroke(0.0, 0.11, from, to, c0, c1);
                    }
                } else if bond.aromatic && !self.kekule {
                    stroke(0.0, 0.13, 0.0, 1.0, ca, cb);
                    stroke(0.2, 0.06, 0.125, 0.275, ca, ca);
                    stroke(0.2, 0.06, 0.4, 0.6, ca, cb);
                    stroke(0.2, 0.06, 0.725, 0.875, cb, cb);
                } else {
                    match bond.order {
                        // Hai nét bằng nhau, đối xứng qua trục, luôn vuông góc với hướng nhìn
                        2 => { for off in [-0.1, 0.1] { stroke(off, 0.085, 0.0, 1.0, ca, cb); } }
                        3 => { for off in [-0.15, 0.0, 0.15] { stroke(off, 0.075, 0.0, 1.0, ca, cb); } }
                        _ => stroke(0.0, 0.16, 0.0, 1.0, ca, cb),
                    }
                }
            }
        }
        // Mũi tên 3D biểu diễn vector dịch chuyển của mode dao động (tùy chọn [Vec], hỗ trợ xuất PNG)
        if self.vib_vectors {
            if let (Some(vib), Some(idx)) = (&self.vibrations, self.vib_mode) {
                if let Some(mode) = vib.modes.get(idx) {
                    let arrow_color = if mode.freq_cm1 < 0.0 { 0xdc2626 } else { 0x2563eb };
                    let arrow_scale = 0.55 + self.vib_amp * 1.4;
                    let shaft_w = (k * 0.075).max(1.8 * ratio);
                    let head_w = (k * 0.065).max(1.5 * ratio);
                    for (i, d) in mode.disp.iter().enumerate() {
                        if i >= self.view.len() || !self.visible(i) { continue; }
                        let mag = len(*d);
                        if mag < 0.08 { continue; }
                        let va = self.view[i];
                        let rv = self.rot.map(|row| dot(row, *d));
                        let len_px = arrow_scale * k;
                        let (vx, vy, vz) = (rv[0] * len_px, -rv[1] * len_px, rv[2] * len_px);
                        let start = [va.0, va.1, va.2];
                        let tip = [va.0 + vx, va.1 + vy, va.2 + vz];
                        canvas.cylinder(start, tip, shaft_w, arrow_color, arrow_color);
                        // Đầu mũi tên 3D hai cánh vuông góc trục chiếu
                        let l2 = vx.hypot(vy);
                        if l2 > 1e-2 {
                            let (ux, uy) = (vx / l2, vy / l2);
                            let (px, py) = (-uy, ux);
                            let back_len = (0.22 * k).min(l2 * 0.45);
                            let side_len = back_len * 0.48;
                            let back_z = vz * (back_len / l2.max(1e-3)).min(0.45);
                            for sgn in [-1.0f32, 1.0] {
                                let barb = [
                                    tip[0] - ux * back_len + px * side_len * sgn,
                                    tip[1] - uy * back_len + py * side_len * sgn,
                                    tip[2] - back_z,
                                ];
                                canvas.cylinder(tip, barb, head_w, arrow_color, arrow_color);
                            }
                        }
                    }
                }
            }
        }
        if self.symbols || self.numbers {
            for &i in &atoms {
                let a = &self.atoms[i];
                if a.s == "H" { continue; }
                let (vx, vy, vz, vr) = self.view[i];
                let symbol = if self.symbols { a.s.as_str() } else { "" };
                let number = if self.numbers { (i + 1).to_string() } else { String::new() };
                let label = format!("{symbol}{number}");
                let text_w = (label.chars().count() as f32 * 8.0 - 1.0).max(0.0) * scale as f32;
                let text_h = 7.0 * scale as f32;
                let tx = (vx - text_w * 0.5).round() as i32;
                let ty = (vy - text_h * 0.5).round() as i32;
                let c = element(&a.s).0;
                let lum = 0.299 * (c >> 16 & 255) as f32 + 0.587 * (c >> 8 & 255) as f32 + 0.114 * (c & 255) as f32;
                let text_color = if lum < 110.0 { 0xffffff } else { 0x101418 };
                canvas.text_on_ball(tx, ty, &label, text_color, scale, vx, vy, vz, vr);
            }
        }
        // Vẽ khung ô mạng đơn vị (12 cạnh, kiểm tra độ sâu theo bộ đệm z và hỗ trợ xuất PNG)
        if self.show_cell {
            if let Some([va, vb, vc]) = self.cell.and_then(formats::cell_vectors) {
                let mut corners = [[0.0f32; 3]; 8];
                for idx in 0..8usize {
                    let fa = (idx & 1) as f32;
                    let fb = ((idx >> 1) & 1) as f32;
                    let fc = ((idx >> 2) & 1) as f32;
                    let world = [
                        fa * va[0] + fb * vb[0] + fc * vc[0] - self.origin[0],
                        fa * va[1] + fb * vb[1] + fc * vc[1] - self.origin[1],
                        fa * va[2] + fb * vb[2] + fc * vc[2] - self.origin[2],
                    ];
                    let v = self.rot.map(|row| dot(row, world));
                    corners[idx] = [w / 2.0 + pan_x + v[0] * k, h / 2.0 + pan_y - v[1] * k, v[2] * k];
                }
                const EDGES: [(usize, usize); 12] = [
                    (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
                    (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
                ];
                let edge_w = (1.5 * ratio).max(1.2);
                for (a, b) in EDGES {
                    canvas.line_3d(corners[a], corners[b], edge_w, 0x64748b);
                }
            }
        }
        canvas.resolve();
        // Trục tọa độ ở góc dưới trái, vẽ đè lên phân tử từ xa tới gần
        let unit = scale as f32;
        let origin = (60.0 * unit, h - 60.0 * unit);
        let mut triad: Vec<(f32, f32, f32, &str, u32)> = [("X", 0xd62728), ("Y", 0x2ca02c), ("Z", 0x1f4fd6)]
            .into_iter().enumerate()
            .map(|(n, (name, color))| (self.rot[0][n], -self.rot[1][n], self.rot[2][n], name, color))
            .collect();
        triad.sort_by(|a, b| a.2.total_cmp(&b.2));
        if self.axes {
            for &(dx, dy, _, _, color) in &triad {
                let tip = (origin.0 + dx * 40.0 * unit, origin.1 + dy * 40.0 * unit);
                canvas.line_2d(origin, tip, 3.0 * unit, color);
                for side in [-1.0, 1.0] {
                    let back = (tip.0 - (dx * 9.0 + side * dy * 5.0) * unit, tip.1 - (dy * 9.0 - side * dx * 5.0) * unit);
                    canvas.line_2d(tip, back, 2.5 * unit, color);
                }
            }
        }
        if !for_export {
            // Biểu tượng 3 gạch ngang ở góc trên trái để ẩn/hiện toàn bộ tùy chọn (phím M)
            let (tx, ty, tw, th) = self.menu_toggle_rect();
            canvas.rect(tx, ty, tw, th, 0xf1f5f9, 0xcbd5e1, 0.88);
            let bar_color = if self.show_menu { 0x1e293b } else { 0x475569 };
            for k in 0..3 {
                let by = ty + (3 + k * 4) * scale;
                for dy in 0..(2 * scale) {
                    for dx in (4 * scale)..(tw - 4 * scale) {
                        canvas.set(tx + dx, by + dy, bar_color);
                    }
                }
            }
            if self.show_menu {
                let top = self.menu_top();
                for (row, (help, active)) in self.menu_items().iter().enumerate() {
                    let color = match active {
                        Some(true) => 0x1e293b,
                        Some(false) => 0x86909c,
                        None => 0x475569,
                    };
                    canvas.text(8, top + row as i32 * 12 * scale, help, color, scale);
                }
            }
        }
        if self.axes {
            for &(dx, dy, _, name, color) in &triad {
                let (x, y) = (origin.0 + dx * 51.0 * unit, origin.1 + dy * 51.0 * unit);
                canvas.text(x as i32 - 4 * scale, y as i32 - 4 * scale, name, color, scale);
            }
        }
        if !for_export && self.show_info {
            let (bx, by, box_w, box_h, lines) = self.info_box();
            let pad_x = 14 * scale;
            let pad_y = 12 * scale;
            let line_h = 14 * scale;
            canvas.rect(bx, by, box_w, box_h, 0xf8fafc, 0x94a3b8, 0.94);
            for (idx, line) in lines.iter().enumerate() {
                let color = if idx == 0 { 0x0f172a } else if idx == lines.len() - 1 { 0x64748b } else { 0x334155 };
                canvas.text(bx + pad_x, by + pad_y + idx as i32 * line_h, line, color, scale);
            }
        }
        if !for_export {
            if let Some(input) = &self.export_prompt {
                let lay = self.export_box();
                let (bx, by, box_w, box_h) = lay.box_r;
                let dpi = self.parsed_prompt_dpi();
                let (pw, ph, _) = self.export_dims(dpi);
                canvas.rect(bx, by, box_w, box_h, 0xf8fafc, 0x94a3b8, 0.96);
                canvas.text(bx + 14 * scale, by + 12 * scale, "Export Publication PNG", 0x0f172a, scale);
                canvas.text(bx + 14 * scale, by + 34 * scale, "Resolution (DPI):", 0x334155, scale);
                // Ô nhập giá trị DPI (hỗ trợ bôi đen, mũi tên trái/phải, Delete)
                input.paint(canvas, lay.field_r, scale);
                let size_text = format!("Output: {pw} x {ph} px ({dpi} DPI)");
                canvas.text(bx + 14 * scale, by + 56 * scale, &size_text, 0x64748b, scale);
                // Nút Export và Cancel
                canvas.rect(lay.ok_r.0, lay.ok_r.1, lay.ok_r.2, lay.ok_r.3, 0x2563eb, 0x1d4ed8, 1.0);
                canvas.text(lay.ok_r.0 + 20 * scale, lay.ok_r.1 + 8 * scale, "Export", 0xffffff, scale);
                canvas.rect(lay.cancel_r.0, lay.cancel_r.1, lay.cancel_r.2, lay.cancel_r.3, 0xe2e8f0, 0x94a3b8, 1.0);
                canvas.text(lay.cancel_r.0 + 20 * scale, lay.cancel_r.1 + 8 * scale, "Cancel", 0x334155, scale);
            }
            if let Some(prompt) = &self.traj_prompt {
                let lay = self.traj_box();
                let (bx, by, box_w, box_h) = lay.box_r;
                let (start, stop, interval, count) = self.parsed_traj_range();
                canvas.rect(bx, by, box_w, box_h, 0xf8fafc, 0x94a3b8, 0.96);
                let heading = match prompt.program {
                    Program::Dcd => "Load DCD Trajectory",
                    Program::Xyz => "Load XYZ Trajectory",
                    Program::Pdb => "Load PDB Trajectory",
                    _ => "Load Trajectory",
                };
                canvas.text(bx + 14 * scale, by + 12 * scale, heading, 0x0f172a, scale);
                let fname = prompt.path.file_name().and_then(|s| s.to_str()).unwrap_or("trajectory");
                let subtitle = format!("{fname} ({} atoms, {} frames)", prompt.natom, prompt.total_frames);
                let sub_trim: String = subtitle.chars().take(46).collect();
                canvas.text(bx + 14 * scale, by + 30 * scale, &sub_trim, 0x64748b, scale);

                let labels = ["Start frame:", "Stop frame:", "Interval (step):"];
                for (i, label) in labels.iter().enumerate() {
                    let fr = lay.field_r[i];
                    canvas.text(bx + 14 * scale, fr.1 + (fr.3 - 8 * scale) / 2, label, 0x334155, scale);
                    if i == prompt.focused {
                        prompt.fields[i].paint(canvas, fr, scale);
                    } else {
                        canvas.rect(fr.0, fr.1, fr.2, fr.3, 0xffffff, 0x94a3b8, 1.0);
                        canvas.text(fr.0 + 6 * scale, fr.1 + (fr.3 - 8 * scale) / 2, &prompt.fields[i].text, 0x0f172a, scale);
                    }
                }
                let preview = if interval == 1 {
                    format!("Will load: {count} frames ({start}..={stop}, all)")
                } else {
                    format!("Will load: {count} frames ({start}..={stop}, step {interval})")
                };
                canvas.text(bx + 14 * scale, by + 132 * scale, &preview, 0x2563eb, scale);

                canvas.rect(lay.ok_r.0, lay.ok_r.1, lay.ok_r.2, lay.ok_r.3, 0x2563eb, 0x1d4ed8, 1.0);
                canvas.text(lay.ok_r.0 + 28 * scale, lay.ok_r.1 + 8 * scale, "Load", 0xffffff, scale);
                canvas.rect(lay.cancel_r.0, lay.cancel_r.1, lay.cancel_r.2, lay.cancel_r.3, 0xe2e8f0, 0x94a3b8, 1.0);
                canvas.text(lay.cancel_r.0 + 20 * scale, lay.cancel_r.1 + 8 * scale, "Cancel", 0x334155, scale);
            }
            if let Some(lines) = &self.error_prompt {
                let (bx, by, box_w, box_h, ok_r) = self.error_box(lines);
                canvas.rect(bx, by, box_w, box_h, 0xf8fafc, 0xdc2626, 1.0);
                canvas.text(bx + 14 * scale, by + 12 * scale, "Cannot Load DCD Trajectory", 0xb91c1c, scale);
                for (i, line) in lines.iter().enumerate() {
                    canvas.text(bx + 14 * scale, by + 34 * scale + i as i32 * 14 * scale, line, 0x1e293b, scale);
                }
                canvas.rect(ok_r.0, ok_r.1, ok_r.2, ok_r.3, 0x2563eb, 0x1d4ed8, 1.0);
                canvas.text(ok_r.0 + 36 * scale, ok_r.1 + 8 * scale, "OK", 0xffffff, scale);
            }
        }
    }

    fn hit_atom(&self) -> Option<(usize, f32)> {
        if self.view.len() != self.atoms.len() { return None; }
        (0..self.view.len())
            .filter_map(|i| {
                let v = self.view[i];
                if !self.visible(i) { return None; }
                let d = (v.0 - self.mouse.0).hypot(v.1 - self.mouse.1);
                if d < v.3.max(6.0) {
                    let z = v.2 + (v.3 * v.3 - d * d).max(0.0).sqrt();
                    Some((i, z))
                } else {
                    None
                }
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    fn hit_bond(&self) -> Option<(usize, f32)> {
        if self.style == Style::Sphere || self.view.len() != self.atoms.len() { return None; }
        let (mx, my) = self.mouse;
        let k = self.last_k;
        self.bonds.iter().enumerate()
            .filter_map(|(n, bond)| {
                if !self.visible(bond.a) || !self.visible(bond.b) { return None; }
                let (va, vb) = (self.view[bond.a], self.view[bond.b]);
                let (dx, dy) = (vb.0 - va.0, vb.1 - va.1);
                let len2 = dx * dx + dy * dy;
                if len2 < 1e-4 { return None; }
                let t = (((mx - va.0) * dx + (my - va.1) * dy) / len2).clamp(0.0, 1.0);
                let dist = (mx - (va.0 + dx * t)).hypot(my - (va.1 + dy * t));
                let tol = if bond.dative {
                    (k * 0.08).max(6.0)
                } else if bond.aromatic && !self.kekule {
                    (k * 0.22).max(8.0)
                } else {
                    match bond.order {
                        2 => (k * 0.16).max(7.0),
                        3 => (k * 0.22).max(8.0),
                        _ => (k * 0.08).max(6.0),
                    }
                };
                if dist <= tol {
                    let z = va.2 + (vb.2 - va.2) * t;
                    Some((n, z))
                } else {
                    None
                }
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    fn error_box(&self, lines: &[String]) -> (i32, i32, i32, i32, (i32, i32, i32, i32)) {
        let scale = self.scale();
        let max_chars = lines.iter().map(|s| s.chars().count()).max().unwrap_or(26).max(26) as i32;
        let box_w = max_chars * 8 * scale + 28 * scale;
        let box_h = 84 * scale + lines.len() as i32 * 14 * scale;
        let bx = (self.last_size.0 - box_w) / 2;
        let by = (self.last_size.1 - box_h) / 2;
        let btn_w = 88 * scale;
        let btn_h = 24 * scale;
        let ok_r = (bx + (box_w - btn_w) / 2, by + box_h - btn_h - 12 * scale, btn_w, btn_h);
        (bx, by, box_w, box_h, ok_r)
    }

    fn click(&mut self) {
        if self.error_prompt.is_some() {
            self.last_bond_click = None;
            self.error_prompt = None;
            return;
        }
        if self.traj_prompt.is_some() {
            self.last_bond_click = None;
            let lay = self.traj_box();
            let in_rect = |r: (i32, i32, i32, i32)| {
                let (mx, my) = self.mouse;
                mx >= r.0 as f32 && mx < (r.0 + r.2) as f32 && my >= r.1 as f32 && my < (r.1 + r.3) as f32
            };
            if in_rect(lay.ok_r) {
                self.confirm_traj_prompt();
            } else if in_rect(lay.cancel_r) || !in_rect(lay.box_r) {
                self.traj_prompt = None;
            }
            return;
        }
        if self.export_prompt.is_some() {
            self.last_bond_click = None;
            let lay = self.export_box();
            let in_rect = |r: (i32, i32, i32, i32)| {
                let (mx, my) = self.mouse;
                mx >= r.0 as f32 && mx < (r.0 + r.2) as f32 && my >= r.1 as f32 && my < (r.1 + r.3) as f32
            };
            if in_rect(lay.ok_r) {
                self.confirm_export_prompt();
            } else if in_rect(lay.cancel_r) || !in_rect(lay.box_r) {
                self.export_prompt = None;
            }
            return;
        }
        if self.show_info {
            self.last_bond_click = None;
            if !self.in_info_box() {
                self.show_info = false;
            }
            return;
        }
        if self.click_menu() {
            self.last_bond_click = None;
            return;
        }
        let atom = self.hit_atom();
        let bond = self.hit_bond();
        match (atom, bond) {
            (Some((i, za)), Some((_, zb))) if za >= zb => {
                self.last_bond_click = None;
                if self.pick.len() == 4 { self.pick.clear(); }
                if !self.pick.contains(&i) { self.pick.push(i); }
            }
            (Some((i, _)), None) => {
                self.last_bond_click = None;
                if self.pick.len() == 4 { self.pick.clear(); }
                if !self.pick.contains(&i) { self.pick.push(i); }
            }
            (_, Some((n, _))) => {
                let now = Instant::now();
                let is_double = self.last_bond_click
                    .is_some_and(|(prev, t)| prev == n && now.duration_since(t) <= Duration::from_millis(400));
                let bond = &mut self.bonds[n];
                if is_double {
                    // Nhấp đúp chuột trái: chuyển sang liên kết cho-nhận / trạng thái chuyển tiếp (nét đứt)
                    bond.dative = true;
                    bond.aromatic = false;
                    bond.order = 1;
                    self.last_bond_click = None;
                } else {
                    // Nhấp chuột trái: tăng bậc liên kết 1 -> 2 -> 3 -> 1 (từ dative quay về liên kết đơn)
                    if bond.dative {
                        bond.dative = false;
                        bond.order = 1;
                    } else {
                        bond.aromatic = false;
                        bond.order = (bond.order % 3) + 1;
                    }
                    self.last_bond_click = Some((n, now));
                }
            }
            (None, None) => {
                self.last_bond_click = None;
                self.pick.clear();
            }
        }
    }

    fn right_click(&mut self) {
        if self.error_prompt.is_some() {
            self.error_prompt = None;
            return;
        }
        if self.traj_prompt.is_some() {
            let box_r = self.traj_box().box_r;
            let (mx, my) = self.mouse;
            let inside = mx >= box_r.0 as f32 && mx < (box_r.0 + box_r.2) as f32
                && my >= box_r.1 as f32 && my < (box_r.1 + box_r.3) as f32;
            if !inside {
                self.traj_prompt = None;
            }
            return;
        }
        if self.export_prompt.is_some() {
            let box_r = self.export_box().box_r;
            let (mx, my) = self.mouse;
            let inside = mx >= box_r.0 as f32 && mx < (box_r.0 + box_r.2) as f32
                && my >= box_r.1 as f32 && my < (box_r.1 + box_r.3) as f32;
            if !inside {
                self.export_prompt = None;
            }
            return;
        }
        if self.show_info {
            if !self.in_info_box() {
                self.show_info = false;
            }
            return;
        }
        let Some((n, zb)) = self.hit_bond() else { return };
        if let Some((_, za)) = self.hit_atom() {
            if za >= zb { return; }
        }
        // Nhấp chuột phải vào liên kết để xóa liên kết đó
        self.bonds.remove(n);
        self.last_bond_click = None;
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_some() { return; }
        let attrs = Window::default_attributes().with_title("CMD Viewer").with_inner_size(LogicalSize::new(900, 700))
            // Icon trên thanh tiêu đề và thanh tác vụ (ảnh RGBA 64×64)
            .with_window_icon(Icon::from_rgba(include_bytes!("../assets/icon.rgba").to_vec(), 64, 64).ok());
        let window = Rc::new(el.create_window(attrs).expect("failed to create window"));
        let context = softbuffer::Context::new(window.clone()).expect("failed to create graphics context");
        self.surface = Some(softbuffer::Surface::new(&context, window.clone()).expect("failed to create drawing surface"));
        window.request_redraw();
        self.window = Some(window);
    }

    fn window_event(&mut self, el: &ActiveEventLoop, wid: WindowId, event: WindowEvent) {
        if self.plot_window.as_ref().is_some_and(|w| w.id() == wid) {
            match event {
                WindowEvent::CloseRequested => {
                    self.want_plot_window = false;
                    self.playing = false;
                }
                WindowEvent::RedrawRequested => return self.draw_plot(),
                WindowEvent::Resized(_) => {
                    if let Some(w) = &self.plot_window { w.request_redraw(); }
                    return;
                }
                WindowEvent::CursorMoved { position, .. } => {
                    self.plot_mouse = (position.x as f32, position.y as f32);
                    let scale = self.plot_scale();
                    if self.plot_dragging {
                        if let Some(i) = self.nearest_plot_point(18.0 * scale as f32, true) {
                            if i != self.current_step {
                                self.select_step(i);
                                self.request_redraw_all();
                            }
                        }
                        return;
                    }
                    let hover = self.nearest_plot_point(16.0 * scale as f32, false);
                    if hover != self.plot_hover {
                        self.plot_hover = hover;
                        if let Some(w) = &self.plot_window { w.request_redraw(); }
                    }
                    return;
                }
                WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
                    let scale = self.plot_scale();
                    let plot_r = self.plot_layout(self.plot_size.0, self.plot_size.1, scale).plot_r;
                    let (mx, my) = self.plot_mouse;
                    if mx >= plot_r.0 as f32 && mx < (plot_r.0 + plot_r.2) as f32
                        && my >= plot_r.1 as f32 && my < (plot_r.1 + plot_r.3) as f32
                    {
                        self.plot_dragging = true;
                        self.playing = false;
                        if let Some(i) = self.nearest_plot_point(18.0 * scale as f32, true) {
                            self.select_step(i);
                        }
                    } else {
                        return;
                    }
                }
                WindowEvent::MouseInput { state: ElementState::Released, button: MouseButton::Left, .. } => {
                    if self.plot_dragging {
                        self.plot_dragging = false;
                        return;
                    }
                    if !self.click_plot() { return; }
                }
                WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.error_prompt.is_some() {
                    if matches!(
                        event.logical_key.as_ref(),
                        Key::Named(NamedKey::Enter | NamedKey::Escape | NamedKey::Space)
                    ) {
                        self.error_prompt = None;
                        self.request_redraw_all();
                    }
                    return;
                }
                    match event.logical_key.as_ref() {
                        Key::Named(NamedKey::ArrowLeft) => { self.playing = false; self.step_by(-1); }
                        Key::Named(NamedKey::ArrowRight) => { self.playing = false; self.step_by(1); }
                        Key::Character("[") => { self.change_stride(-1); }
                        Key::Character("]") => { self.change_stride(1); }
                        Key::Named(NamedKey::Home) => { self.playing = false; self.select_step(0); }
                        Key::Named(NamedKey::End) => {
                            if let Some(t) = &self.trajectory {
                                let last = t.len().saturating_sub(1);
                                self.playing = false;
                                self.select_step(last);
                            }
                        }
                        Key::Named(NamedKey::Space) => {
                            self.playing = !self.playing;
                            self.next_frame = self.playing.then(|| Instant::now() + Duration::from_millis(140));
                        }
                        Key::Character("u" | "U") => {
                            self.energy_unit = self.energy_unit.next();
                            let idx = self.current_step;
                            self.select_step(idx);
                        }
                        Key::Character("c" | "C") => self.export_trajectory_csv(),
                        Key::Character("t" | "T") | Key::Named(NamedKey::Escape) => {
                            self.want_plot_window = false;
                            self.playing = false;
                        }
                        _ => return,
                    }
                }
                _ => return,
            }
            self.sync_subwindows(el);
            self.request_redraw_all();
            return;
        }

        if self.vib_window.as_ref().is_some_and(|w| w.id() == wid) {
            match event {
                WindowEvent::CloseRequested => {
                    self.want_vib_window = false;
                    self.want_ir_window = false;
                    self.stop_vibration_and_restore();
                }
                WindowEvent::RedrawRequested => return self.draw_vib(),
                WindowEvent::Resized(_) => {
                    if let Some(w) = &self.vib_window { w.request_redraw(); }
                    return;
                }
                WindowEvent::ModifiersChanged(m) => {
                    self.mods = m.state();
                    return;
                }
                WindowEvent::CursorMoved { position, .. } => {
                    self.vib_mouse = (position.x as f32, position.y as f32);
                    if self.vib_mouse_move() {
                        if let Some(w) = &self.vib_window { w.request_redraw(); }
                    }
                    return;
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    let steps = match delta {
                        MouseScrollDelta::LineDelta(_, y) => -y.round() as isize,
                        MouseScrollDelta::PixelDelta(p) => -(p.y / 24.0).round() as isize,
                    };
                    if let Some(vib) = &self.vibrations {
                        let visible = self.vib_visible_rows();
                        let max_scroll = vib.modes.len().saturating_sub(visible);
                        self.vib_scroll = (self.vib_scroll as isize + steps).clamp(0, max_scroll as isize) as usize;
                        if let Some(w) = &self.vib_window { w.request_redraw(); }
                    }
                    return;
                }
                WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } => {
                    if self.vib_mouse_down() {
                        if let Some(w) = &self.vib_window { w.request_redraw(); }
                    }
                    return;
                }
                WindowEvent::MouseInput { state: ElementState::Released, button: MouseButton::Left, .. } => {
                    if !self.vib_mouse_up() { return; }
                }
                WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.error_prompt.is_some() {
                    if matches!(
                        event.logical_key.as_ref(),
                        Key::Named(NamedKey::Enter | NamedKey::Escape | NamedKey::Space)
                    ) {
                        self.error_prompt = None;
                        self.request_redraw_all();
                    }
                    return;
                }
                    if self.handle_vib_scale_key(&event.logical_key) {
                        self.request_redraw_all();
                        return;
                    }
                    match event.logical_key.as_ref() {
                        Key::Named(NamedKey::ArrowUp) => {
                            let next = self.vib_mode.map_or(0, |i| i.saturating_sub(1));
                            self.select_vib_mode(next);
                        }
                        Key::Named(NamedKey::ArrowDown) => {
                            if let Some(vib) = &self.vibrations {
                                let last = vib.modes.len().saturating_sub(1);
                                let next = self.vib_mode.map_or(0, |i| (i + 1).min(last));
                                self.select_vib_mode(next);
                            }
                        }
                        Key::Named(NamedKey::Space) => self.toggle_vib_play(),
                        Key::Character("c" | "C") => self.export_vibrations_csv(),
                        Key::Character("v" | "V") | Key::Named(NamedKey::Escape) => {
                            self.want_vib_window = false;
                            self.want_ir_window = false;
                            self.stop_vibration_and_restore();
                        }
                        _ => return,
                    }
                }
                _ => return,
            }
            self.sync_subwindows(el);
            self.request_redraw_all();
            return;
        }

        if self.ir_window.as_ref().is_some_and(|w| w.id() == wid) {
            match event {
                WindowEvent::CloseRequested => {
                    self.want_ir_window = false;
                }
                WindowEvent::RedrawRequested => return self.draw_ir(),
                WindowEvent::Resized(_) => {
                    if let Some(w) = &self.ir_window { w.request_redraw(); }
                    return;
                }
                WindowEvent::CursorMoved { position, .. } => {
                    self.ir_mouse = (position.x as f32, position.y as f32);
                    return;
                }
                WindowEvent::MouseInput { state: ElementState::Released, button: MouseButton::Left, .. } => {
                    if !self.click_ir() { return; }
                }
                WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.error_prompt.is_some() {
                    if matches!(
                        event.logical_key.as_ref(),
                        Key::Named(NamedKey::Enter | NamedKey::Escape | NamedKey::Space)
                    ) {
                        self.error_prompt = None;
                        self.request_redraw_all();
                    }
                    return;
                }
                    match event.logical_key.as_ref() {
                        Key::Character("g" | "G") => self.ir_show_grid = !self.ir_show_grid,
                        Key::Character("s" | "S") => self.ir_show_sticks = !self.ir_show_sticks,
                        Key::Character("c" | "C") => self.export_vibrations_csv(),
                        Key::Character("p" | "P") => self.export_ir_png(),
                        Key::Named(NamedKey::Escape) => self.want_ir_window = false,
                        _ => return,
                    }
                }
                _ => return,
            }
            self.sync_subwindows(el);
            self.request_redraw_all();
            return;
        }

        match event {
            WindowEvent::CloseRequested => {
                self.plot_surface = None;
                self.plot_window = None;
                self.vib_surface = None;
                self.vib_window = None;
                self.ir_surface = None;
                self.ir_window = None;
                return el.exit();
            }
            WindowEvent::RedrawRequested => return self.draw(),
            WindowEvent::Resized(_) => {}
            WindowEvent::DroppedFile(path) => self.open(&path),
            WindowEvent::ModifiersChanged(m) => self.mods = m.state(),
            WindowEvent::CursorMoved { position, .. } => {
                let (x, y) = (position.x as f32, position.y as f32);
                let (dx, dy) = (x - self.mouse.0, y - self.mouse.1);
                self.mouse = (x, y);
                if self.traj_mouse_move() || self.export_mouse_move() {
                    if let Some(w) = &self.window { w.request_redraw(); }
                    return;
                }
                let Some(button) = self.drag else { return };
                self.moved += dx.abs() + dy.abs();
                if button == MouseButton::Right || self.mods.shift_key() {
                    self.pan.0 += dx;
                    self.pan.1 += dy;
                } else {
                    self.rotate(dy * 0.01, dx * 0.01);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if state == ElementState::Pressed {
                    if button == MouseButton::Left && (self.traj_mouse_down() || self.export_mouse_down()) {
                        if let Some(w) = &self.window { w.request_redraw(); }
                        return;
                    }
                    if self.traj_prompt.is_none() && self.export_prompt.is_none() {
                        self.drag = Some(button);
                    }
                    self.moved = 0.0;
                } else {
                    if button == MouseButton::Left && (self.traj_mouse_up() || self.export_mouse_up()) {
                        if let Some(w) = &self.window { w.request_redraw(); }
                        return;
                    }
                    self.drag = None;
                    if self.moved < 5.0 {
                        if button == MouseButton::Left { self.click(); }
                        else if button == MouseButton::Right { self.right_click(); }
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 50.0,
                };
                // Giới hạn mức thu phóng
                self.zoom = (self.zoom * (steps * 0.1).exp()).clamp(0.2, MAX_ZOOM);
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.error_prompt.is_some() {
                    if matches!(
                        event.logical_key.as_ref(),
                        Key::Named(NamedKey::Enter | NamedKey::Escape | NamedKey::Space)
                    ) {
                        self.error_prompt = None;
                        self.request_redraw_all();
                    }
                    return;
                }
                if self.handle_traj_prompt_key(&event.logical_key) {
                    self.sync_subwindows(el);
                    self.request_redraw_all();
                    return;
                }
                if self.handle_export_prompt_key(&event.logical_key) {
                    if let Some(w) = &self.window { w.request_redraw(); }
                    return;
                }
                match event.logical_key.as_ref() {
                    Key::Character("h" | "H") => self.show_h = !self.show_h,
                    Key::Character("m" | "M") => self.show_menu = !self.show_menu,
                    Key::Character("l" | "L") => self.symbols = !self.symbols,
                    Key::Character("n" | "N") => self.numbers = !self.numbers,
                    Key::Character("\u{0013}") => self.save_coordinates(),
                    Key::Character("s" | "S") if self.mods.control_key() => self.save_coordinates(),
                    Key::Character("s" | "S") => self.cycle_style(),
                    Key::Character("e" | "E") => self.save_coordinates(),
                    Key::Character("\u{0010}") => self.open_export_prompt(),
                    Key::Character("p" | "P") => self.open_export_prompt(),
                    Key::Character("t" | "T") => self.toggle_energy_plot(),
                    Key::Character("v" | "V") => self.toggle_vibrations(),
                    Key::Character("r" | "R") => self.reset(),
                    Key::Character("a" | "A") => self.axes = !self.axes,
                    Key::Character("u" | "U") => self.show_cell = !self.show_cell,
                    Key::Character("k" | "K") => self.kekule = !self.kekule,
                    Key::Character("\u{0002}") => self.add_bond(),
                    Key::Character("b" | "B") if self.mods.control_key() => self.add_bond(),
                    Key::Character("b" | "B") => self.cycle_method(),
                    Key::Character("i" | "I") => self.show_info = !self.show_info,
                    Key::Character("[") if self.trajectory.is_some() => self.change_stride(-1),
                    Key::Character("]") if self.trajectory.is_some() => self.change_stride(1),
                    Key::Named(NamedKey::ArrowLeft) if self.trajectory.is_some() => { self.playing = false; self.step_by(-1); }
                    Key::Named(NamedKey::ArrowRight) if self.trajectory.is_some() => { self.playing = false; self.step_by(1); }
                    Key::Named(NamedKey::Home) if self.trajectory.is_some() => { self.playing = false; self.select_step(0); }
                    Key::Named(NamedKey::End) if self.trajectory.is_some() => {
                        if let Some(t) = &self.trajectory {
                            let last = t.len().saturating_sub(1);
                            self.playing = false;
                            self.select_step(last);
                        }
                    }
                    Key::Named(NamedKey::Space) if self.vib_mode.is_some() => self.toggle_vib_play(),
                    Key::Named(NamedKey::Space) if self.trajectory.is_some() => {
                        self.playing = !self.playing;
                        self.next_frame = self.playing.then(|| Instant::now() + Duration::from_millis(140));
                    }
                    Key::Named(NamedKey::Escape) => { self.show_info = false; self.pick.clear(); }
                    _ => return,
                }
            }
            _ => return,
        }
        self.sync_subwindows(el);
        self.request_redraw_all();
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if self.vib_playing && self.vib_mode.is_some() && self.vibrations.is_some() {
            let now = Instant::now();
            let dt = self.vib_last_tick.map_or(0.0, |t| now.duration_since(t).as_secs_f32()).min(0.1);
            if dt >= 0.030 || self.vib_last_tick.is_none() {
                self.vib_last_tick = Some(now);
                self.vib_phase = (self.vib_phase + dt * std::f32::consts::TAU) % std::f32::consts::TAU;
                self.apply_vib_frame();
                if let Some(w) = &self.window { w.request_redraw(); }
            }
            el.set_control_flow(ControlFlow::WaitUntil(now + Duration::from_millis(33)));
            return;
        }
        if self.playing {
            if let Some(traj) = &self.trajectory {
                let n = traj.len();
                if n >= 2 {
                    let now = Instant::now();
                    let due = self.next_frame.unwrap_or(now);
                    if now >= due {
                        let next = (self.current_step + self.stride()) % n;
                        self.select_step(next);
                        let target = now + Duration::from_millis(140);
                        self.next_frame = Some(target);
                        self.request_redraw_all();
                        el.set_control_flow(ControlFlow::WaitUntil(target));
                    } else {
                        el.set_control_flow(ControlFlow::WaitUntil(due));
                    }
                    return;
                }
            }
            self.playing = false;
        }
        el.set_control_flow(ControlFlow::Wait);
    }
}

/// Ghi lỗi ra file log; trên Windows còn hiện hộp thoại vì không có cửa sổ dòng lệnh
fn report(error: &str) {
    let log = std::env::temp_dir().join("cmdview-error.log");
    let _ = std::fs::write(&log, error);
    eprintln!("{error}");
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn MessageBoxW(window: *mut core::ffi::c_void, text: *const u16, title: *const u16, kind: u32) -> i32;
        }
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let text = wide(&format!("{error}\n\nSaved to: {}", log.display()));
        let title = wide("CMDView Error");
        // 0x10: biểu tượng lỗi
        unsafe { MessageBoxW(std::ptr::null_mut(), text.as_ptr(), title.as_ptr(), 0x10) };
    }
}

fn main() {
    std::panic::set_hook(Box::new(|info| report(&info.to_string())));
    let mut app = App::new();
    if let Some(path) = std::env::args_os().nth(1) { app.open(Path::new(&path)); }
    if let Err(e) = EventLoop::new().and_then(|el| el.run_app(&mut app)) {
        report(&e.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(app: &mut App, w: i32, h: i32) -> Vec<u32> {
        let mut px = vec![0xffffffu32; (w * h) as usize];
        let mut buf = Buffers::default();
        buf.reset(px.len());
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
        app.paint(&mut canvas);
        px
    }

    fn load_xyz(text: &str) -> App {
        let mut app = App::new();
        let formats::Structure { mut atoms, bonds: file_bonds, cell } = formats::parse("xyz", text).unwrap();
        let n = atoms.len() as f32;
        let center = atoms.iter().fold([0.0; 3], |c, a| [c[0] + a.p[0] / n, c[1] + a.p[1] / n, c[2] + a.p[2] / n]);
        for a in &mut atoms { a.p = sub(a.p, center); }
        app.origin = center;
        app.cell = cell;
        app.size = atoms.iter().map(|a| len(a.p)).fold(1.0, f32::max) + 1.0;
        for i in 0..atoms.len() {
            for j in i + 1..atoms.len() {
                let (a, b) = (&atoms[i], &atoms[j]);
                if a.s == "H" && b.s == "H" { continue; }
                let max = element(&a.s).1 + element(&b.s).1 + 0.4;
                let d = len(sub(a.p, b.p));
                if d > 0.4 && d < max { app.pairs.push((i, j)); }
            }
        }
        app.atoms = atoms;
        app.file_bonds = file_bonds;
        app.method = Method::Valence;
        app.perceive();
        app.axes = false;
        app
    }

    #[test]
    fn bond_starts_at_sphere_surface_not_center_across_rotations() {
        // Hai nguyên tử O (đỏ) và N (xanh dương) nối đơn, xoay nhiều góc 3D
        let mut app = load_xyz("2\n\nO -0.7 0.0 0.0\nN 0.7 0.0 0.0\n");
        let (w, h) = (400, 400);
        for deg in [0.0f32, 20.0, 45.0, 65.0, -35.0, -70.0] {
            app.reset();
            app.axes = false;
            app.rotate(0.25, deg.to_radians());
            let mut px = vec![0xffffffu32; (w * h) as usize];
            let mut buf = Buffers::default();
            buf.reset(px.len());
            let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
            app.paint(&mut canvas);

            // Tại tâm hình chiếu của từng quả cầu, độ sâu phải thuộc mặt cầu (không bị que đè lên)
            for &(vx, vy, vz, vr) in &app.view {
                let (ix, iy) = (vx as i32, vy as i32);
                let z_center = buf.z[(iy * w + ix) as usize];
                let expected_sphere_z = vz + vr;
                // Nếu liên kết hướng gần thẳng về phía mắt, một phần ống có thể trồi ra ở tâm;
                // ở các góc <= 70° tâm hình chiếu phải luôn là mặt cầu (hoặc che bởi quả cầu phía trước).
                assert!(
                    z_center >= expected_sphere_z - 1.0,
                    "deg={deg}: center depth {z_center} < sphere front {expected_sphere_z}"
                );
            }
        }
    }

    #[test]
    fn sphere_occludes_interior_of_tilted_cylinder() {
        // Thử trực tiếp 1 quả cầu tại (200, 200, 0) bán kính 40 và 1 trụ đi từ tâm ra phía trước góc 45°
        let (w, h) = (400, 400);
        let mut px = vec![0xffffffu32; (w * h) as usize];
        let mut buf = Buffers::default();
        buf.reset(px.len());
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };

        let r = 40.0f32;
        let half = 10.0f32;
        canvas.ball(200.0, 200.0, 0.0, r, 0xff0000, false, true, 1.0);
        canvas.cylinder([200.0, 200.0, 0.0], [300.0, 200.0, 100.0], half * 2.0, 0x0000ff, 0x0000ff);
        canvas.resolve();

        // Điểm giao chính xác dọc trục y=200: x + sqrt(2)*half = sqrt(r^2 - x^2)
        // Với r=40, half=10: x ≈ 20.11
        let is_red_dominant = |c: u32| (c >> 16 & 255) > (c & 255) + 40;
        let is_blue_dominant = |c: u32| (c & 255) > (c >> 16 & 255) + 40;

        // Tâm quả cầu và phần bên trong quả cầu (dx = 0..16) phải là màu đỏ của quả cầu
        for dx in 0..=16 {
            let c = px[(200 * w + 200 + dx) as usize];
            assert!(is_red_dominant(c), "dx={dx}: expected red sphere, got #{c:06x}");
        }
        // Phần nhô ra ngoài mặt cầu (dx = 24..70) phải là màu xanh của que liên kết
        for dx in 24..=70 {
            let c = px[(200 * w + 200 + dx) as usize];
            assert!(is_blue_dominant(c), "dx={dx}: expected blue cylinder, got #{c:06x}");
        }
    }

    #[test]
    fn cylinder_aligned_with_z_axis_hidden_behind_front_sphere() {
        let (w, h) = (200, 200);
        let mut px = vec![0xffffffu32; (w * h) as usize];
        let mut buf = Buffers::default();
        buf.reset(px.len());
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };

        canvas.ball(100.0, 100.0, 0.0, 30.0, 0x00ff00, false, true, 1.0);
        canvas.ball(100.0, 100.0, 80.0, 30.0, 0xff0000, false, true, 1.0);
        canvas.cylinder([100.0, 100.0, 0.0], [100.0, 100.0, 80.0], 16.0, 0x0000ff, 0x0000ff);
        canvas.resolve();

        // Quả cầu đỏ phía trước che hoàn toàn liên kết xanh dọc trục Z
        let c = px[(100 * w + 100) as usize];
        assert!((c >> 16 & 255) > 150 && (c & 255) < 50, "expected red front sphere, got #{c:06x}");
    }

    #[test]
    fn multi_bonds_and_space_fill_render_cleanly() {
        for path in ["tests/C2H2.xyz", "tests/C2H4.xyz"] {
            let text = std::fs::read_to_string(path).unwrap();
            let mut app = load_xyz(&text);
            app.axes = true;
            for &(ax, ay) in &[(0.0f32, 0.0f32), (0.5, 0.8), (0.2, 1.35)] {
                app.reset();
                app.rotate(ax, ay);
                let px = render(&mut app, 300, 240);
                assert!(px.iter().any(|&c| c != 0xffffff));
            }
            for style in [Style::Sphere, Style::Stick] {
                app.style = style;
                let px = render(&mut app, 300, 240);
                assert!(px.iter().any(|&c| c != 0xffffff));
            }
        }
    }

    #[test]
    fn labels_and_numbers_are_centered_on_atoms() {
        let mut app = load_xyz("1\n\nC 0.0 0.0 0.0\n");
        let (w, h) = (200, 200);
        for (symbols, numbers) in [(true, false), (false, true), (true, true)] {
            app.symbols = symbols;
            app.numbers = numbers;
            let px = render(&mut app, w, h);
            let (cx, cy) = (app.view[0].0, app.view[0].1);
            // Tìm hộp bao các điểm ảnh chữ (màu #101418 trên nguyên tử C sáng) trong vùng quả cầu
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (w, 0, h, 0);
            for y in 60..140 {
                for x in 60..140 {
                    if px[(y * w + x) as usize] == 0x101418 {
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
            assert!(min_x <= max_x && min_y <= max_y, "label pixels not found");
            let mid_x = (min_x + max_x) as f32 * 0.5;
            let mid_y = (min_y + max_y) as f32 * 0.5;
            assert!((mid_x - cx).abs() <= 2.0, "symbols={symbols} numbers={numbers}: mid_x={mid_x}, cx={cx}");
            assert!((mid_y - cy).abs() <= 2.0, "symbols={symbols} numbers={numbers}: mid_y={mid_y}, cy={cy}");
        }
    }

    #[test]
    fn label_hidden_behind_front_atom_and_front_bond() {
        // Trường hợp 1: Nguyên tử C (nhãn tối #101418) nằm ngay phía sau nguyên tử O (đỏ, nhãn trắng #ffffff)
        let mut app = load_xyz("2\n\nC 0.0 0.0 -2.0\nO 0.0 0.0 2.0\n");
        app.symbols = true;
        app.numbers = true;
        let (w, h) = (200, 200);
        let px = render(&mut app, w, h);
        // Nhãn tối (#101418) của C phía sau không được phép xuất hiện đè lên O phía trước
        let mut dark_label_pixels = 0;
        let mut white_label_pixels = 0;
        for y in 70..130 {
            for x in 70..130 {
                let c = px[(y * w + x) as usize];
                if c == 0x101418 { dark_label_pixels += 1; }
                if c == 0xffffff { white_label_pixels += 1; }
            }
        }
        assert_eq!(dark_label_pixels, 0, "back atom's label leaked through front atom");
        assert!(white_label_pixels > 10, "front atom's label should be visible");

        // Trường hợp 2: Một liên kết nằm phía trước che ngang tâm nguyên tử C phía sau
        let mut app = load_xyz("3\n\nC 0.0 0.0 -2.0\nN -0.7 0.0 2.0\nN 0.7 0.0 2.0\n");
        app.symbols = true;
        let px = render(&mut app, w, h);
        // Đường ngang y=100 (giữa liên kết N-N ở z=+2.0) không được bị nhãn đen của C đè lên
        let mut dark_on_bond = 0;
        for x in 90..110 {
            if px[(100 * w + x) as usize] == 0x101418 { dark_on_bond += 1; }
        }
        assert_eq!(dark_on_bond, 0, "back atom's label leaked through front bond");

        // Trường hợp 3: Liên kết mọc ra từ mặt trước của chính nguyên tử C hướng về phía mắt phải che phần nhãn phía sau nó
        let mut app = load_xyz("2\n\nC 0.0 0.0 -1.0\nN 0.0 0.0 0.5\n");
        app.symbols = true;
        app.rotate(0.0, 0.15);
        let px = render(&mut app, w, h);
        // N phía trước che phần lớn hoặc toàn bộ nhãn C phía sau khi nhìn gần dọc trục
        let mut white_n = 0;
        for y in 70..130 {
            for x in 70..130 {
                if px[(y * w + x) as usize] == 0xffffff { white_n += 1; }
            }
        }
        assert!(white_n > 5, "front N label should remain visible");
    }

    #[test]
    fn left_click_on_menu_options_toggles_state() {
        let c2h4 = std::fs::read_to_string("tests/C2H4.xyz").unwrap();
        let mut app = load_xyz(&c2h4);
        app.axes = true;
        app.zoom = 2.0;

        let click_row = |app: &mut App, row: i32| {
            let top = app.menu_top();
            app.mouse = (20.0, (top + row * 12 + 4) as f32);
            app.click();
        };

        // Nhấp biểu tượng 3 gạch ở góc trên trái để ẩn/hiện toàn bộ menu
        assert!(app.show_menu);
        app.mouse = (14.0, 12.0);
        app.click();
        assert!(!app.show_menu);
        // Khi menu đang ẩn, nhấp vào vị trí dòng cũ không kích hoạt tùy chọn
        let prev_h = app.show_h;
        click_row(&mut app, 0);
        assert_eq!(app.show_h, prev_h);
        // Nhấp lại biểu tượng 3 gạch để hiện menu
        app.mouse = (14.0, 12.0);
        app.click();
        assert!(app.show_menu);

        assert!(app.show_h);
        click_row(&mut app, 0);
        assert!(!app.show_h);

        assert!(!app.symbols);
        click_row(&mut app, 1);
        assert!(app.symbols);

        assert!(!app.numbers);
        click_row(&mut app, 2);
        assert!(app.numbers);

        assert_eq!(app.style, Style::BallAndStick);
        click_row(&mut app, 3);
        assert_eq!(app.style, Style::Sphere);
        click_row(&mut app, 3);
        assert_eq!(app.style, Style::Stick);
        click_row(&mut app, 3);
        assert_eq!(app.style, Style::BallAndStick);

        assert!(app.axes);
        click_row(&mut app, 4);
        assert!(!app.axes);

        assert_eq!(app.zoom, 2.0);
        click_row(&mut app, 5); // R: Reset
        assert_eq!(app.zoom, 1.0);

        assert!(app.method == Method::Valence);
        click_row(&mut app, 6); // B: Bond order
        assert!(app.method == Method::Length);

        assert!(!app.kekule);
        click_row(&mut app, 7); // K: Kekule
        assert!(app.kekule);

        assert!(app.show_cell);
        click_row(&mut app, 12); // U: Unit Cell
        assert!(!app.show_cell);

        assert!(!app.show_info);
        click_row(&mut app, 13); // I: Info
        assert!(app.show_info);
        let px = render(&mut app, 500, 300);
        assert!(px.iter().any(|&c| c == 0x94a3b8), "info panel border should be rendered");
        // Nhấp bên trong hộp thông tin: giữ nguyên hộp mở
        app.mouse = (250.0, 150.0);
        app.click();
        assert!(app.show_info);
        // Nhấp bên ngoài hộp thông tin: tự động đóng hộp
        app.mouse = (10.0, 290.0);
        app.click();
        assert!(!app.show_info);
    }

    #[test]
    fn bond_click_cycles_order_sets_dative_and_deletes() {
        // Hai nguyên tử O-N cách nhau 1.4 Å theo trục X, nằm tại z=0
        let mut app = load_xyz("2\n\nO -0.7 0.0 0.0\nN 0.7 0.0 0.0\n");
        app.method = Method::Single;
        app.perceive();
        let _ = render(&mut app, 400, 400);
        assert_eq!(app.bonds.len(), 1);
        assert_eq!(app.bonds[0].order, 1);
        assert!(!app.bonds[0].dative);

        // Đặt con trỏ vào đúng trung điểm liên kết (giữa hai quả cầu)
        let mid_x = (app.view[0].0 + app.view[1].0) * 0.5;
        let mid_y = (app.view[0].1 + app.view[1].1) * 0.5;
        app.mouse = (mid_x, mid_y);

        // Nhấp chuột trái (cách nhau > 400ms): 1 -> 2 -> 3 -> 1
        app.click();
        assert_eq!(app.bonds[0].order, 2);
        assert!(!app.bonds[0].dative);

        app.last_bond_click = None;
        app.click();
        assert_eq!(app.bonds[0].order, 3);
        assert!(!app.bonds[0].dative);

        app.last_bond_click = None;
        app.click();
        assert_eq!(app.bonds[0].order, 1);
        assert!(!app.bonds[0].dative);

        // Nhấp đúp chuột trái (hai lần liên tiếp trong <= 400ms): chuyển thành dative / TS bond
        app.last_bond_click = None;
        app.click();
        app.click();
        assert!(app.bonds[0].dative);
        let px = render(&mut app, 400, 400);
        assert!(px.iter().any(|&c| c != 0xffffff));

        // Nhấp chuột trái 1 lần vào dative bond quay lại liên kết đơn
        app.click();
        assert!(!app.bonds[0].dative);
        assert_eq!(app.bonds[0].order, 1);

        // Nhấp chuột trái vào quả cầu nguyên tử chọn nguyên tử (không đổi bậc liên kết)
        app.mouse = (app.view[0].0, app.view[0].1);
        app.click();
        assert_eq!(app.bonds.len(), 1);
        assert_eq!(app.bonds[0].order, 1);
        assert_eq!(app.pick, vec![0]);

        // Nhấp chuột phải vào giữa liên kết sẽ xóa liên kết đó
        app.mouse = (mid_x, mid_y);
        app.right_click();
        assert!(app.bonds.is_empty());

        // Chọn hai nguyên tử rồi tạo lại liên kết bằng Ctrl+B (add_bond)
        app.pick = vec![0, 1];
        app.add_bond();
        assert_eq!(app.bonds.len(), 1);
        assert_eq!(app.bonds[0].order, 1);
        assert!(app.pick.is_empty());

        // Gọi lại trên cùng cặp nguyên tử không tạo liên kết trùng
        app.pick = vec![1, 0];
        app.add_bond();
        assert_eq!(app.bonds.len(), 1);
    }

    #[test]
    fn dihedral_measurement_for_four_selected_atoms() {
        // Bố trí 4 nguyên tử có góc nhị diện +90°, -90°, 0° và 180°
        let mut app = load_xyz(
            "4\n\nC 0.0 1.0 0.0\nC 0.0 0.0 0.0\nC 0.0 0.0 -1.0\nC 1.0 0.0 -1.0\n",
        );
        app.pick = vec![0, 1, 2, 3];
        assert_eq!(app.measure(), "Dihedral C1–C2–C3–C4: 90.00°");

        // Đảo chiều D sang x = -1 -> -90°
        app.atoms[3].p = sub([-1.0, 0.0, -1.0], [0.25, 0.25, -0.5]);
        app.atoms[3].p[0] = app.atoms[2].p[0] - 1.0;
        app.atoms[3].p[1] = app.atoms[2].p[1];
        app.atoms[3].p[2] = app.atoms[2].p[2];
        assert_eq!(app.measure(), "Dihedral C1–C2–C3–C4: -90.00°");

        // Cis (0°): D cùng hướng +Y với A
        app.atoms[3].p = [app.atoms[2].p[0], app.atoms[2].p[1] + 1.0, app.atoms[2].p[2]];
        assert_eq!(app.measure(), "Dihedral C1–C2–C3–C4: 0.00°");

        // Trans (180°): D ngược hướng -Y với A
        app.atoms[3].p = [app.atoms[2].p[0], app.atoms[2].p[1] - 1.0, app.atoms[2].p[2]];
        assert_eq!(app.measure(), "Dihedral C1–C2–C3–C4: 180.00°");
    }

    #[test]
    fn gaussian_output_reads_last_coordinates_backward_across_chunks() {
        let mut log = String::new();
        // Bước tối ưu hóa 1 (cũ - không được chọn)
        log.push_str(
            "                         Standard orientation:\n\
 ---------------------------------------------------------------------\n\
 Center     Atomic      Atomic             Coordinates (Angstroms)\n\
 Number     Number       Type             X           Y           Z\n\
 ---------------------------------------------------------------------\n\
      1          6           0        9.999999    0.000000    0.000000\n\
      2          8           0        8.888888    0.000000    0.000000\n\
 ---------------------------------------------------------------------\n",
        );
        // Phần đệm lớn ở giữa
        for _ in 0..40 { log.push_str(" SCF Done:  E(RB3LYP) =  -113.30000000     A.U. after 10 cycles\n"); }
        // Bước tối ưu hóa cuối (phải được trích xuất)
        log.push_str(
            "                         Standard orientation:\n\
 ---------------------------------------------------------------------\n\
 Center     Atomic      Atomic             Coordinates (Angstroms)\n\
 Number     Number       Type             X           Y           Z\n\
 ---------------------------------------------------------------------\n\
      1          6           0       -0.600000    0.100000    0.200000\n\
      2          8           0        0.600000   -0.100000   -0.200000\n\
      3          1           0       -1.100000    0.900000    0.000000\n\
 ---------------------------------------------------------------------\n",
        );
        // Phần tần số / thông tin cuối file dài hơn kích thước chunk nhỏ
        for _ in 0..30 { log.push_str(" Frequencies --   1500.0000   1600.0000   3100.0000\n"); }
        log.push_str(" Normal termination of Gaussian 16.\n");

        // Kiểm tra với nhiều kích thước chunk nhỏ (kể cả khi tiêu đề/bảng bị cắt ngang ranh giới chunk)
        for chunk in [64usize, 113, 256, 64 * 1024] {
            let mut cur = std::io::Cursor::new(log.as_bytes());
            let formats::Structure { atoms, bonds, .. } = formats::parse_output_reader(&mut cur, log.len() as u64, chunk).unwrap();
            assert!(bonds.is_empty());
            assert_eq!(atoms.len(), 3);
            assert_eq!(atoms[0].s, "C");
            assert_eq!(atoms[1].s, "O");
            assert_eq!(atoms[2].s, "H");
            assert!((atoms[0].p[0] - (-0.6)).abs() < 1e-4);
            assert!((atoms[1].p[0] - 0.6).abs() < 1e-4);
        }

        // Trường hợp bảng cuối bị cắt dở do job dừng giữa chừng: lùi về bảng hoàn chỉnh trước đó
        let mut crashed = log.clone();
        crashed.push_str(
            "                         Standard orientation:\n\
 ---------------------------------------------------------------------\n\
 Center     Atomic      Atomic             Coordinates (Angstroms)\n\
 Number     Number       Type             X           Y           Z\n\
 ---------------------------------------------------------------------\n\
      1          6           0        5.555555    0.000000    0.000000\n",
        );
        let mut cur = std::io::Cursor::new(crashed.as_bytes());
        let formats::Structure { atoms, .. } = formats::parse_output_reader(&mut cur, crashed.len() as u64, 128).unwrap();
        assert_eq!(atoms.len(), 3);
        assert!((atoms[0].p[0] - (-0.6)).abs() < 1e-4);
    }

    #[test]
    fn orca_output_reads_last_coordinates_backward_across_chunks() {
        let mut out = String::new();
        out.push_str(
            "---------------------------------\n\
CARTESIAN COORDINATES (ANGSTROEM)\n\
---------------------------------\n\
  C     9.000000    0.000000    0.000000\n\
  H     9.900000    0.000000    0.000000\n\
\n\
----------------------------\n\
CARTESIAN COORDINATES (A.U.)\n\
----------------------------\n",
        );
        for _ in 0..30 { out.push_str("  ITERATION    1   -78.123456789\n"); }
        out.push_str(
            "---------------------------------\n\
CARTESIAN COORDINATES (ANGSTROEM)\n\
---------------------------------\n\
  N     -0.550000    0.000000    0.000000\n\
  N      0.550000    0.000000    0.000000\n\
  H     -1.050000    0.850000    0.000000\n\
  H      1.050000   -0.850000    0.000000\n\
\n\
----------------------------\n\
CARTESIAN COORDINATES (A.U.)\n\
----------------------------\n\
  0 N     7.0000   0   14.007  -1.039349   0.000000   0.000000\n",
        );
        for _ in 0..25 { out.push_str("                         ****ORCA TERMINATED NORMALLY****\n"); }

        for chunk in [64usize, 97, 256, 64 * 1024] {
            let mut cur = std::io::Cursor::new(out.as_bytes());
            let formats::Structure { atoms, bonds, .. } = formats::parse_output_reader(&mut cur, out.len() as u64, chunk).unwrap();
            assert!(bonds.is_empty());
            assert_eq!(atoms.len(), 4);
            assert_eq!(atoms[0].s, "N");
            assert_eq!(atoms[1].s, "N");
            assert_eq!(atoms[2].s, "H");
            assert_eq!(atoms[3].s, "H");
            assert!((atoms[0].p[0] - (-0.55)).abs() < 1e-4);
            assert!((atoms[3].p[1] - (-0.85)).abs() < 1e-4);
        }
    }

    #[test]
    fn export_publication_png_has_high_resolution_and_valid_chunks() {
        let c2h4 = std::fs::read_to_string("tests/C2H4.xyz").unwrap();
        let mut app = load_xyz(&c2h4);
        app.last_size = (900, 700);
        app.rotate(0.5, 0.7);
        app.axes = false;
        let (w, h, px) = app.render_publication(300);
        assert!(w >= 2400 && h >= 1800, "expected high-res publication image, got {w}x{h}");
        // Góc trên trái không có thanh menu (phải là nền trắng tinh)
        assert_eq!(px[(20 * w + 20) as usize], 0xffffff);

        let png = export::encode_png(w, h, &px, 300);
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(png.windows(4).any(|c| c == b"IHDR"));
        assert!(png.windows(4).any(|c| c == b"pHYs"));
        assert!(png.windows(4).any(|c| c == b"IDAT"));
        assert!(png.ends_with(b"IEND\xaeB`\x82"));
        // Đảm bảo nén thực sự hiệu quả (< 2 MB cho ảnh ~2800x2178)
        assert!(png.len() < 2_000_000, "PNG unexpectedly large: {} bytes", png.len());

        // Kiểm tra tùy chọn DPI khác (150 DPI và 600 DPI) và hộp thoại nhập DPI mặc định 300
        let (w150, h150, _) = app.export_dims(150);
        let (w600, h600, _) = app.export_dims(600);
        assert!(w150 < w as i32 && w600 > w as i32 && h150 < h as i32 && h600 > h as i32);

        app.open_export_prompt();
        assert_eq!(app.export_prompt.as_ref().map(|i| i.text.as_str()), Some("300"));
        assert_eq!(app.export_prompt.as_ref().map(|i| i.sel_range()), Some((0, 3)));
        assert_eq!(app.parsed_prompt_dpi(), 300);
        let modal_px = render(&mut app, 900, 700);
        assert!(modal_px.iter().any(|&c| c == 0x2563eb), "Export button should be rendered");

        // Bấm Delete xóa toàn bộ giá trị đang bôi đen, nhập 600, rồi dùng phím mũi tên sửa chữ số ở giữa -> 650
        assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::Delete)));
        assert_eq!(app.export_prompt.as_ref().map(|i| i.text.as_str()), Some(""));
        for ch in ["6", "0", "0"] {
            assert!(app.handle_export_prompt_key(&Key::Character(ch.into())));
        }
        assert_eq!(app.parsed_prompt_dpi(), 600);
        // Di chuyển con trỏ sang trái 2 ký tự (giữa '6' và '0'), bấm Delete rồi gõ '5' -> "650"
        assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::ArrowLeft)));
        assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::ArrowLeft)));
        assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::Delete)));
        assert!(app.handle_export_prompt_key(&Key::Character("5".into())));
        assert_eq!(app.export_prompt.as_ref().map(|i| i.text.as_str()), Some("650"));

        // Kéo chuột chọn toàn bộ văn bản trong ô DPI rồi bấm Delete -> trống
        let ex_lay = app.export_box();
        app.mouse = ((ex_lay.field_r.0 + 4) as f32, (ex_lay.field_r.1 + 8) as f32);
        assert!(app.export_mouse_down());
        app.mouse = ((ex_lay.field_r.0 + 60) as f32, (ex_lay.field_r.1 + 8) as f32);
        assert!(app.export_mouse_move());
        assert!(app.export_mouse_up());
        assert_eq!(app.export_prompt.as_ref().map(|i| i.sel_range()), Some((0, 3)));
        assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::Delete)));
        assert_eq!(app.export_prompt.as_ref().map(|i| i.text.as_str()), Some(""));

        // Nhấp ngoài hộp thoại sẽ đóng hộp thoại
        app.mouse = (10.0, 690.0);
        app.click();
        assert!(app.export_prompt.is_none());

        if let Ok(path) = std::env::var("CMDVIEW_TEST_PNG") {
            std::fs::write(path, &png).unwrap();
        }
    }

    #[test]
    fn export_coordinates_roundtrip_xyz_mol_mol2_cif_pdb() {
        let c2h4 = std::fs::read_to_string("tests/C2H4.xyz").unwrap();
        let mut app = load_xyz(&c2h4);
        app.origin = [-2.0, -0.4, 0.4];
        let ref_cc = len(sub(app.atoms[0].p, app.atoms[1].p));

        let outputs = [
            ("xyz", export::format_xyz(&app.atoms, app.origin)),
            ("mol", export::format_mol(&app.atoms, &app.bonds, app.origin)),
            ("mol2", export::format_mol2(&app.atoms, &app.bonds, app.origin)),
            ("cif", export::format_cif(&app.atoms, app.origin)),
            ("pdb", export::format_pdb(&app.atoms, &app.bonds, app.origin)),
        ];

        for (ext, text) in outputs {
            let formats::Structure { atoms, bonds, .. } = formats::parse(ext, &text)
                .unwrap_or_else(|| panic!("failed to re-parse exported {ext}:\n{text}"));
            assert_eq!(atoms.len(), app.atoms.len(), "{ext}: atom count mismatch");
            for (orig, parsed) in app.atoms.iter().zip(&atoms) {
                assert_eq!(orig.s, parsed.s, "{ext}: symbol mismatch");
            }
            let cc = len(sub(atoms[0].p, atoms[1].p));
            assert!((cc - ref_cc).abs() < 1e-2, "{ext}: C-C distance {cc} vs {ref_cc}");
            if matches!(ext, "mol" | "mol2") {
                assert_eq!(bonds.len(), app.bonds.len(), "{ext}: bond count mismatch");
                assert!(bonds.iter().any(|b| b.2 == 2), "{ext}: C=C double bond should be preserved");
            }
        }
    }

    #[test]
    fn trajectory_parsers_cover_gaussian_and_orca_opt_irc_scan() {
        // 1. Gaussian Optimization (kèm EUMP2 dạng lũy thừa Fortran D)
        let g_opt = "\
 Entering Gaussian System
 # B3LYP/6-31G(d) Opt
 ---------------------------------------------------------------------
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          8           0        1.400000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -113.200000     A.U. after 8 cycles
 E2 = -0.100000D+00 EUMP2 = -0.113500000D+03
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          8           0        1.200000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -113.250000     A.U. after 6 cycles
 E2 = -0.110000D+00 EUMP2 = -0.113560000D+03
    -- Stationary point found.
";
        let traj = Trajectory::from_bytes(g_opt.as_bytes()).unwrap();
        assert_eq!(traj.program, Program::Gaussian);
        assert_eq!(traj.kind, CalcKind::Optimization);
        assert_eq!(traj.len(), 2);
        assert!((traj.energy(0) - (-113.50)).abs() < 1e-6);
        assert!((traj.energy(1) - (-113.56)).abs() < 1e-6);

        // 2. Gaussian IRC (Path 1 thuận + TS + Path 2 ngược -> sắp xếp ngược -> TS -> thuận)
        let g_irc = "\
 Entering Gaussian System
 # B3LYP/6-31G(d) IRC=(CalcFC)
 ---------------------------------------------------------------------
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        1.300000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -40.000000     A.U.
 Point Number:   0          Path Number:   1
 Point Number:   1          Path Number:   1
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        1.600000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -40.020000     A.U.
 NET REACTION COORDINATE UP TO THIS POINT =    0.15000
 Point Number:   2          Path Number:   1
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        2.200000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -40.050000     A.U.
 NET REACTION COORDINATE UP TO THIS POINT =    0.30000
 Point Number:   1          Path Number:   2
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        1.090000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -40.030000     A.U.
 NET REACTION COORDINATE UP TO THIS POINT =    0.14000
";
        let traj = Trajectory::from_bytes(g_irc.as_bytes()).unwrap();
        assert_eq!(traj.program, Program::Gaussian);
        assert_eq!(traj.kind, CalcKind::Irc);
        assert_eq!(traj.len(), 4);
        assert_eq!(traj.step(0), -1);
        assert!((traj.x_val(0) - (-0.14)).abs() < 1e-5);
        assert_eq!(traj.step(1), 0);
        assert_eq!(traj.label(1), Some("TS"));
        assert_eq!(traj.step(2), 1);
        assert_eq!(traj.step(3), 2);

        // 3. Gaussian Relaxed Scan (lọc bỏ bước tối ưu trung gian, chỉ giữ điểm Stationary point)
        let g_scan = "\
 Entering Gaussian System
 # B3LYP/6-31G(d) Opt=ModRedundant
 ---------------------------------------------------------------------
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        1.100000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -40.010000     A.U.
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        1.150000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -40.030000     A.U.
    -- Stationary point found.
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        1.800000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -39.980000     A.U.
    -- Stationary point found.
";
        let traj = Trajectory::from_bytes(g_scan.as_bytes()).unwrap();
        assert_eq!(traj.program, Program::Gaussian);
        assert_eq!(traj.kind, CalcKind::Scan);
        assert_eq!(traj.len(), 2);
        assert!((traj.energy(0) - (-40.03)).abs() < 1e-6);
        assert!((traj.energy(1) - (-39.98)).abs() < 1e-6);

        // 4. ORCA Optimization
        let o_opt = "\
 * O   R   C   A *
         *                GEOMETRY OPTIMIZATION CYCLE   1                *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  O     1.400000    0.000000    0.000000

FINAL SINGLE POINT ENERGY      -113.10000000
         *                GEOMETRY OPTIMIZATION CYCLE   2                *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  O     1.200000    0.000000    0.000000

FINAL SINGLE POINT ENERGY      -113.15000000
";
        let traj = Trajectory::from_bytes(o_opt.as_bytes()).unwrap();
        assert_eq!(traj.program, Program::Orca);
        assert_eq!(traj.kind, CalcKind::Optimization);
        assert_eq!(traj.len(), 2);

        // 5. ORCA Relaxed Surface Scan
        let o_scan = "\
 * O   R   C   A *
         *                RELAXED SURFACE SCAN STEP   1                *
Bond (0, 1): 1.10000000
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     1.100000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -40.05000000
                    *** THE OPTIMIZATION HAS CONVERGED ***
         *                RELAXED SURFACE SCAN STEP   2                *
Bond (0, 1): 2.50000000
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     2.500000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -39.95000000
                    *** THE OPTIMIZATION HAS CONVERGED ***
";
        let traj = Trajectory::from_bytes(o_scan.as_bytes()).unwrap();
        assert_eq!(traj.program, Program::Orca);
        assert_eq!(traj.kind, CalcKind::Scan);
        assert_eq!(traj.len(), 2);
        assert_eq!(traj.label(0), Some("Bond (0, 1): 1.10000000"));

        // 6. ORCA IRC
        let o_irc = "\
 * O   R   C   A *
 ORCA IRC CALCULATION
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     1.300000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -40.00000000
Starting FORWARD IRC
IRC STEP 1
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     1.800000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -40.04000000
Starting BACKWARD IRC
IRC STEP 1
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     1.090000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -40.06000000
";
        let traj = Trajectory::from_bytes(o_irc.as_bytes()).unwrap();
        assert_eq!(traj.program, Program::Orca);
        assert_eq!(traj.kind, CalcKind::Irc);
        assert_eq!(traj.len(), 3);
        assert_eq!(traj.step(0), -1);
        assert_eq!(traj.step(1), 0);
        assert_eq!(traj.label(1), Some("TS"));
        assert_eq!(traj.step(2), 1);
    }

    #[test]
    fn clicking_plot_point_updates_3d_geometry_bonds_and_live_measurement() {
        // Quét kéo giãn liên kết C-H từ 1.10 Å (có liên kết) tới 2.50 Å (đứt liên kết)
        let o_scan = "\
 * O   R   C   A *
         *                RELAXED SURFACE SCAN STEP   1                *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     1.100000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -40.05000000
                    *** THE OPTIMIZATION HAS CONVERGED ***
         *                RELAXED SURFACE SCAN STEP   2                *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     1.600000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -40.00000000
                    *** THE OPTIMIZATION HAS CONVERGED ***
         *                RELAXED SURFACE SCAN STEP   3                *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     2.500000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -39.95000000
                    *** THE OPTIMIZATION HAS CONVERGED ***
";
        let traj = Trajectory::from_bytes(o_scan.as_bytes()).unwrap();
        let mut app = App::new();
        app.trajectory = Some(traj);
        app.plot_size = (680, 420);
        app.select_step(2);
        // Ở bước 3 (2.50 Å): liên kết C-H đã đứt
        assert_eq!(app.bonds.len(), 0);
        app.pick = vec![0, 1];
        assert!(app.measure().contains("2.500"));

        // Nhấp vào điểm đầu tiên (bước 1: 1.10 Å) trên biểu đồ năng lượng
        let lay = app.plot_layout(680, 420, 1);
        let (plot_r, unit_r, csv_r) = (lay.plot_r, lay.unit_r, lay.csv_r);
        assert!(csv_r.0 > unit_r.0 && csv_r.2 > 0);
        let coords = app.plot_point_coords(plot_r);
        app.plot_mouse = coords[0];
        assert!(app.click_plot());
        assert_eq!(app.current_step, 0);
        // Ở bước 1 (1.10 Å): liên kết C-H hình thành lại và phép đo cập nhật trực tiếp
        assert_eq!(app.bonds.len(), 1);
        assert!(app.measure().contains("1.100"));

        // Đổi đơn vị năng lượng qua nút trên thanh công cụ biểu đồ
        assert_eq!(app.energy_unit, EnergyUnit::KcalMol);
        app.plot_mouse = ((unit_r.0 + unit_r.2 / 2) as f32, (unit_r.1 + unit_r.3 / 2) as f32);
        assert!(app.click_plot());
        assert_eq!(app.energy_unit, EnergyUnit::KjMol);

        // Kiểm tra xuất CSV dữ liệu năng lượng
        let csv = export::format_trajectory_csv(app.trajectory.as_ref().unwrap());
        let csv_lines: Vec<&str> = csv.lines().collect();
        assert_eq!(csv_lines.len(), 4); // 1 dòng tiêu đề + 3 điểm
        assert_eq!(csv_lines[0], "Point,Step,X_Value,Energy_Hartree,Rel_Energy_kcal_mol,Rel_Energy_kJ_mol,Label");
        assert!(csv_lines[1].contains("-40.05000000,0.000000,0.000000"));
        assert!(csv_lines[3].contains("-39.95000000,62.750947,262.549964"));

        // Vẽ thử cửa sổ biểu đồ năng lượng và kiểm tra có đủ nét vẽ + chấm cam đang chọn
        let mut px = vec![0xffffffu32; 680 * 420];
        let mut buf = Buffers::default();
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w: 680, h: 420 };
        app.paint_plot(&mut canvas, 1);
        assert!(px.iter().any(|&c| (c & 255) > (c >> 16 & 255) + 80), "blue trajectory line should be rendered");
        assert!(px.iter().any(|&c| c == 0xf59e0b));

        if let Ok(path) = std::env::var("CMDVIEW_TEST_PLOT_PNG") {
            export::save_png(Path::new(&path), 680, 420, &px, 96).unwrap();
        }
    }

    #[test]
    fn xyz_and_pdb_trajectory_files_load_all_frames_with_straight_line() {
        // 1. File quỹ đạo XYZ thực tế (tests/traj.xyz: 24 khung hình, 10 nguyên tử mỗi khung)
        let mut xyz_traj = Trajectory::from_file(Path::new("tests/traj.xyz")).unwrap();
        assert_eq!(xyz_traj.program, Program::Xyz);
        assert_eq!(xyz_traj.kind, CalcKind::Trajectory);
        assert!(!xyz_traj.has_energy);
        assert_eq!(xyz_traj.len(), 24);
        assert_eq!(xyz_traj.natom, 10);
        assert_eq!(xyz_traj.index_bytes(), 24 * std::mem::size_of::<u64>());
        let mut fbuf = vec![[0.0f32; 3]; 10];
        let ex0 = xyz_traj.load_frame(0, &mut fbuf).unwrap();
        assert_eq!(ex0.label.as_deref(), Some("Step 0"));
        let ex23 = xyz_traj.load_frame(23, &mut fbuf).unwrap();
        assert_eq!(ex23.label.as_deref(), Some("Step 23"));
        // Đọc ngẫu nhiên lại khung 0 trả về kết quả giống hệt
        let mut fbuf2 = vec![[0.0f32; 3]; 10];
        let ex0_again = xyz_traj.load_frame(0, &mut fbuf2).unwrap();
        assert_eq!(ex0_again.label.as_deref(), Some("Step 0"));
        // Mọi điểm có năng lượng 0.0 -> đường thẳng ngang trong biểu đồ
        assert!((0..xyz_traj.len()).all(|i| xyz_traj.energy(i) == 0.0));

        // 2. File quỹ đạo PDB thực tế (tests/ComSO2Cl-StyreneCF3-pos-1.pdb: CP2K PDB tách khung bằng END)
        let first_pdb = formats::open(Path::new("tests/ComSO2Cl-StyreneCF3-pos-1.pdb")).unwrap();
        assert_eq!(first_pdb.atoms.len(), 83, "formats::open should load only the first PDB frame (83 atoms)");
        assert!(first_pdb.cell.is_some(), "PDB CRYST1 cell should be parsed");

        let mut pdb_traj = Trajectory::from_file(Path::new("tests/ComSO2Cl-StyreneCF3-pos-1.pdb")).unwrap();
        assert_eq!(pdb_traj.program, Program::Pdb);
        assert_eq!(pdb_traj.kind, CalcKind::Trajectory);
        assert!(!pdb_traj.has_energy);
        assert!(pdb_traj.len() > 50, "expected multi-frame PDB trajectory, got {}", pdb_traj.len());
        assert_eq!(pdb_traj.natom, 83);
        assert_eq!(pdb_traj.index_bytes(), pdb_traj.len() * std::mem::size_of::<u64>());
        let mut pdb_buf = vec![[0.0f32; 3]; 83];
        let pdb_ex = pdb_traj.load_frame(1, &mut pdb_buf).unwrap();
        assert_eq!(pdb_ex.label.as_deref(), Some("Step 1"));
        assert!(pdb_ex.cell.is_some());

        // Kiểm tra tọa độ Y trên biểu đồ tạo thành một đường thẳng ngang chính xác
        let mut app = App::new();
        app.trajectory = Some(xyz_traj);
        app.plot_size = (680, 420);
        app.select_step(0);
        let plot_r = app.plot_layout(680, 420, 1).plot_r;
        let coords = app.plot_point_coords(plot_r);
        let y0 = coords[0].1;
        assert!(coords.iter().all(|&(_, y)| (y - y0).abs() < 1e-3), "trajectory plot line should be flat");

        // Kiểm tra nhấp vào điểm cuối chuyển sang khung hình 24 (Step 23)
        app.plot_mouse = coords[23];
        assert!(app.click_plot());
        assert_eq!(app.current_step, 23);
        assert!(app.message.contains("24/24"));
    }

    #[test]
    fn vibrations_gaussian_and_orca_parse_animate_vectors_ir_and_csv() {
        // 1. Gaussian Freq (có 1 tần số ảo -350.25 và 2 tần số thực kèm đối xứng & cường độ IR)
        let g_freq = "\
 Entering Gaussian System
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          8           0        0.000000    0.000000    0.117000
      2          1           0        0.000000    0.757000   -0.468000
      3          1           0        0.000000   -0.757000   -0.468000
 ---------------------------------------------------------------------
 Harmonic frequencies (cm**-1), IR intensities (KM/Mole), Raman scattering
                      1                      2                      3
                     B2                     A1                     A1
 Frequencies --  -350.2500              1638.4500              3802.1200
 Red. masses --     1.0800                 1.0823                 1.0452
 Frc consts  --     0.0800                 1.7114                 8.9023
 IR Inten    --    45.1000                72.3400                12.5600
  Atom  AN      X      Y      Z        X      Y      Z        X      Y      Z
     1   8     0.00   0.00   0.07     0.00   0.00   0.07     0.00   0.00   0.05
     2   1     0.00   0.43  -0.56     0.00   0.43  -0.56     0.00   0.58  -0.40
     3   1     0.00  -0.43  -0.56     0.00  -0.43  -0.56     0.00  -0.58  -0.40
 - Thermochemistry -
";
        let g_vib = Vibrations::from_bytes(g_freq.as_bytes()).unwrap();
        assert_eq!(g_vib.program, Program::Gaussian);
        assert_eq!(g_vib.base_atoms.len(), 3);
        assert_eq!(g_vib.modes.len(), 3);
        assert_eq!(g_vib.imaginary_count(), 1);
        assert_eq!(g_vib.modes[0].symmetry, "B2");
        assert!((g_vib.modes[0].freq_cm1 - (-350.25)).abs() < 1e-2);
        assert!((g_vib.modes[1].ir_intensity.unwrap() - 72.34).abs() < 1e-2);

        // 2. ORCA Freq (6 mode tịnh tiến/quay = 0 bị lọc bỏ, giữ 3 mode thật + IR SPECTRUM)
        let o_freq = "\
 * O   R   C   A *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O     0.000000    0.000000    0.117000
  H     0.000000    0.757000   -0.468000
  H     0.000000   -0.757000   -0.468000

-----------------------
VIBRATIONAL FREQUENCIES
-----------------------
   0:       0.00 cm**-1
   1:       0.00 cm**-1
   2:       0.00 cm**-1
   3:       0.00 cm**-1
   4:       0.00 cm**-1
   5:       0.00 cm**-1
   6:    -410.50 cm**-1 ***imaginary mode***
   7:    1620.00 cm**-1
   8:    3780.00 cm**-1

------------
NORMAL MODES
------------
                  6          7          8
      0       0.000000   0.000000   0.000000
      1       0.000000   0.000000   0.000000
      2       0.070000   0.070000   0.050000
      3       0.000000   0.000000   0.000000
      4       0.430000   0.430000   0.580000
      5      -0.560000  -0.560000  -0.400000
      6       0.000000   0.000000   0.000000
      7      -0.430000  -0.430000  -0.580000
      8      -0.560000  -0.560000  -0.400000

-----------
IR SPECTRUM
-----------
 Mode   freq       eps      Int      T**2         TX        TY        TZ
       cm**-1   L/(mol*cm) km/mol    a.u.
----------------------------------------------------------------------------
  6:   -410.50   0.010000   30.00  0.001000  ( 0.000000  0.000000  0.030000)
  7:   1620.00   0.020000   85.50  0.003000  ( 0.000000  0.000000  0.050000)
  8:   3780.00   0.005000   18.25  0.000500  ( 0.000000  0.010000  0.000000)
";
        let o_vib = Vibrations::from_bytes(o_freq.as_bytes()).unwrap();
        assert_eq!(o_vib.program, Program::Orca);
        assert_eq!(o_vib.modes.len(), 3);
        assert_eq!(o_vib.imaginary_count(), 1);
        assert!((o_vib.modes[1].freq_cm1 - 1620.0).abs() < 1e-2);
        assert!((o_vib.modes[1].ir_intensity.unwrap() - 85.50).abs() < 1e-2);

        // 3. Kiểm tra animation, khôi phục cân bằng, vector 3D, bảng Vibrations, phổ IR và CSV
        let mut app = App::new();
        app.vibrations = Some(g_vib);
        app.vib_size = (540, 520);
        app.ir_size = (680, 400);
        app.size = 2.0;

        // Nhấp vào dòng thứ 2 (mode #2: 1638.45 cm-1) trong bảng tần số
        let lay = app.vib_layout(540, 520, 1);
        assert!(lay.scale_r.0 + lay.scale_r.2 < 540);
        app.vib_mouse = (120.0, (lay.table_top + lay.row_h + lay.row_h / 2) as f32);
        assert!(app.click_vib());
        assert_eq!(app.vib_mode, Some(1));
        assert!(app.vib_playing);

        // Tại pha pi/2, nguyên tử H phải dịch chuyển đúng biên độ `vib_amp`
        let eq_h = app.atoms[1].p;
        app.vib_phase = std::f32::consts::FRAC_PI_2;
        app.apply_vib_frame();
        let distorted_h = app.atoms[1].p;
        assert!(len(sub(distorted_h, eq_h)) > 0.35);

        // Nhấn Pause phải giữ nguyên pha và hình học biến dạng để xuất tọa độ
        app.vib_mouse = ((lay.play_r.0 + lay.play_r.2 / 2) as f32, (lay.play_r.1 + lay.play_r.3 / 2) as f32);
        assert!(app.click_vib());
        assert!(!app.vib_playing);
        assert!((app.vib_phase - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        assert!(len(sub(app.atoms[1].p, distorted_h)) < 1e-6);
        let paused_xyz = export::format_xyz(&app.atoms, app.origin);
        assert!(paused_xyz.contains(&format!("{:.6}", distorted_h[0] + app.origin[0])));

        // Bật mũi tên vector 3D và kiểm tra dựng ảnh không lỗi
        app.vib_mouse = ((lay.vec_r.0 + lay.vec_r.2 / 2) as f32, (lay.vec_r.1 + lay.vec_r.3 / 2) as f32);
        assert!(app.click_vib());
        assert!(app.vib_vectors);
        let main_px = render(&mut app, 400, 400);
        assert!(main_px.iter().any(|&c| c != 0xffffff));

        // Nhấp ô Scale -> tự chọn toàn bộ "1.0000", bấm Delete rồi nhập 0.9614
        app.vib_mouse = ((lay.scale_r.0 + lay.scale_r.2 / 2) as f32, (lay.scale_r.1 + lay.scale_r.3 / 2) as f32);
        assert!(app.vib_mouse_down());
        assert!(app.vib_mouse_up());
        assert_eq!(app.vib_scale_input.as_ref().map(|i| i.text.as_str()), Some("1.0000"));
        assert_eq!(app.vib_scale_input.as_ref().map(|i| i.sel_range()), Some((0, 6)));
        assert!(app.handle_vib_scale_key(&Key::Named(NamedKey::Delete)));
        assert_eq!(app.vib_scale_input.as_ref().map(|i| i.text.as_str()), Some(""));
        for ch in ["0", ".", "9", "6", "1", "9"] {
            assert!(app.handle_vib_scale_key(&Key::Character(ch.into())));
        }
        // Dùng phím mũi tên trái + Delete để sửa chữ số cuối '9' thành '4' -> "0.9614"
        assert!(app.handle_vib_scale_key(&Key::Named(NamedKey::ArrowLeft)));
        assert!(app.handle_vib_scale_key(&Key::Named(NamedKey::Delete)));
        assert!(app.handle_vib_scale_key(&Key::Character("4".into())));
        assert_eq!(app.vib_scale_input.as_ref().map(|i| i.text.as_str()), Some("0.9614"));

        // Kiểm tra kéo chuột bôi đen toàn bộ văn bản trong ô Scale (từ phải sang trái)
        app.vib_mouse = ((lay.scale_r.0 + 70) as f32, (lay.scale_r.1 + 10) as f32);
        assert!(app.vib_mouse_down());
        app.vib_mouse = ((lay.scale_r.0 + 4) as f32, (lay.scale_r.1 + 10) as f32);
        assert!(app.vib_mouse_move());
        assert!(app.vib_mouse_up());
        assert_eq!(app.vib_scale_input.as_ref().map(|i| i.sel_range()), Some((0, 6)));

        assert!(app.handle_vib_scale_key(&Key::Named(NamedKey::Enter)));
        assert!(app.vib_scale_input.is_none());
        assert!((app.vib_scale_factor - 0.9614).abs() < 1e-4);
        assert!(app.message.contains("1575.21") && app.message.contains("x0.9614"));

        // Kiểm tra đường phổ IR dịch chuyển đúng về đỉnh đã hiệu chỉnh (1638.45 * 0.9614 = 1575.21 cm-1)
        let vib_ref = app.vibrations.as_ref().unwrap();
        assert!(vib_ref.ir_intensity_at(1638.45 * 0.9614, 24.0, 0.9614) > 70.0);
        assert!(vib_ref.ir_intensity_at(1638.45, 24.0, 0.9614) < 5.0);

        // Bật cửa sổ phổ IR bằng nút [IR], nhấp gần đỉnh 3802.12 * 0.9614 = 3655.36 cm-1 để nhảy sang mode #3
        app.vib_mouse = ((lay.ir_r.0 + lay.ir_r.2 / 2) as f32, (lay.ir_r.1 + lay.ir_r.3 / 2) as f32);
        assert!(app.click_vib());
        assert!(app.want_ir_window);

        let ir_lay = app.ir_layout(680, 400, 1);
        let (nu_min, nu_max) = app.ir_wavenumber_range();
        let x_3802_scaled = ir_lay.plot_r.0 as f32 + ((nu_max - 3802.12 * 0.9614) / (nu_max - nu_min)) * ir_lay.plot_r.2 as f32;
        app.ir_mouse = (x_3802_scaled, (ir_lay.plot_r.1 + ir_lay.plot_r.3 / 2) as f32);
        assert!(app.click_ir());
        assert_eq!(app.vib_mode, Some(2));

        // Chuyển đổi Absorb <-> Trans %, bật/tắt vạch phổ dọc (Sticks) và lưới nền (Grid)
        assert!(!app.ir_transmittance);
        app.ir_mouse = ((ir_lay.mode_r.0 + ir_lay.mode_r.2 / 2) as f32, (ir_lay.mode_r.1 + ir_lay.mode_r.3 / 2) as f32);
        assert!(app.click_ir());
        assert!(app.ir_transmittance);

        assert!(app.ir_show_sticks && app.ir_show_grid);
        app.ir_mouse = ((ir_lay.sticks_r.0 + ir_lay.sticks_r.2 / 2) as f32, (ir_lay.sticks_r.1 + ir_lay.sticks_r.3 / 2) as f32);
        assert!(app.click_ir());
        assert!(!app.ir_show_sticks);
        app.ir_mouse = ((ir_lay.grid_r.0 + ir_lay.grid_r.2 / 2) as f32, (ir_lay.grid_r.1 + ir_lay.grid_r.3 / 2) as f32);
        assert!(app.click_ir());
        assert!(!app.ir_show_grid);

        // Khi tắt Sticks & Grid, giữa đỉnh chọn không còn đường thẳng đứng màu cam kéo xuống đáy
        app.ir_transmittance = false;
        let mut clean_px = vec![0xffffffu32; 680 * 400];
        let mut clean_buf = Buffers::default();
        let mut clean_can = Canvas { px: &mut clean_px, buf: &mut clean_buf, w: 680, h: 400 };
        app.paint_ir(&mut clean_can, 1);
        let mid_y = (ir_lay.plot_r.1 + ir_lay.plot_r.3 * 3 / 4) as usize;
        let peak_x = x_3802_scaled.round() as usize;
        assert_eq!(clean_px[mid_y * 680 + peak_x], 0xffffff, "vertical stick line should be hidden");

        // Kiểm tra xuất CSV tần số (cả gốc và đã scale) & IR
        let csv = export::format_vibrations_csv(app.vibrations.as_ref().unwrap(), app.vib_scale_factor);
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0], "Mode,Frequency_cm-1,Scaled_Freq_cm-1,Symmetry,IR_Intensity_km_mol");
        let cols: Vec<&str> = lines[2].split(',').collect();
        assert_eq!(cols[1], "1638.4500");
        assert!((cols[2].parse::<f32>().unwrap() - 1638.45 * 0.9614).abs() < 1e-3, "got: {}", lines[2]);
        assert_eq!(cols[3], "A1");
        assert_eq!(cols[4], "72.3400");

        // Kiểm tra bấm Esc hủy chỉnh sửa Scale không đóng cửa sổ và giữ nguyên giá trị cũ
        app.vib_mouse = ((lay.scale_r.0 + lay.scale_r.2 / 2) as f32, (lay.scale_r.1 + lay.scale_r.3 / 2) as f32);
        assert!(app.click_vib());
        assert!(app.handle_vib_scale_key(&Key::Character("0".into())));
        assert!(app.handle_vib_scale_key(&Key::Named(NamedKey::Escape)));
        assert!(app.vib_scale_input.is_none());
        assert!((app.vib_scale_factor - 0.9614).abs() < 1e-4);

        // Kiểm tra dừng dao động khôi phục đúng vị trí cân bằng
        app.stop_vibration_and_restore();
        assert!(len(sub(app.atoms[1].p, eq_h)) < 1e-4);

        // Vẽ thử cửa sổ Vibrations và cửa sổ IR Spectrum nếu có yêu cầu kiểm tra trực quan
        if let Ok(dir) = std::env::var("CMDVIEW_TEST_VIB_DIR") {
            app.select_vib_mode(1);
            app.vib_vectors = true;
            let mut vpx = vec![0xffffffu32; 480 * 520];
            let mut vbuf = Buffers::default();
            let mut vcan = Canvas { px: &mut vpx, buf: &mut vbuf, w: 480, h: 520 };
            app.paint_vib(&mut vcan, 1);
            export::save_png(Path::new(&format!("{dir}/vib_table.png")), 480, 520, &vpx, 96).unwrap();

            app.ir_transmittance = false;
            app.ir_show_sticks = false;
            app.ir_show_grid = false;
            let mut ipx = vec![0xffffffu32; 680 * 400];
            let mut ibuf = Buffers::default();
            let mut ican = Canvas { px: &mut ipx, buf: &mut ibuf, w: 680, h: 400 };
            app.paint_ir(&mut ican, 1);
            export::save_png(Path::new(&format!("{dir}/ir_spectrum_clean.png")), 680, 400, &ipx, 96).unwrap();

            app.ir_show_sticks = true;
            app.ir_show_grid = true;
            ipx.fill(0xffffff);
            let mut ican2 = Canvas { px: &mut ipx, buf: &mut ibuf, w: 680, h: 400 };
            app.paint_ir(&mut ican2, 1);
            export::save_png(Path::new(&format!("{dir}/ir_spectrum.png")), 680, 400, &ipx, 96).unwrap();

            let mpx = render(&mut app, 600, 480);
            export::save_png(Path::new(&format!("{dir}/vib_3d_vectors.png")), 600, 480, &mpx, 96).unwrap();
        }
    }

    fn write_dcd_rec(out: &mut Vec<u8>, payload: &[u8], be: bool, m64: bool) {
        let len = payload.len();
        if m64 {
            let b = if be { (len as i64).to_be_bytes() } else { (len as i64).to_le_bytes() };
            out.extend_from_slice(&b);
            out.extend_from_slice(payload);
            out.extend_from_slice(&b);
        } else {
            let b = if be { (len as i32).to_be_bytes() } else { (len as i32).to_le_bytes() };
            out.extend_from_slice(&b);
            out.extend_from_slice(payload);
            out.extend_from_slice(&b);
        }
    }

    fn push_i32(v: &mut Vec<u8>, x: i32, be: bool) {
        v.extend_from_slice(&if be { x.to_be_bytes() } else { x.to_le_bytes() });
    }
    fn push_f32(v: &mut Vec<u8>, x: f32, be: bool) {
        v.extend_from_slice(&if be { x.to_be_bytes() } else { x.to_le_bytes() });
    }
    fn push_f64(v: &mut Vec<u8>, x: f64, be: bool) {
        v.extend_from_slice(&if be { x.to_be_bytes() } else { x.to_le_bytes() });
    }

    fn build_synthetic_dcd(
        frames: &[Vec<[f32; 3]>],
        cells: Option<&[[f64; 6]]>,
        be: bool,
        m64: bool,
        has_4d: bool,
        nset_override: Option<i32>,
        fixed_indices_0based: &[usize],
    ) -> Vec<u8> {
        let natom = frames[0].len();
        let free_idx: Vec<usize> = (0..natom).filter(|i| !fixed_indices_0based.contains(i)).collect();
        let namnf = fixed_indices_0based.len() as i32;

        let mut out = Vec::new();
        let mut h1 = Vec::with_capacity(84);
        h1.extend_from_slice(b"CORD");
        let mut icntrl = [0i32; 20];
        icntrl[0] = nset_override.unwrap_or(frames.len() as i32);
        icntrl[1] = 0;
        icntrl[2] = 5;
        icntrl[8] = namnf;
        icntrl[9] = 1.0f32.to_bits() as i32;
        icntrl[10] = if cells.is_some() { 1 } else { 0 };
        icntrl[11] = if has_4d { 1 } else { 0 };
        icntrl[19] = 24;
        for v in icntrl { push_i32(&mut h1, v, be); }
        write_dcd_rec(&mut out, &h1, be, m64);

        let mut h2 = Vec::new();
        push_i32(&mut h2, 1, be);
        let mut line = [b' '; 80];
        let msg = b"REMARK synthetic test DCD";
        line[..msg.len()].copy_from_slice(msg);
        h2.extend_from_slice(&line);
        write_dcd_rec(&mut out, &h2, be, m64);

        let mut h3 = Vec::new();
        push_i32(&mut h3, natom as i32, be);
        write_dcd_rec(&mut out, &h3, be, m64);

        if namnf > 0 {
            let mut h4 = Vec::new();
            for &fi in &free_idx {
                push_i32(&mut h4, (fi + 1) as i32, be);
            }
            write_dcd_rec(&mut out, &h4, be, m64);
        }

        for (fi, coords) in frames.iter().enumerate() {
            if let Some(cs) = cells {
                let mut cb = Vec::with_capacity(48);
                for &v in &cs[fi] { push_f64(&mut cb, v, be); }
                write_dcd_rec(&mut out, &cb, be, m64);
            }
            let indices: Vec<usize> = if fi == 0 || namnf == 0 {
                (0..natom).collect()
            } else {
                free_idx.clone()
            };
            for axis in 0..3 {
                let mut ab = Vec::with_capacity(indices.len() * 4);
                for &k in &indices { push_f32(&mut ab, coords[k][axis], be); }
                write_dcd_rec(&mut out, &ab, be, m64);
            }
            if has_4d {
                let mut d4 = Vec::with_capacity(indices.len() * 4);
                for _ in &indices { push_f32(&mut d4, 0.0, be); }
                write_dcd_rec(&mut out, &d4, be, m64);
            }
        }
        out
    }

    #[test]
    fn dcd_reader_variants_fixed_atoms_errors_and_bounded_memory() {
        let frames = vec![
            vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            vec![[1.0, 2.0, 3.0], [4.5, 5.5, 6.5], [7.5, 8.5, 9.5]],
            vec![[1.0, 2.0, 3.0], [5.0, 6.0, 7.0], [8.0, 9.0, 10.0]],
        ];
        let cells_deg = [
            [10.0, 90.0, 11.0, 90.0, 90.0, 12.0],
            [10.5, 90.0, 11.5, 90.0, 90.0, 12.5],
            [11.0, 90.0, 12.0, 90.0, 90.0, 13.0],
        ];
        let cells_cos = [
            [10.0, 0.0, 11.0, 0.0, 0.0, 12.0],
            [10.5, 0.5, 11.5, 0.0, 0.0, 12.5],
            [11.0, 0.0, 12.0, 0.0, 0.0, 13.0],
        ];

        for (be, m64, has_4d, use_cos) in [
            (false, false, false, false),
            (true, false, false, false),
            (false, true, true, true),
        ] {
            let cells = if use_cos { &cells_cos[..] } else { &cells_deg[..] };
            let mut bytes = build_synthetic_dcd(&frames, Some(cells), be, m64, has_4d, Some(0), &[]);
            bytes.extend_from_slice(&[0u8; 25]); // truncated tail frame ignored cleanly
            let flen = bytes.len() as u64;
            let mut reader = dcd::DcdReader::open(std::io::Cursor::new(bytes), flen).unwrap();
            assert_eq!(reader.hdr.natom, 3);
            assert_eq!(reader.hdr.n_frames, 3);
            assert!(!reader.hdr.nset_mismatch());
            let mut out = vec![[0.0f32; 3]; 3];
            for idx in [2, 0, 1] {
                let cell = reader.read_frame(idx, &mut out).unwrap().unwrap();
                assert_eq!(out, frames[idx]);
                assert!((cell[0] - cells[idx][0]).abs() < 1e-6);
                assert!((cell[1] - cells[idx][2]).abs() < 1e-6);
                assert!((cell[2] - cells[idx][5]).abs() < 1e-6);
                if use_cos && idx == 1 {
                    assert!((cell[5] - 60.0).abs() < 1e-5);
                } else {
                    assert!((cell[5] - 90.0).abs() < 1e-5);
                }
            }
        }

        // Fixed atoms (NAMNF = 1, atom 0 fixed) + NSET mismatch detection
        let fixed_bytes = build_synthetic_dcd(&frames, None, false, false, false, Some(99), &[0]);
        let flen = fixed_bytes.len() as u64;
        let mut reader = dcd::DcdReader::open(std::io::Cursor::new(fixed_bytes), flen).unwrap();
        assert_eq!(reader.hdr.nfree, 2);
        assert!(reader.hdr.nset_mismatch());
        let mut out = vec![[0.0f32; 3]; 3];
        reader.read_frame(2, &mut out).unwrap();
        assert_eq!(out[0], [1.0, 2.0, 3.0]);
        assert_eq!(out[1], [5.0, 6.0, 7.0]);
        assert_eq!(out[2], [8.0, 9.0, 10.0]);

        // Corrupt / huge NATOM inputs return Err without panicking or allocating
        assert!(dcd::DcdReader::open(std::io::Cursor::new(b"not a dcd file".to_vec()), 14).is_err());
        let mut bad_natom = build_synthetic_dcd(&frames, None, false, false, false, None, &[]);
        let pos_natom = 92 + 8 + 84 + 4;
        bad_natom[pos_natom..pos_natom + 4].copy_from_slice(&500_000_000i32.to_le_bytes());
        let flen = bad_natom.len() as u64;
        assert!(dcd::DcdReader::open(std::io::Cursor::new(bad_natom), flen).is_err());

        // Bounded memory: virtual Read+Seek stub representing 200,000 frames
        struct VirtualDcd {
            header: Vec<u8>,
            frame: Vec<u8>,
            n_frames: u64,
            pos: u64,
        }
        impl std::io::Read for VirtualDcd {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let total = self.header.len() as u64 + self.n_frames * self.frame.len() as u64;
                if self.pos >= total { return Ok(0); }
                let hlen = self.header.len() as u64;
                let flen = self.frame.len() as u64;
                let mut written = 0usize;
                while written < buf.len() && self.pos < total {
                    if self.pos < hlen {
                        let avail = (hlen - self.pos) as usize;
                        let take = avail.min(buf.len() - written);
                        buf[written..written + take]
                            .copy_from_slice(&self.header[self.pos as usize..self.pos as usize + take]);
                        self.pos += take as u64;
                        written += take;
                    } else {
                        let foff = ((self.pos - hlen) % flen) as usize;
                        let avail = self.frame.len() - foff;
                        let take = avail.min(buf.len() - written);
                        buf[written..written + take].copy_from_slice(&self.frame[foff..foff + take]);
                        self.pos += take as u64;
                        written += take;
                    }
                }
                Ok(written)
            }
        }
        impl std::io::Seek for VirtualDcd {
            fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
                let total = self.header.len() as u64 + self.n_frames * self.frame.len() as u64;
                let next = match pos {
                    std::io::SeekFrom::Start(s) => s as i64,
                    std::io::SeekFrom::End(e) => total as i64 + e,
                    std::io::SeekFrom::Current(c) => self.pos as i64 + c,
                };
                self.pos = next.max(0) as u64;
                Ok(self.pos)
            }
        }
        let one_frame_dcd = build_synthetic_dcd(&frames[..1], None, false, false, false, Some(200_000), &[]);
        let header_end = 92 + (8 + 84) + 12;
        let v_header = one_frame_dcd[..header_end].to_vec();
        let v_frame = one_frame_dcd[header_end..].to_vec();
        let v_total = v_header.len() as u64 + 200_000 * v_frame.len() as u64;
        let vsrc = VirtualDcd { header: v_header, frame: v_frame, n_frames: 200_000, pos: 0 };
        let mut vreader = dcd::DcdReader::open(vsrc, v_total).unwrap();
        assert_eq!(vreader.hdr.n_frames, 200_000);
        let mut vout = vec![[0.0f32; 3]; 3];
        vreader.read_frame(199_999, &mut vout).unwrap();
        assert_eq!(vout, frames[0]);
    }

    #[test]
    fn uracil_cif_and_dcd_attach_step_cell_and_export() {
        let mut app = App::new();
        app.open(Path::new("tests/Uracil.cif"));
        assert_eq!(app.atoms.len(), 837);
        assert_eq!(app.atoms[0].s, "O");
        assert_eq!(app.atoms[836].s, "H");
        let cif_cell = app.cell.expect("Uracil.cif must provide unit cell");
        assert!((cif_cell[0] - 19.532).abs() < 1e-3);
        assert!((cif_cell[2] - 30.229).abs() < 1e-3);
        let cif_atom0_world = [
            app.atoms[0].p[0] + app.origin[0],
            app.atoms[0].p[1] + app.origin[1],
            app.atoms[0].p[2] + app.origin[2],
        ];

        app.open(Path::new("tests/Uracil.dcd"));
        assert!(app.traj_prompt.is_some(), "dropping a valid DCD should open the frame-range prompt");
        assert_eq!(app.parsed_traj_range(), (1, 44, 1, 44));
        app.confirm_traj_prompt();
        assert!(app.traj_prompt.is_none());
        let traj = app.trajectory.as_ref().expect("Uracil.dcd should attach cleanly");
        assert_eq!(traj.program, Program::Dcd);
        assert_eq!(traj.natom, 837);
        assert_eq!(traj.len(), 44);
        assert_eq!(traj.index_bytes(), 0);
        assert!(app.want_plot_window);
        let dcd0_world = [
            app.atoms[0].p[0] + app.origin[0],
            app.atoms[0].p[1] + app.origin[1],
            app.atoms[0].p[2] + app.origin[2],
        ];
        assert!(len(sub(dcd0_world, cif_atom0_world)) < 1e-2);
        let dcd_cell = app.cell.expect("Uracil.dcd must provide unit cell");
        assert!((dcd_cell[0] - 19.532).abs() < 1e-3);
        assert!((dcd_cell[2] - 30.229).abs() < 1e-3);

        let p0_frame0 = app.atoms[0].p;
        app.select_step(43);
        assert_eq!(app.current_step, 43);
        assert!(len(sub(app.atoms[0].p, p0_frame0)) > 1e-4);
        let xyz_out = export::format_xyz(&app.atoms, app.origin);
        assert!(xyz_out.starts_with("837\n"));
        assert!(xyz_out.contains(&format!("{:.8}", app.atoms[0].p[0] + app.origin[0])));

        let (_, _, _, _, info_lines) = app.info_box();
        assert!(info_lines.iter().any(|l| l.contains("Uracil.cif")));
        assert!(info_lines.iter().any(|l| l.contains("Uracil.dcd")));
        assert!(info_lines.iter().any(|l| l.contains("Unit Cell:")));
    }

    #[test]
    fn dcd_app_workflow_requires_preloaded_matching_topology() {
        let mut app = App::new();
        app.open(Path::new("tests/Uracil.dcd"));
        assert!(app.atoms.is_empty());
        assert!(app.trajectory.is_none());
        assert!(app.message.contains("coordinate file"));
        assert!(app.error_prompt.is_some(), "error modal should appear when no coordinate file is loaded");
        app.click();
        assert!(app.error_prompt.is_none(), "clicking should dismiss error modal");

        app.open(Path::new("tests/C2H4.xyz"));
        assert_eq!(app.atoms.len(), 6);
        let prev_p0 = app.atoms[0].p;
        app.open(Path::new("tests/Uracil.dcd"));
        assert!(app.trajectory.is_none());
        assert_eq!(app.atoms.len(), 6);
        assert_eq!(app.atoms[0].p, prev_p0);
        assert!(app.message.contains("Atom count mismatch"));
        assert!(app.error_prompt.is_some(), "error modal should appear on atom count mismatch");
        let err_px = render(&mut app, 600, 400);
        assert!(err_px.iter().any(|&c| c == 0xdc2626), "error modal red border should be rendered");
        app.click();
        assert!(app.error_prompt.is_none());

        let f0: Vec<[f32; 3]> = app.atoms.iter().map(|a| [a.p[0] + app.origin[0], a.p[1] + app.origin[1], a.p[2] + app.origin[2]]).collect();
        let f1: Vec<[f32; 3]> = f0.iter().map(|p| [p[0] + 0.25, p[1], p[2]]).collect();
        let bytes = build_synthetic_dcd(&[f0, f1.clone()], None, false, false, false, None, &[]);
        let tmp_path = std::env::temp_dir().join("cmdview_test_c2h4_match.dcd");
        std::fs::write(&tmp_path, &bytes).unwrap();
        app.open(&tmp_path);
        assert!(app.traj_prompt.is_some());
        app.confirm_traj_prompt();
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(app.trajectory.as_ref().map(Trajectory::len), Some(2));
        assert_eq!(app.atoms[0].s, "C");
        app.select_step(1);
        let exported = export::format_xyz(&app.atoms, app.origin);
        assert!(exported.contains(&format!("{:.6}", f1[0][0])));
    }

    #[test]
    fn xyz_streaming_handles_malformed_tail_cleanly() {
        let mut text = String::new();
        for step in 0..3 {
            text.push_str(&format!("2\nStep {step}\nC 0.0 0.0 0.0\nH 1.0 0.0 {step}.0\n"));
        }
        text.push_str("2\nStep 3\nC 0.0 0.0 0.0\n");
        let tmp_path = std::env::temp_dir().join("cmdview_test_malformed_tail.xyz");
        std::fs::write(&tmp_path, &text).unwrap();
        let mut traj = Trajectory::from_file(&tmp_path).unwrap();
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(traj.len(), 3);
        let mut buf = vec![[0.0f32; 3]; 2];
        let ex2 = traj.load_frame(2, &mut buf).unwrap();
        assert_eq!(ex2.label.as_deref(), Some("Step 2"));
        assert!((buf[1][2] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn spatial_grid_rebuild_pairs_matches_bruteforce() {
        fn brute_pairs(atoms: &[Atom]) -> Vec<(usize, usize)> {
            let mut pairs = Vec::new();
            for i in 0..atoms.len() {
                for j in i + 1..atoms.len() {
                    let (a, b) = (&atoms[i], &atoms[j]);
                    if a.s == "H" && b.s == "H" { continue; }
                    let h = a.s == "H" || b.s == "H";
                    let metal = is_metal(&a.s) || is_metal(&b.s);
                    let tolerance = if !metal { 0.4 } else if h { 0.2 } else { 0.45 };
                    let max = element(&a.s).1 + element(&b.s).1 + tolerance;
                    let d = len(sub(a.p, b.p));
                    if d > 0.4 && d < max { pairs.push((i, j)); }
                }
            }
            pairs
        }

        let mut app = App::new();
        for path in ["tests/Uracil.cif", "tests/ComSO2Cl-StyreneCF3-pos-1.pdb", "tests/Uracil.cif"] {
            app.open(Path::new(path));
            let expected = brute_pairs(&app.atoms);
            assert_eq!(app.pairs, expected, "grid pairs mismatch after switching to {path}");
        }

        let syms = ["C", "H", "O", "N", "Fe"];
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32) / (u32::MAX as f32 / 2.0)
        };
        let mut app = App::new();
        for i in 0..1999 {
            let s = syms[i % syms.len()].to_string();
            let p = [next_f() * 25.0, next_f() * 25.0, next_f() * 25.0];
            app.atoms.push(Atom { s, p });
        }
        app.atoms.push(Atom { s: "C".into(), p: [500.0, -500.0, 500.0] });
        app.rebuild_pairs();
        let expected = brute_pairs(&app.atoms);
        assert_eq!(app.pairs, expected);
    }

    #[test]
    fn plot_decimation_large_trajectory_and_unit_cell_occlusion() {
        let mut app = App::new();
        app.trajectory = Some(Trajectory::synthetic_uniform(100_000));
        app.plot_size = (680, 420);
        app.current_step = 50_000;
        let mut px = vec![0xffffffu32; 680 * 420];
        let mut buf = Buffers::default();
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w: 680, h: 420 };
        app.paint_plot(&mut canvas, 1);
        assert!(px.iter().any(|&c| (c & 255) > (c >> 16 & 255) + 80), "blue trajectory line should be rendered");
        assert!(px.iter().any(|&c| c == 0xf59e0b));

        let plot_r = app.plot_layout(680, 420, 1).plot_r;
        app.plot_mouse = ((plot_r.0 + plot_r.2 / 2) as f32, (plot_r.1 + plot_r.3 / 2) as f32);
        let picked = app.nearest_plot_point(18.0, true).unwrap();
        assert!((picked as i64 - 50_000).abs() <= 1, "expected ~50000, got {picked}");

        let lay = app.plot_layout(680, 420, 1);
        assert_eq!(app.stride(), 1);
        app.plot_mouse = ((lay.stride_plus_r.0 + 4) as f32, (lay.stride_plus_r.1 + 4) as f32);
        assert!(app.click_plot());
        assert_eq!(app.stride(), 2);

        let mut cell_app = load_xyz("1\nLattice=\"4.0 0.0 0.0 0.0 4.0 0.0 0.0 0.0 4.0\"\nO 2.0 2.0 4.0\n");
        assert!(cell_app.cell.is_some());
        cell_app.size = 4.5;
        cell_app.rotate(0.25, 0.2);
        cell_app.axes = false;
        cell_app.show_menu = false;
        cell_app.show_cell = true;
        cell_app.style = Style::Sphere;
        let px_on = render(&mut cell_app, 300, 300);
        assert!(px_on.iter().any(|&c| c == 0x64748b), "unit cell edges should be visible");
        let center_px = px_on[(150 * 300 + 150) as usize];
        assert!((center_px >> 16 & 255) > (center_px & 255) + 40, "front atom must occlude rear unit cell edges");

        cell_app.show_cell = false;
        let px_off = render(&mut cell_app, 300, 300);
        assert!(!px_off.iter().any(|&c| c == 0x64748b), "unit cell edges should disappear when toggled off");
    }

    #[test]
    fn dcd_range_prompt_start_stop_interval_and_cancel() {
        let mut app = App::new();
        app.open(Path::new("tests/Uracil.cif"));
        assert_eq!(app.atoms.len(), 837);

        // 1. Open DCD -> modal appears with defaults (1, 44, 1); Escape cancels without attaching
        app.open(Path::new("tests/Uracil.dcd"));
        assert!(app.traj_prompt.is_some());
        assert_eq!(app.parsed_traj_range(), (1, 44, 1, 44));
        let modal_px = render(&mut app, 600, 420);
        assert!(modal_px.iter().any(|&c| c == 0x2563eb), "Load button should be rendered");
        assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Escape)));
        assert!(app.traj_prompt.is_none());
        assert!(app.trajectory.is_none());

        // 2. Re-open DCD, enter Start=5, Tab, Stop=40, Tab, Interval=5, Enter -> loads 8 frames (5,10,...,40)
        app.open(Path::new("tests/Uracil.dcd"));
        assert!(app.handle_traj_prompt_key(&Key::Character("5".into())));
        assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
        assert!(app.handle_traj_prompt_key(&Key::Character("4".into())));
        assert!(app.handle_traj_prompt_key(&Key::Character("0".into())));
        assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
        assert!(app.handle_traj_prompt_key(&Key::Character("5".into())));
        assert_eq!(app.parsed_traj_range(), (5, 40, 5, 8));
        assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Enter)));
        assert!(app.traj_prompt.is_none());

        let traj = app.trajectory.as_ref().expect("sliced DCD should attach");
        assert_eq!(traj.len(), 8);
        assert_eq!(traj.step(0), 4);  // 0-based frame 4 (1-based #5) with istart=0, nsavc=1
        assert_eq!(traj.step(7), 39); // 0-based frame 39 (1-based #40)
        assert_eq!(app.step_label.as_deref(), Some("DCD #5"));

        // Verify coordinates of sliced frame 0 and 7 match direct DcdReader reads of frames 4 and 39
        let f = std::fs::File::open("tests/Uracil.dcd").unwrap();
        let flen = f.metadata().unwrap().len();
        let mut raw_reader = dcd::DcdReader::open(f, flen).unwrap();
        let mut ref_coords = vec![[0.0f32; 3]; 837];
        raw_reader.read_frame(4, &mut ref_coords).unwrap();
        let got0 = [app.atoms[0].p[0] + app.origin[0], app.atoms[0].p[1] + app.origin[1], app.atoms[0].p[2] + app.origin[2]];
        assert!(len(sub(got0, ref_coords[0])) < 1e-4);

        app.select_step(7);
        assert_eq!(app.step_label.as_deref(), Some("DCD #40"));
        raw_reader.read_frame(39, &mut ref_coords).unwrap();
        let got7 = [app.atoms[0].p[0] + app.origin[0], app.atoms[0].p[1] + app.origin[1], app.atoms[0].p[2] + app.origin[2]];
        assert!(len(sub(got7, ref_coords[0])) < 1e-4);

        let (_, _, _, _, info_lines) = app.info_box();
        assert!(info_lines.iter().any(|l| l.contains("8/44 frames, 5..=40 step 5")));
    }

    #[test]
    fn xyz_and_pdb_trajectories_prompt_for_range_while_single_frame_does_not() {
        // 1. Single-frame XYZ (C2H4.xyz) must NOT trigger the trajectory range modal
        let mut app = App::new();
        app.open(Path::new("tests/C2H4.xyz"));
        assert_eq!(app.atoms.len(), 6);
        assert!(app.traj_prompt.is_none());
        assert!(app.trajectory.is_none());

        // 2. Multi-frame XYZ (tests/traj.xyz: 24 frames) opens range modal; slice 3..=23 step 4 -> 6 frames
        app.open(Path::new("tests/traj.xyz"));
        assert_eq!(app.atoms.len(), 10);
        assert!(app.traj_prompt.is_some());
        assert_eq!(app.parsed_traj_range(), (1, 24, 1, 24));
        assert!(app.handle_traj_prompt_key(&Key::Character("3".into())));
        assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
        assert!(app.handle_traj_prompt_key(&Key::Character("2".into())));
        assert!(app.handle_traj_prompt_key(&Key::Character("3".into())));
        assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
        assert!(app.handle_traj_prompt_key(&Key::Character("4".into())));
        assert_eq!(app.parsed_traj_range(), (3, 23, 4, 6));
        assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Enter)));
        assert!(app.traj_prompt.is_none());
        assert!(app.want_plot_window);
        let traj = app.trajectory.as_ref().expect("sliced XYZ trajectory should attach");
        assert_eq!(traj.program, Program::Xyz);
        assert_eq!(traj.len(), 6);
        assert_eq!(traj.index_bytes(), 6 * std::mem::size_of::<u64>(), "index should shrink to selected frames");
        assert_eq!(app.step_label.as_deref(), Some("Step 2"));
        app.select_step(5);
        assert_eq!(app.step_label.as_deref(), Some("Step 22"));
        let (_, _, _, _, info_lines) = app.info_box();
        assert!(info_lines.iter().any(|l| l.contains("XYZ Trajectory: 6/24 frames, 3..=23 step 4")));

        // 3. Multi-frame PDB (tests/ComSO2Cl-StyreneCF3-pos-1.pdb): cancel keeps frame 0, T reopens prompt
        let mut pdb_app = App::new();
        pdb_app.open(Path::new("tests/ComSO2Cl-StyreneCF3-pos-1.pdb"));
        assert_eq!(pdb_app.atoms.len(), 83);
        assert!(pdb_app.traj_prompt.is_some());
        assert!(pdb_app.handle_traj_prompt_key(&Key::Named(NamedKey::Escape)));
        assert!(pdb_app.traj_prompt.is_none());
        assert!(pdb_app.trajectory.is_none());

        // Pressing T re-opens the PDB range prompt; load 2..=20 step 3 -> 7 frames (Step 1 .. Step 19)
        pdb_app.toggle_energy_plot();
        assert!(pdb_app.traj_prompt.is_some());
        assert!(pdb_app.handle_traj_prompt_key(&Key::Character("2".into())));
        assert!(pdb_app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
        assert!(pdb_app.handle_traj_prompt_key(&Key::Character("2".into())));
        assert!(pdb_app.handle_traj_prompt_key(&Key::Character("0".into())));
        assert!(pdb_app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
        assert!(pdb_app.handle_traj_prompt_key(&Key::Character("3".into())));
        assert_eq!(pdb_app.parsed_traj_range(), (2, 20, 3, 7));
        assert!(pdb_app.handle_traj_prompt_key(&Key::Named(NamedKey::Enter)));
        assert!(pdb_app.traj_prompt.is_none());
        let ptraj = pdb_app.trajectory.as_ref().expect("sliced PDB trajectory should attach");
        assert_eq!(ptraj.program, Program::Pdb);
        assert_eq!(ptraj.len(), 7);
        assert_eq!(ptraj.index_bytes(), 7 * std::mem::size_of::<u64>());
        assert_eq!(pdb_app.step_label.as_deref(), Some("Step 1"));
        pdb_app.select_step(6);
        assert_eq!(pdb_app.step_label.as_deref(), Some("Step 19"));
    }
}
