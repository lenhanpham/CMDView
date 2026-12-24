//! Bộ dựng hình phần mềm 3D/2D thuần CPU với bộ đệm độ sâu theo từng điểm ảnh.

pub(crate) mod color;
pub(crate) mod font;
pub(crate) mod mesh_raster;
mod primitives2d;
mod primitives3d;

use color::{add_rgb, lerp, scale_rgb};

/// Bộ đệm độ sâu và lớp viền bán trong suốt phía trước (tái sử dụng giữa các khung hình)
#[derive(Default)]
pub(crate) struct Buffers {
    pub(crate) z: Vec<f32>,
    fg_px: Vec<u32>,
    fg_cov: Vec<u8>,
    fg_z: Vec<f32>,
    // Lazy volumetric surface buffers (allocated only when surfaces are drawn)
    pub(crate) sf_z: Vec<f32>,
    pub(crate) sf_px: Vec<u32>,
    pub(crate) sf_a: Vec<u8>,
    pub(crate) sf_id: Vec<u16>,
    pub(crate) sf_active: bool,
}

impl Buffers {
    pub(crate) fn reset(&mut self, len: usize) {
        if self.z.len() != len {
            self.z.resize(len, f32::NEG_INFINITY);
            self.fg_px.resize(len, 0);
            self.fg_cov.resize(len, 0);
            self.fg_z.resize(len, f32::NEG_INFINITY);
        }
        self.z.fill(f32::NEG_INFINITY);
        self.fg_cov.fill(0);
        self.sf_active = false;
    }

    pub(crate) fn reset_surface(&mut self) {
        let len = self.z.len();
        if self.sf_z.len() != len {
            self.sf_z.resize(len, f32::NEG_INFINITY);
            self.sf_px.resize(len, 0);
            self.sf_a.resize(len, 0);
            self.sf_id.resize(len, 0);
        } else {
            self.sf_z.fill(f32::NEG_INFINITY);
            self.sf_px.fill(0);
            self.sf_a.fill(0);
            self.sf_id.fill(0);
        }
        self.sf_active = true;
    }
}

/// Vẽ 3D theo độ sâu tại từng điểm ảnh (z lớn hơn = gần người nhìn hơn).
/// Lớp đặc gần nhất nằm trong `px`/`z`, lớp viền bán trong suốt phía trước nằm trong `fg_*` để khử răng cưa.
pub(crate) struct Canvas<'a> {
    pub(crate) px: &'a mut [u32],
    pub(crate) buf: &'a mut Buffers,
    pub(crate) w: i32,
    pub(crate) h: i32,
}

impl Canvas<'_> {
    pub(crate) fn set(&mut self, x: i32, y: i32, color: u32) {
        if x >= 0 && y >= 0 && x < self.w && y < self.h {
            self.px[(y * self.w + x) as usize] = color;
        }
    }

    /// Ghi một điểm ảnh 3D với độ sâu `z`, độ phủ `cover` và vùng giao cắt mượt `soft_z`
    pub(crate) fn plot(&mut self, x: i32, y: i32, z: f32, color: u32, cover: f32, soft_z: f32) {
        let i = (y * self.w + x) as usize;
        let bg_z = self.buf.z[i];
        let z_cov = if soft_z > 0.0 && bg_z.is_finite() {
            let dz = z - bg_z;
            if dz <= -soft_z {
                return;
            }
            if dz >= soft_z {
                1.0
            } else {
                (dz / (2.0 * soft_z) + 0.5).clamp(0.0, 1.0)
            }
        } else {
            if z <= bg_z {
                return;
            }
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
        if a == 0 {
            return;
        }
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
            if add == 0 {
                return;
            }
            self.buf.fg_px[i] = add_rgb(self.buf.fg_px[i], scale_rgb(color, add));
            self.buf.fg_cov[i] = (old_cov + add).min(255) as u8;
        }
    }

    /// Ghép lớp viền khử răng cưa lên lớp nền 3D đã vẽ
    pub(crate) fn resolve(&mut self) {
        for i in 0..self.px.len() {
            let cov = self.buf.fg_cov[i] as u32;
            if cov == 0 {
                continue;
            }
            self.px[i] = add_rgb(self.buf.fg_px[i], scale_rgb(self.px[i], 255 - cov));
        }
    }
}
