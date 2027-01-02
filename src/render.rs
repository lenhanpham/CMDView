//! Bộ dựng hình phần mềm 3D/2D thuần CPU với bộ đệm độ sâu theo từng điểm ảnh.

pub(crate) mod camera;
pub(crate) mod color;
pub(crate) mod cpu;
pub(crate) mod cpu_shading;
pub(crate) mod font;
#[cfg(feature = "gpu")]
pub(crate) mod gpu;
pub(crate) mod material;
pub(crate) mod mesh_raster;
mod primitives2d;
mod primitives3d;
pub(crate) mod raytrace;
pub(crate) mod scene;

pub(crate) use primitives3d::{prepare_text_on_ball, AtomPbrSpec, CylPbrSpec, PreparedLabel};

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
    // Lazy 4-layer per-pixel depth-sorted k-buffer for order-independent `AllLayers` surfaces
    pub(crate) oit_n: Vec<u8>,
    pub(crate) oit_z: Vec<[f32; 4]>,
    pub(crate) oit_px: Vec<[u32; 4]>,
    pub(crate) oit_a: Vec<[u8; 4]>,
    pub(crate) oit_front_z: Vec<f32>,
    pub(crate) oit_active: bool,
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
        self.oit_active = false;
    }

    #[cfg(test)]
    pub(crate) fn reset_surface(&mut self) {
        self.reset_surface_with_oit(true);
    }

    pub(crate) fn reset_surface_with_oit(&mut self, need_oit: bool) {
        let len = self.z.len();
        if self.sf_z.len() != len {
            self.sf_z.resize(len, f32::NEG_INFINITY);
            self.sf_px.resize(len, 0);
            self.sf_a.resize(len, 0);
            self.sf_id.resize(len, 0);
        }
        self.sf_z.fill(f32::NEG_INFINITY);
        self.sf_px.fill(0);
        self.sf_a.fill(0);
        self.sf_id.fill(0);
        self.sf_active = true;
        if need_oit {
            if self.oit_n.len() != len {
                self.oit_n.resize(len, 0);
                self.oit_z.resize(len, [f32::NEG_INFINITY; 4]);
                self.oit_px.resize(len, [0; 4]);
                self.oit_a.resize(len, [0; 4]);
                self.oit_front_z.resize(len, f32::NEG_INFINITY);
            }
            self.oit_n.fill(0);
            self.oit_active = true;
        } else {
            self.oit_active = false;
            if self.oit_z.capacity() > 0 {
                self.oit_n = Vec::new();
                self.oit_z = Vec::new();
                self.oit_px = Vec::new();
                self.oit_a = Vec::new();
                self.oit_front_z = Vec::new();
            }
        }
    }
}

/// Horizontal strip `[y0..y1)` of a `Canvas` owning disjoint mutable row slices for lock-free parallelism.
pub(crate) struct Band<'a> {
    pub(crate) px: &'a mut [u32],
    pub(crate) z: &'a mut [f32],
    pub(crate) fg_px: &'a mut [u32],
    pub(crate) fg_cov: &'a mut [u8],
    pub(crate) fg_z: &'a mut [f32],
    pub(crate) sf_z: &'a mut [f32],
    pub(crate) sf_px: &'a mut [u32],
    pub(crate) sf_a: &'a mut [u8],
    pub(crate) sf_id: &'a mut [u16],
    pub(crate) sf_active: bool,
    pub(crate) oit_n: &'a mut [u8],
    pub(crate) oit_z: &'a mut [[f32; 4]],
    pub(crate) oit_px: &'a mut [[u32; 4]],
    pub(crate) oit_a: &'a mut [[u8; 4]],
    pub(crate) oit_front_z: &'a mut [f32],
    pub(crate) oit_active: bool,
    pub(crate) band_idx: usize,
    pub(crate) w: i32,
    pub(crate) y0: i32,
    pub(crate) y1: i32,
}

impl Band<'_> {
    #[inline]
    pub(crate) fn idx(&self, x: i32, y: i32) -> usize {
        ((y - self.y0) * self.w + x) as usize
    }

    /// Ghi một điểm ảnh 3D với độ sâu `z`, độ phủ `cover` và vùng giao cắt mượt `soft_z`
    #[inline]
    pub(crate) fn plot(&mut self, x: i32, y: i32, z: f32, color: u32, cover: f32, soft_z: f32) {
        let i = self.idx(x, y);
        let bg_z = self.z[i];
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
                self.z[i] = z;
                if self.fg_cov[i] > 0 && z >= self.fg_z[i] {
                    self.fg_cov[i] = 0;
                }
            } else {
                self.px[i] = lerp(self.px[i], color, z_cov);
                if z > bg_z {
                    self.z[i] = z;
                    if self.fg_cov[i] > 0 && z >= self.fg_z[i] {
                        self.fg_cov[i] = 0;
                    }
                }
            }
            return;
        }

        let a = ((cover * z_cov).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
        if a == 0 {
            return;
        }
        let old_cov = self.fg_cov[i] as u32;
        if old_cov == 0 {
            self.fg_px[i] = scale_rgb(color, a);
            self.fg_cov[i] = a as u8;
            self.fg_z[i] = z;
        } else if z > self.fg_z[i] {
            // Viền mới nằm phía trước viền cũ: new OVER old
            let keep = 255 - a;
            self.fg_px[i] = add_rgb(scale_rgb(color, a), scale_rgb(self.fg_px[i], keep));
            self.fg_cov[i] = (a + (old_cov * keep + 127) / 255).min(255) as u8;
            self.fg_z[i] = z;
        } else {
            // Viền mới nằm phía sau viền cũ: new UNDER old
            let add = (a * (255 - old_cov) + 127) / 255;
            if add == 0 {
                return;
            }
            self.fg_px[i] = add_rgb(self.fg_px[i], scale_rgb(color, add));
            self.fg_cov[i] = (old_cov + add).min(255) as u8;
        }
    }

    /// Ghép lớp viền khử răng cưa lên lớp nền 3D đã vẽ trong dải hàng hiện tại
    pub(crate) fn resolve(&mut self) {
        for i in 0..self.px.len() {
            let cov = self.fg_cov[i] as u32;
            if cov == 0 {
                continue;
            }
            self.px[i] = add_rgb(self.fg_px[i], scale_rgb(self.px[i], 255 - cov));
        }
    }

    /// Resolve any per-pixel 4-layer `AllLayers` k-buffer stacks into `sf_px`/`sf_a` before outlines or final compositing.
    pub(crate) fn resolve_oit_layer(&mut self) {
        if !self.sf_active || !self.oit_active {
            return;
        }
        for i in 0..self.oit_n.len() {
            let n = self.oit_n[i] as usize;
            if n == 0 {
                continue;
            }
            self.oit_n[i] = 0;
            let zs = &self.oit_z[i];
            let ps = &self.oit_px[i];
            let as_ = &self.oit_a[i];

            // If a FrontLayer surface also wrote to `sf_a[i]`, fold it at its dedicated `oit_front_z[i]` depth.
            let front_extra = if self.sf_a[i] > 0 {
                Some((self.oit_front_z[i], self.sf_px[i], self.sf_a[i]))
            } else {
                None
            };

            let mut stack_p = [0u32; 5];
            let mut stack_a = [0u8; 5];
            let mut total = 0usize;
            let mut inserted_extra = front_extra.is_none();
            for k in 0..n {
                if !inserted_extra
                    && let Some((ez, ep, ea)) = front_extra
                    && ez >= zs[k]
                {
                    stack_p[total] = ep;
                    stack_a[total] = ea;
                    total += 1;
                    inserted_extra = true;
                }
                stack_p[total] = ps[k];
                stack_a[total] = as_[k];
                total += 1;
            }
            if !inserted_extra
                && let Some((_, ep, ea)) = front_extra
            {
                stack_p[total] = ep;
                stack_a[total] = ea;
                total += 1;
            }

            let mut acc_px = stack_p[total - 1];
            let mut acc_a = stack_a[total - 1] as u32;
            for k in (0..total - 1).rev() {
                let fg_px = stack_p[k];
                let fg_a = stack_a[k] as u32;
                let keep = 255 - fg_a;
                acc_px = add_rgb(fg_px, scale_rgb(acc_px, keep));
                acc_a = (fg_a + (acc_a * keep + 127) / 255).min(255);
            }
            self.sf_px[i] = acc_px;
            self.sf_a[i] = acc_a as u8;
        }
    }

    /// Composite the transparent surface layer (`sf_px` premultiplied by `sf_a`) onto `px` for this band.
    pub(crate) fn composite_surface_layer(&mut self) {
        if !self.sf_active {
            return;
        }
        self.resolve_oit_layer();
        for i in 0..self.px.len() {
            let a = self.sf_a[i] as u32;
            if a == 0 {
                continue;
            }
            if a >= 255 {
                self.px[i] = self.sf_px[i];
            } else {
                self.px[i] = add_rgb(self.sf_px[i], scale_rgb(self.px[i], 255 - a));
            }
        }
    }
}

/// Compute exact `[y0, y1)` horizontal band row intervals matching `Canvas::par_bands`.
pub(crate) fn band_row_ranges(h: i32, num_bands: usize) -> Vec<(i32, i32)> {
    if h <= 0 {
        return Vec::new();
    }
    let n = num_bands.min(h as usize).max(1);
    let mut out = Vec::with_capacity(n);
    let mut y_cur = 0i32;
    for bi in 0..n {
        let y_next = (((bi + 1) * h as usize) / n) as i32;
        if y_next > y_cur {
            out.push((y_cur, y_next));
        }
        y_cur = y_next;
    }
    out
}

/// Choose an effective horizontal band count for CPU rasterization.
pub(crate) fn recommended_bands(h: i32, workload: usize) -> usize {
    if h < 64 || workload < 64 {
        return 1;
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(16);
    let max_by_rows = (h / 16).max(1) as usize;
    threads.min(max_by_rows).max(1)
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

    /// Borrow the entire canvas as a single horizontal `Band`.
    #[inline]
    pub(crate) fn as_band_mut(&mut self) -> Band<'_> {
        let sf_active = self.buf.sf_active;
        let oit_active = sf_active && self.buf.oit_active;
        Band {
            px: self.px,
            z: &mut self.buf.z,
            fg_px: &mut self.buf.fg_px,
            fg_cov: &mut self.buf.fg_cov,
            fg_z: &mut self.buf.fg_z,
            sf_z: if sf_active { &mut self.buf.sf_z } else { &mut [] },
            sf_px: if sf_active { &mut self.buf.sf_px } else { &mut [] },
            sf_a: if sf_active { &mut self.buf.sf_a } else { &mut [] },
            sf_id: if sf_active { &mut self.buf.sf_id } else { &mut [] },
            sf_active,
            oit_n: if oit_active { &mut self.buf.oit_n } else { &mut [] },
            oit_z: if oit_active { &mut self.buf.oit_z } else { &mut [] },
            oit_px: if oit_active { &mut self.buf.oit_px } else { &mut [] },
            oit_a: if oit_active { &mut self.buf.oit_a } else { &mut [] },
            oit_front_z: if oit_active { &mut self.buf.oit_front_z } else { &mut [] },
            oit_active,
            band_idx: 0,
            w: self.w,
            y0: 0,
            y1: self.h,
        }
    }

    /// Execute `f` in parallel over `num_bands` disjoint horizontal bands `[y0..y1)`.
    pub(crate) fn par_bands<F>(&mut self, num_bands: usize, f: F)
    where
        F: Fn(&mut Band<'_>) + Sync,
    {
        let ranges = band_row_ranges(self.h, num_bands);
        if ranges.len() <= 1 || self.w <= 0 || self.h <= 0 {
            let mut band = self.as_band_mut();
            f(&mut band);
            return;
        }
        let w = self.w;
        let w_us = w as usize;
        let sf_active = self.buf.sf_active;
        let oit_active = sf_active && self.buf.oit_active;

        let mut px_rem = &mut *self.px;
        let mut z_rem = &mut self.buf.z[..];
        let mut fg_px_rem = &mut self.buf.fg_px[..];
        let mut fg_cov_rem = &mut self.buf.fg_cov[..];
        let mut fg_z_rem = &mut self.buf.fg_z[..];
        let mut sf_z_rem = if sf_active { &mut self.buf.sf_z[..] } else { &mut [][..] };
        let mut sf_px_rem = if sf_active { &mut self.buf.sf_px[..] } else { &mut [][..] };
        let mut sf_a_rem = if sf_active { &mut self.buf.sf_a[..] } else { &mut [][..] };
        let mut sf_id_rem = if sf_active { &mut self.buf.sf_id[..] } else { &mut [][..] };
        let mut oit_n_rem = if oit_active { &mut self.buf.oit_n[..] } else { &mut [][..] };
        let mut oit_z_rem = if oit_active { &mut self.buf.oit_z[..] } else { &mut [][..] };
        let mut oit_px_rem = if oit_active { &mut self.buf.oit_px[..] } else { &mut [][..] };
        let mut oit_a_rem = if oit_active { &mut self.buf.oit_a[..] } else { &mut [][..] };
        let mut oit_fz_rem = if oit_active { &mut self.buf.oit_front_z[..] } else { &mut [][..] };

        let mut bands: Vec<Band<'_>> = Vec::with_capacity(ranges.len());
        for (band_idx, (y_cur, y_next)) in ranges.into_iter().enumerate() {
            let rows = (y_next - y_cur) as usize;
            let elems = rows * w_us;
            let (px_b, px_r) = px_rem.split_at_mut(elems);
            px_rem = px_r;
            let (z_b, z_r) = z_rem.split_at_mut(elems);
            z_rem = z_r;
            let (fg_px_b, fg_px_r) = fg_px_rem.split_at_mut(elems);
            fg_px_rem = fg_px_r;
            let (fg_cov_b, fg_cov_r) = fg_cov_rem.split_at_mut(elems);
            fg_cov_rem = fg_cov_r;
            let (fg_z_b, fg_z_r) = fg_z_rem.split_at_mut(elems);
            fg_z_rem = fg_z_r;
            let (sf_z_b, sf_px_b, sf_a_b, sf_id_b) = if sf_active {
                let (a, ar) = sf_z_rem.split_at_mut(elems);
                sf_z_rem = ar;
                let (b, br) = sf_px_rem.split_at_mut(elems);
                sf_px_rem = br;
                let (c, cr) = sf_a_rem.split_at_mut(elems);
                sf_a_rem = cr;
                let (d, dr) = sf_id_rem.split_at_mut(elems);
                sf_id_rem = dr;
                (a, b, c, d)
            } else {
                (&mut [][..], &mut [][..], &mut [][..], &mut [][..])
            };
            let (oit_n_b, oit_z_b, oit_px_b, oit_a_b, oit_fz_b) = if oit_active {
                let (a, ar) = oit_n_rem.split_at_mut(elems);
                oit_n_rem = ar;
                let (b, br) = oit_z_rem.split_at_mut(elems);
                oit_z_rem = br;
                let (c, cr) = oit_px_rem.split_at_mut(elems);
                oit_px_rem = cr;
                let (d, dr) = oit_a_rem.split_at_mut(elems);
                oit_a_rem = dr;
                let (e, er) = oit_fz_rem.split_at_mut(elems);
                oit_fz_rem = er;
                (a, b, c, d, e)
            } else {
                (&mut [][..], &mut [][..], &mut [][..], &mut [][..], &mut [][..])
            };
            bands.push(Band {
                px: px_b,
                z: z_b,
                fg_px: fg_px_b,
                fg_cov: fg_cov_b,
                fg_z: fg_z_b,
                sf_z: sf_z_b,
                sf_px: sf_px_b,
                sf_a: sf_a_b,
                sf_id: sf_id_b,
                sf_active,
                oit_n: oit_n_b,
                oit_z: oit_z_b,
                oit_px: oit_px_b,
                oit_a: oit_a_b,
                oit_front_z: oit_fz_b,
                oit_active,
                band_idx,
                w,
                y0: y_cur,
                y1: y_next,
            });
        }

        let f_ref = &f;
        std::thread::scope(|s| {
            for band in bands.iter_mut() {
                s.spawn(move || f_ref(band));
            }
        });
    }

    /// Ghi một điểm ảnh 3D với độ sâu `z`, độ phủ `cover` và vùng giao cắt mượt `soft_z`
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn plot(&mut self, x: i32, y: i32, z: f32, color: u32, cover: f32, soft_z: f32) {
        self.as_band_mut().plot(x, y, z, color, cover, soft_z);
    }

    /// Ghép lớp viền khử răng cưa lên lớp nền 3D đã vẽ
    #[cfg(test)]
    pub(crate) fn resolve(&mut self) {
        self.as_band_mut().resolve();
    }
}
