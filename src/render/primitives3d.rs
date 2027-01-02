//! Các hình khối 3D kiểm tra độ sâu: hình cầu, hình trụ, đoạn thẳng 3D và nhãn trên mặt cầu.

use super::color::{lerp, shade};
use super::Band;
#[cfg(test)]
use super::Canvas;
use font8x8::UnicodeFonts;

/// Optional PBR shading inputs for a 3D atom sphere.
#[derive(Clone, Copy)]
pub(crate) struct AtomPbrSpec<'a> {
    pub(crate) ctx: &'a super::cpu_shading::CpuLightContext,
    pub(crate) mat_id: u16,
    pub(crate) world_center: [f32; 3],
    pub(crate) r_world: f32,
}

/// Optional PBR shading inputs for a 3D bond/arrow cylinder.
#[derive(Clone, Copy)]
pub(crate) struct CylPbrSpec<'a> {
    pub(crate) ctx: &'a super::cpu_shading::CpuLightContext,
    pub(crate) mat_id: u16,
    pub(crate) a_world: [f32; 3],
    pub(crate) b_world: [f32; 3],
    pub(crate) r_world: f32,
}

/// Pre-laid-out atom label ready for lock-free band-parallel rasterization.
pub(crate) enum PreparedLabel {
    Ttf {
        glyphs: Vec<(f32, super::font::RasterGlyph)>,
        ox: i32,
        oy: i32,
        color: u32,
        cx: f32,
        cy: f32,
        cz: f32,
        r2: f32,
        y_min: i32,
        y_max: i32,
    },
    Bitmap8x8 {
        text: String,
        s: i32,
        x: i32,
        y: i32,
        color: u32,
        cx: f32,
        cy: f32,
        cz: f32,
        r2: f32,
        y_min: i32,
        y_max: i32,
    },
}

/// Perform TrueType glyph lookup & centering once (outside parallel band workers).
pub(crate) fn prepare_text_on_ball(
    text: &str,
    color: u32,
    label_r: f32,
    cx: f32,
    cy: f32,
    cz: f32,
    r: f32,
) -> Option<PreparedLabel> {
    if text.is_empty() || label_r < 2.5 {
        return None;
    }
    let r2 = r * r;
    let ref_px = 20.0f32;
    let w_ref = super::font::measure_text(text, ref_px, true).max(1.0);
    let h_ref = super::font::cap_height(ref_px, true).max(1.0);
    let half_diag_ref = (0.5 * w_ref).hypot(0.5 * h_ref);
    let by_diag = (0.80 * label_r) / half_diag_ref;
    let by_height = (0.95 * label_r) / h_ref;
    let px_size = (ref_px * by_diag.min(by_height)).min(300.0);
    if px_size < 3.0 {
        return None;
    }
    if let Some(glyphs) = super::font::layout_glyphs(text, px_size, true) {
        let (mut min_x, mut max_x) = (i32::MAX, i32::MIN);
        let (mut min_y, mut max_y) = (i32::MAX, i32::MIN);
        let thresh = if px_size < 7.0 { 48u8 } else { 128u8 };
        for (gx, g) in &glyphs {
            if g.w <= 0 || g.h <= 0 {
                continue;
            }
            let x0 = gx.round() as i32 + g.xmin;
            let y0 = g.ymin;
            for row in 0..g.h {
                let ro = (row * g.w) as usize;
                for col in 0..g.w {
                    if g.alpha[ro + col as usize] >= thresh {
                        min_x = min_x.min(x0 + col);
                        max_x = max_x.max(x0 + col);
                        min_y = min_y.min(y0 + row);
                        max_y = max_y.max(y0 + row);
                    }
                }
            }
        }
        if min_x > max_x || min_y > max_y {
            return None;
        }
        let ox = (cx - 0.5 * (min_x + max_x) as f32).round() as i32;
        let oy = (cy - 0.5 * (min_y + max_y) as f32).round() as i32;
        let (mut y_min, mut y_max) = (i32::MAX, i32::MIN);
        for (_, g) in &glyphs {
            if g.w <= 0 || g.h <= 0 {
                continue;
            }
            y_min = y_min.min(oy + g.ymin);
            y_max = y_max.max(oy + g.ymin + g.h);
        }
        if y_min >= y_max {
            return None;
        }
        return Some(PreparedLabel::Ttf {
            glyphs,
            ox,
            oy,
            color,
            cx,
            cy,
            cz,
            r2,
            y_min,
            y_max,
        });
    }
    let s = (px_size / 8.0).round().max(1.0) as i32;
    let text_w = (text.chars().count() as f32 * 8.0 - 1.0).max(0.0) * s as f32;
    let text_h = 7.0 * s as f32;
    let x = (cx - text_w * 0.5).round() as i32;
    let y = (cy - text_h * 0.5).round() as i32;
    Some(PreparedLabel::Bitmap8x8 {
        text: text.to_string(),
        s,
        x,
        y,
        color,
        cx,
        cy,
        cz,
        r2,
        y_min: y,
        y_max: y + 8 * s,
    })
}

impl Band<'_> {
    /// Hình cầu 3D trong dải hàng `[y0..y1)`: tính độ sâu mặt trước z = cz + sqrt(r² - d²) tại từng điểm ảnh
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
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
        self.ball_shaded(x, y, z, r, 1.0, color, picked, outlined, rim_scale, None);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ball_shaded(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        r: f32,
        z_scale: f32,
        color: u32,
        picked: bool,
        outlined: bool,
        rim_scale: f32,
        pbr: Option<AtomPbrSpec<'_>>,
    ) {
        if r < 1e-3 {
            return;
        }
        let top = ((y - r - 1.0) as i32).max(self.y0);
        let bottom = ((y + r + 2.0) as i32).min(self.y1);
        if top >= bottom {
            return;
        }
        if x + r + 1.0 < 0.0 || x - r - 1.0 >= self.w as f32 {
            return;
        }
        let rim = if picked {
            3.0 * rim_scale
        } else if outlined && pbr.is_none() {
            1.2 * rim_scale
        } else {
            0.0
        };
        let r2 = r * r;
        let r_outer = r + 0.5;
        let r_outer2 = r_outer * r_outer;
        let soft_z = (r * z_scale * 0.25).min(0.5);
        let z_front_bound = z + r * z_scale;
        let inv_r = 1.0 / r.max(1e-4);
        let y_off = self.y0;
        let w_us = self.w as usize;
        for py in top..bottom {
            let dy = py as f32 + 0.5 - y;
            let span = ((r + 1.0).powi(2) - dy * dy).max(0.0).sqrt();
            let row_base = (py - y_off) as usize * w_us;
            for px in ((x - span) as i32).max(0)..((x + span + 1.0) as i32).min(self.w) {
                let dx = px as f32 + 0.5 - x;
                let d2 = dx * dx + dy * dy;
                if d2 >= r_outer2 {
                    continue;
                }
                let i = row_base + px as usize;
                let z_thresh = self.z[i] - soft_z;
                if z_front_bound <= z_thresh {
                    continue;
                }
                let d = d2.sqrt();
                let cover = r - d + 0.5;
                if cover <= 0.0 {
                    continue;
                }
                let pz = z + (r2 - d2).max(0.0).sqrt() * z_scale;
                if pz <= z_thresh {
                    continue;
                }
                let mut c = if let Some(spec) = pbr {
                    let nx = (dx * inv_r).clamp(-1.0, 1.0);
                    let ny = (-dy * inv_r).clamp(-1.0, 1.0);
                    let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
                    let n_view = [nx, ny, nz];
                    let n_world = spec.ctx.view_to_world_dir(n_view);
                    let p_world = [
                        spec.world_center[0] + n_world[0] * spec.r_world,
                        spec.world_center[1] + n_world[1] * spec.r_world,
                        spec.world_center[2] + n_world[2] * spec.r_world,
                    ];
                    super::cpu_shading::shade_pbr_point(
                        spec.ctx,
                        spec.mat_id,
                        color,
                        n_view,
                        p_world,
                    )
                } else {
                    let (hx, hy) = (dx * inv_r + 0.35, dy * inv_r + 0.35);
                    let light = hx * hx + hy * hy;
                    let gloss = (1.0 - light * 6.0).max(0.0);
                    shade(color, (1.25 - 0.4 * light).max(0.55) + 0.5 * gloss * gloss)
                };
                if rim > 0.0 {
                    let edge = (d - (r - rim) + 0.5).clamp(0.0, 1.0);
                    if edge > 0.0 {
                        let rim_color = if picked { 0xf59e0b } else { shade(color, 0.45) };
                        c = lerp(c, rim_color, edge);
                    }
                }
                self.plot(px, py, pz, c, cover, soft_z);
            }
        }
    }

    /// Liên kết dạng hình trụ 3D từ `a` tới `b` trong dải hàng `[y0..y1)`
    #[cfg(test)]
    pub(crate) fn cylinder(&mut self, a: [f32; 3], b: [f32; 3], width: f32, color_a: u32, color_b: u32) {
        self.cylinder_shaded(a, b, width, 1.0, color_a, color_b, None);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cylinder_shaded(
        &mut self,
        a: [f32; 3],
        b: [f32; 3],
        width: f32,
        z_scale: f32,
        color_a: u32,
        color_b: u32,
        pbr: Option<CylPbrSpec<'_>>,
    ) {
        let half = width * 0.5;
        let reach = half + 1.0;
        let top = ((a[1].min(b[1]) - reach) as i32).max(self.y0);
        let bottom = ((a[1].max(b[1]) + reach + 1.0) as i32).min(self.y1);
        if top >= bottom {
            return;
        }
        if a[0].max(b[0]) + reach < 0.0 || a[0].min(b[0]) - reach >= self.w as f32 {
            return;
        }
        let zs = z_scale.max(1e-4);
        let inv_zs = 1.0 / zs;
        let az_loc = a[2] * inv_zs;
        let bz_loc = b[2] * inv_zs;
        let (dx, dy, dz) = (b[0] - a[0], b[1] - a[1], bz_loc - az_loc);
        let length = (dx * dx + dy * dy + dz * dz).sqrt();
        if length < 1e-5 {
            return;
        }
        let (ux, uy, uz) = (dx / length, dy / length, dz / length);
        let uxy2 = ux * ux + uy * uy;
        let uxy = uxy2.sqrt();
        let half2 = half * half;
        let soft_z = (half * zs * 0.5).min(0.5);
        let mid = length * 0.5;
        let z_upper = a[2].max(b[2]) + half * zs;
        let y_off = self.y0;
        let w_us = self.w as usize;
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
            let row_base = (py - y_off) as usize * w_us;
            for px in left..right {
                let i = row_base + px as usize;
                let z_thresh = self.z[i] - soft_z;
                if z_upper <= z_thresh {
                    continue;
                }
                let x = px as f32 + 0.5;
                let (qx, qy) = (x - a[0], y - a[1]);
                let (pz, s_hit, signed_perp, d_perp, cover, is_cap) = if uxy > 1e-4 {
                    let signed_perp = (qx * uy - qy * ux) / uxy;
                    let d_perp = signed_perp.abs();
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
                        (
                            (az_loc + qz) * zs,
                            s_xy + qz * uz,
                            signed_perp,
                            d_perp,
                            cover_side.min(cover_end),
                            p_max < c_max,
                        )
                    } else {
                        let cover_end = s_xy.min(length - s_xy) + 0.5;
                        if cover_end <= 0.0 {
                            continue;
                        }
                        ((az_loc + c_max) * zs, s_xy, signed_perp, d_perp, cover_side.min(cover_end), false)
                    }
                } else {
                    let d_perp = qx.hypot(qy);
                    let cover = half - d_perp + 0.5;
                    if cover <= 0.0 {
                        continue;
                    }
                    let (pz, s_hit) = if b[2] >= a[2] { (b[2], length) } else { (a[2], 0.0) };
                    (pz, s_hit, 0.0, d_perp, cover, true)
                };

                if pz <= z_thresh {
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
                let shaded = if let Some(spec) = pbr {
                    let n_view = if !is_cap && uxy > 1e-4 {
                        let perp_sx = uy / uxy;
                        let perp_sy = -ux / uxy;
                        let radial_frac = (signed_perp / half.max(1e-4)).clamp(-1.0, 1.0);
                        let out_z = (1.0 - radial_frac * radial_frac).max(0.0).sqrt();
                        let n_xy_x = perp_sx * radial_frac;
                        let n_xy_y = -perp_sy * radial_frac;
                        let u_view = [ux, -uy, uz];
                        let n_raw = [n_xy_x, n_xy_y, out_z];
                        let proj =
                            n_raw[0] * u_view[0] + n_raw[1] * u_view[1] + n_raw[2] * u_view[2];
                        let mut nv = super::material::normalize3([
                            n_raw[0] - u_view[0] * proj,
                            n_raw[1] - u_view[1] * proj,
                            n_raw[2] - u_view[2] * proj,
                        ]);
                        if nv[2] < 0.0 {
                            nv = [-nv[0], -nv[1], -nv[2]];
                        }
                        nv
                    } else {
                        [0.0, 0.0, 1.0]
                    };
                    let t_axial = (s_hit / length).clamp(0.0, 1.0);
                    let n_world = spec.ctx.view_to_world_dir(n_view);
                    let p_world = [
                        spec.a_world[0]
                            + (spec.b_world[0] - spec.a_world[0]) * t_axial
                            + n_world[0] * spec.r_world,
                        spec.a_world[1]
                            + (spec.b_world[1] - spec.a_world[1]) * t_axial
                            + n_world[1] * spec.r_world,
                        spec.a_world[2]
                            + (spec.b_world[2] - spec.a_world[2]) * t_axial
                            + n_world[2] * spec.r_world,
                    ];
                    super::cpu_shading::shade_pbr_point(
                        spec.ctx,
                        spec.mat_id,
                        base,
                        n_view,
                        p_world,
                    )
                } else if is_cap {
                    shade(base, 0.9)
                } else {
                    let across = (d_perp / half).min(1.0);
                    shade(base, 1.15 - 0.55 * across * across)
                };
                self.plot(px, py, pz, shaded, cover, soft_z);
            }
        }
    }

    /// Đoạn thẳng 3D khử răng cưa theo bộ đệm độ sâu trong dải hàng `[y0..y1)`
    pub(crate) fn line_3d(&mut self, a: [f32; 3], b: [f32; 3], width: f32, color: u32) {
        let half = width * 0.5;
        let reach = half + 1.0;
        let top = ((a[1].min(b[1]) - reach) as i32).max(self.y0);
        let bottom = ((a[1].max(b[1]) + reach + 1.0) as i32).min(self.y1);
        if top >= bottom {
            return;
        }
        if a[0].max(b[0]) + reach < 0.0 || a[0].min(b[0]) - reach >= self.w as f32 {
            return;
        }
        let (dx, dy, dz) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        let l2 = dx * dx + dy * dy;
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

    /// Rasterize a pre-laid-out label onto the sphere front inside `[y0..y1)`.
    pub(crate) fn draw_prepared_label(&mut self, lbl: &PreparedLabel) {
        match lbl {
            PreparedLabel::Ttf {
                glyphs,
                ox,
                oy,
                color,
                cx,
                cy,
                cz,
                r2,
                y_min,
                y_max,
            } => {
                if *y_max <= self.y0 || *y_min >= self.y1 {
                    return;
                }
                for (gx, g) in glyphs {
                    if g.w <= 0 || g.h <= 0 {
                        continue;
                    }
                    let x0 = *ox + gx.round() as i32 + g.xmin;
                    let y0 = *oy + g.ymin;
                    let row_start = (self.y0 - y0).max(0);
                    let row_end = (self.y1 - y0).min(g.h);
                    if row_start >= row_end {
                        continue;
                    }
                    for row in row_start..row_end {
                        let py = y0 + row;
                        let ro = (row * g.w) as usize;
                        for col in 0..g.w {
                            let cov_u8 = g.alpha[ro + col as usize];
                            if cov_u8 == 0 {
                                continue;
                            }
                            let px = x0 + col;
                            if px < 0 || px >= self.w {
                                continue;
                            }
                            let (dx, dy) = (px as f32 + 0.5 - *cx, py as f32 + 0.5 - *cy);
                            let pz = *cz + (*r2 - (dx * dx + dy * dy)).max(0.0).sqrt() + 0.05;
                            let cov = if cov_u8 >= 175 { 1.0 } else { cov_u8 as f32 / 255.0 };
                            self.plot(px, py, pz, *color, cov, 0.0);
                        }
                    }
                }
            }
            PreparedLabel::Bitmap8x8 {
                text,
                s,
                x,
                y,
                color,
                cx,
                cy,
                cz,
                r2,
                y_min,
                y_max,
            } => {
                if *y_max <= self.y0 || *y_min >= self.y1 {
                    return;
                }
                let s = *s;
                for (n, ch) in text.chars().enumerate() {
                    let Some(glyph) = font8x8::BASIC_FONTS.get(ch) else {
                        continue;
                    };
                    for (row, bits) in glyph.iter().enumerate() {
                        for col in 0..8 {
                            if bits >> col & 1 == 0 {
                                continue;
                            }
                            for k in 0..s * s {
                                let px = *x + (n as i32 * 8 + col) * s + k % s;
                                let py = *y + row as i32 * s + k / s;
                                if px < 0 || py < self.y0 || px >= self.w || py >= self.y1 {
                                    continue;
                                }
                                let (dx, dy) = (px as f32 + 0.5 - *cx, py as f32 + 0.5 - *cy);
                                let pz = *cz + (*r2 - (dx * dx + dy * dy)).max(0.0).sqrt() + 0.05;
                                self.plot(px, py, pz, *color, 1.0, 0.0);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
impl Canvas<'_> {
    /// Hình cầu 3D: tính độ sâu mặt trước z = cz + sqrt(r² - d²) tại từng điểm ảnh
    #[allow(clippy::too_many_arguments)]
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
        self.as_band_mut().ball(x, y, z, r, color, picked, outlined, rim_scale);
    }

    /// Liên kết dạng hình trụ 3D từ `a` tới `b`: phần nằm trong quả cầu có z nhỏ hơn nên tự động bị ẩn
    pub(crate) fn cylinder(&mut self, a: [f32; 3], b: [f32; 3], width: f32, color_a: u32, color_b: u32) {
        self.as_band_mut().cylinder(a, b, width, color_a, color_b);
    }

    /// Đoạn thẳng 3D khử răng cưa theo bộ đệm độ sâu (dùng cho khung ô mạng đơn vị)
    #[allow(dead_code)]
    pub(crate) fn line_3d(&mut self, a: [f32; 3], b: [f32; 3], width: f32, color: u32) {
        self.as_band_mut().line_3d(a, b, width, color);
    }

    /// Vẽ chữ mượt gắn chính giữa trên bề mặt trước của quả cầu 3D (bị che khuất nếu nằm sau nguyên tử/liên kết khác).
    /// Cỡ chữ tự động co giãn tỷ lệ thuận với `label_r` (bán kính hình chiếu của quả cầu nguyên tử) và luôn nằm gọn trong mặt cầu.
    #[allow(dead_code)]
    pub(crate) fn text_on_ball(
        &mut self,
        text: &str,
        color: u32,
        label_r: f32,
        cx: f32,
        cy: f32,
        cz: f32,
        r: f32,
    ) {
        if let Some(lbl) = prepare_text_on_ball(text, color, label_r, cx, cy, cz, r) {
            self.as_band_mut().draw_prepared_label(&lbl);
        }
    }
}