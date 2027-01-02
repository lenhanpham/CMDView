//! Pure-CPU triangle mesh rasterizer for volumetric isosurfaces:
//! two-sided Blinn-Phong shading, Fresnel rim, cel-shading, wireframe, dots,
//! silhouette outlines, and front-layer / all-layers transparency.

use super::color::{add_rgb, lerp, scale_rgb};
use super::{Band, Canvas};

/// Material shading parameters passed from the scene layer (independent of `App` / `surface`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct MeshMaterial {
    pub(crate) opacity: f32,
    pub(crate) ambient: f32,
    pub(crate) diffuse: f32,
    pub(crate) specular: f32,
    pub(crate) shininess: f32,
    pub(crate) rim_strength: f32,
    pub(crate) cel_bands: u8,
    pub(crate) mesh_overlay: bool,
    pub(crate) flat_shading: bool,
    pub(crate) all_layers: bool,
    pub(crate) surface_id: u16,
}

/// Per-surface outline specification indexed by `surface_id` (1-based).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OutlineSpec {
    pub(crate) enabled: bool,
    pub(crate) width_px: f32,
    pub(crate) color: u32,
}

// Key light direction (top-left toward viewer, matching `ball()` in primitives3d.rs)
const L1_X: f32 = -0.371_390_7;
const L1_Y: f32 = 0.433_289_1;
const L1_Z: f32 = 0.821_125_2;
// Precomputed normalized halfway vector H = normalize(L1 + (0, 0, 1))
const H1_X: f32 = -0.194_681_4;
const H1_Y: f32 = 0.227_128_3;
const H1_Z: f32 = 0.954_203_9;

/// Soft depth-intersection half-width (in screen-scaled depth units) feathering surface edges against atoms/bonds.
const SURFACE_SOFT_Z: f32 = 0.65;

/// Precomputed 257-entry specular `specular * ndoth.powf(shininess)` lookup table eliminating per-pixel `powf`.
pub(crate) struct ShininessLut {
    active: bool,
    tab: [f32; 257],
}

impl ShininessLut {
    pub(crate) fn new(specular: f32, shininess: f32) -> Self {
        if specular <= 0.001 {
            return Self {
                active: false,
                tab: [0.0; 257],
            };
        }
        let exp = shininess.max(1.0);
        let mut tab = [0.0f32; 257];
        for (i, slot) in tab.iter_mut().enumerate() {
            let x = i as f32 * (1.0 / 256.0);
            *slot = if x > 0.01 { specular * x.powf(exp) } else { 0.0 };
        }
        Self { active: true, tab }
    }

    #[inline]
    fn sample(&self, ndoth: f32) -> f32 {
        if !self.active || ndoth <= 0.01 {
            return 0.0;
        }
        let t = ndoth.min(1.0) * 256.0;
        let idx = (t as usize).min(255);
        let frac = t - idx as f32;
        self.tab[idx] + (self.tab[idx + 1] - self.tab[idx]) * frac
    }
}

#[inline]
fn shade_pixel(
    base_rgb: u32,
    mut nx: f32,
    mut ny: f32,
    mut nz: f32,
    mat: &MeshMaterial,
    lut: &ShininessLut,
) -> (u32, u8) {
    let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
    if nlen > 1e-6 {
        let inv = 1.0 / nlen;
        nx *= inv;
        ny *= inv;
        nz *= inv;
    } else {
        nx = 0.0;
        ny = 0.0;
        nz = 1.0;
    }
    // Two-sided normal so inner/back faces shade consistently
    if nz < 0.0 {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }
    let ndotl1 = (nx * L1_X + ny * L1_Y + nz * L1_Z).max(0.0);
    let ndotl2 = nz; // soft headlight fill
    let mut diff = 0.72 * ndotl1 + 0.28 * ndotl2;
    if mat.cel_bands > 0 {
        let b = mat.cel_bands as f32;
        diff = ((diff * b).floor() + 0.5) / b;
        diff = diff.clamp(0.18, 1.0);
    }
    let ndoth = (nx * H1_X + ny * H1_Y + nz * H1_Z).max(0.0);
    let spec = lut.sample(ndoth);

    let fresnel = {
        let f = (1.0 - nz).clamp(0.0, 1.0);
        f * f * f
    };

    let lit = mat.ambient + mat.diffuse * diff;
    let rim_glow = mat.rim_strength * 0.28 * fresnel;
    let add_w = (spec + rim_glow) * 255.0;

    let r = (((base_rgb >> 16) & 255) as f32 * lit + add_w).clamp(0.0, 255.0) as u32;
    let g = (((base_rgb >> 8) & 255) as f32 * lit + add_w).clamp(0.0, 255.0) as u32;
    let b = ((base_rgb & 255) as f32 * lit + add_w).clamp(0.0, 255.0) as u32;
    let rgb = (r << 16) | (g << 8) | b;

    let alpha_f = if mat.opacity >= 0.995 {
        1.0
    } else {
        (mat.opacity + mat.rim_strength * (1.0 - mat.opacity) * fresnel).clamp(0.0, 1.0)
    };
    let alpha_u8 = (alpha_f * 255.0 + 0.5) as u8;
    (rgb, alpha_u8)
}

#[inline]
fn lerp_rgb3(c0: u32, c1: u32, c2: u32, w0: f32, w1: f32, w2: f32) -> u32 {
    if c0 == c1 && c1 == c2 {
        return c0;
    }
    let r = (((c0 >> 16) & 255) as f32 * w0
        + ((c1 >> 16) & 255) as f32 * w1
        + ((c2 >> 16) & 255) as f32 * w2)
        .clamp(0.0, 255.0) as u32;
    let g = (((c0 >> 8) & 255) as f32 * w0
        + ((c1 >> 8) & 255) as f32 * w1
        + ((c2 >> 8) & 255) as f32 * w2)
        .clamp(0.0, 255.0) as u32;
    let b = ((c0 & 255) as f32 * w0
        + (c1 & 255) as f32 * w1
        + (c2 & 255) as f32 * w2)
        .clamp(0.0, 255.0) as u32;
    (r << 16) | (g << 8) | b
}

/// Bin visible, non-degenerate triangles into horizontal band index lists in `O(T)`.
pub(crate) fn bin_surface_triangles(
    pos_screen: &[[f32; 3]],
    tris: &[[u32; 3]],
    w: i32,
    h: i32,
    band_ranges: &[(i32, i32)],
) -> Vec<Vec<u32>> {
    let n_bands = band_ranges.len();
    let mut bins = vec![Vec::new(); n_bands];
    if n_bands == 0 || w <= 0 || h <= 0 || pos_screen.is_empty() || tris.is_empty() {
        return bins;
    }
    let wf = w as f32;
    let hf = h as f32;
    let h_us = h as usize;
    for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
        let v0 = pos_screen[i0 as usize];
        let v1 = pos_screen[i1 as usize];
        let v2 = pos_screen[i2 as usize];
        let min_xf = v0[0].min(v1[0]).min(v2[0]);
        let max_xf = v0[0].max(v1[0]).max(v2[0]);
        if max_xf < 0.0 || min_xf >= wf {
            continue;
        }
        let min_yf = v0[1].min(v1[1]).min(v2[1]);
        let max_yf = v0[1].max(v1[1]).max(v2[1]);
        if max_yf < 0.0 || min_yf >= hf {
            continue;
        }
        let area = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0]);
        if area.abs() < 1e-4 {
            continue;
        }
        let y_lo = (min_yf.floor() as i32).max(0);
        let y_hi = (max_yf.ceil() as i32).min(h - 1);
        if y_lo > y_hi {
            continue;
        }
        let mut bi = ((y_lo as usize) * n_bands / h_us).min(n_bands - 1);
        while bi > 0 && band_ranges[bi].0 > y_lo {
            bi -= 1;
        }
        let ti_u32 = ti as u32;
        while bi < n_bands {
            let (by0, by1) = band_ranges[bi];
            if by0 > y_hi {
                break;
            }
            if by1 > y_lo {
                bins[bi].push(ti_u32);
            }
            bi += 1;
        }
    }
    bins
}

#[inline]
fn oit_key_gt(za: f32, pa: u32, aa: u8, zb: f32, pb: u32, ab: u8) -> bool {
    match za.total_cmp(&zb) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => (pa, aa) > (pb, ab),
    }
}

impl Band<'_> {
    #[inline]
    fn insert_oit_fragment(&mut self, i: usize, pz: f32, premul_rgb: u32, alpha: u8) {
        let n = self.oit_n[i] as usize;
        let zs = &mut self.oit_z[i];
        let ps = &mut self.oit_px[i];
        let as_ = &mut self.oit_a[i];
        if n == 0 {
            zs[0] = pz;
            ps[0] = premul_rgb;
            as_[0] = alpha;
            self.oit_n[i] = 1;
            return;
        }
        let mut pos = n;
        while pos > 0 && oit_key_gt(pz, premul_rgb, alpha, zs[pos - 1], ps[pos - 1], as_[pos - 1])
        {
            pos -= 1;
        }
        if n < 4 {
            for k in (pos..n).rev() {
                zs[k + 1] = zs[k];
                ps[k + 1] = ps[k];
                as_[k + 1] = as_[k];
            }
            zs[pos] = pz;
            ps[pos] = premul_rgb;
            as_[pos] = alpha;
            self.oit_n[i] = (n + 1) as u8;
        } else {
            let mut tz = [0.0f32; 5];
            let mut tp = [0u32; 5];
            let mut ta = [0u8; 5];
            tz[..pos].copy_from_slice(&zs[..pos]);
            tp[..pos].copy_from_slice(&ps[..pos]);
            ta[..pos].copy_from_slice(&as_[..pos]);
            tz[pos] = pz;
            tp[pos] = premul_rgb;
            ta[pos] = alpha;
            tz[pos + 1..5].copy_from_slice(&zs[pos..4]);
            tp[pos + 1..5].copy_from_slice(&ps[pos..4]);
            ta[pos + 1..5].copy_from_slice(&as_[pos..4]);
            // Fold the two farthest layers (slot 3 OVER slot 4) so the nearest 3 layers stay exact.
            let fg_a = ta[3] as u32;
            let keep = 255 - fg_a;
            tp[3] = add_rgb(tp[3], scale_rgb(tp[4], keep));
            ta[3] = (fg_a + (ta[4] as u32 * keep + 127) / 255).min(255) as u8;
            zs.copy_from_slice(&tz[..4]);
            ps.copy_from_slice(&tp[..4]);
            as_.copy_from_slice(&ta[..4]);
        }
    }

    /// Rasterize pre-binned triangle indices belonging to this horizontal band.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_surface_mesh_binned(
        &mut self,
        pos_screen: &[[f32; 3]],
        nrm_view: &[[f32; 3]],
        vert_colors: &[u32],
        tris: &[[u32; 3]],
        binned: &[u32],
        mat: &MeshMaterial,
        lut: &ShininessLut,
        light_ctx: Option<&super::cpu_shading::CpuLightContext>,
    ) {
        if binned.is_empty() || pos_screen.is_empty() || vert_colors.is_empty() {
            return;
        }
        let opaque = mat.opacity >= 0.995;
        let per_vert_color = vert_colors.len() == pos_screen.len();
        let uniform_color = vert_colors[0];
        for &idx in binned {
            let [i0, i1, i2] = tris[idx as usize];
            let (c0, c1, c2) = if per_vert_color {
                (
                    vert_colors[i0 as usize],
                    vert_colors[i1 as usize],
                    vert_colors[i2 as usize],
                )
            } else {
                (uniform_color, uniform_color, uniform_color)
            };
            self.raster_triangle(
                pos_screen[i0 as usize],
                pos_screen[i1 as usize],
                pos_screen[i2 as usize],
                nrm_view[i0 as usize],
                nrm_view[i1 as usize],
                nrm_view[i2 as usize],
                c0,
                c1,
                c2,
                mat,
                opaque,
                lut,
                light_ctx,
            );
        }
    }

    /// Rasterize a mesh inside this horizontal band, optionally using an explicit triangle index list.
    pub(crate) fn draw_surface_mesh_ordered(
        &mut self,
        pos_screen: &[[f32; 3]],
        nrm_view: &[[f32; 3]],
        vert_colors: &[u32],
        tris: &[[u32; 3]],
        tri_order: Option<&[usize]>,
        mat: &MeshMaterial,
    ) {
        if tris.is_empty() || pos_screen.is_empty() || vert_colors.is_empty() {
            return;
        }
        let lut = ShininessLut::new(mat.specular, mat.shininess);
        let opaque = mat.opacity >= 0.995;
        let per_vert_color = vert_colors.len() == pos_screen.len();
        let uniform_color = vert_colors[0];

        let mut emit = |i0: u32, i1: u32, i2: u32| {
            let (c0, c1, c2) = if per_vert_color {
                (
                    vert_colors[i0 as usize],
                    vert_colors[i1 as usize],
                    vert_colors[i2 as usize],
                )
            } else {
                (uniform_color, uniform_color, uniform_color)
            };
            self.raster_triangle(
                pos_screen[i0 as usize],
                pos_screen[i1 as usize],
                pos_screen[i2 as usize],
                nrm_view[i0 as usize],
                nrm_view[i1 as usize],
                nrm_view[i2 as usize],
                c0,
                c1,
                c2,
                mat,
                opaque,
                &lut,
                None,
            );
        };

        if let Some(order) = tri_order {
            for &idx in order {
                let [i0, i1, i2] = tris[idx];
                emit(i0, i1, i2);
            }
        } else {
            for &[i0, i1, i2] in tris {
                emit(i0, i1, i2);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn raster_triangle(
        &mut self,
        v0: [f32; 3],
        v1: [f32; 3],
        v2: [f32; 3],
        n0: [f32; 3],
        n1: [f32; 3],
        n2: [f32; 3],
        c0: u32,
        c1: u32,
        c2: u32,
        mat: &MeshMaterial,
        opaque: bool,
        lut: &ShininessLut,
        light_ctx: Option<&super::cpu_shading::CpuLightContext>,
    ) {
        let min_y = v0[1].min(v1[1]).min(v2[1]).floor() as i32;
        let max_y = v0[1].max(v1[1]).max(v2[1]).ceil() as i32;
        let y0 = min_y.max(self.y0);
        let y1 = max_y.min(self.y1 - 1);
        if y0 > y1 {
            return;
        }
        let min_x = v0[0].min(v1[0]).min(v2[0]).floor() as i32;
        let max_x = v0[0].max(v1[0]).max(v2[0]).ceil() as i32;
        let x0 = min_x.max(0);
        let x1 = max_x.min(self.w - 1);
        if x0 > x1 {
            return;
        }

        // Edge function area2 = (v1 - v0) x (v2 - v0) in screen coords
        let mut area = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0]);
        if area.abs() < 1e-4 {
            return;
        }

        // Ensure positive orientation for uniform >= 0 edge tests
        let (p0, p1, p2, vn0, vn1, vn2, vc0, vc1, vc2) = if area > 0.0 {
            (v0, v1, v2, n0, n1, n2, c0, c1, c2)
        } else {
            area = -area;
            (v0, v2, v1, n0, n2, n1, c0, c2, c1)
        };
        let inv_area = 1.0 / area;

        // Flat normal if requested
        let flat_n = if mat.flat_shading {
            let e1 = [p1[0] - p0[0], -(p1[1] - p0[1]), p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], -(p2[1] - p0[1]), p2[2] - p0[2]];
            [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ]
        } else {
            [0.0; 3]
        };

        // Edge lengths for mesh_overlay screen-space edge distance
        let (e0_inv, e1_inv, e2_inv) = if mat.mesh_overlay {
            (
                1.0 / (p2[0] - p1[0]).hypot(p2[1] - p1[1]).max(1e-3),
                1.0 / (p0[0] - p2[0]).hypot(p0[1] - p2[1]).max(1e-3),
                1.0 / (p1[0] - p0[0]).hypot(p1[1] - p0[1]).max(1e-3),
            )
        } else {
            (0.0, 0.0, 0.0)
        };

        let a0 = p1[1] - p2[1];
        let b0 = p2[0] - p1[0];
        let a1 = p2[1] - p0[1];
        let b1 = p0[0] - p2[0];
        let a2 = p0[1] - p1[1];
        let b2 = p1[0] - p0[0];

        // Exact watertight top-left fill rule: include `e == 0` strictly on top/left edges so
        // adjacent triangles never double-composite shared edges on translucent AllLayers surfaces.
        let tl0 = a0 > 0.0 || (a0 == 0.0 && b0 < 0.0);
        let tl1 = a1 > 0.0 || (a1 == 0.0 && b1 < 0.0);
        let tl2 = a2 > 0.0 || (a2 == 0.0 && b2 < 0.0);

        let sx = x0 as f32 + 0.5;
        let e0_x = a0 * (sx - p1[0]);
        let e1_x = a1 * (sx - p2[0]);
        let e2_x = a2 * (sx - p0[0]);

        let w_stride = self.w as usize;
        let y_off = self.y0;
        let sf_active = self.sf_active;

        for py in y0..=y1 {
            // Direct row evaluation guarantees bit-exact results regardless of band split boundaries.
            let sy = py as f32 + 0.5;
            let mut e0 = b0 * (sy - p1[1]) + e0_x;
            let mut e1 = b1 * (sy - p2[1]) + e1_x;
            let mut e2 = b2 * (sy - p0[1]) + e2_x;
            let row_base = (py - y_off) as usize * w_stride;
            for px in x0..=x1 {
                if (e0 > 0.0 || (tl0 && e0 == 0.0))
                    && (e1 > 0.0 || (tl1 && e1 == 0.0))
                    && (e2 > 0.0 || (tl2 && e2 == 0.0))
                {
                    let w0 = e0 * inv_area;
                    let w1 = e1 * inv_area;
                    let w2 = 1.0 - w0 - w1;
                    let pz = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                    let i = row_base + px as usize;

                    if opaque {
                        if pz > self.z[i] {
                            let (nx, ny, nz) = if mat.flat_shading {
                                (flat_n[0], flat_n[1], flat_n[2])
                            } else {
                                (
                                    w0 * vn0[0] + w1 * vn1[0] + w2 * vn2[0],
                                    w0 * vn0[1] + w1 * vn1[1] + w2 * vn2[1],
                                    w0 * vn0[2] + w1 * vn1[2] + w2 * vn2[2],
                                )
                            };
                            let base = lerp_rgb3(vc0, vc1, vc2, w0, w1, w2);
                            let (mut col, _) = if let Some(ctx) = light_ctx {
                                super::cpu_shading::shade_surface_pbr_pixel(ctx, base, nx, ny, nz, mat)
                            } else {
                                shade_pixel(base, nx, ny, nz, mat, lut)
                            };
                            if mat.mesh_overlay {
                                let d = (e0 * e0_inv).min(e1 * e1_inv).min(e2 * e2_inv);
                                if d < 0.85 {
                                    col = lerp(col, 0x1e293b, (1.0 - d / 0.85) * 0.45);
                                }
                            }
                            let bg_z = self.z[i];
                            // Feather intersections strictly against pre-surface opaque atoms/bonds (`sf_id == 0`),
                            // never against earlier opaque surface triangles.
                            let z_cov = if sf_active && self.sf_id[i] == 0 && bg_z.is_finite() {
                                let dz = pz - bg_z;
                                if dz >= SURFACE_SOFT_Z {
                                    1.0
                                } else {
                                    (dz / (2.0 * SURFACE_SOFT_Z) + 0.5).clamp(0.0, 1.0)
                                }
                            } else {
                                1.0
                            };
                            if z_cov < 1.0 {
                                col = lerp(self.px[i], col, z_cov);
                            }
                            self.px[i] = col;
                            self.z[i] = pz;
                            if self.fg_cov[i] > 0 && pz >= self.fg_z[i] {
                                self.fg_cov[i] = 0;
                            }
                            if sf_active {
                                self.sf_id[i] = mat.surface_id;
                                self.sf_z[i] = pz;
                            }
                        }
                    } else if sf_active {
                        let bg_z = self.z[i];
                        let z_cov = if bg_z.is_finite() {
                            let dz = pz - bg_z;
                            if dz <= -SURFACE_SOFT_Z {
                                e0 += a0;
                                e1 += a1;
                                e2 += a2;
                                continue;
                            }
                            if dz >= SURFACE_SOFT_Z {
                                1.0
                            } else {
                                (dz / (2.0 * SURFACE_SOFT_Z) + 0.5).clamp(0.0, 1.0)
                            }
                        } else {
                            1.0
                        };
                        if !mat.all_layers {
                            // Front-layer transparency: track nearest FrontLayer depth independently from AllLayers `sf_z`.
                            let front_cur_z = if self.oit_active {
                                if self.sf_a[i] > 0 {
                                    self.oit_front_z[i]
                                } else {
                                    f32::NEG_INFINITY
                                }
                            } else {
                                self.sf_z[i]
                            };
                            if pz > front_cur_z {
                                let (nx, ny, nz) = if mat.flat_shading {
                                    (flat_n[0], flat_n[1], flat_n[2])
                                } else {
                                    (
                                        w0 * vn0[0] + w1 * vn1[0] + w2 * vn2[0],
                                        w0 * vn0[1] + w1 * vn1[1] + w2 * vn2[1],
                                        w0 * vn0[2] + w1 * vn1[2] + w2 * vn2[2],
                                    )
                                };
                                let base = lerp_rgb3(vc0, vc1, vc2, w0, w1, w2);
                                let (mut col, raw_alpha) = if let Some(ctx) = light_ctx {
                                    super::cpu_shading::shade_surface_pbr_pixel(ctx, base, nx, ny, nz, mat)
                                } else {
                                    shade_pixel(base, nx, ny, nz, mat, lut)
                                };
                                if mat.mesh_overlay {
                                    let d = (e0 * e0_inv).min(e1 * e1_inv).min(e2 * e2_inv);
                                    if d < 0.85 {
                                        col = lerp(col, 0x1e293b, (1.0 - d / 0.85) * 0.45);
                                    }
                                }
                                let alpha = ((raw_alpha as f32 * z_cov) + 0.5).clamp(0.0, 255.0) as u8;
                                if alpha > 0 {
                                    if self.oit_active {
                                        self.oit_front_z[i] = pz;
                                        if pz > self.sf_z[i] {
                                            self.sf_z[i] = pz;
                                            self.sf_id[i] = mat.surface_id;
                                        }
                                    } else {
                                        self.sf_z[i] = pz;
                                        self.sf_id[i] = mat.surface_id;
                                    }
                                    self.sf_px[i] = scale_rgb(col, alpha as u32);
                                    self.sf_a[i] = alpha;
                                }
                            }
                        } else {
                            // All-layers mode: per-pixel 4-layer depth-sorted k-buffer (order-independent)
                            let (nx, ny, nz) = if mat.flat_shading {
                                (flat_n[0], flat_n[1], flat_n[2])
                            } else {
                                (
                                    w0 * vn0[0] + w1 * vn1[0] + w2 * vn2[0],
                                    w0 * vn0[1] + w1 * vn1[1] + w2 * vn2[1],
                                    w0 * vn0[2] + w1 * vn1[2] + w2 * vn2[2],
                                )
                            };
                            let base = lerp_rgb3(vc0, vc1, vc2, w0, w1, w2);
                            let (mut col, raw_alpha) = if let Some(ctx) = light_ctx {
                                super::cpu_shading::shade_surface_pbr_pixel(ctx, base, nx, ny, nz, mat)
                            } else {
                                shade_pixel(base, nx, ny, nz, mat, lut)
                            };
                            if mat.mesh_overlay {
                                let d = (e0 * e0_inv).min(e1 * e1_inv).min(e2 * e2_inv);
                                if d < 0.85 {
                                    col = lerp(col, 0x1e293b, (1.0 - d / 0.85) * 0.45);
                                }
                            }
                            let alpha = ((raw_alpha as f32 * z_cov) + 0.5).clamp(0.0, 255.0) as u8;
                            if alpha > 0 {
                                let premul = scale_rgb(col, alpha as u32);
                                if self.oit_active {
                                    self.insert_oit_fragment(i, pz, premul, alpha);
                                    if pz > self.sf_z[i] {
                                        self.sf_z[i] = pz;
                                        self.sf_id[i] = mat.surface_id;
                                    }
                                } else {
                                    let a = alpha as u32;
                                    let old_a = self.sf_a[i] as u32;
                                    if old_a == 0 {
                                        self.sf_px[i] = premul;
                                        self.sf_a[i] = alpha;
                                        self.sf_z[i] = pz;
                                        self.sf_id[i] = mat.surface_id;
                                    } else {
                                        let keep = 255 - a;
                                        self.sf_px[i] = add_rgb(premul, scale_rgb(self.sf_px[i], keep));
                                        self.sf_a[i] = (a + (old_a * keep + 127) / 255).min(255) as u8;
                                        if pz > self.sf_z[i] {
                                            self.sf_z[i] = pz;
                                            self.sf_id[i] = mat.surface_id;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                e0 += a0;
                e1 += a1;
                e2 += a2;
            }
        }
    }

    /// Draw wireframe edges of a Surface Nets mesh (skipping interior quad diagonals for clean quad lines).
    pub(crate) fn draw_surface_wireframe(
        &mut self,
        pos_screen: &[[f32; 3]],
        vert_colors: &[u32],
        tris: &[[u32; 3]],
        line_w: f32,
    ) {
        if tris.is_empty() || pos_screen.is_empty() || vert_colors.is_empty() {
            return;
        }
        let per_vert = vert_colors.len() == pos_screen.len();
        let mut draw_edge = |a: usize, b: usize| {
            let col = if per_vert {
                lerp(vert_colors[a], vert_colors[b], 0.5)
            } else {
                vert_colors[0]
            };
            self.line_3d(pos_screen[a], pos_screen[b], line_w, col);
        };
        let mut idx = 0;
        while idx + 1 < tris.len() {
            let t0 = tris[idx];
            let t1 = tris[idx + 1];
            // Surface Nets emits quad pairs: either ([a,b,c],[a,c,d]) or ([a,b,d],[b,c,d])
            if t0[0] == t1[0] && t0[2] == t1[1] {
                draw_edge(t0[0] as usize, t0[1] as usize);
                draw_edge(t0[1] as usize, t0[2] as usize);
                draw_edge(t1[1] as usize, t1[2] as usize);
                draw_edge(t1[2] as usize, t1[0] as usize);
                idx += 2;
            } else if t0[1] == t1[0] && t0[2] == t1[2] {
                draw_edge(t0[0] as usize, t0[1] as usize);
                draw_edge(t1[0] as usize, t1[1] as usize);
                draw_edge(t1[1] as usize, t1[2] as usize);
                draw_edge(t0[2] as usize, t0[0] as usize);
                idx += 2;
            } else {
                draw_edge(t0[0] as usize, t0[1] as usize);
                draw_edge(t0[1] as usize, t0[2] as usize);
                draw_edge(t0[2] as usize, t0[0] as usize);
                idx += 1;
            }
        }
        if idx < tris.len() {
            let t = tris[idx];
            draw_edge(t[0] as usize, t[1] as usize);
            draw_edge(t[1] as usize, t[2] as usize);
            draw_edge(t[2] as usize, t[0] as usize);
        }
    }

    /// Draw surface vertices as depth-tested shaded dots inside `[y0..y1)`.
    pub(crate) fn draw_surface_dots(
        &mut self,
        pos_screen: &[[f32; 3]],
        nrm_view: &[[f32; 3]],
        vert_colors: &[u32],
        radius: f32,
        mat: &MeshMaterial,
    ) {
        self.draw_surface_dots_lit(pos_screen, nrm_view, vert_colors, radius, mat, None);
    }

    pub(crate) fn draw_surface_dots_lit(
        &mut self,
        pos_screen: &[[f32; 3]],
        nrm_view: &[[f32; 3]],
        vert_colors: &[u32],
        radius: f32,
        mat: &MeshMaterial,
        light_ctx: Option<&super::cpu_shading::CpuLightContext>,
    ) {
        if pos_screen.is_empty() || vert_colors.is_empty() {
            return;
        }
        let lut = ShininessLut::new(mat.specular, mat.shininess);
        let per_vert = vert_colors.len() == pos_screen.len();
        let r = radius.max(1.0);
        let r_i = r.ceil() as i32;
        let r2 = r * r;
        let w_stride = self.w as usize;
        let y_off = self.y0;

        for (vi, p) in pos_screen.iter().enumerate() {
            let cx = p[0];
            let cy = p[1];
            let cz = p[2];
            let y0 = ((cy - r).floor() as i32).max(self.y0);
            let y1 = ((cy + r).ceil() as i32).min(self.y1 - 1);
            if y0 > y1 {
                continue;
            }
            let x0 = ((cx - r).floor() as i32).max(0);
            let x1 = ((cx + r).ceil() as i32).min(self.w - 1);
            if x0 > x1 {
                continue;
            }
            let base = if per_vert { vert_colors[vi] } else { vert_colors[0] };
            let n = nrm_view[vi];
            let (col, _) = if let Some(ctx) = light_ctx {
                super::cpu_shading::shade_surface_pbr_pixel(ctx, base, n[0], n[1], n[2], mat)
            } else {
                shade_pixel(base, n[0], n[1], n[2], mat, &lut)
            };
            if r_i <= 1 {
                let px = cx.round() as i32;
                let py = cy.round() as i32;
                if px >= 0 && py >= self.y0 && px < self.w && py < self.y1 {
                    let i = (py - y_off) as usize * w_stride + px as usize;
                    if cz > self.z[i] {
                        self.px[i] = col;
                        self.z[i] = cz;
                    }
                }
            } else {
                for py in y0..=y1 {
                    let dy = py as f32 + 0.5 - cy;
                    let row_base = (py - y_off) as usize * w_stride;
                    for px in x0..=x1 {
                        let dx = px as f32 + 0.5 - cx;
                        if dx * dx + dy * dy <= r2 {
                            let i = row_base + px as usize;
                            if cz > self.z[i] {
                                self.px[i] = col;
                                self.z[i] = cz;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_outline_edges_band(
    sf_id: &[u16],
    sf_z: &[f32],
    sf_a: &[u8],
    w: i32,
    h: i32,
    y0: i32,
    y1: i32,
    specs: &[OutlineSpec],
    z_thresh: f32,
    on_transparent: bool,
) -> Vec<(usize, u32, f32)> {
    let w_us = w as usize;
    let mut edges = Vec::new();
    for y in y0..y1 {
        let row = y as usize * w_us;
        for x in 0..w {
            let i = row + x as usize;
            let id = sf_id[i] as usize;
            if id == 0 {
                continue;
            }
            let Some(spec) = specs.get(id - 1) else {
                continue;
            };
            if !spec.enabled || spec.width_px <= 0.05 {
                continue;
            }
            if on_transparent && sf_a[i] == 0 {
                continue;
            }
            let width = spec.width_px.clamp(0.4, 4.5);
            let rad = (width + 0.5).ceil().clamp(1.0, 5.0) as i32;
            let max_dist = width + 0.75;
            let my_z = sf_z[i];

            // Local one-sided depth slope compensation matching `outline.wgsl` so steep curved
            // lobes never speckle while true lobe-overlap creases stay sharp.
            let slope_x = if x > 0
                && x + 1 < w
                && sf_id[i - 1] as usize == id
                && sf_id[i + 1] as usize == id
            {
                (my_z - sf_z[i - 1]).abs().min((sf_z[i + 1] - my_z).abs())
            } else {
                0.0
            };
            let slope_y = if y > 0
                && y + 1 < h
                && sf_id[i - w_us] as usize == id
                && sf_id[i + w_us] as usize == id
            {
                (my_z - sf_z[i - w_us])
                    .abs()
                    .min((sf_z[i + w_us] - my_z).abs())
            } else {
                0.0
            };
            let local_slope = slope_x.hypot(slope_y);

            let mut min_dist = 100.0f32;
            for dy in -rad..=rad {
                let ny = y + dy;
                for dx in -rad..=rad {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let dist = ((dx * dx + dy * dy) as f32).sqrt();
                    if dist > max_dist || dist >= min_dist {
                        continue;
                    }
                    let nx = x + dx;
                    if nx < 0 || ny < 0 || nx >= w || ny >= h {
                        min_dist = dist;
                        continue;
                    }
                    let ni = ny as usize * w_us + nx as usize;
                    let nid = sf_id[ni] as usize;
                    if nid != id {
                        if nid == 0 || my_z >= sf_z[ni] - z_thresh * 0.25 {
                            min_dist = dist;
                        }
                    } else {
                        let slope_thresh =
                            z_thresh.max(dist * local_slope * 1.85 + z_thresh * 0.5);
                        if (my_z - sf_z[ni]) > slope_thresh {
                            min_dist = dist;
                        }
                    }
                }
            }
            let cov = (width + 0.5 - min_dist).clamp(0.0, 1.0);
            let smooth_cov = cov * cov * (3.0 - 2.0 * cov);
            let out_alpha = smooth_cov * 0.85;
            if out_alpha > 0.005 {
                edges.push((i, spec.color, out_alpha));
            }
        }
    }
    edges
}

impl Canvas<'_> {
    /// Rasterize a mesh onto either the opaque main buffers or the transparent surface layer.
    #[allow(dead_code)]
    pub(crate) fn draw_surface_mesh(
        &mut self,
        pos_screen: &[[f32; 3]],
        nrm_view: &[[f32; 3]],
        vert_colors: &[u32],
        tris: &[[u32; 3]],
        mat: &MeshMaterial,
    ) {
        self.as_band_mut()
            .draw_surface_mesh_ordered(pos_screen, nrm_view, vert_colors, tris, None, mat);
    }

    /// Draw wireframe edges of a Surface Nets mesh.
    #[allow(dead_code)]
    pub(crate) fn draw_surface_wireframe(
        &mut self,
        pos_screen: &[[f32; 3]],
        vert_colors: &[u32],
        tris: &[[u32; 3]],
        line_w: f32,
    ) {
        self.as_band_mut()
            .draw_surface_wireframe(pos_screen, vert_colors, tris, line_w);
    }

    /// Draw surface vertices as depth-tested shaded dots.
    #[allow(dead_code)]
    pub(crate) fn draw_surface_dots(
        &mut self,
        pos_screen: &[[f32; 3]],
        nrm_view: &[[f32; 3]],
        vert_colors: &[u32],
        radius: f32,
        mat: &MeshMaterial,
    ) {
        self.as_band_mut()
            .draw_surface_dots(pos_screen, nrm_view, vert_colors, radius, mat);
    }

    /// Apply silhouette / lobe-boundary outlines using `num_bands` horizontal worker bands.
    pub(crate) fn apply_surface_outlines_par(
        &mut self,
        specs: &[OutlineSpec],
        z_thresh: f32,
        on_transparent: bool,
        num_bands: usize,
    ) {
        if !self.buf.sf_active || !specs.iter().any(|s| s.enabled) || self.w <= 0 || self.h <= 0 {
            return;
        }
        if on_transparent && self.buf.oit_active {
            self.par_bands(num_bands, |band| band.resolve_oit_layer());
        }
        let w = self.w;
        let h = self.h;
        let n = num_bands.min(h as usize).max(1);
        let sf_id = &self.buf.sf_id[..];
        let sf_z = &self.buf.sf_z[..];
        let sf_a = &self.buf.sf_a[..];

        let band_edges: Vec<Vec<(usize, u32, f32)>> = if n <= 1 {
            vec![collect_outline_edges_band(
                sf_id,
                sf_z,
                sf_a,
                w,
                h,
                0,
                h,
                specs,
                z_thresh,
                on_transparent,
            )]
        } else {
            let mut results: Vec<Vec<(usize, u32, f32)>> = (0..n).map(|_| Vec::new()).collect();
            std::thread::scope(|s| {
                for (bi, out) in results.iter_mut().enumerate() {
                    let y0 = ((bi * h as usize) / n) as i32;
                    let y1 = (((bi + 1) * h as usize) / n) as i32;
                    s.spawn(move || {
                        *out = collect_outline_edges_band(
                            sf_id,
                            sf_z,
                            sf_a,
                            w,
                            h,
                            y0,
                            y1,
                            specs,
                            z_thresh,
                            on_transparent,
                        );
                    });
                }
            });
            results
        };

        for edges in band_edges {
            for (i, col, strength) in edges {
                if on_transparent {
                    let oa = (strength * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
                    let keep = 255 - oa;
                    self.buf.sf_px[i] =
                        add_rgb(scale_rgb(col, oa), scale_rgb(self.buf.sf_px[i], keep));
                    self.buf.sf_a[i] =
                        (oa + (self.buf.sf_a[i] as u32 * keep + 127) / 255).min(255) as u8;
                } else {
                    self.px[i] = lerp(self.px[i], col, strength);
                }
            }
        }
    }

    /// Apply silhouette / lobe-boundary outlines to opaque surface pixels (`on_transparent = false`)
    /// or to the transparent surface layer (`on_transparent = true`).
    #[allow(dead_code)]
    pub(crate) fn apply_surface_outlines(
        &mut self,
        specs: &[OutlineSpec],
        z_thresh: f32,
        on_transparent: bool,
    ) {
        self.apply_surface_outlines_par(specs, z_thresh, on_transparent, 1);
    }

    /// Composite the transparent surface layer (`sf_px` premultiplied by `sf_a`) onto `px`.
    #[allow(dead_code)]
    pub(crate) fn composite_surface_layer(&mut self) {
        self.as_band_mut().composite_surface_layer();
    }
}