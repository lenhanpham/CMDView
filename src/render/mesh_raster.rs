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

#[inline]
fn shade_pixel(base_rgb: u32, mut nx: f32, mut ny: f32, mut nz: f32, mat: &MeshMaterial) -> (u32, u8) {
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
    let spec = if mat.specular > 0.001 && ndoth > 0.01 {
        mat.specular * ndoth.powf(mat.shininess)
    } else {
        0.0
    };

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

/// Sort triangle indices back-to-front by centroid `z` (computed once and shared across parallel bands).
pub(crate) fn sort_surface_triangles(pos_screen: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<usize> {
    let mut order: Vec<(usize, f32)> = tris
        .iter()
        .enumerate()
        .map(|(idx, &[i0, i1, i2])| {
            let z = pos_screen[i0 as usize][2]
                + pos_screen[i1 as usize][2]
                + pos_screen[i2 as usize][2];
            (idx, z)
        })
        .collect();
    order.sort_by(|a, b| a.1.total_cmp(&b.1));
    order.into_iter().map(|(idx, _)| idx).collect()
}

impl Band<'_> {
    /// Rasterize a mesh inside this horizontal band, optionally using a pre-sorted triangle index list.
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

        // Top-left fill rule bias to prevent double-rasterization along shared edges
        let tl0 = a0 > 0.0 || (a0 == 0.0 && b0 < 0.0);
        let tl1 = a1 > 0.0 || (a1 == 0.0 && b1 < 0.0);
        let tl2 = a2 > 0.0 || (a2 == 0.0 && b2 < 0.0);
        let bias0 = if tl0 { 0.0 } else { -1e-4 };
        let bias1 = if tl1 { 0.0 } else { -1e-4 };
        let bias2 = if tl2 { 0.0 } else { -1e-4 };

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
                if e0 >= bias0 && e1 >= bias1 && e2 >= bias2 {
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
                            let (mut col, _) = shade_pixel(base, nx, ny, nz, mat);
                            if mat.mesh_overlay {
                                let d = (e0 * e0_inv).min(e1 * e1_inv).min(e2 * e2_inv);
                                if d < 0.85 {
                                    col = lerp(col, 0x1e293b, (1.0 - d / 0.85) * 0.45);
                                }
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
                    } else if sf_active && pz > self.z[i] {
                        if !mat.all_layers {
                            // Front-layer transparency: keep nearest surface fragment
                            if pz > self.sf_z[i] {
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
                                let (mut col, alpha) = shade_pixel(base, nx, ny, nz, mat);
                                if mat.mesh_overlay {
                                    let d = (e0 * e0_inv).min(e1 * e1_inv).min(e2 * e2_inv);
                                    if d < 0.85 {
                                        col = lerp(col, 0x1e293b, (1.0 - d / 0.85) * 0.45);
                                    }
                                }
                                self.sf_z[i] = pz;
                                self.sf_px[i] = scale_rgb(col, alpha as u32);
                                self.sf_a[i] = alpha;
                                self.sf_id[i] = mat.surface_id;
                            }
                        } else {
                            // All-layers mode: triangles sorted back-to-front, blend new OVER existing premultiplied sf_px/sf_a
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
                            let (mut col, alpha) = shade_pixel(base, nx, ny, nz, mat);
                            if mat.mesh_overlay {
                                let d = (e0 * e0_inv).min(e1 * e1_inv).min(e2 * e2_inv);
                                if d < 0.85 {
                                    col = lerp(col, 0x1e293b, (1.0 - d / 0.85) * 0.45);
                                }
                            }
                            let a = alpha as u32;
                            if a > 0 {
                                let old_a = self.sf_a[i] as u32;
                                if old_a == 0 {
                                    self.sf_px[i] = scale_rgb(col, a);
                                    self.sf_a[i] = alpha;
                                    self.sf_z[i] = pz;
                                    self.sf_id[i] = mat.surface_id;
                                } else {
                                    let keep = 255 - a;
                                    self.sf_px[i] = add_rgb(
                                        scale_rgb(col, a),
                                        scale_rgb(self.sf_px[i], keep),
                                    );
                                    self.sf_a[i] =
                                        (a + (old_a * keep + 127) / 255).min(255) as u8;
                                    if pz > self.sf_z[i] {
                                        self.sf_z[i] = pz;
                                        self.sf_id[i] = mat.surface_id;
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
        if pos_screen.is_empty() || vert_colors.is_empty() {
            return;
        }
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
            let (col, _) = shade_pixel(base, n[0], n[1], n[2], mat);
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
            if !spec.enabled {
                continue;
            }
            if on_transparent && sf_a[i] == 0 {
                continue;
            }
            let rad = spec.width_px.round().clamp(1.0, 4.0) as i32;
            let my_z = sf_z[i];
            let mut is_edge = false;
            'search: for dy in -rad..=rad {
                let ny = y + dy;
                for dx in -rad..=rad {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    if dx * dx + dy * dy > rad * rad + 1 {
                        continue;
                    }
                    let nx = x + dx;
                    if nx < 0 || ny < 0 || nx >= w || ny >= h {
                        is_edge = true;
                        break 'search;
                    }
                    let ni = ny as usize * w_us + nx as usize;
                    let nid = sf_id[ni] as usize;
                    if nid != id {
                        // Only draw outline on the closer surface at lobe intersections
                        if nid == 0 || my_z >= sf_z[ni] - z_thresh * 0.25 {
                            is_edge = true;
                            break 'search;
                        }
                    } else if (my_z - sf_z[ni]) > z_thresh {
                        // Internal self-occlusion silhouette (front lobe edge over back part of same lobe)
                        is_edge = true;
                        break 'search;
                    }
                }
            }
            if is_edge {
                edges.push((i, spec.color, 0.86));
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
        let opaque = mat.opacity >= 0.995;
        let order = (!opaque && mat.all_layers).then(|| sort_surface_triangles(pos_screen, tris));
        self.as_band_mut().draw_surface_mesh_ordered(
            pos_screen,
            nrm_view,
            vert_colors,
            tris,
            order.as_deref(),
            mat,
        );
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
                    let a = (self.buf.sf_a[i] as u32).max(220);
                    let premul = scale_rgb(col, a);
                    self.buf.sf_px[i] = lerp(self.buf.sf_px[i], premul, strength);
                    self.buf.sf_a[i] = a as u8;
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