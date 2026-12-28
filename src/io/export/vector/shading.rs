//! Pure-math 3D shading and color interpolation helpers for pure-vector SVG/EPS export.

use super::{ExportBg, ExportSurfaceRig};
use crate::chem::{dot, len};
use std::f32::consts::FRAC_PI_2;

pub(super) const SPHERE_STOP_T: [f32; 7] = [0.0, 0.14, 0.30, 0.50, 0.72, 0.88, 1.0];
pub(super) const CYL_STOP_T: [f32; 7] = [0.0, 0.14, 0.30, 0.50, 0.70, 0.86, 1.0];

pub(super) struct SphereShading {
    /// Highlight focal offset `(fx, fy)` on the unit disk in view space (`+X` right, `+Y` up).
    pub(super) focal: (f32, f32),
    pub(super) stops: [(f32, u32); 7],
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) unlit: bool,
}

pub(super) struct CylShading {
    pub(super) stops: [(f32, u32); 7],
    pub(super) unlit: bool,
}

#[derive(Clone, Copy)]
pub(super) struct SurfaceLightParams<'a> {
    pub(super) rig: Option<&'a ExportSurfaceRig>,
    pub(super) opacity: f32,
    pub(super) ambient: f32,
    pub(super) diffuse: f32,
    pub(super) specular: f32,
    pub(super) shininess: f32,
    pub(super) rim_strength: f32,
    pub(super) cel_bands: u8,
}

pub(super) struct TriGradient {
    pub(super) x1: f32,
    pub(super) y1: f32,
    pub(super) x2: f32,
    pub(super) y2: f32,
    pub(super) c0: u32,
    pub(super) mid: Option<(f32, u32)>,
    pub(super) c1: u32,
}

#[inline]
pub(super) fn rgb_f(c: u32) -> (f32, f32, f32) {
    (
        ((c >> 16) & 255) as f32 / 255.0,
        ((c >> 8) & 255) as f32 / 255.0,
        (c & 255) as f32 / 255.0,
    )
}

#[inline]
pub(super) fn pack_rgb(r: f32, g: f32, b: f32) -> u32 {
    let ro = (r.clamp(0.0, 1.0) * 255.0).round() as u32;
    let go = (g.clamp(0.0, 1.0) * 255.0).round() as u32;
    let bo = (b.clamp(0.0, 1.0) * 255.0).round() as u32;
    (ro << 16) | (go << 8) | bo
}

#[inline]
pub(super) fn blend_rgb(a: u32, b: u32, t: f32) -> u32 {
    let t = t.clamp(0.0, 1.0);
    let (ar, ag, ab) = rgb_f(a);
    let (br, bg, bb) = rgb_f(b);
    pack_rgb(ar + (br - ar) * t, ag + (bg - ag) * t, ab + (bb - ab) * t)
}

#[inline]
pub(super) fn apply_depth_cue(color: u32, bg: u32, z_norm: f32, strength: f32) -> u32 {
    let f = (z_norm.clamp(0.0, 1.0) * strength.clamp(0.0, 1.0)).clamp(0.0, 0.85);
    blend_rgb(color, bg, f)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn normalize_or_default(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l = len(v);
    if l > 1e-6 && l.is_finite() {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        fallback
    }
}

fn quantize_cel(v: f32, bands: u8) -> f32 {
    if bands == 0 {
        return v;
    }
    let b = bands as f32;
    (((v * b).floor() + 0.5) / b).clamp(0.18, 1.0)
}

pub(super) fn compute_sphere_shading(
    base: u32,
    key_light: [f32; 3],
    metallic: f32,
    roughness: f32,
    cel_bands: u8,
    unlit: bool,
) -> SphereShading {
    let l = normalize_or_default(key_light, [-0.371_390_7, 0.433_289_1, 0.821_125_2]);
    let h = normalize_or_default([l[0], l[1], l[2] + 1.0], [0.0, 0.0, 1.0]);
    // On a unit sphere, normal H projects to disk coordinate (H.x, H.y); blend slightly toward L
    // for natural top-left studio highlight placement while keeping the focal circle well inside r=1.
    let mut fx = h[0] * 1.15;
    let mut fy = h[1] * 1.15;
    let fl = fx.hypot(fy);
    if fl > 0.48 {
        let s = 0.48 / fl;
        fx *= s;
        fy *= s;
    }

    if unlit {
        let stops = SPHERE_STOP_T.map(|t| (t, base));
        return SphereShading {
            focal: (fx, fy),
            stops,
            unlit: true,
        };
    }

    let m = metallic.clamp(0.0, 1.0);
    let rgh = roughness.clamp(0.04, 1.0);
    let (br, bg, bb) = rgb_f(base);
    let (sr, sg, sb) = rgb_f(blend_rgb(0xffffff, blend_rgb(base, 0xffffff, 0.45), m));
    let ambient = lerp(0.32, 0.12, m);
    let diff_w = lerp(0.60, 0.52, m);
    let shininess = lerp(72.0, 6.0, rgh);
    let spec_w = lerp(0.58, 0.08, rgh) * (1.0 + 0.45 * m);

    let stops = SPHERE_STOP_T.map(|t| {
        let cos_a = (1.0 - t * t).max(0.0).sqrt();
        let diff_term = quantize_cel(cos_a, cel_bands);
        let mut lit = ambient + diff_w * diff_term;
        if m > 0.25 {
            // Metals exhibit a deeper mid-limb shadow band plus a soft horizon reflection bounce.
            let dip = 1.0 - 0.32 * m * (-((t - 0.85) / 0.18).powi(2)).exp();
            lit *= dip;
            if t >= 0.99 {
                lit += 0.07 * m;
            }
        }
        let spec = if cel_bands > 0 {
            if cos_a > 0.965 { spec_w * 0.85 } else { 0.0 }
        } else {
            spec_w * cos_a.powf(shininess)
        };
        let col = pack_rgb(br * lit + sr * spec, bg * lit + sg * spec, bb * lit + sb * spec);
        (t, col)
    });

    SphereShading {
        focal: (fx, fy),
        stops,
        unlit: false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_cylinder_shading(
    base: u32,
    axis_2d: (f32, f32),
    slant: f32,
    key_light: [f32; 3],
    metallic: f32,
    roughness: f32,
    cel_bands: u8,
    unlit: bool,
) -> CylShading {
    if unlit {
        let stops = CYL_STOP_T.map(|t| (t, base));
        return CylShading { stops, unlit: true };
    }

    let al = axis_2d.0.hypot(axis_2d.1);
    let (tx, ty) = if al > 1e-6 && al.is_finite() {
        (axis_2d.0 / al, axis_2d.1 / al)
    } else {
        (1.0, 0.0)
    };
    let uz = slant.clamp(0.0, 0.999);
    let uxy = (1.0 - uz * uz).max(0.0).sqrt();
    // Orthonormal cross-section basis in view space (+X right, +Y up, +Z toward viewer):
    // u = 0 maps to screen left edge L = mid + r*(-ty, tx) -> view (-ty, -tx, 0) = -e1_right
    // u = 1 maps to screen right edge R = mid - r*(-ty, tx) -> view (ty, tx, 0) = +e1_right
    // u = 0.5 maps to front ridge facing viewer e2 = (-tx*uz, ty*uz, uxy)
    let e1_right = [ty, tx, 0.0];
    let e2 = [-tx * uz, ty * uz, uxy];

    let l = normalize_or_default(key_light, [-0.371_390_7, 0.433_289_1, 0.821_125_2]);
    let h = normalize_or_default([l[0], l[1], l[2] + 1.0], [0.0, 0.0, 1.0]);
    let m = metallic.clamp(0.0, 1.0);
    let rgh = roughness.clamp(0.04, 1.0);
    let (br, bg, bb) = rgb_f(base);
    let (sr, sg, sb) = rgb_f(blend_rgb(0xffffff, blend_rgb(base, 0xffffff, 0.45), m));
    let ambient = lerp(0.30, 0.14, m);
    let diff_w = lerp(0.64, 0.54, m);
    let shininess = lerp(56.0, 6.0, rgh);
    let spec_w = lerp(0.46, 0.06, rgh) * (1.0 + 0.40 * m);

    let stops = CYL_STOP_T.map(|u| {
        let phi = (2.0 * u - 1.0) * FRAC_PI_2;
        let (sp, cp) = phi.sin_cos();
        let n = [
            sp * e1_right[0] + cp * e2[0],
            sp * e1_right[1] + cp * e2[1],
            sp * e1_right[2] + cp * e2[2],
        ];
        let ndotl = (0.68 * dot(n, l).max(0.0) + 0.32 * n[2].max(0.0)).clamp(0.0, 1.0);
        let diff_term = quantize_cel(ndotl, cel_bands);
        let lit = ambient + diff_w * diff_term;
        let ndoth = dot(n, h).max(0.0);
        let spec = if cel_bands > 0 {
            if ndoth > 0.94 { spec_w * 0.8 } else { 0.0 }
        } else {
            spec_w * ndoth.powf(shininess)
        };
        let col = pack_rgb(br * lit + sr * spec, bg * lit + sg * spec, bb * lit + sb * spec);
        (u, col)
    });

    CylShading {
        stops,
        unlit: false,
    }
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    let cl = c.clamp(0.0, 1.0);
    if cl <= 0.003_130_8 {
        cl * 12.92
    } else {
        1.055 * cl.powf(1.0 / 2.4) - 0.055
    }
}

pub(super) fn bg_color_at(bg: ExportBg, w: f32, h: f32, sx: f32, sy: f32) -> u32 {
    match bg {
        ExportBg::Solid(c) => c,
        ExportBg::Transparent => 0xffffff,
        ExportBg::VerticalGradient { top, bottom } => {
            blend_rgb(top, bottom, (sy / h.max(1.0)).clamp(0.0, 1.0))
        }
        ExportBg::RadialVignette { center, edge } => {
            let max_r = (w.hypot(h) * 0.55).max(1.0);
            let dist = (sx - w * 0.5).hypot(sy - h * 0.5);
            blend_rgb(center, edge, (dist / max_r).clamp(0.0, 1.0))
        }
    }
}

pub(super) fn shade_surface_point(
    base: u32,
    n_view: [f32; 3],
    params: &SurfaceLightParams<'_>,
) -> (u32, f32) {
    let mut n = normalize_or_default(n_view, [0.0, 0.0, 1.0]);
    if n[2] < 0.0 {
        n = [-n[0], -n[1], -n[2]];
    }
    let fresnel = (1.0 - n[2]).clamp(0.0, 1.0).powi(3);
    let shininess = params.shininess.max(1.0);

    let col = match params.rig {
        None => {
            const L1: [f32; 3] = [-0.371_390_7, 0.433_289_1, 0.821_125_2];
            const H1: [f32; 3] = [-0.194_681_4, 0.227_128_3, 0.954_203_9];
            let raw_diff = 0.72 * dot(n, L1).max(0.0) + 0.28 * n[2];
            let diff = quantize_cel(raw_diff, params.cel_bands);
            let ndoth = dot(n, H1).max(0.0);
            let spec = if params.specular > 1e-3 && ndoth > 0.01 {
                params.specular * ndoth.powf(shininess)
            } else {
                0.0
            };
            let rim_glow = params.rim_strength * 0.28 * fresnel;
            let lit = params.ambient + params.diffuse * diff;
            let (r, g, b) = rgb_f(base);
            let add = spec + rim_glow;
            pack_rgb(r * lit + add, g * lit + add, b * lit + add)
        }
        Some(rig) => {
            let (sr, sg, sb) = rgb_f(base);
            let albedo = [srgb_to_linear(sr), srgb_to_linear(sg), srgb_to_linear(sb)];
            let mut lo = [0.0f32; 3];
            for light in &rig.lights {
                if light.intensity <= 1e-3 {
                    continue;
                }
                let l_dir = normalize_or_default(light.dir, [0.0, 0.0, 1.0]);
                let l_col = [
                    light.color[0] * light.intensity,
                    light.color[1] * light.intensity,
                    light.color[2] * light.intensity,
                ];
                let mut ndotl = dot(n, l_dir).max(0.0);
                if params.cel_bands > 0 {
                    let b = params.cel_bands as f32;
                    ndotl = (((ndotl * b).floor() + 0.5) / b).clamp(0.15, 1.0);
                }
                if ndotl > 1e-4 {
                    let diff_k = params.diffuse * 0.48 * ndotl;
                    let spec_k = if params.specular > 1e-3 {
                        let h_vec = normalize_or_default(
                            [l_dir[0], l_dir[1], l_dir[2] + 1.0],
                            [0.0, 0.0, 1.0],
                        );
                        let ndoth = dot(n, h_vec).max(0.0);
                        if ndoth > 0.01 {
                            params.specular * 0.45 * ndoth.powf(shininess) * ndotl
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    for k in 0..3 {
                        lo[k] += (albedo[k] * diff_k + spec_k) * l_col[k];
                    }
                }
            }
            let hemi_t = (n[1] * 0.5 + 0.5).clamp(0.0, 1.0);
            let amb_scale = rig.ambient_strength * (0.45 + params.ambient * 1.1);
            let rim_scale = params.rim_strength * 0.28 * fresnel * (0.4 + 0.6 * rig.env_strength);
            let exp = rig.exposure.max(0.05);
            let mut out_srgb = [0.0f32; 3];
            for k in 0..3 {
                let hemi = lerp(rig.ambient_ground[k], rig.ambient_sky[k], hemi_t) * amb_scale;
                let rim = rig.ambient_sky[k] * rim_scale;
                let x = (lo[k] + albedo[k] * hemi + rim).max(0.0) * exp;
                let mapped = ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
                out_srgb[k] = linear_to_srgb(mapped);
            }
            pack_rgb(out_srgb[0], out_srgb[1], out_srgb[2])
        }
    };

    let alpha = if params.opacity >= 0.995 {
        1.0
    } else {
        (params.opacity + params.rim_strength * (1.0 - params.opacity) * fresnel).clamp(0.0, 1.0)
    };
    (col, alpha)
}

#[inline]
fn max_channel_diff(a: u32, b: u32) -> u32 {
    let dr = ((a >> 16) & 255).abs_diff((b >> 16) & 255);
    let dg = ((a >> 8) & 255).abs_diff((b >> 8) & 255);
    let db = (a & 255).abs_diff(b & 255);
    dr.max(dg).max(db)
}

/// Fit an exact 2D affine `<linearGradient>` across a triangle's 3 shaded vertex colors.
/// Returns `None` for near-uniform or degenerate/sliver triangles (safe solid-fill fallback).
pub(super) fn fit_triangle_gradient(pts: [(f32, f32); 3], cols: [u32; 3]) -> Option<TriGradient> {
    let spread = max_channel_diff(cols[0], cols[1])
        .max(max_channel_diff(cols[1], cols[2]))
        .max(max_channel_diff(cols[2], cols[0]));
    if spread <= 2 {
        return None;
    }

    let c = [rgb_f(cols[0]), rgb_f(cols[1]), rgb_f(cols[2])];
    let pairs = [
        (c[1].0 - c[0].0, c[1].1 - c[0].1, c[1].2 - c[0].2),
        (c[2].0 - c[1].0, c[2].1 - c[1].1, c[2].2 - c[1].2),
        (c[2].0 - c[0].0, c[2].1 - c[0].1, c[2].2 - c[0].2),
    ];
    let mut best_axis = pairs[0];
    let mut best_l2 = 0.0f32;
    for p in pairs {
        let l2 = p.0 * p.0 + p.1 * p.1 + p.2 * p.2;
        if l2 > best_l2 {
            best_l2 = l2;
            best_axis = p;
        }
    }
    if best_l2 < 1e-8 {
        return None;
    }
    let inv_l = 1.0 / best_l2.sqrt();
    let axis = (best_axis.0 * inv_l, best_axis.1 * inv_l, best_axis.2 * inv_l);
    let mean = (
        (c[0].0 + c[1].0 + c[2].0) / 3.0,
        (c[0].1 + c[1].1 + c[2].1) / 3.0,
        (c[0].2 + c[1].2 + c[2].2) / 3.0,
    );
    let s = [
        (c[0].0 - mean.0) * axis.0 + (c[0].1 - mean.1) * axis.1 + (c[0].2 - mean.2) * axis.2,
        (c[1].0 - mean.0) * axis.0 + (c[1].1 - mean.1) * axis.1 + (c[1].2 - mean.2) * axis.2,
        (c[2].0 - mean.0) * axis.0 + (c[2].1 - mean.1) * axis.1 + (c[2].2 - mean.2) * axis.2,
    ];

    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| s[i].total_cmp(&s[j]));
    let (ia, ib, ic) = (order[0], order[1], order[2]);
    let ds_total = s[ic] - s[ia];
    if ds_total <= 1e-6 {
        return None;
    }

    let pa = pts[ia];
    let pb = pts[ib];
    let pc = pts[ic];
    let (dx1, dy1, ds1) = (pb.0 - pa.0, pb.1 - pa.1, s[ib] - s[ia]);
    let (dx2, dy2, ds2) = (pc.0 - pa.0, pc.1 - pa.1, ds_total);
    let det = dx1 * dy2 - dy1 * dx2;
    if det.abs() < 1e-4 {
        return None;
    }
    let gx = (ds1 * dy2 - dy1 * ds2) / det;
    let gy = (dx1 * ds2 - ds1 * dx2) / det;
    let g2 = gx * gx + gy * gy;
    if !g2.is_finite() || g2 < 1e-10 {
        return None;
    }
    let scale = ds_total / g2;
    let x1 = pa.0;
    let y1 = pa.1;
    let x2 = x1 + gx * scale;
    let y2 = y1 + gy * scale;
    if !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite() {
        return None;
    }
    if (x2 - x1).hypot(y2 - y1) < 0.25 {
        return None;
    }

    let t_b = (ds1 / ds_total).clamp(0.0, 1.0);
    let mid = if t_b > 0.06 && t_b < 0.94 {
        let interp = blend_rgb(cols[ia], cols[ic], t_b);
        (max_channel_diff(cols[ib], interp) > 2).then_some((t_b, cols[ib]))
    } else {
        None
    };

    Some(TriGradient {
        x1,
        y1,
        x2,
        y2,
        c0: cols[ia],
        mid,
        c1: cols[ic],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_sphere_shades_smoothly_toward_limb() {
        let s = compute_sphere_shading(0xffffff, [-0.3714, 0.4333, 0.8211], 0.0, 0.25, 0, false);
        assert!(!s.unlit);
        let (r0, _, _) = rgb_f(s.stops[0].1);
        let (r_mid, _, _) = rgb_f(s.stops[3].1);
        let (r_limb, _, _) = rgb_f(s.stops[6].1);
        assert!(
            r0 > r_mid && r_mid > r_limb,
            "expected smooth falloff: {r0} > {r_mid} > {r_limb}"
        );
        assert!(
            r_mid < 0.94 && r_limb < 0.65,
            "white H atom must not look flat white: mid={r_mid}, limb={r_limb}"
        );
    }

    #[test]
    fn metallic_vs_matte_sphere_shading_differs_cleanly() {
        let l = [-0.3714, 0.4333, 0.8211];
        let metal = compute_sphere_shading(0x909090, l, 1.0, 0.15, 0, false);
        let matte = compute_sphere_shading(0x909090, l, 0.0, 0.90, 0, false);
        assert!(
            rgb_f(metal.stops[0].1).0 > rgb_f(matte.stops[0].1).0,
            "metal highlight brighter than matte"
        );
        assert!(
            rgb_f(metal.stops[5].1).0 < rgb_f(matte.stops[5].1).0,
            "metal limb shadow deeper than matte"
        );
    }

    #[test]
    fn unlit_and_cel_shading_modes_work_for_spheres_and_cylinders() {
        let l = [-0.3714, 0.4333, 0.8211];
        let flat = compute_sphere_shading(0x3050f8, l, 0.0, 0.25, 0, true);
        assert!(flat.unlit);
        assert!(flat.stops.iter().all(|&(_, c)| c == 0x3050f8));

        let cyl = compute_cylinder_shading(0x3050f8, (1.0, 0.0), 0.3, l, 0.0, 0.25, 0, false);
        assert!(!cyl.unlit);
        let b_edge_l = rgb_f(cyl.stops[0].1).2;
        let b_center = rgb_f(cyl.stops[3].1).2;
        let b_edge_r = rgb_f(cyl.stops[6].1).2;
        assert!(
            b_center > b_edge_l && b_center > b_edge_r,
            "cylinder ridge brighter than edges"
        );

        let sp = SurfaceLightParams {
            rig: None,
            opacity: 0.85,
            ambient: 0.28,
            diffuse: 0.72,
            specular: 0.45,
            shininess: 36.0,
            rim_strength: 0.2,
            cel_bands: 0,
        };
        let front = shade_surface_point(0x2563eb, [0.0, 0.0, 1.0], &sp);
        let grazed = shade_surface_point(0x2563eb, [1.0, 0.0, 0.0], &sp);
        assert_ne!(front.0, grazed.0);
        assert!(grazed.1 > front.1);
        let zero = shade_surface_point(0x2563eb, [0.0, 0.0, 0.0], &sp);
        assert_eq!(zero, front);
    }

    #[test]
    fn fit_triangle_gradient_handles_uniform_degenerate_and_affine_triangles() {
        let tri = [(0.0, 0.0), (100.0, 0.0), (0.0, 100.0)];
        assert!(fit_triangle_gradient(tri, [0x2563eb, 0x2563eb, 0x2563eb]).is_none());
        let degen = [(10.0, 10.0), (20.0, 20.0), (30.0, 30.0)];
        assert!(fit_triangle_gradient(degen, [0x102030, 0x406080, 0x90b0ff]).is_none());

        let c0 = pack_rgb(0.2, 0.2, 0.2);
        let c1 = pack_rgb(0.6, 0.6, 0.6);
        let c2 = pack_rgb(1.0, 1.0, 1.0);
        let g = fit_triangle_gradient(tri, [c0, c1, c2])
            .expect("non-uniform triangle must fit gradient");
        assert!(g.x1.is_finite() && g.y1.is_finite() && g.x2.is_finite() && g.y2.is_finite());
        let dx = g.x2 - g.x1;
        let dy = g.y2 - g.y1;
        let l2 = dx * dx + dy * dy;
        assert!(l2 > 1.0);
        let t_at = |p: (f32, f32)| ((p.0 - g.x1) * dx + (p.1 - g.y1) * dy) / l2;
        assert!((t_at(tri[0]) - 0.0).abs() < 1e-3);
        assert!((t_at(tri[1]) - 0.5).abs() < 1e-3);
        assert!((t_at(tri[2]) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn fit_triangle_gradient_rejects_subpixel_sliver_rounding_to_zero() {
        let sliver = [(100.0, 200.0), (150.0, 200.0), (125.0, 200.004)];
        assert!(
            fit_triangle_gradient(sliver, [0x202020, 0x202020, 0x808080]).is_none(),
            "sub-quarter-pixel sliver gradient would round to x1==x2 && y1==y2 in SVG"
        );
    }

    #[test]
    fn headlight_surface_matches_canonical_live_shader_and_fresnel_alpha() {
        let glass = SurfaceLightParams {
            rig: None,
            opacity: 0.35,
            ambient: 0.20,
            diffuse: 0.55,
            specular: 0.90,
            shininess: 72.0,
            rim_strength: 0.80,
            cel_bands: 0,
        };
        let (col_center, alpha_center) = shade_surface_point(0x3b82f6, [0.0, 0.0, 1.0], &glass);
        assert!(
            (alpha_center - 0.35).abs() < 1e-5,
            "center normal must keep base opacity 0.35, got {alpha_center}"
        );
        let (col_rim, alpha_rim) = shade_surface_point(0x3b82f6, [1.0, 0.0, 0.0], &glass);
        assert!(
            alpha_rim > 0.80 && (alpha_rim - 0.87).abs() < 1e-4,
            "grazing normal must boost Fresnel alpha to 0.87, got {alpha_rim}"
        );
        assert_ne!(col_center, col_rim);

        // Exact match with mesh.wgsl canonical L1 / H1 at center normal [0, 0, 1]
        let l1 = [-0.371_390_7_f32, 0.433_289_1, 0.821_125_2];
        let h1 = [-0.194_681_4_f32, 0.227_128_3, 0.954_203_9];
        let diff = 0.72 * l1[2] + 0.28 * 1.0;
        let spec = 0.90 * h1[2].powf(72.0);
        let lit = 0.20 + 0.55 * diff;
        let (br, bg, bb) = rgb_f(0x3b82f6);
        let expected = pack_rgb(br * lit + spec, bg * lit + spec, bb * lit + spec);
        assert_eq!(col_center, expected);

        let mut opaque = glass;
        opaque.opacity = 1.0;
        let (_, alpha_opaque) = shade_surface_point(0x3b82f6, [1.0, 0.0, 0.0], &opaque);
        assert_eq!(alpha_opaque, 1.0);
    }

    #[test]
    fn pbr_surface_rig_applies_multilight_hemisphere_and_aces_tonemap() {
        use crate::io::export::vector::{ExportLight, ExportSurfaceRig};

        let rig = ExportSurfaceRig {
            lights: [
                ExportLight {
                    dir: [-0.371_390_7, 0.433_289_1, 0.821_125_2],
                    color: [1.0, 0.97, 0.92],
                    intensity: 2.2,
                },
                ExportLight {
                    dir: [0.40, 0.22, 0.89],
                    color: [0.80, 0.88, 1.0],
                    intensity: 0.95,
                },
                ExportLight {
                    dir: [0.25, 0.72, -0.65],
                    color: [0.95, 0.98, 1.0],
                    intensity: 1.35,
                },
                ExportLight {
                    dir: [0.0, 0.98, 0.20],
                    color: [1.0, 1.0, 1.0],
                    intensity: 0.35,
                },
            ],
            ambient_sky: [0.94, 0.96, 1.0],
            ambient_ground: [0.55, 0.58, 0.64],
            ambient_strength: 0.28,
            env_strength: 0.95,
            exposure: 1.0,
        };

        let params_lo = SurfaceLightParams {
            rig: Some(&rig),
            opacity: 0.72,
            ambient: 0.32,
            diffuse: 0.68,
            specular: 0.35,
            shininess: 12.0,
            rim_strength: 0.15,
            cel_bands: 0,
        };
        let (c_exp1, a1) = shade_surface_point(0x2563eb, [0.35, 0.20, 0.91], &params_lo);
        let (c_head, _) = shade_surface_point(
            0x2563eb,
            [0.35, 0.20, 0.91],
            &SurfaceLightParams {
                rig: None,
                ..params_lo
            },
        );
        assert_ne!(c_exp1, c_head, "4-light studio rig should differ from canonical Headlight");
        assert!(a1 > 0.72 && a1 < 0.76);

        let mut rig_hi = rig;
        rig_hi.exposure = 1.6;
        let params_hi = SurfaceLightParams {
            rig: Some(&rig_hi),
            ..params_lo
        };
        let (c_exp_hi, _) = shade_surface_point(0x2563eb, [0.35, 0.20, 0.91], &params_hi);
        assert!(
            rgb_f(c_exp_hi).2 > rgb_f(c_exp1).2,
            "higher exposure must brighten tonemapped output"
        );
    }

    #[test]
    fn bg_color_at_evaluates_solid_vertical_gradient_and_radial_vignette() {
        use crate::io::export::vector::ExportBg;

        assert_eq!(bg_color_at(ExportBg::Solid(0x123456), 400.0, 300.0, 80.0, 90.0), 0x123456);
        assert_eq!(bg_color_at(ExportBg::Transparent, 400.0, 300.0, 80.0, 90.0), 0xffffff);

        let vg = ExportBg::VerticalGradient {
            top: 0xffffff,
            bottom: 0x000000,
        };
        assert_eq!(bg_color_at(vg, 400.0, 300.0, 200.0, 0.0), 0xffffff);
        assert_eq!(bg_color_at(vg, 400.0, 300.0, 200.0, 300.0), 0x000000);
        let mid = bg_color_at(vg, 400.0, 300.0, 200.0, 150.0);
        assert!((rgb_f(mid).0 - 0.5).abs() < 0.01);

        let rv = ExportBg::RadialVignette {
            center: 0xffffff,
            edge: 0x203040,
        };
        assert_eq!(bg_color_at(rv, 400.0, 300.0, 200.0, 150.0), 0xffffff);
        let corner = bg_color_at(rv, 400.0, 300.0, 0.0, 0.0);
        assert!(rgb_f(corner).0 < 0.35, "vignette corner must darken toward edge color");
    }
}
