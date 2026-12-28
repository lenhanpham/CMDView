//! Pure-Rust scalable 2D vector exporters (SVG 1.1 and EPSF 3.0) from the live 3D visualization.

mod eps;
mod shading;
mod svg;

use crate::chem::{cross, dot, len, sub};
use shading::{apply_depth_cue, blend_rgb, shade_surface_point, SurfaceLightParams};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ExportBondKind {
    Solid(u8),
    Aromatic,
    Dative,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ExportBg {
    Solid(u32),
    VerticalGradient { top: u32, bottom: u32 },
    RadialVignette { center: u32, edge: u32 },
    Transparent,
}

pub(crate) struct ExportAtom {
    pub(crate) pos: [f32; 3],
    pub(crate) radius: f32,
    pub(crate) color: u32,
    pub(crate) text_color: u32,
    pub(crate) label: String,
    pub(crate) metallic: f32,
    pub(crate) roughness: f32,
    pub(crate) outlined: bool,
    pub(crate) picked: bool,
    pub(crate) cel_bands: u8,
    pub(crate) unlit: bool,
}

pub(crate) struct ExportBond {
    pub(crate) a: [f32; 3],
    pub(crate) b: [f32; 3],
    pub(crate) side: [f32; 3],
    pub(crate) radius_a: f32,
    pub(crate) radius_b: f32,
    pub(crate) color_a: u32,
    pub(crate) color_b: u32,
    pub(crate) kind: ExportBondKind,
    pub(crate) metallic: f32,
    pub(crate) roughness: f32,
    pub(crate) cel_bands: u8,
    pub(crate) unlit: bool,
}

pub(crate) struct ExportArrow {
    pub(crate) start: [f32; 3],
    pub(crate) tip: [f32; 3],
    pub(crate) start_radius: f32,
    pub(crate) color: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ExportLight {
    pub(crate) dir: [f32; 3],
    pub(crate) color: [f32; 3],
    pub(crate) intensity: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ExportSurfaceRig {
    pub(crate) lights: [ExportLight; 4],
    pub(crate) ambient_sky: [f32; 3],
    pub(crate) ambient_ground: [f32; 3],
    pub(crate) ambient_strength: f32,
    pub(crate) env_strength: f32,
    pub(crate) exposure: f32,
}

pub(crate) struct ExportSurface {
    pub(crate) group_id: usize,
    pub(crate) pos: Vec<[f32; 3]>,
    pub(crate) nrm: Vec<[f32; 3]>,
    pub(crate) tri: Vec<[u32; 3]>,
    pub(crate) colors: Vec<u32>,
    pub(crate) opacity: f32,
    pub(crate) wireframe: bool,
    pub(crate) mesh_overlay: bool,
    pub(crate) dots: bool,
    pub(crate) flat_shading: bool,
    pub(crate) all_layers: bool,
    pub(crate) ambient: f32,
    pub(crate) diffuse: f32,
    pub(crate) specular: f32,
    pub(crate) shininess: f32,
    pub(crate) rim_strength: f32,
    pub(crate) cel_bands: u8,
    pub(crate) outline: bool,
    pub(crate) outline_width: f32,
    pub(crate) outline_color: u32,
}

pub(crate) struct ExportScene {
    pub(crate) width: i32,
    pub(crate) height: i32,
    pub(crate) rot: [[f32; 3]; 3],
    pub(crate) k: f32,
    pub(crate) pan_x: f32,
    pub(crate) pan_y: f32,
    pub(crate) perspective: Option<f32>,
    pub(crate) background: ExportBg,
    pub(crate) key_light: [f32; 3],
    pub(crate) surface_rig: Option<ExportSurfaceRig>,
    pub(crate) depth_cue: bool,
    pub(crate) depth_cue_strength: f32,
    pub(crate) outline_color: u32,
    pub(crate) outline_width: f32,
    pub(crate) show_axes: bool,
    pub(crate) axes_origin: Option<(f32, f32)>,
    pub(crate) axes_scale: f32,
    pub(crate) atoms: Vec<ExportAtom>,
    pub(crate) bonds: Vec<ExportBond>,
    pub(crate) arrows: Vec<ExportArrow>,
    pub(crate) cell_corners: Option<[[f32; 3]; 8]>,
    pub(crate) surfaces: Vec<ExportSurface>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SphereProj {
    pub(super) cx: f32,
    pub(super) cy: f32,
    pub(super) rx: f32,
    pub(super) ry: f32,
    pub(super) rot_deg: f32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CylGeom {
    pub(super) x0: f32,
    pub(super) y0: f32,
    pub(super) r0: f32,
    pub(super) x1: f32,
    pub(super) y1: f32,
    pub(super) r1: f32,
    pub(super) slant: f32,
    pub(super) cap_start: bool,
    pub(super) cap_end: bool,
    pub(super) extend_end_px: f32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CylPath {
    pub(super) l0: (f32, f32),
    pub(super) l1: (f32, f32),
    pub(super) r1: (f32, f32),
    pub(super) r0: (f32, f32),
    pub(super) start_arc: [(f32, f32); 7],
    pub(super) end_arc: Option<[(f32, f32); 7]>,
    pub(super) grad_a: (f32, f32),
    pub(super) grad_b: (f32, f32),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DepthKey {
    pub(super) z: f32,
    pub(super) priority: u8,
}

impl DepthKey {
    fn cmp_key(&self, other: &Self) -> Ordering {
        self.z
            .total_cmp(&other.z)
            .then_with(|| self.priority.cmp(&other.priority))
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SurfaceTri {
    pub(super) surf_idx: usize,
    pub(super) pts: [(f32, f32); 3],
    pub(super) zs: [f32; 3],
    pub(super) cols: [u32; 3],
    pub(super) alphas: [f32; 3],
    pub(super) z: f32,
}

#[derive(Clone, Debug)]
pub(super) struct FrontSurfaceGroup {
    pub(super) group_id: usize,
    pub(super) base_opacity: f32,
    pub(super) has_fresnel_alpha: bool,
    pub(super) tris: Vec<SurfaceTri>,
}

pub(super) enum DrawPrim<'a> {
    Atom {
        proj: SphereProj,
        color: u32,
        metallic: f32,
        roughness: f32,
        cel_bands: u8,
        unlit: bool,
        stroke_color: Option<u32>,
        stroke_width: f32,
    },
    Label {
        x: f32,
        y: f32,
        font_size: f32,
        color: u32,
        text: &'a str,
    },
    Cyl {
        geom: CylGeom,
        color: u32,
        metallic: f32,
        roughness: f32,
        cel_bands: u8,
        unlit: bool,
    },
    Seg {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        width: f32,
        color: u32,
    },
    FrontSurface(FrontSurfaceGroup),
    Tri {
        tri: SurfaceTri,
        opaque: bool,
    },
    Polyline {
        pts: Vec<(f32, f32)>,
        width: f32,
        color: u32,
        opacity: f32,
        backdrop: Option<u32>,
        closed: bool,
    },
    Dot {
        x: f32,
        y: f32,
        r: f32,
        color: u32,
    },
    Poly {
        pts: [(f32, f32); 3],
        color: u32,
    },
}

pub(super) fn bg_approx(bg: ExportBg) -> u32 {
    match bg {
        ExportBg::Solid(c) => c,
        ExportBg::VerticalGradient { top, bottom } => blend_rgb(top, bottom, 0.5),
        ExportBg::RadialVignette { center, edge } => blend_rgb(center, edge, 0.5),
        ExportBg::Transparent => 0xffffff,
    }
}

#[inline]
fn to_view(rot: &[[f32; 3]; 3], p: [f32; 3]) -> [f32; 3] {
    [dot(rot[0], p), dot(rot[1], p), dot(rot[2], p)]
}

#[inline]
fn project_view(scene: &ExportScene, v: [f32; 3]) -> (f32, f32, f32, f32) {
    let k_eff = if let Some(cam_dist) = scene.perspective {
        let dz = (cam_dist - v[2]).max(0.5);
        scene.k * (cam_dist / dz)
    } else {
        scene.k
    };
    let sx = scene.width as f32 * 0.5 + scene.pan_x + v[0] * k_eff;
    let sy = scene.height as f32 * 0.5 + scene.pan_y - v[1] * k_eff;
    (sx, sy, v[2], k_eff)
}

fn project(scene: &ExportScene, p: [f32; 3]) -> (f32, f32, f32, f32) {
    project_view(scene, to_view(&scene.rot, p))
}

/// Project a 3D sphere to its exact screen-space silhouette (circle in ortho, tangent-cone ellipse in perspective).
pub(super) fn project_sphere(
    scene: &ExportScene,
    pos: [f32; 3],
    radius: f32,
) -> Option<(SphereProj, f32)> {
    let v = to_view(&scene.rot, pos);
    let r = radius.max(0.0);
    let cx0 = scene.width as f32 * 0.5 + scene.pan_x;
    let cy0 = scene.height as f32 * 0.5 + scene.pan_y;

    if let Some(d) = scene.perspective {
        let zc = d - v[2];
        if zc <= r + 0.05 {
            return None;
        }
        let rho = v[0].hypot(v[1]);
        let denom = zc * zc - r * r;
        let f = scene.k * d;
        let rx = (f * r * (rho * rho + denom).sqrt() / denom).max(1.0);
        let ry = (f * r / denom.sqrt()).max(1.0);
        let (cx, cy, rot_deg) = if rho > 1e-5 {
            let x_shift = f * rho * zc / denom;
            let ux = v[0] / rho;
            let uy = -v[1] / rho;
            (cx0 + ux * x_shift, cy0 + uy * x_shift, uy.atan2(ux).to_degrees())
        } else {
            (cx0, cy0, 0.0)
        };
        Some((SphereProj { cx, cy, rx, ry, rot_deg }, v[2]))
    } else {
        let r_px = (r * scene.k).max(1.0);
        Some((
            SphereProj {
                cx: cx0 + v[0] * scene.k,
                cy: cy0 - v[1] * scene.k,
                rx: r_px,
                ry: r_px,
                rot_deg: 0.0,
            },
            v[2],
        ))
    }
}

/// Construct the closed cubic-Bezier cylinder silhouette path (with curved elliptical collar arcs)
/// and perpendicular cross-section gradient endpoints. Set `flip_y = Some(height)` for EPS (+Y up).
pub(super) fn cylinder_cubic_path(geom: &CylGeom, flip_y: Option<f32>) -> Option<CylPath> {
    const KAPPA: f32 = 0.552_284_8;
    let dx = geom.x1 - geom.x0;
    let dy = geom.y1 - geom.y0;
    let l2d = dx.hypot(dy);
    if !l2d.is_finite() || l2d < 0.15 {
        return None;
    }
    let tx = dx / l2d;
    let ty = dy / l2d;
    // Screen-space perpendicular (+Y down): matches shading::compute_cylinder_shading u=0 -> L, u=1 -> R
    let nx = -ty;
    let ny = tx;

    let r0 = geom.r0.max(0.5);
    let r1 = geom.r1.max(0.5);
    let slant = geom.slant.clamp(0.0, 1.0);

    let p0 = (geom.x0, geom.y0);
    let p1 = (geom.x1 + tx * geom.extend_end_px, geom.y1 + ty * geom.extend_end_px);

    let l0 = (p0.0 + nx * r0, p0.1 + ny * r0);
    let r0_pt = (p0.0 - nx * r0, p0.1 - ny * r0);
    let l1 = (p1.0 + nx * r1, p1.1 + ny * r1);
    let r1_pt = (p1.0 - nx * r1, p1.1 - ny * r1);

    // Start half-ellipse (r0_pt -> m0 -> l0) bowing backward along -t by e0 = r0 * slant
    let e0 = if geom.cap_start { r0 * slant } else { 0.0 };
    let m0 = (p0.0 - tx * e0, p0.1 - ty * e0);
    let start_arc = [
        r0_pt,
        (r0_pt.0 - tx * (KAPPA * e0), r0_pt.1 - ty * (KAPPA * e0)),
        (m0.0 - nx * (KAPPA * r0), m0.1 - ny * (KAPPA * r0)),
        m0,
        (m0.0 + nx * (KAPPA * r0), m0.1 + ny * (KAPPA * r0)),
        (l0.0 - tx * (KAPPA * e0), l0.1 - ty * (KAPPA * e0)),
        l0,
    ];

    // Optional end half-ellipse (l1 -> m1 -> r1_pt) bowing forward along +t by e1 = r1 * slant
    let end_arc = if geom.cap_end && r1 * slant > 0.05 {
        let e1 = r1 * slant;
        let m1 = (p1.0 + tx * e1, p1.1 + ty * e1);
        Some([
            l1,
            (l1.0 + tx * (KAPPA * e1), l1.1 + ty * (KAPPA * e1)),
            (m1.0 + nx * (KAPPA * r1), m1.1 + ny * (KAPPA * r1)),
            m1,
            (m1.0 - nx * (KAPPA * r1), m1.1 - ny * (KAPPA * r1)),
            (r1_pt.0 + tx * (KAPPA * e1), r1_pt.1 + ty * (KAPPA * e1)),
            r1_pt,
        ])
    } else {
        None
    };

    let mid = (0.5 * (p0.0 + p1.0), 0.5 * (p0.1 + p1.1));
    let r_mid = 0.5 * (r0 + r1);
    let grad_a = (mid.0 + nx * r_mid, mid.1 + ny * r_mid);
    let grad_b = (mid.0 - nx * r_mid, mid.1 - ny * r_mid);

    let map_pt = |pt: (f32, f32)| -> (f32, f32) {
        if let Some(hf) = flip_y {
            (pt.0, hf - pt.1)
        } else {
            pt
        }
    };

    Some(CylPath {
        l0: map_pt(l0),
        l1: map_pt(l1),
        r1: map_pt(r1_pt),
        r0: map_pt(r0_pt),
        start_arc: start_arc.map(map_pt),
        end_arc: end_arc.map(|arc| arc.map(map_pt)),
        grad_a: map_pt(grad_a),
        grad_b: map_pt(grad_b),
    })
}

#[inline]
fn sphere_trim_dist(radius: f32, lateral_off: f32, cyl_r: f32) -> f32 {
    if radius <= 1e-4 {
        return 0.0;
    }
    let r_eff = lateral_off.abs() + cyl_r;
    (radius * radius - r_eff * r_eff).max(0.0).sqrt()
}

fn scene_z_bounds(scene: &ExportScene) -> (f32, f32) {
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut include = |z: f32| {
        if z.is_finite() {
            z_min = z_min.min(z);
            z_max = z_max.max(z);
        }
    };
    for a in &scene.atoms {
        let vz = dot(scene.rot[2], a.pos);
        include(vz - a.radius);
        include(vz + a.radius);
    }
    for b in &scene.bonds {
        include(dot(scene.rot[2], b.a));
        include(dot(scene.rot[2], b.b));
    }
    for arr in &scene.arrows {
        include(dot(scene.rot[2], arr.start));
        include(dot(scene.rot[2], arr.tip));
    }
    for s in &scene.surfaces {
        for &p in &s.pos {
            include(dot(scene.rot[2], p));
        }
    }
    if !z_min.is_finite() || !z_max.is_finite() {
        (0.0, 1.0)
    } else {
        (z_min, z_max)
    }
}

const OCC_GRID_N: usize = 32;

struct OccTri {
    surf_idx: usize,
    group_id: usize,
    tri_idx: usize,
    front_translucent: bool,
    v3d: [[f32; 3]; 3],
    pts: [(f32, f32); 3],
    zs: [f32; 3],
    aabb: (f32, f32, f32, f32),
}

struct OccAtom {
    proj: SphereProj,
    vz: f32,
    radius_3d: f32,
}

impl OccAtom {
    #[inline]
    fn z_at(&self, x: f32, y: f32) -> Option<f32> {
        let dx = x - self.proj.cx;
        let dy = y - self.proj.cy;
        let rx = self.proj.rx.max(1e-3);
        let ry = self.proj.ry.max(1e-3);
        let (lx, ly) = if (rx - ry).abs() < 0.05 {
            (dx, dy)
        } else {
            let rad = self.proj.rot_deg.to_radians();
            let (s, c) = rad.sin_cos();
            (dx * c + dy * s, -dx * s + dy * c)
        };
        let u2 = (lx / rx) * (lx / rx) + (ly / ry) * (ly / ry);
        (u2 < 1.0).then(|| self.vz + self.radius_3d * (1.0 - u2).max(0.0).sqrt())
    }
}

struct OccGrid {
    w: f32,
    h: f32,
    tris: Vec<OccTri>,
    atoms: Vec<OccAtom>,
    tri_bins: Vec<Vec<usize>>,
    atom_bins: Vec<Vec<usize>>,
}

impl OccGrid {
    fn new(w: f32, h: f32) -> Self {
        let n2 = OCC_GRID_N * OCC_GRID_N;
        Self {
            w: w.max(1.0),
            h: h.max(1.0),
            tris: Vec::new(),
            atoms: Vec::new(),
            tri_bins: vec![Vec::new(); n2],
            atom_bins: vec![Vec::new(); n2],
        }
    }

    #[inline]
    fn bin_coord(v: f32, span: f32) -> Option<usize> {
        if !v.is_finite() || v < 0.0 || v > span {
            return None;
        }
        let b = ((v / span) * OCC_GRID_N as f32).floor() as isize;
        Some(b.clamp(0, OCC_GRID_N as isize - 1) as usize)
    }

    #[inline]
    fn bin_span(min_v: f32, max_v: f32, span: f32) -> Option<(usize, usize)> {
        if !min_v.is_finite() || !max_v.is_finite() || max_v < 0.0 || min_v > span {
            return None;
        }
        let b0 = (((min_v.max(0.0)) / span) * OCC_GRID_N as f32).floor() as isize;
        let b1 = (((max_v.min(span)) / span) * OCC_GRID_N as f32).floor() as isize;
        let lo = b0.clamp(0, OCC_GRID_N as isize - 1) as usize;
        let hi = b1.clamp(0, OCC_GRID_N as isize - 1) as usize;
        (lo <= hi).then_some((lo, hi))
    }

    fn push_tri(&mut self, t: OccTri) {
        let idx = self.tris.len();
        if let (Some((x0, x1)), Some((y0, y1))) = (
            Self::bin_span(t.aabb.0, t.aabb.2, self.w),
            Self::bin_span(t.aabb.1, t.aabb.3, self.h),
        ) {
            for gy in y0..=y1 {
                for gx in x0..=x1 {
                    self.tri_bins[gy * OCC_GRID_N + gx].push(idx);
                }
            }
        }
        self.tris.push(t);
    }

    fn push_atom(&mut self, a: OccAtom) {
        let r = a.proj.rx.max(a.proj.ry);
        let idx = self.atoms.len();
        if let (Some((x0, x1)), Some((y0, y1))) = (
            Self::bin_span(a.proj.cx - r, a.proj.cx + r, self.w),
            Self::bin_span(a.proj.cy - r, a.proj.cy + r, self.h),
        ) {
            for gy in y0..=y1 {
                for gx in x0..=x1 {
                    self.atom_bins[gy * OCC_GRID_N + gx].push(idx);
                }
            }
        }
        self.atoms.push(a);
    }

    fn is_silhouette_point_occluded(
        &self,
        surf_idx: usize,
        incident_tri_idx: usize,
        x: f32,
        y: f32,
        z: f32,
    ) -> bool {
        let (Some(gx), Some(gy)) = (Self::bin_coord(x, self.w), Self::bin_coord(y, self.h)) else {
            return false;
        };
        let cell = gy * OCC_GRID_N + gx;
        for &ti in &self.tri_bins[cell] {
            let ot = &self.tris[ti];
            if ot.surf_idx == surf_idx && ot.tri_idx == incident_tri_idx {
                continue;
            }
            if x < ot.aabb.0 - 0.05
                || x > ot.aabb.2 + 0.05
                || y < ot.aabb.1 - 0.05
                || y > ot.aabb.3 + 0.05
            {
                continue;
            }
            if let Some(zt) = barycentric_z(ot.pts, ot.zs, x, y)
                && zt > z + 0.06
            {
                return true;
            }
        }
        for &ai in &self.atom_bins[cell] {
            if let Some(za) = self.atoms[ai].z_at(x, y)
                && za > z + 0.05
            {
                return true;
            }
        }
        false
    }
}

#[inline]
fn barycentric_z(pts: [(f32, f32); 3], zs: [f32; 3], x: f32, y: f32) -> Option<f32> {
    let (x0, y0) = pts[0];
    let (x1, y1) = pts[1];
    let (x2, y2) = pts[2];
    let denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
    if denom.abs() < 1e-6 {
        return None;
    }
    let inv = 1.0 / denom;
    let w0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) * inv;
    let w1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) * inv;
    let w2 = 1.0 - w0 - w1;
    if w0 >= -1e-3 && w1 >= -1e-3 && w2 >= -1e-3 {
        Some(w0 * zs[0] + w1 * zs[1] + w2 * zs[2])
    } else {
        None
    }
}

#[inline]
fn segment_tri_hit(
    orig: [f32; 3],
    dir: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> Option<f32> {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let pvec = cross(dir, e2);
    let det = dot(e1, pvec);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub(orig, a);
    let u = dot(tvec, pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = cross(tvec, e1);
    let v = dot(dir, qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(e2, qvec) * inv_det;
    (0.04..=0.96).contains(&t).then_some(t)
}

#[inline]
fn rgb_max_channel_err(a: u32, b: u32) -> u32 {
    let dr = ((a >> 16) & 255).abs_diff((b >> 16) & 255);
    let dg = ((a >> 8) & 255).abs_diff((b >> 8) & 255);
    let db = (a & 255).abs_diff(b & 255);
    dr.max(dg).max(db)
}

#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = len(v);
    if l > 1e-6 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_phong_tris<F: Fn(u32, f32) -> u32>(
    depth: u8,
    surf_idx: usize,
    scene: &ExportScene,
    light_params: &SurfaceLightParams<'_>,
    cue: &F,
    v: [[f32; 3]; 3],
    p: [(f32, f32, f32); 3],
    n: [[f32; 3]; 3],
    base_c: [u32; 3],
    shaded: [(u32, f32); 3],
    out: &mut Vec<SurfaceTri>,
) {
    let e01 = (p[0].0 - p[1].0).hypot(p[0].1 - p[1].1);
    let e12 = (p[1].0 - p[2].0).hypot(p[1].1 - p[2].1);
    let e20 = (p[2].0 - p[0].0).hypot(p[2].1 - p[0].1);
    let max_edge = e01.max(e12).max(e20);
    let min_edge = if depth == 0 { 4.0 } else { 6.0 };
    let rgb_thresh = if depth == 0 { 6 } else { 10 };

    if depth < 2 && max_edge >= min_edge {
        let mid_edge = |a: usize, b: usize| {
            let vm = [
                0.5 * (v[a][0] + v[b][0]),
                0.5 * (v[a][1] + v[b][1]),
                0.5 * (v[a][2] + v[b][2]),
            ];
            let nm = norm3([
                n[a][0] + n[b][0],
                n[a][1] + n[b][1],
                n[a][2] + n[b][2],
            ]);
            let pm_full = project_view(scene, vm);
            let pm = (pm_full.0, pm_full.1, pm_full.2);
            let cm = if base_c[a] == base_c[b] {
                base_c[a]
            } else {
                blend_rgb(base_c[a], base_c[b], 0.5)
            };
            let (raw_col, alpha) = shade_surface_point(cm, nm, light_params);
            let sh = (cue(raw_col, pm.2), alpha);
            let g_col = blend_rgb(shaded[a].0, shaded[b].0, 0.5);
            let g_alpha = 0.5 * (shaded[a].1 + shaded[b].1);
            let err = rgb_max_channel_err(sh.0, g_col) > rgb_thresh
                || (sh.1 - g_alpha).abs() > 0.035;
            (vm, pm, nm, cm, sh, err)
        };

        let m01 = mid_edge(0, 1);
        let m12 = mid_edge(1, 2);
        let m20 = mid_edge(2, 0);
        let mut need_split = m01.5 || m12.5 || m20.5;

        if !need_split {
            let vc_z = (p[0].2 + p[1].2 + p[2].2) / 3.0;
            let nc = norm3([
                n[0][0] + n[1][0] + n[2][0],
                n[0][1] + n[1][1] + n[2][1],
                n[0][2] + n[1][2] + n[2][2],
            ]);
            let cc = if base_c[0] == base_c[1] && base_c[1] == base_c[2] {
                base_c[0]
            } else {
                blend_rgb(blend_rgb(base_c[0], base_c[1], 0.5), base_c[2], 1.0 / 3.0)
            };
            let (raw_cc, ac) = shade_surface_point(cc, nc, light_params);
            let sc = cue(raw_cc, vc_z);
            let gc = blend_rgb(blend_rgb(shaded[0].0, shaded[1].0, 0.5), shaded[2].0, 1.0 / 3.0);
            let ga = (shaded[0].1 + shaded[1].1 + shaded[2].1) / 3.0;
            need_split = rgb_max_channel_err(sc, gc) > rgb_thresh || (ac - ga).abs() > 0.035;
        }

        if need_split {
            emit_phong_tris(
                depth + 1,
                surf_idx,
                scene,
                light_params,
                cue,
                [v[0], m01.0, m20.0],
                [p[0], m01.1, m20.1],
                [n[0], m01.2, m20.2],
                [base_c[0], m01.3, m20.3],
                [shaded[0], m01.4, m20.4],
                out,
            );
            emit_phong_tris(
                depth + 1,
                surf_idx,
                scene,
                light_params,
                cue,
                [m01.0, v[1], m12.0],
                [m01.1, p[1], m12.1],
                [m01.2, n[1], m12.2],
                [m01.3, base_c[1], m12.3],
                [m01.4, shaded[1], m12.4],
                out,
            );
            emit_phong_tris(
                depth + 1,
                surf_idx,
                scene,
                light_params,
                cue,
                [m20.0, m12.0, v[2]],
                [m20.1, m12.1, p[2]],
                [m20.2, m12.2, n[2]],
                [m20.3, m12.3, base_c[2]],
                [m20.4, m12.4, shaded[2]],
                out,
            );
            emit_phong_tris(
                depth + 1,
                surf_idx,
                scene,
                light_params,
                cue,
                [m01.0, m12.0, m20.0],
                [m01.1, m12.1, m20.1],
                [m01.2, m12.2, m20.2],
                [m01.3, m12.3, m20.3],
                [m01.4, m12.4, m20.4],
                out,
            );
            return;
        }
    }

    out.push(SurfaceTri {
        surf_idx,
        pts: [(p[0].0, p[0].1), (p[1].0, p[1].1), (p[2].0, p[2].1)],
        zs: [p[0].2, p[1].2, p[2].2],
        cols: [shaded[0].0, shaded[1].0, shaded[2].0],
        alphas: [shaded[0].1, shaded[1].1, shaded[2].1],
        z: (p[0].2 + p[1].2 + p[2].2) / 3.0,
    });
}

type RawSegment = ((f32, f32), (f32, f32), f32);
type ChainedPolyline = (f32, Vec<(f32, f32)>, bool);

fn chain_polyline_segments(segs: &[RawSegment]) -> Vec<ChainedPolyline> {
    if segs.is_empty() {
        return Vec::new();
    }
    let qpt = |p: (f32, f32)| -> (i32, i32) {
        ((p.0 * 20.0).round() as i32, (p.1 * 20.0).round() as i32)
    };
    let mut adj: HashMap<(i32, i32), Vec<(usize, u8)>> = HashMap::with_capacity(segs.len() * 2);
    for (i, &(p0, p1, _)) in segs.iter().enumerate() {
        adj.entry(qpt(p0)).or_default().push((i, 0));
        adj.entry(qpt(p1)).or_default().push((i, 1));
    }
    let mut used = vec![false; segs.len()];
    let mut chains = Vec::new();

    for start in 0..segs.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut pts: VecDeque<(f32, f32)> = VecDeque::with_capacity(16);
        pts.push_back(segs[start].0);
        pts.push_back(segs[start].1);
        let mut z_sum = segs[start].2;
        let mut cnt = 1usize;

        loop {
            let tail_q = qpt(*pts.back().unwrap());
            if pts.len() >= 4 && tail_q == qpt(*pts.front().unwrap()) {
                break;
            }
            let next = adj.get(&tail_q).and_then(|list| {
                list.iter()
                    .copied()
                    .find(|&(idx, _)| !used[idx])
            });
            let Some((idx, end)) = next else {
                break;
            };
            used[idx] = true;
            let other = if end == 0 { segs[idx].1 } else { segs[idx].0 };
            pts.push_back(other);
            z_sum += segs[idx].2;
            cnt += 1;
        }

        loop {
            let head_q = qpt(*pts.front().unwrap());
            if pts.len() >= 4 && head_q == qpt(*pts.back().unwrap()) {
                break;
            }
            let prev = adj.get(&head_q).and_then(|list| {
                list.iter()
                    .copied()
                    .find(|&(idx, _)| !used[idx])
            });
            let Some((idx, end)) = prev else {
                break;
            };
            used[idx] = true;
            let other = if end == 0 { segs[idx].1 } else { segs[idx].0 };
            pts.push_front(other);
            z_sum += segs[idx].2;
            cnt += 1;
        }

        let closed = pts.len() >= 4 && qpt(*pts.front().unwrap()) == qpt(*pts.back().unwrap());
        if closed {
            pts.pop_back();
        }
        chains.push((z_sum / cnt as f32, Vec::from(pts), closed));
    }
    chains
}

struct BaseItem<'a> {
    key: DepthKey,
    test_z: f32,
    atom_id: Option<usize>,
    parent_atom_id: Option<usize>,
    prim: DrawPrim<'a>,
}

pub(super) fn collect_primitives<'a>(scene: &'a ExportScene) -> Vec<(DepthKey, DrawPrim<'a>)> {
    let mut base_items: Vec<BaseItem<'a>> = Vec::with_capacity(
        scene.atoms.len() * 2 + scene.bonds.len() * 2 + scene.arrows.len() * 2 + 16,
    );

    let wf = scene.width.max(1) as f32;
    let hf = scene.height.max(1) as f32;
    let bg_col = bg_approx(scene.background);
    let (z_min, z_max) = scene_z_bounds(scene);
    let z_span = (z_max - z_min).max(1e-3);
    let cue = |col: u32, vz: f32| -> u32 {
        if scene.depth_cue && scene.depth_cue_strength > 1e-4 {
            let z_norm = ((z_max - vz) / z_span).clamp(0.0, 1.0);
            apply_depth_cue(col, bg_col, z_norm, scene.depth_cue_strength)
        } else {
            col
        }
    };

    let mut occ_grid = OccGrid::new(wf, hf);
    let mut next_atom_id = 0usize;

    // 1. Atoms & front-cap labels
    for a in &scene.atoms {
        let Some((proj, vz)) = project_sphere(scene, a.pos, a.radius) else {
            continue;
        };
        let aid = next_atom_id;
        next_atom_id += 1;
        occ_grid.push_atom(OccAtom {
            proj,
            vz,
            radius_3d: a.radius,
        });
        let (stroke_color, stroke_width) = if a.picked {
            (Some(0xf59e0b), 2.5)
        } else if a.outlined {
            (Some(scene.outline_color), scene.outline_width.max(0.5))
        } else {
            (None, 0.0)
        };
        let col = cue(a.color, vz);
        base_items.push(BaseItem {
            key: DepthKey { z: vz, priority: 1 },
            test_z: vz,
            atom_id: Some(aid),
            parent_atom_id: None,
            prim: DrawPrim::Atom {
                proj,
                color: col,
                metallic: a.metallic,
                roughness: a.roughness,
                cel_bands: a.cel_bands,
                unlit: a.unlit,
                stroke_color,
                stroke_width,
            },
        });
        if !a.label.is_empty() && proj.ry >= 4.0 {
            let fs = (proj.ry * 0.92).clamp(6.0, 48.0);
            base_items.push(BaseItem {
                key: DepthKey {
                    z: vz + a.radius + 0.01,
                    priority: 2,
                },
                test_z: vz,
                atom_id: None,
                parent_atom_id: Some(aid),
                prim: DrawPrim::Label {
                    x: proj.cx,
                    y: proj.cy,
                    font_size: fs,
                    color: cue(a.text_color, vz + a.radius),
                    text: &a.label,
                },
            });
        }
    }

    // 2. Volumetric surfaces pre-pass (builds OccGrid, FrontSurfaceGroups, Phong subdivision, silhouettes & mesh_overlay)
    struct PreparedSurface {
        view_pos: Vec<[f32; 3]>,
        proj: Vec<(f32, f32, f32, f32)>,
        view_nrm: Vec<[f32; 3]>,
        front_flags: Vec<(bool, [f32; 3])>,
    }

    let mut prepared_surfaces: Vec<Option<PreparedSurface>> =
        Vec::with_capacity(scene.surfaces.len());
    for (surf_idx, s) in scene.surfaces.iter().enumerate() {
        if s.pos.is_empty() || (!s.dots && s.tri.is_empty()) {
            prepared_surfaces.push(None);
            continue;
        }
        let view_pos: Vec<[f32; 3]> = s.pos.iter().map(|&p| to_view(&scene.rot, p)).collect();
        let proj: Vec<_> = view_pos.iter().map(|&v| project_view(scene, v)).collect();
        let view_nrm: Vec<[f32; 3]> = (0..s.pos.len())
            .map(|i| {
                let n = s.nrm.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
                to_view(&scene.rot, n)
            })
            .collect();

        let opacity = s.opacity.clamp(0.05, 1.0);
        let front_translucent = !s.all_layers && opacity < 0.995 && !s.dots && !s.wireframe;
        let mut front_flags = Vec::with_capacity(s.tri.len());

        if !s.dots && !s.wireframe {
            for (tri_idx, &[i0, i1, i2]) in s.tri.iter().enumerate() {
                let (ia, ib, ic) = (i0 as usize, i1 as usize, i2 as usize);
                if ia >= proj.len() || ib >= proj.len() || ic >= proj.len() {
                    front_flags.push((false, [0.0, 0.0, 1.0]));
                    continue;
                }
                let (v0, v1, v2) = (view_pos[ia], view_pos[ib], view_pos[ic]);
                let face_n = cross(sub(v1, v0), sub(v2, v0));
                let facing = if let Some(d) = scene.perspective {
                    let c = [
                        (v0[0] + v1[0] + v2[0]) / 3.0,
                        (v0[1] + v1[1] + v2[1]) / 3.0,
                        (v0[2] + v1[2] + v2[2]) / 3.0,
                    ];
                    dot(face_n, [-c[0], -c[1], d - c[2]])
                } else {
                    face_n[2]
                };
                let is_front = facing > 0.0;
                front_flags.push((is_front, face_n));

                if is_front {
                    let (p0, p1, p2) = (proj[ia], proj[ib], proj[ic]);
                    let min_x = p0.0.min(p1.0).min(p2.0);
                    let max_x = p0.0.max(p1.0).max(p2.0);
                    let min_y = p0.1.min(p1.1).min(p2.1);
                    let max_y = p0.1.max(p1.1).max(p2.1);
                    occ_grid.push_tri(OccTri {
                        surf_idx,
                        group_id: s.group_id,
                        tri_idx,
                        front_translucent,
                        v3d: [v0, v1, v2],
                        pts: [(p0.0, p0.1), (p1.0, p1.1), (p2.0, p2.1)],
                        zs: [p0.2, p1.2, p2.2],
                        aabb: (min_x, min_y, max_x, max_y),
                    });
                }
            }
        }

        prepared_surfaces.push(Some(PreparedSurface {
            view_pos,
            proj,
            view_nrm,
            front_flags,
        }));
    }

    let mut front_group_map: HashMap<usize, usize> = HashMap::new();
    let mut front_groups: Vec<(FrontSurfaceGroup, Vec<DrawPrim<'a>>)> = Vec::new();

    for (surf_idx, s) in scene.surfaces.iter().enumerate() {
        let Some(prep) = &prepared_surfaces[surf_idx] else {
            continue;
        };
        let view_pos = &prep.view_pos;
        let proj = &prep.proj;
        let view_nrm = &prep.view_nrm;
        let per_vert = s.colors.len() == s.pos.len();
        let ucol = s.colors.first().copied().unwrap_or(0x2563eb);
        let opacity = s.opacity.clamp(0.05, 1.0);
        let light_params = SurfaceLightParams {
            rig: scene.surface_rig.as_ref(),
            opacity,
            ambient: s.ambient,
            diffuse: s.diffuse,
            specular: s.specular,
            shininess: s.shininess,
            rim_strength: s.rim_strength,
            cel_bands: s.cel_bands,
        };

        if s.dots {
            for i in 0..s.pos.len() {
                let base = if per_vert { s.colors[i] } else { ucol };
                let col = cue(
                    shade_surface_point(base, view_nrm[i], &light_params).0,
                    proj[i].2,
                );
                base_items.push(BaseItem {
                    key: DepthKey {
                        z: proj[i].2,
                        priority: 1,
                    },
                    test_z: proj[i].2,
                    atom_id: None,
                    parent_atom_id: None,
                    prim: DrawPrim::Dot {
                        x: proj[i].0,
                        y: proj[i].1,
                        r: 1.4,
                        color: col,
                    },
                });
            }
            continue;
        }

        if s.wireframe {
            let mut seen_edges: HashSet<(u32, u32)> = HashSet::with_capacity(s.tri.len() * 2);
            let mut push_edge = |a: u32, b: u32| {
                let (ia, ib) = (a as usize, b as usize);
                if ia >= proj.len() || ib >= proj.len() || a == b {
                    return;
                }
                let key = if a < b { (a, b) } else { (b, a) };
                if !seen_edges.insert(key) {
                    return;
                }
                let u = proj[ia];
                let v = proj[ib];
                let z = 0.5 * (u.2 + v.2);
                let base = if per_vert {
                    blend_rgb(s.colors[ia], s.colors[ib], 0.5)
                } else {
                    ucol
                };
                base_items.push(BaseItem {
                    key: DepthKey { z, priority: 1 },
                    test_z: z,
                    atom_id: None,
                    parent_atom_id: None,
                    prim: DrawPrim::Seg {
                        x0: u.0,
                        y0: u.1,
                        x1: v.0,
                        y1: v.1,
                        width: 0.85,
                        color: cue(base, z),
                    },
                });
            };
            let mut idx = 0;
            while idx + 1 < s.tri.len() {
                let t0 = s.tri[idx];
                let t1 = s.tri[idx + 1];
                if t0[0] == t1[0] && t0[2] == t1[1] {
                    push_edge(t0[0], t0[1]);
                    push_edge(t0[1], t0[2]);
                    push_edge(t1[1], t1[2]);
                    push_edge(t1[2], t1[0]);
                    idx += 2;
                } else if t0[1] == t1[0] && t0[2] == t1[2] {
                    push_edge(t0[0], t0[1]);
                    push_edge(t1[0], t1[1]);
                    push_edge(t1[1], t1[2]);
                    push_edge(t0[2], t0[0]);
                    idx += 2;
                } else {
                    push_edge(t0[0], t0[1]);
                    push_edge(t0[1], t0[2]);
                    push_edge(t0[2], t0[0]);
                    idx += 1;
                }
            }
            if idx < s.tri.len() {
                let t = s.tri[idx];
                push_edge(t[0], t[1]);
                push_edge(t[1], t[2]);
                push_edge(t[2], t[0]);
            }
            continue;
        }

        let is_opaque = opacity >= 0.995;
        let is_front_translucent = !s.all_layers && !is_opaque;
        let cull_back = is_opaque || !s.all_layers;

        let vert_shaded: Vec<(u32, f32)> = if !s.flat_shading {
            (0..s.pos.len())
                .map(|i| {
                    let base = if per_vert { s.colors[i] } else { ucol };
                    let (raw_c, alpha) = shade_surface_point(base, view_nrm[i], &light_params);
                    (cue(raw_c, proj[i].2), alpha)
                })
                .collect()
        } else {
            Vec::new()
        };

        // Extract mesh_overlay and silhouette polylines BEFORE adaptive Phong subdivision
        let mut overlay_prims: Vec<(f32, DrawPrim<'a>)> = Vec::new();
        if s.mesh_overlay {
            let mut seen_edges: HashSet<(u32, u32)> = HashSet::with_capacity(s.tri.len() * 2);
            let mut ov_segs = Vec::new();
            let mut push_ov = |a: u32, b: u32| {
                let (ia, ib) = (a as usize, b as usize);
                if ia >= proj.len() || ib >= proj.len() || a == b {
                    return;
                }
                let key = if a < b { (a, b) } else { (b, a) };
                if !seen_edges.insert(key) {
                    return;
                }
                let u = proj[ia];
                let v = proj[ib];
                ov_segs.push(((u.0, u.1), (v.0, v.1), 0.5 * (u.2 + v.2)));
            };
            let mut idx = 0;
            while idx + 1 < s.tri.len() {
                let f0 = prep.front_flags[idx].0;
                let f1 = prep.front_flags[idx + 1].0;
                let t0 = s.tri[idx];
                let t1 = s.tri[idx + 1];
                if t0[0] == t1[0] && t0[2] == t1[1] {
                    if f0 || f1 {
                        push_ov(t0[0], t0[1]);
                        push_ov(t0[1], t0[2]);
                        push_ov(t1[1], t1[2]);
                        push_ov(t1[2], t1[0]);
                    }
                    idx += 2;
                } else if t0[1] == t1[0] && t0[2] == t1[2] {
                    if f0 || f1 {
                        push_ov(t0[0], t0[1]);
                        push_ov(t1[0], t1[1]);
                        push_ov(t1[1], t1[2]);
                        push_ov(t0[2], t0[0]);
                    }
                    idx += 2;
                } else {
                    if f0 {
                        push_ov(t0[0], t0[1]);
                        push_ov(t0[1], t0[2]);
                        push_ov(t0[2], t0[0]);
                    }
                    idx += 1;
                }
            }
            if idx < s.tri.len() && prep.front_flags[idx].0 {
                let t = s.tri[idx];
                push_ov(t[0], t[1]);
                push_ov(t[1], t[2]);
                push_ov(t[2], t[0]);
            }
            let lobe_backdrop = if !vert_shaded.is_empty() {
                let (mut rs, mut gs, mut bs) = (0u64, 0u64, 0u64);
                for &(c, _) in &vert_shaded {
                    rs += ((c >> 16) & 255) as u64;
                    gs += ((c >> 8) & 255) as u64;
                    bs += (c & 255) as u64;
                }
                let n = vert_shaded.len() as u64;
                (((rs / n) as u32) << 16) | (((gs / n) as u32) << 8) | ((bs / n) as u32)
            } else {
                shade_surface_point(ucol, [0.0, 0.0, 1.0], &light_params).0
            };
            for (z_ch, pts, closed) in chain_polyline_segments(&ov_segs) {
                overlay_prims.push((
                    z_ch,
                    DrawPrim::Polyline {
                        pts,
                        width: 0.55,
                        color: cue(0x1e293b, z_ch),
                        opacity: 0.38,
                        backdrop: Some(cue(lobe_backdrop, z_ch)),
                        closed,
                    },
                ));
            }
        }

        if s.outline {
            let mut edge_counts: HashMap<(u32, u32), (u8, usize)> =
                HashMap::with_capacity(s.tri.len() * 2);
            for (tri_idx, &[i0, i1, i2]) in s.tri.iter().enumerate() {
                if !prep.front_flags[tri_idx].0 {
                    continue;
                }
                for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
                    if a == b {
                        continue;
                    }
                    let key = if a < b { (a, b) } else { (b, a) };
                    let entry = edge_counts.entry(key).or_insert((0, tri_idx));
                    entry.0 = entry.0.saturating_add(1);
                }
            }
            const TS: [f32; 5] = [0.1, 0.3, 0.5, 0.7, 0.9];
            let mut vis_segs = Vec::new();
            for (&(u_idx, v_idx), &(cnt, inc_tri)) in &edge_counts {
                if cnt != 1 {
                    continue;
                }
                let ua = proj[u_idx as usize];
                let vb = proj[v_idx as usize];
                let (dx, dy, dz) = (vb.0 - ua.0, vb.1 - ua.1, vb.2 - ua.2);
                if dx.hypot(dy) < 0.15 {
                    continue;
                }
                let mut vis = [false; 5];
                for (k, &t) in TS.iter().enumerate() {
                    let sx = ua.0 + dx * t;
                    let sy = ua.1 + dy * t;
                    let sz = ua.2 + dz * t;
                    vis[k] = !occ_grid.is_silhouette_point_occluded(surf_idx, inc_tri, sx, sy, sz);
                }
                if vis == [true; 5] {
                    vis_segs.push(((ua.0, ua.1), (vb.0, vb.1), 0.5 * (ua.2 + vb.2)));
                } else {
                    let mut k = 0usize;
                    while k < 5 {
                        if !vis[k] {
                            k += 1;
                            continue;
                        }
                        let start_k = k;
                        while k + 1 < 5 && vis[k + 1] {
                            k += 1;
                        }
                        let end_k = k;
                        let t0 = if start_k == 0 {
                            0.0
                        } else {
                            0.5 * (TS[start_k - 1] + TS[start_k])
                        };
                        let t1 = if end_k == 4 {
                            1.0
                        } else {
                            0.5 * (TS[end_k] + TS[end_k + 1])
                        };
                        let p0 = (ua.0 + dx * t0, ua.1 + dy * t0);
                        let p1 = (ua.0 + dx * t1, ua.1 + dy * t1);
                        let zm = ua.2 + dz * (0.5 * (t0 + t1));
                        vis_segs.push((p0, p1, zm));
                        k += 1;
                    }
                }
            }
            let out_w = s.outline_width.max(0.5);
            for (z_ch, pts, closed) in chain_polyline_segments(&vis_segs) {
                overlay_prims.push((
                    z_ch,
                    DrawPrim::Polyline {
                        pts,
                        width: out_w,
                        color: cue(s.outline_color, z_ch),
                        opacity: 1.0,
                        backdrop: None,
                        closed,
                    },
                ));
            }
        }

        let mut surf_tris: Vec<SurfaceTri> = Vec::with_capacity(s.tri.len());
        for (tri_idx, &[i0, i1, i2]) in s.tri.iter().enumerate() {
            let (ia, ib, ic) = (i0 as usize, i1 as usize, i2 as usize);
            if ia >= proj.len() || ib >= proj.len() || ic >= proj.len() {
                continue;
            }
            let (is_front, face_n) = prep.front_flags[tri_idx];
            if cull_back && !is_front {
                continue;
            }
            let (p0, p1, p2) = (proj[ia], proj[ib], proj[ic]);
            let z = (p0.2 + p1.2 + p2.2) / 3.0;
            if s.flat_shading {
                let c_base = if per_vert {
                    blend_rgb(
                        blend_rgb(s.colors[ia], s.colors[ib], 0.5),
                        s.colors[ic],
                        1.0 / 3.0,
                    )
                } else {
                    ucol
                };
                let (raw_c, alpha) = shade_surface_point(c_base, face_n, &light_params);
                let c = cue(raw_c, z);
                surf_tris.push(SurfaceTri {
                    surf_idx,
                    pts: [(p0.0, p0.1), (p1.0, p1.1), (p2.0, p2.1)],
                    zs: [p0.2, p1.2, p2.2],
                    cols: [c, c, c],
                    alphas: [alpha, alpha, alpha],
                    z,
                });
            } else {
                let base_c = if per_vert {
                    [s.colors[ia], s.colors[ib], s.colors[ic]]
                } else {
                    [ucol, ucol, ucol]
                };
                emit_phong_tris(
                    0,
                    surf_idx,
                    scene,
                    &light_params,
                    &cue,
                    [view_pos[ia], view_pos[ib], view_pos[ic]],
                    [(p0.0, p0.1, p0.2), (p1.0, p1.1, p1.2), (p2.0, p2.1, p2.2)],
                    [view_nrm[ia], view_nrm[ib], view_nrm[ic]],
                    base_c,
                    [vert_shaded[ia], vert_shaded[ib], vert_shaded[ic]],
                    &mut surf_tris,
                );
            }
        }

        if is_front_translucent {
            let entry_idx = *front_group_map.entry(s.group_id).or_insert_with(|| {
                let idx = front_groups.len();
                front_groups.push((
                    FrontSurfaceGroup {
                        group_id: s.group_id,
                        base_opacity: opacity,
                        has_fresnel_alpha: s.rim_strength > 0.01,
                        tris: Vec::new(),
                    },
                    Vec::new(),
                ));
                idx
            });
            let (grp, grp_overlays) = &mut front_groups[entry_idx];
            grp.has_fresnel_alpha |= s.rim_strength > 0.01;
            grp.tris.extend(surf_tris);
            for (_, op) in overlay_prims {
                grp_overlays.push(op);
            }
        } else {
            let max_tri_z = surf_tris
                .iter()
                .map(|t| t.z)
                .fold(f32::NEG_INFINITY, f32::max);
            for t in surf_tris {
                base_items.push(BaseItem {
                    key: DepthKey {
                        z: t.z,
                        priority: 1,
                    },
                    test_z: t.z,
                    atom_id: None,
                    parent_atom_id: None,
                    prim: DrawPrim::Tri {
                        tri: t,
                        opaque: is_opaque,
                    },
                });
            }
            for (z_ch, op) in overlay_prims {
                let ov_z = if is_opaque && max_tri_z.is_finite() {
                    max_tri_z + 1e-3
                } else {
                    z_ch + 0.02
                };
                base_items.push(BaseItem {
                    key: DepthKey {
                        z: ov_z,
                        priority: 2,
                    },
                    test_z: ov_z,
                    atom_id: None,
                    parent_atom_id: None,
                    prim: op,
                });
            }
        }
    }

    let has_front_translucent = !front_groups.is_empty();

    // 3. Bonds (ordered far-to-near, trimmed to atom sphere surfaces, and split across piercing FrontLayer walls)
    for b in &scene.bonds {
        let mut va = to_view(&scene.rot, b.a);
        let mut vb = to_view(&scene.rot, b.b);
        let (mut ra, mut rb) = (b.radius_a, b.radius_b);
        let (mut ca, mut cb) = (b.color_a, b.color_b);
        if vb[2] < va[2] {
            std::mem::swap(&mut va, &mut vb);
            std::mem::swap(&mut ra, &mut rb);
            std::mem::swap(&mut ca, &mut cb);
        }
        let d3 = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]];
        let len_3d = len(d3);
        if !len_3d.is_finite() || len_3d < 1e-5 {
            continue;
        }
        let u = [d3[0] / len_3d, d3[1] / len_3d, d3[2] / len_3d];
        let slant = u[2].clamp(0.0, 1.0);
        let coplanar = (vb[2] - va[2]).abs() <= 1e-4;

        let side_v = to_view(&scene.rot, b.side);
        let u_xy = u[0].hypot(u[1]);
        let (mut ox, mut oy) = if u_xy > 1e-3 {
            (-u[1] / u_xy, u[0] / u_xy)
        } else {
            let sl = side_v[0].hypot(side_v[1]);
            if sl > 1e-3 {
                (side_v[0] / sl, side_v[1] / sl)
            } else {
                (1.0, 0.0)
            }
        };
        if ox * side_v[0] + oy * side_v[1] < 0.0 {
            ox = -ox;
            oy = -oy;
        }

        let mut push_bar =
            |off: f32, width_ang: f32, t0: f32, t1: f32, col: u32, is_mid_join: bool| {
                let r_b = 0.5 * width_ang;
                let sa = sphere_trim_dist(ra, off, r_b);
                let sb = sphere_trim_dist(rb, off, r_b);
                let (s_start, s_end) = if coplanar {
                    (
                        (sa - 0.03).max(0.0),
                        (len_3d - (sb - 0.03).max(0.0)).min(len_3d),
                    )
                } else {
                    (
                        (sa - 0.015).max(0.0),
                        (len_3d - (sb - 0.04).max(0.0)).min(len_3d),
                    )
                };
                let seg_a = (t0 * len_3d).max(s_start);
                let seg_b = (t1 * len_3d).min(s_end);
                if seg_b <= seg_a + 1e-4 {
                    return;
                }
                let v0_full = [
                    va[0] + u[0] * seg_a + ox * off,
                    va[1] + u[1] * seg_a + oy * off,
                    va[2] + u[2] * seg_a,
                ];
                let v1_full = [
                    va[0] + u[0] * seg_b + ox * off,
                    va[1] + u[1] * seg_b + oy * off,
                    va[2] + u[2] * seg_b,
                ];

                let mut cuts: Vec<f32> = Vec::with_capacity(4);
                cuts.push(0.0);
                if has_front_translucent {
                    let p0_f = project_view(scene, v0_full);
                    let p1_f = project_view(scene, v1_full);
                    let pad = (r_b * p0_f.3.max(p1_f.3)).max(2.0);
                    let min_x = p0_f.0.min(p1_f.0) - pad;
                    let max_x = p0_f.0.max(p1_f.0) + pad;
                    let min_y = p0_f.1.min(p1_f.1) - pad;
                    let max_y = p0_f.1.max(p1_f.1) + pad;
                    let dir = sub(v1_full, v0_full);
                    let mut hits = Vec::new();
                    if let (Some((bx0, bx1)), Some((by0, by1))) = (
                        OccGrid::bin_span(min_x, max_x, occ_grid.w),
                        OccGrid::bin_span(min_y, max_y, occ_grid.h),
                    ) {
                        for gy in by0..=by1 {
                            for gx in bx0..=bx1 {
                                for &ti in &occ_grid.tri_bins[gy * OCC_GRID_N + gx] {
                                    let ot = &occ_grid.tris[ti];
                                    if !ot.front_translucent {
                                        continue;
                                    }
                                    if let Some(th) = segment_tri_hit(
                                        v0_full, dir, ot.v3d[0], ot.v3d[1], ot.v3d[2],
                                    ) {
                                        hits.push(th);
                                    }
                                }
                            }
                        }
                    }
                    hits.sort_by(|a, b| a.total_cmp(b));
                    for th in hits {
                        if cuts.last().is_none_or(|&prev| (th - prev).abs() >= 0.03)
                            && (1.0 - th) >= 0.03
                        {
                            cuts.push(th);
                        }
                    }
                }
                cuts.push(1.0);

                let n_pieces = cuts.len() - 1;
                for piece_idx in 0..n_pieces {
                    let fa = cuts[piece_idx];
                    let fb = cuts[piece_idx + 1];
                    let v0 = [
                        v0_full[0] + (v1_full[0] - v0_full[0]) * fa,
                        v0_full[1] + (v1_full[1] - v0_full[1]) * fa,
                        v0_full[2] + (v1_full[2] - v0_full[2]) * fa,
                    ];
                    let v1 = [
                        v0_full[0] + (v1_full[0] - v0_full[0]) * fb,
                        v0_full[1] + (v1_full[1] - v0_full[1]) * fb,
                        v0_full[2] + (v1_full[2] - v0_full[2]) * fb,
                    ];
                    let (x0, y0, z0, k0) = project_view(scene, v0);
                    let (x1, y1, z1, k1) = project_view(scene, v1);
                    let r0 = (r_b * k0).max(0.6);
                    let r1 = (r_b * k1).max(0.6);
                    let z_mid = 0.5 * (z0 + z1);
                    let key = if coplanar {
                        DepthKey {
                            z: va[2],
                            priority: 0,
                        }
                    } else {
                        let lo = va[2] + 1e-5;
                        let hi = (vb[2] - 1e-5).max(lo);
                        DepthKey {
                            z: z_mid.clamp(lo, hi),
                            priority: 1,
                        }
                    };
                    let is_last_piece = piece_idx + 1 == n_pieces;
                    let cap_end =
                        is_last_piece && t1 < 0.99 && !is_mid_join && seg_b < s_end - 1e-3;
                    let extend_end_px = if !is_last_piece {
                        0.50
                    } else if is_mid_join {
                        0.55
                    } else {
                        0.0
                    };
                    base_items.push(BaseItem {
                        key,
                        test_z: z_mid,
                        atom_id: None,
                        parent_atom_id: None,
                        prim: DrawPrim::Cyl {
                            geom: CylGeom {
                                x0,
                                y0,
                                r0,
                                x1,
                                y1,
                                r1,
                                slant,
                                cap_start: true,
                                cap_end,
                                extend_end_px,
                            },
                            color: cue(col, z_mid),
                            metallic: b.metallic,
                            roughness: b.roughness,
                            cel_bands: b.cel_bands,
                            unlit: b.unlit,
                        },
                    });
                }
            };

        let mut push_half = |off: f32, width_ang: f32| {
            push_bar(off, width_ang, 0.0, 0.5, ca, true);
            push_bar(off, width_ang, 0.5, 1.0, cb, false);
        };

        match b.kind {
            ExportBondKind::Dative => {
                const DASHES: [(f32, f32); 7] = [
                    (0.03, 0.11),
                    (0.17, 0.25),
                    (0.31, 0.39),
                    (0.46, 0.54),
                    (0.61, 0.69),
                    (0.75, 0.83),
                    (0.89, 0.97),
                ];
                for (t0, t1) in DASHES {
                    let col = if 0.5 * (t0 + t1) <= 0.5 { ca } else { cb };
                    push_bar(0.0, 0.11, t0, t1, col, false);
                }
            }
            ExportBondKind::Aromatic => {
                push_half(0.0, 0.13);
                push_bar(0.2, 0.06, 0.125, 0.275, ca, false);
                push_bar(0.2, 0.06, 0.40, 0.50, ca, true);
                push_bar(0.2, 0.06, 0.50, 0.60, cb, false);
                push_bar(0.2, 0.06, 0.725, 0.875, cb, false);
            }
            ExportBondKind::Solid(2) => {
                push_half(-0.1, 0.085);
                push_half(0.1, 0.085);
            }
            ExportBondKind::Solid(3) => {
                push_half(-0.15, 0.075);
                push_half(0.0, 0.075);
                push_half(0.15, 0.075);
            }
            ExportBondKind::Solid(_) => push_half(0.0, 0.16),
        }
    }

    // 4. Vibration arrows (shaft trimmed to atom ball surface)
    for arr in &scene.arrows {
        let va = to_view(&scene.rot, arr.start);
        let vb = to_view(&scene.rot, arr.tip);
        let d3 = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]];
        let len_3d = len(d3);
        if !len_3d.is_finite() || len_3d < 1e-4 {
            continue;
        }
        let u = [d3[0] / len_3d, d3[1] / len_3d, d3[2] / len_3d];
        let s_start = (arr.start_radius - 0.015).max(0.0).min(len_3d * 0.6);
        let v_start = [
            va[0] + u[0] * s_start,
            va[1] + u[1] * s_start,
            va[2] + u[2] * s_start,
        ];
        let (x0, y0, z0, k0) = project_view(scene, v_start);
        let (x1, y1, z1, k1) = project_view(scene, vb);
        let (vx, vy) = (x1 - x0, y1 - y0);
        let l2 = vx.hypot(vy);
        if l2 < 1.0 {
            continue;
        }
        let (ux, uy) = (vx / l2, vy / l2);
        let (px, py) = (-uy, ux);
        let head_l = (0.24 * k1).min(l2 * 0.45).max(4.0);
        let head_w = head_l * 0.42;
        let nx = x1 - ux * head_l;
        let ny = y1 - uy * head_l;
        let z_mid = 0.5 * (z0 + z1) + 0.05;
        let col = cue(arr.color, z_mid);
        let r_shaft = (0.0375 * k0).max(1.0);
        let r_neck = (0.0375 * k1).max(1.0);
        base_items.push(BaseItem {
            key: DepthKey {
                z: z_mid,
                priority: 1,
            },
            test_z: z_mid,
            atom_id: None,
            parent_atom_id: None,
            prim: DrawPrim::Cyl {
                geom: CylGeom {
                    x0,
                    y0,
                    r0: r_shaft,
                    x1: nx,
                    y1: ny,
                    r1: r_neck,
                    slant: u[2].abs().clamp(0.0, 1.0),
                    cap_start: true,
                    cap_end: false,
                    extend_end_px: 0.5,
                },
                color: col,
                metallic: 0.0,
                roughness: 0.35,
                cel_bands: 0,
                unlit: false,
            },
        });
        base_items.push(BaseItem {
            key: DepthKey {
                z: z1 + 0.05,
                priority: 1,
            },
            test_z: z1 + 0.05,
            atom_id: None,
            parent_atom_id: None,
            prim: DrawPrim::Poly {
                pts: [
                    (x1, y1),
                    (nx + px * head_w, ny + py * head_w),
                    (nx - px * head_w, ny - py * head_w),
                ],
                color: cue(arr.color, z1),
            },
        });
    }

    // 5. Unit cell edges
    if let Some(corners) = scene.cell_corners {
        const EDGES: [(usize, usize); 12] = [
            (0, 1),
            (0, 2),
            (0, 4),
            (1, 3),
            (1, 5),
            (2, 3),
            (2, 6),
            (3, 7),
            (4, 5),
            (4, 6),
            (5, 7),
            (6, 7),
        ];
        let proj: Vec<_> = corners.iter().map(|&c| project(scene, c)).collect();
        for (a, b) in EDGES {
            let (x0, y0, z0, _) = proj[a];
            let (x1, y1, z1, _) = proj[b];
            let z = 0.5 * (z0 + z1);
            base_items.push(BaseItem {
                key: DepthKey { z, priority: 1 },
                test_z: z,
                atom_id: None,
                parent_atom_id: None,
                prim: DrawPrim::Seg {
                    x0,
                    y0,
                    x1,
                    y1,
                    width: 1.5,
                    color: cue(0x64748b, z),
                },
            });
        }
    }

    // Sort all non-FrontSurface items back-to-front by view-space Z, then tie-break priority
    base_items.sort_by(|a, b| a.key.cmp_key(&b.key));

    if front_groups.is_empty() {
        return base_items
            .into_iter()
            .map(|it| (it.key, it.prim))
            .collect();
    }

    // Sort FrontSurfaceGroups back-to-front among distinct group_ids, and sort triangles within each group
    for (grp, _) in &mut front_groups {
        grp.tris.sort_by(|a, b| a.z.total_cmp(&b.z));
    }
    front_groups.sort_by(|(ga, _), (gb, _)| {
        let za = if ga.tris.is_empty() {
            0.0
        } else {
            ga.tris.iter().map(|t| t.z).sum::<f32>() / ga.tris.len() as f32
        };
        let zb = if gb.tris.is_empty() {
            0.0
        } else {
            gb.tris.iter().map(|t| t.z).sum::<f32>() / gb.tris.len() as f32
        };
        za.total_cmp(&zb)
    });

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum OverlapRel {
        Disjoint,
        Behind,
        InFront,
    }

    let classify_vs_group = |item: &BaseItem<'a>, group_id: usize| -> OverlapRel {
        let mut pts_buf = [(0.0f32, 0.0f32); 5];
        let n_pts = match item.prim {
            DrawPrim::Atom { proj, .. } => {
                pts_buf[0] = (proj.cx, proj.cy);
                pts_buf[1] = (proj.cx - 0.55 * proj.rx, proj.cy);
                pts_buf[2] = (proj.cx + 0.55 * proj.rx, proj.cy);
                pts_buf[3] = (proj.cx, proj.cy - 0.55 * proj.ry);
                pts_buf[4] = (proj.cx, proj.cy + 0.55 * proj.ry);
                5
            }
            DrawPrim::Label { x, y, .. } | DrawPrim::Dot { x, y, .. } => {
                pts_buf[0] = (x, y);
                1
            }
            DrawPrim::Cyl { geom, .. } => {
                pts_buf[0] = (0.5 * (geom.x0 + geom.x1), 0.5 * (geom.y0 + geom.y1));
                pts_buf[1] = (
                    0.75 * geom.x0 + 0.25 * geom.x1,
                    0.75 * geom.y0 + 0.25 * geom.y1,
                );
                pts_buf[2] = (
                    0.25 * geom.x0 + 0.75 * geom.x1,
                    0.25 * geom.y0 + 0.75 * geom.y1,
                );
                3
            }
            DrawPrim::Seg { x0, y0, x1, y1, .. } => {
                pts_buf[0] = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
                pts_buf[1] = (x0, y0);
                pts_buf[2] = (x1, y1);
                3
            }
            DrawPrim::Poly { pts, .. } => {
                pts_buf[0] = (
                    (pts[0].0 + pts[1].0 + pts[2].0) / 3.0,
                    (pts[0].1 + pts[1].1 + pts[2].1) / 3.0,
                );
                pts_buf[1] = pts[0];
                pts_buf[2] = pts[1];
                pts_buf[3] = pts[2];
                4
            }
            DrawPrim::Tri { tri, .. } => {
                pts_buf[0] = (
                    (tri.pts[0].0 + tri.pts[1].0 + tri.pts[2].0) / 3.0,
                    (tri.pts[0].1 + tri.pts[1].1 + tri.pts[2].1) / 3.0,
                );
                pts_buf[1] = tri.pts[0];
                pts_buf[2] = tri.pts[1];
                pts_buf[3] = tri.pts[2];
                4
            }
            DrawPrim::Polyline { ref pts, .. } => {
                if pts.is_empty() {
                    0
                } else {
                    pts_buf[0] = pts[0];
                    pts_buf[1] = pts[pts.len() / 2];
                    pts_buf[2] = *pts.last().unwrap();
                    3
                }
            }
            DrawPrim::FrontSurface(_) => 0,
        };

        let mut any_behind = false;
        let mut any_in_front = false;
        for &(px, py) in &pts_buf[..n_pts] {
            let (Some(gx), Some(gy)) = (
                OccGrid::bin_coord(px, occ_grid.w),
                OccGrid::bin_coord(py, occ_grid.h),
            ) else {
                continue;
            };
            let mut max_zt: Option<f32> = None;
            for &ti in &occ_grid.tri_bins[gy * OCC_GRID_N + gx] {
                let ot = &occ_grid.tris[ti];
                if !ot.front_translucent || ot.group_id != group_id {
                    continue;
                }
                if let Some(zt) = barycentric_z(ot.pts, ot.zs, px, py) {
                    max_zt = Some(max_zt.map_or(zt, |prev| prev.max(zt)));
                }
            }
            if let Some(mzt) = max_zt {
                if item.test_z <= mzt + 0.03 {
                    any_behind = true;
                } else {
                    any_in_front = true;
                }
            }
        }

        if !any_behind
            && !any_in_front
            && let DrawPrim::Atom { proj, .. } = item.prim
        {
            let r = proj.rx.max(proj.ry);
            if let (Some((x0, x1)), Some((y0, y1))) = (
                OccGrid::bin_span(proj.cx - r, proj.cx + r, occ_grid.w),
                OccGrid::bin_span(proj.cy - r, proj.cy + r, occ_grid.h),
            ) {
                let oa = OccAtom {
                    proj,
                    vz: item.test_z,
                    radius_3d: 0.0,
                };
                let mut max_zt: Option<f32> = None;
                for gy in y0..=y1 {
                    for gx in x0..=x1 {
                        for &ti in &occ_grid.tri_bins[gy * OCC_GRID_N + gx] {
                            let ot = &occ_grid.tris[ti];
                            if !ot.front_translucent || ot.group_id != group_id {
                                continue;
                            }
                            let c_pt = (
                                (ot.pts[0].0 + ot.pts[1].0 + ot.pts[2].0) / 3.0,
                                (ot.pts[0].1 + ot.pts[1].1 + ot.pts[2].1) / 3.0,
                            );
                            let c_z = (ot.zs[0] + ot.zs[1] + ot.zs[2]) / 3.0;
                            for (qx, qy, qz) in [
                                (ot.pts[0].0, ot.pts[0].1, ot.zs[0]),
                                (ot.pts[1].0, ot.pts[1].1, ot.zs[1]),
                                (ot.pts[2].0, ot.pts[2].1, ot.zs[2]),
                                (c_pt.0, c_pt.1, c_z),
                            ] {
                                if oa.z_at(qx, qy).is_some() {
                                    max_zt = Some(max_zt.map_or(qz, |prev| prev.max(qz)));
                                }
                            }
                        }
                    }
                }
                if let Some(mzt) = max_zt {
                    if item.test_z <= mzt + 0.03 {
                        any_behind = true;
                    } else {
                        any_in_front = true;
                    }
                }
            }
        }

        if any_behind {
            OverlapRel::Behind
        } else if any_in_front {
            OverlapRel::InFront
        } else {
            OverlapRel::Disjoint
        }
    };

    let mut atom_idx_by_id = vec![0usize; next_atom_id];
    for (idx, it) in base_items.iter().enumerate() {
        if let Some(aid) = it.atom_id {
            atom_idx_by_id[aid] = idx;
        }
    }

    let n_groups = front_groups.len();
    let mut min_slots = vec![0usize; base_items.len()];
    let mut max_slots = vec![n_groups; base_items.len()];
    let mut min_front_z_per_group = vec![f32::INFINITY; n_groups];

    for (g_idx, (grp, _)) in front_groups.iter().enumerate() {
        for (i, it) in base_items.iter().enumerate() {
            if it.parent_atom_id.is_some() {
                continue;
            }
            match classify_vs_group(it, grp.group_id) {
                OverlapRel::InFront => {
                    min_slots[i] = min_slots[i].max(g_idx + 1);
                    if it.test_z < min_front_z_per_group[g_idx] {
                        min_front_z_per_group[g_idx] = it.test_z;
                    }
                }
                OverlapRel::Behind => {
                    max_slots[i] = max_slots[i].min(g_idx);
                }
                OverlapRel::Disjoint => {}
            }
        }
    }

    let mut slots = vec![0usize; base_items.len()];
    for i in 0..base_items.len() {
        if base_items[i].parent_atom_id.is_some() {
            continue;
        }
        let mut s = min_slots[i].min(max_slots[i]);
        for (g_idx, &mfz) in min_front_z_per_group.iter().enumerate() {
            if s <= g_idx && max_slots[i] > g_idx && base_items[i].test_z >= mfz {
                s = g_idx + 1;
            }
        }
        slots[i] = s;
    }
    for i in 0..base_items.len() {
        if let Some(aid) = base_items[i].parent_atom_id {
            slots[i] = slots[atom_idx_by_id[aid]];
        }
    }

    let mut buckets: Vec<Vec<(DepthKey, DrawPrim<'a>)>> =
        (0..=n_groups).map(|_| Vec::new()).collect();
    for (it, slot) in base_items.into_iter().zip(slots) {
        buckets[slot].push((it.key, it.prim));
    }

    let mut out = Vec::with_capacity(
        buckets.iter().map(Vec::len).sum::<usize>() + n_groups * 2,
    );
    let mut bucket_iter = buckets.into_iter();
    if let Some(first_b) = bucket_iter.next() {
        out.extend(first_b);
    }
    for ((grp, overlays), after_b) in front_groups.into_iter().zip(bucket_iter) {
        let gz = if grp.tris.is_empty() {
            0.0
        } else {
            grp.tris.iter().map(|t| t.z).sum::<f32>() / grp.tris.len() as f32
        };
        if !grp.tris.is_empty() {
            out.push((DepthKey { z: gz, priority: 1 }, DrawPrim::FrontSurface(grp)));
        }
        for op in overlays {
            out.push((
                DepthKey {
                    z: gz + 0.02,
                    priority: 2,
                },
                op,
            ));
        }
        out.extend(after_b);
    }
    out
}

/// Format the current visualization as a standalone SVG 1.1 vector document.
pub(crate) fn format_svg(scene: &ExportScene) -> String {
    svg::format_svg(scene)
}

/// Format the current visualization as an Encapsulated PostScript (EPSF 3.0) vector file.
pub(crate) fn format_eps(scene: &ExportScene) -> String {
    eps::format_eps(scene)
}

pub(crate) fn save_svg(path: &Path, scene: &ExportScene) -> Result<(), String> {
    let text = format_svg(scene);
    std::fs::write(path, text).map_err(|e| format!("Failed to write SVG {}: {e}", path.display()))
}

pub(crate) fn save_eps(path: &Path, scene: &ExportScene) -> Result<(), String> {
    let text = format_eps(scene);
    std::fs::write(path, text).map_err(|e| format!("Failed to write EPS {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_scene() -> ExportScene {
        ExportScene {
            width: 800,
            height: 600,
            rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            k: 100.0,
            pan_x: 0.0,
            pan_y: 0.0,
            perspective: None,
            background: ExportBg::Solid(0xffffff),
            key_light: [-0.371_390_7, 0.433_289_1, 0.821_125_2],
            surface_rig: None,
            depth_cue: false,
            depth_cue_strength: 0.0,
            outline_color: 0x1e293b,
            outline_width: 1.5,
            show_axes: false,
            axes_origin: None,
            axes_scale: 1.0,
            atoms: Vec::new(),
            bonds: Vec::new(),
            arrows: Vec::new(),
            cell_corners: None,
            surfaces: Vec::new(),
        }
    }

    fn mk_atom(pos: [f32; 3], radius: f32, color: u32, label: &str) -> ExportAtom {
        ExportAtom {
            pos,
            radius,
            color,
            text_color: 0x000000,
            label: label.to_string(),
            metallic: 0.0,
            roughness: 0.25,
            outlined: false,
            picked: false,
            cel_bands: 0,
            unlit: false,
        }
    }

    fn mk_bond(
        a: [f32; 3],
        b: [f32; 3],
        ra: f32,
        rb: f32,
        ca: u32,
        cb: u32,
        kind: ExportBondKind,
    ) -> ExportBond {
        ExportBond {
            a,
            b,
            side: [0.0, 1.0, 0.0],
            radius_a: ra,
            radius_b: rb,
            color_a: ca,
            color_b: cb,
            kind,
            metallic: 0.0,
            roughness: 0.25,
            cel_bands: 0,
            unlit: false,
        }
    }

    #[test]
    fn tilted_bond_trims_to_sphere_surfaces_and_sorts_between_atoms() {
        let mut s = base_scene();
        s.atoms.push(mk_atom([0.0, 0.0, 0.0], 0.5, 0x248f8f, ""));
        s.atoms.push(mk_atom([1.5, 0.0, 1.0], 0.3, 0xff0d0d, ""));
        s.bonds.push(mk_bond(
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 1.0],
            0.5,
            0.3,
            0x248f8f,
            0xff0d0d,
            ExportBondKind::Solid(1),
        ));
        let prims = collect_primitives(&s);
        assert_eq!(prims.len(), 4);
        assert!(matches!(prims[0].1, DrawPrim::Atom { color: 0x248f8f, .. }));
        assert!(matches!(prims[1].1, DrawPrim::Cyl { color: 0x248f8f, .. }));
        assert!(matches!(prims[2].1, DrawPrim::Cyl { color: 0xff0d0d, .. }));
        assert!(matches!(prims[3].1, DrawPrim::Atom { color: 0xff0d0d, .. }));
        let far_cx = match &prims[0].1 {
            DrawPrim::Atom { proj, .. } => proj.cx,
            _ => unreachable!(),
        };
        let cyl_x0 = match &prims[1].1 {
            DrawPrim::Cyl { geom, .. } => geom.x0,
            _ => unreachable!(),
        };
        assert!(
            (cyl_x0 - far_cx).abs() > 0.35 * s.k,
            "far half-bond must start at sphere surface, not center: dist={}",
            (cyl_x0 - far_cx).abs()
        );
    }

    #[test]
    fn large_metal_atom_swallowing_midpoint_skips_hidden_far_half() {
        let mut s = base_scene();
        s.atoms.push(mk_atom([0.0, 0.0, 0.0], 0.85, 0x248f8f, ""));
        s.atoms.push(mk_atom([1.1, 0.0, 0.2], 0.12, 0xffffff, ""));
        s.bonds.push(mk_bond(
            [0.0, 0.0, 0.0],
            [1.1, 0.0, 0.2],
            0.85,
            0.12,
            0x248f8f,
            0xffffff,
            ExportBondKind::Solid(1),
        ));
        let prims = collect_primitives(&s);
        let cyls: Vec<_> = prims
            .iter()
            .filter_map(|(_, p)| match p {
                DrawPrim::Cyl { geom, color, .. } => Some((geom, *color)),
                _ => None,
            })
            .collect();
        assert_eq!(cyls.len(), 1, "far half swallowed by large metal atom must be skipped");
        assert_eq!(cyls[0].1, 0xffffff);
        assert!(cyls[0].0.x1 > cyls[0].0.x0, "visible bond segment must have positive forward length");
    }

    #[test]
    fn coplanar_bond_sorts_behind_both_atoms() {
        let mut s = base_scene();
        s.atoms.push(mk_atom([-1.0, 0.0, 0.0], 0.4, 0x909090, ""));
        s.atoms.push(mk_atom([1.0, 0.0, 0.0], 0.4, 0x3050f8, ""));
        s.bonds.push(mk_bond(
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            0.4,
            0.4,
            0x909090,
            0x3050f8,
            ExportBondKind::Solid(1),
        ));
        let prims = collect_primitives(&s);
        assert_eq!(prims.len(), 4);
        assert!(matches!(prims[0].1, DrawPrim::Cyl { .. }));
        assert!(matches!(prims[1].1, DrawPrim::Cyl { .. }));
        assert!(matches!(prims[2].1, DrawPrim::Atom { .. }));
        assert!(matches!(prims[3].1, DrawPrim::Atom { .. }));
    }

    #[test]
    fn end_on_and_small_h_double_bonds_produce_finite_geometry() {
        let mut s = base_scene();
        s.atoms.push(mk_atom([0.0, 0.0, 0.0], 0.12, 0xffffff, ""));
        s.atoms.push(mk_atom([0.0, 0.0, 1.5], 0.12, 0xffffff, ""));
        s.atoms.push(mk_atom([1.0, 0.0, 0.0], 0.12, 0xffffff, ""));
        s.bonds.push(mk_bond(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.5],
            0.12,
            0.12,
            0xffffff,
            0xffffff,
            ExportBondKind::Solid(1),
        ));
        s.bonds.push(mk_bond(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            0.12,
            0.12,
            0xffffff,
            0xffffff,
            ExportBondKind::Solid(2),
        ));
        let prims = collect_primitives(&s);
        for (_, p) in &prims {
            if let DrawPrim::Cyl { geom, .. } = p {
                assert!(geom.x0.is_finite() && geom.y0.is_finite() && geom.x1.is_finite() && geom.y1.is_finite());
                if let Some(cp) = cylinder_cubic_path(geom, None) {
                    assert!(cp.l0.0.is_finite() && cp.r1.1.is_finite());
                    for pt in cp.start_arc {
                        assert!(pt.0.is_finite() && pt.1.is_finite());
                    }
                }
            }
        }
    }

    #[test]
    fn perspective_sphere_projects_to_ellipse_with_outward_shift() {
        let mut s = base_scene();
        s.perspective = Some(10.0);
        let (sp, vz) = project_sphere(&s, [3.0, 0.0, 0.0], 0.8).expect("in front of camera");
        assert!((vz - 0.0).abs() < 1e-5);
        assert!(sp.rx > sp.ry, "off-axis perspective sphere must elongate radially: rx={} ry={}", sp.rx, sp.ry);
        let naive_cx = s.width as f32 * 0.5 + 3.0 * s.k;
        assert!(sp.cx > naive_cx, "perspective silhouette center shifts outward: cx={} naive={}", sp.cx, naive_cx);

        s.perspective = None;
        let (ortho, _) = project_sphere(&s, [3.0, 0.0, 0.0], 0.8).expect("ortho");
        assert!((ortho.rx - ortho.ry).abs() < 1e-4 && (ortho.rx - 80.0).abs() < 1e-3);
    }

    #[test]
    fn surface_backface_culling_quad_wireframe_and_dots() {
        let mut s = base_scene();
        // Quad split into 2 CCW front-facing triangles + 1 CW back-facing triangle
        let mk_surf = |wireframe: bool, dots: bool| ExportSurface {
            group_id: 0,
            pos: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            nrm: vec![[0.0, 0.0, 1.0]; 4],
            tri: vec![[0, 1, 2], [0, 2, 3], [0, 3, 1]],
            colors: vec![0x2563eb],
            opacity: 1.0,
            wireframe,
            mesh_overlay: false,
            dots,
            flat_shading: false,
            all_layers: false,
            ambient: 0.28,
            diffuse: 0.72,
            specular: 0.45,
            shininess: 36.0,
            rim_strength: 0.0,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        };

        s.surfaces = vec![mk_surf(false, false)];
        let tris = collect_primitives(&s)
            .into_iter()
            .filter(|(_, p)| matches!(p, DrawPrim::Tri { .. }))
            .count();
        assert_eq!(tris, 2, "back-facing CW triangle must be culled on opaque surface");

        // Quad pair only -> 4 deduplicated boundary edges (diagonal (0,2) skipped)
        let mut wf = mk_surf(true, false);
        wf.tri.pop();
        s.surfaces = vec![wf];
        let segs = collect_primitives(&s)
            .into_iter()
            .filter(|(_, p)| matches!(p, DrawPrim::Seg { .. }))
            .count();
        assert_eq!(segs, 4, "quad wireframe must skip diagonal and deduplicate edges");

        s.surfaces = vec![mk_surf(false, true)];
        let dots = collect_primitives(&s)
            .into_iter()
            .filter(|(_, p)| matches!(p, DrawPrim::Dot { .. }))
            .count();
        assert_eq!(dots, 4, "dots surface must emit one dot per vertex");
    }

    #[test]
    fn label_sorts_on_front_cap_and_arrow_trims_to_atom_surface() {
        let mut s = base_scene();
        s.atoms.push(mk_atom([0.0, 0.0, 0.0], 0.4, 0x909090, "C"));
        s.arrows.push(ExportArrow {
            start: [0.0, 0.0, 0.0],
            tip: [1.5, 0.0, 0.0],
            start_radius: 0.4,
            color: 0x0ea5e9,
        });
        let prims = collect_primitives(&s);
        let atom_idx = prims.iter().position(|(_, p)| matches!(p, DrawPrim::Atom { .. })).unwrap();
        let label_idx = prims.iter().position(|(_, p)| matches!(p, DrawPrim::Label { .. })).unwrap();
        assert!(label_idx > atom_idx, "label must sort after its parent atom");
        let arrow_cyl = prims
            .iter()
            .find_map(|(_, p)| match p {
                DrawPrim::Cyl { geom, color: 0x0ea5e9, .. } => Some(geom),
                _ => None,
            })
            .expect("arrow shaft must be emitted as trimmed Cyl");
        let atom_cx = s.width as f32 * 0.5;
        assert!(
            arrow_cyl.x0 > atom_cx + 30.0,
            "arrow shaft must start at atom ball surface: x0={} atom_cx={}",
            arrow_cyl.x0,
            atom_cx
        );
    }

    #[test]
    fn stick_mode_and_small_h_multibond_trim_without_shoulders() {
        assert_eq!(
            sphere_trim_dist(0.08, 0.0, 0.08),
            0.0,
            "Stick-mode joint sphere (R == cyl_r) must meet cylinder tangentially at equator"
        );
        assert_eq!(
            sphere_trim_dist(0.124, 0.10, 0.0425),
            0.0,
            "small H double bond where |off| + r_b > R must tuck cleanly without detaching"
        );
        let expected_c = (0.304f32 * 0.304 - 0.08 * 0.08).sqrt();
        assert!((sphere_trim_dist(0.304, 0.0, 0.08) - expected_c).abs() < 1e-5);
    }

    #[test]
    fn two_lobe_translucent_orbital_around_molecule_emits_single_front_surface_group() {
        let mut s = base_scene();
        // Enclosed H2O molecule near z = 0
        s.atoms.push(mk_atom([0.0, 0.0, 0.0], 0.30, 0xff0d0d, "O"));
        s.atoms.push(mk_atom([-0.76, 0.58, 0.0], 0.16, 0xffffff, ""));
        s.atoms.push(mk_atom([0.76, 0.58, 0.0], 0.16, 0xffffff, ""));
        s.bonds.push(mk_bond(
            [0.0, 0.0, 0.0],
            [-0.76, 0.58, 0.0],
            0.30,
            0.16,
            0xff0d0d,
            0xffffff,
            ExportBondKind::Solid(1),
        ));
        s.bonds.push(mk_bond(
            [0.0, 0.0, 0.0],
            [0.76, 0.58, 0.0],
            0.30,
            0.16,
            0xff0d0d,
            0xffffff,
            ExportBondKind::Solid(1),
        ));

        // Positive lobe in front of molecule (z = +0.8) and negative lobe off to side/rear (z = -0.4),
        // both belonging to parent orbital group_id = 0.
        let mk_lobe = |pos: Vec<[f32; 3]>, color: u32| ExportSurface {
            group_id: 0,
            pos,
            nrm: vec![[0.0, 0.0, 1.0]; 3],
            tri: vec![[0, 1, 2]],
            colors: vec![color],
            opacity: 0.72,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.32,
            diffuse: 0.68,
            specular: 0.35,
            shininess: 12.0,
            rim_strength: 0.15,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        };
        s.surfaces.push(mk_lobe(
            vec![[-1.2, -0.8, 0.8], [1.2, -0.8, 0.8], [0.0, 1.3, 0.8]],
            0x2563eb,
        ));
        s.surfaces.push(mk_lobe(
            vec![[1.5, -0.6, -0.4], [2.6, -0.6, -0.4], [2.0, 0.7, -0.4]],
            0xea580c,
        ));

        let prims = collect_primitives(&s);
        let surf_positions: Vec<usize> = prims
            .iter()
            .enumerate()
            .filter_map(|(idx, (_, p))| matches!(p, DrawPrim::FrontSurface(_)).then_some(idx))
            .collect();
        assert_eq!(
            surf_positions.len(),
            1,
            "both lobes sharing group_id=0 must unify into exactly 1 FrontSurfaceGroup"
        );
        let surf_pos = surf_positions[0];
        if let DrawPrim::FrontSurface(grp) = &prims[surf_pos].1 {
            assert_eq!(grp.group_id, 0);
            assert!((grp.base_opacity - 0.72).abs() < 1e-5);
            assert!(grp.has_fresnel_alpha);
            assert!(grp.tris.len() >= 2);
        } else {
            unreachable!();
        }
        for (idx, (_, p)) in prims.iter().enumerate() {
            if matches!(p, DrawPrim::Atom { .. } | DrawPrim::Cyl { .. } | DrawPrim::Label { .. }) {
                assert!(
                    idx < surf_pos,
                    "enclosed molecule primitive at {idx} must sort before FrontSurface at {surf_pos}"
                );
            }
        }
    }

    #[test]
    fn piercing_bond_splits_into_behind_and_front_segments_across_front_surface() {
        let mut s = base_scene();
        // Far atom inside orbital (z = -0.6), near atom protruding outside front wall (z = +1.0)
        s.atoms.push(mk_atom([-0.5, 0.0, -0.6], 0.22, 0x909090, ""));
        s.atoms.push(mk_atom([0.5, 0.0, 1.0], 0.22, 0x3050f8, ""));
        s.bonds.push(mk_bond(
            [-0.5, 0.0, -0.6],
            [0.5, 0.0, 1.0],
            0.22,
            0.22,
            0x909090,
            0x3050f8,
            ExportBondKind::Solid(1),
        ));
        // Translucent front-layer wall at z = -0.05 (piercing through the interior of the first half-bond)
        s.surfaces.push(ExportSurface {
            group_id: 0,
            pos: vec![[-1.5, -1.5, -0.05], [1.5, -1.5, -0.05], [0.0, 1.8, -0.05]],
            nrm: vec![[0.0, 0.0, 1.0]; 3],
            tri: vec![[0, 1, 2]],
            colors: vec![0x2563eb],
            opacity: 0.65,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.30,
            diffuse: 0.70,
            specular: 0.35,
            shininess: 24.0,
            rim_strength: 0.15,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        });

        let prims = collect_primitives(&s);
        let surf_pos = prims
            .iter()
            .position(|(_, p)| matches!(p, DrawPrim::FrontSurface(_)))
            .expect("FrontSurface present");
        let cyls_before = prims[..surf_pos]
            .iter()
            .filter(|(_, p)| matches!(p, DrawPrim::Cyl { .. }))
            .count();
        let cyls_after = prims[surf_pos + 1..]
            .iter()
            .filter(|(_, p)| matches!(p, DrawPrim::Cyl { .. }))
            .count();
        assert_eq!(
            (cyls_before, cyls_after),
            (1, 2),
            "piercing single bond (2 half-bonds) must split the pierced half-bond into 1 behind + 2 in-front cylinders"
        );
        let atoms_before = prims[..surf_pos]
            .iter()
            .filter(|(_, p)| matches!(p, DrawPrim::Atom { color: 0x909090, .. }))
            .count();
        let atoms_after = prims[surf_pos + 1..]
            .iter()
            .filter(|(_, p)| matches!(p, DrawPrim::Atom { color: 0x3050f8, .. }))
            .count();
        assert_eq!(atoms_before, 1, "interior atom must sort before FrontSurface");
        assert_eq!(atoms_after, 1, "exterior front atom must sort after FrontSurface");
    }

    #[test]
    fn phong_subdivision_refines_glossy_curved_triangle_and_bounds_depth() {
        let mut s = base_scene();
        let mk_glass = |nrm: Vec<[f32; 3]>| ExportSurface {
            group_id: 0,
            pos: vec![[-1.0, -0.8, 0.0], [1.0, -0.8, 0.0], [0.0, 1.0, 0.0]],
            nrm,
            tri: vec![[0, 1, 2]],
            colors: vec![0x3b82f6],
            opacity: 0.35,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.20,
            diffuse: 0.55,
            specular: 0.90,
            shininess: 72.0,
            rim_strength: 0.80,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        };

        // Curved normals sweeping across the Headlight specular half-vector H1 = [-0.195, 0.227, 0.954]
        s.surfaces = vec![mk_glass(vec![
            [-0.65, -0.35, 0.67],
            [0.45, -0.35, 0.82],
            [-0.20, 0.80, 0.56],
        ])];
        let prims_curved = collect_primitives(&s);
        let grp_curved = prims_curved
            .iter()
            .find_map(|(_, p)| match p {
                DrawPrim::FrontSurface(g) => Some(g),
                _ => None,
            })
            .expect("FrontSurface present");
        assert!(
            grp_curved.tris.len() > 1 && grp_curved.tris.len() <= 16,
            "curved glossy triangle must subdivide within 2 levels (2..=16), got {}",
            grp_curved.tris.len()
        );
        for t in &grp_curved.tris {
            for (x, y) in t.pts {
                assert!(x.is_finite() && y.is_finite());
            }
            for a in t.alphas {
                assert!(a.is_finite() && (0.34..=1.0).contains(&a));
            }
        }

        // Flat normals must not subdivide
        s.surfaces = vec![mk_glass(vec![[0.0, 0.0, 1.0]; 3])];
        let prims_flat = collect_primitives(&s);
        let grp_flat = prims_flat
            .iter()
            .find_map(|(_, p)| match p {
                DrawPrim::FrontSurface(g) => Some(g),
                _ => None,
            })
            .expect("FrontSurface present");
        assert_eq!(grp_flat.tris.len(), 1, "flat-normal triangle must stay un-subdivided");
    }

    #[test]
    fn silhouette_extraction_chains_visible_boundary_and_culls_occluded_back_lobe() {
        let mut s = base_scene();
        let mk_quad_lobe = |group_id: usize, x0: f32, x1: f32, y0: f32, y1: f32, z: f32| ExportSurface {
            group_id,
            pos: vec![[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]],
            nrm: vec![[0.0, 0.0, 1.0]; 4],
            tri: vec![[0, 1, 2], [0, 2, 3]],
            colors: vec![0xf4c56c],
            opacity: 0.90,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.45,
            diffuse: 0.55,
            specular: 0.15,
            shininess: 18.0,
            rim_strength: 0.0,
            cel_bands: 0,
            outline: true,
            outline_width: 1.5,
            outline_color: 0x27272a,
        };

        // Front lobe covering [-1.2..1.2, -1.2..1.2] at z = +1.0; completely hidden rear lobe at z = -1.0
        s.surfaces = vec![
            mk_quad_lobe(0, -1.2, 1.2, -1.2, 1.2, 1.0),
            mk_quad_lobe(1, -0.6, 0.6, -0.6, 0.6, -1.0),
        ];
        let prims = collect_primitives(&s);
        let polylines: Vec<_> = prims
            .iter()
            .filter_map(|(_, p)| match p {
                DrawPrim::Polyline {
                    pts,
                    width,
                    color,
                    closed,
                    ..
                } => Some((pts, *width, *color, *closed)),
                _ => None,
            })
            .collect();
        assert_eq!(
            polylines.len(),
            1,
            "fully occluded rear lobe silhouette must be culled and front quad chained into 1 loop, got {}",
            polylines.len()
        );
        assert!(polylines[0].3, "front quad boundary must chain into a closed loop");
        assert_eq!(polylines[0].2, 0x27272a);
        assert!((polylines[0].1 - 1.5).abs() < 1e-5);
    }

    #[test]
    fn overlapping_front_and_rear_lobes_keep_enclosed_molecule_and_straddling_label_synced() {
        let mut s = base_scene();
        // Enclosed O atom at z = 0.0 sitting BETWEEN rear lobe (z = -0.8) and front lobe (z = +0.8)
        s.atoms.push(mk_atom([0.0, 0.0, 0.0], 0.35, 0xff0d0d, "O"));
        // Second atom straddling the sloped edge of a front lobe so outer sample is in front while center is behind
        s.atoms.push(mk_atom([0.95, 0.0, 0.45], 0.40, 0x909090, "C"));

        let mk_lobe = |pos: Vec<[f32; 3]>, color: u32| ExportSurface {
            group_id: 0,
            pos,
            nrm: vec![[0.0, 0.0, 1.0]; 3],
            tri: vec![[0, 1, 2]],
            colors: vec![color],
            opacity: 0.72,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.32,
            diffuse: 0.68,
            specular: 0.35,
            shininess: 12.0,
            rim_strength: 0.15,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        };
        // Rear lobe directly behind O and C at z = -0.8
        s.surfaces.push(mk_lobe(
            vec![[-1.8, -1.5, -0.8], [1.8, -1.5, -0.8], [0.0, 1.8, -0.8]],
            0xea580c,
        ));
        // Front lobe directly in front of O at z = +0.8, with right edge cutting across C
        s.surfaces.push(mk_lobe(
            vec![[-1.2, -1.2, 0.8], [1.05, -1.2, 0.8], [0.0, 1.5, 0.8]],
            0x2563eb,
        ));

        let prims = collect_primitives(&s);
        let surf_pos = prims
            .iter()
            .position(|(_, p)| matches!(p, DrawPrim::FrontSurface(_)))
            .expect("FrontSurface present");

        let o_atom_pos = prims
            .iter()
            .position(|(_, p)| matches!(p, DrawPrim::Atom { color: 0xff0d0d, .. }))
            .unwrap();
        let o_lbl_pos = prims
            .iter()
            .position(|(_, p)| matches!(p, DrawPrim::Label { text: "O", .. }))
            .unwrap();
        assert!(
            o_atom_pos < surf_pos && o_lbl_pos < surf_pos,
            "enclosed O atom ({o_atom_pos}) and label ({o_lbl_pos}) between overlapping +/- lobes must stay behind FrontSurface ({surf_pos})"
        );

        let c_atom_pos = prims
            .iter()
            .position(|(_, p)| matches!(p, DrawPrim::Atom { color: 0x909090, .. }))
            .unwrap();
        let c_lbl_pos = prims
            .iter()
            .position(|(_, p)| matches!(p, DrawPrim::Label { text: "C", .. }))
            .unwrap();
        assert_eq!(
            c_atom_pos < surf_pos,
            c_lbl_pos < surf_pos,
            "straddling C atom ({c_atom_pos}) and its label ({c_lbl_pos}) must stay on the same side of FrontSurface ({surf_pos})"
        );
        assert!(c_lbl_pos > c_atom_pos, "label must never be buried behind its own opaque atom");
    }

    #[test]
    fn opaque_toon_curved_lobe_emits_silhouette_after_all_same_lobe_triangles() {
        let mut s = base_scene();
        // Opaque Toon dome: 4 rim vertices at z = 0.0, raised center apex at z = +0.6
        s.surfaces.push(ExportSurface {
            group_id: 0,
            pos: vec![
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [1.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
                [0.0, 0.0, 0.6],
            ],
            nrm: vec![[0.0, 0.0, 1.0]; 5],
            tri: vec![[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
            colors: vec![0x3b82f6],
            opacity: 1.0,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.35,
            diffuse: 0.65,
            specular: 0.15,
            shininess: 24.0,
            rim_strength: 0.0,
            cel_bands: 3,
            outline: true,
            outline_width: 2.0,
            outline_color: 0x111827,
        });

        let prims = collect_primitives(&s);
        let last_tri_pos = prims
            .iter()
            .rposition(|(_, p)| matches!(p, DrawPrim::Tri { .. }))
            .expect("opaque triangles present");
        let outline_pos = prims
            .iter()
            .position(|(_, p)| matches!(p, DrawPrim::Polyline { .. }))
            .expect("Toon outline polyline present");
        assert!(
            outline_pos > last_tri_pos,
            "opaque Toon silhouette ({outline_pos}) must sort after all triangles of its own lobe (last tri at {last_tri_pos})"
        );
    }

    #[test]
    fn split_coplanar_bond_at_zero_z_does_not_panic_and_keeps_coplanar_priority() {
        let mut s = base_scene();
        s.atoms.push(mk_atom([-1.0, 0.0, 0.0], 0.20, 0x909090, ""));
        s.atoms.push(mk_atom([1.0, 0.0, 0.0], 0.20, 0x3050f8, ""));
        s.bonds.push(mk_bond(
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            0.20,
            0.20,
            0x909090,
            0x3050f8,
            ExportBondKind::Solid(1),
        ));
        // Tilted front-facing plane z = x + 0.4 cutting the coplanar z=0 half-bond at x = -0.4
        s.surfaces.push(ExportSurface {
            group_id: 0,
            pos: vec![[-1.0, -1.0, -0.6], [0.2, -1.0, 0.6], [-0.4, 1.2, 0.0]],
            nrm: vec![[-0.707, 0.0, 0.707]; 3],
            tri: vec![[0, 1, 2]],
            colors: vec![0x2563eb],
            opacity: 0.65,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.30,
            diffuse: 0.70,
            specular: 0.20,
            shininess: 24.0,
            rim_strength: 0.0,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        });

        let prims = collect_primitives(&s);
        let surf_pos = prims
            .iter()
            .position(|(_, p)| matches!(p, DrawPrim::FrontSurface(_)))
            .expect("FrontSurface present");
        let cyl_keys: Vec<(usize, DepthKey)> = prims
            .iter()
            .enumerate()
            .filter_map(|(idx, (k, p))| matches!(p, DrawPrim::Cyl { .. }).then_some((idx, *k)))
            .collect();
        assert_eq!(cyl_keys.len(), 3, "tilted triangle must split first half-bond into 2 pieces + 1 second half-bond");
        assert!(
            cyl_keys.iter().all(|(_, k)| k.priority == 0 && k.z.abs() < 1e-6),
            "all split coplanar bond pieces must preserve coplanar DepthKey priority 0: {cyl_keys:?}"
        );
        assert!(
            cyl_keys.iter().any(|&(idx, _)| idx < surf_pos)
                && cyl_keys.iter().any(|&(idx, _)| idx > surf_pos),
            "split coplanar pieces must layer on both sides of tilted FrontSurface ({surf_pos}): {cyl_keys:?}"
        );
    }

    #[test]
    fn foreground_atom_passes_disjoint_earlier_front_surface_group() {
        let mut s = base_scene();
        // Foreground atom + label over the right surface group at Z = +2.0
        s.atoms.push(mk_atom([1.8, 0.0, 2.0], 0.35, 0x10b981, "F"));

        let mk_group = |group_id: usize, x0: f32, x1: f32, z: f32, col: u32| ExportSurface {
            group_id,
            pos: vec![[x0, -1.0, z], [x1, -1.0, z], [0.5 * (x0 + x1), 1.2, z]],
            nrm: vec![[0.0, 0.0, 1.0]; 3],
            tri: vec![[0, 1, 2]],
            colors: vec![col],
            opacity: 0.70,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.30,
            diffuse: 0.70,
            specular: 0.20,
            shininess: 24.0,
            rim_strength: 0.0,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        };
        // Disjoint earlier group on the left at Z = -1.0, plus overlapping group on the right at Z = +1.0
        s.surfaces.push(mk_group(0, -2.6, -1.0, -1.0, 0xdc2626));
        s.surfaces.push(mk_group(1, 1.0, 2.6, 1.0, 0x2563eb));

        let prims = collect_primitives(&s);
        let last_surf_pos = prims
            .iter()
            .rposition(|(_, p)| matches!(p, DrawPrim::FrontSurface(_)))
            .expect("two FrontSurface groups present");
        let atom_pos = prims
            .iter()
            .position(|(_, p)| matches!(p, DrawPrim::Atom { .. }))
            .unwrap();
        let lbl_pos = prims
            .iter()
            .position(|(_, p)| matches!(p, DrawPrim::Label { text: "F", .. }))
            .unwrap();
        assert!(
            atom_pos > last_surf_pos && lbl_pos > atom_pos,
            "foreground atom ({atom_pos}) and label ({lbl_pos}) must render after both FrontSurface groups (last at {last_surf_pos})"
        );
    }
}
