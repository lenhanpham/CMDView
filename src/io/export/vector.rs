//! Pure-Rust scalable 2D vector exporters (SVG 1.1 and EPS Level 2) from the live 3D visualization.

mod shading;

use crate::chem::{cross, dot, len, sub};
use shading::{apply_depth_cue, blend_rgb, rgb_f, scale_rgb, shade_surface_vertex, SurfaceLightParams};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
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

pub(crate) struct ExportSurface {
    pub(crate) pos: Vec<[f32; 3]>,
    pub(crate) nrm: Vec<[f32; 3]>,
    pub(crate) tri: Vec<[u32; 3]>,
    pub(crate) colors: Vec<u32>,
    pub(crate) opacity: f32,
    pub(crate) wireframe: bool,
    pub(crate) dots: bool,
    pub(crate) flat_shading: bool,
    pub(crate) all_layers: bool,
    pub(crate) ambient: f32,
    pub(crate) diffuse: f32,
    pub(crate) specular: f32,
    pub(crate) shininess: f32,
    pub(crate) rim_strength: f32,
    pub(crate) cel_bands: u8,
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
    #[allow(dead_code)]
    pub(super) rot_deg: f32,
}

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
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
#[allow(dead_code)]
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

#[allow(dead_code)]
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
    Tri {
        pts: [(f32, f32); 3],
        cols: [u32; 3],
        opacity: f32,
        surface_idx: usize,
        front_layer: bool,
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
#[allow(dead_code)]
pub(super) fn cylinder_cubic_path(geom: &CylGeom, flip_y: Option<f32>) -> Option<CylPath> {
    const KAPPA: f32 = 0.552_284_75;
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
    let eff_off = lateral_off.abs().min(radius * 0.78);
    let eff_r = cyl_r.min(radius * 0.78);
    let sq = radius * radius - eff_off * eff_off - eff_r * eff_r;
    sq.max(0.0).sqrt()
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

pub(super) fn collect_primitives<'a>(scene: &'a ExportScene) -> Vec<(DepthKey, DrawPrim<'a>)> {
    let mut list: Vec<(DepthKey, DrawPrim<'a>)> = Vec::with_capacity(
        scene.atoms.len() * 2 + scene.bonds.len() * 2 + scene.arrows.len() * 2 + 16,
    );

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

    // 1. Atoms & front-cap labels
    for a in &scene.atoms {
        let Some((proj, vz)) = project_sphere(scene, a.pos, a.radius) else {
            continue;
        };
        let (stroke_color, stroke_width) = if a.picked {
            (Some(0xf59e0b), 2.5)
        } else if a.outlined {
            (Some(scene.outline_color), scene.outline_width.max(0.5))
        } else {
            (None, 0.0)
        };
        let col = cue(a.color, vz);
        list.push((
            DepthKey { z: vz, priority: 1 },
            DrawPrim::Atom {
                proj,
                color: col,
                metallic: a.metallic,
                roughness: a.roughness,
                cel_bands: a.cel_bands,
                unlit: a.unlit,
                stroke_color,
                stroke_width,
            },
        ));
        if !a.label.is_empty() && proj.ry >= 4.0 {
            let fs = (proj.ry * 0.92).clamp(6.0, 48.0);
            list.push((
                DepthKey {
                    z: vz + a.radius + 0.01,
                    priority: 2,
                },
                DrawPrim::Label {
                    x: proj.cx,
                    y: proj.cy,
                    font_size: fs,
                    color: cue(a.text_color, vz + a.radius),
                    text: &a.label,
                },
            ));
        }
    }

    // 2. Bonds (ordered far-to-near, trimmed to atom sphere surfaces)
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

        // Lateral view-space screen-plane offset vector perpendicular to projected axis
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

        let mut push_bar = |off: f32, width_ang: f32, t0: f32, t1: f32, col: u32, is_mid_join: bool| {
            let r_b = 0.5 * width_ang;
            let sa = sphere_trim_dist(ra, off, r_b);
            let sb = sphere_trim_dist(rb, off, r_b);
            let (s_start, s_end) = if coplanar {
                ((sa - 0.03).max(0.0), (len_3d - (sb - 0.03).max(0.0)).min(len_3d))
            } else {
                ((sa - 0.015).max(0.0), (len_3d - (sb - 0.04).max(0.0)).min(len_3d))
            };
            let seg_a = (t0 * len_3d).max(s_start);
            let seg_b = (t1 * len_3d).min(s_end);
            if seg_b <= seg_a + 1e-4 {
                return;
            }
            let v0 = [
                va[0] + u[0] * seg_a + ox * off,
                va[1] + u[1] * seg_a + oy * off,
                va[2] + u[2] * seg_a,
            ];
            let v1 = [
                va[0] + u[0] * seg_b + ox * off,
                va[1] + u[1] * seg_b + oy * off,
                va[2] + u[2] * seg_b,
            ];
            let (x0, y0, z0, k0) = project_view(scene, v0);
            let (x1, y1, z1, k1) = project_view(scene, v1);
            let r0 = (r_b * k0).max(0.6);
            let r1 = (r_b * k1).max(0.6);
            let z_mid = 0.5 * (z0 + z1);
            let key = if coplanar {
                DepthKey { z: va[2], priority: 0 }
            } else {
                DepthKey {
                    z: z_mid.clamp(va[2] + 1e-5, vb[2] - 1e-5),
                    priority: 1,
                }
            };
            let cap_end = t1 < 0.99 && !is_mid_join && seg_b < s_end - 1e-3;
            let extend_end_px = if is_mid_join { 0.55 } else { 0.0 };
            list.push((
                key,
                DrawPrim::Cyl {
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
            ));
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

    // 3. Vibration arrows (shaft trimmed to atom ball surface)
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
        list.push((
            DepthKey { z: z_mid, priority: 1 },
            DrawPrim::Cyl {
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
        ));
        list.push((
            DepthKey { z: z1 + 0.05, priority: 1 },
            DrawPrim::Poly {
                pts: [
                    (x1, y1),
                    (nx + px * head_w, ny + py * head_w),
                    (nx - px * head_w, ny - py * head_w),
                ],
                color: cue(arr.color, z1),
            },
        ));
    }

    // 4. Unit cell edges
    if let Some(corners) = scene.cell_corners {
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
            (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
        ];
        let proj: Vec<_> = corners.iter().map(|&c| project(scene, c)).collect();
        for (a, b) in EDGES {
            let (x0, y0, z0, _) = proj[a];
            let (x1, y1, z1, _) = proj[b];
            let z = 0.5 * (z0 + z1);
            list.push((
                DepthKey { z, priority: 1 },
                DrawPrim::Seg {
                    x0,
                    y0,
                    x1,
                    y1,
                    width: 1.5,
                    color: cue(0x64748b, z),
                },
            ));
        }
    }

    // 5. Volumetric surfaces (per-vertex shaded Gouraud triangles, backface culling, quad wireframe, dots)
    for (surf_idx, s) in scene.surfaces.iter().enumerate() {
        if s.pos.is_empty() || (!s.dots && s.tri.is_empty()) {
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
        let per_vert = s.colors.len() == s.pos.len();
        let ucol = s.colors.first().copied().unwrap_or(0x2563eb);
        let light_params = SurfaceLightParams {
            key_light: scene.key_light,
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
                let col = cue(shade_surface_vertex(base, view_nrm[i], &light_params), proj[i].2);
                list.push((
                    DepthKey { z: proj[i].2, priority: 1 },
                    DrawPrim::Dot {
                        x: proj[i].0,
                        y: proj[i].1,
                        r: 1.4,
                        color: col,
                    },
                ));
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
                list.push((
                    DepthKey { z, priority: 1 },
                    DrawPrim::Seg {
                        x0: u.0,
                        y0: u.1,
                        x1: v.0,
                        y1: v.1,
                        width: 0.85,
                        color: cue(base, z),
                    },
                ));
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

        let vert_shaded: Vec<u32> = if !s.flat_shading {
            (0..s.pos.len())
                .map(|i| {
                    let base = if per_vert { s.colors[i] } else { ucol };
                    cue(shade_surface_vertex(base, view_nrm[i], &light_params), proj[i].2)
                })
                .collect()
        } else {
            Vec::new()
        };

        let opacity = s.opacity.clamp(0.05, 1.0);
        let front_layer = !s.all_layers;
        let cull_back = opacity >= 0.995 || front_layer;

        for &[i0, i1, i2] in &s.tri {
            let (ia, ib, ic) = (i0 as usize, i1 as usize, i2 as usize);
            if ia >= proj.len() || ib >= proj.len() || ic >= proj.len() {
                continue;
            }
            let (v0, v1, v2) = (view_pos[ia], view_pos[ib], view_pos[ic]);
            let face_n = cross(sub(v1, v0), sub(v2, v0));
            if cull_back {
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
                if facing <= 0.0 {
                    continue;
                }
            }

            let (p0, p1, p2) = (proj[ia], proj[ib], proj[ic]);
            let z = (p0.2 + p1.2 + p2.2) / 3.0;
            let cols = if s.flat_shading {
                let c_base = if per_vert {
                    blend_rgb(blend_rgb(s.colors[ia], s.colors[ib], 0.5), s.colors[ic], 1.0 / 3.0)
                } else {
                    ucol
                };
                let c = cue(shade_surface_vertex(c_base, face_n, &light_params), z);
                [c, c, c]
            } else {
                [vert_shaded[ia], vert_shaded[ib], vert_shaded[ic]]
            };

            list.push((
                DepthKey { z, priority: 1 },
                DrawPrim::Tri {
                    pts: [(p0.0, p0.1), (p1.0, p1.1), (p2.0, p2.1)],
                    cols,
                    opacity,
                    surface_idx: surf_idx,
                    front_layer,
                },
            ));
        }
    }

    // Painter's algorithm: back-to-front by view-space Z, then tie-break priority
    list.sort_by(|a, b| a.0.cmp_key(&b.0));
    list
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Format the current visualization as a standalone SVG 1.1 vector document.
pub(crate) fn format_svg(scene: &ExportScene) -> String {
    let w = scene.width.max(1);
    let h = scene.height.max(1);
    let prims = collect_primitives(scene);

    // Collect unique atom colors for reusable 3D radial gradients
    let mut grad_ids: HashMap<u32, usize> = HashMap::new();
    let mut grad_colors: Vec<u32> = Vec::new();
    for (_, p) in &prims {
        if let DrawPrim::Atom { color, .. } = *p {
            grad_ids.entry(color).or_insert_with(|| {
                let id = grad_colors.len();
                grad_colors.push(color);
                id
            });
        }
    }

    let mut out = String::with_capacity(16 * 1024);
    let _ = writeln!(
        out,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\">"
    );
    out.push_str("  <defs>\n");
    match scene.background {
        ExportBg::VerticalGradient { top, bottom } => {
            let _ = writeln!(
                out,
                "    <linearGradient id=\"bg\" x1=\"0\" y1=\"0\" x2=\"0\" y2=\"1\">\n      <stop offset=\"0%\" stop-color=\"#{top:06x}\"/>\n      <stop offset=\"100%\" stop-color=\"#{bottom:06x}\"/>\n    </linearGradient>"
            );
        }
        ExportBg::RadialVignette { center, edge } => {
            let _ = writeln!(
                out,
                "    <radialGradient id=\"bg\" cx=\"50%\" cy=\"50%\" r=\"72%\">\n      <stop offset=\"0%\" stop-color=\"#{center:06x}\"/>\n      <stop offset=\"100%\" stop-color=\"#{edge:06x}\"/>\n    </radialGradient>"
            );
        }
        _ => {}
    }
    for (id, &col) in grad_colors.iter().enumerate() {
        let hi = blend_rgb(col, 0xffffff, 0.58);
        let mid = col;
        let lo = scale_rgb(col, 0.52);
        let _ = writeln!(
            out,
            "    <radialGradient id=\"a{id}\" cx=\"35%\" cy=\"32%\" r=\"68%\" fx=\"30%\" fy=\"28%\">\n      <stop offset=\"0%\" stop-color=\"#{hi:06x}\"/>\n      <stop offset=\"48%\" stop-color=\"#{mid:06x}\"/>\n      <stop offset=\"100%\" stop-color=\"#{lo:06x}\"/>\n    </radialGradient>"
        );
    }
    out.push_str("  </defs>\n");

    match scene.background {
        ExportBg::Solid(c) => {
            let _ = writeln!(out, "  <rect width=\"{w}\" height=\"{h}\" fill=\"#{c:06x}\"/>");
        }
        ExportBg::VerticalGradient { .. } | ExportBg::RadialVignette { .. } => {
            let _ = writeln!(out, "  <rect width=\"{w}\" height=\"{h}\" fill=\"url(#bg)\"/>");
        }
        ExportBg::Transparent => {}
    }

    for (_, p) in &prims {
        match *p {
            DrawPrim::Seg { x0, y0, x1, y1, width, color } => {
                let _ = writeln!(
                    out,
                    "  <line x1=\"{x0:.2}\" y1=\"{y0:.2}\" x2=\"{x1:.2}\" y2=\"{y1:.2}\" stroke=\"#{color:06x}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\"/>"
                );
            }
            DrawPrim::Cyl { geom, color, .. } => {
                let w_px = (geom.r0 + geom.r1).max(1.2);
                let _ = writeln!(
                    out,
                    "  <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"#{color:06x}\" stroke-width=\"{w_px:.2}\" stroke-linecap=\"round\"/>",
                    geom.x0, geom.y0, geom.x1, geom.y1
                );
            }
            DrawPrim::Tri { pts, cols, opacity, .. } => {
                let color = blend_rgb(blend_rgb(cols[0], cols[1], 0.5), cols[2], 1.0 / 3.0);
                let _ = writeln!(
                    out,
                    "  <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"#{color:06x}\" fill-opacity=\"{opacity:.3}\"/>",
                    pts[0].0, pts[0].1, pts[1].0, pts[1].1, pts[2].0, pts[2].1
                );
            }
            DrawPrim::Dot { x, y, r, color } => {
                let _ = writeln!(out, "  <circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{r:.2}\" fill=\"#{color:06x}\"/>");
            }
            DrawPrim::Poly { pts, color } => {
                let _ = writeln!(
                    out,
                    "  <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"#{color:06x}\"/>",
                    pts[0].0, pts[0].1, pts[1].0, pts[1].1, pts[2].0, pts[2].1
                );
            }
            DrawPrim::Atom { proj, color, stroke_color, stroke_width, .. } => {
                let gid = grad_ids[&color];
                if let Some(sc) = stroke_color {
                    let _ = writeln!(
                        out,
                        "  <circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{:.2}\" fill=\"url(#a{gid})\" stroke=\"#{sc:06x}\" stroke-width=\"{stroke_width:.2}\"/>",
                        proj.cx, proj.cy, proj.rx
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  <circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{:.2}\" fill=\"url(#a{gid})\"/>",
                        proj.cx, proj.cy, proj.rx
                    );
                }
            }
            DrawPrim::Label { x, y, font_size, color, text } => {
                let esc = xml_escape(text);
                let _ = writeln!(
                    out,
                    "  <text x=\"{x:.2}\" y=\"{y:.2}\" fill=\"#{color:06x}\" font-family=\"sans-serif\" font-weight=\"bold\" font-size=\"{font_size:.1}\" text-anchor=\"middle\" dominant-baseline=\"central\">{esc}</text>"
                );
            }
        }
    }

    if scene.show_axes {
        let u = scene.axes_scale.max(1.0);
        let (ox, oy) = scene.axes_origin.unwrap_or((60.0 * u, h as f32 - 60.0 * u));
        let mut axes = [
            (0usize, "X", 0xdc2626u32, [scene.rot[0][0], -scene.rot[1][0], scene.rot[2][0]]),
            (1usize, "Y", 0x16a34au32, [scene.rot[0][1], -scene.rot[1][1], scene.rot[2][1]]),
            (2usize, "Z", 0x2563ebu32, [scene.rot[0][2], -scene.rot[1][2], scene.rot[2][2]]),
        ];
        axes.sort_by(|a, b| a.3[2].total_cmp(&b.3[2]));
        for &(_, name, col, d) in &axes {
            let ex = ox + d[0] * 38.0 * u;
            let ey = oy + d[1] * 38.0 * u;
            let lx = ox + d[0] * 50.0 * u;
            let ly = oy + d[1] * 50.0 * u;
            let _ = writeln!(
                out,
                "  <line x1=\"{ox:.1}\" y1=\"{oy:.1}\" x2=\"{ex:.1}\" y2=\"{ey:.1}\" stroke=\"#{col:06x}\" stroke-width=\"{:.1}\" stroke-linecap=\"round\"/>",
                2.4 * u
            );
            let _ = writeln!(
                out,
                "  <text x=\"{lx:.1}\" y=\"{ly:.1}\" fill=\"#{col:06x}\" font-family=\"sans-serif\" font-weight=\"bold\" font-size=\"{:.1}\" text-anchor=\"middle\" dominant-baseline=\"central\">{name}</text>",
                11.0 * u
            );
        }
    }

    out.push_str("</svg>\n");
    out
}

fn ps_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '(' | ')' | '\\' => {
                out.push('\\');
                out.push(ch);
            }
            c if c.is_ascii() => out.push(c),
            _ => {}
        }
    }
    out
}

/// Format the current visualization as an Encapsulated PostScript (EPSF 3.0) vector file.
pub(crate) fn format_eps(scene: &ExportScene) -> String {
    let w = scene.width.max(1);
    let h = scene.height.max(1);
    let hf = h as f32;
    let prims = collect_primitives(scene);

    let mut out = String::with_capacity(16 * 1024);
    let _ = writeln!(out, "%!PS-Adobe-3.0 EPSF-3.0");
    let _ = writeln!(out, "%%BoundingBox: 0 0 {w} {h}");
    let _ = writeln!(out, "%%Creator: CMDView");
    let _ = writeln!(out, "%%Title: Molecular Visualization");
    let _ = writeln!(out, "%%LanguageLevel: 2");
    let _ = writeln!(out, "%%EndComments");
    out.push_str(
        "1 setlinecap 1 setlinejoin\n\
         /seg { setrgbcolor setlinewidth newpath moveto lineto stroke } bind def\n\
         /tri { setrgbcolor newpath moveto lineto lineto closepath fill } bind def\n\
         /ball { /rim exch def /r exch def /cy exch def /cx exch def\n\
           /b exch def /g exch def /rd exch def\n\
           rd 0.58 mul g 0.58 mul b 0.58 mul setrgbcolor\n\
           newpath cx cy r 0 360 arc fill\n\
           rd g b setrgbcolor\n\
           newpath cx r 0.14 mul sub cy r 0.14 mul add r 0.80 mul 0 360 arc fill\n\
           rd 0.55 mul 0.45 add g 0.55 mul 0.45 add b 0.55 mul 0.45 add setrgbcolor\n\
           newpath cx r 0.28 mul sub cy r 0.28 mul add r 0.36 mul 0 360 arc fill\n\
           rim 0 gt { rd 0.45 mul g 0.45 mul b 0.45 mul setrgbcolor 1.0 setlinewidth newpath cx cy r 0 360 arc stroke } if\n\
         } bind def\n",
    );

    // Background fill
    match scene.background {
        ExportBg::Solid(c) => {
            let (r, g, b) = rgb_f(c);
            let _ = writeln!(out, "{r:.4} {g:.4} {b:.4} setrgbcolor 0 0 {w} {h} rectfill");
        }
        ExportBg::VerticalGradient { top, bottom } => {
            let bands = 32;
            let bh = hf / bands as f32;
            for i in 0..bands {
                let t = i as f32 / (bands - 1) as f32;
                let c = blend_rgb(bottom, top, t);
                let (r, g, b) = rgb_f(c);
                let y = i as f32 * bh;
                let _ = writeln!(out, "{r:.4} {g:.4} {b:.4} setrgbcolor 0 {y:.2} {w} {:.2} rectfill", bh + 0.5);
            }
        }
        ExportBg::RadialVignette { center, edge } => {
            let (er, eg, eb) = rgb_f(edge);
            let _ = writeln!(out, "{er:.4} {eg:.4} {eb:.4} setrgbcolor 0 0 {w} {h} rectfill");
            let rings = 24;
            let max_r = (w as f32).hypot(hf) * 0.55;
            for i in (0..rings).rev() {
                let t = i as f32 / (rings - 1) as f32;
                let c = blend_rgb(center, edge, t * t);
                let (r, g, b) = rgb_f(c);
                let rad = max_r * (i + 1) as f32 / rings as f32;
                let _ = writeln!(
                    out,
                    "{r:.4} {g:.4} {b:.4} setrgbcolor newpath {:.2} {:.2} {rad:.2} 0 360 arc fill",
                    w as f32 * 0.5,
                    hf * 0.5
                );
            }
        }
        ExportBg::Transparent => {}
    }

    let bg_col = bg_approx(scene.background);

    for (_, p) in &prims {
        match *p {
            DrawPrim::Seg { x0, y0, x1, y1, width, color } => {
                let (r, g, b) = rgb_f(color);
                let _ = writeln!(
                    out,
                    "{x1:.2} {:.2} {x0:.2} {:.2} {width:.2} {r:.4} {g:.4} {b:.4} seg",
                    hf - y1,
                    hf - y0
                );
            }
            DrawPrim::Cyl { geom, color, .. } => {
                let (r, g, b) = rgb_f(color);
                let w_px = (geom.r0 + geom.r1).max(1.2);
                let _ = writeln!(
                    out,
                    "{:.2} {:.2} {:.2} {:.2} {w_px:.2} {r:.4} {g:.4} {b:.4} seg",
                    geom.x1,
                    hf - geom.y1,
                    geom.x0,
                    hf - geom.y0
                );
            }
            DrawPrim::Tri { pts, cols, opacity, .. } => {
                let color = blend_rgb(blend_rgb(cols[0], cols[1], 0.5), cols[2], 1.0 / 3.0);
                let col = if opacity < 0.995 {
                    blend_rgb(bg_col, color, opacity)
                } else {
                    color
                };
                let (r, g, b) = rgb_f(col);
                let _ = writeln!(
                    out,
                    "{:.2} {:.2} {:.2} {:.2} {:.2} {:.2} {r:.4} {g:.4} {b:.4} tri",
                    pts[0].0,
                    hf - pts[0].1,
                    pts[1].0,
                    hf - pts[1].1,
                    pts[2].0,
                    hf - pts[2].1
                );
            }
            DrawPrim::Dot { x, y, r, color } => {
                let (cr, cg, cb) = rgb_f(color);
                let _ = writeln!(out, "{cr:.4} {cg:.4} {cb:.4} setrgbcolor newpath {x:.2} {:.2} {r:.2} 0 360 arc fill", hf - y);
            }
            DrawPrim::Poly { pts, color } => {
                let (r, g, b) = rgb_f(color);
                let _ = writeln!(
                    out,
                    "{:.2} {:.2} {:.2} {:.2} {:.2} {:.2} {r:.4} {g:.4} {b:.4} tri",
                    pts[0].0,
                    hf - pts[0].1,
                    pts[1].0,
                    hf - pts[1].1,
                    pts[2].0,
                    hf - pts[2].1
                );
            }
            DrawPrim::Atom { proj, color, stroke_color, .. } => {
                let (cr, cg, cb) = rgb_f(color);
                let rim_flag = if stroke_color.is_some() { 1 } else { 0 };
                let _ = writeln!(
                    out,
                    "{cr:.4} {cg:.4} {cb:.4} {:.2} {:.2} {:.2} {rim_flag} ball",
                    proj.cx,
                    hf - proj.cy,
                    proj.rx
                );
            }
            DrawPrim::Label { x, y, font_size, color, text } => {
                let (tr, tg, tb) = rgb_f(color);
                let esc = ps_escape(text);
                let _ = writeln!(
                    out,
                    "/Helvetica-Bold findfont {font_size:.1} scalefont setfont {tr:.4} {tg:.4} {tb:.4} setrgbcolor ({esc}) dup stringwidth pop 2 div {x:.2} exch sub {:.2} moveto show",
                    hf - y - font_size * 0.34
                );
            }
        }
    }

    if scene.show_axes {
        let u = scene.axes_scale.max(1.0);
        let (ox_s, oy_s) = scene.axes_origin.unwrap_or((60.0 * u, hf - 60.0 * u));
        let ox = ox_s;
        let oy = hf - oy_s;
        let mut axes = [
            ("X", 0xdc2626u32, [scene.rot[0][0], scene.rot[1][0], scene.rot[2][0]]),
            ("Y", 0x16a34au32, [scene.rot[0][1], scene.rot[1][1], scene.rot[2][1]]),
            ("Z", 0x2563ebu32, [scene.rot[0][2], scene.rot[1][2], scene.rot[2][2]]),
        ];
        axes.sort_by(|a, b| a.2[2].total_cmp(&b.2[2]));
        for &(name, col, d) in &axes {
            let (r, g, b) = rgb_f(col);
            let ex = ox + d[0] * 38.0 * u;
            let ey = oy + d[1] * 38.0 * u;
            let lx = ox + d[0] * 50.0 * u;
            let ly = oy + d[1] * 50.0 * u;
            let _ = writeln!(out, "{ex:.1} {ey:.1} {ox:.1} {oy:.1} {:.1} {r:.4} {g:.4} {b:.4} seg", 2.4 * u);
            let _ = writeln!(
                out,
                "/Helvetica-Bold findfont {:.1} scalefont setfont {r:.4} {g:.4} {b:.4} setrgbcolor ({name}) dup stringwidth pop 2 div {lx:.1} exch sub {:.1} moveto show",
                11.0 * u,
                ly - 3.8 * u
            );
        }
    }

    out.push_str("showpage\n%%EOF\n");
    out
}

pub(crate) fn save_svg(path: &Path, scene: &ExportScene) -> Result<(), String> {
    let text = format_svg(scene);
    std::fs::write(path, text).map_err(|e| format!("Failed to write SVG {}: {e}", path.display()))
}

pub(crate) fn save_eps(path: &Path, scene: &ExportScene) -> Result<(), String> {
    let text = format_eps(scene);
    std::fs::write(path, text).map_err(|e| format!("Failed to write EPS {}: {e}", path.display()))
}

/// Helper to keep unused `sub` import clean when needed for vector math extensions.
#[allow(dead_code)]
fn _vec_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    sub(a, b)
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
            dots,
            flat_shading: false,
            all_layers: false,
            ambient: 0.28,
            diffuse: 0.72,
            specular: 0.45,
            shininess: 36.0,
            rim_strength: 0.0,
            cel_bands: 0,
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
}
