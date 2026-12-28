//! Pure-Rust scalable 2D vector exporters (SVG 1.1 and EPS Level 2) from the live 3D visualization.

use crate::chem::{dot, len, sub};
use std::collections::HashMap;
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
    #[allow(dead_code)]
    pub(crate) picked: bool,
    #[allow(dead_code)]
    pub(crate) cel_bands: u8,
    #[allow(dead_code)]
    pub(crate) unlit: bool,
}

pub(crate) struct ExportBond {
    pub(crate) a: [f32; 3],
    pub(crate) b: [f32; 3],
    pub(crate) side: [f32; 3],
    #[allow(dead_code)]
    pub(crate) radius_a: f32,
    #[allow(dead_code)]
    pub(crate) radius_b: f32,
    pub(crate) color_a: u32,
    pub(crate) color_b: u32,
    pub(crate) kind: ExportBondKind,
    pub(crate) metallic: f32,
    pub(crate) roughness: f32,
    #[allow(dead_code)]
    pub(crate) cel_bands: u8,
    #[allow(dead_code)]
    pub(crate) unlit: bool,
}

pub(crate) struct ExportArrow {
    pub(crate) start: [f32; 3],
    pub(crate) tip: [f32; 3],
    #[allow(dead_code)]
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
    #[allow(dead_code)]
    pub(crate) dots: bool,
    #[allow(dead_code)]
    pub(crate) flat_shading: bool,
    #[allow(dead_code)]
    pub(crate) all_layers: bool,
    #[allow(dead_code)]
    pub(crate) ambient: f32,
    #[allow(dead_code)]
    pub(crate) diffuse: f32,
    #[allow(dead_code)]
    pub(crate) specular: f32,
    #[allow(dead_code)]
    pub(crate) shininess: f32,
    #[allow(dead_code)]
    pub(crate) rim_strength: f32,
    #[allow(dead_code)]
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
    #[allow(dead_code)]
    pub(crate) key_light: [f32; 3],
    #[allow(dead_code)]
    pub(crate) depth_cue: bool,
    #[allow(dead_code)]
    pub(crate) depth_cue_strength: f32,
    #[allow(dead_code)]
    pub(crate) outline_color: u32,
    #[allow(dead_code)]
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

enum DrawPrim<'a> {
    Atom {
        x: f32,
        y: f32,
        r: f32,
        color: u32,
        text_color: u32,
        label: &'a str,
        outlined: bool,
    },
    Seg {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        width: f32,
        color: u32,
        shaded: bool,
    },
    Tri {
        pts: [(f32, f32); 3],
        color: u32,
        opacity: f32,
    },
    Poly {
        pts: [(f32, f32); 3],
        color: u32,
    },
}

fn project(scene: &ExportScene, p: [f32; 3]) -> (f32, f32, f32, f32) {
    let v = [dot(scene.rot[0], p), dot(scene.rot[1], p), dot(scene.rot[2], p)];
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

fn rgb_f(c: u32) -> (f32, f32, f32) {
    (
        ((c >> 16) & 255) as f32 / 255.0,
        ((c >> 8) & 255) as f32 / 255.0,
        (c & 255) as f32 / 255.0,
    )
}

fn scale_rgb(c: u32, f: f32) -> u32 {
    let r = (((c >> 16) & 255) as f32 * f).round().clamp(0.0, 255.0) as u32;
    let g = (((c >> 8) & 255) as f32 * f).round().clamp(0.0, 255.0) as u32;
    let b = ((c & 255) as f32 * f).round().clamp(0.0, 255.0) as u32;
    (r << 16) | (g << 8) | b
}

fn blend_rgb(a: u32, b: u32, t: f32) -> u32 {
    let t = t.clamp(0.0, 1.0);
    let (ar, ag, ab) = rgb_f(a);
    let (br, bg, bb) = rgb_f(b);
    let r = ((ar + (br - ar) * t) * 255.0).round().clamp(0.0, 255.0) as u32;
    let g = ((ag + (bg - ag) * t) * 255.0).round().clamp(0.0, 255.0) as u32;
    let bl = ((ab + (bb - ab) * t) * 255.0).round().clamp(0.0, 255.0) as u32;
    (r << 16) | (g << 8) | bl
}

fn shade_tri_color(base: u32, n_view: [f32; 3]) -> u32 {
    let mut n = n_view;
    let nl = len(n);
    if nl > 1e-6 {
        n = [n[0] / nl, n[1] / nl, n[2] / nl];
    } else {
        n = [0.0, 0.0, 1.0];
    }
    if n[2] < 0.0 {
        n = [-n[0], -n[1], -n[2]];
    }
    let l1 = [-0.3713907f32, 0.4332891, 0.8211252];
    let h1 = [-0.1946814f32, 0.2271283, 0.9542039];
    let diff = 0.72 * dot(n, l1).max(0.0) + 0.28 * n[2];
    let spec = 0.28 * dot(n, h1).max(0.0).powf(24.0);
    let (r, g, b) = rgb_f(base);
    let lit = 0.28 + 0.72 * diff;
    let ro = ((r * lit + spec).clamp(0.0, 1.0) * 255.0).round() as u32;
    let go = ((g * lit + spec).clamp(0.0, 1.0) * 255.0).round() as u32;
    let bo = ((b * lit + spec).clamp(0.0, 1.0) * 255.0).round() as u32;
    (ro << 16) | (go << 8) | bo
}

fn collect_primitives<'a>(scene: &'a ExportScene) -> Vec<(f32, DrawPrim<'a>)> {
    let mut list: Vec<(f32, DrawPrim<'a>)> = Vec::with_capacity(
        scene.atoms.len() + scene.bonds.len() * 2 + scene.arrows.len() * 2 + 16,
    );

    // 1. Atoms
    for a in &scene.atoms {
        let (sx, sy, vz, k_eff) = project(scene, a.pos);
        let r_px = (a.radius * k_eff).max(1.0);
        list.push((
            vz,
            DrawPrim::Atom {
                x: sx,
                y: sy,
                r: r_px,
                color: a.color,
                text_color: a.text_color,
                label: &a.label,
                outlined: a.outlined,
            },
        ));
    }

    // 2. Bonds
    for b in &scene.bonds {
        let (ax, ay, az, ka) = project(scene, b.a);
        let (bx, by, bz, kb) = project(scene, b.b);
        let k_mid = 0.5 * (ka + kb);
        let (dx, dy) = (bx - ax, by - ay);
        let l2d = dx.hypot(dy);
        let side_v = [
            dot(scene.rot[0], b.side),
            dot(scene.rot[1], b.side),
            dot(scene.rot[2], b.side),
        ];
        let (mut nx, mut ny) = if l2d > 1e-3 {
            (-dy / l2d, dx / l2d)
        } else {
            let sl = side_v[0].hypot(side_v[1]);
            if sl > 1e-3 {
                (side_v[0] / sl, -side_v[1] / sl)
            } else {
                (1.0, 0.0)
            }
        };
        if nx * side_v[0] - ny * side_v[1] < 0.0 {
            (nx, ny) = (-nx, -ny);
        }

        let mut push_seg = |off: f32, width_ang: f32, t0: f32, t1: f32, col: u32| {
            let x0 = ax + dx * t0 + nx * off * k_mid;
            let y0 = ay + dy * t0 + ny * off * k_mid;
            let x1 = ax + dx * t1 + nx * off * k_mid;
            let y1 = ay + dy * t1 + ny * off * k_mid;
            let z = az + (bz - az) * (0.5 * (t0 + t1)) - 0.02;
            list.push((
                z,
                DrawPrim::Seg {
                    x0,
                    y0,
                    x1,
                    y1,
                    width: (width_ang * k_mid).max(1.2),
                    color: col,
                    shaded: true,
                },
            ));
        };

        let mut push_half = |off: f32, width_ang: f32| {
            push_seg(off, width_ang, 0.0, 0.5, b.color_a);
            push_seg(off, width_ang, 0.5, 1.0, b.color_b);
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
                    let col = if 0.5 * (t0 + t1) <= 0.5 { b.color_a } else { b.color_b };
                    push_seg(0.0, 0.11, t0, t1, col);
                }
            }
            ExportBondKind::Aromatic => {
                push_half(0.0, 0.13);
                push_seg(0.2, 0.06, 0.125, 0.275, b.color_a);
                push_seg(0.2, 0.06, 0.40, 0.50, b.color_a);
                push_seg(0.2, 0.06, 0.50, 0.60, b.color_b);
                push_seg(0.2, 0.06, 0.725, 0.875, b.color_b);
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

    // 3. Vibration arrows
    for arr in &scene.arrows {
        let (x0, y0, z0, k0) = project(scene, arr.start);
        let (x1, y1, z1, _) = project(scene, arr.tip);
        let (vx, vy) = (x1 - x0, y1 - y0);
        let l2 = vx.hypot(vy);
        if l2 < 1.0 {
            continue;
        }
        let (ux, uy) = (vx / l2, vy / l2);
        let (px, py) = (-uy, ux);
        let head_l = (0.24 * k0).min(l2 * 0.45).max(4.0);
        let head_w = head_l * 0.42;
        let nx = x1 - ux * head_l;
        let ny = y1 - uy * head_l;
        let z_mid = 0.5 * (z0 + z1) + 0.05;
        list.push((
            z_mid,
            DrawPrim::Seg {
                x0,
                y0,
                x1: nx,
                y1: ny,
                width: (0.075 * k0).max(2.0),
                color: arr.color,
                shaded: false,
            },
        ));
        list.push((
            z1 + 0.05,
            DrawPrim::Poly {
                pts: [(x1, y1), (nx + px * head_w, ny + py * head_w), (nx - px * head_w, ny - py * head_w)],
                color: arr.color,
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
            list.push((
                0.5 * (z0 + z1),
                DrawPrim::Seg {
                    x0,
                    y0,
                    x1,
                    y1,
                    width: 1.5,
                    color: 0x64748b,
                    shaded: false,
                },
            ));
        }
    }

    // 5. Volumetric surfaces
    for s in &scene.surfaces {
        if s.pos.is_empty() || s.tri.is_empty() {
            continue;
        }
        let proj: Vec<_> = s.pos.iter().map(|&p| project(scene, p)).collect();
        let per_vert = s.colors.len() == s.pos.len();
        let ucol = s.colors.first().copied().unwrap_or(0x2563eb);
        for &[i0, i1, i2] in &s.tri {
            let (ia, ib, ic) = (i0 as usize, i1 as usize, i2 as usize);
            if ia >= proj.len() || ib >= proj.len() || ic >= proj.len() {
                continue;
            }
            let (p0, p1, p2) = (proj[ia], proj[ib], proj[ic]);
            let z = (p0.2 + p1.2 + p2.2) / 3.0;
            let c_base = if per_vert {
                blend_rgb(blend_rgb(s.colors[ia], s.colors[ib], 0.5), s.colors[ic], 1.0 / 3.0)
            } else {
                ucol
            };
            if s.wireframe {
                for &(u, v) in &[(p0, p1), (p1, p2), (p2, p0)] {
                    list.push((
                        0.5 * (u.2 + v.2),
                        DrawPrim::Seg {
                            x0: u.0,
                            y0: u.1,
                            x1: v.0,
                            y1: v.1,
                            width: 0.7,
                            color: c_base,
                            shaded: false,
                        },
                    ));
                }
            } else {
                let n0 = s.nrm.get(ia).copied().unwrap_or([0.0, 0.0, 1.0]);
                let n1 = s.nrm.get(ib).copied().unwrap_or([0.0, 0.0, 1.0]);
                let n2 = s.nrm.get(ic).copied().unwrap_or([0.0, 0.0, 1.0]);
                let n_avg = [n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]];
                let n_view = [
                    dot(scene.rot[0], n_avg),
                    dot(scene.rot[1], n_avg),
                    dot(scene.rot[2], n_avg),
                ];
                let col = shade_tri_color(c_base, n_view);
                list.push((
                    z,
                    DrawPrim::Tri {
                        pts: [(p0.0, p0.1), (p1.0, p1.1), (p2.0, p2.1)],
                        color: col,
                        opacity: s.opacity.clamp(0.05, 1.0),
                    },
                ));
            }
        }
    }

    // Painter's algorithm: back-to-front by view-space Z (smaller Z is further from viewer)
    list.sort_by(|a, b| a.0.total_cmp(&b.0));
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
            DrawPrim::Seg { x0, y0, x1, y1, width, color, shaded } => {
                let _ = writeln!(
                    out,
                    "  <line x1=\"{x0:.2}\" y1=\"{y0:.2}\" x2=\"{x1:.2}\" y2=\"{y1:.2}\" stroke=\"#{color:06x}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\"/>"
                );
                if shaded && width >= 3.0 {
                    let hi = blend_rgb(color, 0xffffff, 0.35);
                    let _ = writeln!(
                        out,
                        "  <line x1=\"{x0:.2}\" y1=\"{y0:.2}\" x2=\"{x1:.2}\" y2=\"{y1:.2}\" stroke=\"#{hi:06x}\" stroke-width=\"{:.2}\" stroke-linecap=\"round\" stroke-opacity=\"0.55\"/>",
                        width * 0.36
                    );
                }
            }
            DrawPrim::Tri { pts, color, opacity } => {
                let _ = writeln!(
                    out,
                    "  <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"#{color:06x}\" fill-opacity=\"{opacity:.3}\" stroke=\"#{color:06x}\" stroke-width=\"0.35\" stroke-opacity=\"{opacity:.3}\"/>",
                    pts[0].0, pts[0].1, pts[1].0, pts[1].1, pts[2].0, pts[2].1
                );
            }
            DrawPrim::Poly { pts, color } => {
                let _ = writeln!(
                    out,
                    "  <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"#{color:06x}\"/>",
                    pts[0].0, pts[0].1, pts[1].0, pts[1].1, pts[2].0, pts[2].1
                );
            }
            DrawPrim::Atom { x, y, r, color, text_color, label, outlined } => {
                let gid = grad_ids[&color];
                if outlined {
                    let rim = scale_rgb(color, 0.45);
                    let _ = writeln!(
                        out,
                        "  <circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{r:.2}\" fill=\"url(#a{gid})\" stroke=\"#{rim:06x}\" stroke-width=\"1.1\"/>"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  <circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{r:.2}\" fill=\"url(#a{gid})\"/>"
                    );
                }
                if !label.is_empty() && r >= 4.0 {
                    let fs = (r * 0.92).clamp(6.0, 48.0);
                    let esc = xml_escape(label);
                    let _ = writeln!(
                        out,
                        "  <text x=\"{x:.2}\" y=\"{y:.2}\" fill=\"#{text_color:06x}\" font-family=\"sans-serif\" font-weight=\"bold\" font-size=\"{fs:.1}\" text-anchor=\"middle\" dominant-baseline=\"central\">{esc}</text>"
                    );
                }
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

    let bg_approx = match scene.background {
        ExportBg::Solid(c) => c,
        ExportBg::VerticalGradient { top, bottom } => blend_rgb(top, bottom, 0.5),
        ExportBg::RadialVignette { center, .. } => center,
        ExportBg::Transparent => 0xffffff,
    };

    for (_, p) in &prims {
        match *p {
            DrawPrim::Seg { x0, y0, x1, y1, width, color, shaded } => {
                let (r, g, b) = rgb_f(color);
                let _ = writeln!(
                    out,
                    "{x1:.2} {:.2} {x0:.2} {:.2} {width:.2} {r:.4} {g:.4} {b:.4} seg",
                    hf - y1,
                    hf - y0
                );
                if shaded && width >= 3.0 {
                    let (hr, hg, hb) = rgb_f(blend_rgb(color, 0xffffff, 0.35));
                    let _ = writeln!(
                        out,
                        "{x1:.2} {:.2} {x0:.2} {:.2} {:.2} {hr:.4} {hg:.4} {hb:.4} seg",
                        hf - y1,
                        hf - y0,
                        width * 0.34
                    );
                }
            }
            DrawPrim::Tri { pts, color, opacity } => {
                let col = if opacity < 0.995 {
                    blend_rgb(bg_approx, color, opacity)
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
            DrawPrim::Atom { x, y, r, color, text_color, label, outlined } => {
                let (cr, cg, cb) = rgb_f(color);
                let rim_flag = if outlined { 1 } else { 0 };
                let _ = writeln!(
                    out,
                    "{cr:.4} {cg:.4} {cb:.4} {x:.2} {:.2} {r:.2} {rim_flag} ball",
                    hf - y
                );
                if !label.is_empty() && r >= 4.0 {
                    let fs = (r * 0.92).clamp(6.0, 48.0);
                    let (tr, tg, tb) = rgb_f(text_color);
                    let esc = ps_escape(label);
                    let _ = writeln!(
                        out,
                        "/Helvetica-Bold findfont {fs:.1} scalefont setfont {tr:.4} {tg:.4} {tb:.4} setrgbcolor ({esc}) dup stringwidth pop 2 div {x:.2} exch sub {:.2} moveto show",
                        hf - y - fs * 0.34
                    );
                }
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
