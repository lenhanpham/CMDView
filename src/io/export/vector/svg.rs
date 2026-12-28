//! Pure-vector SVG 1.1 emitter for 3D molecular and volumetric surface visualizations.

use super::shading::{
    blend_rgb, compute_cylinder_shading, compute_sphere_shading, fit_triangle_gradient,
};
use super::{collect_primitives, cylinder_cubic_path, DrawPrim, ExportBg, ExportScene};
use std::collections::HashMap;
use std::fmt::Write as _;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct AtomGradKey {
    color: u32,
    metallic_q: u8,
    roughness_q: u8,
    cel_bands: u8,
    rot_q: i16,
}

#[inline]
fn ellipse_rot_bucket(proj: &super::SphereProj) -> i16 {
    if (proj.rx - proj.ry).abs() < 0.05 {
        0
    } else {
        ((proj.rot_deg.rem_euclid(360.0) / 2.0).round() as i16).rem_euclid(180)
    }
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

fn expand_tri(pts: [(f32, f32); 3], eps: f32) -> [(f32, f32); 3] {
    let cx = (pts[0].0 + pts[1].0 + pts[2].0) / 3.0;
    let cy = (pts[0].1 + pts[1].1 + pts[2].1) / 3.0;
    pts.map(|(x, y)| {
        let dx = x - cx;
        let dy = y - cy;
        let d = dx.hypot(dy);
        if d > 1e-3 {
            (x + dx * (eps / d), y + dy * (eps / d))
        } else {
            (x, y)
        }
    })
}

/// Format the current visualization as a standalone pure-vector SVG 1.1 document.
pub(super) fn format_svg(scene: &ExportScene) -> String {
    let w = scene.width.max(1);
    let h = scene.height.max(1);
    let prims = collect_primitives(scene);

    // Pre-pass: allocate deduplicated atom gradients and per-cylinder / per-triangle gradients
    let mut atom_grad_ids: HashMap<AtomGradKey, usize> = HashMap::new();
    let mut atom_grads: Vec<AtomGradKey> = Vec::new();
    let mut cyl_paths: Vec<Option<(usize, super::CylPath, super::shading::CylShading)>> =
        Vec::new();
    let mut tri_grads: Vec<Option<(usize, super::shading::TriGradient)>> = Vec::new();
    let mut next_cyl_id = 0usize;
    let mut next_tri_id = 0usize;

    for (_, p) in &prims {
        match *p {
            DrawPrim::Atom {
                proj,
                color,
                metallic,
                roughness,
                cel_bands,
                unlit,
                ..
            } => {
                if !unlit {
                    let key = AtomGradKey {
                        color,
                        metallic_q: (metallic.clamp(0.0, 1.0) * 20.0).round() as u8,
                        roughness_q: (roughness.clamp(0.0, 1.0) * 20.0).round() as u8,
                        cel_bands,
                        rot_q: ellipse_rot_bucket(&proj),
                    };
                    atom_grad_ids.entry(key).or_insert_with(|| {
                        let id = atom_grads.len();
                        atom_grads.push(key);
                        id
                    });
                }
            }
            DrawPrim::Cyl {
                geom,
                color,
                metallic,
                roughness,
                cel_bands,
                unlit,
            } => {
                if let Some(cp) = cylinder_cubic_path(&geom, None) {
                    let sh = compute_cylinder_shading(
                        color,
                        (geom.x1 - geom.x0, geom.y1 - geom.y0),
                        geom.slant,
                        scene.key_light,
                        metallic,
                        roughness,
                        cel_bands,
                        unlit,
                    );
                    let id = next_cyl_id;
                    if !sh.unlit {
                        next_cyl_id += 1;
                    }
                    cyl_paths.push(Some((id, cp, sh)));
                } else {
                    cyl_paths.push(None);
                }
            }
            DrawPrim::Tri { pts, cols, .. } => {
                if let Some(tg) = fit_triangle_gradient(pts, cols) {
                    let id = next_tri_id;
                    next_tri_id += 1;
                    tri_grads.push(Some((id, tg)));
                } else {
                    tri_grads.push(None);
                }
            }
            _ => {}
        }
    }

    let mut out = String::with_capacity(24 * 1024);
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

    for (id, key) in atom_grads.iter().enumerate() {
        let sh = compute_sphere_shading(
            key.color,
            scene.key_light,
            key.metallic_q as f32 / 20.0,
            key.roughness_q as f32 / 20.0,
            key.cel_bands,
            false,
        );
        let sx = sh.focal.0;
        let sy = -sh.focal.1;
        let (lx, ly) = if key.rot_q == 0 {
            (sx, sy)
        } else {
            let rad = (key.rot_q as f32 * 2.0).to_radians();
            let (sr, cr) = rad.sin_cos();
            (sx * cr + sy * sr, -sx * sr + sy * cr)
        };
        let fx_pct = (50.0 + lx * 50.0).clamp(15.0, 85.0);
        let fy_pct = (50.0 + ly * 50.0).clamp(15.0, 85.0);
        let _ = writeln!(
            out,
            "    <radialGradient id=\"a{id}\" cx=\"50%\" cy=\"50%\" r=\"50%\" fx=\"{fx_pct:.1}%\" fy=\"{fy_pct:.1}%\">"
        );
        for (t, col) in sh.stops {
            let _ = writeln!(
                out,
                "      <stop offset=\"{:.0}%\" stop-color=\"#{col:06x}\"/>",
                t * 100.0
            );
        }
        out.push_str("    </radialGradient>\n");
    }

    for entry in cyl_paths.iter().flatten() {
        let (id, cp, sh) = entry;
        if sh.unlit {
            continue;
        }
        let _ = writeln!(
            out,
            "    <linearGradient id=\"b{id}\" gradientUnits=\"userSpaceOnUse\" x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\">",
            cp.grad_a.0, cp.grad_a.1, cp.grad_b.0, cp.grad_b.1
        );
        for (t, col) in sh.stops {
            let _ = writeln!(
                out,
                "      <stop offset=\"{:.0}%\" stop-color=\"#{col:06x}\"/>",
                t * 100.0
            );
        }
        out.push_str("    </linearGradient>\n");
    }

    for entry in tri_grads.iter().flatten() {
        let (id, tg) = entry;
        let _ = writeln!(
            out,
            "    <linearGradient id=\"t{id}\" gradientUnits=\"userSpaceOnUse\" x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\">",
            tg.x1, tg.y1, tg.x2, tg.y2
        );
        let _ = writeln!(out, "      <stop offset=\"0%\" stop-color=\"#{:06x}\"/>", tg.c0);
        if let Some((tb, cb)) = tg.mid {
            let _ = writeln!(
                out,
                "      <stop offset=\"{:.1}%\" stop-color=\"#{cb:06x}\"/>",
                tb * 100.0
            );
        }
        let _ = writeln!(out, "      <stop offset=\"100%\" stop-color=\"#{:06x}\"/>", tg.c1);
        out.push_str("    </linearGradient>\n");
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

    let mut cyl_cursor = 0usize;
    let mut tri_cursor = 0usize;
    let mut open_group: Option<(usize, u32)> = None;

    let close_group = |out: &mut String, grp: &mut Option<(usize, u32)>| {
        if grp.take().is_some() {
            out.push_str("  </g>\n");
        }
    };

    for (_, p) in &prims {
        if !matches!(
            *p,
            DrawPrim::Tri {
                front_layer: true,
                opacity,
                ..
            } if opacity < 0.995
        ) {
            close_group(&mut out, &mut open_group);
        }

        match *p {
            DrawPrim::Seg {
                x0,
                y0,
                x1,
                y1,
                width,
                color,
            } => {
                let _ = writeln!(
                    out,
                    "  <line x1=\"{x0:.2}\" y1=\"{y0:.2}\" x2=\"{x1:.2}\" y2=\"{y1:.2}\" stroke=\"#{color:06x}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\"/>"
                );
            }
            DrawPrim::Cyl { geom, color, unlit, .. } => {
                let entry = &cyl_paths[cyl_cursor];
                cyl_cursor += 1;
                if let Some((id, cp, _)) = entry {
                    let mut d = String::with_capacity(180);
                    let _ = write!(
                        d,
                        "M {:.2},{:.2} L {:.2},{:.2}",
                        cp.l0.0, cp.l0.1, cp.l1.0, cp.l1.1
                    );
                    if let Some(ea) = cp.end_arc {
                        let _ = write!(
                            d,
                            " C {:.2},{:.2} {:.2},{:.2} {:.2},{:.2} C {:.2},{:.2} {:.2},{:.2} {:.2},{:.2}",
                            ea[1].0, ea[1].1, ea[2].0, ea[2].1, ea[3].0, ea[3].1,
                            ea[4].0, ea[4].1, ea[5].0, ea[5].1, ea[6].0, ea[6].1
                        );
                    } else {
                        let _ = write!(d, " L {:.2},{:.2}", cp.r1.0, cp.r1.1);
                    }
                    let _ = write!(d, " L {:.2},{:.2}", cp.r0.0, cp.r0.1);
                    let sa = cp.start_arc;
                    let _ = write!(
                        d,
                        " C {:.2},{:.2} {:.2},{:.2} {:.2},{:.2} C {:.2},{:.2} {:.2},{:.2} {:.2},{:.2} Z",
                        sa[1].0, sa[1].1, sa[2].0, sa[2].1, sa[3].0, sa[3].1,
                        sa[4].0, sa[4].1, sa[5].0, sa[5].1, sa[6].0, sa[6].1
                    );
                    if unlit {
                        let _ = writeln!(out, "  <path d=\"{d}\" fill=\"#{color:06x}\"/>");
                    } else {
                        let _ = writeln!(out, "  <path d=\"{d}\" fill=\"url(#b{id})\"/>");
                    }
                } else if geom.cap_end {
                    let _ = writeln!(
                        out,
                        "  <circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{:.2}\" fill=\"#{color:06x}\"/>",
                        geom.x1, geom.y1, geom.r1
                    );
                }
            }
            DrawPrim::Tri {
                pts,
                cols,
                opacity,
                surface_idx,
                front_layer,
            } => {
                let tg_entry = &tri_grads[tri_cursor];
                tri_cursor += 1;
                let fill_str = if let Some((id, _)) = tg_entry {
                    format!("url(#t{id})")
                } else {
                    let avg = blend_rgb(blend_rgb(cols[0], cols[1], 0.5), cols[2], 1.0 / 3.0);
                    format!("#{avg:06x}")
                };

                if front_layer && opacity < 0.995 {
                    let want = (surface_idx, (opacity * 1000.0).round() as u32);
                    if open_group != Some(want) {
                        close_group(&mut out, &mut open_group);
                        let _ = writeln!(out, "  <g opacity=\"{opacity:.3}\">");
                        open_group = Some(want);
                    }
                    let ep = expand_tri(pts, 0.25);
                    let _ = writeln!(
                        out,
                        "    <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{fill_str}\"/>",
                        ep[0].0, ep[0].1, ep[1].0, ep[1].1, ep[2].0, ep[2].1
                    );
                } else if opacity >= 0.995 {
                    let ep = expand_tri(pts, 0.25);
                    let _ = writeln!(
                        out,
                        "  <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{fill_str}\"/>",
                        ep[0].0, ep[0].1, ep[1].0, ep[1].1, ep[2].0, ep[2].1
                    );
                } else {
                    let ep = expand_tri(pts, 0.15);
                    let _ = writeln!(
                        out,
                        "  <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{fill_str}\" fill-opacity=\"{opacity:.3}\"/>",
                        ep[0].0, ep[0].1, ep[1].0, ep[1].1, ep[2].0, ep[2].1
                    );
                }
            }
            DrawPrim::Dot { x, y, r, color } => {
                let _ = writeln!(
                    out,
                    "  <circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{r:.2}\" fill=\"#{color:06x}\"/>"
                );
            }
            DrawPrim::Poly { pts, color } => {
                let _ = writeln!(
                    out,
                    "  <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"#{color:06x}\"/>",
                    pts[0].0, pts[0].1, pts[1].0, pts[1].1, pts[2].0, pts[2].1
                );
            }
            DrawPrim::Atom {
                proj,
                color,
                metallic,
                roughness,
                cel_bands,
                unlit,
                stroke_color,
                stroke_width,
            } => {
                let fill_str = if unlit {
                    format!("#{color:06x}")
                } else {
                    let key = AtomGradKey {
                        color,
                        metallic_q: (metallic.clamp(0.0, 1.0) * 20.0).round() as u8,
                        roughness_q: (roughness.clamp(0.0, 1.0) * 20.0).round() as u8,
                        cel_bands,
                        rot_q: ellipse_rot_bucket(&proj),
                    };
                    format!("url(#a{})", atom_grad_ids[&key])
                };
                let stroke_attr = if let Some(sc) = stroke_color {
                    format!(" stroke=\"#{sc:06x}\" stroke-width=\"{stroke_width:.2}\"")
                } else {
                    String::new()
                };
                if (proj.rx - proj.ry).abs() < 0.05 {
                    let _ = writeln!(
                        out,
                        "  <circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{:.2}\" fill=\"{fill_str}\"{stroke_attr}/>",
                        proj.cx, proj.cy, proj.rx
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  <ellipse cx=\"0\" cy=\"0\" rx=\"{:.2}\" ry=\"{:.2}\" transform=\"translate({:.2} {:.2}) rotate({:.2})\" fill=\"{fill_str}\"{stroke_attr}/>",
                        proj.rx, proj.ry, proj.cx, proj.cy, proj.rot_deg
                    );
                }
            }
            DrawPrim::Label {
                x,
                y,
                font_size,
                color,
                text,
            } => {
                let esc = xml_escape(text);
                let _ = writeln!(
                    out,
                    "  <text x=\"{x:.2}\" y=\"{y:.2}\" fill=\"#{color:06x}\" font-family=\"sans-serif\" font-weight=\"bold\" font-size=\"{font_size:.1}\" text-anchor=\"middle\" dominant-baseline=\"central\">{esc}</text>"
                );
            }
        }
    }

    close_group(&mut out, &mut open_group);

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::export::vector::{
        ExportAtom, ExportBg, ExportBond, ExportBondKind, ExportSurface,
    };

    fn test_scene() -> ExportScene {
        ExportScene {
            width: 640,
            height: 480,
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

    fn atom(pos: [f32; 3], r: f32, col: u32, outlined: bool) -> ExportAtom {
        ExportAtom {
            pos,
            radius: r,
            color: col,
            text_color: 0x000000,
            label: String::new(),
            metallic: 0.0,
            roughness: 0.25,
            outlined,
            picked: false,
            cel_bands: 0,
            unlit: false,
        }
    }

    #[test]
    fn svg_atoms_have_no_forced_border_and_use_multistop_radial_gradient() {
        let mut s = test_scene();
        s.atoms.push(atom([0.0, 0.0, 0.0], 0.4, 0xffffff, false));
        let svg = format_svg(&s);
        assert!(svg.contains("<radialGradient"));
        assert!(svg.matches("<stop ").count() >= 7, "expected 7-stop radial gradient");
        let circle_line = svg.lines().find(|l| l.contains("<circle")).expect("circle present");
        assert!(
            !circle_line.contains("stroke="),
            "unoutlined atom must not emit forced stroke border: {circle_line}"
        );

        s.atoms[0].outlined = true;
        let svg_out = format_svg(&s);
        let circle_out = svg_out.lines().find(|l| l.contains("<circle")).expect("circle present");
        assert!(circle_out.contains("stroke="), "outlined atom must emit stroke");
    }

    #[test]
    fn svg_bonds_emit_closed_cubic_paths_with_perpendicular_linear_gradients() {
        let mut s = test_scene();
        s.atoms.push(atom([0.0, 0.0, 0.0], 0.4, 0x248f8f, false));
        s.atoms.push(atom([1.6, 0.0, 0.8], 0.3, 0xff0d0d, false));
        s.bonds.push(ExportBond {
            a: [0.0, 0.0, 0.0],
            b: [1.6, 0.0, 0.8],
            side: [0.0, 1.0, 0.0],
            radius_a: 0.4,
            radius_b: 0.3,
            color_a: 0x248f8f,
            color_b: 0xff0d0d,
            kind: ExportBondKind::Solid(1),
            metallic: 0.0,
            roughness: 0.25,
            cel_bands: 0,
            unlit: false,
        });
        let svg = format_svg(&s);
        assert!(svg.contains("<linearGradient"), "bonds must define perpendicular linear gradients");
        let path_line = svg
            .lines()
            .find(|l| l.contains("<path d=\"M ") && l.contains(" C ") && l.contains(" Z\""))
            .expect("bond must emit closed cubic Bezier path");
        assert!(path_line.contains("fill=\"url(#b"));
        assert!(!svg.contains("<line "), "bonds must not use flat <line> strokes");
    }

    #[test]
    fn svg_front_layer_surface_uses_group_opacity_gouraud_gradients_and_no_stroke_grid() {
        let mut s = test_scene();
        s.surfaces.push(ExportSurface {
            pos: vec![[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.2, 0.0]],
            nrm: vec![[0.0, 0.0, 1.0], [0.7, 0.0, 0.7], [-0.6, 0.5, 0.62]],
            tri: vec![[0, 1, 2]],
            colors: vec![0x2563eb],
            opacity: 0.85,
            wireframe: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.28,
            diffuse: 0.72,
            specular: 0.45,
            shininess: 36.0,
            rim_strength: 0.15,
            cel_bands: 0,
        });
        let svg = format_svg(&s);
        assert!(svg.contains("<g opacity=\"0.850\">"), "FrontLayer surface must group opacity");
        assert!(svg.contains("</g>"), "opacity group must close cleanly");
        assert!(svg.contains("<linearGradient id=\"t"), "curved triangle must use Gouraud gradient");
        let poly = svg.lines().find(|l| l.contains("<polygon")).expect("polygon present");
        assert!(
            !poly.contains("stroke-width="),
            "translucent surface must not have stroke grid: {poly}"
        );
        assert!(
            !poly.contains("fill-opacity="),
            "FrontLayer triangle inside <g opacity> must not double-alpha"
        );
    }

    #[test]
    fn svg_esp_mapped_surface_and_perspective_ellipse_emit_clean_finite_xml() {
        let mut s = test_scene();
        s.perspective = Some(10.0);
        s.atoms.push(atom([2.5, 0.5, 0.0], 0.6, 0x909090, false));
        s.surfaces.push(ExportSurface {
            pos: vec![[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.5, 1.0, 0.0]],
            nrm: vec![[0.0, 0.0, 1.0]; 3],
            tri: vec![[0, 1, 2]],
            colors: vec![0xff0000, 0x00ff00, 0x0000ff],
            opacity: 1.0,
            wireframe: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.30,
            diffuse: 0.70,
            specular: 0.20,
            shininess: 24.0,
            rim_strength: 0.0,
            cel_bands: 0,
        });
        let svg = format_svg(&s);
        assert!(svg.contains("<ellipse "), "off-axis perspective sphere must emit <ellipse>");
        assert!(svg.contains("<linearGradient id=\"t"), "ESP-mapped triangle must emit Gouraud gradient");
        assert!(!svg.contains("NaN") && !svg.contains("inf"));
    }

    #[test]
    fn svg_perspective_ellipse_unrotates_radial_gradient_focal() {
        let mut s = test_scene();
        s.perspective = Some(10.0);
        s.atoms.push(atom([-3.0, 0.0, 0.0], 0.6, 0x909090, false));
        s.atoms.push(atom([3.0, 0.0, 0.0], 0.6, 0x909090, false));
        let svg = format_svg(&s);
        let grads: Vec<&str> = svg
            .lines()
            .filter(|l| l.contains("<radialGradient id=\"a"))
            .collect();
        assert_eq!(
            grads.len(),
            2,
            "opposite perspective ellipses must use distinct un-rotated radial gradients: {grads:?}"
        );
        assert_ne!(
            grads[0].split("fx=").nth(1),
            grads[1].split("fx=").nth(1),
            "left and right perspective ellipses must counter-rotate focal point"
        );
    }
}
