//! Pure-vector SVG 1.1 emitter for 3D molecular and volumetric surface visualizations.

use super::shading::{
    blend_rgb, compute_cylinder_shading, compute_sphere_shading, fit_triangle_gradient, pack_rgb,
};
use super::{
    collect_primitives, cylinder_cubic_path, DrawPrim, ExportBg, ExportScene, SurfaceTri,
};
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

/// Format the current visualization as a standalone pure-vector SVG 1.1 document.
pub(super) fn format_svg(scene: &ExportScene) -> String {
    let w = scene.width.max(1);
    let h = scene.height.max(1);
    let prims = collect_primitives(scene);

    // Pre-pass: allocate deduplicated atom gradients, cylinder/triangle gradients, and Fresnel luminance masks
    let mut atom_grad_ids: HashMap<AtomGradKey, usize> = HashMap::new();
    let mut atom_grads: Vec<AtomGradKey> = Vec::new();
    let mut cyl_paths: Vec<Option<(usize, super::CylPath, super::shading::CylShading)>> =
        Vec::new();
    let mut tri_grads: Vec<Option<(usize, super::shading::TriGradient)>> = Vec::new();
    let mut mask_grads: Vec<(usize, super::shading::TriGradient)> = Vec::new();
    let mut mask_defs: Vec<(usize, Vec<(SurfaceTri, String)>)> = Vec::new();
    let mut group_modes: Vec<Result<usize, f32>> = Vec::new();
    let mut next_cyl_id = 0usize;
    let mut next_tri_id = 0usize;
    let mut next_mgrad_id = 0usize;
    let mut next_mask_id = 0usize;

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
            DrawPrim::Tri { tri, .. } => {
                if let Some(tg) = fit_triangle_gradient(tri.pts, tri.cols) {
                    let id = next_tri_id;
                    next_tri_id += 1;
                    tri_grads.push(Some((id, tg)));
                } else {
                    tri_grads.push(None);
                }
            }
            DrawPrim::FrontSurface(ref grp) => {
                let mut min_a = 1.0f32;
                let mut max_a = 0.0f32;
                let mut sum_a = 0.0f32;
                let mut cnt_a = 0usize;
                for t in &grp.tris {
                    for &a in &t.alphas {
                        min_a = min_a.min(a);
                        max_a = max_a.max(a);
                        sum_a += a;
                        cnt_a += 1;
                    }
                    if let Some(tg) = fit_triangle_gradient(t.pts, t.cols) {
                        let id = next_tri_id;
                        next_tri_id += 1;
                        tri_grads.push(Some((id, tg)));
                    } else {
                        tri_grads.push(None);
                    }
                }
                if grp.has_fresnel_alpha && (max_a - min_a) > 0.015 {
                    let mask_id = next_mask_id;
                    next_mask_id += 1;
                    let mut mtris = Vec::with_capacity(grp.tris.len());
                    for &t in &grp.tris {
                        let ta_min = t.alphas[0].min(t.alphas[1]).min(t.alphas[2]);
                        let ta_max = t.alphas[0].max(t.alphas[1]).max(t.alphas[2]);
                        let mfill = if (ta_max - ta_min) > 0.015 {
                            let gcols = t.alphas.map(|a| pack_rgb(a, a, a));
                            if let Some(mg) = fit_triangle_gradient(t.pts, gcols) {
                                let mid = next_mgrad_id;
                                next_mgrad_id += 1;
                                mask_grads.push((mid, mg));
                                format!("url(#m{mid})")
                            } else {
                                let avg = (t.alphas[0] + t.alphas[1] + t.alphas[2]) / 3.0;
                                format!("#{:06x}", pack_rgb(avg, avg, avg))
                            }
                        } else {
                            let avg = (t.alphas[0] + t.alphas[1] + t.alphas[2]) / 3.0;
                            format!("#{:06x}", pack_rgb(avg, avg, avg))
                        };
                        mtris.push((t, mfill));
                    }
                    mask_defs.push((mask_id, mtris));
                    group_modes.push(Ok(mask_id));
                } else {
                    let mean_a = if cnt_a > 0 {
                        sum_a / cnt_a as f32
                    } else {
                        grp.base_opacity
                    };
                    let eff_op = if (mean_a - grp.base_opacity).abs() <= 0.005 {
                        grp.base_opacity
                    } else {
                        mean_a
                    };
                    group_modes.push(Err(eff_op));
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

    for &(id, ref mg) in &mask_grads {
        let _ = writeln!(
            out,
            "    <linearGradient id=\"m{id}\" gradientUnits=\"userSpaceOnUse\" x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\">",
            mg.x1, mg.y1, mg.x2, mg.y2
        );
        let _ = writeln!(out, "      <stop offset=\"0%\" stop-color=\"#{:06x}\"/>", mg.c0);
        if let Some((tb, cb)) = mg.mid {
            let _ = writeln!(
                out,
                "      <stop offset=\"{:.1}%\" stop-color=\"#{cb:06x}\"/>",
                tb * 100.0
            );
        }
        let _ = writeln!(out, "      <stop offset=\"100%\" stop-color=\"#{:06x}\"/>", mg.c1);
        out.push_str("    </linearGradient>\n");
    }

    for &(mask_id, ref mtris) in &mask_defs {
        let _ = writeln!(
            out,
            "    <mask id=\"sm{mask_id}\" maskUnits=\"userSpaceOnUse\" x=\"0\" y=\"0\" width=\"{w}\" height=\"{h}\" style=\"color-interpolation:sRGB\">"
        );
        for (t, mfill) in mtris {
            let _ = writeln!(
                out,
                "      <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{mfill}\" stroke=\"{mfill}\" stroke-width=\"0.40\" stroke-linejoin=\"round\"/>",
                t.pts[0].0, t.pts[0].1, t.pts[1].0, t.pts[1].1, t.pts[2].0, t.pts[2].1
            );
        }
        out.push_str("    </mask>\n");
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
    let mut group_cursor = 0usize;

    for (_, p) in &prims {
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
            DrawPrim::FrontSurface(ref grp) => {
                let mode = group_modes[group_cursor];
                group_cursor += 1;
                match mode {
                    Ok(mask_id) => {
                        let _ = writeln!(out, "  <g mask=\"url(#sm{mask_id})\">");
                    }
                    Err(op) => {
                        let _ = writeln!(out, "  <g opacity=\"{op:.3}\">");
                    }
                }
                for t in &grp.tris {
                    let tg_entry = &tri_grads[tri_cursor];
                    tri_cursor += 1;
                    let fill_str = if let Some((id, _)) = tg_entry {
                        format!("url(#t{id})")
                    } else {
                        let avg =
                            blend_rgb(blend_rgb(t.cols[0], t.cols[1], 0.5), t.cols[2], 1.0 / 3.0);
                        format!("#{avg:06x}")
                    };
                    let _ = writeln!(
                        out,
                        "    <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{fill_str}\" stroke=\"{fill_str}\" stroke-width=\"0.40\" stroke-linejoin=\"round\"/>",
                        t.pts[0].0, t.pts[0].1, t.pts[1].0, t.pts[1].1, t.pts[2].0, t.pts[2].1
                    );
                }
                out.push_str("  </g>\n");
            }
            DrawPrim::Tri { tri, opaque } => {
                let tg_entry = &tri_grads[tri_cursor];
                tri_cursor += 1;
                let fill_str = if let Some((id, _)) = tg_entry {
                    format!("url(#t{id})")
                } else {
                    let avg = blend_rgb(
                        blend_rgb(tri.cols[0], tri.cols[1], 0.5),
                        tri.cols[2],
                        1.0 / 3.0,
                    );
                    format!("#{avg:06x}")
                };
                if opaque {
                    let _ = writeln!(
                        out,
                        "  <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{fill_str}\" stroke=\"{fill_str}\" stroke-width=\"0.40\" stroke-linejoin=\"round\"/>",
                        tri.pts[0].0, tri.pts[0].1, tri.pts[1].0, tri.pts[1].1, tri.pts[2].0, tri.pts[2].1
                    );
                } else {
                    let alpha = (tri.alphas[0] + tri.alphas[1] + tri.alphas[2]) / 3.0;
                    let _ = writeln!(
                        out,
                        "  <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{fill_str}\" fill-opacity=\"{alpha:.3}\"/>",
                        tri.pts[0].0, tri.pts[0].1, tri.pts[1].0, tri.pts[1].1, tri.pts[2].0, tri.pts[2].1
                    );
                }
            }
            DrawPrim::Polyline {
                ref pts,
                width,
                color,
                opacity,
                backdrop: _,
                closed,
            } => {
                if pts.len() >= 2 {
                    let mut d = String::with_capacity(pts.len() * 18);
                    let _ = write!(d, "M {:.2},{:.2}", pts[0].0, pts[0].1);
                    for &(x, y) in &pts[1..] {
                        let _ = write!(d, " L {x:.2},{y:.2}");
                    }
                    if closed {
                        d.push_str(" Z");
                    }
                    let op_attr = if opacity < 0.995 {
                        format!(" stroke-opacity=\"{opacity:.3}\"")
                    } else {
                        String::new()
                    };
                    let _ = writeln!(
                        out,
                        "  <path d=\"{d}\" fill=\"none\" stroke=\"#{color:06x}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"{op_attr}/>"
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
            group_id: 0,
            pos: vec![[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.2, 0.0]],
            nrm: vec![[0.0, 0.0, 1.0], [0.7, 0.0, 0.7], [-0.6, 0.5, 0.62]],
            tri: vec![[0, 1, 2]],
            colors: vec![0x2563eb],
            opacity: 0.85,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.28,
            diffuse: 0.72,
            specular: 0.45,
            shininess: 36.0,
            rim_strength: 0.15,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        });
        let svg = format_svg(&s);
        assert!(svg.contains("<g opacity=\"0.850\">"), "FrontLayer surface must group opacity");
        assert!(svg.contains("</g>"), "opacity group must close cleanly");
        assert!(svg.contains("<linearGradient id=\"t"), "curved triangle must use Gouraud gradient");
        let poly = svg.lines().find(|l| l.contains("<polygon")).expect("polygon present");
        assert!(
            poly.contains("stroke-width=\"0.40\"") && !poly.contains("stroke-opacity="),
            "FrontLayer triangle inside opaque group must seal seams with matching opaque gradient stroke: {poly}"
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
            group_id: 0,
            pos: vec![[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.5, 1.0, 0.0]],
            nrm: vec![[0.0, 0.0, 1.0]; 3],
            tri: vec![[0, 1, 2]],
            colors: vec![0xff0000, 0x00ff00, 0x0000ff],
            opacity: 1.0,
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

    #[test]
    fn svg_two_lobe_satin_and_glass_emit_single_unbroken_group_with_fresnel_mask_and_seam_strokes() {
        let mut s = test_scene();
        s.atoms.push(atom([0.0, 0.0, 0.0], 0.30, 0xff0d0d, false));
        s.atoms.push(atom([-0.76, 0.58, 0.0], 0.16, 0xffffff, false));
        s.atoms.push(atom([0.76, 0.58, 0.0], 0.16, 0xffffff, false));
        for x in [-0.76_f32, 0.76] {
            s.bonds.push(ExportBond {
                a: [0.0, 0.0, 0.0],
                b: [x, 0.58, 0.0],
                side: [0.0, 0.0, 1.0],
                radius_a: 0.30,
                radius_b: 0.16,
                color_a: 0xff0d0d,
                color_b: 0xffffff,
                kind: ExportBondKind::Solid(1),
                metallic: 0.0,
                roughness: 0.25,
                cel_bands: 0,
                unlit: false,
            });
        }

        let mk_lobe = |pos: Vec<[f32; 3]>, nrm: Vec<[f32; 3]>, color: u32, opacity: f32, rim: f32| {
            ExportSurface {
                group_id: 0,
                pos,
                nrm,
                tri: vec![[0, 1, 2]],
                colors: vec![color],
                opacity,
                wireframe: false,
                mesh_overlay: false,
                dots: false,
                flat_shading: false,
                all_layers: false,
                ambient: 0.25,
                diffuse: 0.65,
                specular: 0.50,
                shininess: 36.0,
                rim_strength: rim,
                cel_bands: 0,
                outline: false,
                outline_width: 1.5,
                outline_color: 0x1e293b,
            }
        };

        // 1. Uniform-alpha two-lobe orbital (rim_strength = 0.0, opacity = 0.85)
        s.surfaces = vec![
            mk_lobe(
                vec![[0.0, 0.0, 0.8], [1.2, 0.0, 0.8], [0.0, 1.2, 0.8]],
                vec![[0.0, 0.0, 1.0]; 3],
                0x2563eb,
                0.85,
                0.0,
            ),
            mk_lobe(
                vec![[1.5, -0.6, -0.4], [2.6, -0.6, -0.4], [2.0, 0.7, -0.4]],
                vec![[0.0, 0.0, 1.0]; 3],
                0xdc2626,
                0.85,
                0.0,
            ),
        ];
        let svg_uni = format_svg(&s);
        assert_eq!(
            svg_uni.matches("<g opacity=\"0.850\">").count(),
            1,
            "two-lobe orbital must emit exactly 1 unbroken <g opacity> group"
        );
        // Exact un-expanded vertex (0,0,0.8) -> (320.00, 240.00) and matching stroke-width="0.40"
        assert!(
            svg_uni.contains("points=\"320.00,240.00 440.00,240.00 320.00,120.00\""),
            "polygon vertices must not be distorted by expand_tri: {svg_uni}"
        );
        assert!(svg_uni.contains("stroke-width=\"0.40\" stroke-linejoin=\"round\""));

        // 2. Glass two-lobe orbital (opacity = 0.35, rim_strength = 0.80, center -> grazing normals)
        s.surfaces = vec![
            mk_lobe(
                vec![[-1.0, -0.8, 0.8], [1.0, -0.8, 0.8], [0.0, 1.0, 0.8]],
                vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                0x3b82f6,
                0.35,
                0.80,
            ),
            mk_lobe(
                vec![[1.5, -0.6, -0.4], [2.6, -0.6, -0.4], [2.0, 0.7, -0.4]],
                vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
                0xef4444,
                0.35,
                0.80,
            ),
        ];
        let svg_glass = format_svg(&s);
        assert!(
            svg_glass.contains("<mask id=\"sm0\" maskUnits=\"userSpaceOnUse\" x=\"0\" y=\"0\" width=\"640\" height=\"480\" style=\"color-interpolation:sRGB\">"),
            "Glass must define an sRGB luminance Fresnel mask"
        );
        assert_eq!(
            svg_glass.matches("<g mask=\"url(#sm0)\">").count(),
            1,
            "Glass two-lobe orbital must emit exactly 1 unbroken masked group"
        );
        // Verify grayscale stops in mask span from dark center (~0x59 = 35%) to bright rim (~0xde = 87%)
        assert!(
            svg_glass.contains("#595959") && svg_glass.contains("#dedede"),
            "Fresnel mask must modulate grayscale from ~#595959 (0.35) to ~#dedede (0.87): {svg_glass}"
        );
    }

    #[test]
    fn svg_soft_outline_and_publication_emit_chained_silhouette_paths() {
        let mut s = test_scene();
        s.surfaces.push(ExportSurface {
            group_id: 0,
            pos: vec![
                [-1.0, -1.0, 0.5],
                [1.0, -1.0, 0.5],
                [1.0, 1.0, 0.5],
                [-1.0, 1.0, 0.5],
            ],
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
        });
        let svg = format_svg(&s);
        let outline_line = svg
            .lines()
            .find(|l| l.contains("<path d=\"M ") && l.contains("stroke=\"#27272a\""))
            .expect("SoftOutline must emit chained silhouette <path>");
        assert!(
            outline_line.contains(" Z\"")
                && outline_line.contains("fill=\"none\"")
                && outline_line.contains("stroke-width=\"1.50\"")
                && outline_line.contains("stroke-linecap=\"round\" stroke-linejoin=\"round\""),
            "unexpected outline path attributes: {outline_line}"
        );
    }

    #[test]
    fn svg_tilted_uniform_normal_glass_uses_fresnel_boosted_group_opacity() {
        let mut s = test_scene();
        s.surfaces.push(ExportSurface {
            group_id: 0,
            pos: vec![[-0.8, -0.6, 0.4], [0.8, -0.6, 0.4], [0.0, 0.8, 0.4]],
            // Uniform grazing normal: zero intra-group spread, but Fresnel alpha is ~0.468 (>> 0.35)
            nrm: vec![[0.92, 0.0, 0.3919]; 3],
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
        });
        let svg = format_svg(&s);
        assert!(
            !svg.contains("<g opacity=\"0.350\">") && svg.contains("<g opacity=\"0.46"),
            "uniform-normal tilted Glass patch must emit Fresnel-boosted mean alpha (~0.467), got: {svg}"
        );
    }
}
