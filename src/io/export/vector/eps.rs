//! Pure-vector EPSF 3.0 emitter (PostScript Level 3 `shfill` with automatic Level 2 fallback).

use super::shading::{blend_rgb, compute_cylinder_shading, compute_sphere_shading, rgb_f};
use super::{collect_primitives, cylinder_cubic_path, DrawPrim, ExportBg, ExportScene};
use std::fmt::Write as _;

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

fn write_rgb_arr(out: &mut String, c: u32) {
    let (r, g, b) = rgb_f(c);
    let _ = write!(out, "[{r:.4} {g:.4} {b:.4}] ");
}

/// Format the current visualization as an Encapsulated PostScript (EPSF 3.0) vector file.
pub(super) fn format_eps(scene: &ExportScene) -> String {
    let w = scene.width.max(1);
    let h = scene.height.max(1);
    let hf = h as f32;
    let prims = collect_primitives(scene);

    let mut out = String::with_capacity(24 * 1024);
    let _ = writeln!(out, "%!PS-Adobe-3.0 EPSF-3.0");
    let _ = writeln!(out, "%%BoundingBox: 0 0 {w} {h}");
    let _ = writeln!(out, "%%Creator: CMDView");
    let _ = writeln!(out, "%%Title: Molecular Visualization");
    let _ = writeln!(out, "%%LanguageLevel: 3");
    let _ = writeln!(out, "%%EndComments");
    out.push_str(
        "64 dict begin\n\
         1 setlinecap 1 setlinejoin\n\
         /islevel3 /languagelevel where { pop languagelevel 3 ge } { false } ifelse def\n\
         /seg { setrgbcolor setlinewidth newpath moveto lineto stroke } bind def\n\
         /tri { setrgbcolor newpath moveto lineto lineto closepath fill } bind def\n\
         /dot { setrgbcolor newpath 0 360 arc closepath fill } bind def\n\
         /mkseg {\n\
           /_c1 exch def /_c0 exch def\n\
           << /FunctionType 2 /Domain [0 1] /C0 _c0 /C1 _c1 /N 1 >>\n\
         } bind def\n\
         /mkstitch {\n\
           /_bnds exch def\n\
           /_s6 exch def /_s5 exch def /_s4 exch def /_s3 exch def\n\
           /_s2 exch def /_s1 exch def /_s0 exch def\n\
           <<\n\
             /FunctionType 3 /Domain [0 1]\n\
             /Functions [ _s0 _s1 mkseg _s1 _s2 mkseg _s2 _s3 mkseg _s3 _s4 mkseg _s4 _s5 mkseg _s5 _s6 mkseg ]\n\
             /Bounds _bnds\n\
             /Encode [0 1 0 1 0 1 0 1 0 1 0 1]\n\
           >>\n\
         } bind def\n\
         /l2ringseg {\n\
           /_tb exch def /_ta exch def /_cb exch def /_ca exch def\n\
           6 -1 1 {\n\
             6.0 div /_u exch def\n\
             /_t _ta _tb _ta sub _u mul add def\n\
             _ca 0 get _cb 0 get _ca 0 get sub _u mul add\n\
             _ca 1 get _cb 1 get _ca 1 get sub _u mul add\n\
             _ca 2 get _cb 2 get _ca 2 get sub _u mul add setrgbcolor\n\
             newpath _fx 1 _t sub mul _fy 1 _t sub mul _t 0 360 arc closepath fill\n\
           } for\n\
         } bind def\n\
         /l2stripseg {\n\
           /_tb exch def /_ta exch def /_cb exch def /_ca exch def\n\
           0 1 5 {\n\
             6.0 div /_u exch def\n\
             /_x _ta _tb _ta sub _u mul add _gw mul def\n\
             /_w _tb _ta sub 6.0 div _gw mul 0.5 add def\n\
             _ca 0 get _cb 0 get _ca 0 get sub _u mul add\n\
             _ca 1 get _cb 1 get _ca 1 get sub _u mul add\n\
             _ca 2 get _cb 2 get _ca 2 get sub _u mul add setrgbcolor\n\
             _x -8192 _w 16384 rectfill\n\
           } for\n\
         } bind def\n\
         /atom {\n\
           /_rb exch def /_rg exch def /_rr exch def /_rw exch def\n\
           /_cy exch def /_cx exch def /_ang exch def /_ry exch def /_rx exch def\n\
           /_fy exch def /_fx exch def\n\
           /_c6 exch def /_c5 exch def /_c4 exch def /_c3 exch def\n\
           /_c2 exch def /_c1 exch def /_c0 exch def\n\
           gsave\n\
             _cx _cy translate _ang rotate _rx _ry scale\n\
             newpath 0 0 1 0 360 arc closepath clip\n\
             islevel3 {\n\
               /DeviceRGB setcolorspace\n\
               <<\n\
                 /ShadingType 3 /ColorSpace [/DeviceRGB]\n\
                 /Coords [_fx _fy 0 0 0 1]\n\
                 /Function _c0 _c1 _c2 _c3 _c4 _c5 _c6 [0.14 0.30 0.50 0.72 0.88] mkstitch\n\
                 /Extend [true true]\n\
               >> shfill\n\
             } {\n\
               _c5 _c6 0.88 1.00 l2ringseg\n\
               _c4 _c5 0.72 0.88 l2ringseg\n\
               _c3 _c4 0.50 0.72 l2ringseg\n\
               _c2 _c3 0.30 0.50 l2ringseg\n\
               _c1 _c2 0.14 0.30 l2ringseg\n\
               _c0 _c1 0.00 0.14 l2ringseg\n\
               _c0 0 get _c0 1 get _c0 2 get setrgbcolor\n\
               newpath _fx _fy 0.02 0 360 arc closepath fill\n\
             } ifelse\n\
           grestore\n\
           _rw 0 gt {\n\
             gsave\n\
               _rr _rg _rb setrgbcolor _rw setlinewidth\n\
               _cx _cy translate _ang rotate\n\
               /_m matrix currentmatrix def\n\
               _rx _ry scale newpath 0 0 1 0 360 arc closepath\n\
               _m setmatrix stroke\n\
             grestore\n\
           } if\n\
         } bind def\n\
         /cyl {\n\
           /_gy1 exch def /_gx1 exch def /_gy0 exch def /_gx0 exch def\n\
           /_c6 exch def /_c5 exch def /_c4 exch def /_c3 exch def\n\
           /_c2 exch def /_c1 exch def /_c0 exch def\n\
           gsave\n\
             clip\n\
             islevel3 {\n\
               /DeviceRGB setcolorspace\n\
               <<\n\
                 /ShadingType 2 /ColorSpace [/DeviceRGB]\n\
                 /Coords [_gx0 _gy0 _gx1 _gy1]\n\
                 /Function _c0 _c1 _c2 _c3 _c4 _c5 _c6 [0.14 0.30 0.50 0.70 0.86] mkstitch\n\
                 /Extend [true true]\n\
               >> shfill\n\
             } {\n\
               _gx0 _gy0 translate\n\
               _gy1 _gy0 sub _gx1 _gx0 sub atan rotate\n\
               /_gw _gx1 _gx0 sub dup mul _gy1 _gy0 sub dup mul add sqrt def\n\
               _c0 0 get _c0 1 get _c0 2 get setrgbcolor -8192 -8192 8192.5 16384 rectfill\n\
               _c0 _c1 0.00 0.14 l2stripseg\n\
               _c1 _c2 0.14 0.30 l2stripseg\n\
               _c2 _c3 0.30 0.50 l2stripseg\n\
               _c3 _c4 0.50 0.70 l2stripseg\n\
               _c4 _c5 0.70 0.86 l2stripseg\n\
               _c5 _c6 0.86 1.00 l2stripseg\n\
               _c6 0 get _c6 1 get _c6 2 get setrgbcolor _gw -8192 8192 16384 rectfill\n\
             } ifelse\n\
           grestore\n\
           newpath\n\
         } bind def\n\
         /gmesh {\n\
           /_ds exch def\n\
           islevel3 {\n\
             gsave\n\
               /DeviceRGB setcolorspace\n\
               << /ShadingType 4 /ColorSpace [/DeviceRGB] /DataSource _ds >> shfill\n\
             grestore\n\
           } {\n\
             0 18 _ds length 18 sub {\n\
               /_k exch def\n\
               _ds _k 3 add get _ds _k 9 add get add _ds _k 15 add get add 3 div\n\
               _ds _k 4 add get _ds _k 10 add get add _ds _k 16 add get add 3 div\n\
               _ds _k 5 add get _ds _k 11 add get add _ds _k 17 add get add 3 div setrgbcolor\n\
               newpath\n\
                 _ds _k 1 add get _ds _k 2 add get moveto\n\
                 _ds _k 7 add get _ds _k 8 add get lineto\n\
                 _ds _k 13 add get _ds _k 14 add get lineto\n\
               closepath fill\n\
             } for\n\
           } ifelse\n\
         } bind def\n",
    );

    // Background fill
    match scene.background {
        ExportBg::Solid(c) => {
            let (r, g, b) = rgb_f(c);
            let _ = writeln!(out, "{r:.4} {g:.4} {b:.4} setrgbcolor 0 0 {w} {h} rectfill");
        }
        ExportBg::VerticalGradient { top, bottom } => {
            let (tr, tg, tb) = rgb_f(top);
            let (br, bg, bb) = rgb_f(bottom);
            let _ = writeln!(
                out,
                "islevel3 {{ gsave 0 0 {w} {h} rectclip /DeviceRGB setcolorspace << /ShadingType 2 /ColorSpace [/DeviceRGB] /Coords [0 0 0 {h}] /Function [{br:.4} {bg:.4} {bb:.4}] [{tr:.4} {tg:.4} {tb:.4}] mkseg /Extend [true true] >> shfill grestore }} {{\n  gsave 0 0 {w} {h} rectclip"
            );
            let bands = 32;
            let bh = hf / bands as f32;
            for i in 0..bands {
                let t = i as f32 / (bands - 1) as f32;
                let (r, g, b) = rgb_f(blend_rgb(bottom, top, t));
                let y = i as f32 * bh;
                let _ = writeln!(
                    out,
                    "  {r:.4} {g:.4} {b:.4} setrgbcolor 0 {y:.2} {w} {:.2} rectfill",
                    bh + 0.5
                );
            }
            out.push_str("  grestore\n} ifelse\n");
        }
        ExportBg::RadialVignette { center, edge } => {
            let (cr, cg, cb) = rgb_f(center);
            let (er, eg, eb) = rgb_f(edge);
            let max_r = (w as f32).hypot(hf) * 0.55;
            let cx = w as f32 * 0.5;
            let cy = hf * 0.5;
            let _ = writeln!(
                out,
                "islevel3 {{ gsave 0 0 {w} {h} rectclip /DeviceRGB setcolorspace << /ShadingType 3 /ColorSpace [/DeviceRGB] /Coords [{cx:.2} {cy:.2} 0 {cx:.2} {cy:.2} {max_r:.2}] /Function [{cr:.4} {cg:.4} {cb:.4}] [{er:.4} {eg:.4} {eb:.4}] mkseg /Extend [true true] >> shfill grestore }} {{\n  gsave 0 0 {w} {h} rectclip"
            );
            let _ = writeln!(out, "  {er:.4} {eg:.4} {eb:.4} setrgbcolor 0 0 {w} {h} rectfill");
            let rings = 24;
            for i in (0..rings).rev() {
                let t = i as f32 / (rings - 1) as f32;
                let (r, g, b) = rgb_f(blend_rgb(center, edge, t * t));
                let rad = max_r * (i + 1) as f32 / rings as f32;
                let _ = writeln!(
                    out,
                    "  {r:.4} {g:.4} {b:.4} setrgbcolor newpath {cx:.2} {cy:.2} {rad:.2} 0 360 arc fill"
                );
            }
            out.push_str("  grestore\n} ifelse\n");
        }
        ExportBg::Transparent => {}
    }

    const MAX_GMESH_TRIS: usize = 1000;
    let mut gmesh_count = 0usize;
    let flush_gmesh = |out: &mut String, count: &mut usize| {
        if *count > 0 {
            out.push_str("] gmesh\n");
            *count = 0;
        }
    };

    for (_, p) in &prims {
        if !matches!(*p, DrawPrim::Tri { .. }) {
            flush_gmesh(&mut out, &mut gmesh_count);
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
                let (r, g, b) = rgb_f(color);
                let _ = writeln!(
                    out,
                    "{x1:.2} {:.2} {x0:.2} {:.2} {width:.2} {r:.4} {g:.4} {b:.4} seg",
                    hf - y1,
                    hf - y0
                );
            }
            DrawPrim::Cyl {
                geom,
                color,
                metallic,
                roughness,
                cel_bands,
                unlit,
            } => {
                if let Some(cp) = cylinder_cubic_path(&geom, Some(hf)) {
                    let _ = write!(
                        out,
                        "newpath {:.2} {:.2} moveto {:.2} {:.2} lineto ",
                        cp.l0.0, cp.l0.1, cp.l1.0, cp.l1.1
                    );
                    if let Some(ea) = cp.end_arc {
                        let _ = write!(
                            out,
                            "{:.2} {:.2} {:.2} {:.2} {:.2} {:.2} curveto {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} curveto ",
                            ea[1].0, ea[1].1, ea[2].0, ea[2].1, ea[3].0, ea[3].1,
                            ea[4].0, ea[4].1, ea[5].0, ea[5].1, ea[6].0, ea[6].1
                        );
                    } else {
                        let _ = write!(out, "{:.2} {:.2} lineto ", cp.r1.0, cp.r1.1);
                    }
                    let _ = write!(out, "{:.2} {:.2} lineto ", cp.r0.0, cp.r0.1);
                    let sa = cp.start_arc;
                    let _ = write!(
                        out,
                        "{:.2} {:.2} {:.2} {:.2} {:.2} {:.2} curveto {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} curveto closepath ",
                        sa[1].0, sa[1].1, sa[2].0, sa[2].1, sa[3].0, sa[3].1,
                        sa[4].0, sa[4].1, sa[5].0, sa[5].1, sa[6].0, sa[6].1
                    );
                    if unlit {
                        let (r, g, b) = rgb_f(color);
                        let _ = writeln!(out, "{r:.4} {g:.4} {b:.4} setrgbcolor fill");
                    } else {
                        let sh = compute_cylinder_shading(
                            color,
                            (geom.x1 - geom.x0, geom.y1 - geom.y0),
                            geom.slant,
                            scene.key_light,
                            metallic,
                            roughness,
                            cel_bands,
                            false,
                        );
                        for (_, sc) in sh.stops {
                            write_rgb_arr(&mut out, sc);
                        }
                        let _ = writeln!(
                            out,
                            "{:.2} {:.2} {:.2} {:.2} cyl",
                            cp.grad_a.0, cp.grad_a.1, cp.grad_b.0, cp.grad_b.1
                        );
                    }
                } else if geom.cap_end {
                    let (r, g, b) = rgb_f(color);
                    let _ = writeln!(
                        out,
                        "{:.2} {:.2} {:.2} {r:.4} {g:.4} {b:.4} dot",
                        geom.x1,
                        hf - geom.y1,
                        geom.r1
                    );
                }
            }
            DrawPrim::Tri { pts, cols, .. } => {
                if gmesh_count == MAX_GMESH_TRIS {
                    flush_gmesh(&mut out, &mut gmesh_count);
                }
                if gmesh_count == 0 {
                    out.push_str("[\n");
                }
                let (r0, g0, b0) = rgb_f(cols[0]);
                let (r1, g1, b1) = rgb_f(cols[1]);
                let (r2, g2, b2) = rgb_f(cols[2]);
                let _ = writeln!(
                    out,
                    "  0 {:.2} {:.2} {r0:.4} {g0:.4} {b0:.4} 0 {:.2} {:.2} {r1:.4} {g1:.4} {b1:.4} 0 {:.2} {:.2} {r2:.4} {g2:.4} {b2:.4}",
                    pts[0].0,
                    hf - pts[0].1,
                    pts[1].0,
                    hf - pts[1].1,
                    pts[2].0,
                    hf - pts[2].1
                );
                gmesh_count += 1;
            }
            DrawPrim::Dot { x, y, r, color } => {
                let (cr, cg, cb) = rgb_f(color);
                let _ = writeln!(out, "{x:.2} {:.2} {r:.2} {cr:.4} {cg:.4} {cb:.4} dot", hf - y);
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
                let cy_eps = hf - proj.cy;
                let ang_eps = -proj.rot_deg;
                if unlit {
                    let (r, g, b) = rgb_f(color);
                    let _ = writeln!(
                        out,
                        "gsave {:.2} {cy_eps:.2} translate {ang_eps:.2} rotate {:.2} {:.2} scale {r:.4} {g:.4} {b:.4} setrgbcolor newpath 0 0 1 0 360 arc closepath fill grestore",
                        proj.cx, proj.rx, proj.ry
                    );
                    if let Some(sc) = stroke_color {
                        let (sr, sg, sb) = rgb_f(sc);
                        let _ = writeln!(
                            out,
                            "gsave {sr:.4} {sg:.4} {sb:.4} setrgbcolor {stroke_width:.2} setlinewidth {:.2} {cy_eps:.2} translate {ang_eps:.2} rotate /_m matrix currentmatrix def {:.2} {:.2} scale newpath 0 0 1 0 360 arc closepath _m setmatrix stroke grestore",
                            proj.cx, proj.rx, proj.ry
                        );
                    }
                } else {
                    let sh = compute_sphere_shading(
                        color,
                        scene.key_light,
                        metallic,
                        roughness,
                        cel_bands,
                        false,
                    );
                    // Rotate focal offset into local ellipse coordinates when perspective-tilted
                    let rad = (-ang_eps).to_radians();
                    let (sr_a, cr_a) = rad.sin_cos();
                    let fx = sh.focal.0 * cr_a - sh.focal.1 * sr_a;
                    let fy = sh.focal.0 * sr_a + sh.focal.1 * cr_a;
                    for (_, sc) in sh.stops {
                        write_rgb_arr(&mut out, sc);
                    }
                    if let Some(sc) = stroke_color {
                        let (rr, rg, rb) = rgb_f(sc);
                        let _ = writeln!(
                            out,
                            "{fx:.4} {fy:.4} {:.2} {:.2} {ang_eps:.2} {:.2} {cy_eps:.2} {stroke_width:.2} {rr:.4} {rg:.4} {rb:.4} atom",
                            proj.rx, proj.ry, proj.cx
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "{fx:.4} {fy:.4} {:.2} {:.2} {ang_eps:.2} {:.2} {cy_eps:.2} 0.00 0 0 0 atom",
                            proj.rx, proj.ry, proj.cx
                        );
                    }
                }
            }
            DrawPrim::Label {
                x,
                y,
                font_size,
                color,
                text,
            } => {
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

    flush_gmesh(&mut out, &mut gmesh_count);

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
            let _ = writeln!(
                out,
                "{ex:.1} {ey:.1} {ox:.1} {oy:.1} {:.1} {r:.4} {g:.4} {b:.4} seg",
                2.4 * u
            );
            let _ = writeln!(
                out,
                "/Helvetica-Bold findfont {:.1} scalefont setfont {r:.4} {g:.4} {b:.4} setrgbcolor ({name}) dup stringwidth pop 2 div {lx:.1} exch sub {:.1} moveto show",
                11.0 * u,
                ly - 3.8 * u
            );
        }
    }

    out.push_str("end\nshowpage\n%%EOF\n");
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

    fn atom(pos: [f32; 3], r: f32, col: u32, label: &str, outlined: bool) -> ExportAtom {
        ExportAtom {
            pos,
            radius: r,
            color: col,
            text_color: 0x000000,
            label: label.to_string(),
            metallic: 0.0,
            roughness: 0.25,
            outlined,
            picked: false,
            cel_bands: 0,
            unlit: false,
        }
    }

    #[test]
    fn eps_header_and_level3_dispatch_structure() {
        let s = test_scene();
        let eps = format_eps(&s);
        assert!(eps.starts_with("%!PS-Adobe-3.0 EPSF-3.0\n"));
        assert!(eps.contains("%%BoundingBox: 0 0 640 480\n"));
        assert!(eps.contains("%%LanguageLevel: 3\n"));
        assert!(eps.contains("languagelevel 3 ge"));
        assert!(eps.contains("/ShadingType 3"));
        assert!(eps.contains("/ShadingType 2"));
        assert!(eps.contains("/ShadingType 4"));
        assert!(eps.ends_with("end\nshowpage\n%%EOF\n"));
        let gsave_n = eps.split_whitespace().filter(|&w| w == "gsave").count();
        let grestore_n = eps.split_whitespace().filter(|&w| w == "grestore").count();
        assert_eq!(gsave_n, grestore_n, "gsave/grestore must be balanced");
        let begin_n = eps.split_whitespace().filter(|&w| w == "begin").count();
        let end_n = eps.split_whitespace().filter(|&w| w == "end").count();
        assert_eq!(begin_n, end_n, "dict begin/end must be balanced");
    }

    #[test]
    fn eps_atoms_bonds_and_gouraud_surfaces_emit_clean_finite_postscript() {
        let mut s = test_scene();
        let mut metal = atom([0.0, 0.0, 0.0], 0.5, 0x248f8f, "", false);
        metal.metallic = 1.0;
        metal.roughness = 0.2;
        s.atoms.push(metal);
        s.atoms.push(atom([1.5, 0.0, 0.8], 0.2, 0xffffff, "", false));
        s.bonds.push(ExportBond {
            a: [0.0, 0.0, 0.0],
            b: [1.5, 0.0, 0.8],
            side: [0.0, 1.0, 0.0],
            radius_a: 0.5,
            radius_b: 0.2,
            color_a: 0x248f8f,
            color_b: 0xffffff,
            kind: ExportBondKind::Solid(1),
            metallic: 0.0,
            roughness: 0.25,
            cel_bands: 0,
            unlit: false,
        });
        s.surfaces.push(ExportSurface {
            pos: vec![[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.2, 0.0]],
            nrm: vec![[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [-0.5, 0.5, 0.7]],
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
        let eps = format_eps(&s);
        assert!(eps.contains(" atom\n"), "atoms must invoke /atom");
        assert!(eps.contains(" cyl\n"), "bonds must invoke /cyl");
        assert!(eps.contains("] gmesh\n"), "surfaces must invoke /gmesh Gouraud proc");
        assert!(!eps.contains("NaN") && !eps.contains("inf"));
        assert!(eps.contains(" 0.00 0 0 0 atom\n"));
    }

    #[test]
    fn eps_escapes_label_text_and_handles_all_backgrounds() {
        for bg in [
            ExportBg::Solid(0x112233),
            ExportBg::VerticalGradient {
                top: 0xffffff,
                bottom: 0xcbd5e1,
            },
            ExportBg::RadialVignette {
                center: 0xffffff,
                edge: 0x94a3b8,
            },
            ExportBg::Transparent,
        ] {
            let mut s = test_scene();
            s.background = bg;
            s.atoms.push(atom([0.0, 0.0, 0.0], 0.4, 0x909090, "C(1)\\", false));
            let eps = format_eps(&s);
            assert!(eps.contains(r"(C\(1\)\\)"), "PostScript string escaping failed");
            assert!(!eps.contains("NaN") && !eps.contains("inf"));
        }
    }

    #[test]
    fn eps_batches_contiguous_surface_triangles_into_gmesh_chunks() {
        let mut s = test_scene();
        s.surfaces.push(ExportSurface {
            pos: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.0, 0.5, 0.0],
            ],
            nrm: vec![[0.0, 0.0, 1.0]; 5],
            tri: vec![[0, 1, 2], [0, 2, 3], [1, 4, 2]],
            colors: vec![0x2563eb],
            opacity: 1.0,
            wireframe: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.28,
            diffuse: 0.72,
            specular: 0.45,
            shininess: 36.0,
            rim_strength: 0.0,
            cel_bands: 0,
        });
        let eps = format_eps(&s);
        assert_eq!(
            eps.matches("] gmesh\n").count(),
            1,
            "3 contiguous triangles must batch into 1 Type 4 gmesh call"
        );

        // Verify chunking stays safely below the 65,535-element PostScript array limit
        let mut big = test_scene();
        big.surfaces.push(ExportSurface {
            pos: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            nrm: vec![[0.0, 0.0, 1.0]; 3],
            tri: vec![[0, 1, 2]; 1005],
            colors: vec![0x2563eb],
            opacity: 1.0,
            wireframe: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.28,
            diffuse: 0.72,
            specular: 0.45,
            shininess: 36.0,
            rim_strength: 0.0,
            cel_bands: 0,
        });
        let big_eps = format_eps(&big);
        assert_eq!(
            big_eps.matches("] gmesh\n").count(),
            2,
            "1005 triangles must split into 2 safe <=1000-triangle gmesh chunks"
        );
    }

    #[test]
    fn eps_level2_fallbacks_clip_backgrounds_and_extend_cylinders() {
        let mut s = test_scene();
        s.background = ExportBg::RadialVignette {
            center: 0xffffff,
            edge: 0x94a3b8,
        };
        let eps = format_eps(&s);
        // Both Level 3 and Level 2 branches of RadialVignette must clip to BoundingBox
        assert!(
            eps.matches("0 0 640 480 rectclip").count() >= 2,
            "RadialVignette Level 2 branch must clip to BoundingBox"
        );
        // Level 2 cylinder branch must extend both ends to match /Extend [true true]
        assert!(
            eps.contains("-8192 -8192 8192.5 16384 rectfill")
                && eps.contains("_gw -8192 8192 16384 rectfill"),
            "/cyl Level 2 branch must pad both sides for perspective taper"
        );
    }
}
