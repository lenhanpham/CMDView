//! Pure-Rust multi-format exporter for 2D spectrum plots (SVG 1.1, EPS Level 2, and glTF 2.0 `.glb`).

use super::glb::save_glb;
use super::vector::{ExportAtom, ExportBg, ExportBond, ExportBondKind, ExportScene};
use std::fmt::Write as _;
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PlotTextAnchor {
    Start,
    Middle,
    End,
}

pub(crate) struct PlotLine {
    pub(crate) x0: f32,
    pub(crate) y0: f32,
    pub(crate) x1: f32,
    pub(crate) y1: f32,
    pub(crate) width: f32,
    pub(crate) color: u32,
}

pub(crate) struct PlotText {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) size: f32,
    pub(crate) bold: bool,
    pub(crate) anchor: PlotTextAnchor,
    pub(crate) color: u32,
    pub(crate) text: String,
}

/// Complete vector description of a 2D spectrum chart (IR, Raman, UV-Vis, ECD, dielectric).
pub(crate) struct PlotDoc {
    pub(crate) width: f32,
    pub(crate) height: f32,
    pub(crate) plot_rect: (f32, f32, f32, f32),
    pub(crate) title: String,
    pub(crate) subtitle: String,
    pub(crate) grid_lines: Vec<PlotLine>,
    pub(crate) sticks: Vec<PlotLine>,
    /// Optional visible-spectrum rainbow strip segments `(x, y, w, h, rgb)`.
    pub(crate) color_strips: Vec<(f32, f32, f32, f32, u32)>,
    pub(crate) curve: Vec<(f32, f32)>,
    pub(crate) curve_color: u32,
    pub(crate) curve_width: f32,
    /// Optional selected peak marker `(cx, cy, radius, fill_rgb, stroke_rgb)`.
    pub(crate) marker: Option<(f32, f32, f32, u32, u32)>,
    pub(crate) texts: Vec<PlotText>,
}

fn hex_rgb(c: u32) -> String {
    format!("#{:06x}", c & 0xffffff)
}

fn rgb_f(c: u32) -> (f32, f32, f32) {
    (
        ((c >> 16) & 255) as f32 / 255.0,
        ((c >> 8) & 255) as f32 / 255.0,
        (c & 255) as f32 / 255.0,
    )
}

fn escape_xml(s: &str) -> String {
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

fn escape_ps(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if !ch.is_ascii() {
            continue;
        }
        match ch {
            '(' | ')' | '\\' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

/// Format a 2D spectrum chart as a standalone scalable SVG 1.1 document.
pub(crate) fn format_plot_svg(doc: &PlotDoc) -> String {
    let mut svg = String::with_capacity(32 * 1024);
    let _ = writeln!(
        svg,
        r##"<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0}" height="{h:.0}" viewBox="0 0 {w:.1} {h:.1}">
  <rect x="0" y="0" width="{w:.1}" height="{h:.1}" fill="#ffffff"/>"##,
        w = doc.width,
        h = doc.height
    );

    // Header title & subtitle
    if !doc.title.is_empty() {
        let _ = writeln!(
            svg,
            r##"  <text x="16" y="22" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="700" fill="#0f172a">{}</text>"##,
            escape_xml(&doc.title)
        );
    }
    if !doc.subtitle.is_empty() {
        let _ = writeln!(
            svg,
            r##"  <text x="16" y="40" font-family="Helvetica, Arial, sans-serif" font-size="11.5" fill="#334155">{}</text>"##,
            escape_xml(&doc.subtitle)
        );
    }

    // Plot area background & border
    let (px0, py0, pw, ph) = doc.plot_rect;
    let _ = writeln!(
        svg,
        r##"  <rect x="{px0:.2}" y="{py0:.2}" width="{pw:.2}" height="{ph:.2}" fill="#ffffff" stroke="#94a3b8" stroke-width="1.2"/>"##
    );

    // Gridlines / ticks / zero baseline
    for l in &doc.grid_lines {
        let _ = writeln!(
            svg,
            r#"  <line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{}" stroke-width="{:.2}"/>"#,
            l.x0,
            l.y0,
            l.x1,
            l.y1,
            hex_rgb(l.color),
            l.width
        );
    }

    // Optional visible-wavelength rainbow strip
    for &(sx, sy, sw, sh, col) in &doc.color_strips {
        let _ = writeln!(
            svg,
            r#"  <rect x="{sx:.2}" y="{sy:.2}" width="{sw:.2}" height="{sh:.2}" fill="{}"/>"#,
            hex_rgb(col)
        );
    }

    // Vertical peak sticks
    for l in &doc.sticks {
        let _ = writeln!(
            svg,
            r#"  <line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{}" stroke-width="{:.2}" stroke-linecap="round"/>"#,
            l.x0,
            l.y0,
            l.x1,
            l.y1,
            hex_rgb(l.color),
            l.width
        );
    }

    // Continuous spectrum curve
    if doc.curve.len() >= 2 {
        let _ = write!(
            svg,
            r#"  <polyline fill="none" stroke="{}" stroke-width="{:.2}" stroke-linejoin="round" stroke-linecap="round" points=""#,
            hex_rgb(doc.curve_color),
            doc.curve_width
        );
        for (i, &(x, y)) in doc.curve.iter().enumerate() {
            if i > 0 {
                svg.push(' ');
            }
            let _ = write!(svg, "{x:.2},{y:.2}");
        }
        svg.push_str("\"/>\n");
    }

    // Highlighted selected peak marker
    if let Some((cx, cy, r, fill, stroke)) = doc.marker {
        let _ = writeln!(
            svg,
            r#"  <circle cx="{cx:.2}" cy="{cy:.2}" r="{r:.2}" fill="{}" stroke="{}" stroke-width="1.5"/>"#,
            hex_rgb(fill),
            hex_rgb(stroke)
        );
    }

    // Axis ticks & titles
    for t in &doc.texts {
        let anchor = match t.anchor {
            PlotTextAnchor::Start => "start",
            PlotTextAnchor::Middle => "middle",
            PlotTextAnchor::End => "end",
        };
        let weight = if t.bold { "700" } else { "400" };
        let _ = writeln!(
            svg,
            r#"  <text x="{:.2}" y="{:.2}" text-anchor="{anchor}" font-family="Helvetica, Arial, sans-serif" font-size="{:.1}" font-weight="{weight}" fill="{}">{}</text>"#,
            t.x,
            t.y,
            t.size,
            hex_rgb(t.color),
            escape_xml(&t.text)
        );
    }

    svg.push_str("</svg>\n");
    svg
}

/// Format a 2D spectrum chart as a standalone Encapsulated PostScript (EPS Level 2) document.
pub(crate) fn format_plot_eps(doc: &PlotDoc) -> String {
    let mut eps = String::with_capacity(32 * 1024);
    let w = doc.width;
    let h = doc.height;
    let py = |y: f32| h - y;

    let _ = writeln!(
        eps,
        "%!PS-Adobe-3.0 EPSF-3.0\n\
         %%Creator: CMDView\n\
         %%BoundingBox: 0 0 {} {}\n\
         %%EndComments\n\
         gsave\n\
         1 setlinejoin 1 setlinecap\n\
         /showC {{ dup stringwidth pop 2 div neg 0 rmoveto show }} def\n\
         /showR {{ dup stringwidth pop neg 0 rmoveto show }} def\n\
         1 1 1 setrgbcolor 0 0 {:.2} {:.2} rectfill",
        w.ceil() as i32,
        h.ceil() as i32,
        w,
        h
    );

    if !doc.title.is_empty() {
        let (r, g, b) = rgb_f(0x0f172a);
        let _ = writeln!(
            eps,
            "{r:.4} {g:.4} {b:.4} setrgbcolor /Helvetica-Bold findfont 14 scalefont setfont 16 {:.2} moveto ({}) show",
            py(22.0),
            escape_ps(&doc.title)
        );
    }
    if !doc.subtitle.is_empty() {
        let (r, g, b) = rgb_f(0x334155);
        let _ = writeln!(
            eps,
            "{r:.4} {g:.4} {b:.4} setrgbcolor /Helvetica findfont 11.5 scalefont setfont 16 {:.2} moveto ({}) show",
            py(40.0),
            escape_ps(&doc.subtitle)
        );
    }

    let (px0, py0, pw, ph) = doc.plot_rect;
    let (br, bg, bb) = rgb_f(0x94a3b8);
    let _ = writeln!(
        eps,
        "{br:.4} {bg:.4} {bb:.4} setrgbcolor 1.2 setlinewidth {:.2} {:.2} {:.2} {:.2} rectstroke",
        px0,
        py(py0 + ph),
        pw,
        ph
    );

    for l in &doc.grid_lines {
        let (r, g, b) = rgb_f(l.color);
        let _ = writeln!(
            eps,
            "{r:.4} {g:.4} {b:.4} setrgbcolor {:.2} setlinewidth newpath {:.2} {:.2} moveto {:.2} {:.2} lineto stroke",
            l.width,
            l.x0,
            py(l.y0),
            l.x1,
            py(l.y1)
        );
    }

    for &(sx, sy, sw, sh, col) in &doc.color_strips {
        let (r, g, b) = rgb_f(col);
        let _ = writeln!(
            eps,
            "{r:.4} {g:.4} {b:.4} setrgbcolor {:.2} {:.2} {:.2} {:.2} rectfill",
            sx,
            py(sy + sh),
            sw,
            sh
        );
    }

    for l in &doc.sticks {
        let (r, g, b) = rgb_f(l.color);
        let _ = writeln!(
            eps,
            "{r:.4} {g:.4} {b:.4} setrgbcolor {:.2} setlinewidth newpath {:.2} {:.2} moveto {:.2} {:.2} lineto stroke",
            l.width,
            l.x0,
            py(l.y0),
            l.x1,
            py(l.y1)
        );
    }

    if doc.curve.len() >= 2 {
        let (r, g, b) = rgb_f(doc.curve_color);
        let _ = writeln!(
            eps,
            "{r:.4} {g:.4} {b:.4} setrgbcolor {:.2} setlinewidth newpath {:.2} {:.2} moveto",
            doc.curve_width,
            doc.curve[0].0,
            py(doc.curve[0].1)
        );
        for &(x, y) in &doc.curve[1..] {
            let _ = writeln!(eps, "{x:.2} {:.2} lineto", py(y));
        }
        eps.push_str("stroke\n");
    }

    if let Some((cx, cy, rad, fill, stroke)) = doc.marker {
        let (fr, fg, fb) = rgb_f(fill);
        let (sr, sg, sb) = rgb_f(stroke);
        let _ = writeln!(
            eps,
            "{fr:.4} {fg:.4} {fb:.4} setrgbcolor newpath {cx:.2} {:.2} {rad:.2} 0 360 arc fill\n\
             {sr:.4} {sg:.4} {sb:.4} setrgbcolor 1.5 setlinewidth newpath {cx:.2} {:.2} {rad:.2} 0 360 arc stroke",
            py(cy),
            py(cy)
        );
    }

    for t in &doc.texts {
        let (r, g, b) = rgb_f(t.color);
        let font = if t.bold { "Helvetica-Bold" } else { "Helvetica" };
        let show_op = match t.anchor {
            PlotTextAnchor::Start => "show",
            PlotTextAnchor::Middle => "showC",
            PlotTextAnchor::End => "showR",
        };
        let _ = writeln!(
            eps,
            "{r:.4} {g:.4} {b:.4} setrgbcolor /{font} findfont {:.1} scalefont setfont {:.2} {:.2} moveto ({}) {show_op}",
            t.size,
            t.x,
            py(t.y),
            escape_ps(&t.text)
        );
    }

    eps.push_str("grestore\nshowpage\n%%EOF\n");
    eps
}

pub(crate) fn save_plot_svg(path: &Path, doc: &PlotDoc) -> Result<(), String> {
    std::fs::write(path, format_plot_svg(doc))
        .map_err(|e| format!("Failed to save SVG {}: {e}", path.display()))
}

pub(crate) fn save_plot_eps(path: &Path, doc: &PlotDoc) -> Result<(), String> {
    std::fs::write(path, format_plot_eps(doc))
        .map_err(|e| format!("Failed to save EPS {}: {e}", path.display()))
}

/// Export a 2D spectrum plot as a 3D glTF 2.0 Binary (`.glb`) scene (frame, sticks, curve tubes, and peak marker).
pub(crate) fn save_plot_glb(path: &Path, doc: &PlotDoc) -> Result<(), String> {
    let scale_x = 10.0 / doc.width.max(1.0);
    let to_3d = |x: f32, y: f32, z: f32| -> [f32; 3] {
        [(x - doc.width * 0.5) * scale_x, (doc.height * 0.5 - y) * scale_x, z]
    };

    let mut bonds = Vec::new();
    let (px0, py0, pw, ph) = doc.plot_rect;
    let corners = [
        to_3d(px0, py0, 0.0),
        to_3d(px0 + pw, py0, 0.0),
        to_3d(px0 + pw, py0 + ph, 0.0),
        to_3d(px0, py0 + ph, 0.0),
    ];
    for e in 0..4 {
        bonds.push(ExportBond {
            a: corners[e],
            b: corners[(e + 1) % 4],
            side: [0.0, 0.0, 1.0],
            radius_a: 0.0,
            radius_b: 0.0,
            color_a: 0x64748b,
            color_b: 0x64748b,
            kind: ExportBondKind::Solid(1),
            metallic: 0.0,
            roughness: 0.5,
            cel_bands: 0,
            unlit: false,
        });
    }
    for l in &doc.sticks {
        bonds.push(ExportBond {
            a: to_3d(l.x0, l.y0, 0.02),
            b: to_3d(l.x1, l.y1, 0.02),
            side: [0.0, 0.0, 1.0],
            radius_a: 0.0,
            radius_b: 0.0,
            color_a: l.color,
            color_b: l.color,
            kind: ExportBondKind::Solid(1),
            metallic: 0.0,
            roughness: 0.45,
            cel_bands: 0,
            unlit: false,
        });
    }
    for seg in doc.curve.windows(2) {
        bonds.push(ExportBond {
            a: to_3d(seg[0].0, seg[0].1, 0.05),
            b: to_3d(seg[1].0, seg[1].1, 0.05),
            side: [0.0, 0.0, 1.0],
            radius_a: 0.0,
            radius_b: 0.0,
            color_a: doc.curve_color,
            color_b: doc.curve_color,
            kind: ExportBondKind::Solid(1),
            metallic: 0.0,
            roughness: 0.35,
            cel_bands: 0,
            unlit: false,
        });
    }

    let mut atoms = Vec::new();
    if let Some((cx, cy, r, fill, _)) = doc.marker {
        atoms.push(ExportAtom {
            pos: to_3d(cx, cy, 0.08),
            radius: (r * scale_x).max(0.08),
            color: fill,
            text_color: 0xffffff,
            label: String::new(),
            metallic: 0.0,
            roughness: 0.35,
            outlined: false,
            picked: false,
            cel_bands: 0,
            unlit: false,
        });
    }

    let scene = ExportScene {
        width: doc.width.round() as i32,
        height: doc.height.round() as i32,
        rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        k: 1.0,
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
        atoms,
        bonds,
        arrows: Vec::new(),
        cell_corners: None,
        surfaces: Vec::new(),
    };
    save_glb(path, &scene)
}
