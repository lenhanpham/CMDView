//! Pure-vector EPSF 3.0 emitter (PostScript Level 3 `shfill` with automatic Level 2 fallback).

use super::shading::{
    bg_color_at, blend_rgb, compute_cylinder_shading, compute_sphere_shading, pack_rgb, rgb_f,
    CylShading,
};
use super::{
    collect_primitives, cylinder_cubic_path, CylGeom, CylPath, DrawPrim, ExportBg, ExportScene,
    SphereProj, SurfaceTri,
};
use std::fmt::Write as _;

fn ps_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '(' | ')' | '\\' => {
                out.push('\\');
                out.push(ch);
            }
            c if c.is_ascii_graphic() || c == ' ' => out.push(c),
            _ => {}
        }
    }
    out
}

fn write_rgb_arr(out: &mut String, c: u32) {
    let (r, g, b) = rgb_f(c);
    let _ = write!(out, "[{r:.4} {g:.4} {b:.4}] ");
}

#[inline]
fn tint_col(c: u32, tint: Option<(u32, f32)>) -> u32 {
    match tint {
        Some((sc, sa)) => blend_rgb(c, sc, sa),
        None => c,
    }
}

fn expand_eps_clip_tri(pts: [(f32, f32); 3], hf: f32, eps: f32) -> [(f32, f32); 3] {
    let p = pts.map(|(x, y)| (x, hf - y));
    let cx = (p[0].0 + p[1].0 + p[2].0) / 3.0;
    let cy = (p[0].1 + p[1].1 + p[2].1) / 3.0;
    p.map(|(x, y)| {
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

enum BehindKind<'a> {
    Atom {
        proj: SphereProj,
        cy_eps: f32,
        ang_eps: f32,
        color: u32,
        unlit: bool,
        stops: [(f32, u32); 7],
        fx: f32,
        fy: f32,
        stroke_color: Option<u32>,
        stroke_width: f32,
    },
    Cyl {
        geom: CylGeom,
        color: u32,
        unlit: bool,
        cp: Option<CylPath>,
        sh: Option<CylShading>,
    },
    Seg {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        width: f32,
        color: u32,
    },
    Poly {
        pts: [(f32, f32); 3],
        color: u32,
    },
    Dot {
        x: f32,
        y: f32,
        r: f32,
        color: u32,
    },
    Label {
        x: f32,
        y: f32,
        font_size: f32,
        color: u32,
        text: &'a str,
    },
    OpaqueTri(SurfaceTri),
    TranslucentTri {
        tri: SurfaceTri,
        front_group_id: Option<usize>,
    },
}

struct BehindEntry<'a> {
    aabb: (f32, f32, f32, f32),
    kind: BehindKind<'a>,
}

impl<'a> BehindEntry<'a> {
    #[inline]
    fn overlaps_tri_aabb(&self, min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> bool {
        if max_x < self.aabb.0
            || min_x > self.aabb.2
            || max_y < self.aabb.1
            || min_y > self.aabb.3
        {
            return false;
        }
        if let BehindKind::Atom {
            proj, stroke_width, ..
        } = self.kind
        {
            let r = proj.rx.max(proj.ry) + stroke_width + 0.5;
            let cx = proj.cx.clamp(min_x, max_x);
            let cy = proj.cy.clamp(min_y, max_y);
            (proj.cx - cx).hypot(proj.cy - cy) <= r
        } else {
            true
        }
    }

    fn emit(&self, out: &mut String, hf: f32, tint: Option<(u32, f32)>) {
        match self.kind {
            BehindKind::Seg {
                x0,
                y0,
                x1,
                y1,
                width,
                color,
            } => {
                let (r, g, b) = rgb_f(tint_col(color, tint));
                let _ = writeln!(
                    out,
                    "{x1:.2} {:.2} {x0:.2} {:.2} {width:.2} {r:.4} {g:.4} {b:.4} seg",
                    hf - y1,
                    hf - y0
                );
            }
            BehindKind::Cyl {
                ref geom,
                color,
                unlit,
                ref cp,
                ref sh,
            } => {
                if let Some(cp) = cp {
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
                        let (r, g, b) = rgb_f(tint_col(color, tint));
                        let _ = writeln!(out, "{r:.4} {g:.4} {b:.4} setrgbcolor fill");
                    } else if let Some(sh) = sh {
                        for (_, sc) in sh.stops {
                            write_rgb_arr(out, tint_col(sc, tint));
                        }
                        let _ = writeln!(
                            out,
                            "{:.2} {:.2} {:.2} {:.2} cyl",
                            cp.grad_a.0, cp.grad_a.1, cp.grad_b.0, cp.grad_b.1
                        );
                    }
                } else if geom.cap_end {
                    let (r, g, b) = rgb_f(tint_col(color, tint));
                    let _ = writeln!(
                        out,
                        "{:.2} {:.2} {:.2} {r:.4} {g:.4} {b:.4} dot",
                        geom.x1,
                        hf - geom.y1,
                        geom.r1
                    );
                }
            }
            BehindKind::Dot { x, y, r, color } => {
                let (cr, cg, cb) = rgb_f(tint_col(color, tint));
                let _ = writeln!(out, "{x:.2} {:.2} {r:.2} {cr:.4} {cg:.4} {cb:.4} dot", hf - y);
            }
            BehindKind::Poly { pts, color } => {
                let (r, g, b) = rgb_f(tint_col(color, tint));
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
            BehindKind::Atom {
                proj,
                cy_eps,
                ang_eps,
                color,
                unlit,
                stops,
                fx,
                fy,
                stroke_color,
                stroke_width,
            } => {
                if unlit {
                    let (r, g, b) = rgb_f(tint_col(color, tint));
                    let _ = writeln!(
                        out,
                        "gsave {:.2} {cy_eps:.2} translate {ang_eps:.2} rotate {:.2} {:.2} scale {r:.4} {g:.4} {b:.4} setrgbcolor newpath 0 0 1 0 360 arc closepath fill grestore",
                        proj.cx, proj.rx, proj.ry
                    );
                    if let Some(sc) = stroke_color {
                        let (sr, sg, sb) = rgb_f(tint_col(sc, tint));
                        let _ = writeln!(
                            out,
                            "gsave {sr:.4} {sg:.4} {sb:.4} setrgbcolor {stroke_width:.2} setlinewidth {:.2} {cy_eps:.2} translate {ang_eps:.2} rotate /_m matrix currentmatrix def {:.2} {:.2} scale newpath 0 0 1 0 360 arc closepath _m setmatrix stroke grestore",
                            proj.cx, proj.rx, proj.ry
                        );
                    }
                } else {
                    for (_, sc) in stops {
                        write_rgb_arr(out, tint_col(sc, tint));
                    }
                    if let Some(sc) = stroke_color {
                        let (rr, rg, rb) = rgb_f(tint_col(sc, tint));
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
            BehindKind::Label {
                x,
                y,
                font_size,
                color,
                text,
            } => {
                let (tr, tg, tb) = rgb_f(tint_col(color, tint));
                let esc = ps_escape(text);
                let _ = writeln!(
                    out,
                    "/Helvetica-Bold findfont {font_size:.1} scalefont setfont {tr:.4} {tg:.4} {tb:.4} setrgbcolor ({esc}) dup stringwidth pop 2 div {x:.2} exch sub {:.2} moveto show",
                    hf - y - font_size * 0.34
                );
            }
            BehindKind::OpaqueTri(t) => {
                let c0 = tint_col(t.cols[0], tint);
                let c1 = tint_col(t.cols[1], tint);
                let c2 = tint_col(t.cols[2], tint);
                let (r0, g0, b0) = rgb_f(c0);
                let (r1, g1, b1) = rgb_f(c1);
                let (r2, g2, b2) = rgb_f(c2);
                let _ = writeln!(
                    out,
                    "[ 0 {:.2} {:.2} {r0:.4} {g0:.4} {b0:.4} 0 {:.2} {:.2} {r1:.4} {g1:.4} {b1:.4} 0 {:.2} {:.2} {r2:.4} {g2:.4} {b2:.4} ] gmesh",
                    t.pts[0].0,
                    hf - t.pts[0].1,
                    t.pts[1].0,
                    hf - t.pts[1].1,
                    t.pts[2].0,
                    hf - t.pts[2].1
                );
            }
            BehindKind::TranslucentTri { .. } => {}
        }
    }
}

const EPS_GRID_N: usize = 64;
const MAX_EPS_CLIP_REPLAYS: usize = 24_000;

struct BehindGrid<'a> {
    w: f32,
    h: f32,
    entries: Vec<BehindEntry<'a>>,
    surf_bins: Vec<Vec<usize>>,
    prim_bins: Vec<Vec<usize>>,
    first_prim_idx: Option<usize>,
    seen_stamp: Vec<u32>,
    stamp_gen: u32,
}

impl<'a> BehindGrid<'a> {
    fn new(w: f32, h: f32) -> Self {
        let n2 = EPS_GRID_N * EPS_GRID_N;
        Self {
            w: w.max(1.0),
            h: h.max(1.0),
            entries: Vec::new(),
            surf_bins: vec![Vec::new(); n2],
            prim_bins: vec![Vec::new(); n2],
            first_prim_idx: None,
            seen_stamp: Vec::new(),
            stamp_gen: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn bin_coord(v: f32, span: f32) -> Option<usize> {
        if !v.is_finite() || v < -0.05 || v > span + 0.05 {
            return None;
        }
        let b = ((v.clamp(0.0, span) / span) * EPS_GRID_N as f32).floor() as isize;
        Some(b.clamp(0, EPS_GRID_N as isize - 1) as usize)
    }

    #[inline]
    fn bin_span(min_v: f32, max_v: f32, span: f32) -> Option<(usize, usize)> {
        if !min_v.is_finite() || !max_v.is_finite() || max_v < -0.05 || min_v > span + 0.05 {
            return None;
        }
        let b0 = (((min_v - 0.05).clamp(0.0, span) / span) * EPS_GRID_N as f32).floor() as isize;
        let b1 = (((max_v + 0.05).clamp(0.0, span) / span) * EPS_GRID_N as f32).floor() as isize;
        let lo = b0.clamp(0, EPS_GRID_N as isize - 1) as usize;
        let hi = b1.clamp(0, EPS_GRID_N as isize - 1) as usize;
        (lo <= hi).then_some((lo, hi))
    }

    fn push(&mut self, entry: BehindEntry<'a>) {
        let idx = self.entries.len();
        let is_surf = matches!(
            entry.kind,
            BehindKind::OpaqueTri(_) | BehindKind::TranslucentTri { .. }
        );
        let is_prim = !matches!(entry.kind, BehindKind::TranslucentTri { .. });
        if is_prim && self.first_prim_idx.is_none() {
            self.first_prim_idx = Some(idx);
        }
        if let (Some((x0, x1)), Some((y0, y1))) = (
            Self::bin_span(entry.aabb.0, entry.aabb.2, self.w),
            Self::bin_span(entry.aabb.1, entry.aabb.3, self.h),
        ) {
            for gy in y0..=y1 {
                let row = gy * EPS_GRID_N;
                for gx in x0..=x1 {
                    let cell = row + gx;
                    if is_surf {
                        self.surf_bins[cell].push(idx);
                    }
                    if is_prim {
                        self.prim_bins[cell].push(idx);
                    }
                }
            }
        }
        self.entries.push(entry);
        self.seen_stamp.push(0);
    }

    fn backdrop_color_at(
        &self,
        bg: ExportBg,
        limit: usize,
        x: f32,
        y: f32,
        exclude_same_sheet: Option<(usize, f32)>,
    ) -> u32 {
        let mut col = bg_color_at(bg, self.w, self.h, x, y);
        let lim = limit.min(self.entries.len());
        if lim == 0 {
            return col;
        }
        let (Some(gx), Some(gy)) = (Self::bin_coord(x, self.w), Self::bin_coord(y, self.h)) else {
            return col;
        };
        let bin = &self.surf_bins[gy * EPS_GRID_N + gx];
        if bin.is_empty() {
            return col;
        }
        let end = bin.partition_point(|&idx| idx < lim);
        let mut pending_group: Option<(usize, u32, f32)> = None;
        let flush_pending = |col: &mut u32, pg: &mut Option<(usize, u32, f32)>| {
            if let Some((_, gc, ga)) = pg.take() {
                *col = blend_rgb(*col, gc, ga);
            }
        };

        for &idx in &bin[..end] {
            let b = &self.entries[idx];
            if x < b.aabb.0 - 0.02
                || x > b.aabb.2 + 0.02
                || y < b.aabb.1 - 0.02
                || y > b.aabb.3 + 0.02
            {
                continue;
            }
            match b.kind {
                BehindKind::OpaqueTri(bt) => {
                    if let Some(w) = tri_barycentric(bt.pts, x, y) {
                        flush_pending(&mut col, &mut pending_group);
                        col = interp_tri_col(bt.cols, w);
                    }
                }
                BehindKind::TranslucentTri {
                    tri: bt,
                    front_group_id,
                } => {
                    if let Some(w) = tri_barycentric(bt.pts, x, y) {
                        let s = (w[0] + w[1] + w[2]).max(1e-5);
                        if let Some((curr_surf_idx, curr_z)) = exclude_same_sheet
                            && front_group_id.is_none()
                            && bt.surf_idx == curr_surf_idx
                        {
                            let bt_z =
                                (bt.zs[0] * w[0] + bt.zs[1] * w[1] + bt.zs[2] * w[2]) / s;
                            if curr_z <= bt_z + 0.015 {
                                continue;
                            }
                        }
                        let alpha =
                            (bt.alphas[0] * w[0] + bt.alphas[1] * w[1] + bt.alphas[2] * w[2]) / s;
                        let tc = interp_tri_col(bt.cols, w);
                        if let Some(gid) = front_group_id {
                            if pending_group.is_some_and(|(pgid, _, _)| pgid != gid) {
                                flush_pending(&mut col, &mut pending_group);
                            }
                            pending_group = Some((gid, tc, alpha));
                        } else {
                            flush_pending(&mut col, &mut pending_group);
                            col = blend_rgb(col, tc, alpha);
                        }
                    }
                }
                _ => {}
            }
        }
        flush_pending(&mut col, &mut pending_group);
        col
    }

    fn emit_clipped_behind(
        &mut self,
        out: &mut String,
        t: &SurfaceTri,
        behind_limit: usize,
        hf: f32,
        replay_budget: &mut usize,
    ) {
        let lim = behind_limit.min(self.entries.len());
        if *replay_budget == 0
            || lim == 0
            || self.first_prim_idx.is_none_or(|first| first >= lim)
        {
            return;
        }
        let min_x = t.pts[0].0.min(t.pts[1].0).min(t.pts[2].0);
        let max_x = t.pts[0].0.max(t.pts[1].0).max(t.pts[2].0);
        let min_y = t.pts[0].1.min(t.pts[1].1).min(t.pts[2].1);
        let max_y = t.pts[0].1.max(t.pts[1].1).max(t.pts[2].1);
        let (Some((bx0, bx1)), Some((by0, by1))) = (
            Self::bin_span(min_x, max_x, self.w),
            Self::bin_span(min_y, max_y, self.h),
        ) else {
            return;
        };

        self.stamp_gen = self.stamp_gen.wrapping_add(1);
        if self.stamp_gen == 0 {
            self.seen_stamp.fill(0);
            self.stamp_gen = 1;
        }
        let stamp = self.stamp_gen;
        let mut hits: Vec<usize> = Vec::new();
        for gy in by0..=by1 {
            let row = gy * EPS_GRID_N;
            for gx in bx0..=bx1 {
                let pbin = &self.prim_bins[row + gx];
                let end = pbin.partition_point(|&idx| idx < lim);
                for &bi in &pbin[..end] {
                    if self.seen_stamp[bi] == stamp {
                        continue;
                    }
                    self.seen_stamp[bi] = stamp;
                    if self.entries[bi].overlaps_tri_aabb(min_x, min_y, max_x, max_y) {
                        hits.push(bi);
                    }
                }
            }
        }
        if hits.is_empty() {
            return;
        }
        hits.sort_unstable();
        if hits.len() > *replay_budget {
            hits.truncate(*replay_budget);
        }
        *replay_budget -= hits.len();

        let c_mean = blend_rgb(blend_rgb(t.cols[0], t.cols[1], 0.5), t.cols[2], 1.0 / 3.0);
        let a_mean = ((t.alphas[0] + t.alphas[1] + t.alphas[2]) / 3.0).clamp(0.0, 1.0);
        let cx = (t.pts[0].0 + t.pts[1].0 + t.pts[2].0) / 3.0;
        let cy = (t.pts[0].1 + t.pts[1].1 + t.pts[2].1) / 3.0;
        let c_cell = Self::bin_coord(cx, self.w)
            .zip(Self::bin_coord(cy, self.h))
            .map(|(gx, gy)| gy * EPS_GRID_N + gx);

        let cp = expand_eps_clip_tri(t.pts, hf, 0.32);
        let _ = writeln!(
            out,
            "gsave newpath {:.2} {:.2} moveto {:.2} {:.2} lineto {:.2} {:.2} lineto closepath clip",
            cp[0].0, cp[0].1, cp[1].0, cp[1].1, cp[2].0, cp[2].1
        );

        for bi in hits {
            let mut tint_acc: Option<(u32, f32)> = None;
            if let Some(cell) = c_cell {
                let sbin = &self.surf_bins[cell];
                let lo = sbin.partition_point(|&idx| idx <= bi);
                let hi = sbin.partition_point(|&idx| idx < lim);
                let mut pending_group: Option<(usize, u32, f32)> = None;
                let flush_tint = |acc: &mut Option<(u32, f32)>,
                                  pg: &mut Option<(usize, u32, f32)>| {
                    if let Some((_, gc, ga)) = pg.take() {
                        *acc = Some(match *acc {
                            Some(prev) => compose_tints(prev, (gc, ga)),
                            None => (gc, ga),
                        });
                    }
                };
                for &mid_idx in &sbin[lo..hi] {
                    let mid_b = &self.entries[mid_idx];
                    if let BehindKind::TranslucentTri {
                        tri: bt,
                        front_group_id,
                    } = mid_b.kind
                        && cx >= mid_b.aabb.0 - 0.02
                        && cx <= mid_b.aabb.2 + 0.02
                        && cy >= mid_b.aabb.1 - 0.02
                        && cy <= mid_b.aabb.3 + 0.02
                        && let Some(w) = tri_barycentric(bt.pts, cx, cy)
                    {
                        let s = (w[0] + w[1] + w[2]).max(1e-5);
                        let ba =
                            (bt.alphas[0] * w[0] + bt.alphas[1] * w[1] + bt.alphas[2] * w[2]) / s;
                        let bc = interp_tri_col(bt.cols, w);
                        if let Some(gid) = front_group_id {
                            if pending_group.is_some_and(|(pgid, _, _)| pgid != gid) {
                                flush_tint(&mut tint_acc, &mut pending_group);
                            }
                            pending_group = Some((gid, bc, ba));
                        } else {
                            flush_tint(&mut tint_acc, &mut pending_group);
                            tint_acc = Some(match tint_acc {
                                Some(prev) => compose_tints(prev, (bc, ba)),
                                None => (bc, ba),
                            });
                        }
                    }
                }
                flush_tint(&mut tint_acc, &mut pending_group);
            }
            let final_tint = match tint_acc {
                Some(prev) => compose_tints(prev, (c_mean, a_mean)),
                None => (c_mean, a_mean),
            };
            self.entries[bi].emit(out, hf, Some(final_tint));
        }
        out.push_str("grestore newpath\n");
    }
}

#[inline]
fn tri_barycentric(pts: [(f32, f32); 3], x: f32, y: f32) -> Option<[f32; 3]> {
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
    (w0 >= -1e-3 && w1 >= -1e-3 && w2 >= -1e-3).then_some([w0.max(0.0), w1.max(0.0), w2.max(0.0)])
}

#[inline]
fn interp_tri_col(cols: [u32; 3], w: [f32; 3]) -> u32 {
    let s = (w[0] + w[1] + w[2]).max(1e-5);
    let (r0, g0, b0) = rgb_f(cols[0]);
    let (r1, g1, b1) = rgb_f(cols[1]);
    let (r2, g2, b2) = rgb_f(cols[2]);
    pack_rgb(
        (r0 * w[0] + r1 * w[1] + r2 * w[2]) / s,
        (g0 * w[0] + g1 * w[1] + g2 * w[2]) / s,
        (b0 * w[0] + b1 * w[1] + b2 * w[2]) / s,
    )
}

#[inline]
fn compose_tints(under: (u32, f32), over: (u32, f32)) -> (u32, f32) {
    let (c1, a1) = (under.0, under.1.clamp(0.0, 1.0));
    let (c2, a2) = (over.0, over.1.clamp(0.0, 1.0));
    let a_out = a1 + a2 * (1.0 - a1);
    if a_out <= 1e-5 {
        return (c2, 0.0);
    }
    let w1 = (1.0 - a2) * a1 / a_out;
    let w2 = a2 / a_out;
    let (r1, g1, b1) = rgb_f(c1);
    let (r2, g2, b2) = rgb_f(c2);
    (
        pack_rgb(r1 * w1 + r2 * w2, g1 * w1 + g2 * w2, b1 * w1 + b2 * w2),
        a_out,
    )
}



/// Format the current visualization as an Encapsulated PostScript (EPSF 3.0) vector file.
pub(super) fn format_eps(scene: &ExportScene) -> String {
    let w = scene.width.max(1);
    let h = scene.height.max(1);
    let wf = w as f32;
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
        "128 dict begin\n\
         1 setlinecap 1 setlinejoin\n\
         /islevel3 /languagelevel where { pop languagelevel 3 ge } { false } ifelse def\n\
         /seg { setrgbcolor setlinewidth newpath moveto lineto stroke } bind def\n\
         /tri { setrgbcolor newpath moveto lineto lineto closepath fill } bind def\n\
         /dot { setrgbcolor newpath 0 360 arc closepath fill } bind def\n\
         /mkseg {\n\
           /_m1 exch def /_m0 exch def\n\
           << /FunctionType 2 /Domain [0 1] /C0 _m0 /C1 _m1 /N 1 >>\n\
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
            let max_r = wf.hypot(hf) * 0.55;
            let cx = wf * 0.5;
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

    let has_translucent_surfaces = prims.iter().any(|(_, p)| {
        matches!(
            p,
            DrawPrim::FrontSurface(_) | DrawPrim::Tri { opaque: false, .. }
        )
    });
    let mut behind_grid = BehindGrid::new(wf, hf);
    let mut replay_budget = MAX_EPS_CLIP_REPLAYS;

    const MAX_GMESH_TRIS: usize = 1000;
    let mut gmesh_count = 0usize;
    let flush_gmesh = |out: &mut String, count: &mut usize| {
        if *count > 0 {
            out.push_str("] gmesh\n");
            *count = 0;
        }
    };
    let push_gmesh_tri = |out: &mut String, count: &mut usize, pts: [(f32, f32); 3], cols: [u32; 3]| {
        if *count == MAX_GMESH_TRIS {
            flush_gmesh(out, count);
        }
        if *count == 0 {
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
        *count += 1;
    };

    let mut pending_all_layers: Vec<(usize, SurfaceTri)> = Vec::new();
    let flush_all_layers = |out: &mut String,
                            count: &mut usize,
                            pending: &mut Vec<(usize, SurfaceTri)>,
                            grid: &mut BehindGrid<'_>,
                            budget: &mut usize| {
        if pending.is_empty() {
            return;
        }
        flush_gmesh(out, count);
        for &(lim, ref t) in pending.iter() {
            grid.emit_clipped_behind(out, t, lim, hf, budget);
        }
        pending.clear();
    };

    for (_, p) in &prims {
        if !matches!(*p, DrawPrim::Tri { opaque: false, .. }) {
            flush_all_layers(
                &mut out,
                &mut gmesh_count,
                &mut pending_all_layers,
                &mut behind_grid,
                &mut replay_budget,
            );
        }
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
                let entry = BehindEntry {
                    aabb: (
                        x0.min(x1) - width,
                        y0.min(y1) - width,
                        x0.max(x1) + width,
                        y0.max(y1) + width,
                    ),
                    kind: BehindKind::Seg {
                        x0,
                        y0,
                        x1,
                        y1,
                        width,
                        color,
                    },
                };
                entry.emit(&mut out, hf, None);
                if has_translucent_surfaces {
                    behind_grid.push(entry);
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
                let cp = cylinder_cubic_path(&geom, Some(hf));
                let sh = (!unlit && cp.is_some()).then(|| {
                    compute_cylinder_shading(
                        color,
                        (geom.x1 - geom.x0, geom.y1 - geom.y0),
                        geom.slant,
                        scene.key_light,
                        metallic,
                        roughness,
                        cel_bands,
                        false,
                    )
                });
                let pad = geom.r0.max(geom.r1) + 1.0;
                let entry = BehindEntry {
                    aabb: (
                        geom.x0.min(geom.x1) - pad,
                        geom.y0.min(geom.y1) - pad,
                        geom.x0.max(geom.x1) + pad,
                        geom.y0.max(geom.y1) + pad,
                    ),
                    kind: BehindKind::Cyl {
                        geom,
                        color,
                        unlit,
                        cp,
                        sh,
                    },
                };
                entry.emit(&mut out, hf, None);
                if has_translucent_surfaces {
                    behind_grid.push(entry);
                }
            }
            DrawPrim::FrontSurface(ref grp) => {
                let behind_limit = behind_grid.len();
                for t in &grp.tris {
                    let blended = [0, 1, 2].map(|k| {
                        let bg_k = behind_grid.backdrop_color_at(
                            scene.background,
                            behind_limit,
                            t.pts[k].0,
                            t.pts[k].1,
                            None,
                        );
                        blend_rgb(bg_k, t.cols[k], t.alphas[k])
                    });
                    push_gmesh_tri(&mut out, &mut gmesh_count, t.pts, blended);
                }
                flush_gmesh(&mut out, &mut gmesh_count);
                for &t in &grp.tris {
                    behind_grid.emit_clipped_behind(
                        &mut out,
                        &t,
                        behind_limit,
                        hf,
                        &mut replay_budget,
                    );
                    let min_x = t.pts[0].0.min(t.pts[1].0).min(t.pts[2].0);
                    let max_x = t.pts[0].0.max(t.pts[1].0).max(t.pts[2].0);
                    let min_y = t.pts[0].1.min(t.pts[1].1).min(t.pts[2].1);
                    let max_y = t.pts[0].1.max(t.pts[1].1).max(t.pts[2].1);
                    behind_grid.push(BehindEntry {
                        aabb: (min_x, min_y, max_x, max_y),
                        kind: BehindKind::TranslucentTri {
                            tri: t,
                            front_group_id: Some(grp.group_id),
                        },
                    });
                }
            }
            DrawPrim::Tri { tri, opaque } => {
                if opaque {
                    push_gmesh_tri(&mut out, &mut gmesh_count, tri.pts, tri.cols);
                    if has_translucent_surfaces {
                        let min_x = tri.pts[0].0.min(tri.pts[1].0).min(tri.pts[2].0);
                        let max_x = tri.pts[0].0.max(tri.pts[1].0).max(tri.pts[2].0);
                        let min_y = tri.pts[0].1.min(tri.pts[1].1).min(tri.pts[2].1);
                        let max_y = tri.pts[0].1.max(tri.pts[1].1).max(tri.pts[2].1);
                        behind_grid.push(BehindEntry {
                            aabb: (min_x, min_y, max_x, max_y),
                            kind: BehindKind::OpaqueTri(tri),
                        });
                    }
                } else {
                    let lim = behind_grid.len();
                    let blended = [0, 1, 2].map(|k| {
                        let bg_k = behind_grid.backdrop_color_at(
                            scene.background,
                            lim,
                            tri.pts[k].0,
                            tri.pts[k].1,
                            Some((tri.surf_idx, tri.zs[k])),
                        );
                        blend_rgb(bg_k, tri.cols[k], tri.alphas[k])
                    });
                    push_gmesh_tri(&mut out, &mut gmesh_count, tri.pts, blended);
                    let min_x = tri.pts[0].0.min(tri.pts[1].0).min(tri.pts[2].0);
                    let max_x = tri.pts[0].0.max(tri.pts[1].0).max(tri.pts[2].0);
                    let min_y = tri.pts[0].1.min(tri.pts[1].1).min(tri.pts[2].1);
                    let max_y = tri.pts[0].1.max(tri.pts[1].1).max(tri.pts[2].1);
                    behind_grid.push(BehindEntry {
                        aabb: (min_x, min_y, max_x, max_y),
                        kind: BehindKind::TranslucentTri {
                            tri,
                            front_group_id: None,
                        },
                    });
                    pending_all_layers.push((lim, tri));
                }
            }
            DrawPrim::Polyline {
                ref pts,
                width,
                color,
                opacity,
                backdrop,
                closed,
            } => {
                if pts.len() >= 2 {
                    let scol = if opacity < 0.995 {
                        let base_c = backdrop.unwrap_or_else(|| {
                            let mid = pts[pts.len() / 2];
                            behind_grid.backdrop_color_at(
                                scene.background,
                                behind_grid.len(),
                                mid.0,
                                mid.1,
                                None,
                            )
                        });
                        blend_rgb(base_c, color, opacity)
                    } else {
                        color
                    };
                    let (r, g, b) = rgb_f(scol);
                    let _ = write!(
                        out,
                        "{r:.4} {g:.4} {b:.4} setrgbcolor {width:.2} setlinewidth newpath {:.2} {:.2} moveto",
                        pts[0].0,
                        hf - pts[0].1
                    );
                    for &(x, y) in &pts[1..] {
                        let _ = write!(out, " {x:.2} {:.2} lineto", hf - y);
                    }
                    if closed {
                        out.push_str(" closepath");
                    }
                    out.push_str(" stroke\n");
                }
            }
            DrawPrim::Dot { x, y, r, color } => {
                let entry = BehindEntry {
                    aabb: (x - r, y - r, x + r, y + r),
                    kind: BehindKind::Dot { x, y, r, color },
                };
                entry.emit(&mut out, hf, None);
                if has_translucent_surfaces {
                    behind_grid.push(entry);
                }
            }
            DrawPrim::Poly { pts, color } => {
                let min_x = pts[0].0.min(pts[1].0).min(pts[2].0);
                let max_x = pts[0].0.max(pts[1].0).max(pts[2].0);
                let min_y = pts[0].1.min(pts[1].1).min(pts[2].1);
                let max_y = pts[0].1.max(pts[1].1).max(pts[2].1);
                let entry = BehindEntry {
                    aabb: (min_x, min_y, max_x, max_y),
                    kind: BehindKind::Poly { pts, color },
                };
                entry.emit(&mut out, hf, None);
                if has_translucent_surfaces {
                    behind_grid.push(entry);
                }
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
                let (stops, fx, fy) = if unlit {
                    ([(0.0, color); 7], 0.0, 0.0)
                } else {
                    let sh = compute_sphere_shading(
                        color,
                        scene.key_light,
                        metallic,
                        roughness,
                        cel_bands,
                        false,
                    );
                    let rad = (-ang_eps).to_radians();
                    let (sr_a, cr_a) = rad.sin_cos();
                    let fx = sh.focal.0 * cr_a - sh.focal.1 * sr_a;
                    let fy = sh.focal.0 * sr_a + sh.focal.1 * cr_a;
                    (sh.stops, fx, fy)
                };
                let r_pad = proj.rx.max(proj.ry) + stroke_width;
                let entry = BehindEntry {
                    aabb: (
                        proj.cx - r_pad,
                        proj.cy - r_pad,
                        proj.cx + r_pad,
                        proj.cy + r_pad,
                    ),
                    kind: BehindKind::Atom {
                        proj,
                        cy_eps,
                        ang_eps,
                        color,
                        unlit,
                        stops,
                        fx,
                        fy,
                        stroke_color,
                        stroke_width,
                    },
                };
                entry.emit(&mut out, hf, None);
                if has_translucent_surfaces {
                    behind_grid.push(entry);
                }
            }
            DrawPrim::Label {
                x,
                y,
                font_size,
                color,
                text,
            } => {
                let hw = font_size * (text.len().max(1) as f32) * 0.42;
                let hh = font_size * 0.65;
                let entry = BehindEntry {
                    aabb: (x - hw, y - hh, x + hw, y + hh),
                    kind: BehindKind::Label {
                        x,
                        y,
                        font_size,
                        color,
                        text,
                    },
                };
                entry.emit(&mut out, hf, None);
                if has_translucent_surfaces {
                    behind_grid.push(entry);
                }
            }
        }
    }

    flush_all_layers(
        &mut out,
        &mut gmesh_count,
        &mut pending_all_layers,
        &mut behind_grid,
        &mut replay_budget,
    );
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
            group_id: 0,
            pos: vec![[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.2, 0.0]],
            nrm: vec![[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [-0.5, 0.5, 0.7]],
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
            group_id: 0,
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
            mesh_overlay: false,
            dots: false,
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
            group_id: 0,
            pos: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            nrm: vec![[0.0, 0.0, 1.0]; 3],
            tri: vec![[0, 1, 2]; 1005],
            colors: vec![0x2563eb],
            opacity: 1.0,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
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

    #[test]
    fn eps_glass_satin_and_classic_produce_distinct_translucent_colors_and_reveal_interior_atoms() {
        let build_preset_eps =
            |opacity: f32, rim: f32, amb: f32, diff: f32, spec: f32, shin: f32| -> String {
                let mut s = test_scene();
                s.atoms.push(atom([0.0, 0.0, 0.0], 0.30, 0xff0d0d, "O", false));
                s.atoms.push(atom([-0.76, 0.58, 0.0], 0.16, 0xffffff, "", false));
                s.atoms.push(atom([0.76, 0.58, 0.0], 0.16, 0xffffff, "", false));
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
                s.surfaces.push(ExportSurface {
                    group_id: 0,
                    pos: vec![[-1.4, -1.0, 0.8], [1.4, -1.0, 0.8], [0.0, 1.5, 0.8]],
                    // Flat normal [0,0,1] avoids subdivision so vertex 0 is exact center shading
                    nrm: vec![[0.0, 0.0, 1.0]; 3],
                    tri: vec![[0, 1, 2]],
                    colors: vec![0x2563eb],
                    opacity,
                    wireframe: false,
                    mesh_overlay: false,
                    dots: false,
                    flat_shading: false,
                    all_layers: false,
                    ambient: amb,
                    diffuse: diff,
                    specular: spec,
                    shininess: shin,
                    rim_strength: rim,
                    cel_bands: 0,
                    outline: false,
                    outline_width: 1.5,
                    outline_color: 0x1e293b,
                });
                format_eps(&s)
            };

        let parse_first_gmesh_rgb = |eps: &str| -> (f32, f32, f32) {
            let line = eps
                .lines()
                .find(|l| l.starts_with("  0 "))
                .expect("gmesh triangle line present");
            let toks: Vec<&str> = line.split_whitespace().collect();
            (
                toks[3].parse().unwrap(),
                toks[4].parse().unwrap(),
                toks[5].parse().unwrap(),
            )
        };

        let eps_glass = build_preset_eps(0.35, 0.80, 0.20, 0.55, 0.90, 72.0);
        let eps_satin = build_preset_eps(0.72, 0.15, 0.32, 0.68, 0.35, 12.0);
        let eps_classic = build_preset_eps(1.00, 0.00, 0.25, 0.75, 0.50, 40.0);

        let (rg, gg, _) = parse_first_gmesh_rgb(&eps_glass);
        let (rs, _, _) = parse_first_gmesh_rgb(&eps_satin);
        let (rc, _, _) = parse_first_gmesh_rgb(&eps_classic);

        assert!(
            rg > 0.60 && gg > 0.70,
            "Glass (opacity 0.35) over white must blend ~65% toward white: r={rg}, g={gg}"
        );
        assert!(
            rg > rs + 0.15 && rs > rc + 0.10,
            "Glass ({rg}) must be lighter than Satin ({rs}) which must be lighter than Classic ({rc})"
        );

        // Translucent presets must clip & re-emit interior behind-atoms and behind-cylinders
        assert!(
            eps_glass.matches(" atom\n").count() > 3 && eps_glass.matches(" cyl\n").count() > 4,
            "Glass must re-emit clipped pre-blended interior atoms and bonds"
        );
        assert!(
            eps_satin.matches(" atom\n").count() > 3 && eps_satin.matches(" cyl\n").count() > 4,
            "Satin must re-emit clipped pre-blended interior atoms and bonds"
        );
        assert_eq!(
            eps_classic.matches(" atom\n").count(),
            3,
            "Opaque Classic must not re-emit interior hidden atoms"
        );

        for doc in [&eps_glass, &eps_satin, &eps_classic] {
            let gsave_n = doc.split_whitespace().filter(|&w| w == "gsave").count();
            let grestore_n = doc.split_whitespace().filter(|&w| w == "grestore").count();
            assert_eq!(gsave_n, grestore_n, "gsave/grestore must stay balanced");
            let begin_n = doc.split_whitespace().filter(|&w| w == "begin").count();
            let end_n = doc.split_whitespace().filter(|&w| w == "end").count();
            assert_eq!(begin_n, end_n, "dict begin/end must stay balanced");
            assert!(!doc.contains("NaN") && !doc.contains("inf"));
        }
    }

    #[test]
    fn eps_soft_outline_emits_vector_silhouette_polylines() {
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
        let eps = format_eps(&s);
        assert!(
            eps.contains("0.1529 0.1529 0.1647 setrgbcolor 1.50 setlinewidth newpath")
                && eps.contains("closepath stroke"),
            "SoftOutline EPS must emit closed vector silhouette stroke: {eps}"
        );
    }

    #[test]
    fn eps_all_layers_batches_gmesh_composites_back_wall_and_tints_mesh_overlay_against_lobe() {
        let mut s = test_scene();
        // Back wall (z = -0.6, red) and front wall (z = +0.6, blue) in AllLayers mode with mesh_overlay = true
        s.surfaces.push(ExportSurface {
            group_id: 0,
            pos: vec![
                [-1.0, -1.0, -0.6],
                [1.0, -1.0, -0.6],
                [1.0, 1.0, -0.6],
                [-1.0, 1.0, -0.6],
            ],
            nrm: vec![[0.0, 0.0, 1.0]; 4],
            tri: vec![[0, 1, 2], [0, 2, 3]],
            colors: vec![0xdc2626],
            opacity: 0.55,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: true,
            ambient: 0.30,
            diffuse: 0.70,
            specular: 0.0,
            shininess: 16.0,
            rim_strength: 0.0,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        });
        s.surfaces.push(ExportSurface {
            group_id: 1,
            pos: vec![
                [-1.0, -1.0, 0.6],
                [1.0, -1.0, 0.6],
                [1.0, 1.0, 0.6],
                [-1.0, 1.0, 0.6],
            ],
            nrm: vec![[0.0, 0.0, 1.0]; 4],
            tri: vec![[0, 1, 2], [0, 2, 3]],
            colors: vec![0x2563eb],
            opacity: 0.55,
            wireframe: false,
            mesh_overlay: true,
            dots: false,
            flat_shading: false,
            all_layers: true,
            ambient: 0.30,
            diffuse: 0.70,
            specular: 0.0,
            shininess: 16.0,
            rim_strength: 0.0,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        });

        let eps = format_eps(&s);
        // 4 contiguous non-atom-interleaved AllLayers triangles (or 2 per wall) must batch into <= 2 gmesh blocks, not 4
        let gmesh_blocks = eps.matches("] gmesh\n").count();
        assert!(
            gmesh_blocks <= 2,
            "AllLayers quads must batch into <= 2 gmesh blocks instead of 1 per triangle, got {gmesh_blocks}"
        );

        // Front blue wall (opacity 0.55) composited over red back wall (opacity 0.55 over white)
        // must have much lower green channel (< 0.45) than if it erased the red wall and blended over pure white (> 0.60)!
        let gmesh_tris: Vec<&str> = eps.lines().filter(|l| l.starts_with("  0 ")).collect();
        assert_eq!(gmesh_tris.len(), 4);
        let front_toks: Vec<&str> = gmesh_tris[2].split_whitespace().collect();
        let front_g: f32 = front_toks[4].parse().unwrap();
        assert!(
            front_g < 0.48,
            "front AllLayers wall must composite over back red wall rather than pure white (got green={front_g})"
        );

        // mesh_overlay stroke (0.55 setlinewidth) over blue lobe must darken the lobe (r < 0.35), not blend with white bg (r > 0.60)
        let ov_line = eps
            .lines()
            .find(|l| l.contains("0.55 setlinewidth newpath"))
            .expect("mesh_overlay polyline present in EPS");
        let ov_r: f32 = ov_line.split_whitespace().next().unwrap().parse().unwrap();
        assert!(
            ov_r < 0.35,
            "mesh_overlay over blue lobe must tint against lobe color, not white background (got r={ov_r}): {ov_line}"
        );
    }

    #[test]
    fn eps_stacked_front_groups_apply_each_group_backdrop_once_using_frontmost_triangle() {
        let mut s = test_scene();
        // Pure white unlit behind-atom at z = -0.5 to verify emit_clipped_behind tint_acc as well
        let mut bg_atom = atom([0.0, 0.0, -0.5], 0.35, 0xffffff, "", false);
        bg_atom.unlit = true;
        s.atoms.push(bg_atom);
        // Group 0 (opacity 0.5): two overlapping triangles at screen center —
        // rear green triangle at z = 0.1 covered by front-most red triangle at z = 0.2.
        s.surfaces.push(ExportSurface {
            group_id: 0,
            pos: vec![[-1.2, -1.0, 0.1], [1.2, -1.0, 0.1], [0.0, 1.2, 0.1]],
            nrm: vec![[0.0, 0.0, 1.0]; 3],
            tri: vec![[0, 1, 2]],
            colors: vec![0x00ff00],
            opacity: 0.50,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 1.0,
            diffuse: 0.0,
            specular: 0.0,
            shininess: 16.0,
            rim_strength: 0.0,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        });
        s.surfaces.push(ExportSurface {
            group_id: 0,
            pos: vec![[-1.2, -1.0, 0.2], [1.2, -1.0, 0.2], [0.0, 1.2, 0.2]],
            nrm: vec![[0.0, 0.0, 1.0]; 3],
            tri: vec![[0, 1, 2]],
            colors: vec![0xff0000],
            opacity: 0.50,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 1.0,
            diffuse: 0.0,
            specular: 0.0,
            shininess: 16.0,
            rim_strength: 0.0,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        });
        // Group 1 (opacity 0.5): pure blue triangle at z = 0.8 overlapping Group 0
        s.surfaces.push(ExportSurface {
            group_id: 1,
            pos: vec![[-0.6, -0.5, 0.8], [0.6, -0.5, 0.8], [0.0, 0.6, 0.8]],
            nrm: vec![[0.0, 0.0, 1.0]; 3],
            tri: vec![[0, 1, 2]],
            colors: vec![0x0000ff],
            opacity: 0.50,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 1.0,
            diffuse: 0.0,
            specular: 0.0,
            shininess: 16.0,
            rim_strength: 0.0,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        });

        let eps = format_eps(&s);
        // Group 0 front-most red (0.5) over white -> [1.0, 0.5, 0.5].
        // Group 1 blue (0.5) over [1.0, 0.5, 0.5] -> [0.50, 0.25, 0.75].
        // (Buggy double-blend of Group 0 green+red gave [0.375, 0.375, 0.625] or [0.50, 0.125, 0.625]!)
        let gmesh_tris: Vec<&str> = eps.lines().filter(|l| l.starts_with("  0 ")).collect();
        assert_eq!(gmesh_tris.len(), 3);
        let g1_toks: Vec<&str> = gmesh_tris[2].split_whitespace().collect();
        let r: f32 = g1_toks[3].parse().unwrap();
        let g: f32 = g1_toks[4].parse().unwrap();
        let b: f32 = g1_toks[5].parse().unwrap();
        assert!(
            (r - 0.50).abs() < 0.02 && (g - 0.25).abs() < 0.02 && (b - 0.75).abs() < 0.02,
            "Group 1 must see Group 0's front-most red triangle applied once ([0.50, 0.25, 0.75]), got [{r:.4}, {g:.4}, {b:.4}]"
        );
        // Verify the white behind-atom replayed under Group 1's clip ALSO received [0.50, 0.25, 0.75]
        let last_atom_fill = eps
            .lines()
            .rfind(|l| l.contains("0 0 1 0 360 arc closepath fill"))
            .expect("replayed unlit behind-atom present");
        assert!(
            last_atom_fill.contains("0.5020 0.2510 0.7490 setrgbcolor")
                || last_atom_fill.contains("0.5020 0.2510 0.7529 setrgbcolor")
                || last_atom_fill.contains("0.4980 0.2510 0.7490 setrgbcolor"),
            "behind-atom replayed under Group 1 must also count Group 0 once via front-most red triangle: {last_atom_fill}"
        );
    }

    #[test]
    fn eps_all_layers_uniform_quad_does_not_double_blend_at_shared_vertices() {
        let mut s = test_scene();
        s.surfaces.push(ExportSurface {
            group_id: 0,
            pos: vec![
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [1.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
            ],
            nrm: vec![[0.0, 0.0, 1.0]; 4],
            tri: vec![[0, 1, 2], [0, 2, 3]],
            colors: vec![0x0000ff],
            opacity: 0.50,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: true,
            ambient: 1.0,
            diffuse: 0.0,
            specular: 0.0,
            shininess: 16.0,
            rim_strength: 0.0,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        });

        let eps = format_eps(&s);
        let gmesh_tris: Vec<&str> = eps.lines().filter(|l| l.starts_with("  0 ")).collect();
        assert_eq!(gmesh_tris.len(), 2);
        // Every vertex of both triangles in the uniform sheet must blend once: [0.50, 0.50, 1.00]
        for (ti, line) in gmesh_tris.iter().enumerate() {
            let toks: Vec<&str> = line.split_whitespace().collect();
            for vi in 0..3 {
                let r: f32 = toks[vi * 6 + 3].parse().unwrap();
                let g: f32 = toks[vi * 6 + 4].parse().unwrap();
                let b: f32 = toks[vi * 6 + 5].parse().unwrap();
                assert!(
                    (r - 0.50).abs() < 0.02 && (g - 0.50).abs() < 0.02 && (b - 1.00).abs() < 0.02,
                    "tri {ti} vert {vi} double-blended shared boundary: got [{r:.4}, {g:.4}, {b:.4}], expected [0.50, 0.50, 1.00]"
                );
            }
        }
    }

    #[test]
    fn eps_spatial_grid_scales_on_dense_all_layers_and_caps_backdrop_replays() {
        // 1. Dense AllLayers grid (3,200 triangles) must export quickly via 2D spatial lookup
        let mut dense = test_scene();
        let (nx, ny) = (40usize, 40usize);
        let mut pos = Vec::with_capacity((nx + 1) * (ny + 1));
        for iy in 0..=ny {
            for ix in 0..=nx {
                let x = -2.5 + 5.0 * (ix as f32 / nx as f32);
                let y = -2.0 + 4.0 * (iy as f32 / ny as f32);
                pos.push([x, y, 0.0]);
            }
        }
        let mut tri = Vec::with_capacity(nx * ny * 2);
        for iy in 0..ny {
            for ix in 0..nx {
                let i0 = (iy * (nx + 1) + ix) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + (nx + 1) as u32 + 1;
                let i3 = i0 + (nx + 1) as u32;
                tri.push([i0, i1, i2]);
                tri.push([i0, i2, i3]);
            }
        }
        dense.surfaces.push(ExportSurface {
            group_id: 0,
            nrm: vec![[0.0, 0.0, 1.0]; pos.len()],
            pos,
            tri,
            colors: vec![0x2563eb],
            opacity: 0.60,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: true,
            ambient: 0.30,
            diffuse: 0.70,
            specular: 0.0,
            shininess: 16.0,
            rim_strength: 0.0,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        });
        let t0 = std::time::Instant::now();
        let dense_eps = format_eps(&dense);
        assert!(dense_eps.ends_with("end\nshowpage\n%%EOF\n"));
        assert!(
            t0.elapsed().as_secs_f32() < 1.5,
            "spatial lookup should keep 3,200-tri AllLayers export sub-second, took {:?}",
            t0.elapsed()
        );

        // 2. Repeated backdrop replay budget must bound total replayed /atom calls under heavy overlap
        let mut heavy = test_scene();
        for i in 0..40 {
            let x = -0.3 + 0.015 * i as f32;
            heavy.atoms.push(atom([x, 0.0, -0.5], 0.5, 0xff0d0d, "", false));
        }
        heavy.surfaces.push(ExportSurface {
            group_id: 0,
            pos: vec![[-1.2, -1.0, 0.5], [1.2, -1.0, 0.5], [0.0, 1.2, 0.5]],
            nrm: vec![[0.0, 0.0, 1.0]; 3],
            // 900 overlapping triangles x 40 behind-atoms = 36,000 potential replays (> MAX_EPS_CLIP_REPLAYS)
            tri: vec![[0, 1, 2]; 900],
            colors: vec![0x3b82f6],
            opacity: 0.45,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            all_layers: false,
            ambient: 0.30,
            diffuse: 0.70,
            specular: 0.0,
            shininess: 16.0,
            rim_strength: 0.0,
            cel_bands: 0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
        });
        let heavy_eps = format_eps(&heavy);
        let atom_calls = heavy_eps.matches(" atom\n").count();
        assert_eq!(
            atom_calls,
            40 + MAX_EPS_CLIP_REPLAYS,
            "aggregate EPS clip replay cap must bound repeated /atom emissions to exact budget"
        );
        let gsave_n = heavy_eps.split_whitespace().filter(|&w| w == "gsave").count();
        let grestore_n = heavy_eps.split_whitespace().filter(|&w| w == "grestore").count();
        assert_eq!(gsave_n, grestore_n);
    }
}
