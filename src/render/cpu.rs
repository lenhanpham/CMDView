//! Band-parallel pure-CPU renderer consuming backend-agnostic `SceneFrame` descriptions.

use super::mesh_raster::{sort_surface_triangles, MeshMaterial, OutlineSpec};
use super::scene::{AtomRadiusStyle, BondKind, SceneFrame};
use super::{prepare_text_on_ball, recommended_bands, Canvas, PreparedLabel};
use crate::chem::{dot, len, sub};

#[derive(Clone, Copy)]
struct CylCmd {
    a: [f32; 3],
    b: [f32; 3],
    width: f32,
    ca: u32,
    cb: u32,
    y_min: i32,
    y_max: i32,
}

#[derive(Clone, Copy)]
struct LineCmd {
    a: [f32; 3],
    b: [f32; 3],
    width: f32,
    color: u32,
}

struct PreparedSurface {
    pos_screen: Vec<[f32; 3]>,
    nrm_view: Vec<[f32; 3]>,
    tri_order: Option<Vec<usize>>,
    surf_idx: usize,
    opaque_sid: u16,
    trans_sid: u16,
}

/// Reusable per-frame scratch buffers owned by the CPU backend (zero steady-state allocations).
#[derive(Default)]
pub(crate) struct CpuScratch {
    projected: Vec<(f32, f32, f32, f32)>,
    atom_order: Vec<usize>,
    bond_order: Vec<usize>,
    cyl_cmds: Vec<CylCmd>,
}

/// Rasterize `frame` into `canvas` using deterministic horizontal band parallelism.
pub(crate) fn draw_frame(canvas: &mut Canvas<'_>, frame: &SceneFrame<'_>, scratch: &mut CpuScratch) {
    let (w, h) = (canvas.w as f32, canvas.h as f32);
    let cam = frame.camera;
    let ratio = cam.ratio;
    let rot = cam.rot;
    let (k, pan_x, pan_y) = cam.ortho_params();
    let half_w = w * 0.5 + pan_x;
    let half_h = h * 0.5 + pan_y;

    // 1. Project atoms into reused scratch buffer
    let atoms = frame.atoms;
    scratch.projected.clear();
    scratch.projected.reserve(atoms.len());
    for a in atoms {
        let v = [dot(rot[0], a.pos), dot(rot[1], a.pos), dot(rot[2], a.pos)];
        let r = match frame.atom_style {
            AtomRadiusStyle::BallAndStick => k * a.cov * 0.4,
            AtomRadiusStyle::Sphere => k * a.vdw,
            AtomRadiusStyle::Stick => (k * 0.08).max(0.5 * ratio),
        };
        scratch
            .projected
            .push((half_w + v[0] * k, half_h - v[1] * k, v[2] * k, r));
    }

    // 2. Collect visible onscreen atoms and sort back-to-front
    scratch.atom_order.clear();
    for (i, a) in atoms.iter().enumerate() {
        if !a.visible {
            continue;
        }
        let (x, y, _, r) = scratch.projected[i];
        if x + r + 1.0 < 0.0 || x - r - 1.0 >= w || y + r + 1.0 < 0.0 || y - r - 1.0 >= h {
            continue;
        }
        scratch.atom_order.push(i);
    }
    scratch
        .atom_order
        .sort_by(|&a, &b| scratch.projected[a].2.total_cmp(&scratch.projected[b].2));

    // 3. Build bond cylinder commands
    scratch.cyl_cmds.clear();
    if frame.atom_style != AtomRadiusStyle::Sphere && !frame.bonds.is_empty() {
        scratch.bond_order.clear();
        let pad_bond = (k * 0.35 + 2.0).max(4.0);
        for (n, b) in frame.bonds.iter().enumerate() {
            let (ia, ib) = (b.a as usize, b.b as usize);
            if !atoms[ia].visible || !atoms[ib].visible {
                continue;
            }
            let (va, vb) = (scratch.projected[ia], scratch.projected[ib]);
            if va.0.max(vb.0) + pad_bond < 0.0
                || va.0.min(vb.0) - pad_bond >= w
                || va.1.max(vb.1) + pad_bond < 0.0
                || va.1.min(vb.1) - pad_bond >= h
            {
                continue;
            }
            if b.max_pbc_dist > 0.0 && len(sub(atoms[ia].pos, atoms[ib].pos)) > b.max_pbc_dist {
                continue;
            }
            scratch.bond_order.push(n);
        }
        scratch.bond_order.sort_by(|&m, &n| {
            let bm = &frame.bonds[m];
            let bn = &frame.bonds[n];
            let zm = scratch.projected[bm.a as usize].2 + scratch.projected[bm.b as usize].2;
            let zn = scratch.projected[bn.a as usize].2 + scratch.projected[bn.b as usize].2;
            zm.total_cmp(&zn)
        });

        let mut push_cyl = |a: [f32; 3], b: [f32; 3], width: f32, ca: u32, cb: u32| {
            let reach = width * 0.5 + 1.0;
            let y_min = ((a[1].min(b[1]) - reach) as i32).max(0);
            let y_max = ((a[1].max(b[1]) + reach + 1.0) as i32).min(canvas.h);
            if y_min < y_max && a[0].max(b[0]) + reach >= 0.0 && a[0].min(b[0]) - reach < w {
                scratch.cyl_cmds.push(CylCmd {
                    a,
                    b,
                    width,
                    ca,
                    cb,
                    y_min,
                    y_max,
                });
            }
        };

        for &n in &scratch.bond_order {
            let bond = &frame.bonds[n];
            let (ia, ib) = (bond.a as usize, bond.b as usize);
            let (va, vb) = (scratch.projected[ia], scratch.projected[ib]);
            let (ca, cb) = (atoms[ia].color, atoms[ib].color);
            let (dx, dy, dz) = (vb.0 - va.0, vb.1 - va.1, vb.2 - va.2);
            let side = [
                dot(rot[0], bond.side),
                dot(rot[1], bond.side),
                dot(rot[2], bond.side),
            ];
            let l = dx.hypot(dy);
            let (mut nx, mut ny) = if l > 1e-3 {
                (-dy / l, dx / l)
            } else {
                let sl = side[0].hypot(side[1]);
                if sl > 1e-3 {
                    (side[0] / sl, -side[1] / sl)
                } else {
                    (1.0, 0.0)
                }
            };
            if nx * side[0] - ny * side[1] < 0.0 {
                (nx, ny) = (-nx, -ny);
            }
            let mut stroke = |off: f32, width: f32, from: f32, to: f32, c0: u32, c1: u32| {
                let p = |t: f32| {
                    [
                        va.0 + dx * t + nx * off * k,
                        va.1 + dy * t + ny * off * k,
                        va.2 + dz * t,
                    ]
                };
                push_cyl(p(from), p(to), (k * width).max(1.0), c0, c1);
            };
            match bond.kind {
                BondKind::Dative => {
                    const DASHES: [(f32, f32); 7] = [
                        (0.03, 0.11),
                        (0.17, 0.25),
                        (0.31, 0.39),
                        (0.46, 0.54),
                        (0.61, 0.69),
                        (0.75, 0.83),
                        (0.89, 0.97),
                    ];
                    for (from, to) in DASHES {
                        let (c0, c1) = if to <= 0.5 {
                            (ca, ca)
                        } else if from >= 0.5 {
                            (cb, cb)
                        } else {
                            (ca, cb)
                        };
                        stroke(0.0, 0.11, from, to, c0, c1);
                    }
                }
                BondKind::Aromatic => {
                    stroke(0.0, 0.13, 0.0, 1.0, ca, cb);
                    stroke(0.2, 0.06, 0.125, 0.275, ca, ca);
                    stroke(0.2, 0.06, 0.4, 0.6, ca, cb);
                    stroke(0.2, 0.06, 0.725, 0.875, cb, cb);
                }
                BondKind::Solid(2) => {
                    for off in [-0.1, 0.1] {
                        stroke(off, 0.085, 0.0, 1.0, ca, cb);
                    }
                }
                BondKind::Solid(3) => {
                    for off in [-0.15, 0.0, 0.15] {
                        stroke(off, 0.075, 0.0, 1.0, ca, cb);
                    }
                }
                BondKind::Solid(_) => stroke(0.0, 0.16, 0.0, 1.0, ca, cb),
            }
        }
    }

    // 4. Append vibrational displacement arrows
    if let Some(arrows) = frame.arrows {
        let shaft_w = (k * 0.075).max(1.8 * ratio);
        let head_w = (k * 0.065).max(1.5 * ratio);
        let mut push_arrow = |a: [f32; 3], b: [f32; 3], width: f32| {
            let reach = width * 0.5 + 1.0;
            let y_min = ((a[1].min(b[1]) - reach) as i32).max(0);
            let y_max = ((a[1].max(b[1]) + reach + 1.0) as i32).min(canvas.h);
            if y_min < y_max && a[0].max(b[0]) + reach >= 0.0 && a[0].min(b[0]) - reach < w {
                scratch.cyl_cmds.push(CylCmd {
                    a,
                    b,
                    width,
                    ca: arrows.color,
                    cb: arrows.color,
                    y_min,
                    y_max,
                });
            }
        };
        for (i, d) in arrows.disp.iter().enumerate() {
            if i >= scratch.projected.len() || !atoms[i].visible {
                continue;
            }
            if len(*d) < 0.08 {
                continue;
            }
            let va = scratch.projected[i];
            let rv = [dot(rot[0], *d), dot(rot[1], *d), dot(rot[2], *d)];
            let len_px = arrows.scale * k;
            let (vx, vy, vz) = (rv[0] * len_px, -rv[1] * len_px, rv[2] * len_px);
            let start = [va.0, va.1, va.2];
            let tip = [va.0 + vx, va.1 + vy, va.2 + vz];
            push_arrow(start, tip, shaft_w);
            let l2 = vx.hypot(vy);
            if l2 > 1e-2 {
                let (ux, uy) = (vx / l2, vy / l2);
                let (px_v, py_v) = (-uy, ux);
                let back_len = (0.22 * k).min(l2 * 0.45);
                let side_len = back_len * 0.48;
                let back_z = vz * (back_len / l2.max(1e-3)).min(0.45);
                for sgn in [-1.0f32, 1.0] {
                    let barb = [
                        tip[0] - ux * back_len + px_v * side_len * sgn,
                        tip[1] - uy * back_len + py_v * side_len * sgn,
                        tip[2] - back_z,
                    ];
                    push_arrow(tip, barb, head_w);
                }
            }
        }
    }

    // 5. Pre-layout atom labels once on the main thread (avoids FontEngine mutex contention)
    let mut prepared_labels: Vec<PreparedLabel> = Vec::new();
    if let Some(labels) = frame.labels {
        for &i in &scratch.atom_order {
            let a = &atoms[i];
            if a.is_h {
                continue;
            }
            let Some(text) = labels.texts.get(i) else {
                continue;
            };
            if text.is_empty() {
                continue;
            }
            let (vx, vy, vz, vr) = scratch.projected[i];
            let label_r = match frame.atom_style {
                AtomRadiusStyle::BallAndStick | AtomRadiusStyle::Sphere => vr,
                AtomRadiusStyle::Stick => k * a.cov * 0.4,
            };
            if let Some(lbl) = prepare_text_on_ball(text, a.text_color, label_r, vx, vy, vz, vr) {
                prepared_labels.push(lbl);
            }
        }
    }

    // 6. Unit cell 12 edges
    let mut cell_lines: Vec<LineCmd> = Vec::new();
    if let Some(world_corners) = frame.cell_corners {
        let mut corners = [[0.0f32; 3]; 8];
        for (idx, world) in world_corners.iter().enumerate() {
            let v = [dot(rot[0], *world), dot(rot[1], *world), dot(rot[2], *world)];
            corners[idx] = [half_w + v[0] * k, half_h - v[1] * k, v[2] * k];
        }
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
            (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
        ];
        let edge_w = (1.5 * ratio).max(1.2);
        for (a, b) in EDGES {
            cell_lines.push(LineCmd {
                a: corners[a],
                b: corners[b],
                width: edge_w,
                color: 0x64748b,
            });
        }
    }

    // 7. Prepare volumetric surfaces
    let mut prepared_surfaces = Vec::with_capacity(frame.surfaces.len());
    let mut opaque_outlines = Vec::new();
    let mut trans_outlines = Vec::new();
    let mut has_opaque_tri = false;
    let mut has_trans_tri = false;
    let mut surface_tris = 0usize;

    for (si, sd) in frame.surfaces.iter().enumerate() {
        if sd.pos.is_empty() && sd.tri.is_empty() {
            continue;
        }
        surface_tris += sd.tri.len();
        let is_opaque = !sd.wireframe && !sd.dots && sd.material.opacity >= 0.995;
        let is_trans = !sd.wireframe && !sd.dots && sd.material.opacity < 0.995;
        let mut opaque_sid = 0u16;
        let mut trans_sid = 0u16;
        if is_opaque {
            has_opaque_tri = true;
            opaque_outlines.push(OutlineSpec {
                enabled: sd.outline.enabled,
                width_px: sd.outline.width_px * ratio,
                color: sd.outline.color,
            });
            opaque_sid = opaque_outlines.len() as u16;
        } else if is_trans {
            has_trans_tri = true;
            trans_outlines.push(OutlineSpec {
                enabled: sd.outline.enabled,
                width_px: sd.outline.width_px * ratio,
                color: sd.outline.color,
            });
            trans_sid = trans_outlines.len() as u16;
        }
        let mut pos_screen = Vec::with_capacity(sd.pos.len());
        for p in sd.pos {
            let v = rot.map(|row| dot(row, *p));
            pos_screen.push([w * 0.5 + pan_x + v[0] * k, h * 0.5 + pan_y - v[1] * k, v[2] * k]);
        }
        let mut nrm_view = Vec::with_capacity(sd.nrm.len());
        for n in sd.nrm {
            nrm_view.push(rot.map(|row| dot(row, *n)));
        }
        let tri_order = (is_trans && sd.material.all_layers)
            .then(|| sort_surface_triangles(&pos_screen, sd.tri));
        prepared_surfaces.push(PreparedSurface {
            pos_screen,
            nrm_view,
            tri_order,
            surf_idx: si,
            opaque_sid,
            trans_sid,
        });
    }

    let workload = scratch.atom_order.len()
        + scratch.cyl_cmds.len()
        + surface_tris
        + prepared_labels.len() * 4;
    let n_bands = frame
        .bands_override
        .unwrap_or_else(|| recommended_bands(canvas.h, workload));

    let outlined = frame.atom_style != AtomRadiusStyle::Stick;
    let projected = &scratch.projected;
    let atom_order = &scratch.atom_order;
    let cyl_cmds = &scratch.cyl_cmds;
    let surfaces = frame.surfaces;

    if has_opaque_tri {
        canvas.buf.reset_surface();
    }

    // 8. Pass 1: parallel horizontal bands (atoms, bonds, arrows, labels, cell, opaque/wire/dot surfaces, resolve)
    canvas.par_bands(n_bands, |band| {
        let y0_f = band.y0 as f32;
        let y1_f = band.y1 as f32;
        for &i in atom_order {
            let (x, y, z, r) = projected[i];
            if y + r + 2.0 <= y0_f || y - r - 1.0 >= y1_f {
                continue;
            }
            let a = &atoms[i];
            band.ball(x, y, z, r, a.color, a.picked, outlined, ratio);
        }
        for cmd in cyl_cmds {
            if cmd.y_max <= band.y0 || cmd.y_min >= band.y1 {
                continue;
            }
            band.cylinder(cmd.a, cmd.b, cmd.width, cmd.ca, cmd.cb);
        }
        for lbl in &prepared_labels {
            band.draw_prepared_label(lbl);
        }
        for ln in &cell_lines {
            band.line_3d(ln.a, ln.b, ln.width, ln.color);
        }
        for ps in &prepared_surfaces {
            let sd = &surfaces[ps.surf_idx];
            if sd.wireframe {
                band.draw_surface_wireframe(&ps.pos_screen, sd.colors, sd.tri, (1.1 * ratio).max(0.9));
            } else if sd.dots {
                let mat = MeshMaterial { surface_id: 0, ..sd.material };
                band.draw_surface_dots(
                    &ps.pos_screen,
                    &ps.nrm_view,
                    sd.colors,
                    (1.4 * ratio).max(1.0),
                    &mat,
                );
            } else if ps.opaque_sid != 0 {
                let mat = MeshMaterial { surface_id: ps.opaque_sid, ..sd.material };
                band.draw_surface_mesh_ordered(
                    &ps.pos_screen,
                    &ps.nrm_view,
                    sd.colors,
                    sd.tri,
                    None,
                    &mat,
                );
            }
        }
        band.resolve();
    });

    // 9. Opaque surface outlines
    if has_opaque_tri {
        canvas.apply_surface_outlines_par(&opaque_outlines, (0.28 * k).max(6.0), false, n_bands);
    }

    // 10. Pass 2: transparent surfaces + outlines + parallel composite
    if has_trans_tri {
        canvas.buf.reset_surface();
        canvas.par_bands(n_bands, |band| {
            for ps in &prepared_surfaces {
                if ps.trans_sid == 0 {
                    continue;
                }
                let sd = &surfaces[ps.surf_idx];
                let mat = MeshMaterial { surface_id: ps.trans_sid, ..sd.material };
                band.draw_surface_mesh_ordered(
                    &ps.pos_screen,
                    &ps.nrm_view,
                    sd.colors,
                    sd.tri,
                    ps.tri_order.as_deref(),
                    &mat,
                );
            }
        });
        canvas.apply_surface_outlines_par(&trans_outlines, (0.28 * k).max(6.0), true, n_bands);
        canvas.par_bands(n_bands, |band| {
            band.composite_surface_layer();
        });
    }
}

/// Fast nearest-neighbor integer upscale for interactive dynamic resolution.
pub(crate) fn upscale_nearest(src: &[u32], sw: i32, sh: i32, dst: &mut [u32], dw: i32, dh: i32) {
    if sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 {
        return;
    }
    let sw_us = sw as usize;
    let dw_us = dw as usize;
    let sh_us = sh as usize;
    let dh_us = dh as usize;
    for dy in 0..dh_us {
        let sy = (dy * sh_us) / dh_us;
        let src_row = &src[sy * sw_us..(sy + 1) * sw_us];
        let dst_row = &mut dst[dy * dw_us..(dy + 1) * dw_us];
        for (dx, out) in dst_row.iter_mut().enumerate() {
            let sx = (dx * sw_us) / dw_us;
            *out = src_row[sx];
        }
    }
}
