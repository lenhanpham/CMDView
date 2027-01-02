//! Band-parallel pure-CPU renderer consuming backend-agnostic `SceneFrame` descriptions.

use super::cpu_shading::{
    apply_fxaa_par, apply_post_fx_par, CpuLightContext, PerspectiveProj,
};
use super::material::QualityPreset;
use super::mesh_raster::{bin_surface_triangles, MeshMaterial, OutlineSpec, ShininessLut};
use super::scene::{AtomRadiusStyle, BondKind, SceneFrame};
use super::{
    band_row_ranges, prepare_text_on_ball, recommended_bands, AtomPbrSpec, Canvas, CylPbrSpec,
    PreparedLabel,
};
use crate::chem::{dot, len, sub};

#[derive(Clone, Copy)]
struct CylCmd {
    a: [f32; 3],
    b: [f32; 3],
    width: f32,
    z_scale: f32,
    ca: u32,
    cb: u32,
    y_min: i32,
    y_max: i32,
    a_world: [f32; 3],
    b_world: [f32; 3],
    r_world: f32,
    mat_id: u16,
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
    band_tris: Vec<Vec<u32>>,
    lut: ShininessLut,
    surf_idx: usize,
    opaque_sid: u16,
    trans_sid: u16,
}

/// Reusable per-frame scratch buffers owned by the CPU backend (zero steady-state allocations).
#[derive(Default)]
pub(crate) struct CpuScratch {
    projected: Vec<(f32, f32, f32, f32)>,
    r_world: Vec<f32>,
    z_scale: Vec<f32>,
    atom_order: Vec<usize>,
    bond_order: Vec<usize>,
    cyl_cmds: Vec<CylCmd>,
    fxaa_src: Vec<u32>,
}

#[inline]
fn lerp_pos(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Rasterize `frame` into `canvas` using deterministic horizontal band parallelism.
pub(crate) fn draw_frame(canvas: &mut Canvas<'_>, frame: &SceneFrame<'_>, scratch: &mut CpuScratch) {
    draw_frame_ex(canvas, frame, scratch, true);
}

/// Rasterize `frame` into `canvas`, optionally skipping single-sample contour FXAA (e.g. during
/// half-res interactive drag or `2x2` idle supersampling).
pub(crate) fn draw_frame_ex(
    canvas: &mut Canvas<'_>,
    frame: &SceneFrame<'_>,
    scratch: &mut CpuScratch,
    allow_fxaa: bool,
) {
    let (w, h) = (canvas.w as f32, canvas.h as f32);
    let cam = frame.camera;
    let ratio = cam.ratio;
    let rot = cam.rot;
    let (k, pan_x, pan_y) = cam.ortho_params();
    let inv_k = if k > 1e-5 { 1.0 / k } else { 1.0 };
    let half_w = w * 0.5 + pan_x;
    let half_h = h * 0.5 + pan_y;
    let persp = PerspectiveProj::from_camera(&cam);
    let light_ctx = CpuLightContext::from_frame(frame);

    // 1. Project atoms into reused scratch buffer
    let atoms = frame.atoms;
    scratch.projected.clear();
    scratch.projected.reserve(atoms.len());
    scratch.r_world.clear();
    scratch.r_world.reserve(atoms.len());
    scratch.z_scale.clear();
    scratch.z_scale.reserve(atoms.len());
    for a in atoms {
        let v = [dot(rot[0], a.pos), dot(rot[1], a.pos), dot(rot[2], a.pos)];
        let k_eff = persp.map_or(k, |p| p.k_at(k, v[2]));
        let (r, rw) = match frame.atom_style {
            AtomRadiusStyle::BallAndStick => {
                let rw = a.cov * 0.4;
                (k_eff * rw, rw)
            }
            AtomRadiusStyle::Sphere => (k_eff * a.vdw, a.vdw),
            AtomRadiusStyle::Stick => {
                let r = (k_eff * 0.08).max(0.5 * ratio);
                (r, r / k_eff.max(1e-4))
            }
        };
        scratch
            .projected
            .push((half_w + v[0] * k_eff, half_h - v[1] * k_eff, v[2] * k, r));
        scratch.r_world.push(rw);
        scratch
            .z_scale
            .push(if k_eff > 1e-5 { k / k_eff } else { 1.0 });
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
        let pad_bond = (k * 0.55 + 2.0).max(4.0);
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

        let bond_mat_id = light_ctx.bond_mat_id;
        let mut push_cyl = |a: [f32; 3],
                            b: [f32; 3],
                            width: f32,
                            z_scale: f32,
                            ca: u32,
                            cb: u32,
                            a_world: [f32; 3],
                            b_world: [f32; 3],
                            r_world: f32| {
            let reach = width * 0.5 + 1.0;
            let y_min = ((a[1].min(b[1]) - reach) as i32).max(0);
            let y_max = ((a[1].max(b[1]) + reach + 1.0) as i32).min(canvas.h);
            if y_min < y_max && a[0].max(b[0]) + reach >= 0.0 && a[0].min(b[0]) - reach < w {
                scratch.cyl_cmds.push(CylCmd {
                    a,
                    b,
                    width,
                    z_scale,
                    ca,
                    cb,
                    y_min,
                    y_max,
                    a_world,
                    b_world,
                    r_world,
                    mat_id: bond_mat_id,
                });
            }
        };

        for &n in &scratch.bond_order {
            let bond = &frame.bonds[n];
            let (ia, ib) = (bond.a as usize, bond.b as usize);
            let (va, vb) = (scratch.projected[ia], scratch.projected[ib]);
            let (pa_w, pb_w) = (atoms[ia].pos, atoms[ib].pos);
            let (ca, cb) = (atoms[ia].color, atoms[ib].color);
            let (dx, dy, dz) = (vb.0 - va.0, vb.1 - va.1, vb.2 - va.2);
            let k_mid = persp.map_or(k, |p| {
                0.5 * (p.k_at(k, va.2 * inv_k) + p.k_at(k, vb.2 * inv_k))
            });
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
                        va.0 + dx * t + nx * off * k_mid,
                        va.1 + dy * t + ny * off * k_mid,
                        va.2 + dz * t,
                    ]
                };
                let w_px = (k_mid * width).max(1.0);
                let rw = 0.5 * w_px / k_mid.max(1e-4);
                let zs = if k_mid > 1e-5 { k / k_mid } else { 1.0 };
                push_cyl(
                    p(from),
                    p(to),
                    w_px,
                    zs,
                    c0,
                    c1,
                    lerp_pos(pa_w, pb_w, from),
                    lerp_pos(pa_w, pb_w, to),
                    rw,
                );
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
        let mut push_arrow =
            |a: [f32; 3], b: [f32; 3], width: f32, a_world: [f32; 3], b_world: [f32; 3], k_m: f32| {
                let reach = width * 0.5 + 1.0;
                let y_min = ((a[1].min(b[1]) - reach) as i32).max(0);
                let y_max = ((a[1].max(b[1]) + reach + 1.0) as i32).min(canvas.h);
                if y_min < y_max && a[0].max(b[0]) + reach >= 0.0 && a[0].min(b[0]) - reach < w {
                    scratch.cyl_cmds.push(CylCmd {
                        a,
                        b,
                        width,
                        z_scale: if k_m > 1e-5 { k / k_m } else { 1.0 },
                        ca: arrows.color,
                        cb: arrows.color,
                        y_min,
                        y_max,
                        a_world,
                        b_world,
                        r_world: 0.5 * width / k_m.max(1e-4),
                        mat_id: 0,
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
            let aw = atoms[i].pos;
            let tw = [
                aw[0] + d[0] * arrows.scale,
                aw[1] + d[1] * arrows.scale,
                aw[2] + d[2] * arrows.scale,
            ];
            let v_tip = [dot(rot[0], tw), dot(rot[1], tw), dot(rot[2], tw)];
            let k_start = persp.map_or(k, |p| p.k_at(k, va.2 * inv_k));
            let k_tip = persp.map_or(k, |p| p.k_at(k, v_tip[2]));
            let k_m = 0.5 * (k_start + k_tip);
            let shaft_w = (k_m * 0.075).max(1.8 * ratio);
            let head_w = (k_tip * 0.065).max(1.5 * ratio);
            let start = [va.0, va.1, va.2];
            let tip = [half_w + v_tip[0] * k_tip, half_h - v_tip[1] * k_tip, v_tip[2] * k];
            let (vx, vy, vz) = (tip[0] - start[0], tip[1] - start[1], tip[2] - start[2]);
            push_arrow(start, tip, shaft_w, aw, tw, k_m);
            let l2 = vx.hypot(vy);
            if l2 > 1e-2 {
                let (ux, uy) = (vx / l2, vy / l2);
                let (px_v, py_v) = (-uy, ux);
                let back_len = (0.22 * k_tip).min(l2 * 0.45);
                let side_len = back_len * 0.48;
                let back_z = vz * (back_len / l2.max(1e-3)).min(0.45);
                for sgn in [-1.0f32, 1.0] {
                    let barb = [
                        tip[0] - ux * back_len + px_v * side_len * sgn,
                        tip[1] - uy * back_len + py_v * side_len * sgn,
                        tip[2] - back_z,
                    ];
                    push_arrow(tip, barb, head_w, tw, tw, k_tip);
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
                AtomRadiusStyle::Stick => {
                    let k_eff = persp.map_or(k, |p| p.k_at(k, vz * inv_k));
                    k_eff * a.cov * 0.4
                }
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
            let k_eff = persp.map_or(k, |p| p.k_at(k, v[2]));
            corners[idx] = [half_w + v[0] * k_eff, half_h - v[1] * k_eff, v[2] * k];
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

    // 7. Determine band count and prepare volumetric surfaces
    let surface_tris: usize = frame.surfaces.iter().map(|sd| sd.tri.len()).sum();
    let workload = scratch.atom_order.len()
        + scratch.cyl_cmds.len()
        + surface_tris
        + prepared_labels.len() * 4;
    let n_bands = frame
        .bands_override
        .unwrap_or_else(|| recommended_bands(canvas.h, workload));
    let band_ranges = band_row_ranges(canvas.h, n_bands);

    let mut prepared_surfaces = Vec::with_capacity(frame.surfaces.len());
    let mut opaque_outlines = Vec::new();
    let mut trans_outlines = Vec::new();
    let mut has_opaque_tri = false;
    let mut has_trans_tri = false;
    let mut has_all_layers_tri = false;

    for (si, sd) in frame.surfaces.iter().enumerate() {
        if sd.pos.is_empty() && sd.tri.is_empty() {
            continue;
        }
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
            if sd.material.all_layers {
                has_all_layers_tri = true;
            }
            trans_outlines.push(OutlineSpec {
                enabled: sd.outline.enabled,
                width_px: sd.outline.width_px * ratio,
                color: sd.outline.color,
            });
            trans_sid = trans_outlines.len() as u16;
        }
        let mut pos_screen = vec![[0.0f32; 3]; sd.pos.len()];
        let mut nrm_view = vec![[0.0f32; 3]; sd.nrm.len()];
        if sd.pos.len() >= 2048 && n_bands > 1 {
            let workers = n_bands.min(8);
            let pos_chunk = sd.pos.len().div_ceil(workers).max(1);
            let nrm_chunk = sd.nrm.len().div_ceil(workers).max(1);
            std::thread::scope(|s| {
                for (src, dst) in sd.pos.chunks(pos_chunk).zip(pos_screen.chunks_mut(pos_chunk)) {
                    s.spawn(move || {
                        for (p, out) in src.iter().zip(dst.iter_mut()) {
                            let v = rot.map(|row| dot(row, *p));
                            let k_eff = persp.map_or(k, |pr| pr.k_at(k, v[2]));
                            *out = [half_w + v[0] * k_eff, half_h - v[1] * k_eff, v[2] * k];
                        }
                    });
                }
                for (src, dst) in sd.nrm.chunks(nrm_chunk).zip(nrm_view.chunks_mut(nrm_chunk)) {
                    s.spawn(move || {
                        for (n, out) in src.iter().zip(dst.iter_mut()) {
                            *out = rot.map(|row| dot(row, *n));
                        }
                    });
                }
            });
        } else {
            for (p, out) in sd.pos.iter().zip(pos_screen.iter_mut()) {
                let v = rot.map(|row| dot(row, *p));
                let k_eff = persp.map_or(k, |pr| pr.k_at(k, v[2]));
                *out = [half_w + v[0] * k_eff, half_h - v[1] * k_eff, v[2] * k];
            }
            for (n, out) in sd.nrm.iter().zip(nrm_view.iter_mut()) {
                *out = rot.map(|row| dot(row, *n));
            }
        }
        let band_tris = if is_opaque || is_trans {
            bin_surface_triangles(&pos_screen, sd.tri, canvas.w, canvas.h, &band_ranges)
        } else {
            Vec::new()
        };
        let lut = ShininessLut::new(sd.material.specular, sd.material.shininess);
        prepared_surfaces.push(PreparedSurface {
            pos_screen,
            nrm_view,
            band_tris,
            lut,
            surf_idx: si,
            opaque_sid,
            trans_sid,
        });
    }

    let outlined = frame.atom_style != AtomRadiusStyle::Stick;
    let projected = &scratch.projected;
    let r_world = &scratch.r_world;
    let z_scale = &scratch.z_scale;
    let atom_order = &scratch.atom_order;
    let cyl_cmds = &scratch.cyl_cmds;
    let surfaces = frame.surfaces;
    let use_atom_pbr = light_ctx.use_pbr;
    let surf_light = light_ctx.surface_use_rig.then_some(&light_ctx);

    if has_opaque_tri {
        canvas.buf.reset_surface_with_oit(false);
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
            let pbr = use_atom_pbr.then_some(AtomPbrSpec {
                ctx: &light_ctx,
                mat_id: a.material_id,
                world_center: a.pos,
                r_world: r_world[i],
            });
            band.ball_shaded(x, y, z, r, z_scale[i], a.color, a.picked, outlined, ratio, pbr);
        }
        for cmd in cyl_cmds {
            if cmd.y_max <= band.y0 || cmd.y_min >= band.y1 {
                continue;
            }
            let pbr = use_atom_pbr.then_some(CylPbrSpec {
                ctx: &light_ctx,
                mat_id: cmd.mat_id,
                a_world: cmd.a_world,
                b_world: cmd.b_world,
                r_world: cmd.r_world,
            });
            band.cylinder_shaded(cmd.a, cmd.b, cmd.width, cmd.z_scale, cmd.ca, cmd.cb, pbr);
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
                band.draw_surface_dots_lit(
                    &ps.pos_screen,
                    &ps.nrm_view,
                    sd.colors,
                    (1.4 * ratio).max(1.0),
                    &mat,
                    surf_light,
                );
            } else if ps.opaque_sid != 0
                && let Some(binned) = ps.band_tris.get(band.band_idx)
            {
                let mat = MeshMaterial { surface_id: ps.opaque_sid, ..sd.material };
                band.draw_surface_mesh_binned(
                    &ps.pos_screen,
                    &ps.nrm_view,
                    sd.colors,
                    sd.tri,
                    binned,
                    &mat,
                    &ps.lut,
                    surf_light,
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
        canvas.buf.reset_surface_with_oit(has_all_layers_tri);
        canvas.par_bands(n_bands, |band| {
            for ps in &prepared_surfaces {
                if ps.trans_sid == 0 {
                    continue;
                }
                if let Some(binned) = ps.band_tris.get(band.band_idx) {
                    let sd = &surfaces[ps.surf_idx];
                    let mat = MeshMaterial { surface_id: ps.trans_sid, ..sd.material };
                    band.draw_surface_mesh_binned(
                        &ps.pos_screen,
                        &ps.nrm_view,
                        sd.colors,
                        sd.tri,
                        binned,
                        &mat,
                        &ps.lut,
                        surf_light,
                    );
                }
            }
        });
        canvas.apply_surface_outlines_par(&trans_outlines, (0.28 * k).max(6.0), true, n_bands);
        canvas.par_bands(n_bands, |band| {
            band.composite_surface_layer();
        });
    }

    // 11. PBR post-FX (depth AO, depth-cue fog toward exact background, global scene outlines)
    apply_post_fx_par(canvas, frame, k, n_bands);

    // 12. Contour-tracing FXAA 3.11 on 1x single-sample frames prior to 2D HUD overlays
    if allow_fxaa
        && frame.look.quality != QualityPreset::Performance
        && (!prepared_surfaces.is_empty() || use_atom_pbr)
    {
        apply_fxaa_par(canvas.px, &mut scratch.fxaa_src, canvas.w, canvas.h, n_bands);
    }
}

/// Fast nearest-neighbor integer upscale for interactive dynamic resolution.
#[allow(dead_code)]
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
