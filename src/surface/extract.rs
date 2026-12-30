//! Surface Nets isosurface extraction with gradient normals, multi-slab threading,
//! seamless periodic wrap-around for crystal grids, and trilinear scalar field mapping.

use crate::chem::grid::{ScalarGrid, ANG_TO_BOHR, BOHR_TO_ANG};
use crate::surface::{LobeMode, SurfaceMesh};

const CELL_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

const CORNER_OFFSETS: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
];

type SlabVertex = (usize, [f32; 3], [f32; 3]);

/// Extract positive and/or negative isosurface lobes according to `lobe_mode`.
#[cfg(test)]
pub(crate) fn extract_surface_meshes(
    grid: &ScalarGrid,
    iso: f32,
    lobe_mode: LobeMode,
    mol_origin_ang: [f32; 3],
) -> Vec<SurfaceMesh> {
    extract_surface_meshes_cancelable(grid, iso, lobe_mode, mol_origin_ang, &|| false)
        .unwrap_or_default()
}

/// Extract positive and/or negative isosurface lobes, checking `is_cancelled` between extraction
/// passes, between lobes, and across x-slabs so superseded builds exit promptly.
pub(crate) fn extract_surface_meshes_cancelable(
    grid: &ScalarGrid,
    iso: f32,
    lobe_mode: LobeMode,
    mol_origin_ang: [f32; 3],
    is_cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<Vec<SurfaceMesh>> {
    let iso = iso.abs().max(1e-7);
    let mut out = Vec::with_capacity(2);
    if matches!(lobe_mode, LobeMode::Both | LobeMode::PositiveOnly) && grid.max_val >= iso {
        if is_cancelled() {
            return None;
        }
        let m = extract_lobe_cancelable(grid, iso, 1, mol_origin_ang, is_cancelled)?;
        if !m.is_empty() {
            out.push(m);
        }
    }
    if matches!(lobe_mode, LobeMode::Both | LobeMode::NegativeOnly) && grid.min_val <= -iso {
        if is_cancelled() {
            return None;
        }
        let m = extract_lobe_cancelable(grid, iso, -1, mol_origin_ang, is_cancelled)?;
        if !m.is_empty() {
            out.push(m);
        }
    }
    Some(out)
}

/// Extract a single isosurface lobe using dual Surface Nets:
/// `sign = +1` extracts `f >= +iso`, `sign = -1` extracts `f <= -iso`.
/// For `grid.periodic == true`, pads by one periodic cell along each positive axis so
/// every crossing edge on the 3-torus is emitted exactly once with zero boundary seam.
#[allow(dead_code)]
pub(crate) fn extract_lobe(
    grid: &ScalarGrid,
    iso: f32,
    sign: i8,
    mol_origin_ang: [f32; 3],
) -> SurfaceMesh {
    extract_lobe_cancelable(grid, iso, sign, mol_origin_ang, &|| false).unwrap_or_default()
}

fn extract_lobe_cancelable(
    grid: &ScalarGrid,
    iso: f32,
    sign: i8,
    mol_origin_ang: [f32; 3],
    is_cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<SurfaceMesh> {
    if is_cancelled() {
        return None;
    }
    let [nx, ny, nz] = grid.dims;
    if nx < 2 || ny < 2 || nz < 2 {
        return Some(SurfaceMesh {
            sign,
            ..SurfaceMesh::default()
        });
    }
    let periodic = grid.periodic;
    let cx = if periodic { nx + 1 } else { nx - 1 };
    let cy = if periodic { ny + 1 } else { ny - 1 };
    let cz = if periodic { nz + 1 } else { nz - 1 };

    let inv_t = grid.inv_transpose_axes().unwrap_or([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]);
    let det = {
        let a = grid.axes[0];
        let b = grid.axes[1];
        let c = grid.axes[2];
        a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
    };
    let left_handed = det < 0.0;
    let sign_f = sign as f32;
    let origin_ang = [
        mol_origin_ang[0] as f64,
        mol_origin_ang[1] as f64,
        mol_origin_ang[2] as f64,
    ];

    // Pass 1: find active cells & compute dual vertices (parallelized across x-slabs for large grids)
    let n_threads = if cx * cy * cz >= 32_768 {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(1)
            .min(cx)
    } else {
        1
    };

    let slab_results: Option<Vec<Vec<SlabVertex>>> = if n_threads <= 1 {
        extract_vertices_slab(
            grid,
            0..cx,
            [cy, cz],
            iso,
            sign_f,
            &inv_t,
            origin_ang,
            is_cancelled,
        )
        .map(|s| vec![s])
    } else {
        let chunk = cx.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let i0 = t * chunk;
                let i1 = (i0 + chunk).min(cx);
                if i0 >= i1 {
                    continue;
                }
                handles.push(s.spawn(move || {
                    extract_vertices_slab(
                        grid,
                        i0..i1,
                        [cy, cz],
                        iso,
                        sign_f,
                        &inv_t,
                        origin_ang,
                        is_cancelled,
                    )
                }));
            }
            let mut collected = Vec::with_capacity(handles.len());
            for h in handles {
                collected.push(h.join().ok()??);
            }
            Some(collected)
        })
    };

    let slab_results = slab_results?;
    if is_cancelled() {
        return None;
    }

    let total_verts: usize = slab_results.iter().map(Vec::len).sum();
    if total_verts == 0 {
        return Some(SurfaceMesh {
            sign,
            ..SurfaceMesh::default()
        });
    }

    let mut cell_to_vert = vec![u32::MAX; cx * cy * cz];
    let mut pos = Vec::with_capacity(total_verts);
    let mut nrm = Vec::with_capacity(total_verts);
    for slab in slab_results {
        for (cell_id, p, n) in slab {
            let vid = pos.len() as u32;
            cell_to_vert[cell_id] = vid;
            pos.push(p);
            nrm.push(n);
        }
    }

    // Pass 2: emit quads for each interior crossing edge (X, Y, Z)
    let cell_idx = |i: usize, j: usize, k: usize| (i * cy + j) * cz + k;
    let eval = |i: usize, j: usize, k: usize| -> f32 {
        let v = if periodic {
            grid.value(i % nx, j % ny, k % nz)
        } else {
            grid.value(i, j, k)
        };
        sign_f * v - iso
    };
    let mut tri = Vec::with_capacity(total_verts * 2);

    let mut push_quad = |a: u32, b: u32, c: u32, d: u32, flip: bool| {
        if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
            return;
        }
        let (v0, v1, v2, v3) = if flip { (a, d, c, b) } else { (a, b, c, d) };
        let d02 = dist2(pos[v0 as usize], pos[v2 as usize]);
        let d13 = dist2(pos[v1 as usize], pos[v3 as usize]);
        if d02 <= d13 {
            tri.push([v0, v1, v2]);
            tri.push([v0, v2, v3]);
        } else {
            tri.push([v0, v1, v3]);
            tri.push([v1, v2, v3]);
        }
    };

    // For periodic grids, edge loops emit exactly one periodic copy of each torus edge:
    // X-edges: i in 0..nx, j in 1..=ny, k in 1..=nz (note cy = ny+1 so 1..cy is 1..=ny)
    // Y-edges: i in 1..=nx, j in 0..ny, k in 1..=nz
    // Z-edges: i in 1..=nx, j in 1..=ny, k in 0..nz
    let x_edge_i_end = if periodic { nx } else { cx };
    let y_edge_j_end = if periodic { ny } else { cy };
    let z_edge_k_end = if periodic { nz } else { cz };

    // X-edges: (i, j, k) -> (i+1, j, k)
    for i in 0..x_edge_i_end {
        if is_cancelled() {
            return None;
        }
        for j in 1..cy {
            for k in 1..cz {
                let c2 = cell_to_vert[cell_idx(i, j, k)];
                if c2 == u32::MAX {
                    continue;
                }
                let s0 = eval(i, j, k);
                let s1 = eval(i + 1, j, k);
                let in0 = s0 >= 0.0;
                let in1 = s1 >= 0.0;
                if in0 == in1 {
                    continue;
                }
                let c0 = cell_to_vert[cell_idx(i, j - 1, k - 1)];
                let c1 = cell_to_vert[cell_idx(i, j, k - 1)];
                let c3 = cell_to_vert[cell_idx(i, j - 1, k)];
                let flip = (!in0) ^ left_handed;
                push_quad(c0, c1, c2, c3, flip);
            }
        }
    }

    // Y-edges: (i, j, k) -> (i, j+1, k)
    for i in 1..cx {
        if is_cancelled() {
            return None;
        }
        for j in 0..y_edge_j_end {
            for k in 1..cz {
                let c2 = cell_to_vert[cell_idx(i, j, k)];
                if c2 == u32::MAX {
                    continue;
                }
                let s0 = eval(i, j, k);
                let s1 = eval(i, j + 1, k);
                let in0 = s0 >= 0.0;
                let in1 = s1 >= 0.0;
                if in0 == in1 {
                    continue;
                }
                let c0 = cell_to_vert[cell_idx(i - 1, j, k - 1)];
                let c1 = cell_to_vert[cell_idx(i - 1, j, k)];
                let c3 = cell_to_vert[cell_idx(i, j, k - 1)];
                let flip = (!in0) ^ left_handed;
                push_quad(c0, c1, c2, c3, flip);
            }
        }
    }

    // Z-edges: (i, j, k) -> (i, j, k+1)
    for i in 1..cx {
        if is_cancelled() {
            return None;
        }
        for j in 1..cy {
            for k in 0..z_edge_k_end {
                let c2 = cell_to_vert[cell_idx(i, j, k)];
                if c2 == u32::MAX {
                    continue;
                }
                let s0 = eval(i, j, k);
                let s1 = eval(i, j, k + 1);
                let in0 = s0 >= 0.0;
                let in1 = s1 >= 0.0;
                if in0 == in1 {
                    continue;
                }
                let c0 = cell_to_vert[cell_idx(i - 1, j - 1, k)];
                let c1 = cell_to_vert[cell_idx(i, j - 1, k)];
                let c3 = cell_to_vert[cell_idx(i - 1, j, k)];
                let flip = (!in0) ^ left_handed;
                push_quad(c0, c1, c2, c3, flip);
            }
        }
    }

    fix_zero_normals(&pos, &mut nrm, &tri);

    Some(SurfaceMesh {
        pos,
        nrm,
        val: Vec::new(),
        tri,
        sign,
    })
}

#[allow(clippy::too_many_arguments)]
fn extract_vertices_slab(
    grid: &ScalarGrid,
    i_range: std::ops::Range<usize>,
    [cy, cz]: [usize; 2],
    iso: f32,
    sign_f: f32,
    inv_t: &[[f64; 3]; 3],
    origin_ang: [f64; 3],
    is_cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<Vec<SlabVertex>> {
    let [nx, ny, nz] = grid.dims;
    let periodic = grid.periodic;
    let mut out = Vec::new();
    let sign_d = sign_f as f64;

    let sample = |i: usize, j: usize, k: usize| -> f32 {
        let v = if periodic {
            grid.value(i % nx, j % ny, k % nz)
        } else {
            grid.value(i, j, k)
        };
        sign_f * v - iso
    };

    for i in i_range {
        if is_cancelled() {
            return None;
        }
        for j in 0..cy {
            for k in 0..cz {
                let vals = [
                    sample(i, j, k),
                    sample(i + 1, j, k),
                    sample(i, j + 1, k),
                    sample(i + 1, j + 1, k),
                    sample(i, j, k + 1),
                    sample(i + 1, j, k + 1),
                    sample(i, j + 1, k + 1),
                    sample(i + 1, j + 1, k + 1),
                ];
                let mut mask = 0u8;
                for (bit, &v) in vals.iter().enumerate() {
                    if v >= 0.0 {
                        mask |= 1 << bit;
                    }
                }
                if mask == 0 || mask == 255 {
                    continue;
                }

                let mut sum = [0.0f64; 3];
                let mut count = 0u32;
                for &(a, b) in &CELL_EDGES {
                    let in_a = (mask >> a) & 1;
                    let in_b = (mask >> b) & 1;
                    if in_a == in_b {
                        continue;
                    }
                    let va = vals[a] as f64;
                    let vb = vals[b] as f64;
                    let denom = va - vb;
                    let t = if denom.abs() > 1e-12 {
                        (va / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let ca = CORNER_OFFSETS[a];
                    let cb = CORNER_OFFSETS[b];
                    sum[0] += ca[0] + (cb[0] - ca[0]) * t;
                    sum[1] += ca[1] + (cb[1] - ca[1]) * t;
                    sum[2] += ca[2] + (cb[2] - ca[2]) * t;
                    count += 1;
                }
                if count == 0 {
                    continue;
                }
                let inv_c = 1.0 / count as f64;
                let fx = i as f64 + sum[0] * inv_c;
                let fy = j as f64 + sum[1] * inv_c;
                let fz = k as f64 + sum[2] * inv_c;

                let bohr = grid.voxel_to_bohr(fx, fy, fz);
                let p_world = [
                    (bohr[0] * BOHR_TO_ANG - origin_ang[0]) as f32,
                    (bohr[1] * BOHR_TO_ANG - origin_ang[1]) as f32,
                    (bohr[2] * BOHR_TO_ANG - origin_ang[2]) as f32,
                ];

                let gv = grid.gradient_voxel(fx, fy, fz);
                let gx = inv_t[0][0] * gv[0] + inv_t[0][1] * gv[1] + inv_t[0][2] * gv[2];
                let gy = inv_t[1][0] * gv[0] + inv_t[1][1] * gv[1] + inv_t[1][2] * gv[2];
                let gz = inv_t[2][0] * gv[0] + inv_t[2][1] * gv[1] + inv_t[2][2] * gv[2];
                let nx_d = -sign_d * gx;
                let ny_d = -sign_d * gy;
                let nz_d = -sign_d * gz;
                let nlen = (nx_d * nx_d + ny_d * ny_d + nz_d * nz_d).sqrt();
                let n_world = if nlen > 1e-12 {
                    [(nx_d / nlen) as f32, (ny_d / nlen) as f32, (nz_d / nlen) as f32]
                } else {
                    [0.0, 0.0, 0.0]
                };

                let cell_id = (i * cy + j) * cz + k;
                out.push((cell_id, p_world, n_world));
            }
        }
    }
    Some(out)
}

fn fix_zero_normals(pos: &[[f32; 3]], nrm: &mut [[f32; 3]], tri: &[[u32; 3]]) {
    let needs_fix = nrm
        .iter()
        .any(|n| n[0] * n[0] + n[1] * n[1] + n[2] * n[2] < 0.25);
    if !needs_fix {
        return;
    }
    let mut accum = vec![[0.0f32; 3]; pos.len()];
    for &[i0, i1, i2] in tri {
        let p0 = pos[i0 as usize];
        let p1 = pos[i1 as usize];
        let p2 = pos[i2 as usize];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let c = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for idx in [i0 as usize, i1 as usize, i2 as usize] {
            accum[idx][0] += c[0];
            accum[idx][1] += c[1];
            accum[idx][2] += c[2];
        }
    }
    for (n, a) in nrm.iter_mut().zip(&accum) {
        if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] < 0.25 {
            let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            if l > 1e-8 {
                *n = [a[0] / l, a[1] / l, a[2] / l];
            } else {
                *n = [0.0, 0.0, 1.0];
            }
        }
    }
}

#[inline]
fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

/// Sample a second scalar field at every vertex of `meshes` (trilinear, skew-grid & periodic aware).
pub(crate) fn sample_mapped_field(
    meshes: &mut [SurfaceMesh],
    mapped: &ScalarGrid,
    mol_origin_ang: [f32; 3],
) {
    let Some(inv) = mapped.inv_axes() else {
        for m in meshes {
            m.val.clear();
        }
        return;
    };
    let ox = mol_origin_ang[0] as f64;
    let oy = mol_origin_ang[1] as f64;
    let oz = mol_origin_ang[2] as f64;
    for m in meshes {
        m.val.clear();
        m.val.reserve(m.pos.len());
        for p in &m.pos {
            let bohr = [
                (p[0] as f64 + ox) * ANG_TO_BOHR,
                (p[1] as f64 + oy) * ANG_TO_BOHR,
                (p[2] as f64 + oz) * ANG_TO_BOHR,
            ];
            let v = mapped.sample_bohr_with_inv(bohr, &inv).unwrap_or(0.0);
            m.val.push(v);
        }
    }
}
