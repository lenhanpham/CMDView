//! Flat Surface-Area-Heuristic (SAH) BVH over spheres, cylinders/capsules, and surface triangles.
//! All structs use `#[repr(C)]` 16-byte-clean layouts shared directly between CPU and WGSL compute path tracers.

use crate::chem::{cross, dot, len, sub};
use crate::render::scene::{AtomRadiusStyle, BondKind, SceneFrame};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RtSphere {
    pub(crate) pos: [f32; 3],
    pub(crate) radius: f32,
    pub(crate) color: [f32; 3],
    pub(crate) mat_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RtCylinder {
    pub(crate) a: [f32; 3],
    pub(crate) radius: f32,
    pub(crate) b: [f32; 3],
    pub(crate) mat_id: u32,
    pub(crate) color_a: [f32; 3],
    /// bit 0: cone taper (for vibration arrow heads)
    pub(crate) flags: u32,
    pub(crate) color_b: [f32; 3],
    pub(crate) _pad: f32,
}

/// 96-byte 16-byte-aligned triangle record (`6 x vec4<f32>`) for GPU & CPU parity.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RtTriangle {
    /// `[v0.x, v0.y, v0.z, opacity]`
    pub(crate) v0_op: [f32; 4],
    /// `[v1.x, v1.y, v1.z, encoded_mat_id_f32]` (`>= 100` for 3D surfaces: `100 + (lobe_id << 4) + surf_mat_slot`)
    pub(crate) v1_mat: [f32; 4],
    /// `[v2.x, v2.y, v2.z, flat_shading_f32]`
    pub(crate) v2_pad: [f32; 4],
    /// `[n0.x, n0.y, n0.z, packed_rgb_v0_f32]`
    pub(crate) n0_r: [f32; 4],
    /// `[n1.x, n1.y, n1.z, packed_rgb_v1_f32]`
    pub(crate) n1_g: [f32; 4],
    /// `[n2.x, n2.y, n2.z, packed_rgb_v2_f32]`
    pub(crate) n2_b: [f32; 4],
}

pub(crate) const MAX_RT_SURFACE_MATS: usize = 16;

/// 32-byte 16-byte-aligned surface appearance record shared between CPU and WGSL path tracers.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RtSurfaceMat {
    /// `[opacity, ambient, diffuse, specular]`
    pub(crate) light_a: [f32; 4],
    /// `[shininess, rim_strength, cel_bands_f32, all_layers_f32]`
    pub(crate) light_b: [f32; 4],
}

impl Default for RtSurfaceMat {
    fn default() -> Self {
        Self {
            light_a: [0.85, 0.32, 0.68, 0.35],
            light_b: [12.0, 0.15, 0.0, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BvhNode {
    pub(crate) bmin: [f32; 3],
    /// Internal node: left child index (`right = left + 1`). Leaf node: first index into `prims`.
    pub(crate) left_or_first: u32,
    pub(crate) bmax: [f32; 3],
    /// `0` = internal node; `> 0` = leaf primitive count.
    pub(crate) count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PrimRef {
    /// `0` = sphere, `1` = cylinder, `2` = triangle
    pub(crate) kind: u32,
    pub(crate) index: u32,
}

#[cfg(feature = "gpu")]
unsafe impl crate::gpu::bytes::PodBytes for RtSphere {}
#[cfg(feature = "gpu")]
unsafe impl crate::gpu::bytes::PodBytes for RtCylinder {}
#[cfg(feature = "gpu")]
unsafe impl crate::gpu::bytes::PodBytes for RtTriangle {}
#[cfg(feature = "gpu")]
unsafe impl crate::gpu::bytes::PodBytes for RtSurfaceMat {}
#[cfg(feature = "gpu")]
unsafe impl crate::gpu::bytes::PodBytes for BvhNode {}
#[cfg(feature = "gpu")]
unsafe impl crate::gpu::bytes::PodBytes for PrimRef {}

/// Flattened ray-tracing scene + SAH BVH ready for CPU path tracing or GPU storage-buffer upload.
#[derive(Clone)]
pub(crate) struct RtScene {
    pub(crate) spheres: Vec<RtSphere>,
    pub(crate) cylinders: Vec<RtCylinder>,
    pub(crate) triangles: Vec<RtTriangle>,
    pub(crate) surface_mats: Vec<RtSurfaceMat>,
    pub(crate) nodes: Vec<BvhNode>,
    pub(crate) prims: Vec<PrimRef>,
}

#[derive(Clone, Copy)]
struct Aabb {
    min: [f32; 3],
    max: [f32; 3],
}

impl Aabb {
    fn empty() -> Self {
        Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }

    fn grow_point(&mut self, p: [f32; 3]) {
        for k in 0..3 {
            self.min[k] = self.min[k].min(p[k]);
            self.max[k] = self.max[k].max(p[k]);
        }
    }

    fn grow_aabb(&mut self, o: Aabb) {
        for k in 0..3 {
            self.min[k] = self.min[k].min(o.min[k]);
            self.max[k] = self.max[k].max(o.max[k]);
        }
    }

    fn area(&self) -> f32 {
        let dx = (self.max[0] - self.min[0]).max(0.0);
        let dy = (self.max[1] - self.min[1]).max(0.0);
        let dz = (self.max[2] - self.min[2]).max(0.0);
        2.0 * (dx * dy + dy * dz + dz * dx)
    }

    fn centroid(&self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }
}

fn unpack_rgb_srgb(c: u32) -> [f32; 3] {
    [
        ((c >> 16) & 255) as f32 / 255.0,
        ((c >> 8) & 255) as f32 / 255.0,
        (c & 255) as f32 / 255.0,
    ]
}

impl RtScene {
    /// Extract all visible molecular geometry (atoms, bonds, vibration arrows, unit cell, surfaces) and build a flat SAH BVH.
    pub(crate) fn from_frame(frame: &SceneFrame<'_>) -> Self {
        let mut spheres = Vec::with_capacity(frame.atoms.len());
        let mut cylinders = Vec::with_capacity(frame.bonds.len() + 24);
        let mut triangles = Vec::new();

        // 1. Atoms
        for a in frame.atoms {
            if !a.visible {
                continue;
            }
            let radius = match frame.atom_style {
                AtomRadiusStyle::BallAndStick => a.cov * 0.4,
                AtomRadiusStyle::Sphere => a.vdw,
                AtomRadiusStyle::Stick => 0.08,
            };
            spheres.push(RtSphere {
                pos: a.pos,
                radius: radius.max(0.02),
                color: unpack_rgb_srgb(a.color),
                mat_id: a.material_id as u32,
            });
        }

        // 2. Bonds
        let bond_mat = frame.look.bond_material.index() as u32;
        if frame.atom_style != AtomRadiusStyle::Sphere {
            for b in frame.bonds {
                let (ia, ib) = (b.a as usize, b.b as usize);
                if ia >= frame.atoms.len() || ib >= frame.atoms.len() {
                    continue;
                }
                let (aa, ab) = (&frame.atoms[ia], &frame.atoms[ib]);
                if !aa.visible || !ab.visible {
                    continue;
                }
                if b.max_pbc_dist > 0.0 && len(sub(aa.pos, ab.pos)) > b.max_pbc_dist {
                    continue;
                }
                let ca = unpack_rgb_srgb(aa.color);
                let cb = unpack_rgb_srgb(ab.color);
                let mut push_bond = |off: f32, width: f32| {
                    let s = b.side;
                    let a_p = [aa.pos[0] + s[0] * off, aa.pos[1] + s[1] * off, aa.pos[2] + s[2] * off];
                    let b_p = [ab.pos[0] + s[0] * off, ab.pos[1] + s[1] * off, ab.pos[2] + s[2] * off];
                    cylinders.push(RtCylinder {
                        a: a_p,
                        radius: (width * 0.5).max(0.015),
                        b: b_p,
                        mat_id: bond_mat,
                        color_a: ca,
                        flags: 0,
                        color_b: cb,
                        _pad: 0.0,
                    });
                };
                match b.kind {
                    BondKind::Dative => {
                        // Dashed segments along bond
                        let segs = 7usize;
                        for k in (0..segs).step_by(2) {
                            let t0 = k as f32 / segs as f32;
                            let t1 = (k + 1) as f32 / segs as f32;
                            let p0 = lerp3(aa.pos, ab.pos, t0);
                            let p1 = lerp3(aa.pos, ab.pos, t1);
                            let col = if (t0 + t1) * 0.5 < 0.5 { ca } else { cb };
                            cylinders.push(RtCylinder {
                                a: p0,
                                radius: 0.055,
                                b: p1,
                                mat_id: bond_mat,
                                color_a: col,
                                flags: 0,
                                color_b: col,
                                _pad: 0.0,
                            });
                        }
                    }
                    BondKind::Aromatic => {
                        push_bond(0.0, 0.13);
                        let s = b.side;
                        let off = 0.2;
                        for &(t0, t1) in &[(0.08, 0.28), (0.40, 0.60), (0.72, 0.92)] {
                            let p0 = lerp3(aa.pos, ab.pos, t0);
                            let p1 = lerp3(aa.pos, ab.pos, t1);
                            let a_p = [p0[0] + s[0] * off, p0[1] + s[1] * off, p0[2] + s[2] * off];
                            let b_p = [p1[0] + s[0] * off, p1[1] + s[1] * off, p1[2] + s[2] * off];
                            let col = if (t0 + t1) * 0.5 < 0.5 { ca } else { cb };
                            cylinders.push(RtCylinder {
                                a: a_p,
                                radius: 0.032,
                                b: b_p,
                                mat_id: bond_mat,
                                color_a: col,
                                flags: 0,
                                color_b: col,
                                _pad: 0.0,
                            });
                        }
                    }
                    BondKind::Solid(2) => {
                        push_bond(-0.1, 0.085);
                        push_bond(0.1, 0.085);
                    }
                    BondKind::Solid(3) => {
                        push_bond(-0.15, 0.075);
                        push_bond(0.0, 0.075);
                        push_bond(0.15, 0.075);
                    }
                    BondKind::Solid(_) => push_bond(0.0, 0.16),
                }
            }
        }

        // 3. Vibration displacement arrows
        if let Some(arrows) = frame.arrows {
            let ac = unpack_rgb_srgb(arrows.color);
            for (i, d) in arrows.disp.iter().enumerate() {
                if i >= frame.atoms.len() || !frame.atoms[i].visible || len(*d) < 0.08 {
                    continue;
                }
                let start = frame.atoms[i].pos;
                let vec_w = [d[0] * arrows.scale, d[1] * arrows.scale, d[2] * arrows.scale];
                let total_l = len(vec_w).max(1e-4);
                let head_l = 0.24_f32.min(total_l * 0.45);
                let frac = ((total_l - head_l) / total_l).max(0.0);
                let neck = [start[0] + vec_w[0] * frac, start[1] + vec_w[1] * frac, start[2] + vec_w[2] * frac];
                let tip = [start[0] + vec_w[0], start[1] + vec_w[1], start[2] + vec_w[2]];
                cylinders.push(RtCylinder {
                    a: start,
                    radius: 0.04,
                    b: neck,
                    mat_id: 0,
                    color_a: ac,
                    flags: 0,
                    color_b: ac,
                    _pad: 0.0,
                });
                cylinders.push(RtCylinder {
                    a: neck,
                    radius: 0.105,
                    b: tip,
                    mat_id: 0,
                    color_a: ac,
                    flags: 1, // cone taper
                    color_b: ac,
                    _pad: 0.0,
                });
            }
        }

        // 4. Unit cell edges (thin neutral matte rods)
        if let Some(corners) = frame.cell_corners {
            const EDGES: [(usize, usize); 12] = [
                (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
                (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
            ];
            let cc = unpack_rgb_srgb(0x64748b);
            for (a, b) in EDGES {
                cylinders.push(RtCylinder {
                    a: corners[a],
                    radius: 0.025,
                    b: corners[b],
                    mat_id: 1, // Matte
                    color_a: cc,
                    flags: 0,
                    color_b: cc,
                    _pad: 0.0,
                });
            }
        }

        // 5. Volumetric surface triangles (preserving MeshMaterial appearance & per-vertex colors)
        let mut surface_mats: Vec<RtSurfaceMat> = Vec::new();
        let mut lobe_idx = 0usize;
        for sd in frame.surfaces {
            if sd.wireframe || sd.dots {
                continue;
            }
            let per_vert = sd.colors.len() == sd.pos.len();
            let ucol = sd.colors.first().copied().unwrap_or(0x2563eb) & 0x00ff_ffff;
            let opacity = sd.material.opacity.clamp(0.02, 1.0);
            let cand = RtSurfaceMat {
                light_a: [
                    opacity,
                    sd.material.ambient,
                    sd.material.diffuse,
                    sd.material.specular,
                ],
                light_b: [
                    sd.material.shininess.max(1.0),
                    sd.material.rim_strength,
                    sd.material.cel_bands as f32,
                    if sd.material.all_layers { 1.0 } else { 0.0 },
                ],
            };
            let mat_slot = if let Some(pos) = surface_mats.iter().position(|m| {
                m.light_a.map(f32::to_bits) == cand.light_a.map(f32::to_bits)
                    && m.light_b.map(f32::to_bits) == cand.light_b.map(f32::to_bits)
            }) {
                pos
            } else if surface_mats.len() < MAX_RT_SURFACE_MATS {
                surface_mats.push(cand);
                surface_mats.len() - 1
            } else {
                MAX_RT_SURFACE_MATS - 1
            };
            let encoded_mat_id = 100u32 + ((lobe_idx.min(31) as u32) << 4) + (mat_slot as u32);
            let flat_flag = if sd.material.flat_shading { 1.0 } else { 0.0 };
            lobe_idx += 1;

            for &[i0, i1, i2] in sd.tri {
                let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                if u0 >= sd.pos.len() || u1 >= sd.pos.len() || u2 >= sd.pos.len() {
                    continue;
                }
                let p0 = sd.pos[u0];
                let p1 = sd.pos[u1];
                let p2 = sd.pos[u2];
                let n0 = sd.nrm[u0];
                let n1 = sd.nrm[u1];
                let n2 = sd.nrm[u2];
                let (c0, c1, c2) = if per_vert {
                    (
                        (sd.colors[u0] & 0x00ff_ffff) as f32,
                        (sd.colors[u1] & 0x00ff_ffff) as f32,
                        (sd.colors[u2] & 0x00ff_ffff) as f32,
                    )
                } else {
                    let cf = ucol as f32;
                    (cf, cf, cf)
                };
                triangles.push(RtTriangle {
                    v0_op: [p0[0], p0[1], p0[2], opacity],
                    v1_mat: [p1[0], p1[1], p1[2], encoded_mat_id as f32],
                    v2_pad: [p2[0], p2[1], p2[2], flat_flag],
                    n0_r: [n0[0], n0[1], n0[2], c0],
                    n1_g: [n1[0], n1[1], n1[2], c1],
                    n2_b: [n2[0], n2[1], n2[2], c2],
                });
            }
        }

        // Build unified SAH BVH
        let total = spheres.len() + cylinders.len() + triangles.len();
        let mut prims = Vec::with_capacity(total);
        let mut bounds = Vec::with_capacity(total);
        let mut centroids = Vec::with_capacity(total);

        for (i, s) in spheres.iter().enumerate() {
            let r = s.radius;
            let bb = Aabb {
                min: [s.pos[0] - r, s.pos[1] - r, s.pos[2] - r],
                max: [s.pos[0] + r, s.pos[1] + r, s.pos[2] + r],
            };
            prims.push(PrimRef { kind: 0, index: i as u32 });
            centroids.push(bb.centroid());
            bounds.push(bb);
        }
        for (i, c) in cylinders.iter().enumerate() {
            let r = c.radius;
            let bb = Aabb {
                min: [c.a[0].min(c.b[0]) - r, c.a[1].min(c.b[1]) - r, c.a[2].min(c.b[2]) - r],
                max: [c.a[0].max(c.b[0]) + r, c.a[1].max(c.b[1]) + r, c.a[2].max(c.b[2]) + r],
            };
            prims.push(PrimRef { kind: 1, index: i as u32 });
            centroids.push(bb.centroid());
            bounds.push(bb);
        }
        for (i, t) in triangles.iter().enumerate() {
            let mut bb = Aabb::empty();
            bb.grow_point([t.v0_op[0], t.v0_op[1], t.v0_op[2]]);
            bb.grow_point([t.v1_mat[0], t.v1_mat[1], t.v1_mat[2]]);
            bb.grow_point([t.v2_pad[0], t.v2_pad[1], t.v2_pad[2]]);
            for k in 0..3 {
                bb.min[k] -= 1e-4;
                bb.max[k] += 1e-4;
            }
            prims.push(PrimRef { kind: 2, index: i as u32 });
            centroids.push(bb.centroid());
            bounds.push(bb);
        }

        let mut nodes = Vec::with_capacity(total.max(1) * 2);
        if !prims.is_empty() {
            let mut order: Vec<usize> = (0..total).collect();
            nodes.push(BvhNode {
                bmin: [0.0; 3],
                left_or_first: 0,
                bmax: [0.0; 3],
                count: 0,
            });
            build_node(&mut nodes, &mut order, &bounds, &centroids, 0, 0, total);
            let ordered_prims: Vec<PrimRef> = order.into_iter().map(|idx| prims[idx]).collect();
            prims = ordered_prims;
        } else {
            nodes.push(BvhNode {
                bmin: [0.0; 3],
                left_or_first: 0,
                bmax: [0.0; 3],
                count: 0,
            });
        }

        Self {
            spheres,
            cylinders,
            triangles,
            surface_mats,
            nodes,
            prims,
        }
    }
}

fn build_node(
    nodes: &mut Vec<BvhNode>,
    order: &mut [usize],
    bounds: &[Aabb],
    centroids: &[[f32; 3]],
    node_idx: usize,
    start: usize,
    count: usize,
) {
    let mut node_bb = Aabb::empty();
    let mut cent_bb = Aabb::empty();
    for &pi in &order[start..start + count] {
        node_bb.grow_aabb(bounds[pi]);
        cent_bb.grow_point(centroids[pi]);
    }
    nodes[node_idx].bmin = node_bb.min;
    nodes[node_idx].bmax = node_bb.max;

    if count <= 4 {
        nodes[node_idx].left_or_first = start as u32;
        nodes[node_idx].count = count as u32;
        return;
    }

    // 12-bin Surface Area Heuristic split across X/Y/Z
    const BINS: usize = 12;
    let parent_area = node_bb.area().max(1e-6);
    let leaf_cost = count as f32;
    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_pos = 0.0f32;

    for axis in 0..3 {
        let lo = cent_bb.min[axis];
        let hi = cent_bb.max[axis];
        let span = hi - lo;
        if span < 1e-5 {
            continue;
        }
        let mut bin_bb = [Aabb::empty(); BINS];
        let mut bin_cnt = [0usize; BINS];
        let scale = BINS as f32 / span;
        for &pi in &order[start..start + count] {
            let bi = (((centroids[pi][axis] - lo) * scale) as usize).min(BINS - 1);
            bin_cnt[bi] += 1;
            bin_bb[bi].grow_aabb(bounds[pi]);
        }

        let mut left_area = [0.0f32; BINS - 1];
        let mut left_cnt = [0usize; BINS - 1];
        let mut cur_bb = Aabb::empty();
        let mut cur_cnt = 0usize;
        for i in 0..(BINS - 1) {
            cur_cnt += bin_cnt[i];
            cur_bb.grow_aabb(bin_bb[i]);
            left_cnt[i] = cur_cnt;
            left_area[i] = cur_bb.area();
        }

        let mut right_bb = Aabb::empty();
        let mut right_cnt = 0usize;
        for i in (0..(BINS - 1)).rev() {
            right_cnt += bin_cnt[i + 1];
            right_bb.grow_aabb(bin_bb[i + 1]);
            if left_cnt[i] == 0 || right_cnt == 0 {
                continue;
            }
            let cost = 0.5 + (left_cnt[i] as f32 * left_area[i] + right_cnt as f32 * right_bb.area()) / parent_area;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_pos = lo + (i + 1) as f32 * (span / BINS as f32);
            }
        }
    }

    if best_cost >= leaf_cost && count <= 8 {
        nodes[node_idx].left_or_first = start as u32;
        nodes[node_idx].count = count as u32;
        return;
    }

    let mut mid = start;
    if best_cost.is_finite() {
        let mut i = start;
        let mut j = start + count;
        while i < j {
            if centroids[order[i]][best_axis] < best_pos {
                i += 1;
            } else {
                j -= 1;
                order.swap(i, j);
            }
        }
        mid = i;
    }
    if mid == start || mid == start + count {
        mid = start + count / 2;
    }

    let left_idx = nodes.len();
    nodes.push(BvhNode { bmin: [0.0; 3], left_or_first: 0, bmax: [0.0; 3], count: 0 });
    nodes.push(BvhNode { bmin: [0.0; 3], left_or_first: 0, bmax: [0.0; 3], count: 0 });
    nodes[node_idx].left_or_first = left_idx as u32;
    nodes[node_idx].count = 0;

    build_node(nodes, order, bounds, centroids, left_idx, start, mid - start);
    build_node(nodes, order, bounds, centroids, left_idx + 1, mid, start + count - mid);
}

/// Ray hit result returned by CPU BVH traversal.
#[derive(Clone, Copy)]
pub(crate) struct RayHit {
    pub(crate) t: f32,
    pub(crate) pos: [f32; 3],
    pub(crate) normal: [f32; 3],
    pub(crate) albedo: [f32; 3],
    pub(crate) mat_id: u32,
    pub(crate) opacity: f32,
}

#[inline]
pub(crate) fn intersect_aabb(ro: [f32; 3], inv_rd: [f32; 3], bmin: [f32; 3], bmax: [f32; 3], t_max: f32) -> f32 {
    let tx0 = (bmin[0] - ro[0]) * inv_rd[0];
    let tx1 = (bmax[0] - ro[0]) * inv_rd[0];
    let ty0 = (bmin[1] - ro[1]) * inv_rd[1];
    let ty1 = (bmax[1] - ro[1]) * inv_rd[1];
    let tz0 = (bmin[2] - ro[2]) * inv_rd[2];
    let tz1 = (bmax[2] - ro[2]) * inv_rd[2];
    let tmin = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(0.0);
    let tmax = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1)).min(t_max);
    if tmax >= tmin { tmin } else { f32::INFINITY }
}

impl RtScene {
    /// Closest-hit BVH traversal for primary and bounce rays.
    pub(crate) fn intersect(&self, ro: [f32; 3], rd: [f32; 3], t_min: f32, mut t_max: f32) -> Option<RayHit> {
        if self.prims.is_empty() {
            return None;
        }
        let inv_rd = [
            if rd[0].abs() > 1e-8 { 1.0 / rd[0] } else { 1e8 },
            if rd[1].abs() > 1e-8 { 1.0 / rd[1] } else { 1e8 },
            if rd[2].abs() > 1e-8 { 1.0 / rd[2] } else { 1e8 },
        ];
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        let mut best: Option<RayHit> = None;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if intersect_aabb(ro, inv_rd, node.bmin, node.bmax, t_max) >= t_max {
                continue;
            }
            if node.count > 0 {
                let first = node.left_or_first as usize;
                for p in &self.prims[first..first + node.count as usize] {
                    if let Some(hit) = self.intersect_prim(*p, ro, rd, t_min, t_max) {
                        t_max = hit.t;
                        best = Some(hit);
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = left + 1;
                let dl = intersect_aabb(ro, inv_rd, self.nodes[left as usize].bmin, self.nodes[left as usize].bmax, t_max);
                let dr = intersect_aabb(ro, inv_rd, self.nodes[right as usize].bmin, self.nodes[right as usize].bmax, t_max);
                if dl < dr {
                    if dr < t_max && sp < 64 { stack[sp] = right; sp += 1; }
                    if dl < t_max && sp < 64 { stack[sp] = left; sp += 1; }
                } else {
                    if dl < t_max && sp < 64 { stack[sp] = left; sp += 1; }
                    if dr < t_max && sp < 64 { stack[sp] = right; sp += 1; }
                }
            }
        }
        best
    }

    /// Any-hit shadow occlusion test (returns transmittance in `[0, 1]`, allowing semi-transparent surfaces).
    /// `seen_lobe_mask` tracks 3D surface lobes (`0..31`) already attenuated so a closed translucent lobe
    /// attenuates a shadow ray once instead of twice across entry and exit walls.
    pub(crate) fn shadow_transmittance_masked(
        &self,
        ro: [f32; 3],
        rd: [f32; 3],
        t_min: f32,
        t_max: f32,
        mut seen_lobe_mask: u32,
    ) -> f32 {
        if self.prims.is_empty() {
            return 1.0;
        }
        let inv_rd = [
            if rd[0].abs() > 1e-8 { 1.0 / rd[0] } else { 1e8 },
            if rd[1].abs() > 1e-8 { 1.0 / rd[1] } else { 1e8 },
            if rd[2].abs() > 1e-8 { 1.0 / rd[2] } else { 1e8 },
        ];
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        let mut trans = 1.0f32;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if intersect_aabb(ro, inv_rd, node.bmin, node.bmax, t_max) >= t_max {
                continue;
            }
            if node.count > 0 {
                let first = node.left_or_first as usize;
                for p in &self.prims[first..first + node.count as usize] {
                    if let Some(hit) = self.intersect_prim(*p, ro, rd, t_min, t_max) {
                        if hit.mat_id >= 100 {
                            let lobe_id = ((hit.mat_id - 100) >> 4) & 31;
                            let bit = 1u32 << lobe_id;
                            if (seen_lobe_mask & bit) != 0 {
                                continue;
                            }
                            if hit.opacity >= 0.995 {
                                return 0.0;
                            }
                            seen_lobe_mask |= bit;
                            trans *= 1.0 - hit.opacity * 0.55;
                        } else if hit.opacity >= 0.995 {
                            return 0.0;
                        } else {
                            trans *= 1.0 - hit.opacity * 0.75;
                        }
                        if trans < 0.02 {
                            return 0.0;
                        }
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = left + 1;
                if sp + 2 <= 64 {
                    stack[sp] = left;
                    stack[sp + 1] = right;
                    sp += 2;
                }
            }
        }
        trans
    }

    pub(crate) fn shadow_transmittance(&self, ro: [f32; 3], rd: [f32; 3], t_min: f32, t_max: f32) -> f32 {
        self.shadow_transmittance_masked(ro, rd, t_min, t_max, 0)
    }

    fn intersect_prim(&self, p: PrimRef, ro: [f32; 3], rd: [f32; 3], t_min: f32, t_max: f32) -> Option<RayHit> {
        match p.kind {
            0 => intersect_sphere(&self.spheres[p.index as usize], ro, rd, t_min, t_max),
            1 => intersect_cylinder(&self.cylinders[p.index as usize], ro, rd, t_min, t_max),
            _ => intersect_triangle(&self.triangles[p.index as usize], ro, rd, t_min, t_max),
        }
    }
}

fn intersect_sphere(s: &RtSphere, ro: [f32; 3], rd: [f32; 3], t_min: f32, t_max: f32) -> Option<RayHit> {
    let oc = sub(ro, s.pos);
    let b = dot(oc, rd);
    let c = dot(oc, oc) - s.radius * s.radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sd = disc.sqrt();
    let mut t = -b - sd;
    if t < t_min || t > t_max {
        t = -b + sd;
        if t < t_min || t > t_max {
            return None;
        }
    }
    let pos = [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t];
    let inv_r = 1.0 / s.radius;
    let normal = [(pos[0] - s.pos[0]) * inv_r, (pos[1] - s.pos[1]) * inv_r, (pos[2] - s.pos[2]) * inv_r];
    Some(RayHit { t, pos, normal, albedo: s.color, mat_id: s.mat_id, opacity: 1.0 })
}

fn intersect_cylinder(cy: &RtCylinder, ro: [f32; 3], rd: [f32; 3], t_min: f32, t_max: f32) -> Option<RayHit> {
    let ba = sub(cy.b, cy.a);
    let baba = dot(ba, ba);
    if baba < 1e-8 {
        return None;
    }
    let oa = sub(ro, cy.a);
    let bard = dot(ba, rd);
    let baoa = dot(ba, oa);
    let rdoa = dot(rd, oa);
    let oaoa = dot(oa, oa);
    let r = cy.radius;

    // Cone taper (flags bit 0) vs straight capped cylinder
    let (a_q, b_q, c_q) = if (cy.flags & 1) != 0 {
        // Approximate tapered arrowhead as capsule/cylinder with 0.6x radius for fast clean hit
        let r2 = (r * 0.65) * (r * 0.65);
        (
            baba - bard * bard,
            baba * rdoa - baoa * bard,
            baba * oaoa - baoa * baoa - r2 * baba,
        )
    } else {
        (
            baba - bard * bard,
            baba * rdoa - baoa * bard,
            baba * oaoa - baoa * baoa - r * r * baba,
        )
    };

    let h = b_q * b_q - a_q * c_q;
    if h >= 0.0 && a_q.abs() > 1e-9 {
        let t = (-b_q - h.sqrt()) / a_q;
        let y = baoa + t * bard;
        if y > 0.0 && y < baba {
            if t >= t_min && t <= t_max {
                let pos = [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t];
                let frac = y / baba;
                let axis_p = [cy.a[0] + ba[0] * frac, cy.a[1] + ba[1] * frac, cy.a[2] + ba[2] * frac];
                let n_raw = sub(pos, axis_p);
                let nl = len(n_raw).max(1e-6);
                let normal = [n_raw[0] / nl, n_raw[1] / nl, n_raw[2] / nl];
                let albedo = if frac < 0.5 { cy.color_a } else { cy.color_b };
                return Some(RayHit { t, pos, normal, albedo, mat_id: cy.mat_id, opacity: 1.0 });
            }
        }
        // Flat end caps
        let t_cap = (if y <= 0.0 { 0.0 } else { baba } - baoa) / bard;
        if bard.abs() > 1e-7 && t_cap >= t_min && t_cap <= t_max {
            let cap_d = (b_q + a_q * t_cap).abs();
            if cap_d < h.sqrt() {
                let pos = [ro[0] + rd[0] * t_cap, ro[1] + rd[1] * t_cap, ro[2] + rd[2] * t_cap];
                let bl = baba.sqrt();
                let sign = if y <= 0.0 { -1.0 } else { 1.0 };
                let normal = [ba[0] / bl * sign, ba[1] / bl * sign, ba[2] / bl * sign];
                let albedo = if y <= 0.0 { cy.color_a } else { cy.color_b };
                return Some(RayHit { t: t_cap, pos, normal, albedo, mat_id: cy.mat_id, opacity: 1.0 });
            }
        }
    }
    None
}

fn intersect_triangle(tr: &RtTriangle, ro: [f32; 3], rd: [f32; 3], t_min: f32, t_max: f32) -> Option<RayHit> {
    let v0 = [tr.v0_op[0], tr.v0_op[1], tr.v0_op[2]];
    let v1 = [tr.v1_mat[0], tr.v1_mat[1], tr.v1_mat[2]];
    let v2 = [tr.v2_pad[0], tr.v2_pad[1], tr.v2_pad[2]];
    let e1 = sub(v1, v0);
    let e2 = sub(v2, v0);
    let h = cross(rd, e2);
    let det = dot(e1, h);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = sub(ro, v0);
    let u = inv_det * dot(s, h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let v = inv_det * dot(rd, q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = inv_det * dot(e2, q);
    if t < t_min || t > t_max {
        return None;
    }
    let w = 1.0 - u - v;
    let n_raw = if tr.v2_pad[3] > 0.5 {
        cross(e1, e2)
    } else {
        [
            tr.n0_r[0] * w + tr.n1_g[0] * u + tr.n2_b[0] * v,
            tr.n0_r[1] * w + tr.n1_g[1] * u + tr.n2_b[1] * v,
            tr.n0_r[2] * w + tr.n1_g[2] * u + tr.n2_b[2] * v,
        ]
    };
    let nl = len(n_raw);
    let mut normal = if nl > 1e-6 {
        [n_raw[0] / nl, n_raw[1] / nl, n_raw[2] / nl]
    } else {
        [0.0, 0.0, 1.0]
    };
    if dot(normal, rd) > 0.0 {
        normal = [-normal[0], -normal[1], -normal[2]];
    }
    let pos = [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t];
    let c0 = unpack_rgb_srgb(tr.n0_r[3] as u32);
    let c1 = unpack_rgb_srgb(tr.n1_g[3] as u32);
    let c2 = unpack_rgb_srgb(tr.n2_b[3] as u32);
    let albedo = [
        c0[0] * w + c1[0] * u + c2[0] * v,
        c0[1] * w + c1[1] * u + c2[1] * v,
        c0[2] * w + c1[2] * u + c2[2] * v,
    ];
    Some(RayHit {
        t,
        pos,
        normal,
        albedo,
        mat_id: tr.v1_mat[3] as u32,
        opacity: tr.v0_op[3],
    })
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}
