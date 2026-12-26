//! Pure-Rust Binary glTF 2.0 (`.glb`) 3D scene exporter for Blender and 3D applications.
//! Exports smooth 3D sphere atoms, oriented cylinder bonds (single/double/triple/aromatic/dative),
//! vibration arrows, unit cell edges, and volumetric orbital/density/ESP meshes with PBR materials.

use super::vector::{ExportBondKind, ExportScene};
use crate::chem::{cross, dot, len, sub};
use std::collections::HashMap;
use std::f32::consts::PI;
use std::fmt::Write as _;
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MatKey {
    color: u32,
    metallic_q: u16,
    roughness_q: u16,
    opacity_q: u16,
    double_sided: bool,
    vertex_color: bool,
}

struct MeshBucket {
    mat: MatKey,
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    col: Vec<[f32; 3]>, // populated only when `mat.vertex_color == true`
    idx: Vec<u32>,
}

impl MeshBucket {
    fn new(mat: MatKey) -> Self {
        Self {
            mat,
            pos: Vec::new(),
            nrm: Vec::new(),
            col: Vec::new(),
            idx: Vec::new(),
        }
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn rgb_linear(c: u32) -> [f32; 3] {
    [
        srgb_to_linear(((c >> 16) & 255) as f32 / 255.0),
        srgb_to_linear(((c >> 8) & 255) as f32 / 255.0),
        srgb_to_linear((c & 255) as f32 / 255.0),
    ]
}

fn rot_vec(rot: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [dot(rot[0], v), dot(rot[1], v), dot(rot[2], v)]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = len(v);
    if l > 1e-6 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn ortho_basis(axis: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let ref_v = if axis[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = normalize3(cross(ref_v, axis));
    let v = normalize3(cross(axis, u));
    (u, v)
}

fn append_uv_sphere(bucket: &mut MeshBucket, center: [f32; 3], radius: f32, segs: u32, rings: u32) {
    let base = bucket.pos.len() as u32;
    let stride = segs + 1;
    for r in 0..=rings {
        let theta = PI * (r as f32 / rings as f32);
        let st = theta.sin();
        let ct = theta.cos();
        for s in 0..=segs {
            let phi = 2.0 * PI * (s as f32 / segs as f32);
            let n = [st * phi.cos(), ct, st * phi.sin()];
            bucket.pos.push([
                center[0] + n[0] * radius,
                center[1] + n[1] * radius,
                center[2] + n[2] * radius,
            ]);
            bucket.nrm.push(n);
        }
    }
    for r in 0..rings {
        for s in 0..segs {
            let i0 = base + r * stride + s;
            let i1 = i0 + stride;
            let i2 = i0 + 1;
            let i3 = i1 + 1;
            if r > 0 {
                bucket.idx.extend_from_slice(&[i0, i2, i1]);
            }
            if r + 1 < rings {
                bucket.idx.extend_from_slice(&[i2, i3, i1]);
            }
        }
    }
}

fn append_cylinder(bucket: &mut MeshBucket, a: [f32; 3], b: [f32; 3], radius: f32, segs: u32) {
    let d = sub(b, a);
    let l = len(d);
    if l < 1e-5 || radius <= 1e-5 {
        return;
    }
    let axis = [d[0] / l, d[1] / l, d[2] / l];
    let (u, v) = ortho_basis(axis);
    let base = bucket.pos.len() as u32;

    for s in 0..=segs {
        let phi = 2.0 * PI * (s as f32 / segs as f32);
        let (cp, sp) = (phi.cos(), phi.sin());
        let n = normalize3([
            u[0] * cp + v[0] * sp,
            u[1] * cp + v[1] * sp,
            u[2] * cp + v[2] * sp,
        ]);
        bucket.pos.push([a[0] + n[0] * radius, a[1] + n[1] * radius, a[2] + n[2] * radius]);
        bucket.nrm.push(n);
        bucket.pos.push([b[0] + n[0] * radius, b[1] + n[1] * radius, b[2] + n[2] * radius]);
        bucket.nrm.push(n);
    }
    for s in 0..segs {
        let i0 = base + s * 2;
        let i1 = i0 + 1;
        let i2 = i0 + 2;
        let i3 = i0 + 3;
        bucket.idx.extend_from_slice(&[i0, i2, i1, i2, i3, i1]);
    }

    // End caps
    for &(center, cap_n, flip) in &[(a, [-axis[0], -axis[1], -axis[2]], true), (b, axis, false)] {
        let c_idx = bucket.pos.len() as u32;
        bucket.pos.push(center);
        bucket.nrm.push(cap_n);
        for s in 0..=segs {
            let phi = 2.0 * PI * (s as f32 / segs as f32);
            let (cp, sp) = (phi.cos(), phi.sin());
            let r_vec = [u[0] * cp + v[0] * sp, u[1] * cp + v[1] * sp, u[2] * cp + v[2] * sp];
            bucket.pos.push([
                center[0] + r_vec[0] * radius,
                center[1] + r_vec[1] * radius,
                center[2] + r_vec[2] * radius,
            ]);
            bucket.nrm.push(cap_n);
        }
        for s in 0..segs {
            let r0 = c_idx + 1 + s;
            let r1 = r0 + 1;
            if flip {
                bucket.idx.extend_from_slice(&[c_idx, r1, r0]);
            } else {
                bucket.idx.extend_from_slice(&[c_idx, r0, r1]);
            }
        }
    }
}

fn append_cone(bucket: &mut MeshBucket, base_pt: [f32; 3], tip: [f32; 3], radius: f32, segs: u32) {
    let d = sub(tip, base_pt);
    let l = len(d);
    if l < 1e-5 || radius <= 1e-5 {
        return;
    }
    let axis = [d[0] / l, d[1] / l, d[2] / l];
    let (u, v) = ortho_basis(axis);
    let slope = radius / l;
    let tip_start = bucket.pos.len() as u32;

    for s in 0..=segs {
        let phi = 2.0 * PI * (s as f32 / segs as f32);
        let (cp, sp) = (phi.cos(), phi.sin());
        let radial = [u[0] * cp + v[0] * sp, u[1] * cp + v[1] * sp, u[2] * cp + v[2] * sp];
        let n = normalize3([
            radial[0] + axis[0] * slope,
            radial[1] + axis[1] * slope,
            radial[2] + axis[2] * slope,
        ]);
        bucket.pos.push([
            base_pt[0] + radial[0] * radius,
            base_pt[1] + radial[1] * radius,
            base_pt[2] + radial[2] * radius,
        ]);
        bucket.nrm.push(n);
        bucket.pos.push(tip);
        bucket.nrm.push(n);
    }
    for s in 0..segs {
        let i0 = tip_start + s * 2;
        let i1 = i0 + 1;
        let i2 = i0 + 2;
        bucket.idx.extend_from_slice(&[i0, i2, i1]);
    }
}

fn q1000(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 1000.0).round() as u16
}

fn get_or_create_bucket<'a>(
    buckets: &'a mut Vec<MeshBucket>,
    map: &mut HashMap<MatKey, usize>,
    mat: MatKey,
) -> &'a mut MeshBucket {
    let idx = *map.entry(mat).or_insert_with(|| {
        let i = buckets.len();
        buckets.push(MeshBucket::new(mat));
        i
    });
    &mut buckets[idx]
}

/// Encode `ExportScene` into a self-contained Binary glTF 2.0 (`.glb`) byte vector.
pub(crate) fn encode_glb(scene: &ExportScene) -> Vec<u8> {
    let mut buckets: Vec<MeshBucket> = Vec::new();
    let mut map: HashMap<MatKey, usize> = HashMap::new();

    // 1. Atoms (smooth UV spheres in camera-oriented right-handed Y-up space)
    for a in &scene.atoms {
        let p = rot_vec(scene.rot, a.pos);
        let key = MatKey {
            color: a.color,
            metallic_q: q1000(a.metallic),
            roughness_q: q1000(a.roughness),
            opacity_q: 1000,
            double_sided: false,
            vertex_color: false,
        };
        let b = get_or_create_bucket(&mut buckets, &mut map, key);
        append_uv_sphere(b, p, a.radius.max(0.03), 24, 16);
    }

    // 2. Bonds (oriented 3D cylinders, supporting single/double/triple/aromatic/dative)
    for bond in &scene.bonds {
        let a = rot_vec(scene.rot, bond.a);
        let b = rot_vec(scene.rot, bond.b);
        let axis_raw = sub(b, a);
        let blen = len(axis_raw);
        if blen < 1e-4 {
            continue;
        }
        let axis = [axis_raw[0] / blen, axis_raw[1] / blen, axis_raw[2] / blen];
        let side_r = rot_vec(scene.rot, bond.side);
        let side_proj = sub(side_r, [
            axis[0] * dot(side_r, axis),
            axis[1] * dot(side_r, axis),
            axis[2] * dot(side_r, axis),
        ]);
        let perp = if len(side_proj) > 1e-4 {
            normalize3(side_proj)
        } else {
            ortho_basis(axis).0
        };

        let mut push_cyl = |off: f32, width: f32, t0: f32, t1: f32, color: u32| {
            let p0 = [
                a[0] + axis_raw[0] * t0 + perp[0] * off,
                a[1] + axis_raw[1] * t0 + perp[1] * off,
                a[2] + axis_raw[2] * t0 + perp[2] * off,
            ];
            let p1 = [
                a[0] + axis_raw[0] * t1 + perp[0] * off,
                a[1] + axis_raw[1] * t1 + perp[1] * off,
                a[2] + axis_raw[2] * t1 + perp[2] * off,
            ];
            let key = MatKey {
                color,
                metallic_q: q1000(bond.metallic),
                roughness_q: q1000(bond.roughness),
                opacity_q: 1000,
                double_sided: false,
                vertex_color: false,
            };
            let bucket = get_or_create_bucket(&mut buckets, &mut map, key);
            append_cylinder(bucket, p0, p1, width * 0.5, 16);
        };

        let mut push_half = |off: f32, width: f32| {
            push_cyl(off, width, 0.0, 0.5, bond.color_a);
            push_cyl(off, width, 0.5, 1.0, bond.color_b);
        };

        match bond.kind {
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
                    let col = if 0.5 * (t0 + t1) <= 0.5 { bond.color_a } else { bond.color_b };
                    push_cyl(0.0, 0.11, t0, t1, col);
                }
            }
            ExportBondKind::Aromatic => {
                push_half(0.0, 0.13);
                push_cyl(0.2, 0.06, 0.125, 0.275, bond.color_a);
                push_cyl(0.2, 0.06, 0.40, 0.50, bond.color_a);
                push_cyl(0.2, 0.06, 0.50, 0.60, bond.color_b);
                push_cyl(0.2, 0.06, 0.725, 0.875, bond.color_b);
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

    // 3. Vibration displacement arrows (3D shaft + 3D cone arrowhead)
    for arr in &scene.arrows {
        let start = rot_vec(scene.rot, arr.start);
        let tip = rot_vec(scene.rot, arr.tip);
        let d = sub(tip, start);
        let total = len(d);
        if total < 1e-4 {
            continue;
        }
        let head_l = 0.24f32.min(total * 0.45);
        let frac = ((total - head_l) / total).max(0.0);
        let neck = [start[0] + d[0] * frac, start[1] + d[1] * frac, start[2] + d[2] * frac];
        let key = MatKey {
            color: arr.color,
            metallic_q: 0,
            roughness_q: 400,
            opacity_q: 1000,
            double_sided: false,
            vertex_color: false,
        };
        let b = get_or_create_bucket(&mut buckets, &mut map, key);
        append_cylinder(b, start, neck, 0.0375, 12);
        append_cone(b, neck, tip, 0.105, 14);
    }

    // 4. Unit cell 12 edges
    if let Some(corners) = scene.cell_corners {
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
            (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
        ];
        let rc: Vec<_> = corners.iter().map(|&c| rot_vec(scene.rot, c)).collect();
        let key = MatKey {
            color: 0x64748b,
            metallic_q: 0,
            roughness_q: 600,
            opacity_q: 1000,
            double_sided: false,
            vertex_color: false,
        };
        let b = get_or_create_bucket(&mut buckets, &mut map, key);
        for (i, j) in EDGES {
            append_cylinder(b, rc[i], rc[j], 0.025, 8);
        }
    }

    // 5. Volumetric surfaces (orbitals, densities, ESP-mapped meshes)
    for s in &scene.surfaces {
        if s.pos.is_empty() || s.tri.is_empty() {
            continue;
        }
        let per_vert = s.colors.len() == s.pos.len();
        let ucol = s.colors.first().copied().unwrap_or(0x2563eb);
        let key = MatKey {
            color: if per_vert { 0xffffff } else { ucol },
            metallic_q: 0,
            roughness_q: 350,
            opacity_q: q1000(s.opacity),
            double_sided: true,
            vertex_color: per_vert,
        };
        let b = get_or_create_bucket(&mut buckets, &mut map, key);
        let base = b.pos.len() as u32;
        for (vi, &p) in s.pos.iter().enumerate() {
            let n = s.nrm.get(vi).copied().unwrap_or([0.0, 0.0, 1.0]);
            b.pos.push(rot_vec(scene.rot, p));
            b.nrm.push(normalize3(rot_vec(scene.rot, n)));
            if per_vert {
                b.col.push(rgb_linear(s.colors[vi]));
            }
        }
        for &[i0, i1, i2] in &s.tri {
            if (i0 as usize) < s.pos.len() && (i1 as usize) < s.pos.len() && (i2 as usize) < s.pos.len() {
                b.idx.extend_from_slice(&[base + i0, base + i1, base + i2]);
            }
        }
    }

    // Remove any empty buckets
    buckets.retain(|b| !b.pos.is_empty() && !b.idx.is_empty());

    // Pack binary buffer + build glTF 2.0 JSON
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<String> = Vec::new();
    let mut accessors: Vec<String> = Vec::new();
    let mut materials: Vec<String> = Vec::new();
    let mut primitives: Vec<String> = Vec::new();

    let push_f32x3 = |bin: &mut Vec<u8>,
                      views: &mut Vec<String>,
                      accs: &mut Vec<String>,
                      data: &[[f32; 3]],
                      include_minmax: bool|
     -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let byte_off = bin.len();
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for v in data {
            for k in 0..3 {
                let x = if v[k].is_finite() { v[k] } else { 0.0 };
                mn[k] = mn[k].min(x);
                mx[k] = mx[k].max(x);
                bin.extend_from_slice(&x.to_le_bytes());
            }
        }
        let byte_len = bin.len() - byte_off;
        let bv_idx = views.len();
        views.push(format!(
            "{{\"buffer\":0,\"byteOffset\":{byte_off},\"byteLength\":{byte_len},\"target\":34962}}"
        ));
        let acc_idx = accs.len();
        if include_minmax {
            accs.push(format!(
                "{{\"bufferView\":{bv_idx},\"componentType\":5126,\"count\":{},\"type\":\"VEC3\",\"min\":[{:.6},{:.6},{:.6}],\"max\":[{:.6},{:.6},{:.6}]}}",
                data.len(),
                mn[0], mn[1], mn[2],
                mx[0], mx[1], mx[2],
            ));
        } else {
            accs.push(format!(
                "{{\"bufferView\":{bv_idx},\"componentType\":5126,\"count\":{},\"type\":\"VEC3\"}}",
                data.len()
            ));
        }
        acc_idx
    };

    let push_u32 = |bin: &mut Vec<u8>, views: &mut Vec<String>, accs: &mut Vec<String>, data: &[u32]| -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let byte_off = bin.len();
        for &v in data {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let byte_len = bin.len() - byte_off;
        let bv_idx = views.len();
        views.push(format!(
            "{{\"buffer\":0,\"byteOffset\":{byte_off},\"byteLength\":{byte_len},\"target\":34963}}"
        ));
        let acc_idx = accs.len();
        accs.push(format!(
            "{{\"bufferView\":{bv_idx},\"componentType\":5125,\"count\":{},\"type\":\"SCALAR\"}}",
            data.len()
        ));
        acc_idx
    };

    for (mi, b) in buckets.iter().enumerate() {
        let pos_acc = push_f32x3(&mut bin, &mut buffer_views, &mut accessors, &b.pos, true);
        let nrm_acc = push_f32x3(&mut bin, &mut buffer_views, &mut accessors, &b.nrm, false);
        let col_acc = if b.mat.vertex_color && b.col.len() == b.pos.len() {
            Some(push_f32x3(&mut bin, &mut buffer_views, &mut accessors, &b.col, false))
        } else {
            None
        };
        let idx_acc = push_u32(&mut bin, &mut buffer_views, &mut accessors, &b.idx);

        let rgb = rgb_linear(b.mat.color);
        let alpha = b.mat.opacity_q as f32 / 1000.0;
        let met = b.mat.metallic_q as f32 / 1000.0;
        let rough = (b.mat.roughness_q as f32 / 1000.0).clamp(0.04, 1.0);
        let mut mat_json = format!(
            "{{\"pbrMetallicRoughness\":{{\"baseColorFactor\":[{:.5},{:.5},{:.5},{:.4}],\"metallicFactor\":{:.4},\"roughnessFactor\":{:.4}}}",
            rgb[0], rgb[1], rgb[2], alpha, met, rough
        );
        if b.mat.double_sided {
            mat_json.push_str(",\"doubleSided\":true");
        }
        if alpha < 0.995 {
            mat_json.push_str(",\"alphaMode\":\"BLEND\"");
        }
        mat_json.push('}');
        materials.push(mat_json);

        let mut attrs = format!("\"POSITION\":{pos_acc},\"NORMAL\":{nrm_acc}");
        if let Some(ca) = col_acc {
            let _ = write!(attrs, ",\"COLOR_0\":{ca}");
        }
        primitives.push(format!(
            "{{\"attributes\":{{{attrs}}},\"indices\":{idx_acc},\"material\":{mi}}}"
        ));
    }

    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let json_str = if primitives.is_empty() {
        "{\"asset\":{\"version\":\"2.0\",\"generator\":\"CMDView\"},\"scene\":0,\"scenes\":[{\"nodes\":[]}]}".to_string()
    } else {
        format!(
            "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"CMDView\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"name\":\"CMDView_Scene\",\"mesh\":0}}],\"meshes\":[{{\"name\":\"CMDView_Geometry\",\"primitives\":[{}]}}],\"materials\":[{}],\"accessors\":[{}],\"bufferViews\":[{}],\"buffers\":[{{\"byteLength\":{}}}]}}",
            primitives.join(","),
            materials.join(","),
            accessors.join(","),
            buffer_views.join(","),
            bin.len()
        )
    };

    let mut json_bytes = json_str.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let has_bin = !bin.is_empty();
    let total_len = 12 + 8 + json_bytes.len() + if has_bin { 8 + bin.len() } else { 0 };
    let mut glb = Vec::with_capacity(total_len);

    // GLB header: magic ("glTF"), version (2), total byte length
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());

    // Chunk 0: JSON
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);

    // Chunk 1: BIN
    if has_bin {
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);
    }

    glb
}

pub(crate) fn save_glb(path: &Path, scene: &ExportScene) -> Result<(), String> {
    let bytes = encode_glb(scene);
    std::fs::write(path, bytes).map_err(|e| format!("Failed to write GLB {}: {e}", path.display()))
}
