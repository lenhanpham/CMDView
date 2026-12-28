//! Parser định dạng CIF / mmCIF (giữ nguyên thứ tự nguyên tử với ô P1, mở rộng đối xứng cho tinh thể).

use super::{atom, Structure};
use crate::chem::{element, is_metal, len, sub, Atom};
use crate::io::cell::cell_vectors;

/// Tách từ kiểu CIF: chú thích #, chuỗi trong nháy, khối văn bản giữa hai dấu ;
fn tokens(text: &str) -> Vec<String> {
    let mut out = vec![];
    let mut block: Option<String> = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(';') {
            match block.take() {
                Some(b) => out.push(b),
                None => block = Some(rest.to_string()),
            }
            continue;
        }
        if let Some(b) = &mut block { b.push_str(line); continue; }
        let mut chars = line.chars().peekable();
        while let Some(c) = chars.next() {
            if c.is_whitespace() { continue; }
            if c == '#' { break; }
            let mut word = String::new();
            if c == '\'' || c == '"' {
                while let Some(d) = chars.next() {
                    if d == c && chars.peek().map_or(true, |n| n.is_whitespace()) { break; }
                    word.push(d);
                }
            } else {
                word.push(c);
                while let Some(d) = chars.next_if(|d| !d.is_whitespace()) { word.push(d); }
            }
            out.push(word);
        }
    }
    out
}

/// Một phép đối xứng "-x+1/2,y,z": mỗi hàng gồm [hệ số x, y, z, tịnh tiến]
pub(crate) fn symop(text: &str) -> Option<[[f32; 4]; 3]> {
    let mut m = [[0.0f32; 4]; 3];
    let clean = text.replace(' ', "").to_lowercase();
    let parts: Vec<&str> = clean.split(',').collect();
    if parts.len() != 3 { return None; }
    for (row, part) in m.iter_mut().zip(parts) {
        for term in part.replace('-', "+-").split('+').filter(|t| !t.is_empty()) {
            let sign = if term.starts_with('-') { -1.0 } else { 1.0 };
            let t = term.trim_start_matches('-');
            if let Some(k) = ["x", "y", "z"].iter().position(|v| *v == t) {
                row[k] = sign;
            } else {
                let mut f = t.split('/');
                let top: f32 = f.next()?.parse().ok()?;
                let bottom: f32 = f.next().map_or(Some(1.0), |b| b.parse().ok())?;
                row[3] += sign * top / bottom;
            }
        }
    }
    Some(m)
}

pub(crate) fn is_identity_op(m: &[[f32; 4]; 3]) -> bool {
    let id = [[1.0f32, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    (0..3).all(|r| (0..4).all(|c| (m[r][c] - id[r][c]).abs() < 1e-5))
}

/// Đọc khối dữ liệu đầu tiên có tọa độ nguyên tử
pub(crate) fn cif(text: &str) -> Option<Structure> {
    let t = tokens(text);
    let special = |w: &str| w.starts_with('_') || w.eq_ignore_ascii_case("loop_") || w.to_lowercase().starts_with("data_");
    let tag = |w: &str| w.to_lowercase().replace('.', "_");
    let mut cell = [0.0f64; 6];
    let mut ops = vec![];
    let mut sites: Vec<(String, [f32; 3])> = vec![];
    let mut cartesian = false;
    let mut i = 0;
    while i < t.len() {
        if t[i].to_lowercase().starts_with("data_") {
            if !sites.is_empty() { break; }
            cell = [0.0; 6];
            ops.clear();
            i += 1;
        } else if t[i].eq_ignore_ascii_case("loop_") {
            i += 1;
            let mut tags = vec![];
            while i < t.len() && t[i].starts_with('_') { tags.push(tag(&t[i])); i += 1; }
            let start = i;
            while i < t.len() && !special(&t[i]) { i += 1; }
            if tags.is_empty() { continue; }
            let col = |names: &[&str]| names.iter().find_map(|n| tags.iter().position(|t| t == n));
            let rows = t[start..i].chunks_exact(tags.len());
            if let Some(c) = col(&["_symmetry_equiv_pos_as_xyz", "_space_group_symop_operation_xyz"]) {
                ops = rows.clone().filter_map(|r| symop(&r[c])).collect();
            }
            let fract = [col(&["_atom_site_fract_x"]), col(&["_atom_site_fract_y"]), col(&["_atom_site_fract_z"])];
            let cart = [col(&["_atom_site_cartn_x"]), col(&["_atom_site_cartn_y"]), col(&["_atom_site_cartn_z"])];
            let name = col(&["_atom_site_type_symbol", "_atom_site_label"]);
            let group = col(&["_atom_site_disorder_group", "_atom_site_label_alt_id"]);
            let model = col(&["_atom_site_pdbx_pdb_model_num"]);
            let (xyz, is_cart) = if fract[0].is_some() { (fract, false) } else { (cart, true) };
            let (Some(n), [Some(x), Some(y), Some(z)]) = (name, xyz) else { continue };
            cartesian = is_cart;
            for r in rows {
                // Bỏ phần rối loạn (disorder) phụ và các model khác
                if group.is_some_and(|g| !matches!(r[g].as_str(), "." | "?" | "1" | "A")) { continue; }
                if model.is_some_and(|m| r[m] != "1") { continue; }
                let a = atom(&r[n], &r[x], &r[y], &r[z])?;
                sites.push((a.s, a.p));
            }
        } else if t[i].starts_with('_') && i + 1 < t.len() {
            let keys = ["_cell_length_a", "_cell_length_b", "_cell_length_c", "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma"];
            if let Some(k) = keys.iter().position(|k| *k == tag(&t[i])) {
                cell[k] = t[i + 1].split('(').next()?.parse().unwrap_or(0.0);
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    let valid_cell = cell_vectors(cell)
        .filter(|_| !(cartesian && crate::io::cell::is_placeholder_unit_cell(cell)))
        .map(|_| cell);
    let atoms = if cartesian {
        sites.into_iter().map(|(s, p)| Atom { s, p }).collect()
    } else if ops.is_empty() || (ops.len() == 1 && is_identity_op(&ops[0])) {
        // Ô P1 không cần mở rộng đối xứng: giữ nguyên thứ tự nguyên tử gốc (khớp trực tiếp với quỹ đạo DCD)
        let [va, vb, vc] = cell_vectors(cell)?;
        sites
            .into_iter()
            .map(|(s, f)| Atom {
                s,
                p: [
                    va[0] * f[0] + vb[0] * f[1] + vc[0] * f[2],
                    va[1] * f[0] + vb[1] * f[1] + vc[1] * f[2],
                    va[2] * f[0] + vb[2] * f[1] + vc[2] * f[2],
                ],
            })
            .collect()
    } else {
        grow(cell, ops, sites)?
    };
    Some(Structure { atoms, bonds: vec![], cell: valid_cell })
}

/// Từ phần bất đối xứng, dựng các phân tử hoàn chỉnh (không lặp vô hạn với polymer)
fn grow(cell: [f64; 6], mut ops: Vec<[[f32; 4]; 3]>, sites: Vec<(String, [f32; 3])>) -> Option<Vec<Atom>> {
    let [va, vb, vc] = cell_vectors(cell)?;
    let cart = |f: [f32; 3]| [
        va[0] * f[0] + vb[0] * f[1] + vc[0] * f[2],
        va[1] * f[0] + vb[1] * f[1] + vc[1] * f[2],
        va[2] * f[0] + vb[2] * f[1] + vc[2] * f[2],
    ];
    if ops.is_empty() { ops.push([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]); }
    // Khoảng cách tới ảnh gần nhất: trả về (vị trí ảnh của q cạnh p, khoảng cách)
    let near = |p: [f32; 3], q: [f32; 3]| {
        let image = [0, 1, 2].map(|k| q[k] - (q[k] - p[k]).round());
        (image, len(sub(cart(image), cart(p))))
    };
    // Áp dụng đối xứng, bỏ các vị trí trùng nhau
    let mut unit: Vec<(String, [f32; 3])> = vec![];
    let mut seeds = vec![];
    for (s, p) in &sites {
        for (n, m) in ops.iter().enumerate() {
            let q = m.map(|r| r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3]);
            if let Some(k) = unit.iter().position(|u| u.0 == *s && near(u.1, q).1 < 0.3) {
                if n == 0 { seeds.push((k, q)); }
            } else {
                if n == 0 { seeds.push((unit.len(), q)); }
                unit.push((s.clone(), q));
            }
            if unit.len() > 20_000 { return None; }
        }
    }
    let mut placed: Vec<Option<[f32; 3]>> = vec![None; unit.len()];
    let mut queue: Vec<(usize, [f32; 3])> = vec![];
    let mut head = 0;
    for (seed, pos) in seeds {
        if placed[seed].is_some() { continue; }
        placed[seed] = Some(pos);
        queue.push((seed, pos));
        while head < queue.len() {
            let (i, p) = queue[head];
            head += 1;
            for (j, u) in unit.iter().enumerate() {
                if placed[j].is_some() { continue; }
                let (image, d) = near(p, u.1);
                let (x, y) = (unit[i].0.as_str(), u.0.as_str());
                let tolerance = if is_metal(x) || is_metal(y) { 0.45 } else { 0.4 };
                if d > 0.4 && d < element(x).1 + element(y).1 + tolerance && !(x == "H" && y == "H") {
                    placed[j] = Some(image);
                    queue.push((j, image));
                }
            }
        }
    }
    Some(
        placed
            .into_iter()
            .enumerate()
            .filter_map(|(i, pos)| pos.map(|f| Atom { s: unit[i].0.clone(), p: cart(f) }))
            .collect(),
    )
}

