//! Đọc file XYZ, PDB, MOL/SDF (V2000, V3000), MOL2 và CIF
use crate::{element, is_metal, len, sub, symbol, Atom};

/// (nguyên tử 1, nguyên tử 2, bậc); bậc 4 = liên kết thơm
pub type FileBonds = Vec<(usize, usize, u8)>;
pub type Structure = (Vec<Atom>, FileBonds);

pub fn parse(ext: &str, text: &str) -> Option<Structure> {
    let s = match ext {
        "pdb" | "ent" => pdb(text),
        "mol" | "sdf" => mol(text),
        "mol2" => mol2(text),
        "cif" | "mmcif" => cif(text),
        _ => xyz(text),
    }?;
    let n = s.0.len();
    (n > 0 && s.1.iter().all(|b| b.0 < n && b.1 < n && b.0 != b.1)).then_some(s)
}

fn atom(name: &str, x: &str, y: &str, z: &str) -> Option<Atom> {
    let num = |v: &str| v.trim().split('(').next()?.parse::<f32>().ok();
    Some(Atom { s: symbol(name.trim()), p: [num(x)?, num(y)?, num(z)?] })
}
fn words(l: &str) -> Vec<&str> { l.split_whitespace().collect() }

fn xyz(text: &str) -> Option<Structure> {
    let mut lines = text.lines();
    let n: usize = lines.next()?.trim().parse().ok()?;
    lines.next()?;
    let atoms = lines.take(n).map(|l| match words(l)[..] {
        [s, x, y, z, ..] => atom(s, x, y, z),
        _ => None,
    }).collect::<Option<Vec<_>>>()?;
    (atoms.len() == n).then_some((atoms, vec![]))
}

/// Chỉ đọc model đầu tiên; liên kết được suy ra từ khoảng cách
fn pdb(text: &str) -> Option<Structure> {
    let mut atoms = vec![];
    for l in text.lines() {
        if l.starts_with("ENDMDL") { break; }
        if !(l.starts_with("ATOM") || l.starts_with("HETATM")) { continue; }
        // Vị trí thay thế: chỉ giữ A hoặc 1
        if !matches!(l.get(16..17), Some(" " | "A" | "1") | None) { continue; }
        let mut name = l.get(76..78).unwrap_or("").trim().to_string();
        if name.is_empty() {
            // Thiếu cột nguyên tố: suy từ tên nguyên tử (cột 13-16)
            let field = l.get(12..16)?;
            let letters: String = field.chars().filter(|c| c.is_ascii_alphabetic()).collect();
            let two = !field.starts_with(' ') && !field.starts_with(|c: char| c.is_ascii_digit()) && !field.starts_with('H');
            name = letters.chars().take(if two { 2 } else { 1 }).collect();
        }
        atoms.push(atom(&name, l.get(30..38)?, l.get(38..46)?, l.get(46..54)?)?);
    }
    Some((atoms, vec![]))
}

fn mol(text: &str) -> Option<Structure> {
    let lines: Vec<&str> = text.lines().collect();
    let counts = lines.get(3)?;
    let (mut atoms, mut bonds) = (vec![], vec![]);
    let order = |t: &str| match t.trim() { "2" => 2, "3" => 3, "4" => 4, _ => 1 };
    let index = |t: &str| t.trim().parse::<usize>().ok()?.checked_sub(1);
    if counts.contains("V3000") {
        let mut block = "";
        for l in lines.iter().filter_map(|l| l.strip_prefix("M  V30 ")) {
            let w = words(l);
            match w[..] {
                ["BEGIN", b, ..] => block = b,
                ["END", ..] => block = "",
                [_, s, x, y, z, ..] if block == "ATOM" => atoms.push(atom(s, x, y, z)?),
                [_, t, a, b, ..] if block == "BOND" => bonds.push((index(a)?, index(b)?, order(t))),
                _ => {}
            }
        }
    } else {
        let na: usize = counts.get(0..3)?.trim().parse().ok()?;
        let nb: usize = counts.get(3..6)?.trim().parse().ok()?;
        for l in lines.get(4..4 + na)? {
            let w = words(l);
            atoms.push(atom(w.get(3)?, w[0], w[1], w[2])?);
        }
        for l in lines.get(4 + na..4 + na + nb)? {
            bonds.push((index(l.get(0..3)?)?, index(l.get(3..6)?)?, order(l.get(6..9)?)));
        }
    }
    Some((atoms, bonds))
}

/// Chỉ đọc phân tử đầu tiên
fn mol2(text: &str) -> Option<Structure> {
    let (mut atoms, mut bonds, mut section, mut molecules) = (vec![], vec![], "", 0);
    for l in text.lines() {
        if let Some(name) = l.trim().strip_prefix("@<TRIPOS>") {
            section = name;
            molecules += (name == "MOLECULE") as u32;
            if molecules > 1 { break; }
            continue;
        }
        let w = words(l);
        if section == "ATOM" && w.len() >= 6 {
            atoms.push(atom(w[5].split('.').next()?, w[2], w[3], w[4])?);
        } else if section == "BOND" && w.len() >= 4 && w[3] != "nc" {
            let index = |t: &str| t.parse::<usize>().ok()?.checked_sub(1);
            let order = match w[3] { "2" => 2, "3" => 3, "ar" => 4, _ => 1 };
            bonds.push((index(w[1])?, index(w[2])?, order));
        }
    }
    Some((atoms, bonds))
}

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
fn symop(text: &str) -> Option<[[f32; 4]; 3]> {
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

/// Đọc khối dữ liệu đầu tiên có tọa độ nguyên tử
fn cif(text: &str) -> Option<Structure> {
    let t = tokens(text);
    let special = |w: &str| w.starts_with('_') || w.eq_ignore_ascii_case("loop_") || w.to_lowercase().starts_with("data_");
    let tag = |w: &str| w.to_lowercase().replace('.', "_");
    let mut cell = [0.0f32; 6];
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
    let atoms = if cartesian { sites.into_iter().map(|(s, p)| Atom { s, p }).collect() } else { grow(cell, ops, sites)? };
    Some((atoms, vec![]))
}

/// Từ phần bất đối xứng, dựng các phân tử hoàn chỉnh (không lặp vô hạn với polymer)
fn grow(cell: [f32; 6], mut ops: Vec<[[f32; 4]; 3]>, sites: Vec<(String, [f32; 3])>) -> Option<Vec<Atom>> {
    let [a, b, c, al, be, ga] = cell;
    if a <= 0.0 || b <= 0.0 || c <= 0.0 { return None; }
    let (ca, cb, cg, sg) = (al.to_radians().cos(), be.to_radians().cos(), ga.to_radians().cos(), ga.to_radians().sin());
    let cy = c * (ca - cb * cg) / sg;
    let cz = (c * c - (c * cb).powi(2) - cy * cy).sqrt();
    let cart = |f: [f32; 3]| [a * f[0] + b * cg * f[1] + c * cb * f[2], b * sg * f[1] + cy * f[2], cz * f[2]];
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
    let mut used = vec![false; unit.len()];
    let mut out: Vec<(usize, [f32; 3])> = vec![];
    let mut head = 0;
    for (seed, pos) in seeds {
        if used[seed] { continue; }
        used[seed] = true;
        out.push((seed, pos));
        while head < out.len() {
            let (i, p) = out[head];
            head += 1;
            for (j, u) in unit.iter().enumerate() {
                if used[j] { continue; }
                let (image, d) = near(p, u.1);
                let (x, y) = (unit[i].0.as_str(), u.0.as_str());
                let tolerance = if is_metal(x) || is_metal(y) { 0.45 } else { 0.4 };
                if d > 0.4 && d < element(x).1 + element(y).1 + tolerance && !(x == "H" && y == "H") {
                    used[j] = true;
                    out.push((j, image));
                }
            }
        }
    }
    Some(out.into_iter().map(|(i, f)| Atom { s: unit[i].0.clone(), p: cart(f) }).collect())
}
