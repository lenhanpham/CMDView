//! Đọc file XYZ, PDB, MOL/SDF (V2000, V3000), MOL2, CIF và output Gaussian/ORCA (.log, .out)
//! Thiết kế dạng `Structure` mở rộng được để dễ bổ sung thêm các định dạng khác (GRO, POSCAR/CONTCAR, ...)
use crate::{element, is_metal, len, sub, symbol, Atom};
use std::io::{BufRead, BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::Path;

/// (nguyên tử 1, nguyên tử 2, bậc); bậc 4 = liên kết thơm
pub type FileBonds = Vec<(usize, usize, u8)>;

/// Cấu trúc đã nạp: nguyên tử, liên kết từ file (nếu có) và thông số ô mạng đơn vị `[a, b, c, alpha, beta, gamma]`
pub struct Structure {
    pub atoms: Vec<Atom>,
    pub bonds: FileBonds,
    pub cell: Option<[f64; 6]>,
}

const OUTPUT_CHUNK: usize = 64 * 1024;
const OUTPUT_OVERLAP: usize = 64;

/// Nhận diện định dạng từ đường dẫn (hỗ trợ cả đuôi mở rộng lẫn tên file đặc biệt trong tương lai như POSCAR/CONTCAR)
pub fn format_id(path: &Path) -> String {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if !ext.is_empty() {
            return ext.to_ascii_lowercase();
        }
    }
    path.file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

/// Chuyển thông số ô mạng `[a, b, c, alpha, beta, gamma]` (Å, độ) thành 3 vector cơ sở `[va, vb, vc]`
pub fn cell_vectors(cell: [f64; 6]) -> Option<[[f32; 3]; 3]> {
    let [a, b, c, al, be, ga] = cell;
    if !cell.iter().all(|v| v.is_finite()) || a <= 0.0 || b <= 0.0 || c <= 0.0 {
        return None;
    }
    if al <= 0.0 || al >= 180.0 || be <= 0.0 || be >= 180.0 || ga <= 0.0 || ga >= 180.0 {
        return None;
    }
    let ca = al.to_radians().cos();
    let cb = be.to_radians().cos();
    let cg = ga.to_radians().cos();
    let sg = ga.to_radians().sin();
    if sg.abs() < 1e-6 {
        return None;
    }
    let cy = c * (ca - cb * cg) / sg;
    let cz2 = c * c - (c * cb).powi(2) - cy * cy;
    if cz2 <= 0.0 {
        return None;
    }
    let cz = cz2.sqrt();
    Some([
        [a as f32, 0.0, 0.0],
        [(b * cg) as f32, (b * sg) as f32, 0.0],
        [(c * cb) as f32, cy as f32, cz as f32],
    ])
}

/// Phân tích dòng PDB `CRYST1` -> `[a, b, c, alpha, beta, gamma]`
pub fn parse_cryst1(line: &str) -> Option<[f64; 6]> {
    if !line.starts_with("CRYST1") {
        return None;
    }
    let fixed = || -> Option<[f64; 6]> {
        let a = line.get(6..15)?.trim().parse::<f64>().ok()?;
        let b = line.get(15..24)?.trim().parse::<f64>().ok()?;
        let c = line.get(24..33)?.trim().parse::<f64>().ok()?;
        let al = line.get(33..40)?.trim().parse::<f64>().ok()?;
        let be = line.get(40..47)?.trim().parse::<f64>().ok()?;
        let ga = line.get(47..54)?.trim().parse::<f64>().ok()?;
        Some([a, b, c, al, be, ga])
    };
    let vals = fixed().or_else(|| {
        let w: Vec<&str> = line.split_whitespace().collect();
        if w.len() < 7 { return None; }
        Some([
            w[1].parse().ok()?,
            w[2].parse().ok()?,
            w[3].parse().ok()?,
            w[4].parse().ok()?,
            w[5].parse().ok()?,
            w[6].parse().ok()?,
        ])
    })?;
    cell_vectors(vals).map(|_| vals)
}

/// Phân tích chuỗi `Lattice="ax ay az bx by bz cx cy cz"` trong dòng chú thích extended-XYZ
pub fn parse_extxyz_lattice(comment: &str) -> Option<[f64; 6]> {
    let lower = comment.to_ascii_lowercase();
    let idx = lower.find("lattice=")?;
    let rest = &comment[idx + 8..];
    let inner = if let Some(after) = rest.strip_prefix('"') {
        after.split('"').next()?
    } else if let Some(after) = rest.strip_prefix('\'') {
        after.split('\'').next()?
    } else {
        rest
    };
    let nums: Vec<f64> = inner
        .split_whitespace()
        .take(9)
        .map(|s| s.parse::<f64>().ok())
        .collect::<Option<Vec<_>>>()?;
    if nums.len() != 9 || !nums.iter().all(|v| v.is_finite()) {
        return None;
    }
    let va = [nums[0], nums[1], nums[2]];
    let vb = [nums[3], nums[4], nums[5]];
    let vc = [nums[6], nums[7], nums[8]];
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let dot64 = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let (a, b, c) = (norm(va), norm(vb), norm(vc));
    if a <= 0.0 || b <= 0.0 || c <= 0.0 {
        return None;
    }
    let angle = |u: [f64; 3], v: [f64; 3], lu: f64, lv: f64| {
        (dot64(u, v) / (lu * lv)).clamp(-1.0, 1.0).acos().to_degrees()
    };
    let vals = [a, b, c, angle(vb, vc, b, c), angle(va, vc, a, c), angle(va, vb, a, b)];
    cell_vectors(vals).map(|_| vals)
}

/// Đọc cấu trúc từ đường dẫn file:
/// - Gaussian/ORCA (.log, .out): đọc ngược từ cuối theo từng khối 64 KB
/// - XYZ/PDB: đọc luồng đúng khung hình đầu tiên (tránh nạp toàn bộ file quỹ đạo lớn vào RAM)
pub fn open(path: &Path) -> Option<Structure> {
    let ext = format_id(path);
    match ext.as_str() {
        "log" | "out" => {
            let mut file = std::fs::File::open(path).ok()?;
            let len = file.metadata().ok()?.len();
            return parse_output_reader(&mut file, len, OUTPUT_CHUNK);
        }
        "xyz" => {
            let file = std::fs::File::open(path).ok()?;
            let mut reader = BufReader::new(file);
            return xyz_first_frame(&mut reader);
        }
        "pdb" | "ent" => {
            let file = std::fs::File::open(path).ok()?;
            let mut reader = BufReader::new(file);
            return pdb_first_frame(&mut reader);
        }
        _ => {}
    }
    let bytes = std::fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    parse(&ext, &text)
}

pub fn parse(ext: &str, text: &str) -> Option<Structure> {
    let s = match ext {
        "pdb" | "ent" => pdb(text),
        "mol" | "sdf" => mol(text),
        "mol2" => mol2(text),
        "cif" | "mmcif" => cif(text),
        "log" | "out" => {
            let bytes = text.as_bytes();
            let mut cur = Cursor::new(bytes);
            parse_output_reader(&mut cur, bytes.len() as u64, OUTPUT_CHUNK)
        }
        _ => xyz(text),
    }?;
    let n = s.atoms.len();
    (n > 0 && s.bonds.iter().all(|b| b.0 < n && b.1 < n && b.0 != b.1)).then_some(s)
}

fn atom(name: &str, x: &str, y: &str, z: &str) -> Option<Atom> {
    let num = |v: &str| v.trim().split('(').next()?.parse::<f32>().ok();
    Some(Atom { s: symbol(name.trim()), p: [num(x)?, num(y)?, num(z)?] })
}
fn words(l: &str) -> Vec<&str> { l.split_whitespace().collect() }

fn xyz_first_frame<R: BufRead>(reader: &mut R) -> Option<Structure> {
    let mut raw = Vec::new();
    let first = loop {
        let line = read_lossy_line(reader, &mut raw)?;
        if !line.trim().is_empty() {
            break line;
        }
    };
    let n: usize = first.trim().parse().ok()?;
    if n == 0 {
        return None;
    }
    let comment = read_lossy_line(reader, &mut raw)?;
    let cell = parse_extxyz_lattice(&comment);
    let mut atoms = Vec::with_capacity(n);
    for _ in 0..n {
        let l = read_lossy_line(reader, &mut raw)?;
        let a = match words(&l)[..] {
            [s, x, y, z, ..] => atom(s, x, y, z)?,
            _ => return None,
        };
        atoms.push(a);
    }
    Some(Structure { atoms, bonds: vec![], cell })
}

fn xyz(text: &str) -> Option<Structure> {
    let mut cur = Cursor::new(text.as_bytes());
    xyz_first_frame(&mut cur)
}

fn parse_pdb_atom_line(l: &str) -> Option<Atom> {
    if !(l.starts_with("ATOM") || l.starts_with("HETATM")) {
        return None;
    }
    // Vị trí thay thế: chỉ giữ A hoặc 1
    if !matches!(l.get(16..17), Some(" " | "A" | "1") | None) {
        return None;
    }
    let mut name = l.get(76..78).unwrap_or("").trim().to_string();
    if name.is_empty() {
        // Thiếu cột nguyên tố: suy từ tên nguyên tử (cột 13-16)
        let field = l.get(12..16)?;
        let letters: String = field.chars().filter(|c| c.is_ascii_alphabetic()).collect();
        let two = !field.starts_with(' ')
            && !field.starts_with(|c: char| c.is_ascii_digit())
            && !field.starts_with('H');
        name = letters.chars().take(if two { 2 } else { 1 }).collect();
    }
    atom(&name, l.get(30..38)?, l.get(38..46)?, l.get(46..54)?)
}

/// Chỉ đọc model/frame đầu tiên; liên kết được suy ra từ khoảng cách
fn pdb_first_frame<R: BufRead>(reader: &mut R) -> Option<Structure> {
    let mut raw = Vec::new();
    let mut atoms = vec![];
    let mut cell = None;
    while let Some(l) = read_lossy_line(reader, &mut raw) {
        if l.starts_with("ENDMDL") || (l.trim() == "END" && !atoms.is_empty()) {
            break;
        }
        if l.starts_with("CRYST1") && cell.is_none() {
            cell = parse_cryst1(&l);
            continue;
        }
        if !(l.starts_with("ATOM") || l.starts_with("HETATM")) {
            continue;
        }
        if !matches!(l.get(16..17), Some(" " | "A" | "1") | None) {
            continue;
        }
        atoms.push(parse_pdb_atom_line(&l)?);
    }
    (!atoms.is_empty()).then_some(Structure { atoms, bonds: vec![], cell })
}

fn pdb(text: &str) -> Option<Structure> {
    let mut cur = Cursor::new(text.as_bytes());
    pdb_first_frame(&mut cur)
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
    Some(Structure { atoms, bonds, cell: None })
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
    Some(Structure { atoms, bonds, cell: None })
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

fn is_identity_op(m: &[[f32; 4]; 3]) -> bool {
    let id = [[1.0f32, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    (0..3).all(|r| (0..4).all(|c| (m[r][c] - id[r][c]).abs() < 1e-5))
}

/// Đọc khối dữ liệu đầu tiên có tọa độ nguyên tử
fn cif(text: &str) -> Option<Structure> {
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
    let valid_cell = cell_vectors(cell).map(|_| cell);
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

#[derive(Clone, Copy)]
enum OutputKind {
    Gaussian,
    Orca,
}

const HEADERS: [(&[u8], OutputKind); 4] = [
    (b"Standard orientation:", OutputKind::Gaussian),
    (b"Input orientation:", OutputKind::Gaussian),
    (b"Z-Matrix orientation:", OutputKind::Gaussian),
    (b"CARTESIAN COORDINATES (ANGSTROEM)", OutputKind::Orca),
];

fn is_dashes(line: &str) -> bool {
    let t = line.trim();
    t.len() >= 10 && t.bytes().all(|b| b == b'-')
}

fn read_lossy_line<R: BufRead>(reader: &mut R, buf: &mut Vec<u8>) -> Option<String> {
    buf.clear();
    let n = reader.read_until(b'\n', buf).ok()?;
    (n > 0).then(|| String::from_utf8_lossy(buf).into_owned())
}

/// Đọc ngược từ cuối file theo từng khối `chunk_size` để trích xuất bộ tọa độ cuối cùng (Gaussian / ORCA)
pub fn parse_output_reader<R: Read + Seek>(file: &mut R, len: u64, chunk_size: usize) -> Option<Structure> {
    if len == 0 { return None; }
    let chunk_size = chunk_size.max(OUTPUT_OVERLAP);
    let mut buf = vec![0u8; chunk_size + OUTPUT_OVERLAP];
    let mut pos = len;
    let mut fallback: Option<Vec<Atom>> = None;

    while pos > 0 {
        let start = pos.saturating_sub(chunk_size as u64);
        let read_end = pos.saturating_add(OUTPUT_OVERLAP as u64).min(len);
        let buf_len = (read_end - start) as usize;
        let fresh_len = (pos - start) as usize;

        file.seek(SeekFrom::Start(start)).ok()?;
        file.read_exact(&mut buf[..buf_len]).ok()?;

        // Tìm tất cả tiêu đề khối tọa độ bắt đầu trong vùng mới đọc [0..fresh_len)
        let mut hits: Vec<(usize, OutputKind)> = vec![];
        for &(needle, kind) in &HEADERS {
            if buf_len < needle.len() { continue; }
            let limit = fresh_len.min(buf_len - needle.len() + 1);
            let first = needle[0];
            let mut i = 0;
            while i < limit {
                if buf[i] == first && buf[i..i + needle.len()] == *needle {
                    hits.push((i, kind));
                    i += needle.len();
                } else {
                    i += 1;
                }
            }
        }
        // Duyệt từ dưới lên trên (offset lớn nhất trước)
        hits.sort_by(|a, b| b.0.cmp(&a.0));

        for (idx, kind) in hits {
            let offset = start + idx as u64;
            if let Some((atoms, complete)) = parse_block_at(file, offset, kind) {
                if !atoms.is_empty() {
                    if complete {
                        return Some(Structure { atoms, bonds: vec![], cell: None });
                    }
                    if fallback.is_none() {
                        fallback = Some(atoms);
                    }
                }
            }
        }
        pos = start;
    }
    fallback.map(|atoms| Structure { atoms, bonds: vec![], cell: None })
}

fn parse_block_at<R: Read + Seek>(file: &mut R, offset: u64, kind: OutputKind) -> Option<(Vec<Atom>, bool)> {
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut reader = BufReader::new(file);
    match kind {
        OutputKind::Gaussian => parse_gaussian_block(&mut reader),
        OutputKind::Orca => parse_orca_block(&mut reader),
    }
}

fn parse_gaussian_block<R: BufRead>(reader: &mut R) -> Option<(Vec<Atom>, bool)> {
    let mut raw = Vec::new();
    let header = read_lossy_line(reader, &mut raw)?;
    if !matches!(
        header.trim(),
        "Standard orientation:" | "Input orientation:" | "Z-Matrix orientation:"
    ) {
        return None;
    }
    // Bỏ qua 2 dòng phân cách '-----' bao quanh tiêu đề cột
    let mut dashes = 0;
    for _ in 0..6 {
        let line = read_lossy_line(reader, &mut raw)?;
        if is_dashes(&line) {
            dashes += 1;
            if dashes == 2 { break; }
        }
    }
    if dashes < 2 { return None; }

    let mut atoms = vec![];
    while let Some(line) = read_lossy_line(reader, &mut raw) {
        if is_dashes(&line) {
            return (!atoms.is_empty()).then_some((atoms, true));
        }
        let w = words(&line);
        let parsed = match w[..] {
            // Gaussian 03/09/16: Center, Atomic Number, Atomic Type, X, Y, Z
            [center, z, atype, x, y, zc]
                if center.parse::<usize>().is_ok() && atype.parse::<i32>().is_ok() =>
            {
                let z_num: i32 = z.parse().ok()?;
                Some((z_num, z, x, y, zc))
            }
            // Gaussian 98: Center, Atomic Number, X, Y, Z
            [center, z, x, y, zc] if center.parse::<usize>().is_ok() => {
                let z_num: i32 = z.parse().ok()?;
                Some((z_num, z, x, y, zc))
            }
            _ => None,
        }?;
        let (z_num, z_str, x, y, zc) = parsed;
        if z_num <= 0 { continue; } // Bỏ nguyên tử giả (X / Bq)
        atoms.push(atom(z_str, x, y, zc)?);
    }
    (!atoms.is_empty()).then_some((atoms, false))
}

fn parse_orca_block<R: BufRead>(reader: &mut R) -> Option<(Vec<Atom>, bool)> {
    let mut raw = Vec::new();
    let header = read_lossy_line(reader, &mut raw)?;
    if header.trim() != "CARTESIAN COORDINATES (ANGSTROEM)" {
        return None;
    }
    let sep = read_lossy_line(reader, &mut raw)?;
    if !is_dashes(&sep) { return None; }

    let mut atoms = vec![];
    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let trimmed = line.trim();
        if trimmed.is_empty() || is_dashes(trimmed) {
            return (!atoms.is_empty()).then_some((atoms, true));
        }
        let w = words(trimmed);
        if let [sym, x, y, z] = w[..] {
            if sym.as_bytes().first().is_some_and(|b| b.is_ascii_alphabetic()) {
                if sym.eq_ignore_ascii_case("DA") { continue; } // Bỏ nguyên tử giả (DA)
                if let Some(a) = atom(sym, x, y, z) {
                    atoms.push(a);
                    continue;
                }
            }
        }
        return (!atoms.is_empty()).then_some((atoms, true));
    }
    (!atoms.is_empty()).then_some((atoms, false))
}
