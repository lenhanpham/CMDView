//! Phân tích và chuyển đổi thông số ô mạng đơn vị `[a, b, c, alpha, beta, gamma]`.

/// Chuyển thông số ô mạng `[a, b, c, alpha, beta, gamma]` (Å, độ) thành 3 vector cơ sở `[va, vb, vc]` (`f64`).
pub fn cell_vectors_f64(cell: [f64; 6]) -> Option<[[f64; 3]; 3]> {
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
        [a, 0.0, 0.0],
        [b * cg, b * sg, 0.0],
        [c * cb, cy, cz],
    ])
}

/// Chuyển thông số ô mạng `[a, b, c, alpha, beta, gamma]` (Å, độ) thành 3 vector cơ sở `[va, vb, vc]`
pub fn cell_vectors(cell: [f64; 6]) -> Option<[[f32; 3]; 3]> {
    cell_vectors_f64(cell).map(|vs| vs.map(|v| [v[0] as f32, v[1] as f32, v[2] as f32]))
}

/// Returns `true` for the standard 1x1x1 Å, 90x90x90° placeholder cell written by cryo-EM/NMR PDB/mmCIF files.
pub fn is_placeholder_unit_cell(cell: [f64; 6]) -> bool {
    let [a, b, c, al, be, ga] = cell;
    (a - 1.0).abs() < 1e-3
        && (b - 1.0).abs() < 1e-3
        && (c - 1.0).abs() < 1e-3
        && (al - 90.0).abs() < 1e-2
        && (be - 90.0).abs() < 1e-2
        && (ga - 90.0).abs() < 1e-2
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
    if is_placeholder_unit_cell(vals) {
        return None;
    }
    cell_vectors(vals).map(|_| vals)
}

/// Chuyển 3 vector cơ sở `[va, vb, vc]` (Å) thành `[a, b, c, alpha, beta, gamma]`
pub fn cell_from_vectors(va: [f64; 3], vb: [f64; 3], vc: [f64; 3]) -> Option<[f64; 6]> {
    if !va.iter().chain(&vb).chain(&vc).all(|v| v.is_finite()) {
        return None;
    }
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
    if is_placeholder_unit_cell(vals) {
        return None;
    }
    cell_vectors(vals).map(|_| vals)
}

/// Converts a Cartesian point `p` into fractional coordinates with respect to basis `[va, vb, vc]`
pub fn cart_to_frac(va: [f64; 3], vb: [f64; 3], vc: [f64; 3], p: [f64; 3]) -> Option<[f64; 3]> {
    // Solve M * f = p where columns of M are va, vb, vc
    let c0 = [
        vb[1] * vc[2] - vb[2] * vc[1],
        vb[2] * vc[0] - vb[0] * vc[2],
        vb[0] * vc[1] - vb[1] * vc[0],
    ];
    let det = va[0] * c0[0] + va[1] * c0[1] + va[2] * c0[2];
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c1 = [
        vc[1] * va[2] - vc[2] * va[1],
        vc[2] * va[0] - vc[0] * va[2],
        vc[0] * va[1] - vc[1] * va[0],
    ];
    let c2 = [
        va[1] * vb[2] - va[2] * vb[1],
        va[2] * vb[0] - va[0] * vb[2],
        va[0] * vb[1] - va[1] * vb[0],
    ];
    let fx = (p[0] * c0[0] + p[1] * c0[1] + p[2] * c0[2]) * inv_det;
    let fy = (p[0] * c1[0] + p[1] * c1[1] + p[2] * c1[2]) * inv_det;
    let fz = (p[0] * c2[0] + p[1] * c2[1] + p[2] * c2[2]) * inv_det;
    (fx.is_finite() && fy.is_finite() && fz.is_finite()).then_some([fx, fy, fz])
}

/// Converts fractional coordinates `f` into canonical Cartesian coordinates aligned with `cell_vectors(cell)`
pub fn frac_to_canon(cell: [f64; 6], f: [f64; 3]) -> Option<[f32; 3]> {
    let [va, vb, vc] = cell_vectors(cell)?;
    let (fx, fy, fz) = (f[0] as f32, f[1] as f32, f[2] as f32);
    Some([
        va[0] * fx + vb[0] * fy + vc[0] * fz,
        va[1] * fx + vb[1] * fy + vc[1] * fz,
        va[2] * fx + vb[2] * fy + vc[2] * fz,
    ])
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
    if nums.len() != 9 {
        return None;
    }
    cell_from_vectors(
        [nums[0], nums[1], nums[2]],
        [nums[3], nums[4], nums[5]],
        [nums[6], nums[7], nums[8]],
    )
}

/// Phân tích dòng vector ô mạng cuối khung hình GRO (3 số trực giao hoặc 9 số tam tà, đơn vị nm -> Å)
pub fn parse_gro_box(line: &str) -> Option<[f64; 6]> {
    let nums: Vec<f64> = line
        .split_whitespace()
        .map(|s| s.parse::<f64>().ok())
        .collect::<Option<Vec<_>>>()?;
    let (va, vb, vc) = match nums.as_slice() {
        [v1x, v2y, v3z] => (
            [*v1x * 10.0, 0.0, 0.0],
            [0.0, *v2y * 10.0, 0.0],
            [0.0, 0.0, *v3z * 10.0],
        ),
        [v1x, v2y, v3z, v1y, v1z, v2x, v2z, v3x, v3y, ..] => (
            [*v1x * 10.0, *v1y * 10.0, *v1z * 10.0],
            [*v2x * 10.0, *v2y * 10.0, *v2z * 10.0],
            [*v3x * 10.0, *v3y * 10.0, *v3z * 10.0],
        ),
        _ => return None,
    };
    cell_from_vectors(va, vb, vc)
}
