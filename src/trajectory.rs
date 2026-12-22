//! Trích xuất chuỗi tọa độ và năng lượng (Optimization, IRC, Scan) từ output Gaussian và ORCA
//! Đọc tuần tự từng dòng bằng BufReader để xử lý mượt các file output lớn mà không tốn RAM.
use crate::{symbol, Atom};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub const HARTREE_TO_KCAL: f64 = 627.5094740631;
pub const HARTREE_TO_KJ: f64 = 2625.4996394799;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Program {
    Gaussian,
    Orca,
    Xyz,
    Pdb,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum CalcKind {
    Optimization,
    Irc,
    Scan,
    Trajectory,
}

impl CalcKind {
    pub fn title(self) -> &'static str {
        match self {
            CalcKind::Optimization => "Optimization",
            CalcKind::Irc => "IRC",
            CalcKind::Scan => "Scan",
            CalcKind::Trajectory => "Trajectory",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum EnergyUnit {
    KcalMol,
    KjMol,
    Hartree,
}

impl EnergyUnit {
    pub fn next(self) -> Self {
        match self {
            EnergyUnit::KcalMol => EnergyUnit::KjMol,
            EnergyUnit::KjMol => EnergyUnit::Hartree,
            EnergyUnit::Hartree => EnergyUnit::KcalMol,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            EnergyUnit::KcalMol => "kcal/mol",
            EnergyUnit::KjMol => "kJ/mol",
            EnergyUnit::Hartree => "Hartree",
        }
    }
    pub fn convert(self, energy_eh: f64, ref_eh: f64) -> f64 {
        match self {
            EnergyUnit::KcalMol => (energy_eh - ref_eh) * HARTREE_TO_KCAL,
            EnergyUnit::KjMol => (energy_eh - ref_eh) * HARTREE_TO_KJ,
            EnergyUnit::Hartree => energy_eh,
        }
    }
}

#[derive(Clone)]
pub struct StepPoint {
    pub step: i32,
    pub x_val: f64,
    pub energy_eh: f64,
    pub atoms: Vec<Atom>,
    pub label: Option<String>,
}

pub struct Trajectory {
    pub program: Program,
    pub kind: CalcKind,
    pub x_label: String,
    pub has_energy: bool,
    pub points: Vec<StepPoint>,
}

impl Trajectory {
    pub fn min_energy_eh(&self) -> f64 {
        self.points.iter().map(|p| p.energy_eh).fold(f64::INFINITY, f64::min)
    }

    pub fn from_file(path: &Path) -> Option<Self> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        let mut file = std::fs::File::open(path).ok()?;
        match ext.as_str() {
            "log" | "out" => Self::from_reader(&mut file),
            "xyz" => {
                let mut reader = BufReader::new(file);
                let traj = parse_xyz_trajectory(&mut reader)?;
                (traj.points.len() >= 2).then_some(traj)
            }
            "pdb" | "ent" => {
                let mut reader = BufReader::new(file);
                let traj = parse_pdb_trajectory(&mut reader)?;
                (traj.points.len() >= 2).then_some(traj)
            }
            _ => None,
        }
    }

    #[cfg(test)]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut cur = std::io::Cursor::new(bytes);
        Self::from_reader(&mut cur)
    }

    pub fn from_reader<R: Read + Seek>(file: &mut R) -> Option<Self> {
        let program = detect_program(file)?;
        file.seek(SeekFrom::Start(0)).ok()?;
        let mut reader = BufReader::new(file);
        let traj = match program {
            Program::Gaussian => parse_gaussian(&mut reader)?,
            Program::Orca => parse_orca(&mut reader)?,
            Program::Xyz => parse_xyz_trajectory(&mut reader)?,
            Program::Pdb => parse_pdb_trajectory(&mut reader)?,
        };
        (traj.points.len() >= 2).then_some(traj)
    }
}

fn read_lossy_line<R: BufRead>(reader: &mut R, buf: &mut Vec<u8>) -> Option<String> {
    buf.clear();
    let n = reader.read_until(b'\n', buf).ok()?;
    (n > 0).then(|| String::from_utf8_lossy(buf).into_owned())
}

fn is_dashes(line: &str) -> bool {
    let t = line.trim();
    t.len() >= 10 && t.bytes().all(|b| b == b'-')
}

fn parse_f64(s: &str) -> Option<f64> {
    if let Ok(v) = s.parse::<f64>() {
        return v.is_finite().then_some(v);
    }
    if s.contains('D') || s.contains('d') {
        let fixed = s.replace(['D', 'd'], "E");
        if let Ok(v) = fixed.parse::<f64>() {
            return v.is_finite().then_some(v);
        }
    }
    None
}

fn detect_program<R: Read + Seek>(file: &mut R) -> Option<Program> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    for _ in 0..2000 {
        let Some(line) = read_lossy_line(&mut reader, &mut buf) else { break };
        if line.contains("Entering Gaussian System")
            || line.contains("Gaussian 16")
            || line.contains("Gaussian 09")
            || line.contains("Gaussian 03")
            || line.contains("Gaussian 98")
            || matches!(
                line.trim(),
                "Standard orientation:" | "Input orientation:" | "Z-Matrix orientation:"
            )
        {
            return Some(Program::Gaussian);
        }
        if line.contains("O   R   C   A")
            || line.contains("CARTESIAN COORDINATES (ANGSTROEM)")
            || line.contains("GEOMETRY OPTIMIZATION CYCLE")
            || line.contains("ORCA IRC CALCULATION")
            || line.contains("RELAXED SURFACE SCAN")
        {
            return Some(Program::Orca);
        }
    }
    None
}

// ============================================================================
// Gaussian: Optimization, IRC, Relaxed / Rigid Scan
// ============================================================================

fn parse_gaussian_orientation<R: BufRead>(reader: &mut R, raw: &mut Vec<u8>) -> Option<Vec<Atom>> {
    let mut dashes = 0;
    for _ in 0..6 {
        let line = read_lossy_line(reader, raw)?;
        if is_dashes(&line) {
            dashes += 1;
            if dashes == 2 { break; }
        }
    }
    if dashes < 2 { return None; }

    let mut atoms = vec![];
    while let Some(line) = read_lossy_line(reader, raw) {
        if is_dashes(&line) {
            return (!atoms.is_empty()).then_some(atoms);
        }
        let w: Vec<&str> = line.split_whitespace().collect();
        let (z_num, z_str, x, y, zc) = match w[..] {
            [center, z, atype, x, y, zc]
                if center.parse::<usize>().is_ok() && atype.parse::<i32>().is_ok() =>
            {
                (z.parse::<i32>().ok()?, z, x, y, zc)
            }
            [center, z, x, y, zc] if center.parse::<usize>().is_ok() => {
                (z.parse::<i32>().ok()?, z, x, y, zc)
            }
            _ => return None,
        };
        if z_num <= 0 { continue; }
        let p = [x.parse::<f32>().ok()?, y.parse::<f32>().ok()?, zc.parse::<f32>().ok()?];
        atoms.push(Atom { s: symbol(z_str), p });
    }
    None
}

fn parse_gaussian_energy(line: &str) -> Option<f64> {
    if let Some(rest) = line.split("SCF Done:").nth(1) {
        let after_eq = rest.split('=').nth(1)?;
        return parse_f64(after_eq.split_whitespace().next()?);
    }
    if let Some(rest) = line.split("EUMP2 =").nth(1) {
        return parse_f64(rest.split_whitespace().next()?);
    }
    if let Some(rest) = line.split("CCSD(T)=").nth(1) {
        return parse_f64(rest.split_whitespace().next()?);
    }
    if let Some(rest) = line.split("Total Energy, E(TD-HF/TD-DFT) =").nth(1) {
        return parse_f64(rest.split_whitespace().next()?);
    }
    if let Some(rest) = line.split("ONIOM: extrapolated energy =").nth(1) {
        return parse_f64(rest.split_whitespace().next()?);
    }
    None
}

fn parse_gaussian_irc_point_line(line: &str) -> Option<(i32, i32)> {
    // "Point Number:   1          Path Number:   1"
    let after_pt = line.split("Point Number:").nth(1)?;
    let pt: i32 = after_pt.split_whitespace().next()?.parse().ok()?;
    let after_path = after_pt.split("Path Number:").nth(1)?;
    let path: i32 = after_path.split_whitespace().next()?.parse().ok()?;
    Some((pt, path))
}

fn parse_gaussian<R: BufRead>(reader: &mut R) -> Option<Trajectory> {
    let mut raw = Vec::new();
    let mut route_is_irc = false;
    let mut route_is_scan = false;
    let mut in_route = false;
    let mut line_num = 0usize;

    let mut cur_atoms: Option<Vec<Atom>> = None;
    let mut cur_energy: Option<f64> = None;

    // Cho Optimization / Rigid Scan
    let mut all_steps: Vec<(Vec<Atom>, f64)> = vec![];
    // Cho Relaxed Scan (mỗi điểm hội tụ "Stationary point found.")
    let mut scan_points: Vec<(Vec<Atom>, f64)> = vec![];
    let mut scan_pending_stationary = false;

    // Cho IRC
    let mut seen_irc = false;
    let mut cur_irc_path: i32 = 1;
    let mut cur_irc_pt: Option<i32> = None;
    let mut cur_irc_rxn: Option<f64> = None;
    let mut irc_fresh = false;
    let mut ts_point: Option<(Vec<Atom>, f64)> = None;
    let mut irc_raw: Vec<(i32, i32, Option<f64>, Vec<Atom>, f64)> = vec![];

    let flush_step = |cur_atoms: &mut Option<Vec<Atom>>,
                      cur_energy: &mut Option<f64>,
                      all_steps: &mut Vec<(Vec<Atom>, f64)>| {
        if let (Some(atoms), Some(e)) = (cur_atoms.as_ref(), *cur_energy) {
            all_steps.push((atoms.clone(), e));
            *cur_energy = None;
        }
    };

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        line_num += 1;
        let trimmed = line.trim();

        // Nhận diện từ khóa tuyến tính trong route section ở đầu file
        if line_num < 300 {
            if trimmed.starts_with('#') {
                in_route = true;
            } else if in_route && is_dashes(trimmed) {
                in_route = false;
            }
            if in_route {
                let lower = trimmed.to_ascii_lowercase();
                if has_keyword(&lower, "irc") { route_is_irc = true; }
                if has_keyword(&lower, "scan") { route_is_scan = true; }
            }
        }

        // Khối tọa độ Gaussian
        if matches!(trimmed, "Standard orientation:" | "Input orientation:" | "Z-Matrix orientation:") {
            if cur_energy.is_some() {
                flush_step(&mut cur_atoms, &mut cur_energy, &mut all_steps);
            }
            if let Some(atoms) = parse_gaussian_orientation(reader, &mut raw) {
                cur_atoms = Some(atoms);
            }
            continue;
        }

        // Năng lượng của bước hiện tại
        if let Some(e) = parse_gaussian_energy(&line) {
            cur_energy = Some(e);
            irc_fresh = true;
            continue;
        }

        // Điểm hội tụ của Relaxed Scan (hoặc Optimization)
        if trimmed.contains("Stationary point found.") {
            scan_pending_stationary = true;
            if let (Some(atoms), Some(e)) = (cur_atoms.as_ref(), cur_energy) {
                scan_points.push((atoms.clone(), e));
                scan_pending_stationary = false;
            }
            continue;
        }
        if scan_pending_stationary {
            if let (Some(atoms), Some(e)) = (cur_atoms.as_ref(), cur_energy) {
                scan_points.push((atoms.clone(), e));
                scan_pending_stationary = false;
            }
        }

        // Các dấu hiệu IRC
        if line.contains("NET REACTION COORDINATE UP TO THIS POINT") {
            seen_irc = true;
            if let Some(val_str) = line.split('=').nth(1).and_then(|s| s.split_whitespace().next()) {
                cur_irc_rxn = parse_f64(val_str);
            }
            if irc_fresh {
                if let (Some(pt), Some(atoms), Some(e)) = (cur_irc_pt.filter(|&p| p > 0), cur_atoms.as_ref(), cur_energy) {
                    record_irc_point(&mut irc_raw, &mut ts_point, cur_irc_path, pt, cur_irc_rxn, atoms.clone(), e);
                    irc_fresh = false;
                }
            }
            continue;
        }
        if line.contains("Point Number:") && line.contains("Path Number:") {
            seen_irc = true;
            if let Some((pt, path)) = parse_gaussian_irc_point_line(&line) {
                if irc_fresh {
                    if let (Some(atoms), Some(e)) = (cur_atoms.as_ref(), cur_energy) {
                        record_irc_point(&mut irc_raw, &mut ts_point, path, pt, cur_irc_rxn, atoms.clone(), e);
                        irc_fresh = false;
                    }
                }
                cur_irc_path = path;
                cur_irc_pt = Some(pt);
                cur_irc_rxn = None;
            }
            continue;
        }
        if line.contains("Summary of Optimized Potential Surface Scan") {
            route_is_scan = true;
        }
    }

    flush_step(&mut cur_atoms, &mut cur_energy, &mut all_steps);

    // 1. IRC
    if (seen_irc || route_is_irc) && (!irc_raw.is_empty() || ts_point.is_some()) {
        let points = assemble_irc_points(ts_point, irc_raw);
        if points.len() >= 2 {
            let has_rxn = points.iter().any(|p| p.x_val.fract().abs() > 1e-4);
            let x_label = if has_rxn { "IRC Reaction Coord" } else { "IRC Point" }.to_string();
            return Some(Trajectory { program: Program::Gaussian, kind: CalcKind::Irc, x_label, has_energy: true, points });
        }
    }

    // 2. Relaxed Scan (nhiều điểm Stationary point) hoặc Rigid Scan (route có `scan`)
    if scan_points.len() >= 2 {
        let points = scan_points
            .into_iter()
            .enumerate()
            .map(|(i, (atoms, energy_eh))| StepPoint {
                step: (i + 1) as i32,
                x_val: (i + 1) as f64,
                energy_eh,
                atoms,
                label: None,
            })
            .collect();
        return Some(Trajectory {
            program: Program::Gaussian,
            kind: CalcKind::Scan,
            x_label: "Scan Step".into(),
            has_energy: true,
            points,
        });
    }

    if all_steps.len() >= 2 {
        let (kind, x_label) = if route_is_scan {
            (CalcKind::Scan, "Scan Step".into())
        } else {
            (CalcKind::Optimization, "Optimization Step".into())
        };
        let points = all_steps
            .into_iter()
            .enumerate()
            .map(|(i, (atoms, energy_eh))| StepPoint {
                step: (i + 1) as i32,
                x_val: (i + 1) as f64,
                energy_eh,
                atoms,
                label: None,
            })
            .collect();
        return Some(Trajectory { program: Program::Gaussian, kind, x_label, has_energy: true, points });
    }

    None
}

fn record_irc_point(
    irc_raw: &mut Vec<(i32, i32, Option<f64>, Vec<Atom>, f64)>,
    ts_point: &mut Option<(Vec<Atom>, f64)>,
    path: i32,
    pt: i32,
    rxn: Option<f64>,
    atoms: Vec<Atom>,
    energy_eh: f64,
) {
    if pt == 0 {
        if ts_point.is_none() {
            *ts_point = Some((atoms, energy_eh));
        }
        return;
    }
    if let Some(existing) = irc_raw.iter_mut().find(|x| x.0 == path && x.1 == pt) {
        if rxn.is_some() { existing.2 = rxn; }
        existing.3 = atoms;
        existing.4 = energy_eh;
    } else {
        irc_raw.push((path, pt, rxn, atoms, energy_eh));
    }
}

/// Sắp xếp IRC liên tục: nhánh ngược (âm, đảo chiều) -> TS (0) -> nhánh thuận (dương)
fn assemble_irc_points(
    ts_point: Option<(Vec<Atom>, f64)>,
    irc_raw: Vec<(i32, i32, Option<f64>, Vec<Atom>, f64)>,
) -> Vec<StepPoint> {
    let mut forward: Vec<_> = irc_raw.iter().filter(|x| x.0 == 1).cloned().collect();
    let mut reverse: Vec<_> = irc_raw.iter().filter(|x| x.0 != 1).cloned().collect();
    forward.sort_by_key(|x| x.1);
    reverse.sort_by_key(|x| std::cmp::Reverse(x.1));

    let mut points = Vec::with_capacity(reverse.len() + forward.len() + 1);
    for (_, pt, rxn, atoms, energy_eh) in reverse {
        let x = -rxn.map_or(pt as f64, f64::abs);
        points.push(StepPoint { step: -pt, x_val: x, energy_eh, atoms, label: None });
    }
    if let Some((atoms, energy_eh)) = ts_point {
        points.push(StepPoint { step: 0, x_val: 0.0, energy_eh, atoms, label: Some("TS".into()) });
    }
    for (_, pt, rxn, atoms, energy_eh) in forward {
        let x = rxn.map_or(pt as f64, f64::abs);
        points.push(StepPoint { step: pt, x_val: x, energy_eh, atoms, label: None });
    }
    points
}

fn has_keyword(lower: &str, kw: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == kw)
}

// ============================================================================
// ORCA: Optimization, IRC, Relaxed Surface Scan
// ============================================================================

fn parse_orca_coords<R: BufRead>(reader: &mut R, raw: &mut Vec<u8>) -> Option<Vec<Atom>> {
    let sep = read_lossy_line(reader, raw)?;
    if !is_dashes(&sep) { return None; }
    let mut atoms = vec![];
    while let Some(line) = read_lossy_line(reader, raw) {
        let trimmed = line.trim();
        if trimmed.is_empty() || is_dashes(trimmed) {
            return (!atoms.is_empty()).then_some(atoms);
        }
        let w: Vec<&str> = trimmed.split_whitespace().collect();
        if let [sym, x, y, z] = w[..] {
            if sym.as_bytes().first().is_some_and(|b| b.is_ascii_alphabetic()) {
                if sym.eq_ignore_ascii_case("DA") { continue; }
                if let (Ok(px), Ok(py), Ok(pz)) = (x.parse::<f32>(), y.parse::<f32>(), z.parse::<f32>()) {
                    atoms.push(Atom { s: symbol(sym), p: [px, py, pz] });
                    continue;
                }
            }
        }
        return (!atoms.is_empty()).then_some(atoms);
    }
    (!atoms.is_empty()).then_some(atoms)
}

fn parse_orca_energy(line: &str) -> Option<f64> {
    let rest = line.split("FINAL SINGLE POINT ENERGY").nth(1)?;
    parse_f64(rest.split_whitespace().next()?)
}

fn parse_orca<R: BufRead>(reader: &mut R) -> Option<Trajectory> {
    let mut raw = Vec::new();
    let mut is_irc = false;
    let mut is_scan = false;

    let mut cur_atoms: Option<Vec<Atom>> = None;
    let mut cur_energy: Option<f64> = None;

    // Optimization
    let mut opt_steps: Vec<(Vec<Atom>, f64)> = vec![];

    // Scan
    let mut scan_steps: Vec<(Option<String>, Vec<Atom>, f64)> = vec![];
    let mut cur_scan_label: Option<String> = None;
    let mut scan_flushed = true;

    // IRC
    let mut irc_dir: i32 = 0; // 0 = TS ban đầu, +1 = forward, -1 = backward
    let mut irc_step_num: i32 = 0;
    let mut ts_point: Option<(Vec<Atom>, f64)> = None;
    let mut irc_raw: Vec<(i32, i32, Option<f64>, Vec<Atom>, f64)> = vec![];

    let flush_opt = |atoms: &Option<Vec<Atom>>,
                     energy: &mut Option<f64>,
                     opt_steps: &mut Vec<(Vec<Atom>, f64)>| {
        if let (Some(a), Some(e)) = (atoms.as_ref(), *energy) {
            let duplicate = opt_steps.last().is_some_and(|(pa, pe)| {
                (pe - e).abs() < 1e-9 && pa.len() == a.len()
            });
            if !duplicate {
                opt_steps.push((a.clone(), e));
            }
            *energy = None;
        }
    };

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let trimmed = line.trim();

        // Nhận diện chế độ chạy ORCA
        if trimmed.contains("ORCA IRC CALCULATION") || trimmed.starts_with("IRC STEP") {
            is_irc = true;
        }
        if trimmed.contains("RELAXED SURFACE SCAN") {
            is_scan = true;
        }

        // Hướng IRC trong ORCA (Forward / Backward)
        if is_irc {
            let upper = trimmed.to_ascii_uppercase();
            if upper.contains("STARTING FORWARD") || upper.contains("FORWARD IRC") || upper.contains("DIRECTION: FORWARD") {
                if irc_dir == 0 {
                    if let (Some(a), Some(e)) = (cur_atoms.as_ref(), cur_energy) {
                        if ts_point.is_none() { ts_point = Some((a.clone(), e)); }
                    }
                }
                irc_dir = 1;
                irc_step_num = 0;
                cur_energy = None;
                continue;
            }
            if upper.contains("STARTING BACKWARD") || upper.contains("BACKWARD IRC") || upper.contains("DIRECTION: BACKWARD") {
                if irc_dir == 0 {
                    if let (Some(a), Some(e)) = (cur_atoms.as_ref(), cur_energy) {
                        if ts_point.is_none() { ts_point = Some((a.clone(), e)); }
                    }
                }
                irc_dir = -1;
                irc_step_num = 0;
                cur_energy = None;
                continue;
            }
            if let Some(rest) = upper.strip_prefix("IRC STEP") {
                if let Some(k) = rest.split_whitespace().next().and_then(|s| s.parse::<i32>().ok()) {
                    irc_step_num = k;
                }
                continue;
            }
        }

        // Bước mới của Relaxed Surface Scan
        if trimmed.contains("RELAXED SURFACE SCAN STEP") {
            is_scan = true;
            if !scan_flushed {
                if let (Some(a), Some(e)) = (cur_atoms.as_ref(), cur_energy) {
                    scan_steps.push((cur_scan_label.take(), a.clone(), e));
                }
            }
            cur_scan_label = None;
            cur_energy = None;
            scan_flushed = false;
            continue;
        }

        // Ghi nhận giá trị tọa độ scan nếu có (ví dụ "Bond (0, 1): 1.50000000")
        if is_scan && !scan_flushed && cur_scan_label.is_none()
            && (trimmed.starts_with("Bond (") || trimmed.starts_with("Angle (") || trimmed.starts_with("Dihedral ("))
        {
            cur_scan_label = Some(trimmed.to_string());
            continue;
        }

        // Chu kỳ tối ưu hóa mới
        if trimmed.contains("GEOMETRY OPTIMIZATION CYCLE") && !is_scan && !is_irc {
            flush_opt(&cur_atoms, &mut cur_energy, &mut opt_steps);
            continue;
        }

        // Tọa độ Descartes (Å)
        if trimmed == "CARTESIAN COORDINATES (ANGSTROEM)" {
            if !is_irc && !is_scan && cur_energy.is_some() {
                flush_opt(&cur_atoms, &mut cur_energy, &mut opt_steps);
            }
            if let Some(atoms) = parse_orca_coords(reader, &mut raw) {
                cur_atoms = Some(atoms);
            }
            continue;
        }

        // Năng lượng điểm đơn
        if let Some(e) = parse_orca_energy(&line) {
            cur_energy = Some(e);
            if is_irc {
                if let Some(a) = cur_atoms.as_ref() {
                    if irc_dir == 0 {
                        ts_point = Some((a.clone(), e));
                    } else {
                        let path = if irc_dir > 0 { 1 } else { 2 };
                        let pt = if irc_step_num > 0 {
                            irc_step_num
                        } else {
                            irc_raw.iter().filter(|x| x.0 == path).count() as i32 + 1
                        };
                        record_irc_point(&mut irc_raw, &mut ts_point, path, pt, None, a.clone(), e);
                    }
                    cur_energy = None;
                }
            }
            continue;
        }

        // Điểm hội tụ của Relaxed Scan
        if is_scan && !scan_flushed && trimmed.contains("THE OPTIMIZATION HAS CONVERGED") {
            if let (Some(a), Some(e)) = (cur_atoms.as_ref(), cur_energy) {
                scan_steps.push((cur_scan_label.take(), a.clone(), e));
                scan_flushed = true;
                cur_energy = None;
            }
            continue;
        }
    }

    if is_scan && !scan_flushed {
        if let (Some(a), Some(e)) = (cur_atoms.as_ref(), cur_energy) {
            scan_steps.push((cur_scan_label.take(), a.clone(), e));
        }
    }
    flush_opt(&cur_atoms, &mut cur_energy, &mut opt_steps);

    // 1. IRC
    if is_irc && (!irc_raw.is_empty() || ts_point.is_some()) {
        let points = assemble_irc_points(ts_point, irc_raw);
        if points.len() >= 2 {
            return Some(Trajectory {
                program: Program::Orca,
                kind: CalcKind::Irc,
                x_label: "IRC Step".into(),
                has_energy: true,
                points,
            });
        }
    }

    // 2. Relaxed Scan
    if is_scan && scan_steps.len() >= 2 {
        let points = scan_steps
            .into_iter()
            .enumerate()
            .map(|(i, (label, atoms, energy_eh))| StepPoint {
                step: (i + 1) as i32,
                x_val: (i + 1) as f64,
                energy_eh,
                atoms,
                label,
            })
            .collect();
        return Some(Trajectory {
            program: Program::Orca,
            kind: CalcKind::Scan,
            x_label: "Scan Step".into(),
            has_energy: true,
            points,
        });
    }

    // 3. Optimization
    if opt_steps.len() >= 2 {
        let points = opt_steps
            .into_iter()
            .enumerate()
            .map(|(i, (atoms, energy_eh))| StepPoint {
                step: (i + 1) as i32,
                x_val: (i + 1) as f64,
                energy_eh,
                atoms,
                label: None,
            })
            .collect();
        return Some(Trajectory {
            program: Program::Orca,
            kind: CalcKind::Optimization,
            x_label: "Optimization Step".into(),
            has_energy: true,
            points,
        });
    }

    None
}

// ============================================================================
// Quỹ đạo đa khung hình XYZ và PDB (bỏ qua năng lượng -> đường thẳng ngang)
// ============================================================================

fn parse_xyz_trajectory<R: BufRead>(reader: &mut R) -> Option<Trajectory> {
    let mut raw = Vec::new();
    let mut points = vec![];
    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        let Ok(n) = trimmed.parse::<usize>() else { break };
        if n == 0 { break; }
        let comment = read_lossy_line(reader, &mut raw)?;
        let label = {
            let c = comment.trim();
            (!c.is_empty()).then(|| c.to_string())
        };
        let mut atoms = Vec::with_capacity(n);
        for _ in 0..n {
            let Some(al) = read_lossy_line(reader, &mut raw) else { break };
            let w: Vec<&str> = al.split_whitespace().collect();
            let [s, x, y, z, ..] = w[..] else { break };
            let (Ok(px), Ok(py), Ok(pz)) = (x.parse::<f32>(), y.parse::<f32>(), z.parse::<f32>()) else { break };
            atoms.push(Atom { s: symbol(s), p: [px, py, pz] });
        }
        if atoms.len() != n { break; }
        let idx = (points.len() + 1) as i32;
        points.push(StepPoint { step: idx, x_val: idx as f64, energy_eh: 0.0, atoms, label });
    }
    (points.len() >= 2).then(|| Trajectory {
        program: Program::Xyz,
        kind: CalcKind::Trajectory,
        x_label: "Frame".into(),
        has_energy: false,
        points,
    })
}

fn parse_pdb_trajectory<R: BufRead>(reader: &mut R) -> Option<Trajectory> {
    let mut raw = Vec::new();
    let mut points = vec![];
    let mut atoms = vec![];
    let mut cur_label: Option<String> = None;

    let flush = |points: &mut Vec<StepPoint>, atoms: &mut Vec<Atom>, cur_label: &mut Option<String>| {
        if atoms.is_empty() { return; }
        let idx = (points.len() + 1) as i32;
        points.push(StepPoint {
            step: idx,
            x_val: idx as f64,
            energy_eh: 0.0,
            atoms: std::mem::take(atoms),
            label: cur_label.take(),
        });
    };

    while let Some(l) = read_lossy_line(reader, &mut raw) {
        let trimmed = l.trim();
        if l.starts_with("ENDMDL") || trimmed == "END" {
            flush(&mut points, &mut atoms, &mut cur_label);
            continue;
        }
        if l.starts_with("MODEL") && atoms.is_empty() {
            let rest = trimmed.trim_start_matches("MODEL").trim();
            if !rest.is_empty() { cur_label = Some(format!("Model {rest}")); }
            continue;
        }
        if l.starts_with("REMARK") && atoms.is_empty() && cur_label.is_none() {
            let rest = trimmed.trim_start_matches("REMARK").trim();
            if let Some(step_part) = rest.split(',').next() {
                if step_part.starts_with("Step") {
                    cur_label = Some(step_part.trim().to_string());
                }
            }
            continue;
        }
        if !(l.starts_with("ATOM") || l.starts_with("HETATM")) { continue; }
        if !matches!(l.get(16..17), Some(" " | "A" | "1") | None) { continue; }
        let mut name = l.get(76..78).unwrap_or("").trim().to_string();
        if name.is_empty() {
            let Some(field) = l.get(12..16) else { continue };
            let letters: String = field.chars().filter(|c| c.is_ascii_alphabetic()).collect();
            let two = !field.starts_with(' ') && !field.starts_with(|c: char| c.is_ascii_digit()) && !field.starts_with('H');
            name = letters.chars().take(if two { 2 } else { 1 }).collect();
        }
        let (Some(xs), Some(ys), Some(zs)) = (l.get(30..38), l.get(38..46), l.get(46..54)) else { continue };
        let (Ok(x), Ok(y), Ok(z)) = (xs.trim().parse::<f32>(), ys.trim().parse::<f32>(), zs.trim().parse::<f32>()) else { continue };
        atoms.push(Atom { s: symbol(&name), p: [x, y, z] });
    }
    flush(&mut points, &mut atoms, &mut cur_label);

    (points.len() >= 2).then(|| Trajectory {
        program: Program::Pdb,
        kind: CalcKind::Trajectory,
        x_label: "Frame".into(),
        has_energy: false,
        points,
    })
}
