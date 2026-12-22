//! Trích xuất tần số dao động điều hòa, đối xứng mode, cường độ IR và vector dịch chuyển từ Gaussian & ORCA
use crate::trajectory::Program;
use crate::{symbol, Atom};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone)]
pub struct VibMode {
    pub index: usize,
    pub freq_cm1: f32,
    pub symmetry: String,
    pub ir_intensity: Option<f32>,
    /// Vector dịch chuyển Descartes chuẩn hóa (độ dài lớn nhất giữa các nguyên tử = 1.0)
    pub disp: Vec<[f32; 3]>,
}

pub struct Vibrations {
    pub program: Program,
    pub base_atoms: Vec<Atom>,
    pub modes: Vec<VibMode>,
}

impl Vibrations {
    pub fn from_file(path: &Path) -> Option<Self> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        if !matches!(ext.as_str(), "log" | "out") {
            return None;
        }
        let mut file = std::fs::File::open(path).ok()?;
        Self::from_reader(&mut file)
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
        let mut vib = match program {
            Program::Gaussian => parse_gaussian_vibrations(&mut reader)?,
            Program::Orca => parse_orca_vibrations(&mut reader)?,
            _ => return None,
        };
        if vib.base_atoms.is_empty() || vib.modes.is_empty() {
            return None;
        }
        for m in &mut vib.modes {
            normalize_disp(&mut m.disp);
        }
        Some(vib)
    }

    pub fn imaginary_count(&self) -> usize {
        self.modes.iter().filter(|m| m.freq_cm1 < 0.0).count()
    }

    pub fn has_ir_intensities(&self) -> bool {
        self.modes.iter().any(|m| m.ir_intensity.is_some())
    }

    /// Cường độ phổ IR mở rộng theo hàm Lorentzian tại số sóng `nu` (cm⁻¹) với độ rộng bán đỉnh `fwhm` và hệ số hiệu chỉnh `scale_factor`
    pub fn ir_intensity_at(&self, nu: f32, fwhm: f32, scale_factor: f32) -> f32 {
        let gamma = (fwhm * 0.5).max(1.0);
        let g2 = gamma * gamma;
        let mut sum = 0.0f32;
        for m in &self.modes {
            let f = m.freq_cm1 * scale_factor;
            if f <= 0.0 { continue; }
            let inten = m.ir_intensity.unwrap_or(1.0).max(0.0);
            if inten <= 0.0 { continue; }
            let d = nu - f;
            sum += inten * g2 / (d * d + g2);
        }
        sum
    }
}

fn normalize_disp(disp: &mut [[f32; 3]]) {
    let max_len = disp
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .fold(0.0f32, f32::max);
    if max_len > 1e-6 {
        for v in disp {
            v[0] /= max_len;
            v[1] /= max_len;
            v[2] /= max_len;
        }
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
            || line.contains("Harmonic frequencies (cm**-1)")
        {
            return Some(Program::Gaussian);
        }
        if line.contains("O   R   C   A")
            || line.contains("VIBRATIONAL FREQUENCIES")
            || line.contains("CARTESIAN COORDINATES (ANGSTROEM)")
        {
            return Some(Program::Orca);
        }
    }
    None
}

// ============================================================================
// Gaussian Vibrational Analysis (Standard 3-col & HPModes 5-col)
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

fn parse_gaussian_vibrations<R: BufRead>(reader: &mut R) -> Option<Vibrations> {
    let mut raw = Vec::new();
    let mut latest_atoms: Vec<Atom> = vec![];
    let mut base_atoms: Vec<Atom> = vec![];
    let mut in_freq_section = false;
    let mut modes_map: BTreeMap<usize, (VibMode, bool)> = BTreeMap::new(); // (mode, is_hp)

    let mut prev_line = String::new();
    let mut prev_prev_line = String::new();

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let trimmed = line.trim();

        if matches!(trimmed, "Standard orientation:" | "Input orientation:" | "Z-Matrix orientation:") {
            if let Some(atoms) = parse_gaussian_orientation(reader, &mut raw) {
                latest_atoms = atoms;
            }
            in_freq_section = false;
            prev_prev_line.clear();
            prev_line.clear();
            continue;
        }

        if line.contains("Harmonic frequencies (cm**-1)") {
            in_freq_section = true;
            base_atoms = latest_atoms.clone();
            modes_map.clear();
            prev_prev_line.clear();
            prev_line.clear();
            continue;
        }

        if in_freq_section && (line.contains("Thermochemistry") || line.contains("- Thermochemistry -")) {
            in_freq_section = false;
            continue;
        }

        if in_freq_section && (trimmed.starts_with("Frequencies ---") || trimmed.starts_with("Frequencies --")) {
            let is_hp = trimmed.starts_with("Frequencies ---");
            let freq_str = trimmed
                .trim_start_matches("Frequencies ---")
                .trim_start_matches("Frequencies --");
            let freqs: Vec<f32> = freq_str
                .split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok())
                .collect();
            if freqs.is_empty() {
                prev_prev_line = std::mem::replace(&mut prev_line, line);
                continue;
            }
            let k = freqs.len();

            // Dòng số thứ tự mode và đối xứng nằm ngay phía trên `Frequencies --`
            let prev_ints: Vec<usize> = prev_line
                .split_whitespace()
                .filter_map(|s| s.parse::<usize>().ok())
                .collect();
            let (indices, syms) = if prev_ints.len() == k {
                (prev_ints, vec!["-".to_string(); k])
            } else {
                let pp_ints: Vec<usize> = prev_prev_line
                    .split_whitespace()
                    .filter_map(|s| s.parse::<usize>().ok())
                    .collect();
                let syms: Vec<String> = prev_line.split_whitespace().map(|s| s.to_string()).collect();
                let indices = if pp_ints.len() == k {
                    pp_ints
                } else {
                    let start = modes_map.len() + 1;
                    (start..start + k).collect()
                };
                let syms = if syms.len() == k { syms } else { vec!["-".to_string(); k] };
                (indices, syms)
            };

            let mut ir_intens: Vec<Option<f32>> = vec![None; k];
            let mut disps: Vec<Vec<[f32; 3]>> = vec![vec![[0.0; 3]; base_atoms.len()]; k];
            let mut table_kind = 0u8; // 1 = standard 3-col, 2 = HPModes 5-col

            while let Some(bl) = read_lossy_line(reader, &mut raw) {
                let bt = bl.trim();
                if bt.starts_with("IR Inten") {
                    let after = bt.split("--").nth(1).unwrap_or("").trim_start_matches('-');
                    let vals: Vec<f32> = after
                        .split_whitespace()
                        .filter_map(|s| s.parse::<f32>().ok())
                        .collect();
                    if vals.len() == k {
                        for j in 0..k { ir_intens[j] = Some(vals[j]); }
                    }
                    continue;
                }
                if bt.starts_with("Atom") && bt.contains("AN") && bt.contains('X') {
                    table_kind = 1;
                    break;
                }
                if bt.starts_with("Coord") && bt.contains("Atom") {
                    table_kind = 2;
                    break;
                }
                if bt.is_empty() || bt.contains("Thermochemistry") {
                    break;
                }
            }

            if table_kind == 1 {
                // Bảng chuẩn: Atom AN X1 Y1 Z1 [X2 Y2 Z2] [X3 Y3 Z3]
                let mut real_idx = 0usize;
                while let Some(rl) = read_lossy_line(reader, &mut raw) {
                    let w: Vec<&str> = rl.split_whitespace().collect();
                    if w.len() != 2 + 3 * k {
                        prev_prev_line.clear();
                        prev_line = rl;
                        break;
                    }
                    let (Ok(_a), Ok(an)) = (w[0].parse::<usize>(), w[1].parse::<i32>()) else {
                        prev_prev_line.clear();
                        prev_line = rl;
                        break;
                    };
                    if an <= 0 { continue; }
                    let mut ok = true;
                    for j in 0..k {
                        let base = 2 + j * 3;
                        if let (Ok(dx), Ok(dy), Ok(dz)) = (
                            w[base].parse::<f32>(),
                            w[base + 1].parse::<f32>(),
                            w[base + 2].parse::<f32>(),
                        ) {
                            if real_idx < disps[j].len() {
                                disps[j][real_idx] = [dx, dy, dz];
                            } else {
                                disps[j].push([dx, dy, dz]);
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok { break; }
                    real_idx += 1;
                }
            } else if table_kind == 2 {
                // Bảng HPModes: Coord(1..3) Atom Element v1 v2 ... vk
                while let Some(rl) = read_lossy_line(reader, &mut raw) {
                    let w: Vec<&str> = rl.split_whitespace().collect();
                    if w.len() != 3 + k {
                        prev_prev_line.clear();
                        prev_line = rl;
                        break;
                    }
                    let (Ok(coord), Ok(atom_i), Ok(el_z)) = (
                        w[0].parse::<usize>(),
                        w[1].parse::<usize>(),
                        w[2].parse::<i32>(),
                    ) else {
                        prev_prev_line.clear();
                        prev_line = rl;
                        break;
                    };
                    if el_z <= 0 || !(1..=3).contains(&coord) || atom_i == 0 { continue; }
                    let ai = atom_i - 1;
                    for j in 0..k {
                        if let Ok(v) = w[3 + j].parse::<f32>() {
                            if ai < disps[j].len() {
                                disps[j][ai][coord - 1] = v;
                            }
                        }
                    }
                }
            }

            if table_kind != 0 {
                for j in 0..k {
                    let mode_idx = indices[j];
                    let entry = VibMode {
                        index: mode_idx,
                        freq_cm1: freqs[j],
                        symmetry: syms[j].clone(),
                        ir_intensity: ir_intens[j],
                        disp: std::mem::take(&mut disps[j]),
                    };
                    // Ưu tiên HPModes nếu đã có, hoặc cập nhật IR intensity nếu bản chuẩn có thêm
                    match modes_map.get_mut(&mode_idx) {
                        Some((existing, existing_hp)) if *existing_hp && !is_hp => {
                            if existing.ir_intensity.is_none() {
                                existing.ir_intensity = entry.ir_intensity;
                            }
                            if existing.symmetry == "-" && entry.symmetry != "-" {
                                existing.symmetry = entry.symmetry;
                            }
                        }
                        _ => {
                            modes_map.insert(mode_idx, (entry, is_hp));
                        }
                    }
                }
                continue;
            }
        }

        prev_prev_line = std::mem::replace(&mut prev_line, line);
    }

    let modes: Vec<VibMode> = modes_map.into_values().map(|(m, _)| m).collect();
    if base_atoms.is_empty() || modes.is_empty() {
        return None;
    }
    Some(Vibrations { program: Program::Gaussian, base_atoms, modes })
}

// ============================================================================
// ORCA Vibrational Analysis (VIBRATIONAL FREQUENCIES + NORMAL MODES + IR SPECTRUM)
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

fn parse_orca_vibrations<R: BufRead>(reader: &mut R) -> Option<Vibrations> {
    let mut raw = Vec::new();
    let mut latest_atoms: Vec<Atom> = vec![];
    let mut base_atoms: Vec<Atom> = vec![];

    // Map từ chỉ số mode gốc của ORCA (0..3N-1)
    let mut freqs: BTreeMap<usize, (f32, String)> = BTreeMap::new();
    let mut disps: BTreeMap<usize, Vec<[f32; 3]>> = BTreeMap::new();
    let mut ir_map: BTreeMap<usize, f32> = BTreeMap::new();

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let trimmed = line.trim();

        if trimmed == "CARTESIAN COORDINATES (ANGSTROEM)" {
            if let Some(atoms) = parse_orca_coords(reader, &mut raw) {
                latest_atoms = atoms;
            }
            continue;
        }

        if trimmed == "VIBRATIONAL FREQUENCIES" {
            base_atoms = latest_atoms.clone();
            freqs.clear();
            disps.clear();
            ir_map.clear();
            let mut started = false;
            while let Some(fl) = read_lossy_line(reader, &mut raw) {
                let ft = fl.trim();
                if let Some((idx_s, rest)) = ft.split_once(':') {
                    if let Ok(idx) = idx_s.trim().parse::<usize>() {
                        let w: Vec<&str> = rest.split_whitespace().collect();
                        if let Some(f) = w.first().and_then(|s| s.parse::<f32>().ok()) {
                            started = true;
                            // Kiểm tra nhãn đối xứng tùy chọn (nếu chạy UseSym)
                            let sym = w.iter()
                                .skip(2)
                                .find(|s| !s.contains('*') && !s.eq_ignore_ascii_case("imaginary") && !s.eq_ignore_ascii_case("mode"))
                                .map(|s| s.to_string())
                                .unwrap_or_else(|| "-".to_string());
                            freqs.insert(idx, (f, sym));
                            continue;
                        }
                    }
                }
                if started && (ft.is_empty() || is_dashes(ft)) {
                    break;
                }
            }
            continue;
        }

        if trimmed == "NORMAL MODES" && !base_atoms.is_empty() {
            let n_atoms = base_atoms.len();
            let n_coords = n_atoms * 3;
            let mut cur_cols: Vec<usize> = vec![];
            let mut seen_any_block = false;
            while let Some(nl) = read_lossy_line(reader, &mut raw) {
                let nt = nl.trim();
                if nt.is_empty() {
                    if seen_any_block && cur_cols.is_empty() { break; }
                    continue;
                }
                if is_dashes(nt) && seen_any_block { break; }
                let w: Vec<&str> = nt.split_whitespace().collect();
                if w.is_empty() { continue; }

                // Dòng tiêu đề cột: toàn bộ là số nguyên không âm (chỉ số mode)
                if w.iter().all(|s| s.parse::<usize>().is_ok()) && w.len() <= 8 {
                    let cols: Vec<usize> = w.iter().map(|s| s.parse::<usize>().unwrap()).collect();
                    // Tránh nhầm dòng tiêu đề với dòng dữ liệu (dòng dữ liệu có số thực chứa '.')
                    cur_cols = cols;
                    for &c in &cur_cols {
                        disps.entry(c).or_insert_with(|| vec![[0.0; 3]; n_atoms]);
                    }
                    seen_any_block = true;
                    continue;
                }

                // Dòng dữ liệu: <row_idx> <val0> <val1> ...
                if !cur_cols.is_empty() && w.len() == 1 + cur_cols.len() {
                    if let Ok(row_idx) = w[0].parse::<usize>() {
                        if row_idx < n_coords {
                            let ai = row_idx / 3;
                            let axis = row_idx % 3;
                            for (j, &col_mode) in cur_cols.iter().enumerate() {
                                if let Ok(val) = w[1 + j].parse::<f32>() {
                                    if let Some(vec_disp) = disps.get_mut(&col_mode) {
                                        vec_disp[ai][axis] = val;
                                    }
                                }
                            }
                            if row_idx + 1 == n_coords {
                                cur_cols.clear();
                            }
                            continue;
                        }
                    }
                }
                if seen_any_block && cur_cols.is_empty() {
                    break;
                }
            }
            continue;
        }

        if trimmed == "IR SPECTRUM" {
            let mut int_col: Option<usize> = None; // vị trí cột sau "mode:"
            let mut seen_dashes = false;
            while let Some(il) = read_lossy_line(reader, &mut raw) {
                let it = il.trim();
                if !seen_dashes {
                    if it.contains("Int") && it.contains("eps") {
                        // ORCA 5/6: Mode: freq(0) eps(1) Int(2) T**2(3) ...
                        int_col = Some(2);
                    } else if it.contains("T**2") && int_col.is_none() {
                        // ORCA 4: Mode: freq(0) T**2(1) TX(2) TY(3) TZ(4)
                        int_col = Some(1);
                    }
                    if is_dashes(it) { seen_dashes = true; }
                    continue;
                }
                if it.is_empty() || it.starts_with("The first") {
                    break;
                }
                if let Some((idx_s, rest)) = it.split_once(':') {
                    if let Ok(idx) = idx_s.trim().parse::<usize>() {
                        let w: Vec<&str> = rest.split_whitespace().collect();
                        let col = int_col.unwrap_or(2);
                        if let Some(v) = w.get(col).and_then(|s| s.parse::<f32>().ok()) {
                            ir_map.insert(idx, v);
                        }
                    }
                }
            }
            continue;
        }
    }

    if base_atoms.is_empty() || freqs.is_empty() || disps.is_empty() {
        return None;
    }

    let mut modes = vec![];
    for (raw_idx, (freq, sym)) in freqs {
        // Bỏ 5 hoặc 6 mode tịnh tiến/quay có tần số 0.00 cm⁻¹
        if freq.abs() < 0.05 { continue; }
        let Some(disp) = disps.remove(&raw_idx) else { continue };
        let norm2: f32 = disp.iter().map(|v| v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sum();
        if norm2 < 1e-8 { continue; }
        modes.push(VibMode {
            index: modes.len() + 1,
            freq_cm1: freq,
            symmetry: sym,
            ir_intensity: ir_map.get(&raw_idx).copied(),
            disp,
        });
    }

    (!modes.is_empty()).then_some(Vibrations { program: Program::Orca, base_atoms, modes })
}
