//! Đọc tần số dao động, mode dịch chuyển chuẩn và cường độ IR/Raman từ output Gaussian (.log/.out), ORCA (.out) và VASP (vasprun.xml)
use crate::chem::{symbol, Atom};
use crate::io::cell::{cart_to_frac, cell_from_vectors, frac_to_canon};
use crate::io::formats::vasp::{parse_vec3_f64, vasp_symbol, xml_rc_cells, xml_tag_text};
use crate::io::text::{is_dashes, parse_f64, read_lossy_line};
use crate::io::trajectory::Program;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SpectrumKind {
    #[default]
    Ir,
    Raman,
}

impl SpectrumKind {
    pub fn label(self) -> &'static str {
        match self {
            SpectrumKind::Ir => "IR",
            SpectrumKind::Raman => "Raman",
        }
    }
}

#[derive(Clone)]
pub struct VibMode {
    pub index: usize,
    pub freq_cm1: f32,
    pub symmetry: String,
    pub ir_intensity: Option<f32>,
    pub raman_activity: Option<f32>,
    /// Vector dịch chuyển Descartes chuẩn hóa (độ dài lớn nhất giữa các nguyên tử = 1.0)
    pub disp: Vec<[f32; 3]>,
}

pub struct Vibrations {
    pub program: Program,
    pub base_atoms: Vec<Atom>,
    pub modes: Vec<VibMode>,
}

const VIB_CHUNK: usize = 64 * 1024;
const VIB_OVERLAP: usize = 64;

impl Vibrations {
    pub fn from_file(path: &Path) -> Option<Self> {
        let id = crate::io::formats::format_id(path);
        if !matches!(id.as_str(), "log" | "out" | "xml" | "molden" | "molf" | "mold") {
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
        let len = file.seek(SeekFrom::End(0)).ok()?;
        if len == 0 {
            return None;
        }
        let program = detect_program(file)?;
        let mut vib = match program {
            Program::Gaussian => parse_gaussian_vibrations(file, len)?,
            Program::Orca => parse_orca_vibrations(file, len)?,
            Program::Molden => parse_molden_vibrations(file)?,
            Program::Vasp => parse_vasp_vibrations(file)?,
            _ => return None,
        };
        vib.modes.retain(|m| {
            m.freq_cm1.is_finite()
                && m.disp
                    .iter()
                    .all(|d| d[0].is_finite() && d[1].is_finite() && d[2].is_finite())
        });
        if vib.base_atoms.is_empty() || vib.modes.is_empty() {
            return None;
        }
        for m in &mut vib.modes {
            m.ir_intensity = m.ir_intensity.filter(|v| v.is_finite());
            m.raman_activity = m.raman_activity.filter(|v| v.is_finite());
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

    pub fn has_raman_activities(&self) -> bool {
        self.modes.iter().any(|m| m.raman_activity.is_some())
    }

    pub fn has_spectrum(&self, kind: SpectrumKind) -> bool {
        match kind {
            SpectrumKind::Ir => !self.modes.is_empty(),
            SpectrumKind::Raman => self.has_raman_activities(),
        }
    }

    pub fn mode_intensity(&self, m: &VibMode, kind: SpectrumKind) -> f32 {
        match kind {
            SpectrumKind::Ir => m.ir_intensity.unwrap_or(1.0).max(0.0),
            SpectrumKind::Raman => m.raman_activity.unwrap_or(0.0).max(0.0),
        }
    }

    /// Cường độ phổ (IR hoặc Raman) mở rộng theo hàm Lorentzian tại số sóng `nu` (cm⁻¹) với độ rộng bán đỉnh `fwhm` và hệ số hiệu chỉnh `scale_factor`
    pub fn spectrum_intensity_at(&self, kind: SpectrumKind, nu: f32, fwhm: f32, scale_factor: f32) -> f32 {
        if !nu.is_finite() || !scale_factor.is_finite() {
            return 0.0;
        }
        let gamma = ((fwhm as f64) * 0.5).max(1.0);
        let g2 = gamma * gamma;
        let nu_d = nu as f64;
        let sf_d = scale_factor as f64;
        let mut sum = 0.0_f64;
        for m in &self.modes {
            let f = (m.freq_cm1 as f64) * sf_d;
            if !f.is_finite() || f <= 0.0 {
                continue;
            }
            let inten = self.mode_intensity(m, kind) as f64;
            if !inten.is_finite() || inten <= 0.0 {
                continue;
            }
            let d = nu_d - f;
            sum += inten * g2 / (d * d + g2);
        }
        let out = sum as f32;
        if out.is_finite() { out } else { 0.0 }
    }

    /// Cường độ phổ IR mở rộng theo hàm Lorentzian tại số sóng `nu` (cm⁻¹) với độ rộng bán đỉnh `fwhm` và hệ số hiệu chỉnh `scale_factor`
    #[cfg(test)]
    pub fn ir_intensity_at(&self, nu: f32, fwhm: f32, scale_factor: f32) -> f32 {
        self.spectrum_intensity_at(SpectrumKind::Ir, nu, fwhm, scale_factor)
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

fn detect_program<R: Read + Seek>(file: &mut R) -> Option<Program> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    for _ in 0..2000 {
        let Some(line) = read_lossy_line(&mut reader, &mut buf) else { break };
        let t_low = line.trim().to_ascii_lowercase();
        if t_low.starts_with("[molden format]")
            || t_low.starts_with("[freq]")
            || t_low.starts_with("[fr-norm-coord]")
        {
            return Some(Program::Molden);
        }
        if line.contains("<modeling>") {
            return Some(Program::Vasp);
        }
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

/// Đọc ngược từ `end_pos` theo từng khối `VIB_CHUNK` (64 KB) để tìm các tiêu đề phù hợp nhất ở cuối file.
fn find_backward_hits<R: Read + Seek, T>(
    file: &mut R,
    end_pos: u64,
    needles: &[&[u8]],
    mut try_at: impl FnMut(&mut R, u64) -> Option<T>,
) -> Option<(u64, T)> {
    if end_pos == 0 {
        return None;
    }
    let mut buf = vec![0u8; VIB_CHUNK + VIB_OVERLAP];
    let mut pos = end_pos;
    while pos > 0 {
        let start = pos.saturating_sub(VIB_CHUNK as u64);
        let read_end = pos.saturating_add(VIB_OVERLAP as u64).min(end_pos);
        let buf_len = (read_end - start) as usize;
        let fresh_len = (pos - start) as usize;

        file.seek(SeekFrom::Start(start)).ok()?;
        file.read_exact(&mut buf[..buf_len]).ok()?;

        let mut hits: Vec<usize> = Vec::new();
        for &needle in needles {
            if buf_len < needle.len() {
                continue;
            }
            let limit = fresh_len.min(buf_len - needle.len() + 1);
            let first = needle[0];
            let mut i = 0;
            while i < limit {
                if buf[i] == first && buf[i..i + needle.len()] == *needle {
                    hits.push(i);
                    i += needle.len();
                } else {
                    i += 1;
                }
            }
        }
        hits.sort_unstable_by(|a, b| b.cmp(a));
        for idx in hits {
            let offset = start + idx as u64;
            if let Some(val) = try_at(file, offset) {
                return Some((offset, val));
            }
        }
        pos = start;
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

fn parse_gaussian_orientation_at<R: Read + Seek>(file: &mut R, offset: u64) -> Option<Vec<Atom>> {
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut reader = BufReader::new(file);
    let mut raw = Vec::new();
    let header = read_lossy_line(&mut reader, &mut raw)?;
    if !matches!(
        header.trim(),
        "Standard orientation:" | "Input orientation:" | "Z-Matrix orientation:"
    ) {
        return None;
    }
    parse_gaussian_orientation(&mut reader, &mut raw)
}

fn parse_gaussian_freq_section<R: BufRead>(mut reader: &mut R, n_atoms: usize) -> Vec<VibMode> {
    let mut raw = Vec::new();
    let mut in_freq_section = false;
    let mut modes_map: BTreeMap<usize, (VibMode, bool)> = BTreeMap::new(); // (mode, is_hp)

    let mut prev_line = String::new();
    let mut prev_prev_line = String::new();

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let trimmed = line.trim();

        if in_freq_section
            && matches!(trimmed, "Standard orientation:" | "Input orientation:" | "Z-Matrix orientation:")
        {
            break;
        }

        if line.contains("Harmonic frequencies (cm**-1)") {
            in_freq_section = true;
            modes_map.clear();
            prev_prev_line.clear();
            prev_line.clear();
            continue;
        }

        if in_freq_section && (line.contains("Thermochemistry") || line.contains("- Thermochemistry -")) {
            break;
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
            let mut raman_activ: Vec<Option<f32>> = vec![None; k];
            let mut disps: Vec<Vec<[f32; 3]>> = vec![vec![[0.0; 3]; n_atoms]; k];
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
                if bt.starts_with("Raman Activ") {
                    let after = bt.split("--").nth(1).unwrap_or("").trim_start_matches('-');
                    let vals: Vec<f32> = after
                        .split_whitespace()
                        .filter_map(|s| s.parse::<f32>().ok())
                        .collect();
                    if vals.len() == k {
                        for j in 0..k { raman_activ[j] = Some(vals[j]); }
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
                while let Some(rl) = read_lossy_line(&mut reader, &mut raw) {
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
                while let Some(rl) = read_lossy_line(&mut reader, &mut raw) {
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
                    let mut entry = VibMode {
                        index: mode_idx,
                        freq_cm1: freqs[j],
                        symmetry: syms[j].clone(),
                        ir_intensity: ir_intens[j],
                        raman_activity: raman_activ[j],
                        disp: std::mem::take(&mut disps[j]),
                    };
                    // Ưu tiên HPModes nếu đã có, đồng thời gộp IR intensity / Raman activity từ bản chuẩn
                    match modes_map.get_mut(&mode_idx) {
                        Some((existing, existing_hp)) if *existing_hp && !is_hp => {
                            if existing.ir_intensity.is_none() {
                                existing.ir_intensity = entry.ir_intensity;
                            }
                            if existing.raman_activity.is_none() {
                                existing.raman_activity = entry.raman_activity;
                            }
                            if existing.symmetry == "-" && entry.symmetry != "-" {
                                existing.symmetry = entry.symmetry;
                            }
                        }
                        Some((existing, _)) => {
                            if entry.ir_intensity.is_none() {
                                entry.ir_intensity = existing.ir_intensity;
                            }
                            if entry.raman_activity.is_none() {
                                entry.raman_activity = existing.raman_activity;
                            }
                            if entry.symmetry == "-" && existing.symmetry != "-" {
                                entry.symmetry = existing.symmetry.clone();
                            }
                            modes_map.insert(mode_idx, (entry, is_hp));
                        }
                        None => {
                            modes_map.insert(mode_idx, (entry, is_hp));
                        }
                    }
                }
                continue;
            }
        }

        prev_prev_line = std::mem::replace(&mut prev_line, line);
    }

    modes_map.into_values().map(|(m, _)| m).collect()
}

fn parse_gaussian_vibrations<R: Read + Seek>(file: &mut R, len: u64) -> Option<Vibrations> {
    const ORIENT_HEADERS: [&[u8]; 3] = [
        b"Standard orientation:",
        b"Input orientation:",
        b"Z-Matrix orientation:",
    ];
    let (freq_offset, _) = find_backward_hits(file, len, &[b"Harmonic frequencies (cm**-1)"], |f, off| {
        f.seek(SeekFrom::Start(off)).ok()?;
        let mut r = BufReader::new(f);
        let mut raw = Vec::new();
        let line = read_lossy_line(&mut r, &mut raw)?;
        line.contains("Harmonic frequencies (cm**-1)").then_some(())
    })?;
    let (_, base_atoms) = find_backward_hits(file, freq_offset, &ORIENT_HEADERS, parse_gaussian_orientation_at)?;
    file.seek(SeekFrom::Start(freq_offset)).ok()?;
    let mut reader = BufReader::new(file);
    let modes = parse_gaussian_freq_section(&mut reader, base_atoms.len());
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

fn parse_orca_coords_at<R: Read + Seek>(file: &mut R, offset: u64) -> Option<Vec<Atom>> {
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut reader = BufReader::new(file);
    let mut raw = Vec::new();
    let header = read_lossy_line(&mut reader, &mut raw)?;
    if header.trim() != "CARTESIAN COORDINATES (ANGSTROEM)" {
        return None;
    }
    parse_orca_coords(&mut reader, &mut raw)
}

fn parse_orca_vibrations<R: Read + Seek>(file: &mut R, len: u64) -> Option<Vibrations> {
    let (freq_offset, _) = find_backward_hits(file, len, &[b"VIBRATIONAL FREQUENCIES"], |f, off| {
        f.seek(SeekFrom::Start(off)).ok()?;
        let mut r = BufReader::new(f);
        let mut raw = Vec::new();
        let line = read_lossy_line(&mut r, &mut raw)?;
        (line.trim() == "VIBRATIONAL FREQUENCIES").then_some(())
    })?;
    let (_, base_atoms) = find_backward_hits(
        file,
        freq_offset,
        &[b"CARTESIAN COORDINATES (ANGSTROEM)"],
        parse_orca_coords_at,
    )?;

    file.seek(SeekFrom::Start(freq_offset)).ok()?;
    let mut reader = BufReader::new(file);
    let mut raw = Vec::new();

    // Map từ chỉ số mode gốc của ORCA (0..3N-1)
    let mut freqs: BTreeMap<usize, (f32, String)> = BTreeMap::new();
    let mut disps: BTreeMap<usize, Vec<[f32; 3]>> = BTreeMap::new();
    let mut ir_map: BTreeMap<usize, f32> = BTreeMap::new();
    let mut raman_map: BTreeMap<usize, f32> = BTreeMap::new();

    while let Some(line) = read_lossy_line(&mut reader, &mut raw) {
        let trimmed = line.trim();

        if trimmed == "CARTESIAN COORDINATES (ANGSTROEM)" {
            break;
        }

        if trimmed == "VIBRATIONAL FREQUENCIES" {
            freqs.clear();
            disps.clear();
            ir_map.clear();
            raman_map.clear();
            let mut started = false;
            while let Some(fl) = read_lossy_line(&mut reader, &mut raw) {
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
            while let Some(nl) = read_lossy_line(&mut reader, &mut raw) {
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
            let mut seen_header = false;
            let mut seen_table = false;
            let mut seen_data = false;
            while let Some(il) = read_lossy_line(&mut reader, &mut raw) {
                let it = il.trim();
                if !seen_table {
                    if it.contains("Int") && it.contains("eps") {
                        // ORCA 5/6: Mode: freq(0) eps(1) Int(2) T**2(3) ...
                        int_col = Some(2);
                        seen_header = true;
                    } else if it.contains("T**2") && int_col.is_none() {
                        // ORCA 4: Mode: freq(0) T**2(1) TX(2) TY(3) TZ(4)
                        int_col = Some(1);
                        seen_header = true;
                    } else if it.contains("Mode") && it.contains("freq") {
                        seen_header = true;
                    }
                    if seen_header && is_dashes(it) {
                        seen_table = true;
                    }
                    continue;
                }
                if (it.is_empty() && seen_data) || it.starts_with("The first") || it.starts_with('*') {
                    break;
                }
                if let Some((idx_s, rest)) = it.split_once(':') {
                    if let Ok(idx) = idx_s.trim().parse::<usize>() {
                        let w: Vec<&str> = rest.split_whitespace().collect();
                        let col = int_col.unwrap_or(2);
                        if let Some(v) = w.get(col).and_then(|s| s.parse::<f32>().ok()) {
                            ir_map.insert(idx, v);
                            seen_data = true;
                        }
                    }
                }
            }
            continue;
        }

        if trimmed == "RAMAN SPECTRUM" {
            let mut act_col: usize = 1; // ORCA: Mode: freq(0) Activity(1) Depolarization(2)
            let mut seen_header = false;
            let mut seen_table = false;
            let mut seen_data = false;
            while let Some(rl) = read_lossy_line(&mut reader, &mut raw) {
                let rt = rl.trim();
                if !seen_table {
                    if rt.contains("Activity") {
                        // Xác định cột Activity sau "Mode" và "freq (cm**-1)"
                        let header_cols: Vec<&str> = rt.split_whitespace().collect();
                        if let Some(pos) = header_cols.iter().position(|&c| c.eq_ignore_ascii_case("Activity")) {
                            let unit_tokens = header_cols[..pos].iter().filter(|s| s.starts_with('(')).count();
                            act_col = pos.saturating_sub(1 + unit_tokens).max(1);
                        }
                        seen_header = true;
                    } else if rt.contains("Mode") && rt.contains("freq") {
                        seen_header = true;
                    }
                    if seen_header && is_dashes(rt) {
                        seen_table = true;
                    }
                    continue;
                }
                if (rt.is_empty() && seen_data) || rt.starts_with("The first") || rt.starts_with('*') {
                    break;
                }
                if let Some((idx_s, rest)) = rt.split_once(':') {
                    if let Ok(idx) = idx_s.trim().parse::<usize>() {
                        let w: Vec<&str> = rest.split_whitespace().collect();
                        if let Some(v) = w.get(act_col).and_then(|s| s.parse::<f32>().ok()) {
                            raman_map.insert(idx, v);
                            seen_data = true;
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
            raman_activity: raman_map.get(&raw_idx).copied(),
            disp,
        });
    }

    (!modes.is_empty()).then_some(Vibrations { program: Program::Orca, base_atoms, modes })
}

/// Parses VASP `<dynmat>` vibrational frequencies and normal modes from `vasprun.xml`.
fn parse_vasp_vibrations<R: Read + Seek>(file: &mut R) -> Option<Vibrations> {
    const THZ_TO_CM1: f64 = 33.3564095198152;
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut raw = Vec::with_capacity(256);

    let mut in_atominfo = false;
    let mut in_atoms_arr = false;
    let mut in_types_arr = false;
    let mut atom_entries: Vec<(String, usize)> = Vec::new();
    let mut type_masses: Vec<f64> = Vec::new();

    #[derive(Clone, Copy, PartialEq)]
    enum StructTarget {
        None,
        Initial,
        Final,
    }
    let mut starget = StructTarget::None;
    let mut in_basis = false;
    let mut in_pos = false;
    let mut cur_basis: Vec<[f64; 3]> = Vec::with_capacity(3);
    let mut cur_pos: Vec<[f64; 3]> = Vec::new();
    let mut initial_geom: Option<([[f64; 3]; 3], [f64; 6], Vec<[f64; 3]>)> = None;
    let mut final_geom: Option<([[f64; 3]; 3], [f64; 6], Vec<[f64; 3]>)> = None;

    let mut in_dynmat = false;
    let mut in_eigvecs = false;
    let mut collecting_eigvals = false;
    let mut collecting_row = false;
    let mut eigval_buf = String::new();
    let mut row_buf = String::new();
    let mut eigvals: Vec<f64> = Vec::new();
    let mut eigrows: Vec<Vec<f64>> = Vec::new();

    while let Some(line) = read_lossy_line(&mut reader, &mut raw) {
        let t = line.trim();

        if t.contains("<atominfo>") {
            in_atominfo = true;
            continue;
        }
        if in_atominfo {
            if t.contains("</atominfo>") {
                in_atominfo = false;
                in_atoms_arr = false;
                in_types_arr = false;
            } else if t.contains("<array") && t.contains("name=\"atoms\"") {
                in_atoms_arr = true;
                in_types_arr = false;
            } else if t.contains("<array") && t.contains("name=\"atomtypes\"") {
                in_types_arr = true;
                in_atoms_arr = false;
            } else if t.contains("</array>") {
                in_atoms_arr = false;
                in_types_arr = false;
            } else if t.contains("<rc>") {
                let cs = xml_rc_cells(t);
                if in_atoms_arr && cs.len() >= 2 {
                    let sym = vasp_symbol(cs[0]);
                    let tidx = cs[1].parse::<usize>().unwrap_or(1);
                    atom_entries.push((sym, tidx));
                } else if in_types_arr && cs.len() >= 3 {
                    let mass = parse_f64(cs[2]).filter(|&m| m > 0.0).unwrap_or(1.0);
                    type_masses.push(mass);
                }
            }
            continue;
        }

        if t.starts_with("<structure") {
            if t.contains("name=\"initialpos\"") {
                starget = StructTarget::Initial;
            } else if t.contains("name=\"finalpos\"") {
                starget = StructTarget::Final;
            } else {
                starget = StructTarget::None;
            }
            if starget != StructTarget::None {
                cur_basis.clear();
                cur_pos.clear();
                in_basis = false;
                in_pos = false;
            }
            continue;
        }
        if starget != StructTarget::None {
            if t.contains("</structure>") {
                if cur_basis.len() == 3 && !cur_pos.is_empty() {
                    let basis = [cur_basis[0], cur_basis[1], cur_basis[2]];
                    if let Some(cell) = cell_from_vectors(basis[0], basis[1], basis[2]) {
                        let g = (basis, cell, std::mem::take(&mut cur_pos));
                        match starget {
                            StructTarget::Initial => initial_geom = Some(g),
                            StructTarget::Final => final_geom = Some(g),
                            StructTarget::None => {}
                        }
                    }
                }
                starget = StructTarget::None;
                in_basis = false;
                in_pos = false;
            } else if t.contains("<varray") && t.contains("name=\"basis\"") {
                in_basis = true;
                in_pos = false;
            } else if t.contains("<varray") && t.contains("name=\"positions\"") {
                in_pos = true;
                in_basis = false;
            } else if t.contains("</varray>") {
                in_basis = false;
                in_pos = false;
            } else if (in_basis || in_pos) && t.contains("<v>") {
                if let Some(txt) = xml_tag_text(t, "v") {
                    if let Some(v) = parse_vec3_f64(txt) {
                        if in_basis {
                            cur_basis.push(v);
                        } else {
                            cur_pos.push(v);
                        }
                    }
                }
            }
            continue;
        }

        if t.contains("<dynmat>") {
            in_dynmat = true;
            in_eigvecs = false;
            collecting_eigvals = false;
            collecting_row = false;
            eigvals.clear();
            eigrows.clear();
            continue;
        }
        if !in_dynmat {
            continue;
        }
        if t.contains("</dynmat>") {
            in_dynmat = false;
            in_eigvecs = false;
            collecting_eigvals = false;
            collecting_row = false;
            continue;
        }

        if collecting_eigvals {
            if let Some(end) = t.find("</v>") {
                eigval_buf.push(' ');
                eigval_buf.push_str(&t[..end]);
                eigvals = eigval_buf.split_whitespace().filter_map(parse_f64).collect();
                eigval_buf.clear();
                collecting_eigvals = false;
            } else {
                eigval_buf.push(' ');
                eigval_buf.push_str(t);
            }
            continue;
        }

        if t.contains("name=\"eigenvalues\"") && t.contains("<v") {
            if let Some(txt) = xml_tag_text(t, "v") {
                eigvals = txt.split_whitespace().filter_map(parse_f64).collect();
            } else if let Some(gt) = t.find('>') {
                eigval_buf.clear();
                eigval_buf.push_str(&t[gt + 1..]);
                collecting_eigvals = true;
            }
            continue;
        }

        if t.contains("<varray") && t.contains("name=\"eigenvectors\"") {
            in_eigvecs = true;
            continue;
        }
        if in_eigvecs {
            if t.contains("</varray>") {
                in_eigvecs = false;
                collecting_row = false;
                continue;
            }
            if collecting_row {
                if let Some(end) = t.find("</v>") {
                    row_buf.push(' ');
                    row_buf.push_str(&t[..end]);
                    let vals: Vec<f64> = row_buf.split_whitespace().filter_map(parse_f64).collect();
                    if !vals.is_empty() {
                        eigrows.push(vals);
                    }
                    row_buf.clear();
                    collecting_row = false;
                } else {
                    row_buf.push(' ');
                    row_buf.push_str(t);
                }
            } else if t.contains("<v>") || t.contains("<v ") {
                if let Some(txt) = xml_tag_text(t, "v") {
                    let vals: Vec<f64> = txt.split_whitespace().filter_map(parse_f64).collect();
                    if !vals.is_empty() {
                        eigrows.push(vals);
                    }
                } else if let Some(gt) = t.find('>') {
                    row_buf.clear();
                    row_buf.push_str(&t[gt + 1..]);
                    collecting_row = true;
                }
            }
        }
    }

    let natom = atom_entries.len();
    if natom == 0 || eigvals.is_empty() || eigrows.is_empty() {
        return None;
    }
    let (basis, cell, fracs) = initial_geom.or(final_geom)?;
    if fracs.len() != natom {
        return None;
    }

    let mut base_atoms = Vec::with_capacity(natom);
    let mut inv_sqrt_mass = Vec::with_capacity(natom);
    for ((sym, tidx), f) in atom_entries.into_iter().zip(fracs) {
        base_atoms.push(Atom { s: sym, p: frac_to_canon(cell, f)? });
        let m = type_masses.get(tidx.saturating_sub(1)).copied().unwrap_or(1.0).max(1e-6);
        inv_sqrt_mass.push(1.0 / m.sqrt());
    }

    let mut raw_modes: Vec<(f32, Vec<[f32; 3]>)> = Vec::new();
    for (&ev, row) in eigvals.iter().zip(&eigrows) {
        if row.len() != natom * 3 {
            continue;
        }
        // VASP dynmat convention: negative eigenvalue -> real mode, positive eigenvalue -> imaginary mode
        let freq_cm1 = if ev < 0.0 {
            ((-ev).sqrt() * THZ_TO_CM1) as f32
        } else {
            -((ev.sqrt() * THZ_TO_CM1) as f32)
        };
        let mut disp = Vec::with_capacity(natom);
        for i in 0..natom {
            let s = inv_sqrt_mass[i];
            let d_raw = [row[3 * i] * s, row[3 * i + 1] * s, row[3 * i + 2] * s];
            let d_canon = cart_to_frac(basis[0], basis[1], basis[2], d_raw)
                .and_then(|df| frac_to_canon(cell, df))
                .unwrap_or([d_raw[0] as f32, d_raw[1] as f32, d_raw[2] as f32]);
            disp.push(d_canon);
        }
        let norm2: f32 = disp.iter().map(|v| v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sum();
        if norm2 < 1e-12 {
            continue;
        }
        raw_modes.push((freq_cm1, disp));
    }

    // Sort ascending (imaginary modes first, highest stretches last) to match Gaussian/ORCA tables
    raw_modes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let modes: Vec<VibMode> = raw_modes
        .into_iter()
        .enumerate()
        .map(|(k, (freq_cm1, disp))| VibMode {
            index: k + 1,
            freq_cm1,
            symmetry: "A".into(),
            ir_intensity: None,
            raman_activity: None,
            disp,
        })
        .collect();

    (!modes.is_empty()).then_some(Vibrations { program: Program::Vasp, base_atoms, modes })
}

/// Parses Molden vibrational frequencies (`[FREQ]`), intensities (`[INT]` / `[RAMAN]`),
/// equilibrium geometry (`[FR-COORD]` in Bohr by default, or fallback `[Atoms]`/`[GEOMETRIES]`),
/// and normal coordinates (`[FR-NORM-COORD]`).
fn parse_molden_vibrations<R: Read + Seek>(file: &mut R) -> Option<Vibrations> {
    use crate::chem::grid::BOHR_TO_ANG;
    use crate::io::volumetric::molden::{
        header_has_unit_token, parse_molden_atom_token, parse_molden_fallback_atoms_with_indices,
    };

    fn parse_optional_f32_slot(s: &str) -> Option<Option<f32>> {
        let parsed = s.parse::<f64>().ok().or_else(|| {
            (s.contains('D') || s.contains('d'))
                .then(|| s.replace(['D', 'd'], "E").parse::<f64>().ok())
                .flatten()
        })?;
        let vf = parsed as f32;
        Some(vf.is_finite().then_some(vf))
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Sec {
        None,
        Freq,
        Int,
        Raman,
        FrCoord(f64),
        FrNormCoord,
    }

    file.seek(SeekFrom::Start(0)).ok()?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).ok()?;
    let text = String::from_utf8_lossy(&bytes);

    let mut freqs: Vec<f32> = Vec::new();
    let mut ir_vals: Vec<Option<f32>> = Vec::new();
    let mut raman_from_int: Vec<Option<f32>> = Vec::new();
    let mut raman_standalone: Vec<Option<f32>> = Vec::new();
    let mut fr_atoms: Vec<Atom> = Vec::new();
    let mut fr_keep_indices: Vec<usize> = Vec::new();
    let mut fr_raw_rows = 0usize;
    let mut disps: BTreeMap<usize, Vec<[f32; 3]>> = BTreeMap::new();

    let mut sec = Sec::None;
    let mut cur_vib_idx: Option<usize> = None;
    let mut next_vib_idx: usize = 0;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('[') {
            let lower = trimmed.to_ascii_lowercase();
            sec = if lower.starts_with("[freq]") {
                Sec::Freq
            } else if lower.starts_with("[int]") {
                Sec::Int
            } else if lower.starts_with("[raman]") {
                Sec::Raman
            } else if lower.starts_with("[fr-coord]") {
                let scale = if header_has_unit_token(
                    trimmed,
                    &["angs", "angstrom", "angstroms", "xyz"],
                ) {
                    1.0
                } else {
                    BOHR_TO_ANG
                };
                fr_atoms.clear();
                fr_keep_indices.clear();
                fr_raw_rows = 0;
                Sec::FrCoord(scale)
            } else if lower.starts_with("[fr-norm-coord]") {
                cur_vib_idx = None;
                next_vib_idx = 0;
                Sec::FrNormCoord
            } else {
                Sec::None
            };
            continue;
        }

        match sec {
            Sec::Freq => {
                if let Some(tok) = trimmed.split_whitespace().next()
                    && let Some(v) = parse_f64(tok)
                {
                    let f = v as f32;
                    if !f.is_finite() {
                        return None;
                    }
                    freqs.push(f);
                }
            }
            Sec::Int => {
                let w: Vec<&str> = trimmed.split_whitespace().collect();
                let ir_slot = w.first().and_then(|s| parse_optional_f32_slot(s));
                let rm_slot = w.get(1).and_then(|s| parse_optional_f32_slot(s));
                if ir_slot.is_some() || rm_slot.is_some() {
                    ir_vals.push(ir_slot.flatten());
                    raman_from_int.push(rm_slot.flatten());
                }
            }
            Sec::Raman => {
                if let Some(tok) = trimmed.split_whitespace().next()
                    && let Some(slot) = parse_optional_f32_slot(tok)
                {
                    raman_standalone.push(slot);
                }
            }
            Sec::FrCoord(scale) => {
                let w: Vec<&str> = trimmed.split_whitespace().collect();
                if w.len() >= 4
                    && let (Some(x), Some(y), Some(zc)) =
                        (parse_f64(w[1]), parse_f64(w[2]), parse_f64(w[3]))
                {
                    let raw_row = fr_raw_rows;
                    fr_raw_rows += 1;
                    let p = [(x * scale) as f32, (y * scale) as f32, (zc * scale) as f32];
                    if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                        return None;
                    }
                    if let Some(s) = parse_molden_atom_token(w[0]) {
                        fr_atoms.push(Atom { s, p });
                        fr_keep_indices.push(raw_row);
                    }
                }
            }
            Sec::FrNormCoord => {
                let w: Vec<&str> = trimmed.split_whitespace().collect();
                if w.first().is_some_and(|s| s.eq_ignore_ascii_case("vibration")) {
                    let idx0 = w
                        .get(1)
                        .and_then(|s| s.parse::<usize>().ok())
                        .and_then(|k| k.checked_sub(1))
                        .unwrap_or(next_vib_idx);
                    cur_vib_idx = Some(idx0);
                    next_vib_idx = idx0 + 1;
                    disps.entry(idx0).or_default();
                } else if w.len() >= 3
                    && let Some(idx0) = cur_vib_idx
                    && let (Some(dx), Some(dy), Some(dz)) =
                        (parse_f64(w[0]), parse_f64(w[1]), parse_f64(w[2]))
                {
                    let row = [dx as f32, dy as f32, dz as f32];
                    if !row[0].is_finite() || !row[1].is_finite() || !row[2].is_finite() {
                        return None;
                    }
                    disps.entry(idx0).or_default().push(row);
                }
            }
            Sec::None => {}
        }
    }

    let (base_atoms, keep_indices, raw_atom_rows) = if !fr_atoms.is_empty() {
        (fr_atoms, fr_keep_indices, fr_raw_rows)
    } else {
        parse_molden_fallback_atoms_with_indices(&text)?
    };
    let natom = base_atoms.len();
    if natom == 0 || freqs.is_empty() || disps.is_empty() {
        return None;
    }

    let mut modes = Vec::new();
    for (raw_idx, &freq) in freqs.iter().enumerate() {
        if !freq.is_finite() || freq.abs() < 0.05 {
            continue;
        }
        let Some(raw_disp) = disps.remove(&raw_idx) else {
            continue;
        };
        let disp: Vec<[f32; 3]> = if raw_disp.len() >= raw_atom_rows && keep_indices.len() == natom
        {
            keep_indices.iter().map(|&idx| raw_disp[idx]).collect()
        } else if raw_disp.len() == natom {
            raw_disp
        } else {
            continue;
        };
        let norm2: f32 = disp.iter().map(|v| v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sum();
        if norm2 < 1e-8 {
            continue;
        }
        let ir_intensity = ir_vals.get(raw_idx).copied().flatten();
        let raman_activity = raman_standalone
            .get(raw_idx)
            .copied()
            .flatten()
            .or_else(|| raman_from_int.get(raw_idx).copied().flatten());
        modes.push(VibMode {
            index: modes.len() + 1,
            freq_cm1: freq,
            symmetry: "A".into(),
            ir_intensity,
            raman_activity,
            disp,
        });
    }

    (!modes.is_empty()).then_some(Vibrations {
        program: Program::Molden,
        base_atoms,
        modes,
    })
}
