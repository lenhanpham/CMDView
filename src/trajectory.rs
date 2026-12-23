//! Trích xuất chuỗi tọa độ và năng lượng (Optimization, IRC, Scan, Trajectory) với bộ nhớ tối ưu:
//! - Gaussian / ORCA: lưu chung một danh sách nguyên tố (`symbols`) + mảng phẳng `Vec<[f32; 3]>` (12 B/nguyên tử/bước).
//! - XYZ / PDB nhiều khung hình: lập chỉ mục vị trí byte (8 B/khung hình) và đọc tọa độ từng khung hình theo yêu cầu.
//! - DCD nhị phân: tính vị trí khung hình O(1), chỉ giữ một bộ đệm khung hình O(N) trong RAM.

use crate::dcd::DcdReader;
use crate::formats::{parse_cryst1, parse_extxyz_lattice};
use crate::symbol;
use std::fs::File;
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
    Dcd,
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

#[derive(Clone, Debug)]
pub struct DcdSummary {
    pub title: String,
    pub delta: f64,
    pub nset_header: i32,
    pub nset_mismatch: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeSummary {
    pub total_frames: usize,
    pub start_frame: usize,
    pub stop_frame: usize,
    pub interval: usize,
}

impl RangeSummary {
    pub fn is_sliced(self) -> bool {
        self.start_frame != 1 || self.stop_frame != self.total_frames || self.interval != 1
    }
}

#[derive(Clone, Debug, Default)]
pub struct FrameExtras {
    pub cell: Option<[f64; 6]>,
    pub label: Option<String>,
}

struct StepMeta {
    step: i32,
    x_val: f64,
    energy_eh: f64,
    label: Option<Box<str>>,
}

enum FrameMeta {
    Explicit(Vec<StepMeta>),
    Uniform { n: usize, start: i64, stride: i64 },
}

#[derive(Clone, Copy, PartialEq)]
enum TextKind {
    Xyz,
    Pdb,
}

struct TextFrameIndex {
    file: File,
    kind: TextKind,
    offsets: Vec<u64>,
    start_idx: usize,
    interval: usize,
    line_buf: Vec<u8>,
}

enum FrameSource {
    /// Tọa độ phẳng cho mọi bước (n_frames * natom phần tử)
    Memory(Vec<[f32; 3]>),
    /// Quỹ đạo XYZ/PDB nhiều khung hình đọc lười qua chỉ mục byte (8 B/khung hình)
    Indexed(TextFrameIndex),
    /// Quỹ đạo nhị phân DCD tìm khung hình O(1) theo lát cắt (start, stop, interval) (0 B/khung hình)
    Dcd {
        reader: DcdReader<File>,
        start_idx: usize,
        interval: usize,
    },
}

pub struct Trajectory {
    pub program: Program,
    pub kind: CalcKind,
    pub x_label: String,
    pub has_energy: bool,
    pub natom: usize,
    pub symbols: Vec<String>,
    pub dcd_info: Option<DcdSummary>,
    pub range: Option<RangeSummary>,
    pub truncated_note: Option<String>,
    meta: FrameMeta,
    frames: FrameSource,
    min_energy: f64,
    max_energy: f64,
    x_min: f64,
    x_max: f64,
}

impl Trajectory {
    pub fn len(&self) -> usize {
        match &self.meta {
            FrameMeta::Explicit(v) => v.len(),
            FrameMeta::Uniform { n, .. } => *n,
        }
    }

    pub fn step(&self, i: usize) -> i64 {
        match &self.meta {
            FrameMeta::Explicit(v) => v.get(i).map_or(0, |m| m.step as i64),
            FrameMeta::Uniform { start, stride, .. } => start + (i as i64) * stride,
        }
    }

    pub fn x_val(&self, i: usize) -> f64 {
        match &self.meta {
            FrameMeta::Explicit(v) => v.get(i).map_or(0.0, |m| m.x_val),
            FrameMeta::Uniform { start, stride, .. } => (start + (i as i64) * stride) as f64,
        }
    }

    pub fn energy(&self, i: usize) -> f64 {
        match &self.meta {
            FrameMeta::Explicit(v) => v.get(i).map_or(0.0, |m| m.energy_eh),
            FrameMeta::Uniform { .. } => 0.0,
        }
    }

    pub fn label(&self, i: usize) -> Option<&str> {
        match &self.meta {
            FrameMeta::Explicit(v) => v.get(i).and_then(|m| m.label.as_deref()),
            FrameMeta::Uniform { .. } => None,
        }
    }

    pub fn min_energy_eh(&self) -> f64 {
        self.min_energy
    }

    pub fn max_energy_eh(&self) -> f64 {
        self.max_energy
    }

    pub fn x_bounds(&self) -> (f64, f64) {
        (self.x_min, self.x_max)
    }

    /// Kích thước chỉ mục khung hình trong RAM (byte): 0 cho DCD, 8*n cho XYZ/PDB lập chỉ mục
    #[cfg(test)]
    pub fn index_bytes(&self) -> usize {
        match &self.frames {
            FrameSource::Dcd { .. } => 0,
            FrameSource::Indexed(idx) => idx.offsets.len() * std::mem::size_of::<u64>(),
            FrameSource::Memory(coords) => coords.len() * std::mem::size_of::<[f32; 3]>(),
        }
    }

    /// Nạp tọa độ khung hình `i` trực tiếp vào `out` (tái sử dụng bộ đệm, không cấp phát lại).
    pub fn load_frame(&mut self, i: usize, out: &mut [[f32; 3]]) -> Result<FrameExtras, String> {
        if i >= self.len() {
            return Err(format!("Frame index {i} out of range (0..{})", self.len()));
        }
        if out.len() != self.natom {
            return Err(format!(
                "Coordinate buffer mismatch: expected {} atoms, got {}",
                self.natom,
                out.len()
            ));
        }
        match &mut self.frames {
            FrameSource::Memory(coords) => {
                let start = i * self.natom;
                let end = start + self.natom;
                out.copy_from_slice(&coords[start..end]);
                let label = match &self.meta {
                    FrameMeta::Explicit(v) => v[i].label.as_deref().map(String::from),
                    FrameMeta::Uniform { .. } => None,
                };
                Ok(FrameExtras { cell: None, label })
            }
            FrameSource::Indexed(index) => {
                let mut ex = index.load_frame(i, self.natom, out)?;
                if ex.label.is_none() && (index.start_idx > 0 || index.interval > 1) {
                    ex.label = Some(format!("Frame #{}", index.start_idx + i * index.interval + 1));
                }
                Ok(ex)
            }
            FrameSource::Dcd { reader, start_idx, interval } => {
                let actual = *start_idx + i * *interval;
                let cell = reader.read_frame(actual, out)?;
                let label = (*start_idx > 0 || *interval > 1).then(|| format!("DCD #{}", actual + 1));
                Ok(FrameExtras { cell, label })
            }
        }
    }

    pub fn from_file(path: &Path) -> Option<Self> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        let mut file = File::open(path).ok()?;
        match ext.as_str() {
            "log" | "out" => Self::from_reader(&mut file),
            "xyz" => index_xyz_file(file),
            "pdb" | "ent" => index_pdb_file(file),
            _ => None,
        }
    }

    /// Kiểm tra nhanh tiêu đề DCD (O(1)) và xác thực số nguyên tử trước khi mở hộp thoại chọn khoảng khung hình
    pub fn probe_dcd(path: &Path, expected_natom: usize) -> Result<crate::dcd::DcdHeader, String> {
        let file = File::open(path).map_err(|e| format!("Failed to open DCD file: {e}"))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Failed to read DCD file metadata: {e}"))?
            .len();
        let reader = DcdReader::open(file, file_len)?;
        if reader.hdr.natom != expected_natom {
            return Err(format!(
                "Atom count mismatch: DCD has {} atoms, loaded structure has {}. Please load the matching coordinate file first.",
                reader.hdr.natom,
                expected_natom
            ));
        }
        Ok(reader.hdr)
    }

    /// Áp dụng khoảng khung hình 1-based `[start_frame..=stop_frame]` với bước nhảy `interval`
    /// cho DCD, XYZ hoặc PDB (thu gọn luôn mảng chỉ mục byte với XYZ/PDB để giải phóng RAM thừa).
    pub fn apply_range(&mut self, start_frame: usize, stop_frame: usize, interval: usize) {
        let interval = interval.max(1);
        match &mut self.frames {
            FrameSource::Dcd { reader, start_idx, interval: dcd_int } => {
                let total = reader.hdr.n_frames;
                if total == 0 { return; }
                let start_1 = start_frame.clamp(1, total);
                let stop_1 = stop_frame.clamp(start_1, total);
                let s0 = start_1 - 1;
                let e0 = stop_1 - 1;
                let n = (e0 - s0) / interval + 1;
                *start_idx = s0;
                *dcd_int = interval;
                let base_stride = reader.hdr.nsavc as i64;
                let step_start = reader.hdr.istart as i64 + (s0 as i64) * base_stride;
                let step_stride = base_stride * (interval as i64);
                self.meta = FrameMeta::Uniform { n, start: step_start, stride: step_stride };
                self.x_min = step_start as f64;
                self.x_max = (step_start + (n.saturating_sub(1) as i64) * step_stride) as f64;
                self.range = Some(RangeSummary { total_frames: total, start_frame: start_1, stop_frame: stop_1, interval });
            }
            FrameSource::Indexed(idx) => {
                let total = idx.offsets.len();
                if total == 0 { return; }
                let start_1 = start_frame.clamp(1, total);
                let stop_1 = stop_frame.clamp(start_1, total);
                let s0 = start_1 - 1;
                let e0 = stop_1 - 1;
                if start_1 != 1 || stop_1 != total || interval != 1 {
                    let selected: Vec<u64> = (s0..=e0).step_by(interval).map(|k| idx.offsets[k]).collect();
                    idx.offsets = selected;
                    idx.offsets.shrink_to_fit();
                }
                idx.start_idx = s0;
                idx.interval = interval;
                let n = idx.offsets.len();
                let step_start = start_1 as i64;
                let step_stride = interval as i64;
                self.meta = FrameMeta::Uniform { n, start: step_start, stride: step_stride };
                self.x_min = step_start as f64;
                self.x_max = (step_start + (n.saturating_sub(1) as i64) * step_stride) as f64;
                self.range = Some(RangeSummary { total_frames: total, start_frame: start_1, stop_frame: stop_1, interval });
            }
            FrameSource::Memory(_) => {}
        }
    }

    /// Nạp DCD theo khoảng khung hình 1-based `[start_frame..=stop_frame]` với bước nhảy `interval` (giống PyMOL)
    pub fn from_dcd_range(
        path: &Path,
        symbols: Vec<String>,
        start_frame: usize,
        stop_frame: usize,
        interval: usize,
    ) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Failed to open DCD file: {e}"))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Failed to read DCD file metadata: {e}"))?
            .len();
        let reader = DcdReader::open(file, file_len)?;
        if reader.hdr.natom != symbols.len() {
            return Err(format!(
                "Atom count mismatch: DCD has {} atoms, loaded structure has {}. Please load the matching coordinate file first.",
                reader.hdr.natom,
                symbols.len()
            ));
        }
        let n = reader.hdr.n_frames;
        let natom = reader.hdr.natom;
        let dcd_info = DcdSummary {
            title: reader.hdr.title.clone(),
            delta: reader.hdr.delta,
            nset_header: reader.hdr.nset_header,
            nset_mismatch: reader.hdr.nset_mismatch(),
        };
        let mut traj = Self {
            program: Program::Dcd,
            kind: CalcKind::Trajectory,
            x_label: "Frame".into(),
            has_energy: false,
            natom,
            symbols,
            dcd_info: Some(dcd_info),
            range: None,
            truncated_note: None,
            meta: FrameMeta::Uniform { n, start: 0, stride: 1 },
            frames: FrameSource::Dcd { reader, start_idx: 0, interval: 1 },
            min_energy: 0.0,
            max_energy: 0.0,
            x_min: 0.0,
            x_max: 0.0,
        };
        traj.apply_range(start_frame, stop_frame, interval);
        Ok(traj)
    }

    #[cfg(test)]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut cur = std::io::Cursor::new(bytes);
        Self::from_reader(&mut cur)
    }

    #[cfg(test)]
    pub fn synthetic_uniform(n: usize) -> Self {
        Self {
            program: Program::Dcd,
            kind: CalcKind::Trajectory,
            x_label: "Frame".into(),
            has_energy: false,
            natom: 1,
            symbols: vec!["C".into()],
            dcd_info: None,
            range: None,
            truncated_note: None,
            meta: FrameMeta::Uniform { n, start: 0, stride: 1 },
            frames: FrameSource::Memory(vec![[0.0; 3]; 1]),
            min_energy: 0.0,
            max_energy: 0.0,
            x_min: 0.0,
            x_max: n.saturating_sub(1) as f64,
        }
    }

    pub fn from_reader<R: Read + Seek>(file: &mut R) -> Option<Self> {
        let program = detect_program(file)?;
        file.seek(SeekFrom::Start(0)).ok()?;
        let mut reader = BufReader::new(file);
        let traj = match program {
            Program::Gaussian => parse_gaussian(&mut reader)?,
            Program::Orca => parse_orca(&mut reader)?,
            _ => return None,
        };
        (traj.len() >= 2).then_some(traj)
    }

    fn from_memory(
        program: Program,
        kind: CalcKind,
        x_label: String,
        has_energy: bool,
        symbols: Vec<String>,
        meta: Vec<StepMeta>,
        coords: Vec<[f32; 3]>,
    ) -> Option<Self> {
        let natom = symbols.len();
        if natom == 0 || meta.len() < 2 || coords.len() != meta.len() * natom {
            return None;
        }
        let mut min_e = f64::INFINITY;
        let mut max_e = f64::NEG_INFINITY;
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        for m in &meta {
            if m.energy_eh < min_e { min_e = m.energy_eh; }
            if m.energy_eh > max_e { max_e = m.energy_eh; }
            if m.x_val < x_min { x_min = m.x_val; }
            if m.x_val > x_max { x_max = m.x_val; }
        }
        Some(Self {
            program,
            kind,
            x_label,
            has_energy,
            natom,
            symbols,
            dcd_info: None,
            range: None,
            truncated_note: None,
            meta: FrameMeta::Explicit(meta),
            frames: FrameSource::Memory(coords),
            min_energy: min_e,
            max_energy: max_e,
            x_min,
            x_max,
        })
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

/// Gom các khung hình có cùng số lượng nguyên tử thành mảng tọa độ phẳng + một bảng nguyên tố duy nhất
fn pack_memory_frames(
    frames: Vec<(StepMeta, Vec<String>, Vec<[f32; 3]>)>,
) -> Option<(Vec<String>, Vec<StepMeta>, Vec<[f32; 3]>)> {
    let first_syms = frames.first()?.1.clone();
    let natom = first_syms.len();
    if natom == 0 {
        return None;
    }
    let mut meta = Vec::with_capacity(frames.len());
    let mut coords = Vec::with_capacity(frames.len() * natom);
    for (m, syms, pts) in frames {
        if syms.len() != natom || pts.len() != natom {
            continue;
        }
        meta.push(m);
        coords.extend_from_slice(&pts);
    }
    (meta.len() >= 2).then_some((first_syms, meta, coords))
}

// ============================================================================
// Gaussian: Optimization, IRC, Relaxed / Rigid Scan
// ============================================================================

fn parse_gaussian_orientation<R: BufRead>(
    reader: &mut R,
    raw: &mut Vec<u8>,
) -> Option<(Vec<String>, Vec<[f32; 3]>)> {
    let mut dashes = 0;
    for _ in 0..6 {
        let line = read_lossy_line(reader, raw)?;
        if is_dashes(&line) {
            dashes += 1;
            if dashes == 2 { break; }
        }
    }
    if dashes < 2 { return None; }

    let mut syms = vec![];
    let mut pts = vec![];
    while let Some(line) = read_lossy_line(reader, raw) {
        if is_dashes(&line) {
            return (!pts.is_empty()).then_some((syms, pts));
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
        syms.push(symbol(z_str));
        pts.push(p);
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
    let after_pt = line.split("Point Number:").nth(1)?;
    let pt: i32 = after_pt.split_whitespace().next()?.parse().ok()?;
    let after_path = after_pt.split("Path Number:").nth(1)?;
    let path: i32 = after_path.split_whitespace().next()?.parse().ok()?;
    Some((pt, path))
}

type RawGeom = (Vec<String>, Vec<[f32; 3]>);
type RawIrcEntry = (i32, i32, Option<f64>, RawGeom, f64);

fn parse_gaussian<R: BufRead>(reader: &mut R) -> Option<Trajectory> {
    let mut raw = Vec::new();
    let mut route_is_irc = false;
    let mut route_is_scan = false;
    let mut in_route = false;
    let mut line_num = 0usize;

    let mut cur_geom: Option<RawGeom> = None;
    let mut cur_energy: Option<f64> = None;

    let mut all_steps: Vec<(RawGeom, f64)> = vec![];
    let mut scan_points: Vec<(RawGeom, f64)> = vec![];
    let mut scan_pending_stationary = false;

    let mut seen_irc = false;
    let mut cur_irc_path: i32 = 1;
    let mut cur_irc_pt: Option<i32> = None;
    let mut cur_irc_rxn: Option<f64> = None;
    let mut irc_fresh = false;
    let mut ts_point: Option<(RawGeom, f64)> = None;
    let mut irc_raw: Vec<RawIrcEntry> = vec![];

    let flush_step = |cur_geom: &Option<RawGeom>,
                      cur_energy: &mut Option<f64>,
                      all_steps: &mut Vec<(RawGeom, f64)>| {
        if let (Some(geom), Some(e)) = (cur_geom.as_ref(), *cur_energy) {
            all_steps.push((geom.clone(), e));
            *cur_energy = None;
        }
    };

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        line_num += 1;
        let trimmed = line.trim();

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

        if matches!(trimmed, "Standard orientation:" | "Input orientation:" | "Z-Matrix orientation:") {
            if cur_energy.is_some() {
                flush_step(&cur_geom, &mut cur_energy, &mut all_steps);
            }
            if let Some(geom) = parse_gaussian_orientation(reader, &mut raw) {
                cur_geom = Some(geom);
            }
            continue;
        }

        if let Some(e) = parse_gaussian_energy(&line) {
            cur_energy = Some(e);
            irc_fresh = true;
            continue;
        }

        if trimmed.contains("Stationary point found.") {
            scan_pending_stationary = true;
            if let (Some(geom), Some(e)) = (cur_geom.as_ref(), cur_energy) {
                scan_points.push((geom.clone(), e));
                scan_pending_stationary = false;
            }
            continue;
        }
        if scan_pending_stationary {
            if let (Some(geom), Some(e)) = (cur_geom.as_ref(), cur_energy) {
                scan_points.push((geom.clone(), e));
                scan_pending_stationary = false;
            }
        }

        if line.contains("NET REACTION COORDINATE UP TO THIS POINT") {
            seen_irc = true;
            if let Some(val_str) = line.split('=').nth(1).and_then(|s| s.split_whitespace().next()) {
                cur_irc_rxn = parse_f64(val_str);
            }
            if irc_fresh {
                if let (Some(pt), Some(geom), Some(e)) = (cur_irc_pt.filter(|&p| p > 0), cur_geom.as_ref(), cur_energy) {
                    record_irc_point(&mut irc_raw, &mut ts_point, cur_irc_path, pt, cur_irc_rxn, geom.clone(), e);
                    irc_fresh = false;
                }
            }
            continue;
        }
        if line.contains("Point Number:") && line.contains("Path Number:") {
            seen_irc = true;
            if let Some((pt, path)) = parse_gaussian_irc_point_line(&line) {
                if irc_fresh {
                    if let (Some(geom), Some(e)) = (cur_geom.as_ref(), cur_energy) {
                        record_irc_point(&mut irc_raw, &mut ts_point, path, pt, cur_irc_rxn, geom.clone(), e);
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

    flush_step(&cur_geom, &mut cur_energy, &mut all_steps);

    if (seen_irc || route_is_irc) && (!irc_raw.is_empty() || ts_point.is_some()) {
        if let Some((syms, meta, coords)) = assemble_irc_points(ts_point, irc_raw) {
            let has_rxn = meta.iter().any(|m| m.x_val.fract().abs() > 1e-4);
            let x_label = if has_rxn { "IRC Reaction Coord" } else { "IRC Point" }.to_string();
            return Trajectory::from_memory(Program::Gaussian, CalcKind::Irc, x_label, true, syms, meta, coords);
        }
    }

    if scan_points.len() >= 2 {
        let frames = scan_points
            .into_iter()
            .enumerate()
            .map(|(i, ((syms, pts), energy_eh))| {
                (StepMeta { step: (i + 1) as i32, x_val: (i + 1) as f64, energy_eh, label: None }, syms, pts)
            })
            .collect();
        let (syms, meta, coords) = pack_memory_frames(frames)?;
        return Trajectory::from_memory(Program::Gaussian, CalcKind::Scan, "Scan Step".into(), true, syms, meta, coords);
    }

    if all_steps.len() >= 2 {
        let (kind, x_label) = if route_is_scan {
            (CalcKind::Scan, "Scan Step".into())
        } else {
            (CalcKind::Optimization, "Optimization Step".into())
        };
        let frames = all_steps
            .into_iter()
            .enumerate()
            .map(|(i, ((syms, pts), energy_eh))| {
                (StepMeta { step: (i + 1) as i32, x_val: (i + 1) as f64, energy_eh, label: None }, syms, pts)
            })
            .collect();
        let (syms, meta, coords) = pack_memory_frames(frames)?;
        return Trajectory::from_memory(Program::Gaussian, kind, x_label, true, syms, meta, coords);
    }

    None
}

fn record_irc_point(
    irc_raw: &mut Vec<RawIrcEntry>,
    ts_point: &mut Option<(RawGeom, f64)>,
    path: i32,
    pt: i32,
    rxn: Option<f64>,
    geom: RawGeom,
    energy_eh: f64,
) {
    if pt == 0 {
        if ts_point.is_none() {
            *ts_point = Some((geom, energy_eh));
        }
        return;
    }
    if let Some(existing) = irc_raw.iter_mut().find(|x| x.0 == path && x.1 == pt) {
        if rxn.is_some() { existing.2 = rxn; }
        existing.3 = geom;
        existing.4 = energy_eh;
    } else {
        irc_raw.push((path, pt, rxn, geom, energy_eh));
    }
}

/// Sắp xếp IRC liên tục: nhánh ngược (âm, đảo chiều) -> TS (0) -> nhánh thuận (dương)
fn assemble_irc_points(
    ts_point: Option<(RawGeom, f64)>,
    irc_raw: Vec<RawIrcEntry>,
) -> Option<(Vec<String>, Vec<StepMeta>, Vec<[f32; 3]>)> {
    let mut forward: Vec<_> = irc_raw.iter().filter(|x| x.0 == 1).cloned().collect();
    let mut reverse: Vec<_> = irc_raw.iter().filter(|x| x.0 != 1).cloned().collect();
    forward.sort_by_key(|x| x.1);
    reverse.sort_by_key(|x| std::cmp::Reverse(x.1));

    let mut frames = Vec::with_capacity(reverse.len() + forward.len() + 1);
    for (_, pt, rxn, (syms, pts), energy_eh) in reverse {
        let x = -rxn.map_or(pt as f64, f64::abs);
        frames.push((StepMeta { step: -pt, x_val: x, energy_eh, label: None }, syms, pts));
    }
    if let Some(((syms, pts), energy_eh)) = ts_point {
        frames.push((StepMeta { step: 0, x_val: 0.0, energy_eh, label: Some("TS".into()) }, syms, pts));
    }
    for (_, pt, rxn, (syms, pts), energy_eh) in forward {
        let x = rxn.map_or(pt as f64, f64::abs);
        frames.push((StepMeta { step: pt, x_val: x, energy_eh, label: None }, syms, pts));
    }
    pack_memory_frames(frames)
}

fn has_keyword(lower: &str, kw: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == kw)
}

// ============================================================================
// ORCA: Optimization, IRC, Relaxed Surface Scan
// ============================================================================

fn parse_orca_coords<R: BufRead>(reader: &mut R, raw: &mut Vec<u8>) -> Option<RawGeom> {
    let sep = read_lossy_line(reader, raw)?;
    if !is_dashes(&sep) { return None; }
    let mut syms = vec![];
    let mut pts = vec![];
    while let Some(line) = read_lossy_line(reader, raw) {
        let trimmed = line.trim();
        if trimmed.is_empty() || is_dashes(trimmed) {
            return (!pts.is_empty()).then_some((syms, pts));
        }
        let w: Vec<&str> = trimmed.split_whitespace().collect();
        if let [sym, x, y, z] = w[..] {
            if sym.as_bytes().first().is_some_and(|b| b.is_ascii_alphabetic()) {
                if sym.eq_ignore_ascii_case("DA") { continue; }
                if let (Ok(px), Ok(py), Ok(pz)) = (x.parse::<f32>(), y.parse::<f32>(), z.parse::<f32>()) {
                    syms.push(symbol(sym));
                    pts.push([px, py, pz]);
                    continue;
                }
            }
        }
        return (!pts.is_empty()).then_some((syms, pts));
    }
    (!pts.is_empty()).then_some((syms, pts))
}

fn parse_orca_energy(line: &str) -> Option<f64> {
    let rest = line.split("FINAL SINGLE POINT ENERGY").nth(1)?;
    parse_f64(rest.split_whitespace().next()?)
}

fn parse_orca<R: BufRead>(reader: &mut R) -> Option<Trajectory> {
    let mut raw = Vec::new();
    let mut is_irc = false;
    let mut is_scan = false;

    let mut cur_geom: Option<RawGeom> = None;
    let mut cur_energy: Option<f64> = None;

    let mut opt_steps: Vec<(RawGeom, f64)> = vec![];
    let mut scan_steps: Vec<(Option<String>, RawGeom, f64)> = vec![];
    let mut cur_scan_label: Option<String> = None;
    let mut scan_flushed = true;

    let mut irc_dir: i32 = 0;
    let mut irc_step_num: i32 = 0;
    let mut ts_point: Option<(RawGeom, f64)> = None;
    let mut irc_raw: Vec<RawIrcEntry> = vec![];

    let flush_opt = |geom: &Option<RawGeom>,
                     energy: &mut Option<f64>,
                     opt_steps: &mut Vec<(RawGeom, f64)>| {
        if let (Some(g), Some(e)) = (geom.as_ref(), *energy) {
            let duplicate = opt_steps.last().is_some_and(|(pg, pe)| {
                (pe - e).abs() < 1e-9 && pg.1.len() == g.1.len()
            });
            if !duplicate {
                opt_steps.push((g.clone(), e));
            }
            *energy = None;
        }
    };

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let trimmed = line.trim();

        if trimmed.contains("ORCA IRC CALCULATION") || trimmed.starts_with("IRC STEP") {
            is_irc = true;
        }
        if trimmed.contains("RELAXED SURFACE SCAN") {
            is_scan = true;
        }

        if is_irc {
            let upper = trimmed.to_ascii_uppercase();
            if upper.contains("STARTING FORWARD") || upper.contains("FORWARD IRC") || upper.contains("DIRECTION: FORWARD") {
                if irc_dir == 0 {
                    if let (Some(g), Some(e)) = (cur_geom.as_ref(), cur_energy) {
                        if ts_point.is_none() { ts_point = Some((g.clone(), e)); }
                    }
                }
                irc_dir = 1;
                irc_step_num = 0;
                cur_energy = None;
                continue;
            }
            if upper.contains("STARTING BACKWARD") || upper.contains("BACKWARD IRC") || upper.contains("DIRECTION: BACKWARD") {
                if irc_dir == 0 {
                    if let (Some(g), Some(e)) = (cur_geom.as_ref(), cur_energy) {
                        if ts_point.is_none() { ts_point = Some((g.clone(), e)); }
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

        if trimmed.contains("RELAXED SURFACE SCAN STEP") {
            is_scan = true;
            if !scan_flushed {
                if let (Some(g), Some(e)) = (cur_geom.as_ref(), cur_energy) {
                    scan_steps.push((cur_scan_label.take(), g.clone(), e));
                }
            }
            cur_scan_label = None;
            cur_energy = None;
            scan_flushed = false;
            continue;
        }

        if is_scan && !scan_flushed && cur_scan_label.is_none()
            && (trimmed.starts_with("Bond (") || trimmed.starts_with("Angle (") || trimmed.starts_with("Dihedral ("))
        {
            cur_scan_label = Some(trimmed.to_string());
            continue;
        }

        if trimmed.contains("GEOMETRY OPTIMIZATION CYCLE") && !is_scan && !is_irc {
            flush_opt(&cur_geom, &mut cur_energy, &mut opt_steps);
            continue;
        }

        if trimmed == "CARTESIAN COORDINATES (ANGSTROEM)" {
            if !is_irc && !is_scan && cur_energy.is_some() {
                flush_opt(&cur_geom, &mut cur_energy, &mut opt_steps);
            }
            if let Some(geom) = parse_orca_coords(reader, &mut raw) {
                cur_geom = Some(geom);
            }
            continue;
        }

        if let Some(e) = parse_orca_energy(&line) {
            cur_energy = Some(e);
            if is_irc {
                if let Some(g) = cur_geom.as_ref() {
                    if irc_dir == 0 {
                        ts_point = Some((g.clone(), e));
                    } else {
                        let path = if irc_dir > 0 { 1 } else { 2 };
                        let pt = if irc_step_num > 0 {
                            irc_step_num
                        } else {
                            irc_raw.iter().filter(|x| x.0 == path).count() as i32 + 1
                        };
                        record_irc_point(&mut irc_raw, &mut ts_point, path, pt, None, g.clone(), e);
                    }
                    cur_energy = None;
                }
            }
            continue;
        }

        if is_scan && !scan_flushed && trimmed.contains("THE OPTIMIZATION HAS CONVERGED") {
            if let (Some(g), Some(e)) = (cur_geom.as_ref(), cur_energy) {
                scan_steps.push((cur_scan_label.take(), g.clone(), e));
                scan_flushed = true;
                cur_energy = None;
            }
            continue;
        }
    }

    if is_scan && !scan_flushed {
        if let (Some(g), Some(e)) = (cur_geom.as_ref(), cur_energy) {
            scan_steps.push((cur_scan_label.take(), g.clone(), e));
        }
    }
    flush_opt(&cur_geom, &mut cur_energy, &mut opt_steps);

    if is_irc && (!irc_raw.is_empty() || ts_point.is_some()) {
        if let Some((syms, meta, coords)) = assemble_irc_points(ts_point, irc_raw) {
            return Trajectory::from_memory(Program::Orca, CalcKind::Irc, "IRC Step".into(), true, syms, meta, coords);
        }
    }

    if is_scan && scan_steps.len() >= 2 {
        let frames = scan_steps
            .into_iter()
            .enumerate()
            .map(|(i, (label, (syms, pts), energy_eh))| {
                (
                    StepMeta {
                        step: (i + 1) as i32,
                        x_val: (i + 1) as f64,
                        energy_eh,
                        label: label.map(String::into_boxed_str),
                    },
                    syms,
                    pts,
                )
            })
            .collect();
        let (syms, meta, coords) = pack_memory_frames(frames)?;
        return Trajectory::from_memory(Program::Orca, CalcKind::Scan, "Scan Step".into(), true, syms, meta, coords);
    }

    if opt_steps.len() >= 2 {
        let frames = opt_steps
            .into_iter()
            .enumerate()
            .map(|(i, ((syms, pts), energy_eh))| {
                (StepMeta { step: (i + 1) as i32, x_val: (i + 1) as f64, energy_eh, label: None }, syms, pts)
            })
            .collect();
        let (syms, meta, coords) = pack_memory_frames(frames)?;
        return Trajectory::from_memory(
            Program::Orca,
            CalcKind::Optimization,
            "Optimization Step".into(),
            true,
            syms,
            meta,
            coords,
        );
    }

    None
}

// ============================================================================
// Quỹ đạo đa khung hình XYZ và PDB: lập chỉ mục byte (8 B/khung hình) & đọc lười
// ============================================================================

const INDEX_BUF_CAP: usize = 256 * 1024;

fn read_line_with_pos<R: BufRead>(reader: &mut R, buf: &mut Vec<u8>, pos: &mut u64) -> Option<u64> {
    buf.clear();
    let start = *pos;
    let n = reader.read_until(b'\n', buf).ok()?;
    if n == 0 {
        return None;
    }
    *pos += n as u64;
    Some(start)
}

fn index_xyz_file(mut file: File) -> Option<Trajectory> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut reader = BufReader::with_capacity(INDEX_BUF_CAP, file);
    let mut raw = Vec::with_capacity(256);
    let mut pos = 0u64;
    let mut offsets: Vec<u64> = Vec::new();
    let mut symbols: Vec<String> = Vec::new();
    let mut natom = 0usize;
    let mut truncated_note = None;

    while let Some(line_start) = read_line_with_pos(&mut reader, &mut raw, &mut pos) {
        let line_s = String::from_utf8_lossy(&raw);
        let trimmed = line_s.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(n) = trimmed.parse::<usize>() else {
            break;
        };
        if n == 0 {
            break;
        }
        if offsets.is_empty() {
            // Khung hình 0: đọc danh sách nguyên tố
            let Some(_) = read_line_with_pos(&mut reader, &mut raw, &mut pos) else {
                break;
            };
            let mut syms = Vec::with_capacity(n);
            let mut ok = true;
            for _ in 0..n {
                let Some(_) = read_line_with_pos(&mut reader, &mut raw, &mut pos) else {
                    ok = false;
                    break;
                };
                let al = String::from_utf8_lossy(&raw);
                let mut it = al.split_whitespace();
                let (Some(s), Some(x), Some(y), Some(z)) = (it.next(), it.next(), it.next(), it.next()) else {
                    ok = false;
                    break;
                };
                if x.parse::<f32>().is_err() || y.parse::<f32>().is_err() || z.parse::<f32>().is_err() {
                    ok = false;
                    break;
                }
                syms.push(symbol(s));
            }
            if !ok || syms.len() != n {
                break;
            }
            natom = n;
            symbols = syms;
            offsets.push(line_start);
        } else {
            if n != natom {
                truncated_note = Some(format!(
                    "Stopped XYZ indexing at frame {} (atom count {n} != {natom})",
                    offsets.len() + 1
                ));
                break;
            }
            // Bỏ qua dòng chú thích + n dòng nguyên tử mà không cần phân tích số thực
            let Some(_) = read_line_with_pos(&mut reader, &mut raw, &mut pos) else {
                break;
            };
            let mut complete = true;
            for _ in 0..n {
                if read_line_with_pos(&mut reader, &mut raw, &mut pos).is_none() {
                    complete = false;
                    break;
                }
            }
            if !complete {
                break;
            }
            offsets.push(line_start);
        }
    }

    if offsets.len() < 2 || natom == 0 {
        return None;
    }
    let file = reader.into_inner();
    let n_frames = offsets.len();
    Some(Trajectory {
        program: Program::Xyz,
        kind: CalcKind::Trajectory,
        x_label: "Frame".into(),
        has_energy: false,
        natom,
        symbols,
        dcd_info: None,
        range: Some(RangeSummary { total_frames: n_frames, start_frame: 1, stop_frame: n_frames, interval: 1 }),
        truncated_note,
        meta: FrameMeta::Uniform { n: n_frames, start: 1, stride: 1 },
        frames: FrameSource::Indexed(TextFrameIndex {
            file,
            kind: TextKind::Xyz,
            offsets,
            start_idx: 0,
            interval: 1,
            line_buf: Vec::with_capacity(256),
        }),
        min_energy: 0.0,
        max_energy: 0.0,
        x_min: 1.0,
        x_max: n_frames as f64,
    })
}

fn pdb_line_is_atom(line: &[u8]) -> bool {
    if !(line.starts_with(b"ATOM") || line.starts_with(b"HETATM")) {
        return false;
    }
    match line.get(16) {
        None | Some(b' ' | b'A' | b'1') => true,
        _ => false,
    }
}

fn parse_pdb_symbol(l: &str) -> Option<String> {
    let mut name = l.get(76..78).unwrap_or("").trim().to_string();
    if name.is_empty() {
        let field = l.get(12..16)?;
        let letters: String = field.chars().filter(|c| c.is_ascii_alphabetic()).collect();
        let two = !field.starts_with(' ')
            && !field.starts_with(|c: char| c.is_ascii_digit())
            && !field.starts_with('H');
        name = letters.chars().take(if two { 2 } else { 1 }).collect();
    }
    Some(symbol(&name))
}

fn index_pdb_file(mut file: File) -> Option<Trajectory> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut reader = BufReader::with_capacity(INDEX_BUF_CAP, file);
    let mut raw = Vec::with_capacity(256);
    let mut pos = 0u64;

    let mut offsets: Vec<u64> = Vec::new();
    let mut symbols: Vec<String> = Vec::new();
    let mut natom = 0usize;
    let mut frame_start: Option<u64> = None;
    let mut atom_count = 0usize;
    let mut truncated_note = None;

    while let Some(line_start) = read_line_with_pos(&mut reader, &mut raw, &mut pos) {
        let is_end = raw.starts_with(b"ENDMDL")
            || (raw.starts_with(b"END") && raw.get(3).is_none_or(|b| b.is_ascii_whitespace()));
        if is_end {
            if atom_count > 0 {
                if offsets.is_empty() {
                    natom = atom_count;
                    offsets.push(frame_start.unwrap_or(0));
                } else if atom_count == natom {
                    offsets.push(frame_start.unwrap_or(0));
                } else {
                    truncated_note = Some(format!(
                        "Stopped PDB indexing at frame {} (atom count {atom_count} != {natom})",
                        offsets.len() + 1
                    ));
                    frame_start = None;
                    atom_count = 0;
                    break;
                }
            }
            frame_start = None;
            atom_count = 0;
            continue;
        }

        if frame_start.is_none()
            && (raw.starts_with(b"MODEL")
                || raw.starts_with(b"REMARK")
                || raw.starts_with(b"CRYST1")
                || raw.starts_with(b"ATOM")
                || raw.starts_with(b"HETATM"))
        {
            frame_start = Some(line_start);
        }

        if pdb_line_is_atom(&raw) {
            if offsets.is_empty() {
                let l = String::from_utf8_lossy(&raw);
                if let (Some(sym), Some(xs), Some(ys), Some(zs)) = (
                    parse_pdb_symbol(&l),
                    l.get(30..38),
                    l.get(38..46),
                    l.get(46..54),
                ) {
                    if xs.trim().parse::<f32>().is_ok()
                        && ys.trim().parse::<f32>().is_ok()
                        && zs.trim().parse::<f32>().is_ok()
                    {
                        symbols.push(sym);
                        atom_count += 1;
                    }
                }
            } else {
                atom_count += 1;
            }
        }
    }

    if atom_count > 0 {
        if offsets.is_empty() {
            natom = atom_count;
            offsets.push(frame_start.unwrap_or(0));
        } else if atom_count == natom {
            offsets.push(frame_start.unwrap_or(0));
        }
    }

    if offsets.len() < 2 || natom == 0 {
        return None;
    }
    let file = reader.into_inner();
    let n_frames = offsets.len();
    Some(Trajectory {
        program: Program::Pdb,
        kind: CalcKind::Trajectory,
        x_label: "Frame".into(),
        has_energy: false,
        natom,
        symbols,
        dcd_info: None,
        range: Some(RangeSummary { total_frames: n_frames, start_frame: 1, stop_frame: n_frames, interval: 1 }),
        truncated_note,
        meta: FrameMeta::Uniform { n: n_frames, start: 1, stride: 1 },
        frames: FrameSource::Indexed(TextFrameIndex {
            file,
            kind: TextKind::Pdb,
            offsets,
            start_idx: 0,
            interval: 1,
            line_buf: Vec::with_capacity(256),
        }),
        min_energy: 0.0,
        max_energy: 0.0,
        x_min: 1.0,
        x_max: n_frames as f64,
    })
}

impl TextFrameIndex {
    fn load_frame(
        &mut self,
        idx: usize,
        natom: usize,
        out: &mut [[f32; 3]],
    ) -> Result<FrameExtras, String> {
        let offset = *self
            .offsets
            .get(idx)
            .ok_or_else(|| format!("Frame index {idx} out of range"))?;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Failed to seek trajectory frame {idx}: {e}"))?;
        let mut reader = BufReader::new(&mut self.file);
        match self.kind {
            TextKind::Xyz => {
                // Dòng 1: số nguyên tử
                let count_line = read_lossy_line(&mut reader, &mut self.line_buf)
                    .ok_or_else(|| format!("Unexpected EOF reading XYZ frame {idx}"))?;
                let n: usize = count_line
                    .trim()
                    .parse()
                    .map_err(|_| format!("Malformed XYZ atom count at frame {idx}"))?;
                if n != natom {
                    return Err(format!("XYZ frame {idx} atom count {n} != {natom}"));
                }
                // Dòng 2: chú thích (nhãn + Lattice nếu là extended-XYZ)
                let comment = read_lossy_line(&mut reader, &mut self.line_buf)
                    .ok_or_else(|| format!("Unexpected EOF reading XYZ comment at frame {idx}"))?;
                let cell = parse_extxyz_lattice(&comment);
                let label = {
                    let c = comment.trim();
                    (!c.is_empty()).then(|| c.to_string())
                };
                for (k, slot) in out.iter_mut().enumerate() {
                    let line = read_lossy_line(&mut reader, &mut self.line_buf)
                        .ok_or_else(|| format!("Truncated XYZ frame {idx} at atom {k}"))?;
                    let mut it = line.split_whitespace();
                    let (Some(_s), Some(x), Some(y), Some(z)) = (it.next(), it.next(), it.next(), it.next()) else {
                        return Err(format!("Malformed XYZ atom line at frame {idx}, atom {k}"));
                    };
                    let (Ok(px), Ok(py), Ok(pz)) = (x.parse::<f32>(), y.parse::<f32>(), z.parse::<f32>()) else {
                        return Err(format!("Invalid XYZ float at frame {idx}, atom {k}"));
                    };
                    *slot = [px, py, pz];
                }
                Ok(FrameExtras { cell, label })
            }
            TextKind::Pdb => {
                let mut count = 0usize;
                let mut label: Option<String> = None;
                let mut cell: Option<[f64; 6]> = None;
                while let Some(l) = read_lossy_line(&mut reader, &mut self.line_buf) {
                    let trimmed = l.trim();
                    if l.starts_with("ENDMDL") || (trimmed == "END" && count > 0) {
                        break;
                    }
                    if l.starts_with("MODEL") && count == 0 && label.is_none() {
                        let rest = trimmed.trim_start_matches("MODEL").trim();
                        if !rest.is_empty() {
                            label = Some(format!("Model {rest}"));
                        }
                        continue;
                    }
                    if l.starts_with("REMARK") && count == 0 && label.is_none() {
                        let rest = trimmed.trim_start_matches("REMARK").trim();
                        if let Some(step_part) = rest.split(',').next() {
                            if step_part.starts_with("Step") {
                                label = Some(step_part.trim().to_string());
                            }
                        }
                        continue;
                    }
                    if l.starts_with("CRYST1") && cell.is_none() {
                        cell = parse_cryst1(&l);
                        continue;
                    }
                    if !pdb_line_is_atom(l.as_bytes()) {
                        continue;
                    }
                    let (Some(xs), Some(ys), Some(zs)) = (l.get(30..38), l.get(38..46), l.get(46..54)) else {
                        continue;
                    };
                    let (Ok(x), Ok(y), Ok(z)) = (xs.trim().parse::<f32>(), ys.trim().parse::<f32>(), zs.trim().parse::<f32>()) else {
                        continue;
                    };
                    if count < natom {
                        out[count] = [x, y, z];
                        count += 1;
                    }
                }
                if count != natom {
                    return Err(format!("PDB frame {idx} atom count {count} != {natom}"));
                }
                Ok(FrameExtras { cell, label })
            }
        }
    }
}
