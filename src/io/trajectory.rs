//! Trích xuất chuỗi tọa độ và năng lượng (Optimization, IRC, Scan, Trajectory) với bộ nhớ tối ưu:
//! - Gaussian / ORCA: lưu chung một danh sách nguyên tố (`symbols`) + mảng phẳng `Vec<[f32; 3]>` (12 B/nguyên tử/bước).
//! - XYZ / PDB nhiều khung hình: lập chỉ mục vị trí byte (8 B/khung hình) và đọc tọa độ từng khung hình theo yêu cầu.
//! - DCD nhị phân: tính vị trí khung hình O(1), chỉ giữ một bộ đệm khung hình O(N) trong RAM.

mod dcd_source;
mod gaussian;
mod molden;
mod orca;
mod text_index;
mod vasp;
mod xtc_source;

use crate::io::dcd::DcdReader;
use crate::io::formats::format_id;
use crate::io::text::read_lossy_line;
use crate::io::xtc::XtcReader;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use text_index::{index_gro_file, index_pdb_file, index_xdatcar_file, index_xyz_file, TextFrameIndex};

pub const HARTREE_TO_KCAL: f64 = 627.5094740631;
pub const HARTREE_TO_KJ: f64 = 2625.4996394799;
pub const HARTREE_TO_EV: f64 = 27.211386245988;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Program {
    Gaussian,
    Orca,
    Molden,
    Vasp,
    Xyz,
    Pdb,
    Gro,
    Xdatcar,
    Dcd,
    Xtc,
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
    Ev,
    Hartree,
}

impl EnergyUnit {
    pub fn next(self) -> Self {
        match self {
            EnergyUnit::KcalMol => EnergyUnit::KjMol,
            EnergyUnit::KjMol => EnergyUnit::Ev,
            EnergyUnit::Ev => EnergyUnit::Hartree,
            EnergyUnit::Hartree => EnergyUnit::KcalMol,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            EnergyUnit::KcalMol => "kcal/mol",
            EnergyUnit::KjMol => "kJ/mol",
            EnergyUnit::Ev => "eV",
            EnergyUnit::Hartree => "Hartree",
        }
    }
    pub fn convert(self, energy_eh: f64, ref_eh: f64) -> f64 {
        match self {
            EnergyUnit::KcalMol => (energy_eh - ref_eh) * HARTREE_TO_KCAL,
            EnergyUnit::KjMol => (energy_eh - ref_eh) * HARTREE_TO_KJ,
            EnergyUnit::Ev => (energy_eh - ref_eh) * HARTREE_TO_EV,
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

#[derive(Clone, Debug)]
pub struct XtcSummary {
    pub time_start_ps: f32,
    pub time_end_ps: f32,
    pub precision: f32,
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

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OptConvStep {
    pub max_force: Option<f64>,
    pub rms_force: Option<f64>,
    pub max_step: Option<f64>,
    pub rms_step: Option<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct FrameExtras {
    pub cell: Option<[f64; 6]>,
    pub label: Option<String>,
}

pub(super) struct StepMeta {
    pub(super) step: i32,
    pub(super) x_val: f64,
    pub(super) energy_eh: f64,
    pub(super) label: Option<Box<str>>,
}

enum FrameMeta {
    Explicit(Vec<StepMeta>),
    Uniform { n: usize, start: i64, stride: i64 },
}

enum FrameSource {
    /// Tọa độ phẳng cho mọi bước (n_frames * natom phần tử), kèm ô mạng từng bước nếu biến đổi
    Memory {
        coords: Vec<[f32; 3]>,
        cells: Vec<Option<[f64; 6]>>,
    },
    /// Quỹ đạo XYZ/PDB nhiều khung hình đọc lười qua chỉ mục byte (8 B/khung hình)
    Indexed(TextFrameIndex),
    /// Quỹ đạo nhị phân DCD tìm khung hình O(1) theo lát cắt (start, stop, interval) (0 B/khung hình)
    Dcd {
        reader: DcdReader<File>,
        start_idx: usize,
        interval: usize,
    },
    /// Quỹ đạo nhị phân XTC lập chỉ mục byte (8 B/khung hình) và giải nén lười theo yêu cầu
    Xtc {
        reader: XtcReader<File>,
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
    pub xtc_info: Option<XtcSummary>,
    pub range: Option<RangeSummary>,
    pub truncated_note: Option<String>,
    conv: Vec<OptConvStep>,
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

    pub fn opt_conv(&self, i: usize) -> Option<&OptConvStep> {
        self.conv.get(i)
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

    /// Kích thước chỉ mục khung hình trong RAM (byte): 0 cho DCD, 8*n cho XYZ/PDB/GRO/XTC lập chỉ mục
    #[cfg(test)]
    pub fn index_bytes(&self) -> usize {
        match &self.frames {
            FrameSource::Dcd { .. } => 0,
            FrameSource::Indexed(idx) => idx.offsets.len() * std::mem::size_of::<u64>(),
            FrameSource::Xtc { reader, .. } => reader.index_bytes(),
            FrameSource::Memory { coords, .. } => coords.len() * std::mem::size_of::<[f32; 3]>(),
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
            FrameSource::Memory { coords, cells } => {
                let start = i * self.natom;
                let end = start + self.natom;
                out.copy_from_slice(&coords[start..end]);
                let label = match &self.meta {
                    FrameMeta::Explicit(v) => v[i].label.as_deref().map(String::from),
                    FrameMeta::Uniform { .. } => None,
                };
                let cell = cells.get(i).copied().flatten();
                Ok(FrameExtras { cell, label })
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
            FrameSource::Xtc { reader, start_idx, interval } => {
                let actual = *start_idx + i * *interval;
                let meta = reader.read_frame(i, out)?;
                let time_tag = meta.time_ps.is_finite().then(|| {
                    if meta.step != 0 {
                        format!("Step {}, t = {:.2} ps", meta.step, meta.time_ps)
                    } else {
                        format!("t = {:.2} ps", meta.time_ps)
                    }
                });
                let label = if *start_idx > 0 || *interval > 1 {
                    match time_tag {
                        Some(t) => Some(format!("XTC #{} | {t}", actual + 1)),
                        None => Some(format!("XTC #{}", actual + 1)),
                    }
                } else {
                    time_tag
                };
                Ok(FrameExtras { cell: meta.cell, label })
            }
        }
    }

    pub fn from_file(path: &Path) -> Option<Self> {
        let id = format_id(path);
        let mut file = File::open(path).ok()?;
        match id.as_str() {
            "log" | "out" => Self::from_reader(&mut file),
            "molden" | "molf" | "mold" => {
                let mut reader = BufReader::with_capacity(64 * 1024, file);
                molden::parse_molden(&mut reader)
            }
            "xml" => {
                let mut reader = BufReader::with_capacity(256 * 1024, file);
                vasp::parse_vasprun(&mut reader)
            }
            "xyz" => index_xyz_file(file),
            "pdb" | "ent" => index_pdb_file(file),
            "gro" => index_gro_file(file),
            "xdatcar" => index_xdatcar_file(file),
            _ => None,
        }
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
            FrameSource::Xtc { reader, start_idx, interval: xtc_int } => {
                let total = reader.hdr.n_frames;
                if total == 0 { return; }
                let start_1 = start_frame.clamp(1, total);
                let stop_1 = stop_frame.clamp(start_1, total);
                let s0 = start_1 - 1;
                let e0 = stop_1 - 1;
                if start_1 != 1 || stop_1 != total || interval != 1 {
                    reader.slice_offsets(s0, e0, interval);
                }
                *start_idx = s0;
                *xtc_int = interval;
                let n = reader.offsets.len();
                let step_start = start_1 as i64;
                let step_stride = interval as i64;
                self.meta = FrameMeta::Uniform { n, start: step_start, stride: step_stride };
                self.x_min = step_start as f64;
                self.x_max = (step_start + (n.saturating_sub(1) as i64) * step_stride) as f64;
                self.range = Some(RangeSummary { total_frames: total, start_frame: start_1, stop_frame: stop_1, interval });
            }
            FrameSource::Memory { .. } => {}
        }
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
            xtc_info: None,
            range: None,
            truncated_note: None,
            conv: Vec::new(),
            meta: FrameMeta::Uniform { n, start: 0, stride: 1 },
            frames: FrameSource::Memory { coords: vec![[0.0; 3]; 1], cells: Vec::new() },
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
            Program::Gaussian => gaussian::parse_gaussian(&mut reader)?,
            Program::Orca => orca::parse_orca(&mut reader)?,
            Program::Molden => molden::parse_molden(&mut reader)?,
            Program::Vasp => vasp::parse_vasprun(&mut reader)?,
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
        Self::from_memory_with_cells_and_conv(
            program,
            kind,
            x_label,
            has_energy,
            symbols,
            meta,
            coords,
            Vec::new(),
            Vec::new(),
        )
    }

    fn from_memory_with_conv(
        program: Program,
        kind: CalcKind,
        x_label: String,
        has_energy: bool,
        symbols: Vec<String>,
        meta: Vec<StepMeta>,
        coords: Vec<[f32; 3]>,
        conv: Vec<OptConvStep>,
    ) -> Option<Self> {
        Self::from_memory_with_cells_and_conv(
            program,
            kind,
            x_label,
            has_energy,
            symbols,
            meta,
            coords,
            Vec::new(),
            conv,
        )
    }

    fn from_memory_with_cells(
        program: Program,
        kind: CalcKind,
        x_label: String,
        has_energy: bool,
        symbols: Vec<String>,
        meta: Vec<StepMeta>,
        coords: Vec<[f32; 3]>,
        cells: Vec<Option<[f64; 6]>>,
    ) -> Option<Self> {
        Self::from_memory_with_cells_and_conv(
            program,
            kind,
            x_label,
            has_energy,
            symbols,
            meta,
            coords,
            cells,
            Vec::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_memory_with_cells_and_conv(
        program: Program,
        kind: CalcKind,
        x_label: String,
        has_energy: bool,
        symbols: Vec<String>,
        meta: Vec<StepMeta>,
        coords: Vec<[f32; 3]>,
        cells: Vec<Option<[f64; 6]>>,
        conv: Vec<OptConvStep>,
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
            xtc_info: None,
            range: None,
            truncated_note: None,
            conv,
            meta: FrameMeta::Explicit(meta),
            frames: FrameSource::Memory { coords, cells },
            min_energy: min_e,
            max_energy: max_e,
            x_min,
            x_max,
        })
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
            || t_low.starts_with("[geometries]")
            || t_low.starts_with("[geoconv]")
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trajectory_parsers_cover_gaussian_and_orca_opt_irc_scan() {
        // 1. Gaussian Optimization (kèm EUMP2 dạng lũy thừa Fortran D)
        let g_opt = "\
 Entering Gaussian System
 # B3LYP/6-31G(d) Opt
 ---------------------------------------------------------------------
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          8           0        1.400000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -113.200000     A.U. after 8 cycles
 E2 = -0.100000D+00 EUMP2 = -0.113500000D+03
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          8           0        1.200000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -113.250000     A.U. after 6 cycles
 E2 = -0.110000D+00 EUMP2 = -0.113560000D+03
    -- Stationary point found.
";
        let traj = Trajectory::from_bytes(g_opt.as_bytes()).unwrap();
        assert_eq!(traj.program, Program::Gaussian);
        assert_eq!(traj.kind, CalcKind::Optimization);
        assert_eq!(traj.len(), 2);
        assert!((traj.energy(0) - (-113.50)).abs() < 1e-6);
        assert!((traj.energy(1) - (-113.56)).abs() < 1e-6);

        // 2. Gaussian IRC (Path 1 thuận + TS + Path 2 ngược -> sắp xếp ngược -> TS -> thuận)
        let g_irc = "\
 Entering Gaussian System
 # B3LYP/6-31G(d) IRC=(CalcFC)
 ---------------------------------------------------------------------
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        1.300000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -40.000000     A.U.
 Point Number:   0          Path Number:   1
 Point Number:   1          Path Number:   1
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        1.600000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -40.020000     A.U.
 NET REACTION COORDINATE UP TO THIS POINT =    0.15000
 Point Number:   2          Path Number:   1
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        2.200000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -40.050000     A.U.
 NET REACTION COORDINATE UP TO THIS POINT =    0.30000
 Point Number:   1          Path Number:   2
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        1.090000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -40.030000     A.U.
 NET REACTION COORDINATE UP TO THIS POINT =    0.14000
";
        let traj = Trajectory::from_bytes(g_irc.as_bytes()).unwrap();
        assert_eq!(traj.program, Program::Gaussian);
        assert_eq!(traj.kind, CalcKind::Irc);
        assert_eq!(traj.len(), 4);
        assert_eq!(traj.step(0), -1);
        assert!((traj.x_val(0) - (-0.14)).abs() < 1e-5);
        assert_eq!(traj.step(1), 0);
        assert_eq!(traj.label(1), Some("TS"));
        assert_eq!(traj.step(2), 1);
        assert_eq!(traj.step(3), 2);

        // 3. Gaussian Relaxed Scan (lọc bỏ bước tối ưu trung gian, chỉ giữ điểm Stationary point)
        let g_scan = "\
 Entering Gaussian System
 # B3LYP/6-31G(d) Opt=ModRedundant
 ---------------------------------------------------------------------
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        1.100000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -40.010000     A.U.
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        1.150000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -40.030000     A.U.
    -- Stationary point found.
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        1.800000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -39.980000     A.U.
    -- Stationary point found.
";
        let traj = Trajectory::from_bytes(g_scan.as_bytes()).unwrap();
        assert_eq!(traj.program, Program::Gaussian);
        assert_eq!(traj.kind, CalcKind::Scan);
        assert_eq!(traj.len(), 2);
        assert!((traj.energy(0) - (-40.03)).abs() < 1e-6);
        assert!((traj.energy(1) - (-39.98)).abs() < 1e-6);

        // 4. ORCA Optimization
        let o_opt = "\
 * O   R   C   A *
         *                GEOMETRY OPTIMIZATION CYCLE   1                *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  O     1.400000    0.000000    0.000000

FINAL SINGLE POINT ENERGY      -113.10000000
         *                GEOMETRY OPTIMIZATION CYCLE   2                *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  O     1.200000    0.000000    0.000000

FINAL SINGLE POINT ENERGY      -113.15000000
";
        let traj = Trajectory::from_bytes(o_opt.as_bytes()).unwrap();
        assert_eq!(traj.program, Program::Orca);
        assert_eq!(traj.kind, CalcKind::Optimization);
        assert_eq!(traj.len(), 2);

        // 5. ORCA Relaxed Surface Scan
        let o_scan = "\
 * O   R   C   A *
         *                RELAXED SURFACE SCAN STEP   1                *
Bond (0, 1): 1.10000000
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     1.100000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -40.05000000
                    *** THE OPTIMIZATION HAS CONVERGED ***
         *                RELAXED SURFACE SCAN STEP   2                *
Bond (0, 1): 2.50000000
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     2.500000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -39.95000000
                    *** THE OPTIMIZATION HAS CONVERGED ***
";
        let traj = Trajectory::from_bytes(o_scan.as_bytes()).unwrap();
        assert_eq!(traj.program, Program::Orca);
        assert_eq!(traj.kind, CalcKind::Scan);
        assert_eq!(traj.len(), 2);
        assert_eq!(traj.label(0), Some("Bond (0, 1): 1.10000000"));

        // 6. ORCA IRC
        let o_irc = "\
 * O   R   C   A *
 ORCA IRC CALCULATION
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     1.300000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -40.00000000
Starting FORWARD IRC
IRC STEP 1
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     1.800000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -40.04000000
Starting BACKWARD IRC
IRC STEP 1
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     1.090000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -40.06000000
";
        let traj = Trajectory::from_bytes(o_irc.as_bytes()).unwrap();
        assert_eq!(traj.program, Program::Orca);
        assert_eq!(traj.kind, CalcKind::Irc);
        assert_eq!(traj.len(), 3);
        assert_eq!(traj.step(0), -1);
        assert_eq!(traj.step(1), 0);
        assert_eq!(traj.label(1), Some("TS"));
        assert_eq!(traj.step(2), 1);
    }

    #[test]
    fn xyz_streaming_handles_malformed_tail_cleanly() {
        let mut text = String::new();
        for step in 0..3 {
            text.push_str(&format!("2\nStep {step}\nC 0.0 0.0 0.0\nH 1.0 0.0 {step}.0\n"));
        }
        text.push_str("2\nStep 3\nC 0.0 0.0 0.0\n");
        let tmp_path = std::env::temp_dir().join("cmdview_test_malformed_tail.xyz");
        std::fs::write(&tmp_path, &text).unwrap();
        let mut traj = Trajectory::from_file(&tmp_path).unwrap();
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(traj.len(), 3);
        let mut buf = vec![[0.0f32; 3]; 2];
        let ex2 = traj.load_frame(2, &mut buf).unwrap();
        assert_eq!(ex2.label.as_deref(), Some("Step 2"));
        assert!((buf[1][2] - 2.0).abs() < 1e-5);
    }

}
