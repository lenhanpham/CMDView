//! Nạp quỹ đạo XTC nhị phân theo lát cắt (start, stop, interval), giữ RAM O(N + 8*n_frames).

use super::{CalcKind, FrameMeta, FrameSource, Program, RangeSummary, Trajectory, XtcSummary};
use crate::io::xtc::XtcReader;
use std::fs::File;
use std::path::Path;

impl Trajectory {
    /// Kiểm tra tiêu đề và lập chỉ mục khung hình XTC (không giải nén tọa độ), xác thực số nguyên tử
    pub fn probe_xtc(path: &Path, expected_natom: usize) -> Result<XtcReader<File>, String> {
        let file = File::open(path).map_err(|e| format!("Failed to open XTC file: {e}"))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Failed to read XTC file metadata: {e}"))?
            .len();
        let reader = XtcReader::open(file, file_len)?;
        if reader.hdr.natom != expected_natom {
            return Err(format!(
                "Atom count mismatch: XTC has {} atoms, loaded structure has {}. Please load the matching coordinate file first.",
                reader.hdr.natom,
                expected_natom
            ));
        }
        Ok(reader)
    }

    /// Tạo `Trajectory` từ `XtcReader` đã lập chỉ mục với khoảng khung hình 1-based `[start_frame..=stop_frame]`
    pub fn from_xtc_range(
        reader: XtcReader<File>,
        symbols: Vec<String>,
        start_frame: usize,
        stop_frame: usize,
        interval: usize,
    ) -> Result<Self, String> {
        if reader.hdr.natom != symbols.len() {
            return Err(format!(
                "Atom count mismatch: XTC has {} atoms, loaded structure has {}. Please load the matching coordinate file first.",
                reader.hdr.natom,
                symbols.len()
            ));
        }
        let n = reader.hdr.n_frames;
        let natom = reader.hdr.natom;
        let xtc_info = XtcSummary {
            time_start_ps: reader.hdr.time_start_ps,
            time_end_ps: reader.hdr.time_end_ps,
            precision: reader.hdr.precision,
        };
        let truncated_note = reader.hdr.truncated_note.clone();
        let mut traj = Self {
            program: Program::Xtc,
            kind: CalcKind::Trajectory,
            x_label: "Frame".into(),
            has_energy: false,
            natom,
            symbols,
            dcd_info: None,
            xtc_info: Some(xtc_info),
            range: Some(RangeSummary { total_frames: n, start_frame: 1, stop_frame: n, interval: 1 }),
            truncated_note,
            conv: Vec::new(),
            meta: FrameMeta::Uniform { n, start: 1, stride: 1 },
            frames: FrameSource::Xtc { reader, start_idx: 0, interval: 1 },
            min_energy: 0.0,
            max_energy: 0.0,
            x_min: 1.0,
            x_max: n as f64,
        };
        traj.apply_range(start_frame, stop_frame, interval);
        Ok(traj)
    }
}
