//! Nạp quỹ đạo DCD nhị phân theo lát cắt (start, stop, interval).

use super::{CalcKind, DcdSummary, FrameMeta, FrameSource, Program, Trajectory};
use crate::io::dcd::DcdReader;
use std::fs::File;
use std::path::Path;

impl Trajectory {
    /// Kiểm tra nhanh tiêu đề DCD (O(1)) và xác thực số nguyên tử trước khi mở hộp thoại chọn khoảng khung hình
    pub fn probe_dcd(path: &Path, expected_natom: usize) -> Result<crate::io::dcd::DcdHeader, String> {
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
            xtc_info: None,
            range: None,
            truncated_note: None,
            conv: Vec::new(),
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

}
