//! Xuất bảng dữ liệu quỹ đạo (theo luồng) và bảng tần số dao động sang CSV.

use crate::io::trajectory::{EnergyUnit, Trajectory};
use crate::io::vibrations::Vibrations;
use std::fmt::Write as _;
use std::path::Path;


fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Ghi chuỗi điểm năng lượng (Optimization / IRC / Scan / Trajectory) theo luồng CSV (không cấp phát chuỗi lớn)
pub fn write_trajectory_csv<W: std::io::Write>(w: &mut W, traj: &Trajectory) -> std::io::Result<()> {
    let ref_e = traj.min_energy_eh();
    writeln!(w, "Point,Step,X_Value,Energy_Hartree,Rel_Energy_kcal_mol,Rel_Energy_kJ_mol,Label")?;
    for i in 0..traj.len() {
        let step = traj.step(i);
        let x_val = traj.x_val(i);
        let label = traj.label(i).map(csv_escape).unwrap_or_default();
        if traj.has_energy {
            let energy_eh = traj.energy(i);
            let kcal = EnergyUnit::KcalMol.convert(energy_eh, ref_e);
            let kj = EnergyUnit::KjMol.convert(energy_eh, ref_e);
            writeln!(
                w,
                "{},{},{:.6},{:.8},{:.6},{:.6},{}",
                i + 1, step, x_val, energy_eh, kcal, kj, label
            )?;
        } else {
            writeln!(w, "{},{},{:.6},,,,{}", i + 1, step, x_val, label)?;
        }
    }
    Ok(())
}

/// Xuất chuỗi điểm năng lượng thành chuỗi CSV (dùng cho test / file nhỏ)
#[cfg(test)]
pub fn format_trajectory_csv(traj: &Trajectory) -> String {
    let mut buf = Vec::new();
    let _ = write_trajectory_csv(&mut buf, traj);
    String::from_utf8(buf).unwrap_or_default()
}

pub fn save_trajectory_csv(path: &Path, traj: &Trajectory) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| format!("Failed to create CSV: {e}"))?;
    let mut writer = std::io::BufWriter::new(file);
    write_trajectory_csv(&mut writer, traj).map_err(|e| format!("Failed to write CSV: {e}"))
}

/// Xuất bảng tần số dao động (gốc & đã nhân hệ số scale), cường độ IR và hoạt độ Raman (nếu có) ra file CSV
pub fn format_vibrations_csv(vib: &Vibrations, scale_factor: f32) -> String {
    let has_raman = vib.has_raman_activities();
    let mut s = if has_raman {
        String::from("Mode,Frequency_cm-1,Scaled_Freq_cm-1,Symmetry,IR_Intensity_km_mol,Raman_Activity_A4_amu\n")
    } else {
        String::from("Mode,Frequency_cm-1,Scaled_Freq_cm-1,Symmetry,IR_Intensity_km_mol\n")
    };
    for m in &vib.modes {
        let ir = m.ir_intensity.map(|v| format!("{v:.4}")).unwrap_or_default();
        let scaled = m.freq_cm1 * scale_factor;
        if has_raman {
            let raman = m.raman_activity.map(|v| format!("{v:.4}")).unwrap_or_default();
            let _ = writeln!(s, "{},{:.4},{:.4},{},{},{}", m.index, m.freq_cm1, scaled, csv_escape(&m.symmetry), ir, raman);
        } else {
            let _ = writeln!(s, "{},{:.4},{:.4},{},{}", m.index, m.freq_cm1, scaled, csv_escape(&m.symmetry), ir);
        }
    }
    s
}

pub fn save_vibrations_csv(path: &Path, vib: &Vibrations, scale_factor: f32) -> Result<(), String> {
    let content = format_vibrations_csv(vib, scale_factor);
    std::fs::write(path, content).map_err(|e| format!("Failed to write CSV: {e}"))
}

