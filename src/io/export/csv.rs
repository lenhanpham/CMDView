//! Xuất bảng dữ liệu quỹ đạo (theo luồng) và bảng tần số dao động sang CSV.

use crate::io::trajectory::{EnergyUnit, Trajectory};
use crate::io::uvvis::{Polarization, UvVisData, UvVisSpectrum, VaspOpticalMode, EV_TO_NM};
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

fn validate_csv_path(path: &Path) -> Result<(), String> {
    if let Some(ext) = path
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty())
    {
        let low = ext.to_ascii_lowercase();
        if low != "csv" {
            return Err(format!(
                "Unsupported table export format '.{low}' (supported: .csv)"
            ));
        }
    }
    Ok(())
}

pub fn save_trajectory_csv(path: &Path, traj: &Trajectory) -> Result<(), String> {
    validate_csv_path(path)?;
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
    validate_csv_path(path)?;
    let content = format_vibrations_csv(vib, scale_factor);
    std::fs::write(path, content).map_err(|e| format!("Failed to write CSV: {e}"))
}

/// Formats UV-Vis / ECD excited states or VASP dielectric optical curves as CSV.
pub fn format_uvvis_csv(spec: &UvVisSpectrum) -> String {
    let mut s = String::new();
    match &spec.data {
        UvVisData::Discrete { states, has_rotatory } => {
            if *has_rotatory {
                s.push_str("State,Spin,Symmetry,Energy_eV,Wavelength_nm,Oscillator_Strength,Rotatory_Strength_cgs,Major_Transitions\n");
            } else {
                s.push_str("State,Spin,Symmetry,Energy_eV,Wavelength_nm,Oscillator_Strength,Major_Transitions\n");
            }
            for st in states {
                let tr = csv_escape(&st.transition_summary());
                if *has_rotatory {
                    let rot = st.rotatory.map(|r| format!("{r:.4}")).unwrap_or_default();
                    let _ = writeln!(
                        s,
                        "{},{},{},{:.4},{:.2},{:.6},{},{}",
                        st.index,
                        st.multiplicity.short(),
                        csv_escape(&st.symmetry),
                        st.energy_ev,
                        st.wavelength_nm,
                        st.f_osc,
                        rot,
                        tr
                    );
                } else {
                    let _ = writeln!(
                        s,
                        "{},{},{},{:.4},{:.2},{:.6},{}",
                        st.index,
                        st.multiplicity.short(),
                        csv_escape(&st.symmetry),
                        st.energy_ev,
                        st.wavelength_nm,
                        st.f_osc,
                        tr
                    );
                }
            }
        }
        UvVisData::Dielectric { energies_ev, eps_imag, eps_real, .. } => {
            s.push_str("Energy_eV,Wavelength_nm,Eps1_Iso,Eps2_Iso,Absorption_cm-1,Eps2_XX,Eps2_YY,Eps2_ZZ\n");
            for i in 0..energies_ev.len() {
                let e = energies_ev[i] as f64;
                let nm = if e > 1e-4 { EV_TO_NM / e } else { 0.0 };
                let e1 = Polarization::Iso.select(eps_real[i]);
                let e2 = Polarization::Iso.select(eps_imag[i]);
                let alpha = spec.eval_dielectric(e, VaspOpticalMode::Absorption, Polarization::Iso);
                let _ = writeln!(
                    s,
                    "{:.4},{:.2},{:.5},{:.5},{:.2},{:.5},{:.5},{:.5}",
                    e, nm, e1, e2, alpha, eps_imag[i][0], eps_imag[i][1], eps_imag[i][2]
                );
            }
        }
    }
    s
}

pub fn save_uvvis_csv(path: &Path, spec: &UvVisSpectrum) -> Result<(), String> {
    validate_csv_path(path)?;
    let content = format_uvvis_csv(spec);
    std::fs::write(path, content).map_err(|e| format!("Failed to write CSV: {e}"))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PropsCsvTab {
    Summary,
    Charges,
    Forces,
}

pub fn format_properties_csv(
    props: &crate::io::properties::MolecularProperties,
    tab: PropsCsvTab,
    scheme_idx: usize,
) -> String {
    let mut s = String::new();
    match tab {
        PropsCsvTab::Summary => {
            s.push_str("Section,Property,Value\n");
            for (sec, rows) in props.summary_sections() {
                for (k, v) in rows {
                    let _ = writeln!(s, "{},{},{}", csv_escape(sec), csv_escape(&k), csv_escape(&v));
                }
            }
        }
        PropsCsvTab::Charges => {
            let _ = scheme_idx;
            s.push_str("Index,Atom,X_Ang,Y_Ang,Z_Ang");
            for cs in &props.charge_sets {
                let col_name = cs.name.replace(' ', "_");
                let _ = write!(s, ",{}_Charge_e", csv_escape(&col_name));
                if let Some(aux) = cs.aux_label {
                    let _ = write!(s, ",{}_{}", csv_escape(&col_name), csv_escape(aux));
                }
            }
            s.push('\n');
            let n = props
                .atom_symbols
                .len()
                .max(props.charge_sets.first().map_or(0, |c| c.charges.len()));
            for i in 0..n {
                let sym = props.atom_symbols.get(i).map_or("", String::as_str);
                let [x, y, z] = props.atom_coords_ang.get(i).copied().unwrap_or([0.0; 3]);
                let _ = write!(s, "{},{},{:.6},{:.6},{:.6}", i + 1, csv_escape(sym), x, y, z);
                for cs in &props.charge_sets {
                    if let Some(&q) = cs.charges.get(i) {
                        let _ = write!(s, ",{q:.6}");
                    } else {
                        s.push(',');
                    }
                    if cs.aux_label.is_some() {
                        if let Some(&av) = cs.aux_values.get(i) {
                            let _ = write!(s, ",{av:.6}");
                        } else {
                            s.push(',');
                        }
                    }
                }
                s.push('\n');
            }
        }
        PropsCsvTab::Forces => {
            s.push_str("Index,Atom,Fx_Eh_Bohr,Fy_Eh_Bohr,Fz_Eh_Bohr,F_Norm_Eh_Bohr\n");
            for (i, &[fx, fy, fz]) in props.forces_eh_bohr.iter().enumerate() {
                let sym = props.atom_symbols.get(i).map_or("", String::as_str);
                let norm = (fx * fx + fy * fy + fz * fz).sqrt();
                let _ = writeln!(
                    s,
                    "{},{},{:.8},{:.8},{:.8},{:.8}",
                    i + 1,
                    csv_escape(sym),
                    fx,
                    fy,
                    fz,
                    norm
                );
            }
        }
    }
    s
}

pub fn save_properties_csv(
    path: &Path,
    props: &crate::io::properties::MolecularProperties,
    tab: PropsCsvTab,
    scheme_idx: usize,
) -> Result<(), String> {
    validate_csv_path(path)?;
    let content = format_properties_csv(props, tab, scheme_idx);
    std::fs::write(path, content).map_err(|e| format!("Failed to write CSV: {e}"))
}

