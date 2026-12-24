//! Streaming parser for VASP `vasprun.xml` optimization and AIMD trajectories (energies + per-step cells).

use super::{CalcKind, Program, StepMeta, Trajectory, HARTREE_TO_EV};
use crate::io::cell::{cell_from_vectors, frac_to_canon};
use crate::io::formats::vasp::{parse_vec3_f64, vasp_symbol, xml_rc_cells, xml_tag_text};
use crate::io::text::{parse_f64, read_lossy_line};
use std::io::BufRead;

pub(super) fn parse_vasprun<R: BufRead>(reader: &mut R) -> Option<Trajectory> {
    let mut raw = Vec::with_capacity(256);
    let mut is_vasp_xml = false;
    let mut in_incar = false;
    let mut in_params = false;
    let mut ibrion: Option<i32> = None;
    let mut potim: Option<f64> = None;

    let mut in_atominfo = false;
    let mut in_atoms_array = false;
    let mut symbols: Vec<String> = Vec::new();

    let mut in_calc = false;
    let mut in_scstep = false;
    let mut in_struct = false;
    let mut in_basis = false;
    let mut in_pos = false;
    let mut in_energy = false;

    let mut cur_basis: Vec<[f64; 3]> = Vec::with_capacity(3);
    let mut cur_pos: Vec<[f64; 3]> = Vec::new();
    let mut e_0: Option<f64> = None;
    let mut e_fr: Option<f64> = None;
    let mut e_wo: Option<f64> = None;

    let mut meta: Vec<StepMeta> = Vec::new();
    let mut coords: Vec<[f32; 3]> = Vec::new();
    let mut cells: Vec<Option<[f64; 6]>> = Vec::new();

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let t = line.trim();
        if !is_vasp_xml && (t.contains("<modeling>") || t.contains("<atominfo>")) {
            is_vasp_xml = true;
        }

        if t.contains("<incar>") {
            in_incar = true;
            continue;
        }
        if in_incar {
            if t.contains("</incar>") {
                in_incar = false;
            } else if t.contains("name=\"IBRION\"") {
                if let Some(v) = xml_tag_text(t, "i").and_then(|s| s.parse::<i32>().ok()) {
                    ibrion = Some(v);
                }
            } else if t.contains("name=\"POTIM\"") {
                if let Some(v) = xml_tag_text(t, "i").and_then(parse_f64) {
                    potim = Some(v);
                }
            }
            continue;
        }

        if t.contains("<parameters>") {
            in_params = true;
            continue;
        }
        if in_params {
            if t.contains("</parameters>") {
                in_params = false;
            } else if ibrion.is_none() && t.contains("name=\"IBRION\"") {
                if let Some(v) = xml_tag_text(t, "i").and_then(|s| s.parse::<i32>().ok()) {
                    ibrion = Some(v);
                }
            } else if potim.is_none() && t.contains("name=\"POTIM\"") {
                if let Some(v) = xml_tag_text(t, "i").and_then(parse_f64) {
                    potim = Some(v);
                }
            }
            continue;
        }

        if t.contains("<atominfo>") {
            in_atominfo = true;
            continue;
        }
        if in_atominfo {
            if t.contains("</atominfo>") {
                in_atominfo = false;
                in_atoms_array = false;
            } else if t.contains("<array") && t.contains("name=\"atoms\"") {
                in_atoms_array = true;
            } else if in_atoms_array {
                if t.contains("</array>") {
                    in_atoms_array = false;
                } else if t.contains("<rc>") {
                    let cs = xml_rc_cells(t);
                    if let Some(el) = cs.first() {
                        symbols.push(vasp_symbol(el));
                    }
                }
            }
            continue;
        }

        if t.contains("<calculation>") {
            in_calc = true;
            in_scstep = false;
            in_struct = false;
            in_basis = false;
            in_pos = false;
            in_energy = false;
            cur_basis.clear();
            cur_pos.clear();
            e_0 = None;
            e_fr = None;
            e_wo = None;
            continue;
        }

        if !in_calc {
            continue;
        }

        if t.contains("</calculation>") {
            let natom = symbols.len();
            if natom > 0 && cur_basis.len() == 3 && cur_pos.len() == natom {
                if let Some(cell) = cell_from_vectors(cur_basis[0], cur_basis[1], cur_basis[2]) {
                    let mut step_pts = Vec::with_capacity(natom);
                    let mut ok = true;
                    for &f in &cur_pos {
                        if let Some(p) = frac_to_canon(cell, f) {
                            step_pts.push(p);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        let step_idx = (meta.len() + 1) as i32;
                        let energy_ev = e_0.or(e_fr).or(e_wo).unwrap_or(0.0);
                        let energy_eh = energy_ev / HARTREE_TO_EV;
                        let x_val = if ibrion == Some(0) {
                            match potim {
                                Some(dt) if dt > 0.0 => (step_idx - 1) as f64 * dt,
                                _ => step_idx as f64,
                            }
                        } else {
                            step_idx as f64
                        };
                        let label = if ibrion == Some(0) {
                            potim.filter(|&dt| dt > 0.0).map(|dt| {
                                format!("t = {:.1} fs", (step_idx - 1) as f64 * dt).into_boxed_str()
                            })
                        } else {
                            None
                        };
                        meta.push(StepMeta { step: step_idx, x_val, energy_eh, label });
                        coords.extend_from_slice(&step_pts);
                        cells.push(Some(cell));
                    }
                }
            }
            in_calc = false;
            continue;
        }

        if t.contains("<scstep>") {
            in_scstep = true;
            continue;
        }
        if in_scstep {
            if t.contains("</scstep>") {
                in_scstep = false;
            }
            continue;
        }

        if t.starts_with("<structure") {
            in_struct = true;
            in_basis = false;
            in_pos = false;
            cur_basis.clear();
            cur_pos.clear();
            continue;
        }
        if in_struct {
            if t.contains("</structure>") {
                in_struct = false;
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

        if t.contains("<energy>") {
            in_energy = true;
            continue;
        }
        if in_energy {
            if t.contains("</energy>") {
                in_energy = false;
            } else if t.contains("name=\"e_0_energy\"") {
                e_0 = xml_tag_text(t, "i").and_then(parse_f64);
            } else if t.contains("name=\"e_fr_energy\"") {
                e_fr = xml_tag_text(t, "i").and_then(parse_f64);
            } else if t.contains("name=\"e_wo_entrp\"") {
                e_wo = xml_tag_text(t, "i").and_then(parse_f64);
            }
        }
    }

    if !is_vasp_xml || symbols.is_empty() || meta.len() < 2 {
        return None;
    }

    let (kind, x_label) = match ibrion {
        Some(0) => {
            let xl = if potim.is_some_and(|dt| dt > 0.0) {
                "Time (fs)".to_string()
            } else {
                "MD Step".to_string()
            };
            (CalcKind::Trajectory, xl)
        }
        Some(1..=3) => (CalcKind::Optimization, "Ionic Step".to_string()),
        Some(5..=8) => (CalcKind::Trajectory, "Displacement".to_string()),
        _ => (CalcKind::Optimization, "Ionic Step".to_string()),
    };
    let has_energy = meta.iter().any(|m| m.energy_eh != 0.0);

    Trajectory::from_memory_with_cells(Program::Vasp, kind, x_label, has_energy, symbols, meta, coords, cells)
}
