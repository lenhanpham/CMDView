//! Molden optimization trajectory (`[GEOCONV]` + `[GEOMETRIES]`) parser.

use super::{pack_memory_frames, CalcKind, OptConvStep, Program, StepMeta, Trajectory};
use crate::chem::grid::BOHR_TO_ANG;
use crate::io::text::{parse_f64, read_lossy_line};
use crate::io::volumetric::molden::{
    header_has_unit_token, is_molden_dummy_token, parse_molden_atom_token,
};
use std::io::BufRead;

#[derive(Clone, Copy, PartialEq, Eq)]
enum GeoconvKey {
    None,
    Energy,
    MaxForce,
    RmsForce,
    MaxStep,
    RmsStep,
}

pub(super) fn parse_molden<R: BufRead>(reader: &mut R) -> Option<Trajectory> {
    #[derive(Clone, Copy, PartialEq)]
    enum Sec {
        None,
        Geoconv(GeoconvKey),
        Geometries(f64),
    }

    let mut raw = Vec::with_capacity(256);
    let mut lines: Vec<String> = Vec::new();
    while let Some(line) = read_lossy_line(reader, &mut raw) {
        lines.push(line);
    }

    let mut energies: Vec<f64> = Vec::new();
    let mut max_forces: Vec<f64> = Vec::new();
    let mut rms_forces: Vec<f64> = Vec::new();
    let mut max_steps: Vec<f64> = Vec::new();
    let mut rms_steps: Vec<f64> = Vec::new();

    type RawMoldenFrame = (usize, Vec<String>, Vec<[f32; 3]>, Option<f64>);
    let mut raw_frames: Vec<RawMoldenFrame> = Vec::new();
    let mut next_frame_idx = 0usize;
    let mut sec = Sec::None;
    let mut li = 0usize;

    while li < lines.len() {
        let trimmed = lines[li].trim();
        li += 1;
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('[') {
            let lower = trimmed.to_ascii_lowercase();
            if lower.starts_with("[geoconv]") {
                sec = Sec::Geoconv(GeoconvKey::None);
            } else if lower.starts_with("[geometries]") {
                let scale = if header_has_unit_token(trimmed, &["au", "bohr"]) {
                    BOHR_TO_ANG
                } else {
                    1.0
                };
                sec = Sec::Geometries(scale);
            } else {
                sec = Sec::None;
            }
            continue;
        }

        match sec {
            Sec::Geoconv(cur_key) => {
                let lower = trimmed.to_ascii_lowercase();
                match lower.as_str() {
                    "energy" => sec = Sec::Geoconv(GeoconvKey::Energy),
                    "max-force" => sec = Sec::Geoconv(GeoconvKey::MaxForce),
                    "rms-force" => sec = Sec::Geoconv(GeoconvKey::RmsForce),
                    "max-step" => sec = Sec::Geoconv(GeoconvKey::MaxStep),
                    "rms-step" => sec = Sec::Geoconv(GeoconvKey::RmsStep),
                    _ => {
                        if let Some(tok) = trimmed.split_whitespace().next()
                            && let Some(val) = parse_f64(tok)
                        {
                            match cur_key {
                                GeoconvKey::Energy => energies.push(val),
                                GeoconvKey::MaxForce => max_forces.push(val),
                                GeoconvKey::RmsForce => rms_forces.push(val),
                                GeoconvKey::MaxStep => max_steps.push(val),
                                GeoconvKey::RmsStep => rms_steps.push(val),
                                GeoconvKey::None => {}
                            }
                        }
                    }
                }
            }
            Sec::Geometries(scale) => {
                let Ok(natom) = trimmed.parse::<usize>() else {
                    continue;
                };
                if natom == 0 {
                    sec = Sec::None;
                    continue;
                }
                let orig_idx = next_frame_idx;
                next_frame_idx += 1;
                if li >= lines.len() {
                    sec = Sec::None;
                    continue;
                }
                let comment_trim = lines[li].trim();
                if comment_trim.starts_with('[') {
                    continue;
                }
                let comment_energy = comment_trim
                    .split_whitespace()
                    .next()
                    .filter(|_| comment_trim.split_whitespace().count() == 1)
                    .and_then(parse_f64);
                li += 1;

                let remaining = lines.len().saturating_sub(li);
                if natom > remaining {
                    sec = Sec::None;
                    continue;
                }
                let mut syms = Vec::with_capacity(natom);
                let mut pts = Vec::with_capacity(natom);
                let mut complete = true;
                for _ in 0..natom {
                    if li >= lines.len() {
                        complete = false;
                        break;
                    }
                    let aline = lines[li].trim();
                    if aline.starts_with('[') {
                        complete = false;
                        break;
                    }
                    li += 1;
                    let w: Vec<&str> = aline.split_whitespace().collect();
                    if w.len() < 4 {
                        complete = false;
                        break;
                    }
                    let (Some(x), Some(y), Some(zc)) =
                        (parse_f64(w[1]), parse_f64(w[2]), parse_f64(w[3]))
                    else {
                        complete = false;
                        break;
                    };
                    let p = [(x * scale) as f32, (y * scale) as f32, (zc * scale) as f32];
                    if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                        complete = false;
                        break;
                    }
                    if let Some(s) = parse_molden_atom_token(w[0]) {
                        syms.push(s);
                        pts.push(p);
                    } else if !is_molden_dummy_token(w[0]) {
                        complete = false;
                        break;
                    }
                }
                if complete && !pts.is_empty() {
                    raw_frames.push((orig_idx, syms, pts, comment_energy));
                } else if li >= lines.len() || !lines[li].trim().starts_with('[') {
                    sec = Sec::None;
                }
            }
            Sec::None => {}
        }
    }

    if raw_frames.len() < 2 {
        return None;
    }
    let first_natom = raw_frames[0].2.len();
    let first_syms = raw_frames[0].1.clone();
    raw_frames.retain(|(_, s, p, _)| s == &first_syms && p.len() == first_natom);
    if raw_frames.len() < 2 {
        return None;
    }

    let max_orig_idx = raw_frames
        .iter()
        .map(|&(idx, _, _, _)| idx)
        .max()
        .unwrap_or(0);
    let use_geoconv_energy = energies.len() > max_orig_idx;
    let use_comment_energy =
        !use_geoconv_energy && raw_frames.iter().all(|(_, _, _, ce)| ce.is_some());
    let has_energy = use_geoconv_energy || use_comment_energy;

    let has_conv = !max_forces.is_empty()
        || !rms_forces.is_empty()
        || !max_steps.is_empty()
        || !rms_steps.is_empty();
    let conv: Vec<OptConvStep> = if has_conv {
        raw_frames
            .iter()
            .map(|&(orig_idx, _, _, _)| OptConvStep {
                max_force: max_forces.get(orig_idx).copied(),
                rms_force: rms_forces.get(orig_idx).copied(),
                max_step: max_steps.get(orig_idx).copied(),
                rms_step: rms_steps.get(orig_idx).copied(),
            })
            .collect()
    } else {
        Vec::new()
    };

    let frames: Vec<(StepMeta, Vec<String>, Vec<[f32; 3]>)> = raw_frames
        .into_iter()
        .map(|(orig_idx, syms, pts, ce)| {
            let energy_eh = if use_geoconv_energy {
                energies[orig_idx]
            } else if use_comment_energy {
                ce.unwrap_or(0.0)
            } else {
                0.0
            };
            (
                StepMeta {
                    step: (orig_idx + 1) as i32,
                    x_val: (orig_idx + 1) as f64,
                    energy_eh,
                    label: None,
                },
                syms,
                pts,
            )
        })
        .collect();
    let (syms, meta, coords) = pack_memory_frames(frames)?;
    let (kind, x_label) = if has_energy {
        (CalcKind::Optimization, "Optimization Step".into())
    } else {
        (CalcKind::Trajectory, "Step".into())
    };
    Trajectory::from_memory_with_conv(Program::Molden, kind, x_label, has_energy, syms, meta, coords, conv)
}
