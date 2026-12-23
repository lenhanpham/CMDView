//! Parser quỹ đạo ORCA: Optimization, IRC, Relaxed Surface Scan.

use super::gaussian::{assemble_irc_points, record_irc_point, RawGeom, RawIrcEntry};
use super::{pack_memory_frames, CalcKind, Program, StepMeta, Trajectory};
use crate::chem::symbol;
use crate::io::text::{is_dashes, parse_f64, read_lossy_line};
use std::io::BufRead;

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

pub(super) fn parse_orca<R: BufRead>(reader: &mut R) -> Option<Trajectory> {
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

