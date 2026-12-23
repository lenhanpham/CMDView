//! Parser quỹ đạo Gaussian: Optimization, IRC, Relaxed / Rigid Scan.

use super::{pack_memory_frames, CalcKind, Program, StepMeta, Trajectory};
use crate::chem::symbol;
use crate::io::text::{is_dashes, parse_f64, read_lossy_line};
use std::io::BufRead;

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

pub(super) type RawGeom = (Vec<String>, Vec<[f32; 3]>);
pub(super) type RawIrcEntry = (i32, i32, Option<f64>, RawGeom, f64);

pub(super) fn parse_gaussian<R: BufRead>(reader: &mut R) -> Option<Trajectory> {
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

pub(super) fn record_irc_point(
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
pub(super) fn assemble_irc_points(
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

