//! Molecular & calculation metadata parser for Molden files (`.molden`, `.molf`, `.mold`,
//! `.molden.input`, and Molden `*.molden.inp`), covering Molpro, OpenMolcas, ORCA, and generic Molden.

use super::{
    AU_DIPOLE_TO_DEBYE, ChargeScheme, MolecularProperties, OptConvergenceItem, atomic_number_of,
    compute_formula_and_mass, evaluate_canonical_frontier_orbitals, upsert_charge_scheme,
};
use crate::chem::{
    Atom,
    basis::{Orbital, Spin, Wavefunction},
    grid::BOHR_TO_ANG,
};
use crate::io::text::parse_f64;
use crate::io::volumetric::molden::{
    apply_molden_ecp_overrides, header_has_unit_token, parse_molden_fallback_atoms_with_indices,
    parse_molden_nval_line, parse_molden_pseudo_line, parse_molden_str,
    resolve_molden_atom_identity,
};
use std::io::BufRead;

fn is_molpro_noncanonical_program(prog: &str) -> bool {
    let up = prog.trim().to_ascii_uppercase();
    matches!(up.as_str(), "LOCALI" | "NBO" | "BOYS" | "PM" | "IBO" | "PIPEK")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GeoconvSub {
    None,
    Energy,
    MaxForce,
    RmsForce,
    MaxStep,
    RmsStep,
}

#[cfg(test)]
pub(super) fn parse_molden_properties<R: BufRead>(reader: &mut R) -> Option<MolecularProperties> {
    parse_molden_properties_with_wf(reader, None)
}

pub(super) fn parse_molden_properties_with_wf<R: BufRead>(
    reader: &mut R,
    loaded_wf: Option<&Wavefunction>,
) -> Option<MolecularProperties> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Sec {
        None,
        Title,
        MolproVars,
        Atoms,
        Nval,
        Pseudo,
        Charge,
        Geoconv(GeoconvSub),
        Freq,
        Forces,
        Mo,
    }

    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();

    let mut seen_molden = false;
    let mut has_molpro_vars = false;
    let mut has_openmolcas_markers = false;
    let mut title_mentions_orca = false;

    let mut molpro_prog: Option<String> = None;
    let mut molpro_lastorb: Option<String> = None;
    let mut molpro_pgroup: Option<String> = None;
    let mut molpro_nelec: Option<f64> = None;
    let mut molpro_spin: Option<f64> = None;
    let mut molpro_energy: Option<f64> = None;
    let mut molpro_enuc: Option<f64> = None;
    let mut dmx: Option<f64> = None;
    let mut dmy: Option<f64> = None;
    let mut dmz: Option<f64> = None;
    let mut dmx_scf: Option<f64> = None;
    let mut dmy_scf: Option<f64> = None;
    let mut dmz_scf: Option<f64> = None;
    let mut prev_molpro_raw_val: Option<&str> = None;
    let mut same_val_streak = 0usize;
    let mut dmz_raw: Option<&str> = None;
    let mut dmz_scf_raw: Option<&str> = None;

    let mut atoms_elem_z: Vec<i32> = Vec::new();
    let mut atoms_eff_charges: Vec<f64> = Vec::new();
    let mut nval_entries: Vec<(i32, f64)> = Vec::new();
    let mut pseudo_entries: Vec<(usize, f64)> = Vec::new();
    let mut charge_scheme_name = String::from("Mulliken");
    let mut raw_charges: Vec<f64> = Vec::new();

    let mut gc_energies: Vec<f64> = Vec::new();
    let mut gc_max_f: Vec<f64> = Vec::new();
    let mut gc_rms_f: Vec<f64> = Vec::new();
    let mut gc_max_s: Vec<f64> = Vec::new();
    let mut gc_rms_s: Vec<f64> = Vec::new();

    let mut freqs: Vec<f64> = Vec::new();
    let mut force_blocks_raw: Vec<(usize, Vec<[f64; 3]>)> = Vec::new();

    // Reuse already-loaded wavefunction when provided to avoid redundant basis/MO calibration
    let owned_wf = if loaded_wf.is_none() {
        parse_molden_str(&text)
    } else {
        None
    };
    let wf_ref = loaded_wf.or(owned_wf.as_ref());
    let (resolved_atoms, keep_indices, source_natom): (Vec<Atom>, Vec<usize>, usize) =
        match wf_ref {
            Some(wf) => {
                let n = wf.atoms.len();
                (wf.atoms.clone(), (0..n).collect(), n)
            }
            None => parse_molden_fallback_atoms_with_indices(&text).unwrap_or_default(),
        };
    let expected_natom = resolved_atoms.len();

    // Also track standalone `[MO]` metadata in case `[GTO]` is omitted
    let mut raw_mo_orbs: Vec<Orbital> = Vec::new();
    let mut cur_mo: Option<(String, f64, Spin, f64, bool)> = None;

    let mut sec = Sec::None;
    let mut li = 0usize;
    while li < lines.len() {
        let trimmed = lines[li].trim();
        li += 1;
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('[') {
            if let Some((sym, ene, sp, occ, _)) = cur_mo.take() {
                raw_mo_orbs.push(Orbital {
                    index_1based: raw_mo_orbs.len() + 1,
                    energy_eh: ene,
                    occ,
                    spin: sp,
                    sym,
                    coefs: Vec::new(),
                });
            }
            let lower = trimmed.to_ascii_lowercase();
            if lower.starts_with("[molden format]") {
                seen_molden = true;
                sec = Sec::None;
            } else if lower.starts_with("[title]") {
                seen_molden = true;
                sec = Sec::Title;
            } else if lower.starts_with("[molpro variables]") {
                seen_molden = true;
                has_molpro_vars = true;
                prev_molpro_raw_val = None;
                same_val_streak = 0;
                sec = Sec::MolproVars;
            } else if lower.starts_with("[n_atoms]")
                || lower.starts_with("[n_geo]")
                || lower.starts_with("[n_freq]")
            {
                seen_molden = true;
                has_openmolcas_markers = true;
                sec = Sec::None;
            } else if lower.starts_with("[atoms]") {
                seen_molden = true;
                atoms_elem_z.clear();
                atoms_eff_charges.clear();
                sec = Sec::Atoms;
            } else if lower.starts_with("[nval]") {
                seen_molden = true;
                sec = Sec::Nval;
            } else if lower.starts_with("[pseudo]") {
                seen_molden = true;
                sec = Sec::Pseudo;
            } else if lower.starts_with("[charge]") {
                seen_molden = true;
                has_openmolcas_markers = true;
                charge_scheme_name = if header_has_unit_token(trimmed, &["loewdin", "lowdin"]) {
                    "Loewdin".into()
                } else {
                    "Mulliken".into()
                };
                raw_charges.clear();
                sec = Sec::Charge;
            } else if lower.starts_with("[geoconv]") {
                seen_molden = true;
                sec = Sec::Geoconv(GeoconvSub::None);
            } else if lower.starts_with("[freq]") {
                seen_molden = true;
                sec = Sec::Freq;
            } else if lower.starts_with("[forces]") {
                seen_molden = true;
                sec = Sec::Forces;
            } else if lower.starts_with("[mo]") {
                seen_molden = true;
                sec = Sec::Mo;
            } else {
                if lower.starts_with("[geometries]")
                    || lower.starts_with("[fr-coord]")
                    || lower.starts_with("[gto]")
                {
                    seen_molden = true;
                }
                sec = Sec::None;
            }
            continue;
        }

        match sec {
            Sec::Title => {
                if trimmed.to_ascii_lowercase().contains("orca") {
                    title_mentions_orca = true;
                }
            }
            Sec::MolproVars => {
                if let Some((raw_k, raw_v)) = trimmed.split_once('=') {
                    let key = raw_k.trim();
                    let val = raw_v.trim();
                    if prev_molpro_raw_val == Some(val) {
                        same_val_streak += 1;
                    } else {
                        same_val_streak = 0;
                    }
                    let is_stale_energy_carry = same_val_streak >= 6
                        || dmz_raw.is_some_and(|d| d == val)
                        || dmz_scf_raw.is_some_and(|d| d == val);
                    match key {
                        "_PROGRAM" if !val.is_empty() => molpro_prog = Some(val.to_string()),
                        "_LASTORB" if !val.is_empty() => molpro_lastorb = Some(val.to_string()),
                        "_PGROUP" if !val.is_empty() => molpro_pgroup = Some(val.to_string()),
                        "_LASTNELEC" => molpro_nelec = parse_f64(val),
                        "_NELEC" | "!NELEC" if molpro_nelec.is_none() => {
                            molpro_nelec = parse_f64(val);
                        }
                        "_LASTSPIN" => molpro_spin = parse_f64(val),
                        "!SPIN" if molpro_spin.is_none() => molpro_spin = parse_f64(val),
                        "_ENERGY" if !is_stale_energy_carry => {
                            if let Some(e) = parse_f64(val)
                                && e.abs() > 1e-12
                            {
                                molpro_energy = Some(e);
                            }
                        }
                        "_ENUC" => {
                            if let Some(en) = parse_f64(val)
                                && en > 0.0
                            {
                                molpro_enuc = Some(en);
                            }
                        }
                        "_DMX" => dmx = parse_f64(val),
                        "_DMY" => dmy = parse_f64(val),
                        "_DMZ" => {
                            dmz = parse_f64(val);
                            if dmz.is_some_and(|v| v.abs() > 1e-12) {
                                dmz_raw = Some(val);
                            }
                        }
                        "_DMX_SCF" => dmx_scf = parse_f64(val),
                        "_DMY_SCF" => dmy_scf = parse_f64(val),
                        "_DMZ_SCF" => {
                            dmz_scf = parse_f64(val);
                            if dmz_scf.is_some_and(|v| v.abs() > 1e-12) {
                                dmz_scf_raw = Some(val);
                            }
                        }
                        _ => {}
                    }
                    prev_molpro_raw_val = Some(val);
                }
            }
            Sec::Atoms => {
                let w: Vec<&str> = trimmed.split_whitespace().collect();
                if w.len() >= 6 {
                    let (_, elem_z, eff_q) = resolve_molden_atom_identity(w[0], w[2]);
                    atoms_elem_z.push(elem_z);
                    atoms_eff_charges.push(eff_q);
                }
            }
            Sec::Nval => {
                if let Some(entry) = parse_molden_nval_line(trimmed) {
                    nval_entries.push(entry);
                }
            }
            Sec::Pseudo => {
                if let Some(entry) = parse_molden_pseudo_line(trimmed) {
                    pseudo_entries.push(entry);
                }
            }
            Sec::Charge => {
                if let Some(tok) = trimmed.split_whitespace().next()
                    && let Some(q) = parse_f64(tok)
                {
                    raw_charges.push(q);
                }
            }
            Sec::Geoconv(sub) => {
                let low = trimmed.to_ascii_lowercase();
                match low.as_str() {
                    "energy" => sec = Sec::Geoconv(GeoconvSub::Energy),
                    "max-force" => sec = Sec::Geoconv(GeoconvSub::MaxForce),
                    "rms-force" => sec = Sec::Geoconv(GeoconvSub::RmsForce),
                    "max-step" => sec = Sec::Geoconv(GeoconvSub::MaxStep),
                    "rms-step" => sec = Sec::Geoconv(GeoconvSub::RmsStep),
                    _ => {
                        if let Some(tok) = trimmed.split_whitespace().next()
                            && let Some(v) = parse_f64(tok)
                        {
                            match sub {
                                GeoconvSub::Energy => gc_energies.push(v),
                                GeoconvSub::MaxForce => gc_max_f.push(v),
                                GeoconvSub::RmsForce => gc_rms_f.push(v),
                                GeoconvSub::MaxStep => gc_max_s.push(v),
                                GeoconvSub::RmsStep => gc_rms_s.push(v),
                                GeoconvSub::None => {}
                            }
                        }
                    }
                }
            }
            Sec::Freq => {
                if let Some(tok) = trimmed.split_whitespace().next()
                    && let Some(f) = parse_f64(tok)
                {
                    freqs.push(f);
                }
            }
            Sec::Forces => {
                let w: Vec<&str> = trimmed.split_whitespace().collect();
                if w.first().is_some_and(|s| s.eq_ignore_ascii_case("point")) {
                    let pt_idx = w
                        .get(1)
                        .and_then(|s| s.parse::<usize>().ok())
                        .and_then(|k| k.checked_sub(1))
                        .unwrap_or(force_blocks_raw.len());
                    // Optional single-integer `<natom>` count line (OpenMolcas style)
                    while li < lines.len() && lines[li].trim().is_empty() {
                        li += 1;
                    }
                    if li >= lines.len() {
                        break;
                    }
                    let peek_w: Vec<&str> = lines[li].split_whitespace().collect();
                    let is_count_line = peek_w.len() == 1
                        && !peek_w[0].starts_with('[')
                        && !peek_w[0].eq_ignore_ascii_case("point");
                    let target_natom = if is_count_line {
                        let Ok(n) = peek_w[0].parse::<usize>() else {
                            return None;
                        };
                        if expected_natom == 0 || (n != source_natom && n != expected_natom) {
                            return None;
                        }
                        li += 1;
                        n
                    } else {
                        source_natom.max(expected_natom)
                    };
                    if target_natom == 0 {
                        continue;
                    }
                    let rem_lines = lines.len().saturating_sub(li);
                    if is_count_line && target_natom > rem_lines && force_blocks_raw.is_empty() {
                        return None;
                    }
                    let mut rows: Vec<[f64; 3]> = Vec::new();
                    for _ in 0..target_natom {
                        while li < lines.len() && lines[li].trim().is_empty() {
                            li += 1;
                        }
                        if li >= lines.len() {
                            break;
                        }
                        let fl = lines[li].trim();
                        if fl.starts_with('[')
                            || fl
                                .split_whitespace()
                                .next()
                                .is_some_and(|s| s.eq_ignore_ascii_case("point"))
                        {
                            break;
                        }
                        li += 1;
                        let fw: Vec<&str> = fl.split_whitespace().collect();
                        if fw.len() < 3 {
                            rows.clear();
                            break;
                        }
                        let (Some(fx), Some(fy), Some(fz)) =
                            (parse_f64(fw[0]), parse_f64(fw[1]), parse_f64(fw[2]))
                        else {
                            rows.clear();
                            break;
                        };
                        if rows.is_empty() {
                            rows.reserve(target_natom.min(rem_lines));
                        }
                        rows.push([fx, fy, fz]);
                    }
                    let valid_len = if is_count_line {
                        rows.len() == target_natom
                    } else {
                        rows.len() == source_natom
                            || (expected_natom > 0 && rows.len() == expected_natom)
                    };
                    if valid_len {
                        let filtered = if rows.len() == source_natom
                            && source_natom != expected_natom
                            && keep_indices.len() == expected_natom
                        {
                            keep_indices.iter().map(|&idx| rows[idx]).collect()
                        } else {
                            rows
                        };
                        force_blocks_raw.push((pt_idx, filtered));
                    } else if is_count_line && force_blocks_raw.is_empty() {
                        return None;
                    }
                }
            }
            Sec::Mo => {
                if wf_ref.is_none() {
                    let low = trimmed.to_ascii_lowercase();
                    if low.starts_with("sym=")
                        || low.starts_with("ene=")
                        || low.starts_with("spin=")
                        || low.starts_with("occup=")
                    {
                        if let Some(eq) = trimmed.find('=') {
                            let k = trimmed[..eq].trim().to_ascii_lowercase();
                            let v = trimmed[eq + 1..].trim();
                            if cur_mo.as_ref().is_some_and(|m| m.4)
                                && let Some((sym, ene, sp, occ, _)) = cur_mo.take()
                            {
                                raw_mo_orbs.push(Orbital {
                                    index_1based: raw_mo_orbs.len() + 1,
                                    energy_eh: ene,
                                    occ,
                                    spin: sp,
                                    sym,
                                    coefs: Vec::new(),
                                });
                            }
                            let entry = cur_mo.get_or_insert_with(|| {
                                (String::new(), 0.0, Spin::Alpha, 0.0, false)
                            });
                            match k.as_str() {
                                "sym" => entry.0 = v.to_string(),
                                "ene" => {
                                    if let Some(e) = parse_f64(v) {
                                        entry.1 = e;
                                    }
                                }
                                "spin" => {
                                    entry.2 = if v.to_ascii_lowercase().starts_with('b') {
                                        Spin::Beta
                                    } else {
                                        Spin::Alpha
                                    };
                                }
                                "occup" => {
                                    if let Some(o) = parse_f64(v) {
                                        entry.3 = o;
                                    }
                                }
                                _ => {}
                            }
                        }
                    } else if let Some(entry) = cur_mo.as_mut() {
                        entry.4 = true;
                    }
                }
            }
            Sec::None => {}
        }
    }
    if let Some((sym, ene, sp, occ, _)) = cur_mo.take() {
        raw_mo_orbs.push(Orbital {
            index_1based: raw_mo_orbs.len() + 1,
            energy_eh: ene,
            occ,
            spin: sp,
            sym,
            coefs: Vec::new(),
        });
    }

    if !seen_molden {
        return None;
    }

    let mut props = MolecularProperties {
        program: Some(if has_molpro_vars {
            "Molpro (Molden)".into()
        } else if has_openmolcas_markers {
            "OpenMolcas (Molden)".into()
        } else if title_mentions_orca {
            "ORCA (Molden)".into()
        } else {
            "Molden".into()
        }),
        ..Default::default()
    };

    if !resolved_atoms.is_empty() {
        props.atom_symbols = resolved_atoms.iter().map(|a| a.s.clone()).collect();
        props.atom_coords_ang = resolved_atoms.iter().map(|a| a.p).collect();
        let (f, m) = compute_formula_and_mass(&resolved_atoms);
        if !f.is_empty() {
            props.formula = Some(f);
        }
        if m > 0.0 {
            props.mass_amu = Some(m);
        }
    }

    apply_molden_ecp_overrides(
        &atoms_elem_z,
        &nval_entries,
        &pseudo_entries,
        &mut atoms_eff_charges,
    );
    let effective_nuclear_charge_sum: f64 = if let Some(wf) = wf_ref {
        wf.nuclear_charges.iter().sum()
    } else if !atoms_eff_charges.is_empty() {
        atoms_eff_charges.iter().sum()
    } else {
        resolved_atoms
            .iter()
            .filter_map(|a| atomic_number_of(&a.s).map(|z| z as f64))
            .sum()
    };

    let non_canon_prog = molpro_prog
        .as_deref()
        .is_some_and(is_molpro_noncanonical_program);
    if non_canon_prog {
        props.non_canonical_orbitals = true;
    }
    if let Some(prog) = &molpro_prog {
        props.calc_type = Some(prog.clone());
    }
    if let Some(orb) = molpro_lastorb {
        props.method = Some(orb);
    }
    if let Some(pg) = molpro_pgroup {
        props.point_group = Some(pg);
    }
    if let Some(ne) = molpro_nelec {
        props.total_electrons = Some(ne);
        if effective_nuclear_charge_sum > 0.0 && (ne - ne.round()).abs() < 0.05 {
            props.charge = Some(effective_nuclear_charge_sum.round() as i32 - ne.round() as i32);
        }
    }
    if let Some(sp) = molpro_spin {
        let mult = (sp.round() as i32).max(0) as u32 + 1;
        props.multiplicity = Some(mult);
    }
    if !non_canon_prog
        && let Some(e) = molpro_energy
    {
        props.final_energy_eh = Some(e);
        props.final_energy_label = Some("Electronic Energy".into());
    }
    if let Some(en) = molpro_enuc {
        props.nuclear_repulsion_eh = Some(en);
    }

    // Dipole moment from Molpro variables (`_DM*` if non-zero, else `_DM*_SCF` if non-zero,
    // else preserve explicit zero dipole vector, in a.u. -> Debye)
    let pick_dm = match (dmx, dmy, dmz) {
        (Some(x), Some(y), Some(z)) if (x * x + y * y + z * z) > 1e-24 => Some([x, y, z]),
        _ => match (dmx_scf, dmy_scf, dmz_scf) {
            (Some(x), Some(y), Some(z)) if (x * x + y * y + z * z) > 1e-24 => Some([x, y, z]),
            _ => match (dmx, dmy, dmz) {
                (Some(x), Some(y), Some(z)) => Some([x, y, z]),
                _ => match (dmx_scf, dmy_scf, dmz_scf) {
                    (Some(x), Some(y), Some(z)) => Some([x, y, z]),
                    _ => None,
                },
            },
        },
    };
    if let Some([ax, ay, az]) = pick_dm {
        let dx = ax * AU_DIPOLE_TO_DEBYE;
        let dy = ay * AU_DIPOLE_TO_DEBYE;
        let dz = az * AU_DIPOLE_TO_DEBYE;
        props.dipole_debye = Some([dx, dy, dz]);
        props.dipole_total_debye = Some((dx * dx + dy * dy + dz * dz).sqrt());
    }

    // Wavefunction / [MO] metadata (with 4-clause non-canonical/multi-reference HOMO/LUMO guard)
    if let Some(wf) = wf_ref {
        props.enrich_from_molecule_and_wavefunction(&resolved_atoms, Some(wf), Some("molden"));
    } else if !raw_mo_orbs.is_empty() {
        let unrestricted = raw_mo_orbs.iter().any(|o| o.spin == Spin::Beta);
        props.n_mos = Some(raw_mo_orbs.len());
        let (ah, al, bh, bl, nc) =
            evaluate_canonical_frontier_orbitals(&raw_mo_orbs, unrestricted, non_canon_prog);
        if nc {
            props.non_canonical_orbitals = true;
        } else {
            props.homo_eh = ah;
            props.lumo_eh = al;
            props.beta_homo_eh = bh;
            props.beta_lumo_eh = bl;
        }
    }

    // [GEOCONV] optimization summary
    if !gc_energies.is_empty() {
        props.opt_steps = Some(gc_energies.len());
        if props.calc_type.is_none() {
            props.calc_type = Some("Geometry Optimization".into());
        }
        if let Some(&last_e) = gc_energies.last()
            && props.final_energy_eh.is_none()
        {
            props.final_energy_eh = Some(last_e);
            props.final_energy_label = Some("Final Optimization Energy".into());
        }
    }
    for (name, series) in [
        ("Maximum Force", &gc_max_f),
        ("RMS Force", &gc_rms_f),
        ("Maximum Step", &gc_max_s),
        ("RMS Step", &gc_rms_s),
    ] {
        if let Some(&last_val) = series.last() {
            props.opt_items.push(OptConvergenceItem {
                name: name.into(),
                value: last_val,
                threshold: None,
                converged: None,
            });
        }
    }

    // [FREQ] summary
    if !freqs.is_empty() {
        let imag = freqs.iter().filter(|&&f| f < -0.05).count();
        props.thermo.imag_modes = Some(imag);
        if props.calc_type.is_none() {
            props.calc_type = Some("Frequency".into());
        }
    }

    // [CHARGE]
    if !raw_charges.is_empty() {
        let filtered_charges = if raw_charges.len() == source_natom
            && source_natom != expected_natom
            && keep_indices.len() == expected_natom
        {
            Some(keep_indices.iter().map(|&idx| raw_charges[idx]).collect())
        } else if expected_natom == 0 || raw_charges.len() == expected_natom {
            Some(raw_charges)
        } else {
            None
        };
        if let Some(charges) = filtered_charges {
            upsert_charge_scheme(
                &mut props.charge_sets,
                ChargeScheme {
                    name: charge_scheme_name,
                    charges,
                    aux_label: None,
                    aux_values: Vec::new(),
                },
            );
        }
    }

    // [FORCES] (calibrate 1.0 Eh/Bohr vs. BOHR_TO_ANG Eh/Ang -> Eh/Bohr against [GEOCONV] max-force)
    if let Some((_, last_raw)) = force_blocks_raw.last()
        && (expected_natom == 0 || last_raw.len() == expected_natom)
    {
        let mut calibrated_scale: Option<f64> = None;
        for (pt_idx, block) in &force_blocks_raw {
            if let Some(&mf_ref) = gc_max_f.get(*pt_idx)
                && mf_ref > 1e-5
            {
                let max_comp = block
                    .iter()
                    .flat_map(|v| [v[0].abs(), v[1].abs(), v[2].abs()])
                    .fold(0.0_f64, f64::max);
                let max_norm = block
                    .iter()
                    .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
                    .fold(0.0_f64, f64::max);
                if max_comp > 1e-6 {
                    let err_bohr = (max_comp - mf_ref)
                        .abs()
                        .min((max_norm - mf_ref).abs());
                    let err_ang = (max_comp * BOHR_TO_ANG - mf_ref)
                        .abs()
                        .min((max_norm * BOHR_TO_ANG - mf_ref).abs());
                    calibrated_scale = Some(if err_ang < err_bohr { BOHR_TO_ANG } else { 1.0 });
                    break;
                }
            }
        }
        let scale = calibrated_scale.unwrap_or(if has_openmolcas_markers {
            BOHR_TO_ANG
        } else {
            1.0
        });
        props.forces_eh_bohr = last_raw
            .iter()
            .map(|v| [v[0] * scale, v[1] * scale, v[2] * scale])
            .collect();
    }

    props.has_meaningful_data().then_some(props)
}
