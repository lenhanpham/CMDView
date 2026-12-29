//! Streaming molecular & calculation metadata parser for Gaussian outputs (`.log` / `.out`).

use super::{
    ChargeScheme, MolecularProperties, OptConvergenceItem, compute_formula_and_mass,
    upsert_charge_scheme,
};
use crate::chem::{Atom, symbol};
use crate::io::text::{is_dashes, parse_f64, read_lossy_line};
use std::io::BufRead;

fn infer_gaussian_calc_type(route: &str) -> String {
    let low = route.to_ascii_lowercase();
    let has_kw = |kw: &str| {
        low.split(|c: char| !c.is_ascii_alphanumeric())
            .any(|t| t == kw)
    };
    let is_opt = has_kw("opt");
    let is_freq = has_kw("freq");
    let is_raman = has_kw("raman");
    let is_irc = has_kw("irc");
    let is_scan = has_kw("scan");
    let is_td = has_kw("td") || has_kw("tda") || has_kw("cis");
    match (is_opt, is_freq, is_raman, is_irc, is_scan, is_td) {
        (_, _, _, true, _, _) => "IRC".into(),
        (_, _, _, _, true, _) => "Potential Surface Scan".into(),
        (true, true, true, _, _, _) => "Opt + Freq (Raman)".into(),
        (true, true, false, _, _, _) => "Opt + Freq".into(),
        (true, false, _, _, _, _) => "Geometry Optimization".into(),
        (false, true, true, _, _, _) => "Freq + Raman".into(),
        (false, true, false, _, _, _) => "Frequency".into(),
        (_, _, _, _, _, true) => "Excited States (TD/CIS)".into(),
        _ => "Single Point".into(),
    }
}

fn parse_post_scf_token(raw_tok: &str) -> Option<String> {
    let before_eq = raw_tok.split('=').next().unwrap_or(raw_tok).trim();
    if before_eq.is_empty() {
        return None;
    }
    let (base, paren) = match before_eq.find('(') {
        Some(idx) => {
            let rest = &before_eq[idx + 1..];
            let inside = rest.split(')').next().unwrap_or("");
            (&before_eq[..idx], Some(inside.trim()))
        }
        None => (before_eq, None),
    };
    let up = base.to_ascii_uppercase();
    let suffix = match paren.map(|p| p.to_ascii_uppercase()) {
        Some(ref p) if p == "T" || p.starts_with("T,") => "(T)",
        Some(ref p) if matches!(p.as_str(), "DQ" | "SDQ" | "SDTQ" | "Q") => match p.as_str() {
            "DQ" => "(DQ)",
            "SDQ" => "(SDQ)",
            "SDTQ" => "(SDTQ)",
            _ => "(Q)",
        },
        _ => "",
    };
    let is_post_scf = matches!(
        up.as_str(),
        "MP2"
            | "RMP2"
            | "UMP2"
            | "ROMP2"
            | "SCS-MP2"
            | "MP3"
            | "RMP3"
            | "UMP3"
            | "MP4"
            | "RMP4"
            | "UMP4"
            | "MP5"
            | "UMP5"
            | "CCD"
            | "RCCD"
            | "UCCD"
            | "CCSD"
            | "RCCSD"
            | "UCCSD"
            | "ROCCSD"
            | "QCISD"
            | "RQCISD"
            | "UQCISD"
            | "CID"
            | "CISD"
            | "RCISD"
            | "UCISD"
            | "BD"
            | "RBD"
            | "UBD"
            | "SAC-CI"
            | "EOMCCSD"
            | "CASSCF"
            | "CAS"
            | "B2PLYP"
            | "RB2PLYP"
            | "UB2PLYP"
            | "B2PLYPD"
            | "B2PLYPD3"
            | "MPW2PLYP"
            | "MPW2PLYPD"
            | "G1"
            | "G2"
            | "G2MP2"
            | "G3"
            | "G3MP2"
            | "G3B3"
            | "G3MP2B3"
            | "G4"
            | "G4MP2"
            | "CBS-4M"
            | "CBS-QB3"
            | "CBS-APNO"
            | "W1U"
            | "W1BD"
            | "W1RO"
    );
    is_post_scf.then(|| format!("{up}{suffix}"))
}

fn infer_gaussian_post_scf_method(route: &str) -> Option<String> {
    for ws in route.split_whitespace() {
        let stripped = ws.trim_start_matches('#');
        if stripped.is_empty() {
            continue;
        }
        let lhs = stripped.split('/').next().unwrap_or(stripped);
        if let Some(m) = parse_post_scf_token(lhs) {
            return Some(m);
        }
    }
    None
}

fn is_gaussian_route_start(trimmed: &str) -> bool {
    trimmed.starts_with('#')
        && trimmed.len() > 1
        && !trimmed.bytes().all(|b| b == b'#')
        && !trimmed.to_ascii_uppercase().starts_with("# OF ")
}

#[derive(Default)]
struct GaussianJobState {
    seen_user_route: bool,
    alpha_occ: Vec<f64>,
    alpha_virt: Vec<f64>,
    beta_occ: Vec<f64>,
    beta_virt: Vec<f64>,
    seen_alpha_virt: bool,
    expect_dipole_line: bool,
    in_freq_section: bool,
    imag_count: usize,
    seen_freq_lines: bool,
    opt_step_count: usize,
}

fn commit_gaussian_route(
    route_buf: &mut String,
    props: &mut MolecularProperties,
    route_post_scf_method: &mut Option<String>,
    job: &mut GaussianJobState,
) {
    let r = route_buf.trim().to_string();
    route_buf.clear();
    if !r.is_empty() {
        if job.seen_user_route {
            props.thermo = super::ThermoSummary::default();
            props.formula = None;
            props.mass_amu = None;
            props.opt_converged = None;
            props.opt_steps = None;
            props.opt_items.clear();
            props.scf_energy_eh = None;
            props.final_energy_eh = None;
            props.final_energy_label = None;
            props.dispersion_eh = None;
            props.basis = None;
            props.solvation = None;
            props.n_basis = None;
            props.n_primitives = None;
            props.n_mos = None;
            props.homo_eh = None;
            props.lumo_eh = None;
            props.beta_homo_eh = None;
            props.beta_lumo_eh = None;
            props.non_canonical_orbitals = false;
            props.dipole_debye = None;
            props.dipole_total_debye = None;
            props.iso_polarizability_au = None;
            props.charge_sets.clear();
            props.forces_eh_bohr.clear();
            props.status = None;
            job.alpha_occ.clear();
            job.alpha_virt.clear();
            job.beta_occ.clear();
            job.beta_virt.clear();
            job.seen_alpha_virt = false;
            job.expect_dipole_line = false;
            job.in_freq_section = false;
            job.imag_count = 0;
            job.seen_freq_lines = false;
            job.opt_step_count = 0;
        }
        job.seen_user_route = true;
        props.calc_type = Some(infer_gaussian_calc_type(&r));
        props.route_or_keywords = Some(r.clone());
        *route_post_scf_method = infer_gaussian_post_scf_method(&r);
        props.method = route_post_scf_method.clone();
        props.scf_reference = None;
    }
}

fn parse_named_kv(line: &str, key: &str) -> Option<f64> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    parse_f64(rest.split_whitespace().next()?)
}

fn parse_gaussian_orientation_atoms<R: BufRead>(
    reader: &mut R,
    raw: &mut Vec<u8>,
) -> Option<(Vec<String>, Vec<[f32; 3]>)> {
    let mut dashes = 0;
    for _ in 0..6 {
        let line = read_lossy_line(reader, raw)?;
        if is_dashes(&line) {
            dashes += 1;
            if dashes == 2 {
                break;
            }
        }
    }
    if dashes < 2 {
        return None;
    }
    let mut syms = Vec::new();
    let mut pts = Vec::new();
    while let Some(line) = read_lossy_line(reader, raw) {
        if is_dashes(&line) {
            return (!syms.is_empty()).then_some((syms, pts));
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
        if z_num <= 0 {
            continue; // skip dummy centers (Bq / X)
        }
        let p = [
            x.parse::<f32>().ok()?,
            y.parse::<f32>().ok()?,
            zc.parse::<f32>().ok()?,
        ];
        syms.push(symbol(z_str));
        pts.push(p);
    }
    (!syms.is_empty()).then_some((syms, pts))
}

fn parse_gaussian_charge_block<R: BufRead>(
    reader: &mut R,
    raw: &mut Vec<u8>,
    name: &str,
) -> Option<ChargeScheme> {
    let mut charges = Vec::new();
    let mut spins = Vec::new();
    let mut started_rows = false;
    for _ in 0..100_000 {
        let Some(line) = read_lossy_line(reader, raw) else {
            break;
        };
        let t = line.trim();
        if t.is_empty() {
            if started_rows {
                break;
            }
            continue;
        }
        if t.starts_with("Sum of ") {
            break;
        }
        let w: Vec<&str> = t.split_whitespace().collect();
        if !started_rows && !w.is_empty() && w.iter().all(|tok| tok.parse::<usize>().is_ok()) {
            // Column header line ("1" or "1   2")
            continue;
        }
        if w.len() >= 3
            && w[0].parse::<usize>().is_ok()
            && w[1].as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
            && let Some(q) = parse_f64(w[2])
        {
            started_rows = true;
            if w[1].eq_ignore_ascii_case("Bq") || w[1].eq_ignore_ascii_case("X") {
                continue;
            }
            charges.push(q);
            if let Some(sp) = w.get(3).and_then(|s| parse_f64(s)) {
                spins.push(sp);
            }
            continue;
        }
        if started_rows {
            break;
        }
    }
    if charges.is_empty() {
        return None;
    }
    let has_spin = spins.len() == charges.len() && spins.iter().any(|v| v.abs() > 1e-7);
    Some(ChargeScheme {
        name: name.into(),
        charges,
        aux_label: has_spin.then_some("Spin"),
        aux_values: if has_spin { spins } else { Vec::new() },
    })
}

fn parse_gaussian_npa_block<R: BufRead>(reader: &mut R, raw: &mut Vec<u8>) -> Option<ChargeScheme> {
    let mut seen_dashes = 0usize;
    let mut charges = Vec::new();
    for _ in 0..100_000 {
        let Some(line) = read_lossy_line(reader, raw) else {
            break;
        };
        let t = line.trim();
        if is_dashes(t) || t.starts_with("===") {
            seen_dashes += 1;
            if seen_dashes >= 2 && !charges.is_empty() {
                break;
            }
            continue;
        }
        if seen_dashes >= 1 {
            let w: Vec<&str> = t.split_whitespace().collect();
            // Natural Population row: Atom  No  Natural_Charge  Core  Valence  Rydberg  Total
            if w.len() >= 3
                && w[0].as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
                && w[1].parse::<usize>().is_ok()
                && let Some(q) = parse_f64(w[2])
            {
                if w[0].eq_ignore_ascii_case("Bq") || w[0].eq_ignore_ascii_case("X") {
                    continue;
                }
                charges.push(q);
            } else if !charges.is_empty() && t.starts_with('*') {
                break;
            }
        }
    }
    (!charges.is_empty()).then_some(ChargeScheme {
        name: "NPA".into(),
        charges,
        aux_label: None,
        aux_values: Vec::new(),
    })
}

fn parse_gaussian_forces_block<R: BufRead>(
    reader: &mut R,
    raw: &mut Vec<u8>,
) -> Option<Vec<[f64; 3]>> {
    let mut seen_dashes = 0usize;
    for _ in 0..4 {
        let line = read_lossy_line(reader, raw)?;
        if is_dashes(line.trim()) {
            seen_dashes += 1;
            break;
        }
    }
    if seen_dashes == 0 {
        return None;
    }
    let mut forces = Vec::new();
    while let Some(line) = read_lossy_line(reader, raw) {
        let t = line.trim();
        if is_dashes(t) {
            break;
        }
        let w: Vec<&str> = t.split_whitespace().collect();
        if w.len() >= 5
            && w[0].parse::<usize>().is_ok()
            && let Ok(z_num) = w[1].parse::<i32>()
            && let (Some(fx), Some(fy), Some(fz)) =
                (parse_f64(w[2]), parse_f64(w[3]), parse_f64(w[4]))
        {
            if z_num <= 0 {
                continue;
            }
            forces.push([fx, fy, fz]);
        } else if !forces.is_empty() {
            break;
        }
    }
    (!forces.is_empty()).then_some(forces)
}

pub(super) fn parse_gaussian_properties<R: BufRead>(reader: &mut R) -> Option<MolecularProperties> {
    let mut props = MolecularProperties::default();
    let mut raw = Vec::with_capacity(256);
    let mut in_route = false;
    let mut skip_internal_route = false;
    let mut just_closed_route = false;
    let mut route_buf = String::new();
    let mut route_post_scf_method: Option<String> = None;
    let mut job = GaussianJobState::default();

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let trimmed = line.trim();

        // Program version banner
        if props.program.is_none() {
            if let Some(rest) = trimmed.strip_prefix("Gaussian ")
                && let Some((ver, rev_part)) = rest.split_once(':')
            {
                let ver_t = ver.trim();
                if matches!(ver_t, "16" | "09" | "03" | "98") {
                    let rev = rev_part.split_whitespace().next().unwrap_or("").trim();
                    props.program = Some(if rev.is_empty() {
                        format!("Gaussian {ver_t}")
                    } else {
                        format!("Gaussian {ver_t} ({rev})")
                    });
                }
            } else if trimmed.starts_with("Entering Gaussian System") {
                props.program = Some("Gaussian".into());
            }
        }

        if trimmed.contains("Proceeding to internal job step") {
            skip_internal_route = true;
            just_closed_route = false;
            continue;
        }
        if trimmed.starts_with("Entering Link 1") || trimmed.starts_with("Entering Gaussian System")
        {
            skip_internal_route = false;
            just_closed_route = false;
        }

        // Route block (# ...): refresh at each user job boundary without 400-line / first-job cap
        if in_route {
            if is_dashes(trimmed) || trimmed.is_empty() {
                in_route = false;
                if skip_internal_route {
                    skip_internal_route = false;
                    route_buf.clear();
                } else {
                    commit_gaussian_route(
                        &mut route_buf,
                        &mut props,
                        &mut route_post_scf_method,
                        &mut job,
                    );
                }
                just_closed_route = is_dashes(trimmed);
                continue;
            }
            let is_body_line = trimmed.starts_with("SCF Done:")
                || (trimmed.starts_with("Charge =") && trimmed.contains("Multiplicity ="))
                || trimmed.starts_with("Standard basis:")
                || matches!(
                    trimmed,
                    "Standard orientation:" | "Input orientation:" | "Z-Matrix orientation:"
                );
            if is_body_line {
                in_route = false;
                just_closed_route = false;
                if skip_internal_route {
                    skip_internal_route = false;
                    route_buf.clear();
                } else {
                    commit_gaussian_route(
                        &mut route_buf,
                        &mut props,
                        &mut route_post_scf_method,
                        &mut job,
                    );
                }
            } else {
                if !route_buf.ends_with(' ') {
                    route_buf.push(' ');
                }
                route_buf.push_str(trimmed);
                continue;
            }
        } else if just_closed_route {
            if is_dashes(trimmed)
                || trimmed.is_empty()
                || trimmed.starts_with("Charge =")
                || trimmed.starts_with("SCF Done:")
            {
                just_closed_route = false;
            }
        } else if is_gaussian_route_start(trimmed) {
            in_route = true;
            route_buf.clear();
            route_buf.push_str(trimmed);
            continue;
        }

        if job.expect_dipole_line {
            job.expect_dipole_line = false;
            if let (Some(dx), Some(dy), Some(dz)) = (
                parse_named_kv(trimmed, "X="),
                parse_named_kv(trimmed, "Y="),
                parse_named_kv(trimmed, "Z="),
            ) {
                props.dipole_debye = Some([dx, dy, dz]);
                props.dipole_total_debye = parse_named_kv(trimmed, "Tot=")
                    .or_else(|| Some((dx * dx + dy * dy + dz * dz).sqrt()));
            }
        }

        if matches!(
            trimmed,
            "Standard orientation:" | "Input orientation:" | "Z-Matrix orientation:"
        ) {
            if let Some((syms, pts)) = parse_gaussian_orientation_atoms(reader, &mut raw) {
                props.atom_symbols = syms;
                props.atom_coords_ang = pts;
            }
            continue;
        }

        if trimmed.starts_with("Charge =") && trimmed.contains("Multiplicity =") {
            let w: Vec<&str> = trimmed.split_whitespace().collect();
            for pair in w.windows(3) {
                if pair[0].eq_ignore_ascii_case("Charge") && pair[1] == "=" {
                    props.charge = pair[2].parse::<i32>().ok();
                } else if pair[0].eq_ignore_ascii_case("Multiplicity") && pair[1] == "=" {
                    props.multiplicity = pair[2].parse::<u32>().ok();
                }
            }
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("Stoichiometry") {
            if let Some(tok) = rest.split_whitespace().next() {
                let clean = tok.split('(').next().unwrap_or(tok).trim();
                if !clean.is_empty() {
                    props.formula = Some(clean.to_string());
                }
            }
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("Full point group") {
            if let Some(pg) = rest.split_whitespace().next() {
                props.point_group = Some(pg.to_string());
            }
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("Rotational constants (GHZ):") {
            let vals: Vec<f64> = rest.split_whitespace().filter_map(parse_f64).collect();
            if vals.len() == 3 {
                props.rot_constants_ghz = Some([vals[0], vals[1], vals[2]]);
            }
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("Standard basis:") {
            if let Some(b) = rest.split_whitespace().next() {
                props.basis = Some(b.to_string());
            }
            continue;
        }

        if trimmed.contains("basis functions,") && trimmed.contains("primitive gaussians") {
            let w: Vec<&str> = trimmed.split_whitespace().collect();
            if w.len() >= 5 {
                if let Ok(nbf) = w[0].parse::<usize>() {
                    props.n_basis = Some(nbf);
                }
                if let Ok(npr) = w[3].parse::<usize>() {
                    props.n_primitives = Some(npr);
                }
            }
            continue;
        }

        if trimmed.contains("alpha electrons") && trimmed.contains("beta electrons") {
            let w: Vec<&str> = trimmed.split_whitespace().collect();
            if w.len() >= 6
                && let (Some(na), Some(nb)) = (parse_f64(w[0]), parse_f64(w[3]))
            {
                props.alpha_electrons = Some(na);
                props.beta_electrons = Some(nb);
                props.total_electrons = Some(na + nb);
            }
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("nuclear repulsion energy") {
            if let Some(tok) = rest.split_whitespace().next()
                && let Some(nr) = parse_f64(tok)
            {
                props.nuclear_repulsion_eh = Some(nr);
            }
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("SCF Done:") {
            let mut scf_m: Option<String> = None;
            if let Some(lpar) = rest.find("E(")
                && let Some(rpar) = rest[lpar + 2..].find(')')
            {
                let m = rest[lpar + 2..lpar + 2 + rpar].trim();
                if !m.is_empty() {
                    scf_m = Some(m.to_string());
                    props.scf_reference = Some(m.to_string());
                    if route_post_scf_method.is_none() {
                        props.method = Some(m.to_string());
                    }
                }
            }
            if let Some(eq_rhs) = rest.split('=').nth(1)
                && let Some(tok) = eq_rhs.split_whitespace().next()
                && let Some(e) = parse_f64(tok)
            {
                props.scf_energy_eh = Some(e);
                props.final_energy_eh = Some(e);
                let lbl_m = scf_m.as_deref().or(props.scf_reference.as_deref());
                props.final_energy_label = Some(match lbl_m {
                    Some(m) => format!("SCF ({m})"),
                    None => "SCF Energy".into(),
                });
            }
            continue;
        }

        for (needle, lbl, corr_method) in [
            ("EUMP2 =", "MP2 Energy", Some("MP2")),
            ("EUMP3 =", "MP3 Energy", Some("MP3")),
            ("UMP4(SDTQ)=", "MP4 Energy", Some("MP4(SDTQ)")),
            ("UMP4(SDQ)=", "MP4 Energy", Some("MP4(SDQ)")),
            ("UMP4(DQ)=", "MP4 Energy", Some("MP4(DQ)")),
            ("CCSD(T)=", "CCSD(T) Energy", Some("CCSD(T)")),
            ("E(CORR)=", "Correlated Energy", None),
            ("Total Energy, E(TD-HF/TD-DFT) =", "TD-DFT / TD-HF Energy", None),
            ("ONIOM: extrapolated energy =", "ONIOM Energy", None),
            ("G4MP2(0 K)=", "G4MP2 (0 K) Energy", Some("G4MP2")),
            ("G4MP2 Energy=", "G4MP2 Energy", Some("G4MP2")),
            ("G4(0 K)=", "G4 (0 K) Energy", Some("G4")),
            ("G4 Energy=", "G4 Energy", Some("G4")),
            ("G3MP2 Energy=", "G3MP2 Energy", Some("G3MP2")),
            ("G3B3 Energy=", "G3B3 Energy", Some("G3B3")),
            ("G3 Energy=", "G3 Energy", Some("G3")),
            ("CBS-QB3 (0 K)=", "CBS-QB3 (0 K) Energy", Some("CBS-QB3")),
        ] {
            if let Some(rhs) = line.split(needle).nth(1)
                && let Some(tok) = rhs.split_whitespace().next()
                && let Some(e) = parse_f64(tok)
            {
                props.final_energy_eh = Some(e);
                props.final_energy_label = Some(lbl.into());
                if let Some(rm) = &route_post_scf_method {
                    props.method = Some(rm.clone());
                } else if let Some(cm) = corr_method {
                    props.method = Some(cm.into());
                }
            }
        }

        // Population analysis & frontier orbital eigenvalues (reset cleanly per step, while
        // preserving SCF HOMO/LUMO across eigenvalue-less post-SCF MP2/CI population blocks!)
        if trimmed.starts_with("Population analysis using") {
            job.alpha_occ.clear();
            job.alpha_virt.clear();
            job.beta_occ.clear();
            job.beta_virt.clear();
            job.seen_alpha_virt = false;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Alpha  occ. eigenvalues --") {
            if job.seen_alpha_virt || job.alpha_occ.is_empty() {
                job.alpha_occ.clear();
                job.alpha_virt.clear();
                job.beta_occ.clear();
                job.beta_virt.clear();
                props.lumo_eh = None;
                props.beta_homo_eh = None;
                props.beta_lumo_eh = None;
                job.seen_alpha_virt = false;
            }
            job.alpha_occ
                .extend(rest.split_whitespace().filter_map(parse_f64));
            props.homo_eh = job.alpha_occ.last().copied();
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Alpha virt. eigenvalues --") {
            job.seen_alpha_virt = true;
            job.alpha_virt
                .extend(rest.split_whitespace().filter_map(parse_f64));
            props.lumo_eh = job.alpha_virt.first().copied();
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Beta  occ. eigenvalues --") {
            job.beta_occ
                .extend(rest.split_whitespace().filter_map(parse_f64));
            props.beta_homo_eh = job.beta_occ.last().copied();
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Beta virt. eigenvalues --") {
            job.beta_virt
                .extend(rest.split_whitespace().filter_map(parse_f64));
            props.beta_lumo_eh = job.beta_virt.first().copied();
            continue;
        }

        // Atomic partial charge blocks
        if matches!(
            trimmed,
            "Mulliken charges:"
                | "Mulliken atomic charges:"
                | "Mulliken charges and spin densities:"
        ) {
            if let Some(cs) = parse_gaussian_charge_block(reader, &mut raw, "Mulliken") {
                upsert_charge_scheme(&mut props.charge_sets, cs);
            }
            continue;
        }
        if matches!(trimmed, "APT charges:" | "APT atomic charges:") {
            if let Some(cs) = parse_gaussian_charge_block(reader, &mut raw, "APT") {
                upsert_charge_scheme(&mut props.charge_sets, cs);
            }
            continue;
        }
        if trimmed == "ESP charges:" {
            if let Some(cs) = parse_gaussian_charge_block(reader, &mut raw, "ESP") {
                upsert_charge_scheme(&mut props.charge_sets, cs);
            }
            continue;
        }
        if trimmed.starts_with("Summary of Natural Population Analysis:") {
            if let Some(cs) = parse_gaussian_npa_block(reader, &mut raw) {
                upsert_charge_scheme(&mut props.charge_sets, cs);
            }
            continue;
        }

        // Dipole & polarizability
        if trimmed.starts_with("Dipole moment (") && trimmed.ends_with("Debye):") {
            job.expect_dipole_line = true;
            continue;
        }
        if trimmed.starts_with("Isotropic polarizability for W=") {
            let w: Vec<&str> = trimmed.split_whitespace().collect();
            if w.len() >= 2
                && let Some(pol) = parse_f64(w[w.len() - 2])
            {
                props.iso_polarizability_au = Some(pol);
            }
            continue;
        }
        if props.iso_polarizability_au.is_none()
            && let Some(rest) = trimmed.strip_prefix("Exact polarizability:")
        {
            let vals: Vec<f64> = rest.split_whitespace().filter_map(parse_f64).collect();
            if vals.len() >= 6 {
                props.iso_polarizability_au = Some((vals[0] + vals[2] + vals[5]) / 3.0);
            }
            continue;
        }

        // Vibrational imaginary mode count & Thermochemistry
        if trimmed.starts_with("Harmonic frequencies (cm**-1)") {
            job.in_freq_section = true;
            job.imag_count = 0;
            job.seen_freq_lines = false;
            continue;
        }
        if job.in_freq_section
            && let Some(rest) = trimmed.strip_prefix("Frequencies --")
        {
            job.seen_freq_lines = true;
            job.imag_count += rest
                .split_whitespace()
                .filter_map(parse_f64)
                .filter(|&f| f < 0.0)
                .count();
            props.thermo.imag_modes = Some(job.imag_count);
            continue;
        }
        if trimmed == "- Thermochemistry -" {
            job.in_freq_section = false;
            if job.seen_freq_lines {
                props.thermo.imag_modes = Some(job.imag_count);
            }
            continue;
        }
        if trimmed.starts_with("Temperature ") && trimmed.contains("Kelvin.") {
            let w: Vec<&str> = trimmed.split_whitespace().collect();
            if w.len() >= 5 {
                props.thermo.temperature_k = parse_f64(w[1]);
                if let Some(p_pos) = w.iter().position(|&s| s == "Pressure")
                    && let Some(pv) = w.get(p_pos + 1).and_then(|s| parse_f64(s))
                {
                    props.thermo.pressure_atm = Some(pv);
                }
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Molecular mass:") {
            if let Some(tok) = rest.split_whitespace().next() {
                props.mass_amu = parse_f64(tok);
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Zero-point correction=") {
            props.thermo.zpe_eh = rest.split_whitespace().next().and_then(parse_f64);
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Sum of electronic and zero-point Energies=") {
            props.thermo.sum_zpe_eh = rest.split_whitespace().next().and_then(parse_f64);
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Sum of electronic and thermal Energies=") {
            props.thermo.thermal_energy_eh = rest.split_whitespace().next().and_then(parse_f64);
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Sum of electronic and thermal Enthalpies=") {
            props.thermo.enthalpy_eh = rest.split_whitespace().next().and_then(parse_f64);
            if let (Some(h), Some(g)) = (props.thermo.enthalpy_eh, props.thermo.gibbs_eh) {
                props.thermo.entropy_ts_eh = Some(h - g);
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Sum of electronic and thermal Free Energies=") {
            props.thermo.gibbs_eh = rest.split_whitespace().next().and_then(parse_f64);
            if let (Some(h), Some(g)) = (props.thermo.enthalpy_eh, props.thermo.gibbs_eh) {
                props.thermo.entropy_ts_eh = Some(h - g);
            }
            continue;
        }

        // Cartesian Forces (Eh/Bohr)
        if trimmed.contains("Forces (Hartrees/Bohr)") && trimmed.starts_with("Center") {
            if let Some(f) = parse_gaussian_forces_block(reader, &mut raw) {
                props.forces_eh_bohr = f;
            }
            continue;
        }

        // Optimization step & convergence table
        if trimmed.starts_with("Step number ") && trimmed.contains(" out of ") {
            if trimmed.contains(" on scan point ") {
                props.calc_type = Some("Potential Surface Scan".into());
            }
            if let Some(n) = trimmed
                .split_whitespace()
                .nth(2)
                .and_then(|s| s.parse::<usize>().ok())
            {
                job.opt_step_count = job.opt_step_count.max(n);
                props.opt_steps = Some(job.opt_step_count);
            }
            continue;
        }
        if trimmed.starts_with("Item")
            && trimmed.contains("Value")
            && trimmed.contains("Threshold")
            && trimmed.contains("Converged?")
        {
            props.opt_items.clear();
            for _ in 0..4 {
                let Some(cl) = read_lossy_line(reader, &mut raw) else {
                    break;
                };
                let cw: Vec<&str> = cl.split_whitespace().collect();
                if cw.len() >= 5 {
                    let name = format!("{} {}", cw[0], cw[1]);
                    if let (Some(val), Some(thr)) = (parse_f64(cw[2]), parse_f64(cw[3])) {
                        let conv = match cw[4] {
                            "YES" => Some(true),
                            "NO" => Some(false),
                            _ => None,
                        };
                        props.opt_items.push(OptConvergenceItem {
                            name,
                            value: val,
                            threshold: Some(thr),
                            converged: conv,
                        });
                    }
                }
            }
            if !props.opt_items.is_empty() {
                props.opt_converged = Some(
                    props
                        .opt_items
                        .iter()
                        .all(|it| it.converged == Some(true)),
                );
            }
            continue;
        }
        if trimmed.contains("-- Stationary point found.") {
            props.opt_converged = Some(true);
            continue;
        }

        // Termination status & program fallback
        if trimmed.starts_with("Normal termination of Gaussian") {
            props.status = Some("Normal termination".into());
            if props.program.as_deref() == Some("Gaussian")
                && let Some(ver) = trimmed.split_whitespace().nth(4)
            {
                let v = ver.trim_end_matches('.');
                props.program = Some(format!("Gaussian {v}"));
            }
        } else if trimmed.starts_with("Error termination") {
            props.status = Some("Error termination".into());
        }
    }

    if in_route && !skip_internal_route {
        commit_gaussian_route(
            &mut route_buf,
            &mut props,
            &mut route_post_scf_method,
            &mut job,
        );
    }

    if !props.atom_symbols.is_empty() && (props.formula.is_none() || props.mass_amu.is_none()) {
        let tmp_atoms: Vec<Atom> = props
            .atom_symbols
            .iter()
            .zip(&props.atom_coords_ang)
            .map(|(s, &p)| Atom { s: s.clone(), p })
            .collect();
        let (f, m) = compute_formula_and_mass(&tmp_atoms);
        if props.formula.is_none() && !f.is_empty() {
            props.formula = Some(f);
        }
        if props.mass_amu.is_none() && m > 0.0 {
            props.mass_amu = Some(m);
        }
    }

    props.has_meaningful_data().then_some(props)
}
