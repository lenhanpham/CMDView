//! Streaming molecular & calculation metadata parser for ORCA outputs (`.log` / `.out`,
//! case-insensitive extension, content-detected).

use super::{
    AU_DIPOLE_TO_DEBYE, ChargeScheme, MolecularProperties, OptConvergenceItem,
    compute_formula_and_mass, upsert_charge_scheme,
};
use crate::chem::{Atom, symbol};
use crate::io::text::{is_dashes, parse_f64, read_lossy_line};
use std::io::BufRead;

fn after_dots_or_colon(line: &str) -> Option<&str> {
    if let Some((_, rhs)) = line.split_once("...") {
        return Some(rhs.trim_start_matches('.').trim());
    }
    if let Some((_, rhs)) = line.split_once(':') {
        return Some(rhs.trim());
    }
    None
}

fn infer_orca_bang_metadata(bang_line: &str, props: &mut MolecularProperties) {
    let mut is_opt = false;
    let mut is_freq = false;
    let mut is_irc = false;
    let mut is_scan = false;

    for raw_tok in bang_line.split_whitespace() {
        let low = raw_tok.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "opt" | "tightopt" | "verytightopt" | "looseopt" | "copt" | "optts"
        ) {
            is_opt = true;
            continue;
        }
        if matches!(low.as_str(), "freq" | "numfreq" | "anfreq") {
            is_freq = true;
            continue;
        }
        if low == "irc" {
            is_irc = true;
            continue;
        }
        if low == "scants" {
            is_scan = true;
            continue;
        }
        if low.starts_with("smd(") || low.starts_with("cpcm(") {
            if let Some(lp) = raw_tok.find('(')
                && let Some(rp) = raw_tok.rfind(')')
                && rp > lp + 1
            {
                let model = raw_tok[..lp].to_ascii_uppercase();
                let solv = raw_tok[lp + 1..rp].trim();
                props.solvation = Some(format!("{model} ({solv})"));
            }
            continue;
        }
        // Skip common grid/convergence/print/RI/basis keywords when inferring method
        if props.method.is_none()
            && !low.starts_with("def2")
            && !low.starts_with("cc-pv")
            && !low.starts_with("aug-cc-")
            && !low.starts_with("6-31")
            && !low.starts_with("3-21")
            && !low.starts_with("sto-")
            && !low.starts_with("pc-")
            && !low.starts_with("ma-def2")
            && !low.starts_with("sarc")
            && !low.starts_with("print")
            && !low.starts_with("largeprint")
            && !low.starts_with("miniprint")
            && !low.starts_with("normalprint")
            && !low.starts_with("tightscf")
            && !low.starts_with("verytightscf")
            && !low.starts_with("grid")
            && !low.starts_with("defgrid")
            && !low.starts_with("rijcosx")
            && !low.starts_with("ri-")
            && !matches!(
                low.as_str(),
                "sp"
                    | "engrad"
                    | "noautostart"
                    | "nopop"
                    | "pal"
                    | "ri"
                    | "xyzfile"
                    | "uks"
                    | "rks"
                    | "roks"
            )
        {
            props.method = Some(raw_tok.to_string());
        }
    }

    if props.calc_type.is_none() {
        props.calc_type = Some(match (is_opt, is_freq, is_irc, is_scan) {
            (_, _, true, _) => "IRC".into(),
            (_, _, _, true) => "Relaxed Surface Scan".into(),
            (true, true, _, _) => "Opt + Freq".into(),
            (true, false, _, _) => "Geometry Optimization".into(),
            (false, true, _, _) => "Frequency".into(),
            _ => "Single Point".into(),
        });
    }
}

fn parse_orca_coords_block<R: BufRead>(
    reader: &mut R,
    raw: &mut Vec<u8>,
) -> Option<(Vec<String>, Vec<[f32; 3]>)> {
    let sep = read_lossy_line(reader, raw)?;
    if !is_dashes(sep.trim()) {
        return None;
    }
    let mut syms = Vec::new();
    let mut pts = Vec::new();
    while let Some(line) = read_lossy_line(reader, raw) {
        let t = line.trim();
        if t.is_empty() || is_dashes(t) {
            break;
        }
        let w: Vec<&str> = t.split_whitespace().collect();
        if let [sym, x, y, z] = w[..]
            && sym.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
        {
            if sym.eq_ignore_ascii_case("DA") {
                continue;
            }
            if let (Ok(px), Ok(py), Ok(pz)) =
                (x.parse::<f32>(), y.parse::<f32>(), z.parse::<f32>())
            {
                syms.push(symbol(sym));
                pts.push([px, py, pz]);
                continue;
            }
        }
        break;
    }
    (!syms.is_empty()).then_some((syms, pts))
}

fn parse_orca_atomic_charges<R: BufRead>(
    reader: &mut R,
    raw: &mut Vec<u8>,
    name: &str,
) -> Option<ChargeScheme> {
    let mut charges = Vec::new();
    let mut spins = Vec::new();
    let mut started = false;
    for _ in 0..100_000 {
        let Some(line) = read_lossy_line(reader, raw) else {
            break;
        };
        let t = line.trim();
        if !started && is_dashes(t) {
            continue;
        }
        if t.is_empty() || t.starts_with("Sum of ") {
            if started {
                break;
            }
            continue;
        }
        // Format: "   0 O :   -0.830776" or "   0 O :   -0.830776   0.123456"
        if let Some((lhs, rhs)) = t.split_once(':') {
            let lw: Vec<&str> = lhs.split_whitespace().collect();
            let rw: Vec<&str> = rhs.split_whitespace().collect();
            if lw.len() >= 2
                && lw[0].parse::<usize>().is_ok()
                && let Some(q) = rw.first().and_then(|s| parse_f64(s))
            {
                started = true;
                if lw[1].eq_ignore_ascii_case("DA") {
                    continue;
                }
                charges.push(q);
                if let Some(sp) = rw.get(1).and_then(|s| parse_f64(s)) {
                    spins.push(sp);
                }
                continue;
            }
        }
        if started {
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

fn parse_orca_mayer_block<R: BufRead>(reader: &mut R, raw: &mut Vec<u8>) -> Option<ChargeScheme> {
    let mut seen_header = false;
    let mut charges = Vec::new();
    let mut valences = Vec::new();
    for _ in 0..100_000 {
        let Some(line) = read_lossy_line(reader, raw) else {
            break;
        };
        let t = line.trim();
        if !seen_header {
            if t.starts_with("ATOM") && t.contains("QA") && t.contains("VA") {
                seen_header = true;
            }
            continue;
        }
        if t.is_empty() {
            if !charges.is_empty() {
                break;
            }
            continue;
        }
        let w: Vec<&str> = t.split_whitespace().collect();
        // Row: 0 O  8.8308  8.0000  -0.8308  1.6421  1.6421  -0.0000
        if w.len() >= 6
            && w[0].parse::<usize>().is_ok()
            && let (Some(qa), Some(va)) = (parse_f64(w[4]), parse_f64(w[5]))
        {
            if w[1].eq_ignore_ascii_case("DA") {
                continue;
            }
            charges.push(qa);
            valences.push(va);
        } else if !charges.is_empty() {
            break;
        }
    }
    (!charges.is_empty()).then_some(ChargeScheme {
        name: "Mayer".into(),
        charges,
        aux_label: Some("Valence"),
        aux_values: valences,
    })
}

fn parse_orca_orbital_energies<R: BufRead>(
    reader: &mut R,
    raw: &mut Vec<u8>,
    props: &mut MolecularProperties,
) {
    let mut spin_down = false;
    let mut saw_spin_down = false;
    let mut started = false;
    let mut up_homo: Option<f64> = None;
    let mut up_lumo: Option<f64> = None;
    let mut dn_homo: Option<f64> = None;
    let mut dn_lumo: Option<f64> = None;
    let mut up_count = 0usize;
    let mut occs: Vec<f64> = Vec::new();

    for _ in 0..200_000 {
        let Some(line) = read_lossy_line(reader, raw) else {
            break;
        };
        let t = line.trim();
        if is_dashes(t) {
            if started && t.len() >= 16 {
                break;
            }
            continue;
        }
        if t.is_empty() {
            continue;
        }
        if t.starts_with("SPIN UP ORBITALS") {
            spin_down = false;
            continue;
        }
        if t.starts_with("SPIN DOWN ORBITALS") {
            spin_down = true;
            saw_spin_down = true;
            continue;
        }
        if t.starts_with("NO") && t.contains("OCC") {
            continue;
        }
        if t.starts_with('*') || t.starts_with("MOLECULAR ORBITALS") {
            break;
        }
        let w: Vec<&str> = t.split_whitespace().collect();
        if w.len() >= 3
            && w[0].parse::<usize>().is_ok()
            && let (Some(occ), Some(e_eh)) = (parse_f64(w[1]), parse_f64(w[2]))
        {
            started = true;
            occs.push(occ);
            if !spin_down {
                up_count += 1;
                if occ >= 0.5 {
                    up_homo = Some(e_eh);
                } else if up_lumo.is_none() && up_homo.is_some() {
                    up_lumo = Some(e_eh);
                }
            } else if occ >= 0.5 {
                dn_homo = Some(e_eh);
            } else if dn_lumo.is_none() && dn_homo.is_some() {
                dn_lumo = Some(e_eh);
            }
        } else if started {
            break;
        }
    }
    if up_count > 0 {
        props.n_mos = Some(up_count);
        let full_occ = if saw_spin_down { 1.0 } else { 2.0 };
        let has_fractional = occs.iter().any(|&o| {
            o < -0.02 || o > full_occ + 0.02 || (o - o.round()).abs() > 0.02
        });
        if has_fractional {
            props.non_canonical_orbitals = true;
            props.homo_eh = None;
            props.lumo_eh = None;
            props.beta_homo_eh = None;
            props.beta_lumo_eh = None;
        } else {
            props.homo_eh = up_homo;
            props.lumo_eh = up_lumo;
            props.beta_homo_eh = dn_homo;
            props.beta_lumo_eh = dn_lumo;
        }
    }
}

fn parse_orca_gradient_block<R: BufRead>(
    reader: &mut R,
    raw: &mut Vec<u8>,
) -> Option<Vec<[f64; 3]>> {
    let mut forces = Vec::new();
    let mut started = false;
    for _ in 0..100_000 {
        let Some(line) = read_lossy_line(reader, raw) else {
            break;
        };
        let t = line.trim();
        if is_dashes(t) {
            if started {
                break;
            }
            continue;
        }
        if t.is_empty() {
            if started {
                break;
            }
            continue;
        }
        // Format: "   1   O   :   -0.000123456    0.000234567   -0.000345678"
        if let Some((lhs, rhs)) = t.split_once(':') {
            let lw: Vec<&str> = lhs.split_whitespace().collect();
            let rw: Vec<&str> = rhs.split_whitespace().collect();
            if lw.len() >= 2
                && lw[0].parse::<usize>().is_ok()
                && rw.len() >= 3
                && let (Some(gx), Some(gy), Some(gz)) =
                    (parse_f64(rw[0]), parse_f64(rw[1]), parse_f64(rw[2]))
            {
                started = true;
                if lw[1].eq_ignore_ascii_case("DA") {
                    continue;
                }
                // Force F = -dE/dr (Eh/Bohr)
                forces.push([-gx, -gy, -gz]);
                continue;
            }
        }
        if started {
            break;
        }
    }
    (!forces.is_empty()).then_some(forces)
}

pub(super) fn parse_orca_properties<R: BufRead>(reader: &mut R) -> Option<MolecularProperties> {
    let mut props = MolecularProperties::default();
    let mut raw = Vec::with_capacity(256);
    let mut in_input_echo = false;
    let mut bang_keywords = String::new();
    let mut smd_active = false;
    let mut solvent_model: Option<String> = None;
    let mut solvent_name: Option<String> = None;
    let mut in_vib_freqs = false;
    let mut vib_imag_count = 0usize;
    let mut opt_cycles = 0usize;

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let trimmed = line.trim();

        if let Some(rest) = trimmed.strip_prefix("Program Version ") {
            let ver = rest.split_whitespace().next().unwrap_or("").trim();
            props.program = Some(if ver.is_empty() {
                "ORCA".into()
            } else {
                format!("ORCA {ver}")
            });
            continue;
        } else if props.program.is_none() && trimmed.contains("* O   R   C   A *") {
            props.program = Some("ORCA".into());
        }

        if trimmed == "INPUT FILE" {
            in_input_echo = true;
            continue;
        }
        if in_input_echo {
            if trimmed.contains("****END OF INPUT****") {
                in_input_echo = false;
                if !bang_keywords.is_empty() {
                    infer_orca_bang_metadata(&bang_keywords, &mut props);
                    props.route_or_keywords = Some(format!("! {}", bang_keywords.trim()));
                }
                continue;
            }
            if let Some((_, code)) = trimmed.split_once('>') {
                let ct = code.trim();
                if let Some(bang) = ct.strip_prefix('!') {
                    if !bang_keywords.is_empty() {
                        bang_keywords.push(' ');
                    }
                    bang_keywords.push_str(bang.trim());
                } else if let Some(star) = ct.strip_prefix('*') {
                    let sw: Vec<&str> = star.split_whitespace().collect();
                    if sw.len() >= 3
                        && matches!(
                            sw[0].to_ascii_lowercase().as_str(),
                            "xyz" | "xyzfile" | "int" | "gzmt" | "gzmtfile"
                        )
                    {
                        if let Ok(q) = sw[1].parse::<i32>() {
                            props.charge = Some(q);
                        }
                        if let Ok(m) = sw[2].parse::<u32>() {
                            props.multiplicity = Some(m);
                        }
                    }
                }
            }
            continue;
        }

        if trimmed.contains("utilizes the SMD solvation module") {
            smd_active = true;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Your calculation utilizes the basis:") {
            let b = rest.trim();
            if !b.is_empty() {
                props.basis = Some(b.to_string());
            }
            continue;
        }
        if trimmed.starts_with("Epsilon function type")
            && let Some(val) = after_dots_or_colon(trimmed)
        {
            solvent_model = Some(val.to_string());
            continue;
        }
        if trimmed.starts_with("Solvent:")
            && let Some(val) = after_dots_or_colon(trimmed)
        {
            solvent_name = Some(val.to_string());
            let model = if smd_active {
                "SMD"
            } else {
                solvent_model.as_deref().unwrap_or("CPCM")
            };
            props.solvation = Some(format!("{model} ({val})"));
            continue;
        }
        let _ = &solvent_name;

        if trimmed.starts_with("Total Charge") && trimmed.contains("Charge") {
            if let Some(val) = after_dots_or_colon(trimmed)
                && let Ok(q) = val.split_whitespace().next().unwrap_or("").parse::<i32>()
            {
                props.charge = Some(q);
            }
            continue;
        }
        if trimmed.starts_with("Multiplicity") && trimmed.contains("Mult") {
            if let Some(val) = after_dots_or_colon(trimmed)
                && let Ok(m) = val.split_whitespace().next().unwrap_or("").parse::<u32>()
            {
                props.multiplicity = Some(m);
            }
            continue;
        }
        if trimmed.starts_with("Number of basis functions")
            && let Some(val) = after_dots_or_colon(trimmed)
            && let Ok(nbf) = val.split_whitespace().next().unwrap_or("").parse::<usize>()
        {
            props.n_basis = Some(nbf);
            continue;
        }

        if trimmed.contains("RELAXED SURFACE SCAN") {
            props.calc_type = Some("Relaxed Surface Scan".into());
        } else if trimmed.contains("ORCA IRC CALCULATION") {
            props.calc_type = Some("IRC".into());
        }

        if trimmed == "CARTESIAN COORDINATES (ANGSTROEM)" {
            if let Some((syms, pts)) = parse_orca_coords_block(reader, &mut raw) {
                props.atom_symbols = syms;
                props.atom_coords_ang = pts;
            }
            continue;
        }

        if trimmed.starts_with("GEOMETRY OPTIMIZATION CYCLE")
            || trimmed.contains("GEOMETRY OPTIMIZATION CYCLE")
        {
            if let Some(n) = trimmed
                .split("GEOMETRY OPTIMIZATION CYCLE")
                .nth(1)
                .and_then(|s| s.split_whitespace().next())
                .and_then(|s| s.parse::<usize>().ok())
            {
                opt_cycles = opt_cycles.max(n);
                props.opt_steps = Some(opt_cycles);
            }
            continue;
        }

        // SCF & total energies
        if trimmed.starts_with("Total Energy")
            && trimmed.contains(':')
            && trimmed.contains("Eh")
            && let Some(rhs) = after_dots_or_colon(trimmed)
            && let Some(e) = rhs.split_whitespace().next().and_then(parse_f64)
        {
            props.scf_energy_eh = Some(e);
            if props.final_energy_eh.is_none() {
                props.final_energy_eh = Some(e);
                props.final_energy_label = Some("Total SCF Energy".into());
            }
            continue;
        }
        if trimmed.starts_with("Nuclear Repulsion")
            && trimmed.contains(':')
            && let Some(rhs) = after_dots_or_colon(trimmed)
            && let Some(nr) = rhs.split_whitespace().next().and_then(parse_f64)
        {
            props.nuclear_repulsion_eh = Some(nr);
            continue;
        }
        if trimmed.starts_with("N(Alpha)")
            && let Some(rhs) = after_dots_or_colon(trimmed)
            && let Some(na) = rhs.split_whitespace().next().and_then(parse_f64)
        {
            props.alpha_electrons = Some(if (na - na.round()).abs() < 1e-2 { na.round() } else { na });
            continue;
        }
        if trimmed.starts_with("N(Beta)")
            && let Some(rhs) = after_dots_or_colon(trimmed)
            && let Some(nb) = rhs.split_whitespace().next().and_then(parse_f64)
        {
            props.beta_electrons = Some(if (nb - nb.round()).abs() < 1e-2 { nb.round() } else { nb });
            continue;
        }
        if trimmed.starts_with("N(Total)")
            && let Some(rhs) = after_dots_or_colon(trimmed)
            && let Some(nt) = rhs.split_whitespace().next().and_then(parse_f64)
        {
            props.total_electrons = Some(if (nt - nt.round()).abs() < 1e-2 { nt.round() } else { nt });
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Dispersion correction")
            && let Some(d) = rest.split_whitespace().next().and_then(parse_f64)
        {
            props.dispersion_eh = Some(d);
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("FINAL SINGLE POINT ENERGY")
            && let Some(e) = rest.split_whitespace().next().and_then(parse_f64)
        {
            props.final_energy_eh = Some(e);
            props.final_energy_label = Some("Final Single Point".into());
            continue;
        }

        if trimmed == "ORBITAL ENERGIES" {
            parse_orca_orbital_energies(reader, &mut raw, &mut props);
            continue;
        }

        if matches!(
            trimmed,
            "MULLIKEN ATOMIC CHARGES" | "MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS"
        ) {
            if let Some(cs) = parse_orca_atomic_charges(reader, &mut raw, "Mulliken") {
                upsert_charge_scheme(&mut props.charge_sets, cs);
            }
            continue;
        }
        if matches!(
            trimmed,
            "LOEWDIN ATOMIC CHARGES" | "LOEWDIN ATOMIC CHARGES AND SPIN POPULATIONS"
        ) {
            if let Some(cs) = parse_orca_atomic_charges(reader, &mut raw, "Loewdin") {
                upsert_charge_scheme(&mut props.charge_sets, cs);
            }
            continue;
        }
        if trimmed.contains("* MAYER POPULATION ANALYSIS *") || trimmed == "MAYER POPULATION ANALYSIS" {
            if let Some(cs) = parse_orca_mayer_block(reader, &mut raw) {
                upsert_charge_scheme(&mut props.charge_sets, cs);
            }
            continue;
        }

        if trimmed == "CARTESIAN GRADIENT" {
            if let Some(f) = parse_orca_gradient_block(reader, &mut raw) {
                props.forces_eh_bohr = f;
            }
            continue;
        }

        // Dipole, Rotational spectrum & Polarizability
        if trimmed.starts_with("Total Dipole Moment")
            && let Some(rhs) = after_dots_or_colon(trimmed)
        {
            let vals: Vec<f64> = rhs.split_whitespace().filter_map(parse_f64).collect();
            if vals.len() >= 3 {
                props.dipole_debye = Some([
                    vals[0] * AU_DIPOLE_TO_DEBYE,
                    vals[1] * AU_DIPOLE_TO_DEBYE,
                    vals[2] * AU_DIPOLE_TO_DEBYE,
                ]);
            }
            continue;
        }
        if trimmed.starts_with("Magnitude (Debye)")
            && let Some(rhs) = after_dots_or_colon(trimmed)
            && let Some(dt) = rhs.split_whitespace().next().and_then(parse_f64)
        {
            props.dipole_total_debye = Some(dt);
            continue;
        }
        if trimmed.starts_with("Rotational constants in MHz")
            && let Some(rhs) = after_dots_or_colon(trimmed)
        {
            let vals: Vec<f64> = rhs.split_whitespace().filter_map(parse_f64).collect();
            if vals.len() == 3 {
                props.rot_constants_ghz =
                    Some([vals[0] / 1000.0, vals[1] / 1000.0, vals[2] / 1000.0]);
            }
            continue;
        }
        if trimmed.starts_with("Isotropic polarizability")
            && let Some(rhs) = after_dots_or_colon(trimmed)
            && let Some(pol) = rhs.split_whitespace().next().and_then(parse_f64)
        {
            props.iso_polarizability_au = Some(pol);
            continue;
        }

        // Vibrations imaginary count & Thermochemistry
        if trimmed == "VIBRATIONAL FREQUENCIES" {
            in_vib_freqs = true;
            vib_imag_count = 0;
            continue;
        }
        if in_vib_freqs {
            if trimmed == "NORMAL MODES" || trimmed.starts_with("THERMOCHEMISTRY AT") {
                in_vib_freqs = false;
                props.thermo.imag_modes = Some(vib_imag_count);
            } else if let Some((idx_s, rhs)) = trimmed.split_once(':')
                && idx_s.trim().parse::<usize>().is_ok()
            {
                let mut toks = rhs.split_whitespace();
                if let (Some(val_tok), Some(unit_tok)) = (toks.next(), toks.next())
                    && unit_tok.eq_ignore_ascii_case("cm**-1")
                    && let Some(f) = parse_f64(val_tok)
                {
                    if f < -0.05 {
                        vib_imag_count += 1;
                    }
                    props.thermo.imag_modes = Some(vib_imag_count);
                }
            }
        }

        if trimmed.starts_with("Temperature") && trimmed.contains("...") && trimmed.ends_with('K') {
            if let Some(rhs) = after_dots_or_colon(trimmed) {
                props.thermo.temperature_k = rhs.split_whitespace().next().and_then(parse_f64);
            }
            continue;
        }
        if trimmed.starts_with("Pressure") && trimmed.contains("...") && trimmed.contains("atm") {
            if let Some(rhs) = after_dots_or_colon(trimmed) {
                props.thermo.pressure_atm = rhs.split_whitespace().next().and_then(parse_f64);
            }
            continue;
        }
        if trimmed.starts_with("Total Mass") && trimmed.contains("AMU") {
            if let Some(rhs) = after_dots_or_colon(trimmed) {
                props.mass_amu = rhs.split_whitespace().next().and_then(parse_f64);
            }
            continue;
        }
        if trimmed.starts_with("Zero point energy") && trimmed.contains("Eh") {
            if let Some(rhs) = after_dots_or_colon(trimmed) {
                props.thermo.zpe_eh = rhs.split_whitespace().next().and_then(parse_f64);
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Total thermal energy") {
            let rhs = rest.trim_start_matches(|c: char| c == '.' || c.is_ascii_whitespace());
            if let Some(u) = rhs.split_whitespace().next().and_then(parse_f64) {
                props.thermo.thermal_energy_eh = Some(u);
            }
            continue;
        }
        if trimmed.starts_with("Total Enthalpy") && trimmed.contains("Eh") {
            if let Some(rhs) = after_dots_or_colon(trimmed) {
                props.thermo.enthalpy_eh = rhs.split_whitespace().next().and_then(parse_f64);
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Point Group:") {
            let pg = rest.split(',').next().unwrap_or("").trim();
            if !pg.is_empty() {
                props.point_group = Some(pg.to_string());
            }
            continue;
        }
        if trimmed.starts_with("Final entropy term") && trimmed.contains("Eh") {
            if let Some(rhs) = after_dots_or_colon(trimmed) {
                props.thermo.entropy_ts_eh = rhs.split_whitespace().next().and_then(parse_f64);
            }
            continue;
        }
        if trimmed.starts_with("Final Gibbs free energy") && trimmed.contains("Eh") {
            if let Some(rhs) = after_dots_or_colon(trimmed) {
                props.thermo.gibbs_eh = rhs.split_whitespace().next().and_then(parse_f64);
            }
            continue;
        }

        // Geometry convergence
        if trimmed.contains("Geometry convergence") {
            props.opt_items.clear();
            for _ in 0..10 {
                let Some(cl) = read_lossy_line(reader, &mut raw) else {
                    break;
                };
                let ct = cl.trim();
                if ct.starts_with("Max(") || ct.is_empty() {
                    if !props.opt_items.is_empty() {
                        break;
                    }
                    continue;
                }
                if is_dashes(ct) || ct.starts_with("Item") {
                    continue;
                }
                let cw: Vec<&str> = ct.split_whitespace().collect();
                if cw.len() >= 5
                    && matches!(cw[0], "Energy" | "RMS" | "MAX")
                    && let (Some(val), Some(tol)) = (parse_f64(cw[2]), parse_f64(cw[3]))
                {
                    let conv = match cw[4] {
                        "YES" => Some(true),
                        "NO" => Some(false),
                        _ => None,
                    };
                    props.opt_items.push(OptConvergenceItem {
                        name: format!("{} {}", cw[0], cw[1]),
                        value: val,
                        threshold: Some(tol),
                        converged: conv,
                    });
                }
            }
            continue;
        }
        if trimmed.contains("THE OPTIMIZATION HAS CONVERGED") {
            props.opt_converged = Some(true);
            continue;
        }
        if trimmed.contains("****ORCA TERMINATED NORMALLY****") {
            props.status = Some("Normal termination".into());
        } else if trimmed.contains("ORCA finished by error termination") {
            props.status = Some("Error termination".into());
        }
    }

    if let (Some(e), Some(zpe)) = (props.final_energy_eh, props.thermo.zpe_eh)
        && props.thermo.sum_zpe_eh.is_none()
    {
        props.thermo.sum_zpe_eh = Some(e + zpe);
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
