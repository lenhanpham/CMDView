//! Streaming parser for GRO coordinate files (single-frame reader + shared symbol/coordinate helpers).

use super::Structure;
use crate::chem::{elements, symbol, Atom};
use crate::io::cell::parse_gro_box;
use crate::io::text::read_lossy_line;
use std::io::BufRead;
#[cfg(test)]
use std::io::Cursor;

fn valid_element_1(a: u8) -> Option<&'static str> {
    let up = a.to_ascii_uppercase();
    if up == b'D' {
        return Some("H");
    }
    let buf = [up];
    let s = std::str::from_utf8(&buf).ok()?;
    elements::TABLE.iter().find(|e| e.0 == s).map(|e| e.0)
}

fn valid_element_2(a: u8, b: u8) -> Option<&'static str> {
    let buf = [a.to_ascii_uppercase(), b.to_ascii_lowercase()];
    let s = std::str::from_utf8(&buf).ok()?;
    elements::TABLE.iter().find(|e| e.0 == s).map(|e| e.0)
}

fn is_solvent_residue(res: &str) -> bool {
    matches!(
        res,
        "SOL" | "WAT" | "HOH" | "DOD" | "TIP3" | "TIP4" | "TIP5" | "TIP3P" | "TIP4P" | "SPC"
            | "SPCE" | "OPC" | "T3P" | "T4P" | "T5P"
    )
}

fn is_biomol_residue(res: &str) -> bool {
    is_solvent_residue(res)
        || matches!(
            res,
            // Standard and common modified amino acids / terminal caps
            "ALA" | "ARG" | "ASN" | "ASP" | "CYS" | "CYX" | "CYM" | "CYH" | "GLN" | "GLU"
                | "GLH" | "ASH" | "GLY" | "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP"
                | "ILE" | "LEU" | "LYS" | "LYP" | "LYN" | "MET" | "PHE" | "PRO" | "SER" | "THR"
                | "TRP" | "TYR" | "VAL" | "ACE" | "NME" | "NMA" | "NH2" | "PYR" | "SEC" | "PYL"
                | "MSE" | "ORN" | "NLE" | "HYP" | "SEP" | "TPO" | "PTR"
                // Nucleic acids
                | "DA" | "DT" | "DG" | "DC" | "DU" | "DA3" | "DA5" | "DT3" | "DT5" | "DG3"
                | "DG5" | "DC3" | "DC5" | "A" | "U" | "G" | "C" | "ADE" | "THY" | "GUA" | "CYT"
                | "URA" | "RA" | "RU" | "RG" | "RC" | "A3" | "A5" | "U3" | "U5" | "G3" | "G5"
                | "C3" | "C5"
                // Common membrane lipids
                | "POPC" | "POPE" | "DPPC" | "DOPC" | "DMPC" | "DLPC" | "DSPC" | "POPS" | "POPG"
                | "CHOL" | "CHL1" | "SM" | "PSM" | "SSM" | "CARD"
        )
}

/// Infers an element symbol from GRO `(resname, atomname)` columns.
pub(crate) fn parse_gro_symbol(resname: &str, atomname: &str) -> String {
    let res_up = resname.trim().to_ascii_uppercase();
    let trimmed = atomname.trim();
    let stripped = trimmed.trim_start_matches(|c: char| c.is_ascii_digit());
    let alpha_raw: String = stripped.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
    let alpha_up = alpha_raw.to_ascii_uppercase();
    if alpha_up.is_empty() {
        return "X".to_string();
    }

    // Tier 1: Common ion residue aliases and exact monoatomic element residues
    match res_up.as_str() {
        "SOD" | "NA+" | "NAP" if matches!(alpha_up.as_str(), "NA" | "SOD") => return "Na".into(),
        "CLA" | "CL-" | "CLM" if matches!(alpha_up.as_str(), "CL" | "CLA") => return "Cl".into(),
        "POT" | "K+" if matches!(alpha_up.as_str(), "K" | "POT") => return "K".into(),
        "CAL" | "CA2+" | "CA2" | "C2+" if matches!(alpha_up.as_str(), "CA" | "CAL") => {
            return "Ca".into()
        }
        "MAG" | "MG2+" | "MG2" if matches!(alpha_up.as_str(), "MG" | "MAG") => return "Mg".into(),
        "ZIN" | "ZN2+" | "ZN2" if matches!(alpha_up.as_str(), "ZN" | "ZIN") => return "Zn".into(),
        "FE2+" | "FE3+" | "FE2" | "FE3" if alpha_up == "FE" => return "Fe".into(),
        "CU+" | "CU2+" | "CU1" | "CU2" if alpha_up == "CU" => return "Cu".into(),
        "MN2+" | "MN2" if alpha_up == "MN" => return "Mn".into(),
        "LI+" | "LIT" if matches!(alpha_up.as_str(), "LI" | "LIT") => return "Li".into(),
        "CS+" | "CES" if matches!(alpha_up.as_str(), "CS" | "CES") => return "Cs".into(),
        "RB+" | "RUB" if matches!(alpha_up.as_str(), "RB" | "RUB") => return "Rb".into(),
        "BA2+" | "BAR" if matches!(alpha_up.as_str(), "BA" | "BAR") => return "Ba".into(),
        "CD2+" | "CAD" if matches!(alpha_up.as_str(), "CD" | "CAD") => return "Cd".into(),
        "HG2+" if alpha_up == "HG" => return "Hg".into(),
        "BR-" if alpha_up == "BR" => return "Br".into(),
        "I-" if alpha_up == "I" => return "I".into(),
        "F-" if alpha_up == "F" => return "F".into(),
        _ => {}
    }

    let res_alpha: String = res_up
        .chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();
    if (res_alpha.len() == 1 || res_alpha.len() == 2) && res_alpha == alpha_up {
        let rb = res_alpha.as_bytes();
        if rb.len() == 2 {
            if let Some(el) = valid_element_2(rb[0], rb[1]) {
                return el.to_string();
            }
        } else if let Some(el) = valid_element_1(rb[0]) {
            return el.to_string();
        }
    }

    // Tier 2: Virtual sites and dummy atoms (keep atom count intact for trajectories)
    if matches!(alpha_up.as_str(), "MW" | "LP" | "EP" | "VS" | "DUM" | "DU")
        || (alpha_up == "M" && is_solvent_residue(&res_up))
    {
        return "X".to_string();
    }

    // Tier 3: Explicit mixed-case 2-letter element symbol (e.g., "Cl1", "Ca", "Fe2", "PbQD", "Au")
    let raw_bytes = alpha_raw.as_bytes();
    if raw_bytes.len() >= 2
        && raw_bytes[0].is_ascii_uppercase()
        && raw_bytes[1].is_ascii_lowercase()
    {
        if let Some(el) = valid_element_2(raw_bytes[0], raw_bytes[1]) {
            return el.to_string();
        }
    }

    // Tier 4: All-caps atom name resolution
    let up_bytes = alpha_up.as_bytes();
    if is_biomol_residue(&res_up) {
        if matches!(res_up.as_str(), "MSE" | "SEC") && alpha_up == "SE" {
            return "Se".to_string();
        }
        if let Some(el) = valid_element_1(up_bytes[0]) {
            return el.to_string();
        }
    }

    // Non-biomolecular residues: if leading letter is not a 1-letter element, check 2-letter match
    if up_bytes.len() >= 2 && valid_element_1(up_bytes[0]).is_none() {
        if let Some(el) = valid_element_2(up_bytes[0], up_bytes[1]) {
            return el.to_string();
        }
    }

    // Exact 2-letter alphabetic prefix for unambiguous all-caps 2-letter elements
    if up_bytes.len() == 2 {
        let allow_two = matches!(
            alpha_up.as_str(),
            "CL" | "BR" | "FE" | "SI" | "SE" | "BE" | "BI" | "BA" | "CU" | "CR" | "CO" | "NI"
                | "PT" | "SN" | "SR" | "IR" | "IN" | "KR" | "CS" | "FR"
        ) || (alpha_up == "NA"
            && !matches!(
                res_up.as_str(),
                "HEM" | "HEC" | "HEA" | "HEB" | "HEME" | "CHL" | "CLA" | "BCL" | "BPH"
            ));
        if allow_two {
            if let Some(el) = valid_element_2(up_bytes[0], up_bytes[1]) {
                return el.to_string();
            }
        }
    }

    if let Some(el) = valid_element_1(up_bytes[0]) {
        return el.to_string();
    }
    symbol(&alpha_up)
}

/// Parses `(x, y, z)` in nm from a GRO atom line and converts to Å (`× 10.0`).
/// Supports standard width-8 fields, arbitrary decimal precision (`-ndec`), packed negative numbers,
/// and shifted/whitespace-delimited fallbacks for >99,999 atom serials.
pub(crate) fn parse_gro_coords(line: &str) -> Option<[f32; 3]> {
    let line = line.trim_end_matches(['\r', '\n']);

    // Primary: fixed-width columns starting at byte 20 with auto-detected field width
    if line.len() >= 20 && line.is_char_boundary(20) {
        let coords = &line[20..];
        let w = detect_coord_width(coords);
        if coords.len() >= 3 * w
            && coords.is_char_boundary(w)
            && coords.is_char_boundary(2 * w)
            && coords.is_char_boundary(3 * w)
        {
            if let (Ok(x), Ok(y), Ok(z)) = (
                coords[0..w].trim().parse::<f32>(),
                coords[w..2 * w].trim().parse::<f32>(),
                coords[2 * w..3 * w].trim().parse::<f32>(),
            ) {
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    return Some([x * 10.0, y * 10.0, z * 10.0]);
                }
            }
        }
    }

    // Fallback 1: token-based after column 15 (skipping atom serial, handles >5-digit serial overflow)
    if line.len() > 15 && line.is_char_boundary(15) {
        let mut it = line[15..].split_whitespace();
        if it.next().and_then(|s| s.parse::<i64>().ok()).is_some() {
            if let (Some(xs), Some(ys), Some(zs)) = (it.next(), it.next(), it.next()) {
                if let (Ok(x), Ok(y), Ok(z)) = (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
                {
                    if x.is_finite() && y.is_finite() && z.is_finite() {
                        return Some([x * 10.0, y * 10.0, z * 10.0]);
                    }
                }
            }
        }
    }

    // Fallback 2: whitespace/tab-separated line
    let toks: Vec<&str> = line.split_whitespace().collect();
    if toks.len() >= 6 && toks[2].parse::<i64>().is_ok() {
        if let (Ok(x), Ok(y), Ok(z)) = (
            toks[3].parse::<f32>(),
            toks[4].parse::<f32>(),
            toks[5].parse::<f32>(),
        ) {
            if x.is_finite() && y.is_finite() && z.is_finite() {
                return Some([x * 10.0, y * 10.0, z * 10.0]);
            }
        }
    }
    if toks.len() >= 7 && toks[3].parse::<i64>().is_ok() {
        if let (Ok(x), Ok(y), Ok(z)) = (
            toks[4].parse::<f32>(),
            toks[5].parse::<f32>(),
            toks[6].parse::<f32>(),
        ) {
            if x.is_finite() && y.is_finite() && z.is_finite() {
                return Some([x * 10.0, y * 10.0, z * 10.0]);
            }
        }
    }

    None
}

pub(crate) fn detect_coord_width(coords: &str) -> usize {
    if let Some(d1) = coords.find('.') {
        if let Some(rel) = coords[d1 + 1..].find('.') {
            let w = rel + 1;
            if (5..=20).contains(&w) {
                return w;
            }
        }
    }
    8
}

/// Extracts `(resname, atomname)` from a GRO atom line (fixed columns 5..10 and 10..15, with fallback).
pub(crate) fn parse_gro_atom_names(line: &str) -> Option<(String, String)> {
    let line = line.trim_end_matches(['\r', '\n']);
    if line.len() >= 15 && line.is_char_boundary(5) && line.is_char_boundary(10) && line.is_char_boundary(15) {
        let res = line[5..10].trim();
        let atom = line[10..15].trim();
        if !atom.is_empty() {
            return Some((res.to_string(), atom.to_string()));
        }
    }
    let toks: Vec<&str> = line.split_whitespace().collect();
    if toks.len() >= 6 && toks[2].parse::<i64>().is_ok() {
        let res = toks[0].trim_start_matches(|c: char| c.is_ascii_digit());
        return Some((res.to_string(), toks[1].to_string()));
    }
    if toks.len() >= 7 && toks[3].parse::<i64>().is_ok() {
        return Some((toks[1].to_string(), toks[2].to_string()));
    }
    None
}

pub(crate) fn parse_gro_atom_line(line: &str) -> Option<Atom> {
    let (res, name) = parse_gro_atom_names(line)?;
    let p = parse_gro_coords(line)?;
    Some(Atom { s: parse_gro_symbol(&res, &name), p })
}

/// Streams only the first frame of a GRO file; bonds are perceived from geometry.
pub(crate) fn gro_first_frame<R: BufRead>(reader: &mut R) -> Option<Structure> {
    let mut raw = Vec::with_capacity(128);
    // Line 1: title (may be empty)
    let _title = read_lossy_line(reader, &mut raw)?;
    // Line 2: atom count
    let count_line = read_lossy_line(reader, &mut raw)?;
    let n: usize = count_line.trim().parse().ok()?;
    if n == 0 {
        return None;
    }
    let mut atoms = Vec::with_capacity(n.min(65_536));
    for _ in 0..n {
        let l = read_lossy_line(reader, &mut raw)?;
        atoms.push(parse_gro_atom_line(&l)?);
    }
    // Line N+3: optional box vectors (3 or 9 floats in nm)
    let cell = read_lossy_line(reader, &mut raw).and_then(|box_line| parse_gro_box(&box_line));
    Some(Structure { atoms, bonds: vec![], cell })
}

#[cfg(test)]
pub(crate) fn gro(text: &str) -> Option<Structure> {
    let mut cur = Cursor::new(text.as_bytes());
    gro_first_frame(&mut cur)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::formats;
    use std::path::Path;

    #[test]
    fn gro_real_fixtures_parse_elements_coords_and_cells() {
        // 1. AlphaHelixR.gro: 212 atoms, orthorhombic box, standard peptide atom labels
        let s1 = formats::open(Path::new("tests/gromacs/AlphaHelixR.gro")).unwrap();
        assert_eq!(s1.atoms.len(), 212);
        assert_eq!(s1.atoms[0].s, "N");
        assert_eq!(s1.atoms[1].s, "H");
        assert_eq!(s1.atoms[4].s, "C"); // CA -> C (not Ca)
        assert!((s1.atoms[4].p[2] - 1.50).abs() < 1e-4, "0.150 nm must convert to 1.50 A");
        assert_eq!(s1.atoms[16].s, "H"); // HG11 -> H (not Hg)
        assert_eq!(s1.atoms[38].s, "C"); // CD -> C (not Cd)
        assert_eq!(s1.atoms[51].s, "N"); // ND1 -> N (not Nd)
        assert_eq!(s1.atoms[53].s, "C"); // CE1 -> C (not Ce)
        assert_eq!(s1.atoms[55].s, "N"); // NE2 -> N (not Ne)
        assert_eq!(s1.atoms[210].s, "O"); // OT1 -> O
        let cell1 = s1.cell.expect("AlphaHelixR.gro must provide orthorhombic cell");
        assert!((cell1[0] - 16.1752).abs() < 1e-3);
        assert!((cell1[1] - 19.2909).abs() < 1e-3);
        assert!((cell1[2] - 18.4077).abs() < 1e-3);
        assert!((cell1[3] - 90.0).abs() < 1e-3);

        // 2. api137COO-BN.gro: 724 atoms, CRLF, BBN/NBN nanomaterial + ORN/GUA + 9-float box
        let s2 = formats::open(Path::new("tests/gromacs/api137COO-BN.gro")).unwrap();
        assert_eq!(s2.atoms.len(), 724);
        assert_eq!(s2.atoms[0].s, "B"); // BBN -> B
        // Verify NBN resolves to N (not Nb), and no false metals appear in the peptide/BN system
        assert!(s2.atoms.iter().any(|a| a.s == "B"));
        assert!(s2.atoms.iter().any(|a| a.s == "N"));
        assert!(
            s2.atoms.iter().all(|a| matches!(a.s.as_str(), "B" | "C" | "H" | "N" | "O")),
            "unexpected elements in api137COO-BN.gro: {:?}",
            s2.atoms.iter().map(|a| a.s.as_str()).filter(|s| !matches!(*s, "B" | "C" | "H" | "N" | "O")).collect::<Vec<_>>()
        );
        let cell2 = s2.cell.expect("api137COO-BN.gro must provide 9-float cubic cell");
        assert!((cell2[0] - 70.0).abs() < 1e-3);
        assert!((cell2[1] - 70.0).abs() < 1e-3);
        assert!((cell2[2] - 70.0).abs() < 1e-3);
        assert!((cell2[3] - 90.0).abs() < 1e-3);
    }

    #[test]
    fn gro_edge_cases_precision_packed_velocities_serial_overflow_and_triclinic() {
        // High precision (-ndec 5, width 10), tightly packed negative coords, velocities, triclinic box
        let high_prec = "\
High precision test
3
    1MOL    Cl1    1  -10.12345 -20.54321  30.00000  0.1234 -0.5678  0.9012
    1MOL   -000    2-100.12345-200.54321-300.00000
    1MOL     Fe100000 1.25000 2.50000 3.75000
   2.00000   1.73205   3.00000   0.00000   0.00000   1.00000   0.00000   0.00000   0.00000
";
        let s = gro(high_prec).unwrap();
        assert_eq!(s.atoms.len(), 3);
        assert_eq!(s.atoms[0].s, "Cl");
        assert!((s.atoms[0].p[0] - (-101.2345)).abs() < 1e-2);
        assert!((s.atoms[0].p[1] - (-205.4321)).abs() < 1e-2);
        assert!((s.atoms[0].p[2] - 300.0).abs() < 1e-2);
        // Packed negative coordinates with zero whitespace between fields
        assert!((s.atoms[1].p[0] - (-1001.2345)).abs() < 1e-1);
        assert!((s.atoms[1].p[1] - (-2005.4321)).abs() < 1e-1);
        assert!((s.atoms[1].p[2] - (-3000.0)).abs() < 1e-1);
        // Atom serial > 99,999 overflowing column 20
        assert_eq!(s.atoms[2].s, "Fe");
        assert!((s.atoms[2].p[0] - 12.5).abs() < 1e-3);
        assert!((s.atoms[2].p[1] - 25.0).abs() < 1e-3);
        assert!((s.atoms[2].p[2] - 37.5).abs() < 1e-3);
        // Triclinic box: va=(20,0,0), vb=(10,17.3205,0), vc=(0,0,30) -> gamma = 60 deg
        let cell = s.cell.expect("triclinic 9-float box should parse");
        assert!((cell[0] - 20.0).abs() < 1e-3);
        assert!((cell[1] - 20.0).abs() < 1e-2);
        assert!((cell[2] - 30.0).abs() < 1e-3);
        assert!((cell[5] - 60.0).abs() < 1e-2);

        // Zero box and missing EOF box line both yield cell == None
        let zero_box = "Zero box\n1\n    1SOL     OW    1   0.100   0.200   0.300\n   0.00000   0.00000   0.00000\n";
        let sz = gro(zero_box).unwrap();
        assert!(sz.cell.is_none());
        assert_eq!(sz.atoms[0].s, "O");

        let no_box = "No box\n1\n    1SOL     OW    1   0.100   0.200   0.300\n";
        let sn = gro(no_box).unwrap();
        assert!(sn.cell.is_none());
    }

    #[test]
    fn gro_element_inference_matrix() {
        let cases = [
            // Biomolecules & solvents
            ("GLY", "CA", "C"),
            ("LEU", "CD1", "C"),
            ("HIS", "CE1", "C"),
            ("HIS", "ND1", "N"),
            ("HIS", "NE2", "N"),
            ("ILE", "HG11", "H"),
            ("HIS", "HE2", "H"),
            ("VAL", "1HG1", "H"),
            ("SOL", "OW", "O"),
            ("SOL", "HW1", "H"),
            ("TIP4", "MW", "X"),
            ("TIP5", "LP1", "X"),
            ("MSE", "SE", "Se"),
            // Monoatomic ions & aliases
            ("NA", "NA", "Na"),
            ("SOD", "SOD", "Na"),
            ("CL", "CL", "Cl"),
            ("CLA", "CLA", "Cl"),
            ("POT", "K", "K"),
            ("CAL", "CA", "Ca"),
            ("CA", "CA", "Ca"),
            ("MG", "MG", "Mg"),
            ("ZN", "ZN", "Zn"),
            ("CD", "CD", "Cd"),
            ("HG", "HG", "Hg"),
            ("HE", "HE", "He"),
            // Ligands, cofactors, nanomaterials, mixed case
            ("LIG", "CL1", "Cl"),
            ("LIG", "BR2", "Br"),
            ("LIG", "SI1", "Si"),
            ("HEM", "FE", "Fe"),
            ("HEM", "NA", "N"),
            ("BNP", "BBN", "B"),
            ("BNP", "NBN", "N"),
            ("MOL", "Ca", "Ca"),
            ("MOL", "Au1", "Au"),
            ("MOL", "D1", "H"),
            ("ORN", "CA", "C"),
            ("ORN", "NE", "N"),
            ("ORN", "HE1", "H"),
        ];
        for (res, atom, expected) in cases {
            assert_eq!(
                parse_gro_symbol(res, atom),
                expected,
                "failed for res={res:?}, atom={atom:?}"
            );
        }
    }
}
