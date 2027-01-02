//! Parser for Molden wavefunction files (`.molden`, `.molf`, `.mold`) with automatic
//! basis normalization & sign-convention calibration via analytic `C^T S C ≈ I`.

use crate::chem::basis::{
    max_orthonormality_error, Orbital, Shell, ShellConvention, Spin, Wavefunction,
};
use crate::chem::elements;
use crate::chem::grid::{ANG_TO_BOHR, BOHR_TO_ANG};
use crate::chem::Atom;
use crate::io::formats::Structure;
use crate::io::volumetric::FieldSource;
use std::path::Path;

pub(crate) fn header_has_unit_token(header_line: &str, targets: &[&str]) -> bool {
    header_line
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '(' | ')' | ',' | '[' | ']'))
        .filter(|tok| !tok.is_empty())
        .skip(1)
        .any(|tok| targets.iter().any(|t| tok.eq_ignore_ascii_case(t)))
}

pub(crate) fn parse_molden_atom_token(tok: &str) -> Option<String> {
    if let Ok(z) = tok.parse::<i32>() {
        if z >= 1 && (z as usize) <= elements::TABLE.len() {
            return Some(elements::TABLE[(z - 1) as usize].0.to_string());
        }
        return None;
    }
    let sym = crate::chem::symbol(tok);
    (!sym.is_empty()
        && sym.as_bytes()[0].is_ascii_alphabetic()
        && !matches!(sym.to_ascii_lowercase().as_str(), "bq" | "x" | "xx" | "da"))
    .then_some(sym)
}

pub(crate) fn is_molden_dummy_token(tok: &str) -> bool {
    if let Ok(z) = tok.parse::<i32>() {
        return z <= 0;
    }
    let sym = crate::chem::symbol(tok);
    !sym.is_empty() && matches!(sym.to_ascii_lowercase().as_str(), "bq" | "x" | "xx" | "da")
}

pub(crate) fn element_from_molden_token(tok: &str) -> Option<(&'static str, i32)> {
    if let Ok(z) = tok.parse::<i32>() {
        if z >= 1 && (z as usize) <= elements::TABLE.len() {
            return Some((elements::TABLE[(z - 1) as usize].0, z));
        }
        return None;
    }
    if is_molden_dummy_token(tok) {
        return None;
    }
    let sym = crate::chem::symbol(tok);
    elements::TABLE
        .iter()
        .enumerate()
        .find(|(_, e)| e.0 == sym)
        .map(|(i, e)| (e.0, (i + 1) as i32))
}

/// Resolve an `[Atoms]` row's `<label>` (column 1) and `<number_or_zeff>` (column 3) into
/// `(symbol, true_atomic_number, effective_nuclear_charge)`.
pub(crate) fn resolve_molden_atom_identity(
    label_tok: &str,
    col3_tok: &str,
) -> (Option<String>, i32, f64) {
    let raw_q = parse_f64_molden(col3_tok);
    let eff_q = raw_q.unwrap_or(0.0).max(0.0);
    let lbl_elem = element_from_molden_token(label_tok);
    if raw_q.is_some_and(|q| q <= 0.0) {
        return match lbl_elem {
            Some((s, z)) => (Some(s.to_string()), z, 0.0),
            None => (Some(crate::chem::symbol(label_tok)), 0, 0.0),
        };
    }

    let col3_elem = raw_q.and_then(|q| {
        let zr = q.round();
        ((q - zr).abs() < 1e-6 && (1.0..=(elements::TABLE.len() as f64)).contains(&zr)).then(|| {
            let zi = zr as i32;
            (elements::TABLE[(zi - 1) as usize].0, zi)
        })
    });

    if let Some((el_sym, z_el)) = lbl_elem {
        let alpha_prefix: String = label_tok
            .chars()
            .take_while(|c| c.is_ascii_alphabetic())
            .collect();
        if alpha_prefix.len() >= 2
            && alpha_prefix.chars().all(|c| c.is_ascii_uppercase())
            && let Some((c3_sym, c3_z)) = col3_elem
            && c3_z < z_el
            && element_from_molden_token(&alpha_prefix[..1]).is_some_and(|(_, z1)| z1 == c3_z)
            && !matches!(
                z_el - c3_z,
                2 | 10 | 18 | 28 | 36 | 46 | 54 | 60 | 68 | 78 | 86 | 92
            )
        {
            return (Some(c3_sym.to_string()), c3_z, eff_q);
        }
        if raw_q.is_none_or(|q| q <= z_el as f64 + 1e-6) {
            return (
                Some(el_sym.to_string()),
                z_el,
                raw_q.unwrap_or(z_el as f64).max(0.0),
            );
        }
        if let Some((c3_sym, c3_z)) = col3_elem {
            return (Some(c3_sym.to_string()), c3_z, eff_q);
        }
        return (Some(el_sym.to_string()), z_el, eff_q);
    }

    if let Some((c3_sym, c3_z)) = col3_elem {
        (Some(c3_sym.to_string()), c3_z, eff_q)
    } else {
        (parse_molden_atom_token(label_tok), 0, eff_q)
    }
}

pub(crate) fn parse_molden_nval_line(line: &str) -> Option<(i32, f64)> {
    let mut toks = line
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '=' | ':'))
        .filter(|s| !s.is_empty());
    let elem_tok = toks.next()?;
    let val_tok = toks.next()?;
    let (_, z) = element_from_molden_token(elem_tok)?;
    let eff_q = parse_f64_molden(val_tok)?.max(0.0);
    Some((z, eff_q))
}

pub(crate) fn parse_molden_pseudo_line(line: &str) -> Option<(usize, f64)> {
    let w: Vec<&str> = line.split_whitespace().collect();
    if w.len() >= 3 {
        Some((w[1].parse::<usize>().ok()?, parse_f64_molden(w[2])?.max(0.0)))
    } else if w.len() == 2 {
        Some((w[0].parse::<usize>().ok()?, parse_f64_molden(w[1])?.max(0.0)))
    } else {
        None
    }
}

pub(crate) fn apply_molden_ecp_overrides(
    atom_elem_z: &[i32],
    nval_entries: &[(i32, f64)],
    pseudo_entries: &[(usize, f64)],
    nuclear_charges: &mut [f64],
) {
    for &(target_z, eff_q) in nval_entries {
        for (&z, q) in atom_elem_z.iter().zip(nuclear_charges.iter_mut()) {
            if z == target_z && *q > 0.0 {
                *q = eff_q;
            }
        }
    }
    for &(idx1, eff_q) in pseudo_entries {
        if idx1 >= 1 && idx1 <= nuclear_charges.len() {
            nuclear_charges[idx1 - 1] = eff_q;
        }
    }
}

pub(crate) fn parse_molden_fallback_atoms(text: &str) -> Option<Vec<Atom>> {
    parse_molden_fallback_atoms_with_indices(text).map(|(atoms, _, _)| atoms)
}

pub(crate) fn parse_molden_fallback_atoms_with_indices(
    text: &str,
) -> Option<(Vec<Atom>, Vec<usize>, usize)> {
    #[derive(Clone, Copy, PartialEq)]
    enum FallbackSec {
        None,
        Atoms(f64),
        Geometries(f64),
        FrCoord(f64),
    }

    let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();
    let mut atoms_sec: Vec<Atom> = Vec::new();
    let mut atoms_keep: Vec<usize> = Vec::new();
    let mut atoms_raw_rows = 0usize;
    let mut last_geo_frame: Option<(Vec<Atom>, Vec<usize>, usize)> = None;
    let mut fr_atoms: Vec<Atom> = Vec::new();
    let mut fr_keep: Vec<usize> = Vec::new();
    let mut fr_raw_rows = 0usize;
    let mut sec = FallbackSec::None;
    let mut li = 0usize;

    while li < lines.len() {
        let trimmed = lines[li].trim();
        li += 1;
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('[') {
            let lower = trimmed.to_ascii_lowercase();
            if lower.starts_with("[atoms]") {
                let scale = if header_has_unit_token(trimmed, &["au", "bohr"]) {
                    BOHR_TO_ANG
                } else {
                    1.0
                };
                atoms_sec.clear();
                atoms_keep.clear();
                atoms_raw_rows = 0;
                sec = FallbackSec::Atoms(scale);
            } else if lower.starts_with("[geometries]") {
                let scale = if header_has_unit_token(trimmed, &["au", "bohr"]) {
                    BOHR_TO_ANG
                } else {
                    1.0
                };
                sec = FallbackSec::Geometries(scale);
            } else if lower.starts_with("[fr-coord]") {
                let scale = if header_has_unit_token(
                    trimmed,
                    &["angs", "angstrom", "angstroms", "xyz"],
                ) {
                    1.0
                } else {
                    BOHR_TO_ANG
                };
                fr_atoms.clear();
                fr_keep.clear();
                fr_raw_rows = 0;
                sec = FallbackSec::FrCoord(scale);
            } else {
                sec = FallbackSec::None;
            }
            continue;
        }

        match sec {
            FallbackSec::Atoms(scale) => {
                let w: Vec<&str> = trimmed.split_whitespace().collect();
                if w.len() >= 6 {
                    if let (Some(x), Some(y), Some(zc)) = (
                        parse_f64_molden(w[3]),
                        parse_f64_molden(w[4]),
                        parse_f64_molden(w[5]),
                    ) {
                        let p = [(x * scale) as f32, (y * scale) as f32, (zc * scale) as f32];
                        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                            return None;
                        }
                        let raw_idx = atoms_raw_rows;
                        atoms_raw_rows += 1;
                        if parse_f64_molden(w[2]).is_some_and(|q| q <= 0.0) {
                            continue;
                        }
                        let (sym_opt, _, _) = resolve_molden_atom_identity(w[0], w[2]);
                        if let Some(s) = sym_opt.filter(|s| !is_molden_dummy_token(s)) {
                            atoms_sec.push(Atom { s, p });
                            atoms_keep.push(raw_idx);
                        }
                    }
                } else if w.len() >= 4
                    && let (Some(x), Some(y), Some(zc)) = (
                        parse_f64_molden(w[1]),
                        parse_f64_molden(w[2]),
                        parse_f64_molden(w[3]),
                    )
                {
                    let p = [(x * scale) as f32, (y * scale) as f32, (zc * scale) as f32];
                    if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                        return None;
                    }
                    let raw_idx = atoms_raw_rows;
                    atoms_raw_rows += 1;
                    if let Some(s) = parse_molden_atom_token(w[0]) {
                        atoms_sec.push(Atom { s, p });
                        atoms_keep.push(raw_idx);
                    }
                }
            }
            FallbackSec::Geometries(scale) => {
                let Ok(natom) = trimmed.parse::<usize>() else {
                    continue;
                };
                if natom == 0 || li >= lines.len() {
                    sec = FallbackSec::None;
                    continue;
                }
                let comment_trim = lines[li].trim();
                if comment_trim.starts_with('[') {
                    // Premature section header instead of comment line; re-dispatch header.
                    continue;
                }
                li += 1; // consume XYZ comment/energy line
                let remaining = lines.len().saturating_sub(li);
                if natom > remaining {
                    sec = FallbackSec::None;
                    continue;
                }
                let mut frame = Vec::with_capacity(natom);
                let mut frame_keep = Vec::with_capacity(natom);
                let mut complete = true;
                for raw_idx in 0..natom {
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
                    let (Some(x), Some(y), Some(zc)) = (
                        parse_f64_molden(w[1]),
                        parse_f64_molden(w[2]),
                        parse_f64_molden(w[3]),
                    ) else {
                        complete = false;
                        break;
                    };
                    let p = [(x * scale) as f32, (y * scale) as f32, (zc * scale) as f32];
                    if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                        return None;
                    }
                    if let Some(s) = parse_molden_atom_token(w[0]) {
                        frame.push(Atom { s, p });
                        frame_keep.push(raw_idx);
                    } else if !is_molden_dummy_token(w[0]) {
                        complete = false;
                        break;
                    }
                }
                if complete && !frame.is_empty() {
                    last_geo_frame = Some((frame, frame_keep, natom));
                } else if li >= lines.len() || !lines[li].trim().starts_with('[') {
                    sec = FallbackSec::None;
                }
            }
            FallbackSec::FrCoord(scale) => {
                let w: Vec<&str> = trimmed.split_whitespace().collect();
                if w.len() >= 4
                    && let (Some(x), Some(y), Some(zc)) = (
                        parse_f64_molden(w[1]),
                        parse_f64_molden(w[2]),
                        parse_f64_molden(w[3]),
                    )
                {
                    let p = [(x * scale) as f32, (y * scale) as f32, (zc * scale) as f32];
                    if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                        return None;
                    }
                    let raw_idx = fr_raw_rows;
                    fr_raw_rows += 1;
                    if let Some(s) = parse_molden_atom_token(w[0]) {
                        fr_atoms.push(Atom { s, p });
                        fr_keep.push(raw_idx);
                    }
                }
            }
            FallbackSec::None => {}
        }
    }

    if !atoms_sec.is_empty() {
        Some((atoms_sec, atoms_keep, atoms_raw_rows))
    } else if let Some((last, keep, raw_n)) = last_geo_frame {
        Some((last, keep, raw_n))
    } else if !fr_atoms.is_empty() {
        Some((fr_atoms, fr_keep, fr_raw_rows))
    } else {
        None
    }
}

pub(crate) fn parse_molden_cell(text: &str) -> Option<[f64; 6]> {
    let mut default_atoms_au = false;
    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed
            .get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case("[atoms]"))
        {
            default_atoms_au = header_has_unit_token(trimmed, &["au", "bohr"]);
            break;
        }
    }

    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let mut li = 0usize;
    while li < lines.len() {
        let hdr = lines[li];
        li += 1;
        if !hdr.starts_with('[') {
            continue;
        }
        let lower = hdr.to_ascii_lowercase();
        let is_cell_axes = lower.starts_with("[cellaxes]");
        let is_cell = !is_cell_axes
            && lower.starts_with("[cell")
            && lower[5..].starts_with([']', ' ', '\t', '(']);
        if !is_cell && !is_cell_axes {
            continue;
        }

        let mut explicit_scale = if is_cell_axes || header_has_unit_token(hdr, &["au", "bohr"]) {
            Some(BOHR_TO_ANG)
        } else if header_has_unit_token(hdr, &["angs", "angstrom", "angstroms"]) {
            Some(1.0)
        } else {
            None
        };

        let mut body: Vec<&str> = Vec::new();
        while li < lines.len() && !lines[li].starts_with('[') {
            if !lines[li].is_empty() {
                body.push(lines[li]);
            }
            li += 1;
        }
        if body.is_empty() {
            continue;
        }

        let first_tok = body[0]
            .trim_matches(|c: char| c == '(' || c == ')' || c.is_ascii_whitespace())
            .to_ascii_lowercase();
        let rows = match first_tok.as_str() {
            "au" | "bohr" => {
                explicit_scale = Some(BOHR_TO_ANG);
                &body[1..]
            }
            "angs" | "angstrom" | "angstroms" => {
                explicit_scale = Some(1.0);
                &body[1..]
            }
            _ => &body[..],
        };
        if rows.is_empty() {
            continue;
        }

        let first_nums: Vec<f64> = rows[0]
            .split_whitespace()
            .filter_map(parse_f64_molden)
            .collect();
        if first_nums.len() >= 6 {
            let s = explicit_scale.unwrap_or(1.0);
            let vals = [
                first_nums[0] * s,
                first_nums[1] * s,
                first_nums[2] * s,
                first_nums[3],
                first_nums[4],
                first_nums[5],
            ];
            if !crate::io::cell::is_placeholder_unit_cell(vals)
                && crate::io::cell::cell_vectors(vals).is_some()
            {
                return Some(vals);
            }
        }
        if rows.len() >= 3 {
            let mut vecs = [[0.0f64; 3]; 3];
            let mut ok = true;
            for (r_idx, row_str) in rows.iter().take(3).enumerate() {
                let nums: Vec<f64> = row_str
                    .split_whitespace()
                    .filter_map(parse_f64_molden)
                    .collect();
                if nums.len() < 3 {
                    ok = false;
                    break;
                }
                let s = explicit_scale.unwrap_or(if default_atoms_au { BOHR_TO_ANG } else { 1.0 });
                vecs[r_idx] = [nums[0] * s, nums[1] * s, nums[2] * s];
            }
            if ok && let Some(cell) = crate::io::cell::cell_from_vectors(vecs[0], vecs[1], vecs[2]) {
                return Some(cell);
            }
        }
    }
    None
}

pub(crate) fn load_molden_structure(path: &Path) -> Option<Structure> {
    let bytes = std::fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let cell = parse_molden_cell(&text);
    let atoms = match parse_molden_str(&text) {
        Some(wf) => wf.atoms,
        None => parse_molden_fallback_atoms(&text)?,
    };
    Some(Structure {
        atoms,
        bonds: Vec::new(),
        cell,
    })
}

pub(crate) fn load_molden_fields(path: &Path) -> Option<FieldSource> {
    let bytes = std::fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let wf = parse_molden_str(&text)?;
    Some(FieldSource::Wavefunction(wf))
}

pub(crate) fn load_molden_snapshot(
    path: &Path,
) -> Result<(Structure, Option<FieldSource>), Option<String>> {
    let bytes = std::fs::read(path).map_err(|_| None)?;
    let text = String::from_utf8_lossy(&bytes);
    let cell = parse_molden_cell(&text);
    if let Some(wf) = parse_molden_str(&text) {
        let structure = Structure {
            atoms: wf.atoms.clone(),
            bonds: Vec::new(),
            cell,
        };
        return Ok((structure, Some(FieldSource::Wavefunction(wf))));
    }
    let atoms = parse_molden_fallback_atoms(&text).ok_or(None)?;
    Ok((
        Structure {
            atoms,
            bonds: Vec::new(),
            cell,
        },
        None,
    ))
}

struct RawShell {
    atom_idx: usize,
    l: u8,
    exps: Vec<f64>,
    coefs: Vec<f64>,
}

pub(crate) fn parse_molden_str(text: &str) -> Option<Wavefunction> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Sec {
        None,
        Title,
        Atoms,
        Nval,
        Pseudo,
        Gto,
        Mo,
    }

    let mut sec = Sec::None;
    let mut title_marks_spin_density = false;
    let mut atoms_au = false;
    let mut pure_d = false;
    let mut pure_f = false;
    let mut pure_f_explicit: Option<bool> = None;
    let mut pure_g: Option<bool> = None;
    let mut pure_h: Option<bool> = None;
    let mut pure_i: Option<bool> = None;
    let mut explicit_cart_f = false;

    let mut atoms: Vec<Atom> = Vec::new();
    let mut atom_elem_z: Vec<i32> = Vec::new();
    let mut coords_bohr: Vec<[f64; 3]> = Vec::new();
    let mut nuclear_charges: Vec<f64> = Vec::new();
    let mut nval_entries: Vec<(i32, f64)> = Vec::new();
    let mut pseudo_entries: Vec<(usize, f64)> = Vec::new();

    let mut raw_shells: Vec<RawShell> = Vec::new();
    let mut cur_gto_atom: Option<usize> = None;

    // Collect MO blocks as raw sparse entries first, then expand to nbf
    struct RawMo {
        sym: String,
        energy: f64,
        spin: Spin,
        occ: f64,
        entries: Vec<(usize, f64)>,
    }
    let mut raw_mos: Vec<RawMo> = Vec::new();
    let mut cur_mo: Option<RawMo> = None;

    let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();
    let mut li = 0usize;
    while li < lines.len() {
        let trimmed = lines[li].trim();
        li += 1;
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('[') {
            if let Some(mo) = cur_mo.take() {
                if !mo.entries.is_empty() {
                    raw_mos.push(mo);
                }
            }
            let lower = trimmed.to_ascii_lowercase();
            if lower.starts_with("[title]") {
                sec = Sec::Title;
            } else if lower.starts_with("[atoms]") {
                sec = Sec::Atoms;
                atoms_au = header_has_unit_token(trimmed, &["au", "bohr"]);
            } else if lower.starts_with("[nval]") {
                sec = Sec::Nval;
            } else if lower.starts_with("[pseudo]") {
                sec = Sec::Pseudo;
            } else if lower.starts_with("[gto]") {
                sec = Sec::Gto;
                cur_gto_atom = None;
            } else if lower.starts_with("[mo]") {
                sec = Sec::Mo;
            } else {
                // Spherical/Cartesian flags
                if lower.starts_with("[5d7f]") {
                    pure_d = true;
                    pure_f = true;
                    pure_f_explicit = Some(true);
                } else if lower.starts_with("[5d10f]") {
                    pure_d = true;
                    pure_f = false;
                    pure_f_explicit = Some(false);
                    explicit_cart_f = true;
                } else if lower.starts_with("[5d]") {
                    pure_d = true;
                    if !explicit_cart_f {
                        pure_f = true;
                    }
                } else if lower.starts_with("[6d]") {
                    pure_d = false;
                } else if lower.starts_with("[7f]") {
                    pure_f = true;
                    pure_f_explicit = Some(true);
                } else if lower.starts_with("[10f]") {
                    pure_f = false;
                    pure_f_explicit = Some(false);
                    explicit_cart_f = true;
                } else if lower.starts_with("[9g]") {
                    pure_g = Some(true);
                } else if lower.starts_with("[15g]") {
                    pure_g = Some(false);
                } else if lower.starts_with("[11h]") {
                    pure_h = Some(true);
                } else if lower.starts_with("[21h]") {
                    pure_h = Some(false);
                } else if lower.starts_with("[13i]") {
                    pure_i = Some(true);
                } else if lower.starts_with("[28i]") {
                    pure_i = Some(false);
                }
                sec = Sec::None;
            }
            continue;
        }

        match sec {
            Sec::Title => {
                if trimmed
                    .to_ascii_lowercase()
                    .contains("unrestricted natural spin-orbitals")
                {
                    title_marks_spin_density = true;
                }
            }
            Sec::Atoms => {
                let w: Vec<&str> = trimmed.split_whitespace().collect();
                if w.len() >= 6 {
                    let (sym_opt, elem_z, eff_q) = resolve_molden_atom_identity(w[0], w[2]);
                    let sym = sym_opt.unwrap_or_else(|| crate::chem::symbol(w[0]));
                    let (Some(x), Some(y), Some(zc)) =
                        (parse_f64_molden(w[3]), parse_f64_molden(w[4]), parse_f64_molden(w[5]))
                    else {
                        continue;
                    };
                    let (bohr, ang) = if atoms_au {
                        (
                            [x, y, zc],
                            [
                                (x * BOHR_TO_ANG) as f32,
                                (y * BOHR_TO_ANG) as f32,
                                (zc * BOHR_TO_ANG) as f32,
                            ],
                        )
                    } else {
                        (
                            [x * ANG_TO_BOHR, y * ANG_TO_BOHR, zc * ANG_TO_BOHR],
                            [x as f32, y as f32, zc as f32],
                        )
                    };
                    if !ang[0].is_finite()
                        || !ang[1].is_finite()
                        || !ang[2].is_finite()
                        || !bohr[0].is_finite()
                        || !bohr[1].is_finite()
                        || !bohr[2].is_finite()
                    {
                        return None;
                    }
                    atoms.push(Atom { s: sym, p: ang });
                    atom_elem_z.push(elem_z);
                    coords_bohr.push(bohr);
                    nuclear_charges.push(eff_q);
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
            Sec::Gto => {
                let w: Vec<&str> = trimmed.split_whitespace().collect();
                if w.is_empty() {
                    continue;
                }
                let first_lower = w[0].to_ascii_lowercase();
                if matches!(first_lower.as_str(), "s" | "p" | "sp" | "d" | "f" | "g" | "h" | "i") {
                    let Some(atom_idx) = cur_gto_atom else {
                        continue;
                    };
                    let np: usize = w.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
                    let cap = np.min(lines.len().saturating_sub(li));
                    let mut exps = Vec::with_capacity(cap);
                    let mut c1 = Vec::with_capacity(cap);
                    let mut c2 = Vec::new();
                    for _ in 0..np {
                        while li < lines.len() && lines[li].trim().is_empty() {
                            li += 1;
                        }
                        if li >= lines.len() {
                            break;
                        }
                        let pw: Vec<&str> = lines[li].split_whitespace().collect();
                        li += 1;
                        if pw.len() >= 2 {
                            if let (Some(e), Some(c)) =
                                (parse_f64_molden(pw[0]), parse_f64_molden(pw[1]))
                            {
                                exps.push(e);
                                c1.push(c);
                                if first_lower == "sp" {
                                    c2.push(pw.get(2).and_then(|s| parse_f64_molden(s)).unwrap_or(0.0));
                                }
                            }
                        }
                    }
                    if first_lower == "sp" {
                        raw_shells.push(RawShell {
                            atom_idx,
                            l: 0,
                            exps: exps.clone(),
                            coefs: c1,
                        });
                        raw_shells.push(RawShell {
                            atom_idx,
                            l: 1,
                            exps,
                            coefs: c2,
                        });
                    } else {
                        let l = match first_lower.as_str() {
                            "s" => 0,
                            "p" => 1,
                            "d" => 2,
                            "f" => 3,
                            "g" => 4,
                            "h" => 5,
                            "i" => 6,
                            _ => 0,
                        };
                        raw_shells.push(RawShell {
                            atom_idx,
                            l,
                            exps,
                            coefs: c1,
                        });
                    }
                } else if let Ok(a1) = w[0].parse::<usize>() {
                    if a1 >= 1 && a1 <= atoms.len() {
                        cur_gto_atom = Some(a1 - 1);
                    }
                }
            }
            Sec::Mo => {
                let lower = trimmed.to_ascii_lowercase();
                if lower.starts_with("sym=")
                    || lower.starts_with("ene=")
                    || lower.starts_with("spin=")
                    || lower.starts_with("occup=")
                {
                    if let Some(eq) = trimmed.find('=') {
                        let key = trimmed[..eq].trim().to_ascii_lowercase();
                        let val = trimmed[eq + 1..].trim();
                        // If we already collected coefficients for cur_mo, start a new MO
                        if cur_mo.as_ref().is_some_and(|m| !m.entries.is_empty()) {
                            if let Some(prev) = cur_mo.take() {
                                raw_mos.push(prev);
                            }
                        }
                        let mo = cur_mo.get_or_insert_with(|| RawMo {
                            sym: String::new(),
                            energy: 0.0,
                            spin: Spin::Alpha,
                            occ: 0.0,
                            entries: Vec::new(),
                        });
                        match key.as_str() {
                            "sym" => mo.sym = val.to_string(),
                            "ene" => {
                                if let Some(v) = parse_f64_molden(val) {
                                    mo.energy = v;
                                }
                            }
                            "spin" => {
                                mo.spin = if val.to_ascii_lowercase().starts_with('b') {
                                    Spin::Beta
                                } else {
                                    Spin::Alpha
                                };
                            }
                            "occup" => {
                                if let Some(v) = parse_f64_molden(val) {
                                    mo.occ = v;
                                }
                            }
                            _ => {}
                        }
                    }
                } else {
                    let w: Vec<&str> = trimmed.split_whitespace().collect();
                    if w.len() >= 2 {
                        if let (Ok(idx1), Some(val)) = (w[0].parse::<usize>(), parse_f64_molden(w[1])) {
                            if idx1 >= 1 {
                                let mo = cur_mo.get_or_insert_with(|| RawMo {
                                    sym: String::new(),
                                    energy: 0.0,
                                    spin: Spin::Alpha,
                                    occ: 0.0,
                                    entries: Vec::new(),
                                });
                                mo.entries.push((idx1 - 1, val));
                            }
                        }
                    }
                }
            }
            Sec::None => {}
        }
    }
    if let Some(mo) = cur_mo.take() {
        if !mo.entries.is_empty() {
            raw_mos.push(mo);
        }
    }

    if atoms.is_empty() || raw_shells.is_empty() {
        return None;
    }
    apply_molden_ecp_overrides(
        &atom_elem_z,
        &nval_entries,
        &pseudo_entries,
        &mut nuclear_charges,
    );

    let inherited_high_pure = pure_g.or(pure_f_explicit).unwrap_or(pure_d);
    let is_pure = |l: u8| match l {
        2 => pure_d,
        3 => pure_f,
        4 => pure_g.unwrap_or(false),
        5 => pure_h.unwrap_or(inherited_high_pure),
        6 => pure_i.unwrap_or_else(|| pure_h.unwrap_or(inherited_high_pure)),
        _ => false,
    };

    let build_shells = |apply_prim: bool, renorm: bool, conv: ShellConvention| -> Vec<Shell> {
        raw_shells
            .iter()
            .map(|rs| {
                let center = coords_bohr.get(rs.atom_idx).copied().unwrap_or([0.0; 3]);
                Shell::new(
                    center,
                    rs.l,
                    is_pure(rs.l),
                    conv,
                    rs.exps.clone(),
                    &rs.coefs,
                    apply_prim,
                    renorm,
                )
            })
            .collect()
    };

    let sample_shells = build_shells(true, true, ShellConvention::MoldenStandard);
    let nbf: usize = sample_shells.iter().map(Shell::nbf).sum();
    if nbf == 0 {
        return None;
    }

    let mut has_beta = false;
    let mut a_count = 0usize;
    let mut b_count = 0usize;
    let mut orbitals = Vec::with_capacity(raw_mos.len());
    for rmo in raw_mos {
        let mut coefs = vec![0.0f64; nbf];
        for (idx, val) in rmo.entries {
            if idx < nbf {
                coefs[idx] = val;
            }
        }
        let idx1 = match rmo.spin {
            Spin::Alpha => {
                a_count += 1;
                a_count
            }
            Spin::Beta => {
                has_beta = true;
                b_count += 1;
                b_count
            }
        };
        orbitals.push(Orbital {
            index_1based: idx1,
            energy_eh: rmo.energy,
            occ: rmo.occ,
            spin: rmo.spin,
            sym: rmo.sym,
            coefs,
        });
    }

    // Calibrate contraction normalization & pure f/g/h/i sign convention using C^T S C ≈ I
    let has_pure_fg = raw_shells.iter().any(|rs| rs.l >= 3 && is_pure(rs.l));
    let convs: &[ShellConvention] = if has_pure_fg {
        &[ShellConvention::MoldenStandard, ShellConvention::MoldenFlipFg]
    } else {
        &[ShellConvention::MoldenStandard]
    };
    let norm_modes = [(true, true), (true, false), (false, true), (false, false)];

    let mut best_shells = sample_shells;
    let mut best_err = f64::INFINITY;
    if !orbitals.is_empty() {
        for &conv in convs {
            for &(apply_prim, renorm) in &norm_modes {
                let cand = build_shells(apply_prim, renorm, conv);
                let err = max_orthonormality_error(&cand, &orbitals, Spin::Alpha, 12);
                if err < best_err {
                    best_err = err;
                    best_shells = cand;
                }
                if best_err < 1e-4 {
                    break;
                }
            }
            if best_err < 1e-4 {
                break;
            }
        }
    }

    // Classify signed spin-density occupations (e.g., UNSO exported to Molden) consistently with GBW
    let occ_kind = if title_marks_spin_density || orbitals.iter().any(|o| o.occ < -1e-3) {
        crate::chem::basis::OrbitalOccupationKind::SpinDensity
    } else {
        crate::chem::basis::OrbitalOccupationKind::TotalElectron
    };

    // Infer electron counts from orbital occupations
    let (n_alpha, n_beta) =
        if occ_kind == crate::chem::basis::OrbitalOccupationKind::SpinDensity {
            (0, 0)
        } else if has_beta {
            let na = orbitals
                .iter()
                .filter(|o| o.spin == Spin::Alpha)
                .map(|o| o.occ)
                .sum::<f64>()
                .max(0.0)
                .round() as usize;
            let nb = orbitals
                .iter()
                .filter(|o| o.spin == Spin::Beta)
                .map(|o| o.occ)
                .sum::<f64>()
                .max(0.0)
                .round() as usize;
            (na, nb)
        } else {
            let total_e = orbitals
                .iter()
                .map(|o| o.occ)
                .sum::<f64>()
                .max(0.0)
                .round() as usize;
            let na = total_e.div_ceil(2);
            let nb = total_e / 2;
            (na, nb)
        };

    Some(Wavefunction {
        atoms,
        coords_bohr,
        nuclear_charges,
        shells: best_shells,
        nbf,
        n_alpha,
        n_beta,
        unrestricted: has_beta,
        occ_kind,
        orbitals,
        densities: Vec::new(),
    })
}

fn parse_f64_molden(s: &str) -> Option<f64> {
    if let Ok(v) = s.parse::<f64>() {
        return v.is_finite().then_some(v);
    }
    s.replace(['D', 'd'], "e").parse::<f64>().ok().filter(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::basis::{Shell, compute_overlap_matrix, prim_norm_axial};

    #[test]
    fn molden_mixed_spherical_tags_and_deep_core_high_l_convention_calibration() {
        // 1. `[5D] [10F] [15G]` explicitly sets g (the highest tagged shell) to Cartesian,
        //    so an untagged `h` shell must inherit Cartesian (21 AOs), NOT spherical (11 AOs)
        //    from the lower `[5D]` tag.
        let mut mixed = String::from(
            "[Molden Format]\n[Atoms] AU\nO 1 8 0.0 0.0 0.0\n[GTO]\n1 0\nd 1 1.0\n1.2 1.0\nf 1 1.0\n1.1 1.0\ng 1 1.0\n1.0 1.0\nh 1 1.0\n0.9 1.0\n\n[5D]\n[10F]\n[15G]\n[MO]\nSym= 1a\nEne= -0.5\nSpin= Alpha\nOccup= 2.0\n",
        );
        for idx in 1..=(5 + 10 + 15 + 21) {
            mixed.push_str(&format!("{idx} {}\n", if idx == 1 { 1.0 } else { 0.0 }));
        }
        let wf_mixed = parse_molden_str(&mixed).expect("parse mixed [5D][10F][15G] + h molden");
        assert_eq!(
            wf_mixed.nbf,
            5 + 10 + 15 + 21,
            "[5D][10F][15G] must infer Cartesian 21H from highest explicit [15G] tag"
        );

        // 2. Heavy-atom case: 13 pure-s "core" MOs precede an off-axis `s + h` valence MO pair
        //    generated under `MoldenFlipFg`. Calibration must sample high-l MOs beyond MO #12
        //    so it selects `MoldenFlipFg` rather than short-circuiting on `MoldenStandard`.
        let c0 = [0.0, 0.0, 0.0];
        let c1 = [1.35, -0.92, 0.84];
        let s_exps = [80.0, 45.0, 26.0, 15.0, 8.8, 5.1, 3.0, 1.75, 1.02, 0.59, 0.34, 0.19, 0.11];
        let mut ref_shells: Vec<Shell> = s_exps
            .iter()
            .map(|&e| {
                Shell::new(
                    c0,
                    0,
                    false,
                    ShellConvention::MoldenFlipFg,
                    vec![e],
                    &[1.0],
                    true,
                    true,
                )
            })
            .collect();
        // Add off-axis H s-shell + O pure h-shell (11 AOs)
        ref_shells.push(Shell::new(
            c1,
            0,
            false,
            ShellConvention::MoldenFlipFg,
            vec![0.85],
            &[1.0],
            true,
            true,
        ));
        ref_shells.push(Shell::new(
            c0,
            5,
            true,
            ShellConvention::MoldenFlipFg,
            vec![0.95],
            &[1.0],
            true,
            true,
        ));
        let nbf: usize = ref_shells.iter().map(Shell::nbf).sum();
        assert_eq!(nbf, 13 + 1 + 11);

        // Cholesky orthonormalize `ref_shells` (`S = L L^T`, `C = L^{-1}`) so MOs 0..13 have zero
        // weight on shells 13..15 (`h` shell only enters MOs 14..25, strictly beyond index 12!).
        let s_mat = compute_overlap_matrix(&ref_shells);
        let mut l_mat = vec![0.0; nbf * nbf];
        for i in 0..nbf {
            for j in 0..=i {
                let mut sum = s_mat[i * nbf + j];
                for k in 0..j {
                    sum -= l_mat[i * nbf + k] * l_mat[j * nbf + k];
                }
                l_mat[i * nbf + j] = if i == j {
                    sum.sqrt()
                } else {
                    sum / l_mat[j * nbf + j]
                };
            }
        }
        let mut linv = vec![0.0; nbf * nbf];
        for i in 0..nbf {
            linv[i * nbf + i] = 1.0 / l_mat[i * nbf + i];
            for j in 0..i {
                let mut sum = 0.0;
                for k in j..i {
                    sum -= l_mat[i * nbf + k] * linv[k * nbf + j];
                }
                linv[i * nbf + j] = sum / l_mat[i * nbf + i];
            }
        }
        // Confirm MOs 0..13 genuinely have 0.0 weight on the h-shell (indices 14..25)
        for m in 0..13 {
            assert!(linv[m * nbf + 14..m * nbf + 25].iter().all(|&v| v.abs() == 0.0));
        }

        let mut text = String::from(
            "[Molden Format]\n[Atoms] AU\nO 1 8 0.0 0.0 0.0\nH 2 1 1.35 -0.92 0.84\n[GTO]\n1 0\n",
        );
        for &e in &s_exps {
            text.push_str(&format!("s 1 1.0\n{e:.8} {:.12}\n", prim_norm_axial(e, 0)));
        }
        text.push_str("h 1 1.0\n0.95000000 1.000000000000\n\n2 0\n");
        text.push_str(&format!("s 1 1.0\n0.85000000 {:.12}\n\n", prim_norm_axial(0.85, 0)));
        text.push_str("[5D]\n[7F]\n[9G]\n[MO]\n");
        // Note: in [GTO], atom 1 shells (13 s + 11 h = indices 0..24) precede atom 2 s (index 24),
        // whereas in `ref_shells` atom 2 s was index 13 and h was 14..25; permute columns to match [GTO].
        let map_col = |ref_idx: usize| -> usize {
            if ref_idx < 13 {
                ref_idx
            } else if ref_idx == 13 {
                24
            } else {
                ref_idx - 1
            }
        };
        for m in 0..nbf {
            text.push_str(&format!(
                "Sym= {}a\nEne= {:.6}\nSpin= Alpha\nOccup= {}\n",
                m + 1,
                -20.0 + m as f64,
                if m < 15 { "2.0" } else { "0.0" }
            ));
            let mut row = vec![0.0; nbf];
            for r_i in 0..nbf {
                row[map_col(r_i)] = linv[m * nbf + r_i];
            }
            for (ao_i, &val) in row.iter().enumerate() {
                text.push_str(&format!("{} {:.14}\n", ao_i + 1, val));
            }
        }

        let wf_heavy = parse_molden_str(&text).expect("parse heavy-core + h molden");
        let full_err = max_orthonormality_error(&wf_heavy.shells, &wf_heavy.orbitals, Spin::Alpha, nbf);
        assert!(
            full_err < 1e-8,
            "calibration must sample high-l MOs beyond core 12 and pick MoldenFlipFg, got full_err={full_err}"
        );
    }

    #[test]
    fn molden_structure_opens_geo_only_freq_only_and_honors_section_units() {
        // 1. OpenMolcas optimization-only fixture (no [Atoms]/[GTO]/[MO]): loads final frame #53 in Angstroms
        let (s_geo, field_geo) = load_molden_snapshot(Path::new("tests/molcas-molpro/7a2.geo.molden"))
            .expect("7a2.geo.molden must load final [GEOMETRIES] frame");
        assert!(field_geo.is_none());
        assert_eq!(s_geo.atoms.len(), 2);
        assert_eq!(s_geo.atoms[0].s, "Nb");
        assert_eq!(s_geo.atoms[1].s, "Si");
        assert!((s_geo.atoms[1].p[2] - 2.344_365).abs() < 1e-5);

        // 2. OpenMolcas frequency-only fixture ([FR-COORD] defaults to Bohr -> converted to Angstroms)
        let (s_freq, field_freq) = load_molden_snapshot(Path::new("tests/molcas-molpro/2b1.freq.molden"))
            .expect("2b1.freq.molden must load [FR-COORD] in Bohr converted to Angstroms");
        assert!(field_freq.is_none());
        assert_eq!(s_freq.atoms.len(), 4);
        assert_eq!(s_freq.atoms[0].s, "Nb");
        assert!((s_freq.atoms[0].p[2] - (-4.142621859350546e-2 * BOHR_TO_ANG) as f32).abs() < 1e-6);
        assert!((s_freq.atoms[1].p[2] - (7.92874339203144 * BOHR_TO_ANG) as f32).abs() < 1e-5);

        // 3. Explicit unit overrides: [GEOMETRIES] (AU), [FR-COORD] Angs, and truncated trailing frame
        let custom_geo_au = "[Molden Format]\n[GEOMETRIES] (AU)\n2\nstep 1\nH 0.0 0.0 0.0\nH 0.0 0.0 1.4\n2\ntruncated\nH 0.0 0.0 0.0\n";
        let atoms_au = parse_molden_fallback_atoms(custom_geo_au).unwrap();
        assert_eq!(atoms_au.len(), 2);
        assert!((atoms_au[1].p[2] - (1.4 * BOHR_TO_ANG) as f32).abs() < 1e-5);

        let custom_fr_angs = "[Molden Format]\n[FR-COORD] (Angs)\nh 0.0 0.0 0.74\n";
        let atoms_fr = parse_molden_fallback_atoms(custom_fr_angs).unwrap();
        assert_eq!(atoms_fr[0].s, "H");
        assert!((atoms_fr[0].p[2] - 0.74).abs() < 1e-5);
    }

    #[test]
    fn molden_fallback_atoms_skips_zero_z_and_bq_dummy_centers() {
        let snippet = "\
[Molden Format]
[Atoms] Angs
O   1   8   0.000000   0.000000   0.000000
Bq  2   0   0.000000   0.000000   1.500000
C   3   0   0.000000   0.000000   2.500000
X   4  -1   0.000000   0.000000   3.000000
H   5   1   0.000000   0.757000   0.586000
H   6   1   0.000000  -0.757000   0.586000
";
        let atoms = parse_molden_fallback_atoms(snippet).expect("real atoms");
        assert_eq!(atoms.len(), 3, "Z <= 0 and Bq/X dummy centers must be skipped in fallback geometry");
        assert_eq!(atoms[0].s, "O");
        assert_eq!(atoms[1].s, "H");
        assert_eq!(atoms[2].s, "H");
    }

    #[test]
    fn comment5_molden_atoms_layout_selection_and_f32_coordinate_overflow_guards() {
        // 1. Malformed 6-column [Atoms] rows must NOT fall through to the 4-column branch
        let bad_6col = "[Molden Format]\n[Atoms] Angs\nH 1 1 0 0 bad\n";
        assert!(
            parse_molden_fallback_atoms(bad_6col).is_none(),
            "malformed 6-column [Atoms] row must not be reinterpreted as 4-column [1, 1, 0]"
        );

        let dummy_nan_6col = "[Molden Format]\n[Atoms] Angs\nO 1 8 0.0 0.0 0.0\nC 2 0 0.0 0.0 NaN\n";
        let atoms = parse_molden_fallback_atoms(dummy_nan_6col).expect("O atom");
        assert_eq!(atoms.len(), 1, "C 2 0 0 0 NaN must not bypass Z <= 0 filter into a 4-column Carbon atom");
        assert_eq!(atoms[0].s, "O");

        // 2. Coordinates overflowing f32 (e.g. 1e40 -> inf) must fail parsing across all fallback sections
        let tmp = std::env::temp_dir().join(format!("cmdview_c5_overflow_{}.molden", std::process::id()));
        for bad in [
            "[Molden Format]\n[FR-COORD] Angs\nH 0 0 1e40\n",
            "[Molden Format]\n[Atoms] Angs\nH 1 1 0 0 1e40\n",
            "[Molden Format]\n[GEOMETRIES] XYZ\n1\ncomment\nH 0 0 1e40\n",
        ] {
            assert!(
                parse_molden_fallback_atoms(bad).is_none(),
                "f32-overflowing coordinates must return None: {bad}"
            );
            std::fs::write(&tmp, bad).unwrap();
            assert!(
                load_molden_snapshot(&tmp).is_err(),
                "load_molden_snapshot must reject f32-overflowing coordinates"
            );
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn molden_pseudopotential_nval_pseudo_and_atoms_zeff_support() {
        // 1. `[Nval]` element-by-element block (symbol & integer Z) + counterpoise ghost `Au 3 0`
        let nval_molden = "\
[Molden Format]
[Nval]
Au  19
17   7
[Atoms] Angs
Au  1  79   0.000000   0.000000   0.000000
Cl  2  17   0.000000   0.000000   2.300000
Au  3   0   0.000000   0.000000  -2.300000
[GTO]
1 0
s 1 1.00
 1.0000000 1.0000000

2 0
s 1 1.00
 1.0000000 1.0000000

3 0
s 1 1.00
 1.0000000 1.0000000

[MO]
 Sym= 1a
 Ene= -0.50
 Spin= Alpha
 Occup= 2.000000
   1  1.0000000
";
        let wf_nval = parse_molden_str(nval_molden).expect("parse [Nval] Molden");
        assert_eq!(
            wf_nval.atoms.iter().map(|a| a.s.as_str()).collect::<Vec<_>>(),
            vec!["Au", "Cl", "Au"]
        );
        assert_eq!(
            wf_nval.nuclear_charges,
            vec![19.0, 7.0, 0.0],
            "[Nval] must apply element-by-element valence charges without resurrecting Z=0 ghost centers"
        );

        // 2. `[Pseudo]` appearing before `[Atoms]` overrides `[Nval]` for specific atom indices
        let prec_molden = "\
[Molden Format]
[Pseudo]
Fe  2   8
[Nval]
Fe 16
[Atoms] Angs
Fe  1  26   0.000000   0.000000   0.000000
Fe  2  26   0.000000   0.000000   2.100000
[GTO]
1 0
s 1 1.00
 1.0000000 1.0000000

2 0
s 1 1.00
 1.0000000 1.0000000

[MO]
 Sym= 1a
 Ene= -0.40
 Spin= Alpha
 Occup= 2.000000
   1  1.0000000
";
        let wf_prec = parse_molden_str(prec_molden).expect("parse [Pseudo] + [Nval] Molden");
        assert_eq!(wf_prec.nuclear_charges, vec![16.0, 8.0]);

        // 3. `[Atoms]` column 3 carrying Z_eff directly (`Au 1 19`, `O 2 6`, `AU 3 19`) + PDB label (`CA 4 6`)
        let zeff_atoms_molden = "\
[Molden Format]
[Atoms] Angs
Au   1  19   0.000000   0.000000   0.000000
O    2   6   0.000000   0.000000   2.000000
AU1  3  19   0.000000   2.000000   0.000000
CA   4   6   2.000000   0.000000   0.000000
[GTO]
1 0
s 1 1.00
 1.0000000 1.0000000

2 0
s 1 1.00
 1.0000000 1.0000000

3 0
s 1 1.00
 1.0000000 1.0000000

4 0
s 1 1.00
 1.0000000 1.0000000

[MO]
 Sym= 1a
 Ene= -0.50
 Spin= Alpha
 Occup= 2.000000
   1  1.0000000
";
        let wf_zeff = parse_molden_str(zeff_atoms_molden).expect("parse Z_eff-in-[Atoms] Molden");
        assert_eq!(
            wf_zeff.atoms.iter().map(|a| a.s.as_str()).collect::<Vec<_>>(),
            vec!["Au", "O", "Au", "C"],
            "element symbols must stay Au/O/Au/C rather than turning into K(19) or C(6) for O"
        );
        assert_eq!(wf_zeff.nuclear_charges, vec![19.0, 6.0, 19.0, 6.0]);

        // Fallback geometry-only `[Atoms]` with Z_eff in column 3 must also preserve true elements
        let geo_only = "\
[Molden Format]
[Atoms] Angs
Au   1  19   0.000000   0.000000   0.000000
O    2   6   0.000000   0.000000   2.000000
CA   3   6   2.000000   0.000000   0.000000
";
        let fallback_atoms = parse_molden_fallback_atoms(geo_only).expect("fallback Z_eff atoms");
        assert_eq!(
            fallback_atoms.iter().map(|a| a.s.as_str()).collect::<Vec<_>>(),
            vec!["Au", "O", "C"]
        );
    }

    #[test]
    fn molden_utf8_title_at_byte_7_does_not_panic_in_cell_or_structure_loader() {
        let utf8_molden = "\
[Molden Format]
[Title]
abcdefé title straddling byte 7
[Atoms] AU
H   1   1   0.000000   0.000000   0.000000
[Cell]
  6.0  0.0  0.0
  0.0  6.0  0.0
  0.0  0.0  6.0
";
        let tmp = std::env::temp_dir().join(format!(
            "cmdview_molden_utf8_b7_{}.molden",
            std::process::id()
        ));
        std::fs::write(&tmp, utf8_molden).unwrap();
        let st = load_molden_structure(&tmp).expect("load_molden_structure with UTF-8 title");
        assert_eq!(st.atoms.len(), 1);
        let cell = st.cell.expect("cell inheriting [Atoms] AU");
        assert!((cell[0] - 6.0 * BOHR_TO_ANG).abs() < 1e-5);
        let (snap_st, _) = load_molden_snapshot(&tmp).expect("load_molden_snapshot with UTF-8 title");
        assert_eq!(snap_st.atoms.len(), 1);
        let _ = std::fs::remove_file(&tmp);
    }
}
