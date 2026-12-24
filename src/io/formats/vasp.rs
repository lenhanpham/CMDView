//! Parsers for VASP coordinate formats: POSCAR / CONTCAR / *.vasp, XDATCAR (first frame),
//! and vasprun.xml (final/last structure).

use super::Structure;
use crate::chem::{elements, symbol, Atom};
use crate::io::cell::{cart_to_frac, cell_from_vectors, frac_to_canon};
use crate::io::text::{parse_f64, read_lossy_line};
use std::io::BufRead;
#[cfg(test)]
use std::io::Cursor;

/// Strips VASP pseudopotential suffixes (e.g. "Fe_pv", "O_s", "H_h") and normalizes element symbol.
pub(crate) fn vasp_symbol(raw: &str) -> String {
    let base = raw.trim().split('_').next().unwrap_or(raw).trim();
    symbol(base)
}

fn is_known_element(s: &str) -> bool {
    let norm = vasp_symbol(s);
    norm == "H" || elements::TABLE.iter().any(|e| e.0 == norm)
}

#[derive(Clone)]
pub(crate) struct PoscarHeader {
    pub(crate) basis: [[f64; 3]; 3],
    pub(crate) cell: [f64; 6],
    pub(crate) scale_cart: [f64; 3],
    pub(crate) symbols: Vec<String>,
}

/// Parses a 3-float vector from a line.
pub(crate) fn parse_vec3_f64(line: &str) -> Option<[f64; 3]> {
    let mut it = line.split_whitespace();
    let x = parse_f64(it.next()?)?;
    let y = parse_f64(it.next()?)?;
    let z = parse_f64(it.next()?)?;
    Some([x, y, z])
}

/// Parses the 6- or 7-line VASP lattice + species + counts header (shared by POSCAR, CONTCAR, XDATCAR).
/// Returns `(header, next_line_after_counts)` if a lookahead line was already consumed (none here).
pub(crate) fn parse_poscar_header<R: BufRead>(
    reader: &mut R,
    raw: &mut Vec<u8>,
) -> Option<PoscarHeader> {
    let comment = read_lossy_line(reader, raw)?;
    parse_poscar_header_with_comment(&comment, reader, raw)
}

/// Parses a VASP header when the first (comment) line has already been read.
pub(crate) fn parse_poscar_header_with_comment<R: BufRead>(
    comment: &str,
    reader: &mut R,
    raw: &mut Vec<u8>,
) -> Option<PoscarHeader> {
    // Line 2: universal scale factor (positive, negative target volume, or 3 anisotropic scales)
    let scale_line = read_lossy_line(reader, raw)?;
    let scale_vals: Vec<f64> = scale_line
        .split_whitespace()
        .map(parse_f64)
        .collect::<Option<Vec<_>>>()?;
    if scale_vals.is_empty() {
        return None;
    }

    // Lines 3..5: lattice basis vectors
    let va_raw = parse_vec3_f64(&read_lossy_line(reader, raw)?)?;
    let vb_raw = parse_vec3_f64(&read_lossy_line(reader, raw)?)?;
    let vc_raw = parse_vec3_f64(&read_lossy_line(reader, raw)?)?;

    let (basis, scale_cart) = if scale_vals.len() >= 3 {
        let sx = scale_vals[0];
        let sy = scale_vals[1];
        let sz = scale_vals[2];
        if sx <= 0.0 || sy <= 0.0 || sz <= 0.0 {
            return None;
        }
        let b = [
            [va_raw[0] * sx, va_raw[1] * sy, va_raw[2] * sz],
            [vb_raw[0] * sx, vb_raw[1] * sy, vb_raw[2] * sz],
            [vc_raw[0] * sx, vc_raw[1] * sy, vc_raw[2] * sz],
        ];
        (b, [sx, sy, sz])
    } else {
        let s = scale_vals[0];
        if s == 0.0 {
            return None;
        }
        let factor = if s > 0.0 {
            s
        } else {
            let cx = vb_raw[1] * vc_raw[2] - vb_raw[2] * vc_raw[1];
            let cy = vb_raw[2] * vc_raw[0] - vb_raw[0] * vc_raw[2];
            let cz = vb_raw[0] * vc_raw[1] - vb_raw[1] * vc_raw[0];
            let vol = (va_raw[0] * cx + va_raw[1] * cy + va_raw[2] * cz).abs();
            if vol <= 1e-12 {
                return None;
            }
            ((-s) / vol).cbrt()
        };
        let b = [
            [va_raw[0] * factor, va_raw[1] * factor, va_raw[2] * factor],
            [vb_raw[0] * factor, vb_raw[1] * factor, vb_raw[2] * factor],
            [vc_raw[0] * factor, vc_raw[1] * factor, vc_raw[2] * factor],
        ];
        (b, [factor, factor, factor])
    };

    let cell = cell_from_vectors(basis[0], basis[1], basis[2])?;

    // Line 6: VASP 5+ species symbols OR VASP 4 integer counts
    let line6 = read_lossy_line(reader, raw)?;
    let toks6: Vec<&str> = line6.split_whitespace().collect();
    if toks6.is_empty() {
        return None;
    }

    let (species, counts): (Vec<String>, Vec<usize>) =
        if let Some(c4) = toks6.iter().map(|t| t.parse::<usize>().ok()).collect::<Option<Vec<_>>>() {
            // VASP 4: infer species from comment line if count matches valid elements
            let comment_syms: Vec<String> = comment
                .split_whitespace()
                .filter(|t| is_known_element(t))
                .map(vasp_symbol)
                .collect();
            let sp = if comment_syms.len() == c4.len() {
                comment_syms
            } else {
                (0..c4.len()).map(|_| "X".to_string()).collect()
            };
            (sp, c4)
        } else {
            // VASP 5+: line 6 is species, line 7 is counts
            let line7 = read_lossy_line(reader, raw)?;
            let c5: Vec<usize> = line7
                .split_whitespace()
                .map(|t| t.parse::<usize>().ok())
                .collect::<Option<Vec<_>>>()?;
            if c5.len() != toks6.len() {
                return None;
            }
            (toks6.into_iter().map(vasp_symbol).collect(), c5)
        };

    let total: usize = counts.iter().try_fold(0usize, |acc, &c| acc.checked_add(c))?;
    if total == 0 {
        return None;
    }
    let mut symbols = Vec::with_capacity(total.min(65_536));
    for (sp, cnt) in species.into_iter().zip(counts) {
        for _ in 0..cnt {
            symbols.push(sp.clone());
        }
    }

    Some(PoscarHeader { basis, cell, scale_cart, symbols })
}

/// Converts a single VASP coordinate line into canonical Cartesian Å aligned with `header.cell`.
pub(crate) fn poscar_coord_to_canon(header: &PoscarHeader, v: [f64; 3], direct: bool) -> Option<[f32; 3]> {
    let frac = if direct {
        v
    } else {
        let scaled = [
            v[0] * header.scale_cart[0],
            v[1] * header.scale_cart[1],
            v[2] * header.scale_cart[2],
        ];
        cart_to_frac(header.basis[0], header.basis[1], header.basis[2], scaled)?
    };
    frac_to_canon(header.cell, frac)
}

/// Parses a POSCAR / CONTCAR / *.vasp file (stops cleanly after N atoms, ignoring trailing velocities).
pub(crate) fn poscar_first_frame<R: BufRead>(reader: &mut R) -> Option<Structure> {
    let mut raw = Vec::with_capacity(128);
    let hdr = parse_poscar_header(reader, &mut raw)?;

    // Optional "Selective dynamics" line followed by coordinate mode line ("Direct" / "Cartesian")
    let mut mode_line = read_lossy_line(reader, &mut raw)?;
    let first_ch = mode_line.trim_start().chars().next()?;
    if matches!(first_ch, 's' | 'S') {
        mode_line = read_lossy_line(reader, &mut raw)?;
    }
    let mode_ch = mode_line.trim_start().chars().next()?;
    let direct = match mode_ch {
        'd' | 'D' => true,
        'c' | 'C' | 'k' | 'K' => false,
        _ => return None,
    };

    let mut atoms = Vec::with_capacity(hdr.symbols.len());
    for sym in &hdr.symbols {
        let l = read_lossy_line(reader, &mut raw)?;
        let v = parse_vec3_f64(&l)?;
        let p = poscar_coord_to_canon(&hdr, v, direct)?;
        atoms.push(Atom { s: sym.clone(), p });
    }
    Some(Structure { atoms, bonds: vec![], cell: Some(hdr.cell) })
}

/// Streams only the first configuration of an XDATCAR file.
pub(crate) fn xdatcar_first_frame<R: BufRead>(reader: &mut R) -> Option<Structure> {
    let mut raw = Vec::with_capacity(128);
    let hdr = parse_poscar_header(reader, &mut raw)?;
    // Next line is "Direct configuration=   1" (or "Cartesian ..." or blank line in legacy XDATCAR)
    let mode_line = read_lossy_line(reader, &mut raw)?;
    let trimmed = mode_line.trim_start();
    let direct = if trimmed.is_empty() {
        true
    } else {
        !matches!(trimmed.chars().next(), Some('c' | 'C' | 'k' | 'K'))
    };
    let mut atoms = Vec::with_capacity(hdr.symbols.len());
    for sym in &hdr.symbols {
        let l = read_lossy_line(reader, &mut raw)?;
        let v = parse_vec3_f64(&l)?;
        let p = poscar_coord_to_canon(&hdr, v, direct)?;
        atoms.push(Atom { s: sym.clone(), p });
    }
    Some(Structure { atoms, bonds: vec![], cell: Some(hdr.cell) })
}

/// Extracts text inside `<tag ...>VALUE</tag>` from a single XML line.
pub(crate) fn xml_tag_text<'a>(line: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}");
    let start = line.find(&open)?;
    let after = &line[start + open.len()..];
    let gt = after.find('>')?;
    let content = &after[gt + 1..];
    let close = format!("</{tag}>");
    let end = content.find(&close)?;
    Some(content[..end].trim())
}

/// Extracts all `<c>...</c>` cell values from a `<rc>...</rc>` line.
pub(crate) fn xml_rc_cells(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(s) = rest.find("<c>") {
        let after = &rest[s + 3..];
        let Some(e) = after.find("</c>") else { break };
        out.push(after[..e].trim());
        rest = &after[e + 4..];
    }
    out
}

/// Streams `vasprun.xml` and returns the final structure (`finalpos`, or last `<calculation>`
/// structure for incomplete runs, falling back to `initialpos`).
pub(crate) fn vasprun_structure<R: BufRead>(reader: &mut R) -> Option<Structure> {
    let mut raw = Vec::with_capacity(256);
    let mut is_vasp_xml = false;
    let mut in_atominfo = false;
    let mut in_atoms_array = false;
    let mut symbols: Vec<String> = Vec::new();

    #[derive(Clone, Copy, PartialEq)]
    enum StructSlot {
        None,
        Initial,
        Calc,
        Final,
    }
    let mut slot = StructSlot::None;
    let mut in_basis = false;
    let mut in_positions = false;
    let mut cur_basis: Vec<[f64; 3]> = Vec::with_capacity(3);
    let mut cur_pos: Vec<[f64; 3]> = Vec::new();

    let mut initial_struct: Option<([f64; 6], Vec<[f64; 3]>)> = None;
    let mut last_calc_struct: Option<([f64; 6], Vec<[f64; 3]>)> = None;
    let mut final_struct: Option<([f64; 6], Vec<[f64; 3]>)> = None;

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let t = line.trim();
        if !is_vasp_xml && (t.contains("<modeling>") || t.contains("<atominfo>")) {
            is_vasp_xml = true;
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
                    let cells = xml_rc_cells(t);
                    if let Some(el) = cells.first() {
                        symbols.push(vasp_symbol(el));
                    }
                }
            }
            continue;
        }

        if t.starts_with("<structure") {
            if t.contains("name=\"primitive_cell\"") {
                slot = StructSlot::None;
            } else if t.contains("name=\"initialpos\"") {
                slot = StructSlot::Initial;
            } else if t.contains("name=\"finalpos\"") {
                slot = StructSlot::Final;
            } else {
                slot = StructSlot::Calc;
            }
            cur_basis.clear();
            cur_pos.clear();
            in_basis = false;
            in_positions = false;
            continue;
        }
        if slot != StructSlot::None {
            if t.contains("</structure>") {
                if cur_basis.len() == 3 && !cur_pos.is_empty() {
                    if let Some(cell) = cell_from_vectors(cur_basis[0], cur_basis[1], cur_basis[2]) {
                        let data = (cell, std::mem::take(&mut cur_pos));
                        match slot {
                            StructSlot::Initial => initial_struct = Some(data),
                            StructSlot::Calc => last_calc_struct = Some(data),
                            StructSlot::Final => final_struct = Some(data),
                            StructSlot::None => {}
                        }
                    }
                }
                slot = StructSlot::None;
                in_basis = false;
                in_positions = false;
            } else if t.contains("<varray") && t.contains("name=\"basis\"") {
                in_basis = true;
                in_positions = false;
            } else if t.contains("<varray") && t.contains("name=\"positions\"") {
                in_positions = true;
                in_basis = false;
            } else if t.contains("</varray>") {
                in_basis = false;
                in_positions = false;
            } else if (in_basis || in_positions) && t.contains("<v>") {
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
        }
    }

    if !is_vasp_xml || symbols.is_empty() {
        return None;
    }
    let (cell, fracs) = final_struct.or(last_calc_struct).or(initial_struct)?;
    if fracs.len() != symbols.len() {
        return None;
    }
    let mut atoms = Vec::with_capacity(symbols.len());
    for (sym, f) in symbols.into_iter().zip(fracs) {
        atoms.push(Atom { s: sym, p: frac_to_canon(cell, f)? });
    }
    Some(Structure { atoms, bonds: vec![], cell: Some(cell) })
}

#[cfg(test)]
pub(crate) fn poscar(text: &str) -> Option<Structure> {
    let mut cur = Cursor::new(text.as_bytes());
    poscar_first_frame(&mut cur)
}

#[cfg(test)]
pub(crate) fn xdatcar(text: &str) -> Option<Structure> {
    let mut cur = Cursor::new(text.as_bytes());
    xdatcar_first_frame(&mut cur)
}

#[cfg(test)]
pub(crate) fn vasprun(text: &str) -> Option<Structure> {
    let mut cur = Cursor::new(text.as_bytes());
    vasprun_structure(&mut cur)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::{len, sub};
    use crate::io::formats;
    use std::path::Path;

    #[test]
    fn vasp_real_fixtures_poscar_contcar_xdatcar_and_vasprun() {
        let p = formats::open(Path::new("tests/vasp_6_imine/POSCAR")).unwrap();
        let c = formats::open(Path::new("tests/vasp_6_imine/CONTCAR")).unwrap();
        let x = formats::open(Path::new("tests/vasp_6_imine/XDATCAR")).unwrap();
        let v = formats::open(Path::new("tests/vasp_6_imine/vasprun.xml")).unwrap();

        for s in [&p, &c, &x, &v] {
            assert_eq!(s.atoms.len(), 5);
            let syms: Vec<&str> = s.atoms.iter().map(|a| a.s.as_str()).collect();
            assert_eq!(syms, vec!["C", "N", "H", "H", "H"]);
            let cell = s.cell.expect("VASP structure must have unit cell");
            assert!((cell[0] - 10.0).abs() < 1e-4);
            assert!((cell[1] - 10.0).abs() < 1e-4);
            assert!((cell[2] - 10.0).abs() < 1e-4);
            assert!((cell[3] - 90.0).abs() < 1e-4);
        }

        // POSCAR atom 0: (0.5230358, 0.5130951, 0.4425419) * 10 A
        assert!((p.atoms[0].p[0] - 5.230358).abs() < 1e-4);
        assert!((p.atoms[0].p[1] - 5.130951).abs() < 1e-4);
        assert!((p.atoms[0].p[2] - 4.425419).abs() < 1e-4);
        // CONTCAR & vasprun.xml finalpos share the same final z on atom 4 (6.308793 A)
        assert!((c.atoms[4].p[2] - 6.308793).abs() < 1e-4);
        assert!((v.atoms[4].p[2] - 6.308793).abs() < 1e-4);
        // C=N bond length in CH2=NH is ~1.27 A
        let cn = len(sub(p.atoms[0].p, p.atoms[1].p));
        assert!((1.20..=1.35).contains(&cn), "unexpected C=N bond length {cn}");
    }

    #[test]
    fn poscar_variants_volume_scale_selective_cartesian_pseudopot_and_vasp4() {
        // 1. Negative target volume (-64.0 A^3 -> cubic 4x4x4 A), Selective dynamics, pseudopot suffixes, Cartesian
        let text = "\
Iron oxide test
  -64.0
  2.0  0.0  0.0
  0.0  2.0  0.0
  0.0  0.0  2.0
  Fe_pv  O_s
  1      1
Selective dynamics
Cartesian
  0.0  0.0  0.0  F F F
  1.0  0.0  0.0  T T T
";
        let s = poscar(text).unwrap();
        assert_eq!(s.atoms.len(), 2);
        assert_eq!(s.atoms[0].s, "Fe");
        assert_eq!(s.atoms[1].s, "O");
        let cell = s.cell.unwrap();
        assert!((cell[0] - 4.0).abs() < 1e-4);
        // Cartesian (1.0, 0, 0) scaled by factor = (64 / 8)^(1/3) = 2.0 -> (2.0, 0, 0)
        assert!((s.atoms[1].p[0] - 2.0).abs() < 1e-4);

        // 2. Rotated hexagonal lattice (gamma = 120 deg) with Direct & Cartesian alignment
        let hex_direct = "\
Hexagonal rotated
  1.0
  1.5  -2.59807621135  0.0
  1.5   2.59807621135  0.0
  0.0   0.0            5.0
  C
  2
Direct
  0.0  0.0  0.0
  0.3333333333  0.6666666667  0.0
";
        let sh = poscar(hex_direct).unwrap();
        let cell_h = sh.cell.unwrap();
        assert!((cell_h[0] - 3.0).abs() < 1e-3);
        assert!((cell_h[1] - 3.0).abs() < 1e-3);
        assert!((cell_h[5] - 120.0).abs() < 1e-2);
        // Distance between (0,0,0) and (1/3, 2/3, 0) in hexagonal a=3, gamma=120 is a/sqrt(3) = sqrt(3) A
        let d = len(sub(sh.atoms[0].p, sh.atoms[1].p));
        assert!((d - 3.0f32.sqrt()).abs() < 1e-3, "hexagonal bond distance {d}");

        // 3. VASP 4 without species line (species inferred from comment line) + 3-component scaling
        let vasp4 = "\
Si O
  2.0 3.0 4.0
  1.0 0.0 0.0
  0.0 1.0 0.0
  0.0 0.0 1.0
  1 1
Direct
  0.0 0.0 0.0
  0.5 0.5 0.5
";
        let s4 = poscar(vasp4).unwrap();
        assert_eq!(s4.atoms[0].s, "Si");
        assert_eq!(s4.atoms[1].s, "O");
        let c4 = s4.cell.unwrap();
        assert!((c4[0] - 2.0).abs() < 1e-4 && (c4[1] - 3.0).abs() < 1e-4 && (c4[2] - 4.0).abs() < 1e-4);

        // 4. Filename detection handles prefixed/suffixed VASP files
        assert_eq!(formats::format_id(Path::new("/tmp/POSCAR")), "poscar");
        assert_eq!(formats::format_id(Path::new("/tmp/POSCAR.opt")), "poscar");
        assert_eq!(formats::format_id(Path::new("/tmp/CONTCAR_02")), "contcar");
        assert_eq!(formats::format_id(Path::new("/tmp/XDATCAR-md")), "xdatcar");
        assert_eq!(formats::format_id(Path::new("/tmp/slab.vasp")), "vasp");
    }
}
