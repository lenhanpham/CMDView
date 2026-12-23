//! Parser định dạng PDB / ENT (khung hình đầu tiên + trích xuất nguyên tố dùng chung với quỹ đạo).

use super::{atom, Structure};
use crate::chem::{symbol, Atom};
use crate::io::cell::parse_cryst1;
use crate::io::text::read_lossy_line;
use std::io::BufRead;
#[cfg(test)]
use std::io::Cursor;

pub(crate) fn pdb_line_is_atom(line: &[u8]) -> bool {
    if !(line.starts_with(b"ATOM") || line.starts_with(b"HETATM")) {
        return false;
    }
    matches!(line.get(16), None | Some(b' ' | b'A' | b'1'))
}

pub(crate) fn parse_pdb_symbol(l: &str) -> Option<String> {
    let mut name = l.get(76..78).unwrap_or("").trim().to_string();
    if name.is_empty() {
        // Thiếu cột nguyên tố: suy từ tên nguyên tử (cột 13-16)
        let field = l.get(12..16)?;
        let letters: String = field.chars().filter(|c| c.is_ascii_alphabetic()).collect();
        let two = !field.starts_with(' ')
            && !field.starts_with(|c: char| c.is_ascii_digit())
            && !field.starts_with('H');
        name = letters.chars().take(if two { 2 } else { 1 }).collect();
    }
    Some(symbol(&name))
}

fn parse_pdb_atom_line(l: &str) -> Option<Atom> {
    if !pdb_line_is_atom(l.as_bytes()) {
        return None;
    }
    let sym = parse_pdb_symbol(l)?;
    atom(&sym, l.get(30..38)?, l.get(38..46)?, l.get(46..54)?)
}

/// Chỉ đọc model/frame đầu tiên; liên kết được suy ra từ khoảng cách
pub(crate) fn pdb_first_frame<R: BufRead>(reader: &mut R) -> Option<Structure> {
    let mut raw = Vec::new();
    let mut atoms = vec![];
    let mut cell = None;
    while let Some(l) = read_lossy_line(reader, &mut raw) {
        if l.starts_with("ENDMDL") || (l.trim() == "END" && !atoms.is_empty()) {
            break;
        }
        if l.starts_with("CRYST1") && cell.is_none() {
            cell = parse_cryst1(&l);
            continue;
        }
        if !(l.starts_with("ATOM") || l.starts_with("HETATM")) {
            continue;
        }
        if !matches!(l.get(16..17), Some(" " | "A" | "1") | None) {
            continue;
        }
        atoms.push(parse_pdb_atom_line(&l)?);
    }
    (!atoms.is_empty()).then_some(Structure { atoms, bonds: vec![], cell })
}

#[cfg(test)]
pub(crate) fn pdb(text: &str) -> Option<Structure> {
    let mut cur = Cursor::new(text.as_bytes());
    pdb_first_frame(&mut cur)
}
