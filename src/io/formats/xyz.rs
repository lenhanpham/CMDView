//! Parser định dạng XYZ / extended-XYZ (chỉ đọc khung hình đầu tiên theo luồng).

use super::{atom, words, Structure};
use crate::io::cell::parse_extxyz_lattice;
use crate::io::text::read_lossy_line;
use std::io::BufRead;
#[cfg(test)]
use std::io::Cursor;

pub(crate) fn xyz_first_frame<R: BufRead>(reader: &mut R) -> Option<Structure> {
    let mut raw = Vec::new();
    let first = loop {
        let line = read_lossy_line(reader, &mut raw)?;
        if !line.trim().is_empty() {
            break line;
        }
    };
    let n: usize = first.trim().parse().ok()?;
    if n == 0 {
        return None;
    }
    let comment = read_lossy_line(reader, &mut raw)?;
    let cell = parse_extxyz_lattice(&comment);
    let mut atoms = Vec::with_capacity(n);
    for _ in 0..n {
        let l = read_lossy_line(reader, &mut raw)?;
        let a = match words(&l)[..] {
            [s, x, y, z, ..] => atom(s, x, y, z)?,
            _ => return None,
        };
        atoms.push(a);
    }
    Some(Structure { atoms, bonds: vec![], cell })
}

#[cfg(test)]
pub(crate) fn xyz(text: &str) -> Option<Structure> {
    let mut cur = Cursor::new(text.as_bytes());
    xyz_first_frame(&mut cur)
}
