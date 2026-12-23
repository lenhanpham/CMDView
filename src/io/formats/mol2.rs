//! Parser định dạng Tripos MOL2.

use super::{atom, words, Structure};

/// Chỉ đọc phân tử đầu tiên
pub(crate) fn mol2(text: &str) -> Option<Structure> {
    let (mut atoms, mut bonds, mut section, mut molecules) = (vec![], vec![], "", 0);
    for l in text.lines() {
        if let Some(name) = l.trim().strip_prefix("@<TRIPOS>") {
            section = name;
            molecules += (name == "MOLECULE") as u32;
            if molecules > 1 { break; }
            continue;
        }
        let w = words(l);
        if section == "ATOM" && w.len() >= 6 {
            atoms.push(atom(w[5].split('.').next()?, w[2], w[3], w[4])?);
        } else if section == "BOND" && w.len() >= 4 && w[3] != "nc" {
            let index = |t: &str| t.parse::<usize>().ok()?.checked_sub(1);
            let order = match w[3] { "2" => 2, "3" => 3, "ar" => 4, _ => 1 };
            bonds.push((index(w[1])?, index(w[2])?, order));
        }
    }
    Some(Structure { atoms, bonds, cell: None })
}

