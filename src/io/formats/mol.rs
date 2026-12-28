//! Parser định dạng MOL / SDF (V2000 và V3000).

use super::{atom, words, Structure};

pub(crate) fn mol(text: &str) -> Option<Structure> {
    let lines: Vec<&str> = text.lines().collect();
    let counts = lines.get(3)?;
    let (mut atoms, mut bonds) = (vec![], vec![]);
    let order = |t: &str| match t.trim() { "2" => 2, "3" => 3, "4" => 4, _ => 1 };
    let index = |t: &str| t.trim().parse::<usize>().ok()?.checked_sub(1);
    if counts.contains("V3000") {
        let mut block = "";
        for l in lines.iter().filter_map(|l| l.strip_prefix("M  V30 ")) {
            let w = words(l);
            match w[..] {
                ["BEGIN", b, ..] => block = b,
                ["END", ..] => block = "",
                [_, s, x, y, z, ..] if block == "ATOM" => atoms.push(atom(s, x, y, z)?),
                [_, t, a, b, ..] if block == "BOND" => bonds.push((index(a)?, index(b)?, order(t))),
                _ => {}
            }
        }
    } else {
        let na: usize = counts.get(0..3)?.trim().parse().ok()?;
        let nb: usize = counts.get(3..6)?.trim().parse().ok()?;
        for l in lines.get(4..4 + na)? {
            let w = words(l);
            atoms.push(atom(w.get(3)?, w[0], w[1], w[2])?);
        }
        for l in lines.get(4 + na..4 + na + nb)? {
            bonds.push((index(l.get(0..3)?)?, index(l.get(3..6)?)?, order(l.get(6..9)?)));
        }
    }
    Some(Structure { atoms, bonds, cell: None })
}

pub(crate) fn count_mol_records(path: &std::path::Path) -> usize {
    let Ok(bytes) = std::fs::read(path) else {
        return 0;
    };
    let text = String::from_utf8_lossy(&bytes);
    let mut ctabs = 0usize;
    let mut just_closed_v30 = false;
    for l in text.lines() {
        match l.trim() {
            "M  V30 END CTAB" => {
                ctabs += 1;
                just_closed_v30 = true;
            }
            "M  END" => {
                if just_closed_v30 {
                    just_closed_v30 = false;
                } else {
                    ctabs += 1;
                }
            }
            "" => {}
            _ => just_closed_v30 = false,
        }
    }
    if ctabs >= 2 {
        return ctabs;
    }
    let mut saw_sep = false;
    let mut records_by_sep = 0usize;
    for l in text.lines() {
        let t = l.trim();
        if t == "$$$$" {
            records_by_sep += 1;
            saw_sep = true;
        } else if saw_sep && !t.is_empty() {
            return records_by_sep + 1;
        }
    }
    ctabs.max(records_by_sep)
}

