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
    let Ok(file) = std::fs::File::open(path) else {
        return 0;
    };
    let mut reader = std::io::BufReader::with_capacity(64 * 1024, file);
    count_mol_records_reader(&mut reader, None)
}

pub(crate) fn count_mol_records_up_to(path: &std::path::Path, limit: usize) -> usize {
    let Ok(file) = std::fs::File::open(path) else {
        return 0;
    };
    let mut reader = std::io::BufReader::with_capacity(64 * 1024, file);
    count_mol_records_reader(&mut reader, Some(limit))
}

pub(crate) fn count_mol_records_reader<R: std::io::BufRead>(
    reader: &mut R,
    limit: Option<usize>,
) -> usize {
    let mut raw = Vec::with_capacity(256);
    let mut ctabs = 0usize;
    let mut just_closed_v30 = false;
    let mut saw_sep = false;
    let mut records_by_sep = 0usize;
    let mut content_after_sep = false;

    loop {
        raw.clear();
        let Ok(n) = reader.read_until(b'\n', &mut raw) else {
            break;
        };
        if n == 0 {
            break;
        }
        let line = String::from_utf8_lossy(&raw);
        let t = line.trim();
        match t {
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
        if t == "$$$$" {
            records_by_sep += 1;
            saw_sep = true;
            content_after_sep = false;
        } else if saw_sep && !t.is_empty() {
            content_after_sep = true;
        }
        let current = ctabs.max(records_by_sep + usize::from(content_after_sep));
        if let Some(lim) = limit
            && current >= lim
        {
            return current;
        }
    }
    ctabs.max(records_by_sep + usize::from(content_after_sep))
}

