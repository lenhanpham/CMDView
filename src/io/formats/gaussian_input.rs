//! Gaussian input (`.com`, `.gjf`, `.inp`, `.gau`) coordinate parser.
//!
//! Reads the Cartesian molecule specification block for 3D visualization while
//! stopping cleanly before post-coordinate sections (`ModRedundant`, connectivity,
//! custom basis/ECP blocks, solvent blocks, or `--Link1--` continuation jobs).

use super::Structure;
use crate::chem::{symbol, Atom};
use crate::io::cell::cell_from_vectors;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    BeforeRoute,
    InRoute,
    InTitle,
    ChargeMult,
    Atoms,
}

pub(crate) fn gaussian_input(text: &str) -> Option<Structure> {
    let mut step_lines: Vec<&str> = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if is_link1_separator(trimmed) {
            if let Some(s) = parse_job_step(&step_lines) {
                return Some(s);
            }
            step_lines.clear();
        } else {
            step_lines.push(line);
        }
    }
    parse_job_step(&step_lines)
}

fn is_link1_separator(trimmed: &str) -> bool {
    trimmed.len() >= 9 && trimmed[..9].eq_ignore_ascii_case("--link1--")
}

fn parse_job_step(lines: &[&str]) -> Option<Structure> {
    let mut phase = Phase::BeforeRoute;
    let mut saw_title_line = false;
    let mut atoms: Vec<Atom> = Vec::new();
    let mut tv_vecs: Vec<[f64; 3]> = Vec::new();

    for &raw_line in lines {
        let trimmed = raw_line.trim();
        match phase {
            Phase::BeforeRoute => {
                if trimmed.is_empty() || trimmed.starts_with('!') || trimmed.starts_with('%') {
                    continue;
                }
                if trimmed.starts_with('#') {
                    phase = Phase::InRoute;
                } else {
                    return None;
                }
            }
            Phase::InRoute => {
                if trimmed.is_empty() {
                    phase = Phase::InTitle;
                }
            }
            Phase::InTitle => {
                if trimmed.is_empty() {
                    if saw_title_line {
                        phase = Phase::ChargeMult;
                    }
                } else {
                    saw_title_line = true;
                }
            }
            Phase::ChargeMult => {
                if trimmed.starts_with('!') {
                    continue;
                }
                if trimmed.is_empty() {
                    return None;
                }
                let code = strip_inline_comment(trimmed);
                if !is_charge_mult_line(code) {
                    return None;
                }
                phase = Phase::Atoms;
            }
            Phase::Atoms => {
                // Blank line strictly terminates the molecule specification block;
                // ignore any trailing ModRedundant, connectivity, or basis keywords.
                if trimmed.is_empty() {
                    break;
                }
                if trimmed.starts_with('!') {
                    continue;
                }
                let code = strip_inline_comment(trimmed);
                match parse_atom_or_tv_line(code)? {
                    ParsedEntry::Atom(a) => atoms.push(a),
                    ParsedEntry::Tv(v) => tv_vecs.push(v),
                    ParsedEntry::Dummy => {}
                }
            }
        }
    }

    if atoms.is_empty() {
        return None;
    }
    let cell = if tv_vecs.len() == 3 {
        cell_from_vectors(tv_vecs[0], tv_vecs[1], tv_vecs[2])
    } else {
        None
    };
    Some(Structure {
        atoms,
        bonds: Vec::new(),
        cell,
    })
}

fn strip_inline_comment(s: &str) -> &str {
    s.split('!').next().unwrap_or(s).trim()
}

fn is_charge_mult_line(s: &str) -> bool {
    let mut count = 0usize;
    for (idx, tok) in s
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .enumerate()
    {
        let Ok(val) = tok.parse::<i32>() else {
            return false;
        };
        if !idx.is_multiple_of(2) && val == 0 {
            return false;
        }
        count += 1;
    }
    count >= 2 && count.is_multiple_of(2)
}

enum ParsedEntry {
    Atom(Atom),
    Tv([f64; 3]),
    Dummy,
}

fn parse_atom_or_tv_line(line: &str) -> Option<ParsedEntry> {
    let cleaned = strip_parenthesized(line);
    let tokens: Vec<&str> = cleaned
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.len() < 4 {
        return None;
    }

    let raw_label = tokens[0];
    let base = raw_label.split(['-', '_']).next().unwrap_or(raw_label);
    if base.is_empty() {
        return None;
    }

    let coords = if tokens.len() >= 5
        && !tokens[1].contains('.')
        && tokens[1].parse::<i32>().is_ok()
        && let (Some(x), Some(y), Some(z)) = (
            parse_gau_float(tokens[2]),
            parse_gau_float(tokens[3]),
            parse_gau_float(tokens[4]),
        )
    {
        [x, y, z]
    } else if let (Some(x), Some(y), Some(z)) = (
        parse_gau_float(tokens[1]),
        parse_gau_float(tokens[2]),
        parse_gau_float(tokens[3]),
    ) {
        [x, y, z]
    } else {
        return None;
    };

    if base.eq_ignore_ascii_case("Tv") {
        return Some(ParsedEntry::Tv([
            coords[0] as f64,
            coords[1] as f64,
            coords[2] as f64,
        ]));
    }
    if base.eq_ignore_ascii_case("X") || base.eq_ignore_ascii_case("Bq") || base == "0" {
        return Some(ParsedEntry::Dummy);
    }

    let sym = symbol(base);
    if sym.is_empty() {
        return None;
    }
    Some(ParsedEntry::Atom(Atom { s: sym, p: coords }))
}

fn strip_parenthesized(line: &str) -> String {
    if !line.contains('(') {
        return line.to_string();
    }
    let mut out = String::with_capacity(line.len());
    let mut depth = 0usize;
    for ch in line.chars() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out
}

fn parse_gau_float(s: &str) -> Option<f32> {
    let val = if s.contains(['D', 'd']) {
        s.replace(['D', 'd'], "E").parse::<f32>().ok()?
    } else {
        s.parse::<f32>().ok()?
    };
    val.is_finite().then_some(val)
}
