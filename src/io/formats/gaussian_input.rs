//! Gaussian input (`.com`, `.gjf`, `.inp`, `.gau`) coordinate parser and in-place coordinate splicer.
//!
//! Reads the Cartesian molecule specification block for 3D visualization while
//! stopping cleanly before post-coordinate sections (`ModRedundant`, connectivity,
//! custom basis/ECP blocks, solvent blocks, or `--Link1--` continuation jobs),
//! and supports replacing only the coordinate block while preserving all
//! non-coordinate job instructions verbatim.

use super::Structure;
use crate::chem::{symbol, Atom};
use crate::io::cell::cell_from_vectors;
use std::fmt::Write as _;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    BeforeRoute,
    InRoute,
    InTitle,
    ChargeMult,
    Atoms,
}

#[derive(Clone, Copy)]
struct LineSlice<'a> {
    start: usize,
    end_no_nl: usize,
    next_start: usize,
    text: &'a str,
}

enum BlockLine<'a> {
    Atom {
        line: LineSlice<'a>,
        sym: String,
        orig_coords: [f32; 3],
        coords_span: (usize, usize),
    },
    Tv {
        raw_with_nl: &'a str,
        vec: [f64; 3],
    },
    Other(&'a str),
}

struct CoordBlock<'a> {
    block_start: usize,
    block_end: usize,
    entries: Vec<BlockLine<'a>>,
    atom_count: usize,
}

pub(crate) fn gaussian_input(text: &str) -> Option<Structure> {
    let block = locate_coord_block(text)?;
    let mut atoms = Vec::with_capacity(block.atom_count);
    let mut tv_vecs = Vec::new();
    for entry in block.entries {
        match entry {
            BlockLine::Atom {
                sym, orig_coords, ..
            } => atoms.push(Atom {
                s: sym,
                p: orig_coords,
            }),
            BlockLine::Tv { vec, .. } => tv_vecs.push(vec),
            BlockLine::Other(_) => {}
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

/// Replace only the Cartesian coordinates inside `original_text`, preserving all
/// non-coordinate job sections (`%chk`/Link-0 directives, `#` route keywords, title,
/// charge & multiplicity, per-atom freeze flags/modifiers/layers, `ModRedundant`,
/// connectivity/basis blocks, `--Link1--` continuation jobs, and CRLF/LF line endings).
pub(crate) fn replace_coordinates(
    original_text: &str,
    atoms: &[Atom],
    origin: [f32; 3],
) -> Option<String> {
    if atoms.is_empty() {
        return None;
    }
    let block = locate_coord_block(original_text)?;
    let nl = if original_text.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };

    let same_elements = atoms.len() == block.atom_count
        && block
            .entries
            .iter()
            .filter_map(|e| match e {
                BlockLine::Atom { sym, .. } => Some(sym.as_str()),
                _ => None,
            })
            .eq(atoms.iter().map(|a| a.s.as_str()));

    let mut new_coords = String::with_capacity(atoms.len() * 56);
    if same_elements {
        let mut atom_idx = 0usize;
        for entry in &block.entries {
            match entry {
                BlockLine::Other(raw) | BlockLine::Tv { raw_with_nl: raw, .. } => {
                    new_coords.push_str(raw);
                    if !raw.ends_with('\n') {
                        new_coords.push_str(nl);
                    }
                }
                BlockLine::Atom {
                    line,
                    orig_coords,
                    coords_span,
                    ..
                } => {
                    let a = &atoms[atom_idx];
                    atom_idx += 1;
                    let wp = [
                        a.p[0] + origin[0],
                        a.p[1] + origin[1],
                        a.p[2] + origin[2],
                    ];
                    let line_nl = &original_text[line.end_no_nl..line.next_start];
                    let eff_nl = if line_nl.is_empty() { nl } else { line_nl };
                    let unchanged = (0..3).all(|k| {
                        let tol = 2e-6_f32.max(orig_coords[k].abs() * 2.5e-7);
                        (wp[k] - orig_coords[k]).abs() <= tol
                    });
                    if unchanged {
                        new_coords.push_str(line.text);
                        new_coords.push_str(eff_nl);
                    } else {
                        new_coords.push_str(&line.text[..coords_span.0]);
                        let _ = write!(
                            new_coords,
                            "{:14.8} {:14.8} {:14.8}",
                            wp[0], wp[1], wp[2]
                        );
                        new_coords.push_str(&line.text[coords_span.1..]);
                        new_coords.push_str(eff_nl);
                    }
                }
            }
        }
    } else {
        for a in atoms {
            let wp = [
                a.p[0] + origin[0],
                a.p[1] + origin[1],
                a.p[2] + origin[2],
            ];
            let _ = writeln!(
                new_coords,
                "{:<4} {:14.8} {:14.8} {:14.8}\r",
                a.s, wp[0], wp[1], wp[2]
            );
            if nl == "\n" {
                // Trim the `\r` just before `\n` when the source file uses LF
                let len = new_coords.len();
                new_coords.remove(len - 2);
            }
        }
        for entry in &block.entries {
            if let BlockLine::Tv { raw_with_nl, .. } = entry {
                new_coords.push_str(raw_with_nl);
                if !raw_with_nl.ends_with('\n') {
                    new_coords.push_str(nl);
                }
            }
        }
    }

    let tail = &original_text[block.block_end..];
    let mut out = String::with_capacity(original_text.len() + 128);
    out.push_str(&original_text[..block.block_start]);
    out.push_str(&new_coords);
    if tail.is_empty() {
        out.push_str(nl);
    } else {
        out.push_str(tail);
    }
    Some(out)
}

/// Count how many `--Link1--` job steps contain an explicit Cartesian coordinate block.
pub(crate) fn count_coordinate_blocks(src: &str) -> usize {
    let all_lines = lines_with_offsets(src);
    let mut count = 0usize;
    let mut step_start = 0usize;
    for (i, line) in all_lines.iter().enumerate() {
        if is_link1_separator(line.text.trim()) {
            if locate_step_coord_block(src, &all_lines[step_start..i]).is_some() {
                count += 1;
            }
            step_start = i + 1;
        }
    }
    if locate_step_coord_block(src, &all_lines[step_start..]).is_some() {
        count += 1;
    }
    count
}

fn lines_with_offsets(src: &str) -> Vec<LineSlice<'_>> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let rel_nl = src[pos..].find('\n');
        let (end_with_nl, nl_pos) = match rel_nl {
            Some(off) => (pos + off + 1, pos + off),
            None => (bytes.len(), bytes.len()),
        };
        let end_no_nl = if nl_pos > pos && bytes[nl_pos - 1] == b'\r' {
            nl_pos - 1
        } else {
            nl_pos
        };
        out.push(LineSlice {
            start: pos,
            end_no_nl,
            next_start: end_with_nl,
            text: &src[pos..end_no_nl],
        });
        pos = end_with_nl;
    }
    out
}

fn locate_coord_block(src: &str) -> Option<CoordBlock<'_>> {
    let all_lines = lines_with_offsets(src);
    let mut step_start = 0usize;
    for (i, line) in all_lines.iter().enumerate() {
        if is_link1_separator(line.text.trim()) {
            if let Some(block) = locate_step_coord_block(src, &all_lines[step_start..i]) {
                return Some(block);
            }
            step_start = i + 1;
        }
    }
    locate_step_coord_block(src, &all_lines[step_start..])
}

fn is_link1_separator(trimmed: &str) -> bool {
    trimmed
        .get(..9)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("--link1--"))
}

fn locate_step_coord_block<'a>(
    src: &'a str,
    lines: &[LineSlice<'a>],
) -> Option<CoordBlock<'a>> {
    let mut phase = Phase::BeforeRoute;
    let mut saw_title_line = false;
    let mut block_start = 0usize;
    let mut block_end = 0usize;
    let mut entries: Vec<BlockLine<'a>> = Vec::new();
    let mut atom_count = 0usize;

    for &line in lines {
        let trimmed = line.text.trim();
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
                block_start = line.next_start;
                block_end = line.next_start;
                phase = Phase::Atoms;
            }
            Phase::Atoms => {
                // Blank line strictly terminates the molecule specification block;
                // ignore any trailing ModRedundant, connectivity, or basis keywords.
                if trimmed.is_empty() {
                    block_end = line.start;
                    break;
                }
                block_end = line.next_start;
                if trimmed.starts_with('!') {
                    entries.push(BlockLine::Other(&src[line.start..line.next_start]));
                    continue;
                }
                match parse_line_detailed(line.text)? {
                    DetailedEntry::Atom {
                        sym,
                        coords,
                        coords_span,
                    } => {
                        atom_count += 1;
                        entries.push(BlockLine::Atom {
                            line,
                            sym,
                            orig_coords: coords,
                            coords_span,
                        });
                    }
                    DetailedEntry::Tv(vec) => {
                        entries.push(BlockLine::Tv {
                            raw_with_nl: &src[line.start..line.next_start],
                            vec,
                        });
                    }
                    DetailedEntry::Dummy => {
                        entries.push(BlockLine::Other(&src[line.start..line.next_start]));
                    }
                }
            }
        }
    }

    (atom_count > 0).then_some(CoordBlock {
        block_start,
        block_end,
        entries,
        atom_count,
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

enum DetailedEntry {
    Atom {
        sym: String,
        coords: [f32; 3],
        coords_span: (usize, usize),
    },
    Tv([f64; 3]),
    Dummy,
}

fn token_spans_outside_parens(code: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut depth = 0usize;
    let mut tok_start: Option<usize> = None;
    for (idx, ch) in code.char_indices() {
        match ch {
            '(' => {
                if depth == 0 && tok_start.is_none() {
                    tok_start = Some(idx);
                }
                depth += 1;
            }
            ')' => {
                depth = depth.saturating_sub(1);
            }
            c if depth == 0 && (c.is_ascii_whitespace() || c == ',') => {
                if let Some(s) = tok_start.take() {
                    spans.push((s, idx));
                }
            }
            _ => {
                if tok_start.is_none() {
                    tok_start = Some(idx);
                }
            }
        }
    }
    if let Some(s) = tok_start {
        spans.push((s, code.len()));
    }
    spans
}

fn parse_line_detailed(line: &str) -> Option<DetailedEntry> {
    let code = line.split('!').next().unwrap_or(line);
    let spans = token_spans_outside_parens(code);
    if spans.len() < 4 {
        return None;
    }

    let raw_label = &code[spans[0].0..spans[0].1];
    let before_paren = raw_label.split('(').next().unwrap_or(raw_label);
    let base = before_paren.split(['-', '_']).next().unwrap_or(before_paren);
    if base.is_empty() {
        return None;
    }

    let t1 = &code[spans[1].0..spans[1].1];
    let (coords, coords_span) = if spans.len() >= 5
        && !t1.contains('.')
        && t1.parse::<i32>().is_ok()
        && let (Some(x), Some(y), Some(z)) = (
            parse_gau_float(&code[spans[2].0..spans[2].1]),
            parse_gau_float(&code[spans[3].0..spans[3].1]),
            parse_gau_float(&code[spans[4].0..spans[4].1]),
        )
    {
        ([x, y, z], (spans[2].0, spans[4].1))
    } else if let (Some(x), Some(y), Some(z)) = (
        parse_gau_float(t1),
        parse_gau_float(&code[spans[2].0..spans[2].1]),
        parse_gau_float(&code[spans[3].0..spans[3].1]),
    ) {
        ([x, y, z], (spans[1].0, spans[3].1))
    } else {
        return None;
    };

    if base.eq_ignore_ascii_case("Tv") {
        return Some(DetailedEntry::Tv([
            coords[0] as f64,
            coords[1] as f64,
            coords[2] as f64,
        ]));
    }
    if base.eq_ignore_ascii_case("X") || base.eq_ignore_ascii_case("Bq") || base == "0" {
        return Some(DetailedEntry::Dummy);
    }

    let sym = symbol(base);
    if sym.is_empty() {
        return None;
    }
    Some(DetailedEntry::Atom {
        sym,
        coords,
        coords_span,
    })
}

fn parse_gau_float(s: &str) -> Option<f32> {
    let val = if s.contains(['D', 'd']) {
        s.replace(['D', 'd'], "E").parse::<f32>().ok()?
    } else {
        s.parse::<f32>().ok()?
    };
    val.is_finite().then_some(val)
}
