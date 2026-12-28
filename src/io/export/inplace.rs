//! Unified single-set detection and coordinate-only in-place file splicing.
//!
//! Enforces CMDView's file-saving data-preservation invariants:
//! 1. Only single-frame / single-coordinate-set coordinate or QM input files may be
//!    updated in place via `Save` (`Ctrl+S`), and only atomic coordinates are modified
//!    while all surrounding text, headers, tags, flags, and line endings are preserved.
//! 2. Multi-frame / multi-set coordinate or input files warn and route to `Save As`;
//!    non-coordinate / non-input files route directly to `Save As`.

use crate::chem::{symbol, Atom};
use crate::io::cell::{cart_to_frac, cell_vectors};
use crate::io::formats::{cif, format_id, gaussian_input, gro, mol, pdb, vasp};
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SaveTargetPolicy {
    /// Single-frame / single-set coordinate or QM input file: update coordinates only.
    InPlaceSingleSet,
    /// Multi-frame / multi-set coordinate or QM input file (or symmetry-expanded CIF):
    /// warn user and route to `Save As`.
    MultiSetWarnSaveAs,
    /// Non-coordinate & non-input file (`.log`, `.out`, `.fchk`, `.molden`, `.cube`, etc.)
    /// or unsaved structure: route directly to `Save As`.
    DirectSaveAs,
}

type ParsedCoordSpans = (String, [f32; 3], [(usize, usize); 3]);

#[derive(Clone, Copy)]
struct LineSlice<'a> {
    start: usize,
    end_no_nl: usize,
    next_start: usize,
    text: &'a str,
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

fn ws_token_spans(s: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in s.char_indices() {
        if ch.is_whitespace() {
            if let Some(st) = start.take() {
                spans.push((st, idx));
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(st) = start {
        spans.push((st, s.len()));
    }
    spans
}

#[inline]
fn world_pos(a: &Atom, origin: [f32; 3]) -> [f32; 3] {
    [a.p[0] + origin[0], a.p[1] + origin[1], a.p[2] + origin[2]]
}

#[inline]
fn unchanged_f32(wp: [f32; 3], orig: [f32; 3], min_tol: f32) -> bool {
    (0..3).all(|k| {
        let tol = min_tol.max(orig[k].abs() * 2.5e-7);
        (wp[k] - orig[k]).abs() <= tol
    })
}

/// Classify an opened file path into `InPlaceSingleSet`, `MultiSetWarnSaveAs`, or `DirectSaveAs`
/// using bounded streaming `BufReader` scans for trajectory-capable formats so multi-GB files
/// never allocate whole-file buffers.
pub(crate) fn classify_source_file(path: &Path, loaded_atom_count: usize) -> SaveTargetPolicy {
    use std::io::BufReader;

    let id = format_id(path);
    match id.as_str() {
        "xdatcar" => SaveTargetPolicy::MultiSetWarnSaveAs,
        "poscar" | "contcar" | "vasp" => {
            if std::fs::metadata(path).is_ok() {
                SaveTargetPolicy::InPlaceSingleSet
            } else {
                SaveTargetPolicy::DirectSaveAs
            }
        }
        "xyz" => {
            let Ok(file) = std::fs::File::open(path) else {
                return SaveTargetPolicy::DirectSaveAs;
            };
            let mut reader = BufReader::with_capacity(64 * 1024, file);
            classify_xyz_reader(&mut reader)
        }
        "pdb" | "ent" => {
            let Ok(file) = std::fs::File::open(path) else {
                return SaveTargetPolicy::DirectSaveAs;
            };
            let mut reader = BufReader::with_capacity(64 * 1024, file);
            classify_pdb_reader(&mut reader)
        }
        "gro" => {
            let Ok(file) = std::fs::File::open(path) else {
                return SaveTargetPolicy::DirectSaveAs;
            };
            let mut reader = BufReader::with_capacity(64 * 1024, file);
            classify_gro_reader(&mut reader)
        }
        "mol" | "sdf" => match mol::count_mol_records_up_to(path, 2) {
            0 => SaveTargetPolicy::DirectSaveAs,
            1 => SaveTargetPolicy::InPlaceSingleSet,
            _ => SaveTargetPolicy::MultiSetWarnSaveAs,
        },
        "mol2" => {
            let Ok(file) = std::fs::File::open(path) else {
                return SaveTargetPolicy::DirectSaveAs;
            };
            let mut reader = BufReader::with_capacity(64 * 1024, file);
            classify_mol2_reader(&mut reader)
        }
        "cif" | "mmcif" => {
            let Ok(bytes) = std::fs::read(path) else {
                return SaveTargetPolicy::DirectSaveAs;
            };
            classify_cif(&String::from_utf8_lossy(&bytes), loaded_atom_count)
        }
        "com" | "gjf" | "inp" | "gau" => {
            let Ok(bytes) = std::fs::read(path) else {
                return SaveTargetPolicy::DirectSaveAs;
            };
            match gaussian_input::count_coordinate_blocks(&String::from_utf8_lossy(&bytes)) {
                0 => SaveTargetPolicy::DirectSaveAs,
                1 => SaveTargetPolicy::InPlaceSingleSet,
                _ => SaveTargetPolicy::MultiSetWarnSaveAs,
            }
        }
        _ => SaveTargetPolicy::DirectSaveAs,
    }
}

pub(crate) type FileFingerprint = (u64, u128);

const FNV1A_128_OFFSET: u128 = 0x6c62272e07bb0142_62b821756295c58d;
const FNV1A_128_PRIME: u128 = 0x0000000001000000_000000000000013b;

pub(crate) fn fingerprint_bytes(bytes: &[u8]) -> FileFingerprint {
    let mut h = FNV1A_128_OFFSET;
    for &b in bytes {
        h ^= u128::from(b);
        h = h.wrapping_mul(FNV1A_128_PRIME);
    }
    (bytes.len() as u64, h)
}

pub(crate) fn fingerprint_reader<R: std::io::Read>(reader: &mut R) -> std::io::Result<FileFingerprint> {
    let mut buf = vec![0u8; 64 * 1024];
    let mut total_len = 0u64;
    let mut h = FNV1A_128_OFFSET;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total_len += n as u64;
        for &b in &buf[..n] {
            h ^= u128::from(b);
            h = h.wrapping_mul(FNV1A_128_PRIME);
        }
    }
    Ok((total_len, h))
}

pub(crate) fn fingerprint_file(path: &Path) -> Option<FileFingerprint> {
    let mut file = std::fs::File::open(path).ok()?;
    fingerprint_reader(&mut file).ok()
}

pub(crate) enum SpliceOutcome {
    Written(String),
    FallbackSaveAs,
    ExternalConflict,
}

/// Splice updated coordinates into a single-set coordinate or QM input file on disk,
/// verifying the file was not modified externally since opened/last saved and replacing it atomically.
pub(crate) fn splice_coordinates_in_file(
    path: &Path,
    expected_fp: Option<FileFingerprint>,
    atoms: &[Atom],
    origin: [f32; 3],
) -> Result<SpliceOutcome, String> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && expected_fp.is_some() => {
            return Ok(SpliceOutcome::ExternalConflict);
        }
        Err(e) => return Err(format!("Failed to read current file for Save: {e}")),
    };
    if let Some(exp) = expected_fp
        && fingerprint_bytes(&bytes) != exp
    {
        return Ok(SpliceOutcome::ExternalConflict);
    }
    let src = String::from_utf8_lossy(&bytes);
    let id = format_id(path);
    let spliced = match id.as_str() {
        "xyz" => splice_xyz(&src, atoms, origin),
        "pdb" | "ent" => splice_pdb(&src, atoms, origin),
        "gro" => splice_gro(&src, atoms, origin),
        "mol" | "sdf" => splice_mol(&src, atoms, origin),
        "mol2" => splice_mol2(&src, atoms, origin),
        "cif" | "mmcif" => splice_cif(&src, atoms, origin),
        "poscar" | "contcar" | "vasp" => splice_poscar(&src, atoms, origin),
        "com" | "gjf" | "inp" | "gau" => gaussian_input::replace_coordinates(&src, atoms, origin),
        _ => None,
    };
    let Some(updated) = spliced else {
        return Ok(SpliceOutcome::FallbackSaveAs);
    };
    super::coords::atomic_write(path, updated.as_bytes())?;
    Ok(SpliceOutcome::Written(updated))
}

// ---------------------------------------------------------------------------
// 1. XYZ
// ---------------------------------------------------------------------------

fn classify_xyz_reader<R: std::io::BufRead>(reader: &mut R) -> SaveTargetPolicy {
    let mut raw = Vec::with_capacity(256);
    let n = loop {
        raw.clear();
        let Ok(read) = reader.read_until(b'\n', &mut raw) else {
            return SaveTargetPolicy::DirectSaveAs;
        };
        if read == 0 {
            return SaveTargetPolicy::DirectSaveAs;
        }
        let s = String::from_utf8_lossy(&raw);
        let t = s.trim();
        if t.is_empty() {
            continue;
        }
        let Ok(count) = t.parse::<usize>() else {
            return SaveTargetPolicy::DirectSaveAs;
        };
        if count == 0 {
            return SaveTargetPolicy::DirectSaveAs;
        }
        break count;
    };
    // Skip comment line + n atom lines of frame 1
    for _ in 0..=n {
        raw.clear();
        let Ok(read) = reader.read_until(b'\n', &mut raw) else {
            return SaveTargetPolicy::DirectSaveAs;
        };
        if read == 0 {
            return SaveTargetPolicy::DirectSaveAs;
        }
    }
    // Stop immediately on the first non-empty line after frame 1
    loop {
        raw.clear();
        let Ok(read) = reader.read_until(b'\n', &mut raw) else {
            return SaveTargetPolicy::DirectSaveAs;
        };
        if read == 0 {
            return SaveTargetPolicy::InPlaceSingleSet;
        }
        if !String::from_utf8_lossy(&raw).trim().is_empty() {
            return SaveTargetPolicy::MultiSetWarnSaveAs;
        }
    }
}

fn splice_xyz(src: &str, atoms: &[Atom], origin: [f32; 3]) -> Option<String> {
    if atoms.is_empty() {
        return None;
    }
    let lines = lines_with_offsets(src);
    let first_idx = lines.iter().position(|l| !l.text.trim().is_empty())?;
    let n: usize = lines[first_idx].text.trim().parse().ok()?;
    if n == 0 || first_idx + 1 + n >= lines.len() {
        return None;
    }
    let comment_line = lines[first_idx + 1];
    let atom_lines = &lines[first_idx + 2..first_idx + 2 + n];
    if lines[first_idx + 2 + n..]
        .iter()
        .any(|l| !l.text.trim().is_empty())
    {
        return None;
    }
    let nl = if src.contains("\r\n") { "\r\n" } else { "\n" };

    let mut orig_parsed: Vec<ParsedCoordSpans> = Vec::with_capacity(n);
    for al in atom_lines {
        let spans = ws_token_spans(al.text);
        if spans.len() < 4 {
            return None;
        }
        let sym = symbol(&al.text[spans[0].0..spans[0].1]);
        let x: f32 = al.text[spans[1].0..spans[1].1].parse().ok()?;
        let y: f32 = al.text[spans[2].0..spans[2].1].parse().ok()?;
        let z: f32 = al.text[spans[3].0..spans[3].1].parse().ok()?;
        orig_parsed.push((sym, [x, y, z], [spans[1], spans[2], spans[3]]));
    }

    let same_elements = atoms.len() == n
        && orig_parsed
            .iter()
            .map(|(s, ..)| s.as_str())
            .eq(atoms.iter().map(|a| a.s.as_str()));

    let mut out = String::with_capacity(src.len() + 64);
    if same_elements {
        out.push_str(&src[..atom_lines[0].start]);
        for (i, al) in atom_lines.iter().enumerate() {
            let wp = world_pos(&atoms[i], origin);
            let (_, orig_p, c_spans) = orig_parsed[i];
            let line_nl = &src[al.end_no_nl..al.next_start];
            let eff_nl = if line_nl.is_empty() { nl } else { line_nl };
            if unchanged_f32(wp, orig_p, 2e-6) {
                out.push_str(al.text);
                out.push_str(eff_nl);
            } else {
                out.push_str(&al.text[..c_spans[0].0]);
                let _ = write!(out, "{:14.8} {:14.8} {:14.8}", wp[0], wp[1], wp[2]);
                out.push_str(&al.text[c_spans[2].1..]);
                out.push_str(eff_nl);
            }
        }
        out.push_str(&src[atom_lines[n - 1].next_start..]);
    } else {
        out.push_str(&src[..lines[first_idx].start]);
        let cnt_nl = &src[lines[first_idx].end_no_nl..lines[first_idx].next_start];
        let eff_cnt_nl = if cnt_nl.is_empty() { nl } else { cnt_nl };
        let _ = write!(out, "{}{eff_cnt_nl}", atoms.len());
        out.push_str(&src[comment_line.start..comment_line.next_start]);
        if comment_line.end_no_nl == comment_line.next_start {
            out.push_str(nl);
        }
        for a in atoms {
            let wp = world_pos(a, origin);
            let _ = write!(out, "{:<4} {:14.8} {:14.8} {:14.8}{nl}", a.s, wp[0], wp[1], wp[2]);
        }
        out.push_str(&src[atom_lines[n - 1].next_start..]);
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// 2. PDB / ENT
// ---------------------------------------------------------------------------

fn classify_pdb_reader<R: std::io::BufRead>(reader: &mut R) -> SaveTargetPolicy {
    let mut raw = Vec::with_capacity(128);
    let mut saw_atoms = false;
    let mut ended_first_model = false;
    loop {
        raw.clear();
        let Ok(read) = reader.read_until(b'\n', &mut raw) else {
            return SaveTargetPolicy::DirectSaveAs;
        };
        if read == 0 {
            break;
        }
        let mut slice = raw.as_slice();
        if let Some(s) = slice.strip_suffix(b"\n") {
            slice = s;
        }
        if let Some(s) = slice.strip_suffix(b"\r") {
            slice = s;
        }
        if slice.starts_with(b"ENDMDL") || (slice.trim_ascii() == b"END" && saw_atoms) {
            ended_first_model = true;
            continue;
        }
        if slice.starts_with(b"ATOM") || slice.starts_with(b"HETATM") {
            if ended_first_model {
                return SaveTargetPolicy::MultiSetWarnSaveAs;
            }
            let l = String::from_utf8_lossy(slice);
            if !matches!(l.get(16..17), Some(" " | "A" | "1") | None) {
                return SaveTargetPolicy::MultiSetWarnSaveAs;
            }
            saw_atoms = true;
        }
    }
    if saw_atoms {
        SaveTargetPolicy::InPlaceSingleSet
    } else {
        SaveTargetPolicy::DirectSaveAs
    }
}

fn classify_pdb(src: &str) -> SaveTargetPolicy {
    classify_pdb_reader(&mut std::io::Cursor::new(src.as_bytes()))
}

fn splice_pdb(src: &str, atoms: &[Atom], origin: [f32; 3]) -> Option<String> {
    if classify_pdb(src) != SaveTargetPolicy::InPlaceSingleSet {
        return None;
    }
    let lines = lines_with_offsets(src);
    let nl = if src.contains("\r\n") { "\r\n" } else { "\n" };

    let mut atom_line_indices = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let l = line.text;
        if l.starts_with("ENDMDL") || (l.trim() == "END" && !atom_line_indices.is_empty()) {
            break;
        }
        if pdb::pdb_line_is_atom(l.as_bytes()) {
            atom_line_indices.push(idx);
        }
    }
    if atom_line_indices.len() != atoms.len() {
        return None;
    }

    let mut out = String::with_capacity(src.len());
    let mut pos = 0usize;
    for (atom_i, &line_idx) in atom_line_indices.iter().enumerate() {
        let line = lines[line_idx];
        let l = line.text;
        if l.len() < 54
            || !l.is_char_boundary(30)
            || !l.is_char_boundary(38)
            || !l.is_char_boundary(46)
            || !l.is_char_boundary(54)
        {
            return None;
        }
        let sym = pdb::parse_pdb_symbol(l)?;
        if sym != atoms[atom_i].s {
            return None;
        }
        let ox: f32 = l[30..38].trim().parse().ok()?;
        let oy: f32 = l[38..46].trim().parse().ok()?;
        let oz: f32 = l[46..54].trim().parse().ok()?;
        let wp = world_pos(&atoms[atom_i], origin);

        out.push_str(&src[pos..line.start]);
        let line_nl = &src[line.end_no_nl..line.next_start];
        let eff_nl = if line_nl.is_empty() { nl } else { line_nl };
        if unchanged_f32(wp, [ox, oy, oz], 5e-4) {
            out.push_str(l);
            out.push_str(eff_nl);
        } else {
            out.push_str(&l[..30]);
            let _ = write!(out, "{:8.3}{:8.3}{:8.3}", wp[0], wp[1], wp[2]);
            out.push_str(&l[54..]);
            out.push_str(eff_nl);
        }
        pos = line.next_start;
    }
    out.push_str(&src[pos..]);
    Some(out)
}

// ---------------------------------------------------------------------------
// 3. GRO
// ---------------------------------------------------------------------------

fn classify_gro_reader<R: std::io::BufRead>(reader: &mut R) -> SaveTargetPolicy {
    let mut raw = Vec::with_capacity(256);
    // Line 0: title
    let Ok(r0) = reader.read_until(b'\n', &mut raw) else {
        return SaveTargetPolicy::DirectSaveAs;
    };
    if r0 == 0 {
        return SaveTargetPolicy::DirectSaveAs;
    }
    // Line 1: atom count
    raw.clear();
    let Ok(r1) = reader.read_until(b'\n', &mut raw) else {
        return SaveTargetPolicy::DirectSaveAs;
    };
    if r1 == 0 {
        return SaveTargetPolicy::DirectSaveAs;
    }
    let Ok(n) = String::from_utf8_lossy(&raw).trim().parse::<usize>() else {
        return SaveTargetPolicy::DirectSaveAs;
    };
    if n == 0 {
        return SaveTargetPolicy::DirectSaveAs;
    }
    // Lines 2..2+n: atom records
    for _ in 0..n {
        raw.clear();
        let Ok(rn) = reader.read_until(b'\n', &mut raw) else {
            return SaveTargetPolicy::DirectSaveAs;
        };
        if rn == 0 {
            return SaveTargetPolicy::DirectSaveAs;
        }
    }
    // Line 2+n: optional box vector line
    raw.clear();
    let Ok(rbox) = reader.read_until(b'\n', &mut raw) else {
        return SaveTargetPolicy::DirectSaveAs;
    };
    if rbox == 0 {
        return SaveTargetPolicy::InPlaceSingleSet;
    }
    // Stop immediately on the first non-empty line after frame 1
    loop {
        raw.clear();
        let Ok(read) = reader.read_until(b'\n', &mut raw) else {
            return SaveTargetPolicy::DirectSaveAs;
        };
        if read == 0 {
            return SaveTargetPolicy::InPlaceSingleSet;
        }
        if !String::from_utf8_lossy(&raw).trim().is_empty() {
            return SaveTargetPolicy::MultiSetWarnSaveAs;
        }
    }
}

fn classify_gro(src: &str) -> SaveTargetPolicy {
    classify_gro_reader(&mut std::io::Cursor::new(src.as_bytes()))
}

fn splice_gro(src: &str, atoms: &[Atom], origin: [f32; 3]) -> Option<String> {
    if classify_gro(src) != SaveTargetPolicy::InPlaceSingleSet {
        return None;
    }
    let lines = lines_with_offsets(src);
    let n: usize = lines[1].text.trim().parse().ok()?;
    if n != atoms.len() || lines.len() < 2 + n {
        return None;
    }
    let nl = if src.contains("\r\n") { "\r\n" } else { "\n" };

    let atom_lines = &lines[2..2 + n];
    let mut out = String::with_capacity(src.len());
    out.push_str(&src[..atom_lines[0].start]);

    for (i, al) in atom_lines.iter().enumerate() {
        let parsed = gro::parse_gro_atom_line(al.text)?;
        if parsed.s != atoms[i].s {
            return None;
        }
        let wp = world_pos(&atoms[i], origin);
        let line_nl = &src[al.end_no_nl..al.next_start];
        let eff_nl = if line_nl.is_empty() { nl } else { line_nl };

        if unchanged_f32(wp, parsed.p, 2e-4) {
            out.push_str(al.text);
            out.push_str(eff_nl);
            continue;
        }

        let l = al.text;
        let nm = [wp[0] * 0.1, wp[1] * 0.1, wp[2] * 0.1];
        if l.len() >= 20
            && l.is_char_boundary(15)
            && l.is_char_boundary(20)
            && l[15..20].trim().parse::<i64>().is_ok()
        {
            let coords_part = &l[20..];
            let w = gro::detect_coord_width(coords_part);
            if coords_part.len() >= 3 * w
                && coords_part.is_char_boundary(w)
                && coords_part.is_char_boundary(2 * w)
                && coords_part.is_char_boundary(3 * w)
                && coords_part[0..w].trim().parse::<f32>().is_ok()
            {
                let prec = coords_part[0..w]
                    .trim()
                    .split_once('.')
                    .map_or(3, |(_, frac)| frac.len())
                    .min(w.saturating_sub(2));
                out.push_str(&l[..20]);
                let _ = write!(
                    out,
                    "{:>w$.prec$}{:>w$.prec$}{:>w$.prec$}",
                    nm[0],
                    nm[1],
                    nm[2],
                    w = w,
                    prec = prec
                );
                out.push_str(&coords_part[3 * w..]);
                out.push_str(eff_nl);
                continue;
            }
        }
        let spans = ws_token_spans(l);
        let c_start = if spans.len() >= 6 && l[spans[2].0..spans[2].1].parse::<i64>().is_ok() {
            Some(3usize)
        } else if spans.len() >= 7 && l[spans[3].0..spans[3].1].parse::<i64>().is_ok() {
            Some(4usize)
        } else {
            None
        };
        if let Some(cs) = c_start {
            out.push_str(&l[..spans[cs].0]);
            let _ = write!(out, "{:8.3} {:8.3} {:8.3}", nm[0], nm[1], nm[2]);
            out.push_str(&l[spans[cs + 2].1..]);
            out.push_str(eff_nl);
            continue;
        }
        return None;
    }

    out.push_str(&src[atom_lines[n - 1].next_start..]);
    Some(out)
}

// ---------------------------------------------------------------------------
// 4. MOL / SDF (V2000 & V3000)
// ---------------------------------------------------------------------------

fn splice_mol(src: &str, atoms: &[Atom], origin: [f32; 3]) -> Option<String> {
    let lines = lines_with_offsets(src);
    let counts = lines.get(3)?;
    let nl = if src.contains("\r\n") { "\r\n" } else { "\n" };

    if counts.text.contains("V3000") {
        let mut in_atom_block = false;
        let mut v30_atom_indices = Vec::new();
        for (idx, line) in lines.iter().enumerate() {
            if let Some(rest) = line.text.strip_prefix("M  V30 ") {
                let spans = ws_token_spans(rest);
                if spans.len() >= 2 {
                    let t0 = &rest[spans[0].0..spans[0].1];
                    let t1 = &rest[spans[1].0..spans[1].1];
                    if t0 == "BEGIN" && t1 == "ATOM" {
                        in_atom_block = true;
                        continue;
                    }
                    if t0 == "END" && t1 == "ATOM" {
                        break;
                    }
                }
                if in_atom_block {
                    v30_atom_indices.push(idx);
                }
            }
        }
        if v30_atom_indices.len() != atoms.len() {
            return None;
        }
        let mut out = String::with_capacity(src.len());
        let mut pos = 0usize;
        for (atom_i, &line_idx) in v30_atom_indices.iter().enumerate() {
            let line = lines[line_idx];
            let l = line.text;
            let spans = ws_token_spans(l);
            // "M" "V30" <idx> <sym> <x> <y> <z> ...
            if spans.len() < 7 {
                return None;
            }
            let sym = symbol(&l[spans[3].0..spans[3].1]);
            if sym != atoms[atom_i].s {
                return None;
            }
            let ox: f32 = l[spans[4].0..spans[4].1].parse().ok()?;
            let oy: f32 = l[spans[5].0..spans[5].1].parse().ok()?;
            let oz: f32 = l[spans[6].0..spans[6].1].parse().ok()?;
            let wp = world_pos(&atoms[atom_i], origin);

            out.push_str(&src[pos..line.start]);
            let line_nl = &src[line.end_no_nl..line.next_start];
            let eff_nl = if line_nl.is_empty() { nl } else { line_nl };
            if unchanged_f32(wp, [ox, oy, oz], 5e-5) {
                out.push_str(l);
                out.push_str(eff_nl);
            } else {
                out.push_str(&l[..spans[4].0]);
                let _ = write!(out, "{:.4} {:.4} {:.4}", wp[0], wp[1], wp[2]);
                out.push_str(&l[spans[6].1..]);
                out.push_str(eff_nl);
            }
            pos = line.next_start;
        }
        out.push_str(&src[pos..]);
        Some(out)
    } else {
        let na: usize = counts.text.get(0..3)?.trim().parse().ok()?;
        if na != atoms.len() || lines.len() < 4 + na {
            return None;
        }
        let atom_lines = &lines[4..4 + na];
        let mut out = String::with_capacity(src.len());
        out.push_str(&src[..atom_lines[0].start]);
        for (i, al) in atom_lines.iter().enumerate() {
            let l = al.text;
            let spans = ws_token_spans(l);
            if spans.len() < 4 {
                return None;
            }
            let sym = symbol(&l[spans[3].0..spans[3].1]);
            if sym != atoms[i].s {
                return None;
            }
            let ox: f32 = l[spans[0].0..spans[0].1].parse().ok()?;
            let oy: f32 = l[spans[1].0..spans[1].1].parse().ok()?;
            let oz: f32 = l[spans[2].0..spans[2].1].parse().ok()?;
            let wp = world_pos(&atoms[i], origin);
            let line_nl = &src[al.end_no_nl..al.next_start];
            let eff_nl = if line_nl.is_empty() { nl } else { line_nl };

            if unchanged_f32(wp, [ox, oy, oz], 5e-5) {
                out.push_str(l);
                out.push_str(eff_nl);
            } else if l.len() >= 31
                && l.is_char_boundary(10)
                && l.is_char_boundary(20)
                && l.is_char_boundary(30)
                && l[0..10].trim().parse::<f32>().is_ok()
                && l[10..20].trim().parse::<f32>().is_ok()
                && l[20..30].trim().parse::<f32>().is_ok()
            {
                let _ = write!(out, "{:10.4}{:10.4}{:10.4}", wp[0], wp[1], wp[2]);
                out.push_str(&l[30..]);
                out.push_str(eff_nl);
            } else {
                out.push_str(&l[..spans[0].0]);
                let _ = write!(out, "{:10.4} {:10.4} {:10.4}", wp[0], wp[1], wp[2]);
                out.push_str(&l[spans[2].1..]);
                out.push_str(eff_nl);
            }
        }
        out.push_str(&src[atom_lines[na - 1].next_start..]);
        Some(out)
    }
}

// ---------------------------------------------------------------------------
// 5. Tripos MOL2
// ---------------------------------------------------------------------------

fn classify_mol2_reader<R: std::io::BufRead>(reader: &mut R) -> SaveTargetPolicy {
    let mut raw = Vec::with_capacity(128);
    let mut mol_count = 0usize;
    loop {
        raw.clear();
        let Ok(read) = reader.read_until(b'\n', &mut raw) else {
            return SaveTargetPolicy::DirectSaveAs;
        };
        if read == 0 {
            break;
        }
        if raw.trim_ascii().eq_ignore_ascii_case(b"@<TRIPOS>MOLECULE") {
            mol_count += 1;
            if mol_count > 1 {
                return SaveTargetPolicy::MultiSetWarnSaveAs;
            }
        }
    }
    match mol_count {
        0 => SaveTargetPolicy::DirectSaveAs,
        1 => SaveTargetPolicy::InPlaceSingleSet,
        _ => SaveTargetPolicy::MultiSetWarnSaveAs,
    }
}

fn classify_mol2(src: &str) -> SaveTargetPolicy {
    classify_mol2_reader(&mut std::io::Cursor::new(src.as_bytes()))
}

fn splice_mol2(src: &str, atoms: &[Atom], origin: [f32; 3]) -> Option<String> {
    if classify_mol2(src) != SaveTargetPolicy::InPlaceSingleSet {
        return None;
    }
    let lines = lines_with_offsets(src);
    let nl = if src.contains("\r\n") { "\r\n" } else { "\n" };

    let mut section = "";
    let mut atom_line_indices = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.text.trim();
        if let Some(sec) = trimmed.strip_prefix("@<TRIPOS>") {
            section = sec;
            continue;
        }
        if section.eq_ignore_ascii_case("ATOM") && !trimmed.is_empty() && !trimmed.starts_with('#')
        {
            atom_line_indices.push(idx);
        }
    }
    if atom_line_indices.len() != atoms.len() {
        return None;
    }

    let mut out = String::with_capacity(src.len());
    let mut pos = 0usize;
    for (atom_i, &line_idx) in atom_line_indices.iter().enumerate() {
        let line = lines[line_idx];
        let l = line.text;
        let spans = ws_token_spans(l);
        if spans.len() < 6 {
            return None;
        }
        let type_tok = &l[spans[5].0..spans[5].1];
        let sym = symbol(type_tok.split('.').next().unwrap_or(type_tok));
        if sym != atoms[atom_i].s {
            return None;
        }
        let ox: f32 = l[spans[2].0..spans[2].1].parse().ok()?;
        let oy: f32 = l[spans[3].0..spans[3].1].parse().ok()?;
        let oz: f32 = l[spans[4].0..spans[4].1].parse().ok()?;
        let wp = world_pos(&atoms[atom_i], origin);

        out.push_str(&src[pos..line.start]);
        let line_nl = &src[line.end_no_nl..line.next_start];
        let eff_nl = if line_nl.is_empty() { nl } else { line_nl };
        if unchanged_f32(wp, [ox, oy, oz], 5e-5) {
            out.push_str(l);
            out.push_str(eff_nl);
        } else {
            out.push_str(&l[..spans[2].0]);
            let _ = write!(out, "{:10.4} {:10.4} {:10.4}", wp[0], wp[1], wp[2]);
            out.push_str(&l[spans[4].1..]);
            out.push_str(eff_nl);
        }
        pos = line.next_start;
    }
    out.push_str(&src[pos..]);
    Some(out)
}

// ---------------------------------------------------------------------------
// 6. CIF / mmCIF (1:1 single-block Cartesian or P1 fractional)
// ---------------------------------------------------------------------------

struct CifTok {
    start: usize,
    end: usize,
    val: String,
}

fn cif_token_spans(src: &str) -> Vec<CifTok> {
    let mut out = Vec::new();
    let mut block: Option<(usize, String)> = None;
    for line in lines_with_offsets(src) {
        if let Some(rest) = line.text.strip_prefix(';') {
            match block.take() {
                Some((b_start, b_text)) => out.push(CifTok {
                    start: b_start,
                    end: line.end_no_nl,
                    val: b_text,
                }),
                None => block = Some((line.start, rest.to_string())),
            }
            continue;
        }
        if let Some((_, b_text)) = &mut block {
            b_text.push_str(line.text);
            continue;
        }
        let s = line.text;
        let mut p = 0usize;
        while p < s.len() {
            let ch = s[p..].chars().next().unwrap();
            if ch.is_whitespace() {
                p += ch.len_utf8();
                continue;
            }
            if ch == '#' {
                break;
            }
            let tok_start = line.start + p;
            if ch == '\'' || ch == '"' {
                let quote = ch;
                p += quote.len_utf8();
                let inner_start = p;
                let mut inner_end = s.len();
                let mut tok_end_rel = s.len();
                while p < s.len() {
                    let d = s[p..].chars().next().unwrap();
                    let next_p = p + d.len_utf8();
                    let after_ws = next_p >= s.len()
                        || s[next_p..].chars().next().is_none_or(char::is_whitespace);
                    if d == quote && after_ws {
                        inner_end = p;
                        tok_end_rel = next_p;
                        p = next_p;
                        break;
                    }
                    p = next_p;
                    inner_end = p;
                    tok_end_rel = p;
                }
                out.push(CifTok {
                    start: tok_start,
                    end: line.start + tok_end_rel,
                    val: s[inner_start..inner_end].to_string(),
                });
            } else {
                let w_start = p;
                while p < s.len() {
                    let d = s[p..].chars().next().unwrap();
                    if d.is_whitespace() {
                        break;
                    }
                    p += d.len_utf8();
                }
                out.push(CifTok {
                    start: tok_start,
                    end: line.start + p,
                    val: s[w_start..p].to_string(),
                });
            }
        }
    }
    out
}

struct CifSiteRow {
    sym: String,
    canon_pos: [f32; 3],
    spans: [(usize, usize); 3],
}

struct CifAnalysis {
    coord_data_blocks: usize,
    has_skipped_rows: bool,
    is_symmetry_expanded: bool,
    cartesian: bool,
    cell: [f64; 6],
    rows: Vec<CifSiteRow>,
}

fn analyze_cif(src: &str) -> Option<CifAnalysis> {
    let t = cif_token_spans(src);
    let special = |w: &str| {
        w.starts_with('_')
            || w.eq_ignore_ascii_case("loop_")
            || w.to_ascii_lowercase().starts_with("data_")
    };
    let tag = |w: &str| w.to_ascii_lowercase().replace('.', "_");
    let parse_cif_num = |v: &str| v.trim().split('(').next()?.parse::<f32>().ok();

    let mut coord_data_blocks = 0usize;
    let mut block_had_coords = false;
    let mut has_skipped_rows = false;
    let mut first_cell = [0.0f64; 6];
    let mut cur_cell = [0.0f64; 6];
    let mut first_ops: Vec<[[f32; 4]; 3]> = Vec::new();
    let mut cur_ops: Vec<[[f32; 4]; 3]> = Vec::new();
    let mut first_cartesian = false;
    let mut raw_rows: Vec<ParsedCoordSpans> = Vec::new();

    let mut i = 0usize;
    while i < t.len() {
        if t[i].val.to_ascii_lowercase().starts_with("data_") {
            if block_had_coords {
                coord_data_blocks += 1;
            }
            block_had_coords = false;
            cur_cell = [0.0; 6];
            cur_ops.clear();
            i += 1;
        } else if t[i].val.eq_ignore_ascii_case("loop_") {
            i += 1;
            let mut tags = Vec::new();
            while i < t.len() && t[i].val.starts_with('_') {
                tags.push(tag(&t[i].val));
                i += 1;
            }
            let start = i;
            while i < t.len() && !special(&t[i].val) {
                i += 1;
            }
            if tags.is_empty() {
                continue;
            }
            let col = |names: &[&str]| names.iter().find_map(|n| tags.iter().position(|tg| tg == n));
            let chunks = t[start..i].chunks_exact(tags.len());
            if let Some(c) = col(&[
                "_symmetry_equiv_pos_as_xyz",
                "_space_group_symop_operation_xyz",
            ]) {
                cur_ops = chunks.clone().filter_map(|r| cif::symop(&r[c].val)).collect();
                if coord_data_blocks == 0 {
                    first_ops.clone_from(&cur_ops);
                }
            }
            let fract = [
                col(&["_atom_site_fract_x"]),
                col(&["_atom_site_fract_y"]),
                col(&["_atom_site_fract_z"]),
            ];
            let cart = [
                col(&["_atom_site_cartn_x"]),
                col(&["_atom_site_cartn_y"]),
                col(&["_atom_site_cartn_z"]),
            ];
            let name = col(&["_atom_site_type_symbol", "_atom_site_label"]);
            let group = col(&["_atom_site_disorder_group", "_atom_site_label_alt_id"]);
            let model = col(&["_atom_site_pdbx_pdb_model_num"]);
            let (xyz, is_cart) = if fract[0].is_some() {
                (fract, false)
            } else {
                (cart, true)
            };
            let (Some(n_col), [Some(xc), Some(yc), Some(zc)]) = (name, xyz) else {
                continue;
            };
            block_had_coords = true;
            if coord_data_blocks == 0 {
                first_cartesian = is_cart;
                first_cell = cur_cell;
                for r in chunks {
                    if group.is_some_and(|g| !matches!(r[g].val.as_str(), "." | "?" | "1" | "A"))
                        || model.is_some_and(|m| r[m].val != "1")
                    {
                        has_skipped_rows = true;
                        continue;
                    }
                    let sym = symbol(r[n_col].val.trim());
                    let x = parse_cif_num(&r[xc].val)?;
                    let y = parse_cif_num(&r[yc].val)?;
                    let z = parse_cif_num(&r[zc].val)?;
                    raw_rows.push((
                        sym,
                        [x, y, z],
                        [
                            (r[xc].start, r[xc].end),
                            (r[yc].start, r[yc].end),
                            (r[zc].start, r[zc].end),
                        ],
                    ));
                }
            }
        } else if t[i].val.starts_with('_') && i + 1 < t.len() {
            let keys = [
                "_cell_length_a",
                "_cell_length_b",
                "_cell_length_c",
                "_cell_angle_alpha",
                "_cell_angle_beta",
                "_cell_angle_gamma",
            ];
            if let Some(k) = keys.iter().position(|k| *k == tag(&t[i].val)) {
                cur_cell[k] = t[i + 1]
                    .val
                    .split('(')
                    .next()?
                    .parse()
                    .unwrap_or(0.0);
                if coord_data_blocks == 0 {
                    first_cell[k] = cur_cell[k];
                }
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    if block_had_coords {
        coord_data_blocks += 1;
    }
    if raw_rows.is_empty() {
        return None;
    }

    let is_p1 = first_ops.is_empty()
        || (first_ops.len() == 1 && cif::is_identity_op(&first_ops[0]));
    let is_symmetry_expanded = !first_cartesian && !is_p1;

    let mut rows = Vec::with_capacity(raw_rows.len());
    if first_cartesian {
        for (sym, p, spans) in raw_rows {
            rows.push(CifSiteRow {
                sym,
                canon_pos: p,
                spans,
            });
        }
    } else if is_p1 {
        let [va, vb, vc] = cell_vectors(first_cell)?;
        for (sym, f, spans) in raw_rows {
            let canon_pos = [
                va[0] * f[0] + vb[0] * f[1] + vc[0] * f[2],
                va[1] * f[0] + vb[1] * f[1] + vc[1] * f[2],
                va[2] * f[0] + vb[2] * f[1] + vc[2] * f[2],
            ];
            rows.push(CifSiteRow {
                sym,
                canon_pos,
                spans,
            });
        }
    }

    Some(CifAnalysis {
        coord_data_blocks,
        has_skipped_rows,
        is_symmetry_expanded,
        cartesian: first_cartesian,
        cell: first_cell,
        rows,
    })
}

fn classify_cif(src: &str, loaded_atom_count: usize) -> SaveTargetPolicy {
    let Some(info) = analyze_cif(src) else {
        return SaveTargetPolicy::DirectSaveAs;
    };
    if info.coord_data_blocks > 1
        || info.has_skipped_rows
        || info.is_symmetry_expanded
        || (loaded_atom_count > 0 && info.rows.len() != loaded_atom_count)
    {
        SaveTargetPolicy::MultiSetWarnSaveAs
    } else {
        SaveTargetPolicy::InPlaceSingleSet
    }
}

fn splice_cif(src: &str, atoms: &[Atom], origin: [f32; 3]) -> Option<String> {
    let info = analyze_cif(src)?;
    if info.coord_data_blocks > 1
        || info.has_skipped_rows
        || info.is_symmetry_expanded
        || info.rows.len() != atoms.len()
    {
        return None;
    }

    let cell_vecs = if info.cartesian {
        None
    } else {
        Some(cell_vectors(info.cell)?)
    };

    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for (row, a) in info.rows.iter().zip(atoms) {
        if row.sym != a.s {
            return None;
        }
        let wp = world_pos(a, origin);
        if unchanged_f32(wp, row.canon_pos, 5e-5) {
            continue;
        }
        if info.cartesian {
            for (&val, &span) in wp.iter().zip(&row.spans) {
                edits.push((span.0, span.1, format!("{val:.5}")));
            }
        } else {
            let [va, vb, vc] = cell_vecs?;
            let frac = cart_to_frac(
                va.map(f64::from),
                vb.map(f64::from),
                vc.map(f64::from),
                [f64::from(wp[0]), f64::from(wp[1]), f64::from(wp[2])],
            )?;
            for (&val, &span) in frac.iter().zip(&row.spans) {
                edits.push((span.0, span.1, format!("{val:.6}")));
            }
        }
    }

    if edits.is_empty() {
        return Some(src.to_string());
    }
    edits.sort_by_key(|e| e.0);
    let mut out = String::with_capacity(src.len() + edits.len() * 4);
    let mut pos = 0usize;
    for (st, en, rep) in edits {
        out.push_str(&src[pos..st]);
        out.push_str(&rep);
        pos = en;
    }
    out.push_str(&src[pos..]);
    Some(out)
}

// ---------------------------------------------------------------------------
// 7. VASP POSCAR / CONTCAR / *.vasp
// ---------------------------------------------------------------------------

fn splice_poscar(src: &str, atoms: &[Atom], origin: [f32; 3]) -> Option<String> {
    let mut cursor = Cursor::new(src.as_bytes());
    let mut raw = Vec::with_capacity(128);
    let hdr = vasp::parse_poscar_header(&mut cursor, &mut raw)?;
    if hdr.symbols.len() != atoms.len() {
        return None;
    }
    for (s_hdr, a) in hdr.symbols.iter().zip(atoms) {
        if *s_hdr != a.s {
            return None;
        }
    }

    let mut mode_line = crate::io::text::read_lossy_line(&mut cursor, &mut raw)?;
    let first_ch = mode_line.trim_start().chars().next()?;
    if matches!(first_ch, 's' | 'S') {
        mode_line = crate::io::text::read_lossy_line(&mut cursor, &mut raw)?;
    }
    let direct = match mode_line.trim_start().chars().next()? {
        'd' | 'D' => true,
        'c' | 'C' | 'k' | 'K' => false,
        _ => return None,
    };

    let coord_block_start = cursor.position() as usize;
    let rem = &src[coord_block_start..];
    let rem_lines = lines_with_offsets(rem);
    let n = atoms.len();
    if rem_lines.len() < n {
        return None;
    }
    let coord_lines = &rem_lines[..n];
    let nl = if src.contains("\r\n") { "\r\n" } else { "\n" };
    let [ca, cb, cc] = cell_vectors(hdr.cell)?;

    let mut out = String::with_capacity(src.len() + 64);
    out.push_str(&src[..coord_block_start]);

    for (i, cl) in coord_lines.iter().enumerate() {
        let l = cl.text;
        let spans = ws_token_spans(l);
        if spans.len() < 3 {
            return None;
        }
        let v_orig = vasp::parse_vec3_f64(l)?;
        let orig_canon = vasp::poscar_coord_to_canon(&hdr, v_orig, direct)?;
        let wp = world_pos(&atoms[i], origin);
        let line_nl = &rem[cl.end_no_nl..cl.next_start];
        let eff_nl = if line_nl.is_empty() { nl } else { line_nl };

        if unchanged_f32(wp, orig_canon, 2e-6) {
            out.push_str(l);
            out.push_str(eff_nl);
        } else {
            let frac = cart_to_frac(
                ca.map(f64::from),
                cb.map(f64::from),
                cc.map(f64::from),
                [f64::from(wp[0]), f64::from(wp[1]), f64::from(wp[2])],
            )?;
            let out_v = if direct {
                frac
            } else {
                let bx = frac[0] * hdr.basis[0][0]
                    + frac[1] * hdr.basis[1][0]
                    + frac[2] * hdr.basis[2][0];
                let by = frac[0] * hdr.basis[0][1]
                    + frac[1] * hdr.basis[1][1]
                    + frac[2] * hdr.basis[2][1];
                let bz = frac[0] * hdr.basis[0][2]
                    + frac[1] * hdr.basis[1][2]
                    + frac[2] * hdr.basis[2][2];
                [
                    bx / hdr.scale_cart[0],
                    by / hdr.scale_cart[1],
                    bz / hdr.scale_cart[2],
                ]
            };
            out.push_str(&l[..spans[0].0]);
            let _ = write!(
                out,
                "{:18.14}  {:18.14}  {:18.14}",
                out_v[0], out_v[1], out_v[2]
            );
            out.push_str(&l[spans[2].1..]);
            out.push_str(eff_nl);
        }
    }

    out.push_str(&rem[coord_lines[n - 1].next_start..]);
    Some(out)
}



#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Read};

    /// Simulates a multi-gigabyte trajectory stream whose prefix holds frame 1 + the header of
    /// frame 2; reading past the prefix panics to prove O(frame_1) early-exit without whole-file scans.
    struct PanickingTailReader<'a> {
        prefix: &'a [u8],
        pos: usize,
    }

    impl<'a> PanickingTailReader<'a> {
        fn new(prefix: &'a str) -> Self {
            Self {
                prefix: prefix.as_bytes(),
                pos: 0,
            }
        }
    }

    impl Read for PanickingTailReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.prefix.len() {
                panic!("whole-file scan detected: classifier read past frame-2 header into multi-GB tail");
            }
            let avail = &self.prefix[self.pos..];
            let n = avail.len().min(buf.len());
            buf[..n].copy_from_slice(&avail[..n]);
            self.pos += n;
            Ok(n)
        }
    }

    #[test]
    fn streaming_classifiers_stop_at_frame_two_without_reading_large_trajectory_tail() {
        let mut xyz_r = BufReader::with_capacity(
            64,
            PanickingTailReader::new("2\nframe 1\nH 0 0 0\nH 0 0 0.74\n2\nframe 2\n"),
        );
        assert_eq!(classify_xyz_reader(&mut xyz_r), SaveTargetPolicy::MultiSetWarnSaveAs);

        let mut gro_r = BufReader::with_capacity(
            64,
            PanickingTailReader::new(
                "frame 1\n    1\n    1MOL      H    1   0.000   0.000   0.000\n   1.0 1.0 1.0\nframe 2\n",
            ),
        );
        assert_eq!(classify_gro_reader(&mut gro_r), SaveTargetPolicy::MultiSetWarnSaveAs);

        let mut pdb_r = BufReader::with_capacity(
            64,
            PanickingTailReader::new(
                "MODEL        1\nATOM      1  H   MOL A   1       0.000   0.000   0.000  1.00  0.00           H\nENDMDL\nMODEL        2\nATOM      1  H   MOL A   1       0.500   0.000   0.000  1.00  0.00           H\n",
            ),
        );
        assert_eq!(classify_pdb_reader(&mut pdb_r), SaveTargetPolicy::MultiSetWarnSaveAs);

        let mut mol2_r = BufReader::with_capacity(
            64,
            PanickingTailReader::new(
                "@<TRIPOS>MOLECULE\nM1\n1 0 0 0 0\nSMALL\nNO_CHARGES\n\n@<TRIPOS>ATOM\n1 H1 0 0 0 H 1 M1 0.0\n@<TRIPOS>MOLECULE\nM2\n",
            ),
        );
        assert_eq!(classify_mol2_reader(&mut mol2_r), SaveTargetPolicy::MultiSetWarnSaveAs);

        let mut sdf_r = BufReader::with_capacity(
            64,
            PanickingTailReader::new(
                "M1\n  CMDView\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0 0.0 0.0 H   0  0\nM  END\n$$$$\nM2\n",
            ),
        );
        assert_eq!(mol::count_mol_records_reader(&mut sdf_r, Some(2)), 2);

        // Multi-chunk (> 64 KB) streaming fingerprint matches fingerprint_bytes identically
        let payload: Vec<u8> = (0..200_000u32).map(|i| (i.wrapping_mul(31) & 0xff) as u8).collect();
        let streamed_fp = fingerprint_reader(&mut std::io::Cursor::new(&payload)).unwrap();
        assert_eq!(streamed_fp, fingerprint_bytes(&payload));
    }
}
