//! Fast parser for ASCII `.cube` / `.cub` volumetric grid files.
//!
//! Handles Bohr (`Ni > 0`) and Angstrom (`Ni < 0`) units, optional 5th `NVal` column on line 3,
//! MO-index headers (`NAtoms < 0`, single or multi-MO interleaved records), non-orthogonal voxel
//! axes, and `\r\r\n` / `\r\n` / `\n` line endings.

use crate::chem::elements;
use crate::chem::grid::{detect_field_kind, ScalarGrid, ANG_TO_BOHR, BOHR_TO_ANG};
use crate::chem::Atom;
use crate::io::formats::Structure;
use crate::io::volumetric::FieldSource;
use std::path::Path;

/// Parsed contents of a cube file: molecular geometry (in Angstroms) and one or more scalar grids (in Bohr).
pub(crate) struct CubeData {
    pub(crate) structure: Structure,
    pub(crate) grids: Vec<ScalarGrid>,
}

/// Read only the molecular structure from a `.cube` / `.cub` file (header + atom block only).
pub(crate) fn load_cube_structure(path: &Path) -> Option<Structure> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = std::io::BufReader::new(file);
    parse_cube_header_only(&mut reader)
}

/// Read full scalar grids from a `.cube` / `.cub` file.
pub(crate) fn load_cube_fields(path: &Path) -> Option<FieldSource> {
    let bytes = std::fs::read(path).ok()?;
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let parsed = parse_cube_bytes(&bytes, fname)?;
    Some(FieldSource::Grids(parsed.grids))
}

/// Read both structure and scalar grids atomically from a single snapshot of `path`.
pub(crate) fn load_cube_snapshot(path: &Path) -> Result<(Structure, FieldSource), Option<String>> {
    let bytes = std::fs::read(path).map_err(|_| None)?;
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let parsed = parse_cube_bytes(&bytes, fname).ok_or(None)?;
    Ok((parsed.structure, FieldSource::Grids(parsed.grids)))
}

/// Read both structure and grids from a byte slice.
pub(crate) fn parse_cube_bytes(bytes: &[u8], file_hint: &str) -> Option<CubeData> {
    let mut cur = ByteCursor::new(bytes);
    let comment1 = cur.next_line()?;
    let comment2 = cur.next_line()?;

    // Line 3: NAtoms Ox Oy Oz [NVal]
    let l3 = cur.next_line()?;
    let w3: Vec<&str> = l3.split_whitespace().collect();
    if w3.len() < 4 {
        return None;
    }
    let natom_signed: i32 = w3[0].parse().ok()?;
    let has_mo = natom_signed < 0;
    let natom = natom_signed.unsigned_abs() as usize;
    if natom == 0 {
        return None;
    }
    let mut origin = [
        parse_f64_fast(w3[1])?,
        parse_f64_fast(w3[2])?,
        parse_f64_fast(w3[3])?,
    ];
    let nval: usize = w3
        .get(4)
        .and_then(|s| s.parse::<i32>().ok())
        .filter(|&v| v > 0)
        .map_or(1, |v| v as usize);

    // Lines 4..6: Ni vx vy vz
    let mut dims = [0usize; 3];
    let mut axes = [[0.0f64; 3]; 3];
    let mut in_ang = false;
    for a in 0..3 {
        let line = cur.next_line()?;
        let w: Vec<&str> = line.split_whitespace().collect();
        if w.len() < 4 {
            return None;
        }
        let ni: i32 = w[0].parse().ok()?;
        if ni == 0 {
            return None;
        }
        if ni < 0 {
            in_ang = true;
        }
        dims[a] = ni.unsigned_abs() as usize;
        axes[a] = [
            parse_f64_fast(w[1])?,
            parse_f64_fast(w[2])?,
            parse_f64_fast(w[3])?,
        ];
    }

    if in_ang {
        for c in 0..3 {
            origin[c] *= ANG_TO_BOHR;
            for a in 0..3 {
                axes[a][c] *= ANG_TO_BOHR;
            }
        }
    }

    // Atom records: Z charge x y z
    let coord_to_ang = if in_ang { 1.0 } else { BOHR_TO_ANG };
    let mut atoms = Vec::with_capacity(natom);
    for _ in 0..natom {
        let line = cur.next_line()?;
        let w: Vec<&str> = line.split_whitespace().collect();
        if w.len() < 5 {
            return None;
        }
        let z: i32 = w[0].parse().ok()?;
        let x = parse_f64_fast(w[2])? * coord_to_ang;
        let y = parse_f64_fast(w[3])? * coord_to_ang;
        let zc = parse_f64_fast(w[4])? * coord_to_ang;
        atoms.push(Atom {
            s: atomic_number_symbol(z),
            p: [x as f32, y as f32, zc as f32],
        });
    }

    // Optional MO-index header (may wrap across multiple lines if many MOs)
    let mut mo_indices: Vec<i32> = Vec::new();
    if has_mo {
        let nmo_tok = cur.next_token()?;
        let nmo = parse_i32_bytes(nmo_tok)?;
        if nmo <= 0 {
            return None;
        }
        mo_indices.reserve(nmo as usize);
        for _ in 0..nmo {
            let tok = cur.next_token()?;
            mo_indices.push(parse_i32_bytes(tok)?);
        }
    }

    let npts = dims[0].checked_mul(dims[1])?.checked_mul(dims[2])?;
    let stride = if has_mo {
        mo_indices.len().max(1)
    } else {
        nval.max(1)
    };
    let total = npts.checked_mul(stride)?;

    let mut grids_data: Vec<Vec<f32>> = (0..stride).map(|_| Vec::with_capacity(npts)).collect();
    let mut read_count = 0usize;
    while read_count < total {
        let Some(tok) = cur.next_token() else {
            break;
        };
        let val = parse_f32_bytes(tok)?;
        grids_data[read_count % stride].push(val);
        read_count += 1;
    }
    if read_count < total {
        return None;
    }

    let meta_combined = format!("{comment1} {comment2} {file_hint}");
    let base_name = strip_cube_ext(file_hint);
    let mut grids = Vec::with_capacity(stride);
    for (s_idx, data) in grids_data.into_iter().enumerate() {
        let kind = detect_field_kind(&meta_combined, &data, has_mo);
        let label = if has_mo {
            let mo_num = mo_indices.get(s_idx).copied().unwrap_or((s_idx + 1) as i32);
            if stride == 1 && !base_name.is_empty() {
                format!("{base_name} (MO {mo_num})")
            } else {
                format!("MO {mo_num}")
            }
        } else if stride > 1 {
            if !base_name.is_empty() {
                format!("{base_name} [{}]", s_idx + 1)
            } else {
                format!("Field {}", s_idx + 1)
            }
        } else if !base_name.is_empty() {
            base_name.to_string()
        } else {
            let c2 = comment2.trim();
            if !c2.is_empty() {
                c2.chars().take(40).collect()
            } else {
                kind.label().to_string()
            }
        };
        grids.push(ScalarGrid::new(
            origin, axes, dims, data, kind, label, false,
        ));
    }

    Some(CubeData {
        structure: Structure {
            atoms,
            bonds: Vec::new(),
            cell: None,
        },
        grids,
    })
}

fn parse_cube_header_only<R: std::io::BufRead>(reader: &mut R) -> Option<Structure> {
    let mut buf = Vec::new();
    // Skip 2 comment lines
    for _ in 0..2 {
        crate::io::text::read_lossy_line(reader, &mut buf)?;
    }
    // Line 3: NAtoms Ox Oy Oz [NVal]
    let line = crate::io::text::read_lossy_line(reader, &mut buf)?;
    let w3: Vec<&str> = line.split_whitespace().collect();
    if w3.len() < 4 {
        return None;
    }
    let natom = w3[0].parse::<i32>().ok()?.unsigned_abs() as usize;
    if natom == 0 {
        return None;
    }
    // Lines 4..6: Ni vx vy vz (only need sign for unit detection)
    let mut in_ang = false;
    for _ in 0..3 {
        let line = crate::io::text::read_lossy_line(reader, &mut buf)?;
        let w: Vec<&str> = line.split_whitespace().collect();
        if w.len() < 4 {
            return None;
        }
        let ni: i32 = w[0].parse().ok()?;
        if ni == 0 {
            return None;
        }
        if ni < 0 {
            in_ang = true;
        }
    }
    let coord_to_ang = if in_ang { 1.0 } else { BOHR_TO_ANG };
    let mut atoms = Vec::with_capacity(natom);
    for _ in 0..natom {
        let line = crate::io::text::read_lossy_line(reader, &mut buf)?;
        let w: Vec<&str> = line.split_whitespace().collect();
        if w.len() < 5 {
            return None;
        }
        let z: i32 = w[0].parse().ok()?;
        let x = parse_f64_fast(w[2])? * coord_to_ang;
        let y = parse_f64_fast(w[3])? * coord_to_ang;
        let zc = parse_f64_fast(w[4])? * coord_to_ang;
        atoms.push(Atom {
            s: atomic_number_symbol(z),
            p: [x as f32, y as f32, zc as f32],
        });
    }
    Some(Structure {
        atoms,
        bonds: Vec::new(),
        cell: None,
    })
}

fn atomic_number_symbol(z: i32) -> String {
    if z >= 1 && (z as usize) <= elements::TABLE.len() {
        elements::TABLE[(z - 1) as usize].0.to_string()
    } else {
        "X".to_string()
    }
}

fn strip_cube_ext(name: &str) -> &str {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".cube") && name.len() > 5 {
        &name[..name.len() - 5]
    } else if lower.ends_with(".cub") && name.len() > 4 {
        &name[..name.len() - 4]
    } else {
        name
    }
}

fn parse_f64_fast(s: &str) -> Option<f64> {
    if let Ok(v) = s.parse::<f64>() {
        return Some(v);
    }
    s.replace(['D', 'd'], "e").parse::<f64>().ok()
}

/// Fast zero-allocation cursor over raw ASCII bytes (handles `\r\r\n`, `\r\n`, `\n`).
struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn next_line(&mut self) -> Option<String> {
        if self.pos >= self.buf.len() {
            return None;
        }
        let start = self.pos;
        while self.pos < self.buf.len() && self.buf[self.pos] != b'\n' {
            self.pos += 1;
        }
        let mut end = self.pos;
        if self.pos < self.buf.len() && self.buf[self.pos] == b'\n' {
            self.pos += 1;
        }
        while end > start && self.buf[end - 1] == b'\r' {
            end -= 1;
        }
        Some(String::from_utf8_lossy(&self.buf[start..end]).into_owned())
    }

    #[inline]
    fn next_token(&mut self) -> Option<&'a [u8]> {
        let len = self.buf.len();
        let mut p = self.pos;
        while p < len && self.buf[p].is_ascii_whitespace() {
            p += 1;
        }
        if p >= len {
            self.pos = p;
            return None;
        }
        let start = p;
        while p < len && !self.buf[p].is_ascii_whitespace() {
            p += 1;
        }
        self.pos = p;
        Some(&self.buf[start..p])
    }
}

#[inline]
fn parse_i32_bytes(tok: &[u8]) -> Option<i32> {
    std::str::from_utf8(tok).ok()?.parse::<i32>().ok()
}

/// Fast ASCII scientific-notation float parser for cube scalar payloads (handles `E`/`e`/`D`/`d`).
#[inline]
fn parse_f32_bytes(tok: &[u8]) -> Option<f32> {
    let len = tok.len();
    if len == 0 {
        return None;
    }
    let mut i = 0usize;
    let neg = match tok[0] {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };
    let mut mant: u64 = 0;
    let mut frac_digits: i32 = 0;
    let mut seen_dot = false;
    let mut seen_digit = false;
    let mut mant_digits = 0u32;

    while i < len {
        let b = tok[i];
        if b.is_ascii_digit() {
            seen_digit = true;
            if mant_digits < 16 {
                mant = mant * 10 + (b - b'0') as u64;
                mant_digits += 1;
                if seen_dot {
                    frac_digits += 1;
                }
            } else if !seen_dot {
                frac_digits -= 1;
            }
            i += 1;
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
            i += 1;
        } else if matches!(b, b'e' | b'E' | b'd' | b'D') {
            i += 1;
            break;
        } else {
            // Fallback for unusual tokens (NaN, inf, etc.)
            let s = std::str::from_utf8(tok).ok()?;
            return s.replace(['D', 'd'], "e").parse::<f32>().ok();
        }
    }
    if !seen_digit {
        return None;
    }

    let mut exp: i32 = 0;
    if i < len {
        let exp_neg = match tok[i] {
            b'-' => {
                i += 1;
                true
            }
            b'+' => {
                i += 1;
                false
            }
            _ => false,
        };
        if i >= len {
            return None;
        }
        while i < len {
            let b = tok[i];
            if !b.is_ascii_digit() {
                return None;
            }
            exp = exp.saturating_mul(10).saturating_add((b - b'0') as i32);
            i += 1;
        }
        if exp_neg {
            exp = -exp;
        }
    }

    let total_exp = exp - frac_digits;
    let mut val = mant as f64;
    if total_exp != 0 {
        val *= pow10_f64(total_exp);
    }
    if neg {
        val = -val;
    }
    Some(val as f32)
}

#[inline]
fn pow10_f64(e: i32) -> f64 {
    const POS: [f64; 23] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
        1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
    ];
    if (0..=22).contains(&e) {
        POS[e as usize]
    } else if (-22..0).contains(&e) {
        1.0 / POS[(-e) as usize]
    } else {
        10.0_f64.powi(e)
    }
}
