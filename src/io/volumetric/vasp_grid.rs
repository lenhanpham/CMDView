//! Parser for VASP periodic volumetric grid files:
//! `CHGCAR`, `CHG`, `PARCHG`, `LOCPOT`, `ELFCAR`, and `AECCAR0/1/2`.
//!
//! Reuses the POSCAR header parser in `io/formats/vasp.rs`, aligns grid axes to the canonical
//! crystal frame (`cell_vectors`), transposes VASP's x-fastest data order into `ScalarGrid`'s
//! x-outer/z-inner layout, scales charge densities by `1 / V_cell(Bohr^3)`, skips augmentation
//! occupancies, and exposes collinear magnetization (`SpinDensity`) or non-collinear `|m|` blocks.

use crate::chem::grid::{FieldKind, ScalarGrid, ANG_TO_BOHR};
use crate::io::cell::cell_vectors;
use crate::io::formats::{vasp, Structure};
use crate::io::text::read_lossy_line;
use crate::io::volumetric::FieldSource;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VaspGridFlavor {
    Charge,   // CHGCAR, CHG, PARCHG, AECCAR0/1/2 (stored as rho * V_cell -> divide by V_bohr)
    Locpot,   // LOCPOT (stored directly in eV)
    Elf,      // ELFCAR (dimensionless [0, 1])
}

/// Parsed VASP volumetric structure and periodic scalar grid(s).
pub(crate) struct VaspGridData {
    pub(crate) structure: Structure,
    pub(crate) grids: Vec<ScalarGrid>,
}

/// Read only the crystal structure from a VASP volumetric file (stops cleanly after atom coordinates).
pub(crate) fn load_vasp_grid_structure(path: &Path) -> Option<Structure> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    vasp::poscar_first_frame(&mut reader)
}

/// Read full periodic volumetric grid(s) from a VASP file.
pub(crate) fn load_vasp_grid_fields(path: &Path) -> Option<FieldSource> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("CHGCAR");
    let parsed = parse_vasp_grid_reader(&mut reader, fname)?;
    Some(FieldSource::Grids(parsed.grids))
}

/// Read both crystal structure and periodic grid(s) atomically from a single open file handle.
pub(crate) fn load_vasp_grid_snapshot(
    path: &Path,
) -> Result<(Structure, FieldSource), Option<String>> {
    let file = std::fs::File::open(path).map_err(|_| None)?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("CHGCAR");
    let parsed = parse_vasp_grid_reader(&mut reader, fname).ok_or(None)?;
    Ok((parsed.structure, FieldSource::Grids(parsed.grids)))
}

/// Detect whether a VASP file name/segment represents a volumetric grid format.
pub(crate) fn is_vasp_grid_segment(seg: &str) -> bool {
    matches!(
        seg,
        "chgcar" | "chg" | "parchg" | "locpot" | "elfcar" | "aeccar0" | "aeccar1" | "aeccar2"
    )
}

fn detect_flavor(file_hint: &str) -> VaspGridFlavor {
    let lower = file_hint.to_ascii_lowercase();
    if lower.contains("locpot") {
        VaspGridFlavor::Locpot
    } else if lower.contains("elfcar") || lower.contains("elf") {
        VaspGridFlavor::Elf
    } else {
        VaspGridFlavor::Charge
    }
}

/// Parse POSCAR header + 1 or more periodic grid blocks from any `BufRead`.
pub(crate) fn parse_vasp_grid_reader<R: BufRead>(
    reader: &mut R,
    file_hint: &str,
) -> Option<VaspGridData> {
    let structure = vasp::poscar_first_frame(reader)?;
    let cell = structure.cell?;
    let canon_ang = cell_vectors(cell)?;
    let lattice_bohr = [
        [
            canon_ang[0][0] as f64 * ANG_TO_BOHR,
            canon_ang[0][1] as f64 * ANG_TO_BOHR,
            canon_ang[0][2] as f64 * ANG_TO_BOHR,
        ],
        [
            canon_ang[1][0] as f64 * ANG_TO_BOHR,
            canon_ang[1][1] as f64 * ANG_TO_BOHR,
            canon_ang[1][2] as f64 * ANG_TO_BOHR,
        ],
        [
            canon_ang[2][0] as f64 * ANG_TO_BOHR,
            canon_ang[2][1] as f64 * ANG_TO_BOHR,
            canon_ang[2][2] as f64 * ANG_TO_BOHR,
        ],
    ];
    let cell_vol_bohr = det3(lattice_bohr).abs();
    if cell_vol_bohr <= 1e-12 {
        return None;
    }

    let mut buf = Vec::with_capacity(256);
    // Find first NGX NGY NGZ line (skipping blank line(s) after coordinates)
    let dims = loop {
        let line = read_lossy_line(reader, &mut buf)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(d) = parse_dims_line(trimmed) {
            break d;
        }
        return None;
    };

    let [nx, ny, nz] = dims;
    let npts = nx.checked_mul(ny)?.checked_mul(nz)?;
    if npts == 0 {
        return None;
    }

    let axes = [
        [
            lattice_bohr[0][0] / nx as f64,
            lattice_bohr[0][1] / nx as f64,
            lattice_bohr[0][2] / nx as f64,
        ],
        [
            lattice_bohr[1][0] / ny as f64,
            lattice_bohr[1][1] / ny as f64,
            lattice_bohr[1][2] / ny as f64,
        ],
        [
            lattice_bohr[2][0] / nz as f64,
            lattice_bohr[2][1] / nz as f64,
            lattice_bohr[2][2] / nz as f64,
        ],
    ];

    let flavor = detect_flavor(file_hint);
    let val_scale = match flavor {
        VaspGridFlavor::Charge => (1.0 / cell_vol_bohr) as f32,
        VaspGridFlavor::Locpot | VaspGridFlavor::Elf => 1.0,
    };

    let mut blocks: Vec<Vec<f32>> = Vec::new();
    let first = read_grid_block(reader, &mut buf, dims, val_scale)?;
    blocks.push(first);

    // Scan remaining stream for additional grid blocks with the same NGX NGY NGZ
    // (skipping `augmentation occupancies` and any short metadata lines in between).
    while let Some(line) = read_lossy_line(reader, &mut buf) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if parse_dims_line(trimmed) == Some(dims) {
            if let Some(blk) = read_grid_block(reader, &mut buf, dims, val_scale) {
                blocks.push(blk);
                if blocks.len() >= 4 {
                    break;
                }
            } else {
                break;
            }
        }
    }

    let base_name = if file_hint.is_empty() {
        match flavor {
            VaspGridFlavor::Charge => "CHGCAR",
            VaspGridFlavor::Locpot => "LOCPOT",
            VaspGridFlavor::Elf => "ELFCAR",
        }
    } else {
        file_hint
    };

    let mut grids = Vec::new();
    match flavor {
        VaspGridFlavor::Charge => {
            if let Some(total) = blocks.first().cloned() {
                grids.push(ScalarGrid::new(
                    [0.0; 3],
                    axes,
                    dims,
                    total,
                    FieldKind::Density,
                    base_name.to_string(),
                    true,
                ));
            }
            if blocks.len() == 2 {
                // Collinear spin-polarized CHGCAR: block 2 is magnetization density (rho_up - rho_down)
                grids.push(ScalarGrid::new(
                    [0.0; 3],
                    axes,
                    dims,
                    blocks.swap_remove(1),
                    FieldKind::SpinDensity,
                    format!("{base_name} (Spin)"),
                    true,
                ));
            } else if blocks.len() >= 4 {
                // Non-collinear CHGCAR: blocks 1, 2, 3 are mx, my, mz -> expose |m| magnitude and mz
                let (mx, my, mz) = (&blocks[1], &blocks[2], &blocks[3]);
                let mag: Vec<f32> = (0..npts)
                    .map(|idx| (mx[idx] * mx[idx] + my[idx] * my[idx] + mz[idx] * mz[idx]).sqrt())
                    .collect();
                grids.push(ScalarGrid::new(
                    [0.0; 3],
                    axes,
                    dims,
                    mag,
                    FieldKind::SpinDensity,
                    format!("{base_name} (|m|)"),
                    true,
                ));
                grids.push(ScalarGrid::new(
                    [0.0; 3],
                    axes,
                    dims,
                    blocks[3].clone(),
                    FieldKind::SpinDensity,
                    format!("{base_name} (mz)"),
                    true,
                ));
            }
        }
        VaspGridFlavor::Locpot => {
            for (idx, blk) in blocks.into_iter().enumerate() {
                let lbl = if idx == 0 {
                    base_name.to_string()
                } else {
                    format!("{base_name} (Spin {})", idx + 1)
                };
                grids.push(
                    ScalarGrid::new(
                        [0.0; 3],
                        axes,
                        dims,
                        blk,
                        FieldKind::Potential,
                        lbl,
                        true,
                    )
                    .with_native_ev(true),
                );
            }
        }
        VaspGridFlavor::Elf => {
            for (idx, blk) in blocks.into_iter().enumerate() {
                let lbl = if idx == 0 {
                    base_name.to_string()
                } else {
                    format!("{base_name} (Spin {})", idx + 1)
                };
                grids.push(ScalarGrid::new(
                    [0.0; 3],
                    axes,
                    dims,
                    blk,
                    FieldKind::Elf,
                    lbl,
                    true,
                ));
            }
        }
    }

    if grids.is_empty() {
        return None;
    }

    Some(VaspGridData {
        structure,
        grids,
    })
}

fn parse_dims_line(line: &str) -> Option<[usize; 3]> {
    let mut it = line.split_whitespace();
    let nx: usize = it.next()?.parse().ok()?;
    let ny: usize = it.next()?.parse().ok()?;
    let nz: usize = it.next()?.parse().ok()?;
    if it.next().is_some() || nx < 2 || ny < 2 || nz < 2 {
        return None;
    }
    Some([nx, ny, nz])
}

/// Read `nx * ny * nz` floats in VASP's x-fastest order and transpose into x-outer / z-inner.
fn read_grid_block<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    dims: [usize; 3],
    val_scale: f32,
) -> Option<Vec<f32>> {
    let [nx, ny, nz] = dims;
    let npts = nx * ny * nz;
    let mut out = vec![0.0f32; npts];
    let mut count = 0usize;

    while count < npts {
        buf.clear();
        let n_read = reader.read_until(b'\n', buf).ok()?;
        if n_read == 0 {
            return None;
        }
        let mut p = 0usize;
        let len = buf.len();
        while p < len && count < npts {
            while p < len && buf[p].is_ascii_whitespace() {
                p += 1;
            }
            if p >= len {
                break;
            }
            let start = p;
            while p < len && !buf[p].is_ascii_whitespace() {
                p += 1;
            }
            let v = parse_f32_ascii(&buf[start..p])? * val_scale;
            // VASP linear order: count = (k * ny + j) * nx + i
            let i = count % nx;
            let rem = count / nx;
            let j = rem % ny;
            let k = rem / ny;
            out[(i * ny + j) * nz + k] = v;
            count += 1;
        }
    }
    Some(out)
}

#[inline]
fn det3(m: [[f64; 3]; 3]) -> f64 {
    let a = m[0];
    let b = m[1];
    let c = m[2];
    a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

#[inline]
fn parse_f32_ascii(tok: &[u8]) -> Option<f32> {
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
        val *= 10.0_f64.powi(total_exp);
    }
    if neg {
        val = -val;
    }
    Some(val as f32)
}
