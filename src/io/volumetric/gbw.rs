//! Native binary ORCA `.gbw` (Geometry-Basis-Wavefunction) checkpoint parser.

use std::fmt;
use std::io::Read as _;
use std::path::Path;

use crate::chem::{
    Atom, Wavefunction,
    basis::{
        Orbital, OrbitalOccupationKind, Shell, ShellConvention, Spin, max_orthonormality_error,
    },
    elements,
    grid::BOHR_TO_ANG,
};
use crate::io::formats::Structure;

use super::FieldSource;

const GBW_MAGIC: u64 = 0xFFFF_FFFF_FFFF_FFFF;
const ATOM_RECORD_BYTES_V2: usize = 56;
const ATOM_RECORD_BYTES_LEGACY: usize = 68;
const SHELL_MAX_SLOTS: usize = 37;
const SHELL_SLOTS_COMPACT: usize = 32;
const PREFIXED_HEADER_BYTES: usize = 24;
const MAX_SUPPORTED_L: u32 = 6;
const MAX_HEADER_PROBE_L: i32 = 10;
const MAX_ATOMIC_NUMBER: i32 = 118;

const MAX_GBW_FILE_BYTES: u64 = if cfg!(target_pointer_width = "64") {
    512 * 1024 * 1024
} else {
    256 * 1024 * 1024
};
const MAX_GBW_ATOMS: usize = 8_192;
const MAX_GBW_SHELLS: usize = if cfg!(target_pointer_width = "64") {
    16_384
} else {
    4_096
};
const MAX_GBW_BASIS_FUNCTIONS: usize = if cfg!(target_pointer_width = "64") {
    16_384
} else {
    4_096
};
const MAX_GBW_ORBITALS: usize = 2 * MAX_GBW_BASIS_FUNCTIONS;
const MAX_GBW_ORBITAL_FLOATS: usize = if cfg!(target_pointer_width = "64") {
    64 * 1024 * 1024
} else {
    16 * 1024 * 1024
};
const MAX_GBW_DECODED_BYTES: usize = if cfg!(target_pointer_width = "64") {
    512 * 1024 * 1024
} else {
    96 * 1024 * 1024
};
const MAX_GBW_CALIBRATION_WORK: u64 = 400_000_000;
/// Total non-zero Cartesian monomial terms summed across the `2l + 1` real solid harmonics (`l = 0..=6`).
const SPH_CART_TERM_COUNT: [u64; 7] = [1, 3, 8, 17, 29, 45, 72];

/// Structured load failure for binary `.gbw` checkpoint files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GbwError {
    Io(String),
    InvalidMagic,
    TextWrapper(&'static str),
    UnsupportedVersion(u64),
    UnsupportedAngularMomentum { l: u32 },
    LimitExceeded(String),
    Corrupt(String),
}

impl fmt::Display for GbwError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::InvalidMagic => write!(f, "not a valid ORCA .gbw binary checkpoint"),
            Self::TextWrapper(msg) => write!(f, "{msg}"),
            Self::UnsupportedVersion(ver) => write!(
                f,
                "unsupported .gbw format version 0x{ver:X} (ORCA 4.2–7+ checkpoints are supported; convert unrecognized files to .molden.input)"
            ),
            Self::UnsupportedAngularMomentum { l } => {
                let sym = match l {
                    5 => "h",
                    6 => "i",
                    7 => "k",
                    8 => "l",
                    9 => "m",
                    10 => "n",
                    _ => "high-l",
                };
                write!(
                    f,
                    "unsupported basis angular momentum l={l} ({sym} shell); s..i shells (l <= 6) are currently supported"
                )
            }
            Self::LimitExceeded(msg) => {
                write!(f, "checkpoint exceeds supported viewer limit: {msg}")
            }
            Self::Corrupt(msg) => write!(f, "corrupt .gbw data: {msg}"),
        }
    }
}

#[cfg(test)]
type GbwReadHook = Box<dyn FnMut(&Path)>;

#[cfg(test)]
std::thread_local! {
    static TEST_AFTER_GBW_READ_HOOK: std::cell::RefCell<Option<GbwReadHook>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_test_gbw_read_hook<R>(
    hook: impl FnMut(&Path) + 'static,
    f: impl FnOnce() -> R,
) -> R {
    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            TEST_AFTER_GBW_READ_HOOK.with(|slot| {
                *slot.borrow_mut() = None;
            });
        }
    }
    TEST_AFTER_GBW_READ_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(hook));
    });
    let _guard = ResetGuard;
    f()
}

fn read_gbw_file_bounded(path: &Path) -> Result<Vec<u8>, GbwError> {
    let file = std::fs::File::open(path).map_err(|e| GbwError::Io(e.to_string()))?;
    let hint_len = file.metadata().ok().map_or(0, |m| m.len());
    if hint_len > MAX_GBW_FILE_BYTES {
        return Err(GbwError::LimitExceeded(format!(
            "file size ({hint_len} bytes) exceeds {} MiB limit",
            MAX_GBW_FILE_BYTES / (1024 * 1024)
        )));
    }
    let mut bytes = Vec::with_capacity(hint_len as usize);
    file.take(MAX_GBW_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| GbwError::Io(e.to_string()))?;
    if bytes.len() as u64 > MAX_GBW_FILE_BYTES {
        return Err(GbwError::LimitExceeded(format!(
            "file size exceeds {} MiB limit",
            MAX_GBW_FILE_BYTES / (1024 * 1024)
        )));
    }
    #[cfg(test)]
    TEST_AFTER_GBW_READ_HOOK.with(|slot| {
        if let Some(hook) = slot.borrow_mut().as_mut() {
            hook(path);
        }
    });
    Ok(bytes)
}

pub(crate) fn load_gbw_structure(path: &Path) -> Option<Structure> {
    let bytes = read_gbw_file_bounded(path).ok()?;
    parse_gbw_structure_bytes(&bytes).ok()
}

fn occ_kind_for_path(path: &Path) -> OrbitalOccupationKind {
    if crate::io::formats::format_id(path) == "unso" {
        OrbitalOccupationKind::SpinDensity
    } else {
        OrbitalOccupationKind::TotalElectron
    }
}

pub(crate) fn load_gbw_fields(path: &Path) -> Option<FieldSource> {
    parse_gbw_file(path).ok().map(FieldSource::Wavefunction)
}

pub(crate) fn load_gbw_snapshot(path: &Path) -> Result<(Structure, FieldSource), GbwError> {
    let bytes = read_gbw_file_bounded(path)?;
    let wf = parse_gbw_bytes_with_kind(&bytes, occ_kind_for_path(path))?;
    let structure = Structure {
        atoms: wf.atoms.clone(),
        bonds: Vec::new(),
        cell: None,
    };
    Ok((structure, FieldSource::Wavefunction(wf)))
}

pub(crate) fn diagnose_gbw_error(path: &Path) -> Option<String> {
    parse_gbw_file(path).err().map(|e| e.to_string())
}

pub(crate) fn parse_gbw_file(path: &Path) -> Result<Wavefunction, GbwError> {
    let bytes = read_gbw_file_bounded(path)?;
    parse_gbw_bytes_with_kind(&bytes, occ_kind_for_path(path))
}

struct BinSlice<'a> {
    buf: &'a [u8],
}

impl<'a> BinSlice<'a> {
    fn check_span(&self, off: usize, count: usize, elem_size: usize) -> Result<usize, GbwError> {
        let byte_len = count
            .checked_mul(elem_size)
            .ok_or_else(|| GbwError::Corrupt(format!("dimension overflow at offset {off}")))?;
        let end = off
            .checked_add(byte_len)
            .ok_or_else(|| GbwError::Corrupt(format!("offset overflow at {off}")))?;
        if end > self.buf.len() {
            return Err(GbwError::Corrupt(format!(
                "unexpected EOF at offset {off} (need {byte_len} bytes, file has {})",
                self.buf.len()
            )));
        }
        Ok(end)
    }

    fn u64_at(&self, off: usize) -> Result<u64, GbwError> {
        let end = self.check_span(off, 1, 8)?;
        Ok(u64::from_le_bytes(self.buf[off..end].try_into().unwrap()))
    }

    fn i64_at(&self, off: usize) -> Result<i64, GbwError> {
        let end = self.check_span(off, 1, 8)?;
        Ok(i64::from_le_bytes(self.buf[off..end].try_into().unwrap()))
    }

    fn i32_at(&self, off: usize) -> Result<i32, GbwError> {
        let end = self.check_span(off, 1, 4)?;
        Ok(i32::from_le_bytes(self.buf[off..end].try_into().unwrap()))
    }

    fn f64_at(&self, off: usize) -> Result<f64, GbwError> {
        let end = self.check_span(off, 1, 8)?;
        Ok(f64::from_le_bytes(self.buf[off..end].try_into().unwrap()))
    }

    fn f64_vec(&self, off: usize, count: usize) -> Result<Vec<f64>, GbwError> {
        let end = self.check_span(off, count, 8)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in self.buf[off..end].as_chunks::<8>().0 {
            let v = f64::from_le_bytes(chunk);
            if !v.is_finite() {
                return Err(GbwError::Corrupt(format!(
                    "non-finite floating-point value at offset {off}"
                )));
            }
            out.push(v);
        }
        Ok(out)
    }

    fn i32_vec(&self, off: usize, count: usize) -> Result<Vec<i32>, GbwError> {
        let end = self.check_span(off, count, 4)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in self.buf[off..end].as_chunks::<4>().0 {
            out.push(i32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    /// Decode a 24-byte `[elem_size: i64, dim1: i64, dim2: i64]` prefixed array header and
    /// validate that its payload fits inside `self.buf`.
    fn prefixed_header(&self, off: usize) -> Result<(usize, usize, usize, usize, usize), GbwError> {
        let elem = self.i64_at(off)?;
        let d1 = self.i64_at(off + 8)?;
        let d2 = self.i64_at(off + 16)?;
        if elem != 4 && elem != 8 {
            return Err(GbwError::Corrupt(format!(
                "invalid prefixed array element size {elem} at offset {off}"
            )));
        }
        if d1 < 0 || d2 < 0 {
            return Err(GbwError::Corrupt(format!(
                "negative prefixed array dimensions [{d1}, {d2}] at offset {off}"
            )));
        }
        let d1u = usize::try_from(d1)
            .map_err(|_| GbwError::Corrupt(format!("dimension overflow {d1} at offset {off}")))?;
        let d2u = usize::try_from(d2)
            .map_err(|_| GbwError::Corrupt(format!("dimension overflow {d2} at offset {off}")))?;
        let count = d1u.checked_mul(d2u).ok_or_else(|| {
            GbwError::Corrupt(format!("prefixed dimension product overflow at offset {off}"))
        })?;
        let data_off = off
            .checked_add(PREFIXED_HEADER_BYTES)
            .ok_or_else(|| GbwError::Corrupt(format!("header offset overflow at {off}")))?;
        let end = self.check_span(data_off, count, elem as usize)?;
        Ok((elem as usize, d1u, d2u, count, end))
    }
}

struct RawGbwAtom {
    z: i32,
    nuclear_charge: f64,
    xyz_bohr: [f64; 3],
}

struct RawGbwShell {
    atom_idx: usize,
    l: u8,
    exps: Vec<f64>,
    coefs: Vec<f64>,
}

struct GbwPreamble {
    prefixed: bool,
    atoms: Vec<Atom>,
    coords_bohr: Vec<[f64; 3]>,
    nuclear_charges: Vec<f64>,
    mapped_shells: Vec<RawGbwShell>,
    n_ao: usize,
    mo_cursor: usize,
    n_spin: usize,
    n_mo: usize,
    total_mos: usize,
}

fn check_calibration_work_budget(
    mapped_shells: &[RawGbwShell],
    coords_bohr: &[[f64; 3]],
    max_trials: u64,
) -> Result<(), GbwError> {
    let min_exps: Vec<f64> = mapped_shells
        .iter()
        .map(|s| s.exps.iter().copied().fold(f64::INFINITY, f64::min))
        .collect();
    let mut total_work = 0_u64;
    for (sa, sha) in mapped_shells.iter().enumerate() {
        let ca = coords_bohr[sha.atom_idx];
        let la = sha.l as usize;
        let n_prim_a = sha.exps.len() as u64;
        let n_cart_a = ((la as u64 + 1) * (la as u64 + 2)) / 2;
        let sph_a = SPH_CART_TERM_COUNT[la.min(6)];
        let min_ea = min_exps[sa];

        for (sb, shb) in mapped_shells.iter().enumerate().skip(sa) {
            let cb = coords_bohr[shb.atom_idx];
            let dx = ca[0] - cb[0];
            let dy = ca[1] - cb[1];
            let dz = ca[2] - cb[2];
            let rab2 = dx * dx + dy * dy + dz * dz;
            let min_eb = min_exps[sb];
            if min_ea > 0.0 && min_eb > 0.0 && (min_ea * min_eb / (min_ea + min_eb)) * rab2 > 60.0 {
                continue;
            }
            let lb = shb.l as usize;
            let n_prim_b = shb.exps.len() as u64;
            let n_cart_b = ((lb as u64 + 1) * (lb as u64 + 2)) / 2;
            let sph_b = SPH_CART_TERM_COUNT[lb.min(6)];
            let pair_work = (n_prim_a * n_prim_b)
                .saturating_mul(n_cart_a * n_cart_b)
                .saturating_add(sph_a * sph_b);
            total_work = total_work.saturating_add(pair_work.saturating_mul(max_trials));
            if total_work > MAX_GBW_CALIBRATION_WORK {
                return Err(GbwError::LimitExceeded(format!(
                    "basis overlap calibration work exceeds budget ({} shells)",
                    mapped_shells.len()
                )));
            }
        }
    }
    Ok(())
}

/// Detect common non-binary text wrappers accidentally saved with a `.gbw` extension
/// (such as GitHub HTML blob pages from "Save link as..." or unpulled Git LFS pointer files).
fn detect_non_binary_wrapper(bytes: &[u8]) -> Option<&'static str> {
    let head = &bytes[..bytes.len().min(512)];
    let head = head.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(head);
    let trimmed = head.trim_ascii_start();
    let starts_ci = |pat: &[u8]| {
        trimmed
            .get(..pat.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(pat))
    };
    if starts_ci(b"<!doctype html") || starts_ci(b"<html") {
        return Some(
            "file contains HTML web page text instead of binary .gbw data (if downloaded from GitHub, open the file and click 'Download raw file' rather than 'Save link as')",
        );
    }
    if starts_ci(b"{\"payload\":") {
        return Some(
            "file contains a GitHub JSON web response instead of binary .gbw data (download the raw binary file instead)",
        );
    }
    if starts_ci(b"version https://git-lfs.github.com/spec/v1") {
        return Some(
            "file is a Git LFS text pointer instead of binary .gbw data (run 'git lfs pull' or download the raw binary file)",
        );
    }
    None
}

/// Probe an unversioned pre-6.1 `.gbw` pointer header (`[name_off, geom_off, basis_off, mo_off, ecp_off]`
/// at `0x00..0x28`) and cross-check block counts so arbitrary non-GBW files remain `InvalidMagic`.
fn probe_unversioned_header(
    r: &BinSlice<'_>,
) -> Option<(usize, usize, usize, usize, Option<usize>)> {
    let len = r.buf.len();
    if len < 0x28 {
        return None;
    }
    let name_off = usize::try_from(r.u64_at(0x00).ok()?).ok()?;
    let geom_off = usize::try_from(r.u64_at(0x08).ok()?).ok()?;
    let basis_off = usize::try_from(r.u64_at(0x10).ok()?).ok()?;
    let mo_off = usize::try_from(r.u64_at(0x18).ok()?).ok()?;
    let raw_ecp = r.u64_at(0x20).ok()?;

    if !(0x20..=4096).contains(&name_off) || name_off >= len {
        return None;
    }
    let name_window = &r.buf[name_off..len.min(name_off + 4096)];
    let nul_pos = name_window.iter().position(|&b| b == 0)?;
    // Accept both UTF-8 and Windows 8-bit ANSI/DBCS local codepage paths (>= 0x80) while rejecting
    // empty names, leading whitespace, and ASCII control bytes.
    let stem_bytes = &name_window[..nul_pos];
    if stem_bytes.is_empty()
        || stem_bytes[0].is_ascii_whitespace()
        || stem_bytes.iter().any(|&b| b.is_ascii_control())
    {
        return None;
    }

    if geom_off <= 0x20
        || basis_off <= 0x20
        || mo_off <= 0x20
        || geom_off >= len
        || basis_off >= len
        || mo_off >= len
        || geom_off == basis_off
        || geom_off == mo_off
        || basis_off == mo_off
    {
        return None;
    }

    let n_atoms = r.i32_at(geom_off).ok()?;
    if !(1..=1_000_000).contains(&n_atoms) {
        return None;
    }
    let basis_atoms = basis_off.checked_add(4).and_then(|o| r.i32_at(o).ok())?;
    if !(1..=n_atoms).contains(&basis_atoms) {
        return None;
    }
    let first_atom_idx = basis_off.checked_add(8).and_then(|o| r.i32_at(o).ok())?;
    let first_n_shells = basis_off.checked_add(12).and_then(|o| r.i32_at(o).ok())?;
    if !(0..n_atoms).contains(&first_atom_idx) || first_n_shells < 0 {
        return None;
    }
    let n_spin = r.i32_at(mo_off).ok()?;
    let n_mo = mo_off.checked_add(4).and_then(|o| r.i32_at(o).ok())?;
    if !(1..=8).contains(&n_spin) || n_mo <= 0 {
        return None;
    }
    let ecp_off = if raw_ecp == 0 {
        None
    } else {
        usize::try_from(raw_ecp)
            .ok()
            .filter(|&off| off > 0x20 && off < len)
    };
    Some((name_off, geom_off, basis_off, mo_off, ecp_off))
}

/// Auto-detect primitive slot capacity per shell record (`37` slots = 608 B in ORCA 5.0+,
/// `32` slots = 528 B in ORCA 4.2) by validating cumulative spherical first-AO indices,
/// non-zero contraction coefficients, and zero-initialized unused primitive slots.
fn detect_shell_slots(
    r: &BinSlice<'_>,
    basis_offset: usize,
    n_atoms: usize,
    basis_n_atoms: usize,
) -> Result<Option<usize>, GbwError> {
    let mut detected = None;
    'candidate: for slots in [SHELL_MAX_SLOTS, SHELL_SLOTS_COMPACT] {
        let stride = 16 + slots * 16;
        let Some(mut cursor) = basis_offset.checked_add(8) else {
            continue;
        };
        let mut expected_first_ao = 0usize;
        let mut total_shells = 0usize;
        let mut seen_atoms = vec![false; n_atoms];
        for _ in 0..basis_n_atoms {
            let (Ok(atom_idx_i), Some(Ok(n_shells_i))) =
                (r.i32_at(cursor), cursor.checked_add(4).map(|o| r.i32_at(o)))
            else {
                continue 'candidate;
            };
            if atom_idx_i < 0 || (atom_idx_i as usize) >= n_atoms || n_shells_i < 0 {
                continue 'candidate;
            }
            if std::mem::replace(&mut seen_atoms[atom_idx_i as usize], true) {
                continue 'candidate;
            }
            let n_shells = n_shells_i as usize;
            total_shells = total_shells.saturating_add(n_shells);
            if total_shells > MAX_GBW_SHELLS {
                continue 'candidate;
            }
            let Some(after_hdr) = cursor.checked_add(8) else {
                continue 'candidate;
            };
            cursor = after_hdr;
            if r.check_span(cursor, n_shells, stride).is_err() {
                continue 'candidate;
            }
            for _ in 0..n_shells {
                let (Ok(l_i), Ok(first_ao_i), Ok(n_prim_i)) = (
                    r.i32_at(cursor),
                    r.i32_at(cursor + 4),
                    r.i32_at(cursor + 8),
                ) else {
                    continue 'candidate;
                };
                if !(0..=MAX_HEADER_PROBE_L).contains(&l_i)
                    || first_ao_i < 0
                    || (first_ao_i as usize) != expected_first_ao
                    || n_prim_i <= 0
                    || (n_prim_i as usize) > slots
                {
                    continue 'candidate;
                }
                let n_prim = n_prim_i as usize;
                let exp_base = cursor + 16;
                let coef_base = cursor + 16 + slots * 8;
                let (Ok(exps), Ok(coefs)) =
                    (r.f64_vec(exp_base, n_prim), r.f64_vec(coef_base, n_prim))
                else {
                    continue 'candidate;
                };
                if exps.iter().any(|&e| e <= 0.0) || coefs.iter().all(|&c| c == 0.0) {
                    continue 'candidate;
                }
                for unused in n_prim..slots {
                    let e_pad = r.f64_at(exp_base + unused * 8).unwrap_or(1.0);
                    let c_pad = r.f64_at(coef_base + unused * 8).unwrap_or(1.0);
                    if e_pad != 0.0 || c_pad != 0.0 {
                        continue 'candidate;
                    }
                }
                expected_first_ao += 2 * (l_i as usize) + 1;
                cursor += stride;
            }
        }
        if expected_first_ao > 0 && detected.replace(slots).is_some() {
            return Err(GbwError::Corrupt(
                "ambiguous shell layout: both 32 and 37 primitive slots fit the basis section"
                    .into(),
            ));
        }
    }
    Ok(detected)
}

fn parse_gbw_preamble(bytes: &[u8]) -> Result<GbwPreamble, GbwError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum GbwLayout {
        /// Unversioned pointer table (`0x00..0x20`), 68-byte AoS atoms, 8-byte MO header.
        UnversionedLegacy,
        /// Magic header (`major == 2`), 56-byte AoS atoms, 12-byte MO header.
        MagicRawV2,
        /// Magic header (`major >= 3`), 24-byte prefixed SoA/MO arrays, 12-byte MO header.
        MagicPrefixedV3,
    }

    if bytes.len() < 8 {
        if let Some(msg) = detect_non_binary_wrapper(bytes) {
            return Err(GbwError::TextWrapper(msg));
        }
        return Err(GbwError::InvalidMagic);
    }
    let r = BinSlice { buf: bytes };
    let (layout, offsets, extra_offsets) = if r.u64_at(0x00)? == GBW_MAGIC {
        let format_version = r.u64_at(0x08)?;
        let major = format_version >> 16;
        let layout = match major {
            2 => GbwLayout::MagicRawV2,
            3.. => GbwLayout::MagicPrefixedV3,
            _ => return Err(GbwError::UnsupportedVersion(format_version)),
        };
        let to_off = |raw: u64, label: &str| -> Result<usize, GbwError> {
            let off = usize::try_from(raw)
                .map_err(|_| GbwError::Corrupt(format!("{label} pointer overflow")))?;
            if off < 0x38 || off >= bytes.len() {
                return Err(GbwError::Corrupt(format!(
                    "missing or out-of-range {label} pointer 0x{raw:X}"
                )));
            }
            Ok(off)
        };
        let opt_off = |pos: usize| -> Option<usize> {
            r.u64_at(pos)
                .ok()
                .filter(|&v| v != 0)
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&off| off >= 0x38 && off < bytes.len())
        };
        let offsets = [
            to_off(r.u64_at(0x20)?, "geometry")?,
            to_off(r.u64_at(0x28)?, "basis")?,
            to_off(r.u64_at(0x30)?, "orbital")?,
        ];
        (layout, offsets, [opt_off(0x18), opt_off(0x38), opt_off(0x40)])
    } else if let Some((name, g, b, m, ecp)) = probe_unversioned_header(&r) {
        (GbwLayout::UnversionedLegacy, [g, b, m], [Some(name), ecp, None])
    } else {
        if let Some(msg) = detect_non_binary_wrapper(bytes) {
            return Err(GbwError::TextWrapper(msg));
        }
        return Err(GbwError::InvalidMagic);
    };
    let [geom_offset, basis_offset, mo_offset] = offsets;
    if geom_offset == basis_offset
        || geom_offset == mo_offset
        || basis_offset == mo_offset
        || extra_offsets
            .into_iter()
            .flatten()
            .any(|ext| [geom_offset, basis_offset, mo_offset].contains(&ext))
    {
        return Err(GbwError::Corrupt("overlapping section pointers".into()));
    }
    let prefixed = layout == GbwLayout::MagicPrefixedV3;

    // 1. Geometry section
    let n_atoms_i = r.i32_at(geom_offset)?;
    if n_atoms_i <= 0 {
        return Err(GbwError::Corrupt(format!("invalid atom count {n_atoms_i}")));
    }
    let n_atoms = n_atoms_i as usize;
    if n_atoms > MAX_GBW_ATOMS {
        return Err(GbwError::LimitExceeded(format!(
            "atom count ({n_atoms}) exceeds maximum ({MAX_GBW_ATOMS})"
        )));
    }
    let raw_atoms: Vec<RawGbwAtom> = if prefixed {
        let mut cur = geom_offset + 4;
        let (elem, _d1, _d2, count, next) = r.prefixed_header(cur)?;
        let expected_coords = n_atoms
            .checked_mul(3)
            .ok_or_else(|| GbwError::Corrupt("atom coordinate count overflow".into()))?;
        if elem != 8 || count != expected_coords {
            return Err(GbwError::Corrupt(format!(
                "geometry coordinates header mismatch (got elem={elem}, count={count}, expected 8 and {expected_coords})"
            )));
        }
        let coords = r.f64_vec(cur + PREFIXED_HEADER_BYTES, count)?;
        cur = next;

        let read_atom_f64 = |cur: &mut usize, what: &str| -> Result<Vec<f64>, GbwError> {
            let (elem, _d1, _d2, count, next) = r.prefixed_header(*cur)?;
            if elem != 8 || count != n_atoms {
                return Err(GbwError::Corrupt(format!(
                    "geometry {what} vector mismatch (got elem={elem}, count={count}, expected {n_atoms})"
                )));
            }
            let v = r.f64_vec(*cur + PREFIXED_HEADER_BYTES, count)?;
            *cur = next;
            Ok(v)
        };
        let charges = read_atom_f64(&mut cur, "nuclear-charge")?;
        let _tags = read_atom_f64(&mut cur, "tag")?;
        let _masses = read_atom_f64(&mut cur, "mass")?;
        let (elem, _d1, _d2, count, _next) = r.prefixed_header(cur)?;
        if elem != 4 || count != n_atoms {
            return Err(GbwError::Corrupt(format!(
                "geometry atomic-number vector mismatch (got elem={elem}, count={count}, expected {n_atoms})"
            )));
        }
        let numbers = r.i32_vec(cur + PREFIXED_HEADER_BYTES, count)?;
        (0..n_atoms)
            .map(|i| RawGbwAtom {
                z: numbers[i],
                nuclear_charge: charges[i],
                xyz_bohr: [coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]],
            })
            .collect()
    } else {
        let atom_stride = if layout == GbwLayout::UnversionedLegacy {
            ATOM_RECORD_BYTES_LEGACY
        } else {
            ATOM_RECORD_BYTES_V2
        };
        let start = geom_offset + 4;
        r.check_span(start, n_atoms, atom_stride)?;
        let mut list = Vec::with_capacity(n_atoms);
        for i in 0..n_atoms {
            let base = start + i * atom_stride;
            let xyz = r.f64_vec(base, 3)?;
            let charge = r.f64_at(base + 24)?;
            if !charge.is_finite() {
                return Err(GbwError::Corrupt("non-finite nuclear charge".into()));
            }
            let z = r.i32_at(base + 48)?;
            list.push(RawGbwAtom {
                z,
                nuclear_charge: charge,
                xyz_bohr: [xyz[0], xyz[1], xyz[2]],
            });
        }
        list
    };

    // 2. Basis set section
    // Sections can appear in either order, and ECP / auxiliary blocks can follow the shell records.
    let basis_end = [geom_offset, mo_offset]
        .into_iter()
        .chain(extra_offsets.into_iter().flatten())
        .filter(|&off| off > basis_offset)
        .min()
        .unwrap_or(bytes.len());
    let basis = BinSlice {
        buf: &bytes[..basis_end],
    };
    let basis_n_atoms_i = basis.i32_at(basis_offset + 4)?;
    if basis_n_atoms_i <= 0 || basis_n_atoms_i > n_atoms_i {
        return Err(GbwError::Corrupt(format!(
            "basis atom count ({basis_n_atoms_i}) out of range for geometry atom count ({n_atoms_i})"
        )));
    }
    let basis_n_atoms = basis_n_atoms_i as usize;
    let detected_slots = match layout {
        GbwLayout::MagicRawV2 | GbwLayout::MagicPrefixedV3 => Some(SHELL_MAX_SLOTS),
        GbwLayout::UnversionedLegacy => {
            detect_shell_slots(&basis, basis_offset, n_atoms, basis_n_atoms)?
        }
    };
    // Preserve detailed errors (such as unsupported angular momentum) for malformed records.
    let shell_slots = detected_slots.unwrap_or(SHELL_MAX_SLOTS);
    let shell_record_bytes = 16 + shell_slots * 16;

    let mut shells_per_raw_atom = vec![0usize; n_atoms];
    let mut seen_basis_atom = vec![false; n_atoms];
    let mut raw_shells: Vec<(usize, u8, Vec<f64>, Vec<f64>)> = Vec::new();
    let mut expected_first_ao = 0usize;
    let mut cursor = basis_offset + 8;
    for _ in 0..basis_n_atoms {
        let atom_idx_i = basis.i32_at(cursor)?;
        let n_shells_i = basis.i32_at(cursor + 4)?;
        cursor += 8;
        if atom_idx_i < 0 || (atom_idx_i as usize) >= n_atoms || n_shells_i < 0 {
            return Err(GbwError::Corrupt(format!(
                "invalid basis atom header (atom={atom_idx_i}, shells={n_shells_i})"
            )));
        }
        let atom_idx = atom_idx_i as usize;
        if std::mem::replace(&mut seen_basis_atom[atom_idx], true) {
            return Err(GbwError::Corrupt(format!(
                "duplicate basis atom header for atom {atom_idx}"
            )));
        }
        let n_shells = n_shells_i as usize;
        basis.check_span(cursor, n_shells, shell_record_bytes)?;
        if raw_shells.len().saturating_add(n_shells) > MAX_GBW_SHELLS {
            return Err(GbwError::LimitExceeded(format!(
                "shell count exceeds maximum ({MAX_GBW_SHELLS})"
            )));
        }
        for _ in 0..n_shells {
            let l_i = basis.i32_at(cursor)?;
            if l_i < 0 {
                return Err(GbwError::Corrupt(format!("negative shell angular momentum {l_i}")));
            }
            let l_u = l_i as u32;
            if l_u > MAX_SUPPORTED_L {
                return Err(GbwError::UnsupportedAngularMomentum { l: l_u });
            }
            let first_ao_i = basis.i32_at(cursor + 4)?;
            let dim = 2 * (l_u as usize) + 1;
            if first_ao_i < 0 || (first_ao_i as usize) != expected_first_ao {
                return Err(GbwError::Corrupt(format!(
                    "shell (atom {atom_idx}, l={l_u}) has stored first-AO index {first_ao_i}, expected {expected_first_ao}; only spherical-harmonic basis sets are supported"
                )));
            }
            if expected_first_ao + dim > MAX_GBW_BASIS_FUNCTIONS {
                return Err(GbwError::LimitExceeded(format!(
                    "basis function count exceeds maximum ({MAX_GBW_BASIS_FUNCTIONS})"
                )));
            }
            let n_prim_i = basis.i32_at(cursor + 8)?;
            if n_prim_i <= 0 || (n_prim_i as usize) > shell_slots {
                return Err(GbwError::Corrupt(format!(
                    "invalid shell contraction length {n_prim_i} (max {shell_slots})"
                )));
            }
            let n_prim = n_prim_i as usize;
            let exps = basis.f64_vec(cursor + 16, n_prim)?;
            if exps.iter().any(|&e| e <= 0.0) {
                return Err(GbwError::Corrupt(
                    "non-positive Gaussian primitive exponent".into(),
                ));
            }
            let coefs = basis.f64_vec(cursor + 16 + shell_slots * 8, n_prim)?;
            shells_per_raw_atom[atom_idx] += 1;
            raw_shells.push((atom_idx, l_u as u8, exps, coefs));
            expected_first_ao += dim;
            cursor += shell_record_bytes;
        }
    }
    if raw_shells.is_empty() {
        return Err(GbwError::Corrupt("basis set contains zero shells".into()));
    }
    if detected_slots.is_none() {
        return Err(GbwError::Corrupt(
            "no valid shell layout in basis section".into(),
        ));
    }

    // Filter out pure 0-shell dummy centers (e.g. Z = 119 / Z <= 0 with zero charge and no shells)
    // so geometries match standard output coordinates while keeping counterpoise ghost centers.
    let mut atom_remap = vec![None; n_atoms];
    let mut atoms = Vec::with_capacity(n_atoms);
    let mut coords_bohr = Vec::with_capacity(n_atoms);
    let mut nuclear_charges = Vec::with_capacity(n_atoms);
    for (raw_idx, ra) in raw_atoms.iter().enumerate() {
        let valid_z = (1..=MAX_ATOMIC_NUMBER).contains(&ra.z);
        let is_pure_dummy =
            !valid_z && ra.nuclear_charge.abs() < 1e-9 && shells_per_raw_atom[raw_idx] == 0;
        if is_pure_dummy {
            continue;
        }
        let kept_idx = atoms.len();
        atom_remap[raw_idx] = Some(kept_idx);
        let sym = if ra.z >= 1 && (ra.z as usize) <= elements::TABLE.len() {
            elements::TABLE[(ra.z - 1) as usize].0.to_string()
        } else if ra.z <= 0 && shells_per_raw_atom[raw_idx] > 0 {
            "Bq".to_string()
        } else {
            "X".to_string()
        };
        atoms.push(Atom {
            s: sym,
            p: [
                (ra.xyz_bohr[0] * BOHR_TO_ANG) as f32,
                (ra.xyz_bohr[1] * BOHR_TO_ANG) as f32,
                (ra.xyz_bohr[2] * BOHR_TO_ANG) as f32,
            ],
        });
        coords_bohr.push(ra.xyz_bohr);
        nuclear_charges.push(ra.nuclear_charge.max(0.0));
    }
    if atoms.is_empty() {
        return Err(GbwError::Corrupt("no physical or ghost atoms in geometry".into()));
    }

    let mut mapped_shells = Vec::with_capacity(raw_shells.len());
    for (raw_atom_idx, l, exps, coefs) in raw_shells {
        let atom_idx = atom_remap[raw_atom_idx]
            .ok_or_else(|| GbwError::Corrupt("shell references filtered dummy atom".into()))?;
        mapped_shells.push(RawGbwShell {
            atom_idx,
            l,
            exps,
            coefs,
        });
    }

    let n_ao: usize = mapped_shells.iter().map(|s| 2 * (s.l as usize) + 1).sum();
    if n_ao == 0 {
        return Err(GbwError::Corrupt("basis set contains zero AOs".into()));
    }

    // 3. Molecular orbitals header & span/memory bounds
    let mo_hdr_len = if layout == GbwLayout::UnversionedLegacy {
        8
    } else {
        12
    };
    let mo_cursor = r.check_span(mo_offset, mo_hdr_len, 1)?;
    let n_spin_i = r.i32_at(mo_offset)?;
    let n_mo_i = r.i32_at(mo_offset + 4)?;
    if !(1..=2).contains(&n_spin_i) || n_mo_i <= 0 {
        return Err(GbwError::Corrupt(format!(
            "invalid orbital header (n_spin={n_spin_i}, n_mo={n_mo_i})"
        )));
    }
    let n_spin = n_spin_i as usize;
    let n_mo = n_mo_i as usize;
    let total_mos = n_spin
        .checked_mul(n_mo)
        .ok_or_else(|| GbwError::Corrupt("orbital count overflow".into()))?;
    // Validate that the minimum MO payload for all spin channels fits inside `bytes` BEFORE
    // pre-allocating `orbitals`, preventing OOM on corrupt/adversarial `n_mo` headers.
    let mat_bytes = n_ao
        .checked_mul(n_mo)
        .and_then(|c| c.checked_mul(8))
        .ok_or_else(|| GbwError::Corrupt("orbital matrix byte size overflow".into()))?;
    let vec_bytes = n_mo
        .checked_mul(24)
        .ok_or_else(|| GbwError::Corrupt("orbital vector byte size overflow".into()))?;
    let hdr_bytes = if prefixed { 5 * PREFIXED_HEADER_BYTES } else { 0 };
    let per_spin_min = mat_bytes
        .checked_add(vec_bytes)
        .and_then(|b| b.checked_add(hdr_bytes))
        .ok_or_else(|| GbwError::Corrupt("per-spin orbital block size overflow".into()))?;
    r.check_span(mo_cursor, n_spin, per_spin_min)?;

    let total_mo_floats = total_mos
        .checked_mul(n_ao)
        .ok_or_else(|| GbwError::Corrupt("orbital coefficient count overflow".into()))?;
    if total_mos > MAX_GBW_ORBITALS {
        return Err(GbwError::LimitExceeded(format!(
            "orbital count ({total_mos}) exceeds maximum ({MAX_GBW_ORBITALS})"
        )));
    }
    const PER_VEC_OVERHEAD_BYTES: usize = 32;
    let orbital_records_bytes = total_mos
        .checked_mul(std::mem::size_of::<Orbital>())
        .ok_or_else(|| GbwError::Corrupt("orbital record byte size overflow".into()))?;
    let per_mo_alloc_bytes = n_ao
        .checked_mul(std::mem::size_of::<f64>())
        .and_then(|b| b.checked_add(PER_VEC_OVERHEAD_BYTES))
        .and_then(|per_mo| total_mos.checked_mul(per_mo))
        .ok_or_else(|| GbwError::Corrupt("per-orbital allocation size overflow".into()))?;
    let spin_scratch_bytes = mat_bytes
        .checked_add(
            n_mo.checked_mul(2 * std::mem::size_of::<f64>())
                .ok_or_else(|| GbwError::Corrupt("orbital vector scratch overflow".into()))?,
        )
        .ok_or_else(|| GbwError::Corrupt("per-spin scratch size overflow".into()))?;
    let total_decoded_bytes = orbital_records_bytes
        .checked_add(per_mo_alloc_bytes)
        .and_then(|b| b.checked_add(spin_scratch_bytes))
        .ok_or_else(|| GbwError::Corrupt("decoded orbital memory overflow".into()))?;
    if total_decoded_bytes > MAX_GBW_DECODED_BYTES || total_mo_floats > MAX_GBW_ORBITAL_FLOATS {
        return Err(GbwError::LimitExceeded(format!(
            "decoded orbital allocations ({total_mos} MOs x {n_ao} AOs, {} MiB) exceed {} MiB memory budget",
            total_decoded_bytes.div_ceil(1024 * 1024),
            MAX_GBW_DECODED_BYTES / (1024 * 1024)
        )));
    }

    Ok(GbwPreamble {
        prefixed,
        atoms,
        coords_bohr,
        nuclear_charges,
        mapped_shells,
        n_ao,
        mo_cursor,
        n_spin,
        n_mo,
        total_mos,
    })
}

/// Decode only the validated molecular geometry from a `.gbw` buffer without allocating the MO
/// matrix or running basis overlap calibration.
pub(crate) fn parse_gbw_structure_bytes(bytes: &[u8]) -> Result<Structure, GbwError> {
    let pre = parse_gbw_preamble(bytes)?;
    Ok(Structure {
        atoms: pre.atoms,
        bonds: Vec::new(),
        cell: None,
    })
}

#[cfg(test)]
pub(crate) fn parse_gbw_bytes(bytes: &[u8]) -> Result<Wavefunction, GbwError> {
    parse_gbw_bytes_with_kind(bytes, OrbitalOccupationKind::TotalElectron)
}

fn parse_gbw_bytes_with_kind(
    bytes: &[u8],
    hint_kind: OrbitalOccupationKind,
) -> Result<Wavefunction, GbwError> {
    let GbwPreamble {
        prefixed,
        atoms,
        coords_bohr,
        nuclear_charges,
        mapped_shells,
        n_ao,
        mut mo_cursor,
        n_spin,
        n_mo,
        total_mos,
    } = parse_gbw_preamble(bytes)?;
    let r = BinSlice { buf: bytes };

    let has_pure_fg = mapped_shells.iter().any(|s| s.l >= 3);
    let convs: &[ShellConvention] = if has_pure_fg {
        &[ShellConvention::MoldenFlipFg, ShellConvention::MoldenStandard]
    } else {
        &[ShellConvention::MoldenStandard]
    };
    let norm_modes = [(false, true), (false, false), (true, true), (true, false)];
    let max_trials = (convs.len() * norm_modes.len()) as u64;
    check_calibration_work_budget(&mapped_shells, &coords_bohr, max_trials)?;

    let mut orbitals = Vec::with_capacity(total_mos);

    for spin_idx in 0..n_spin {
        let spin = if spin_idx == 0 { Spin::Alpha } else { Spin::Beta };
        let (flat, occ, ene) = if prefixed {
            let (elem, rows, cols, count, next) = r.prefixed_header(mo_cursor)?;
            if elem != 8 || rows != n_ao || cols != n_mo {
                return Err(GbwError::Corrupt(format!(
                    "orbital matrix header [{elem}, {rows}, {cols}] != expected [8, {n_ao}, {n_mo}]"
                )));
            }
            let flat = r.f64_vec(mo_cursor + PREFIXED_HEADER_BYTES, count)?;
            mo_cursor = next;

            let read_mo_f64 = |cur: &mut usize, what: &str| -> Result<Vec<f64>, GbwError> {
                let (elem, _d1, _d2, count, next) = r.prefixed_header(*cur)?;
                if elem != 8 || count != n_mo {
                    return Err(GbwError::Corrupt(format!(
                        "orbital {what} header mismatch (elem={elem}, count={count}, expected {n_mo})"
                    )));
                }
                let v = r.f64_vec(*cur + PREFIXED_HEADER_BYTES, count)?;
                *cur = next;
                Ok(v)
            };
            let occ = read_mo_f64(&mut mo_cursor, "occupation")?;
            let ene = read_mo_f64(&mut mo_cursor, "energy")?;
            for _ in 0..2 {
                let (elem, _d1, _d2, _count, next) = r.prefixed_header(mo_cursor)?;
                if elem != 4 {
                    return Err(GbwError::Corrupt(format!(
                        "orbital symmetry vector has element size {elem}, expected 4"
                    )));
                }
                mo_cursor = next;
            }
            (flat, occ, ene)
        } else {
            let mat_count = n_ao
                .checked_mul(n_mo)
                .ok_or_else(|| GbwError::Corrupt("orbital matrix size overflow".into()))?;
            let flat = r.f64_vec(mo_cursor, mat_count)?;
            mo_cursor += mat_count * 8;
            let occ = r.f64_vec(mo_cursor, n_mo)?;
            mo_cursor += n_mo * 8;
            let ene = r.f64_vec(mo_cursor, n_mo)?;
            mo_cursor += n_mo * 8;
            let sym_end = r.check_span(mo_cursor, n_mo, 8)?;
            mo_cursor = sym_end;
            (flat, occ, ene)
        };

        // On-disk matrix is [ao][mo] with p shells in (pz, px, py) order; transpose into
        // `coefs[mo][ao]` while permuting p shells into (px, py, pz) (`[1, 2, 0]`).
        for mo_idx in 0..n_mo {
            let mut coefs = vec![0.0_f64; n_ao];
            let mut ao_base = 0usize;
            for sh in &mapped_shells {
                let dim = 2 * (sh.l as usize) + 1;
                if sh.l == 1 {
                    coefs[ao_base] = flat[(ao_base + 1) * n_mo + mo_idx];
                    coefs[ao_base + 1] = flat[(ao_base + 2) * n_mo + mo_idx];
                    coefs[ao_base + 2] = flat[ao_base * n_mo + mo_idx];
                } else {
                    for k in 0..dim {
                        coefs[ao_base + k] = flat[(ao_base + k) * n_mo + mo_idx];
                    }
                }
                ao_base += dim;
            }
            orbitals.push(Orbital {
                index_1based: mo_idx + 1,
                energy_eh: ene[mo_idx],
                occ: occ[mo_idx],
                spin,
                sym: String::new(),
                coefs,
            });
        }
    }

    // 4. Calibrate shell contraction normalization & pure f/g phase convention via C^T S C ≈ I.
    let build_shells = |apply_prim: bool, renorm: bool, conv: ShellConvention| -> Vec<Shell> {
        mapped_shells
            .iter()
            .map(|s| {
                Shell::new(
                    coords_bohr[s.atom_idx],
                    s.l,
                    s.l >= 2,
                    conv,
                    s.exps.clone(),
                    &s.coefs,
                    apply_prim,
                    renorm,
                )
            })
            .collect()
    };

    let mut best_shells = build_shells(false, true, convs[0]);
    let mut best_err = f64::INFINITY;
    if !orbitals.is_empty() {
        for &conv in convs {
            for &(apply_prim, renorm) in &norm_modes {
                let cand = build_shells(apply_prim, renorm, conv);
                let err = max_orthonormality_error(&cand, &orbitals, Spin::Alpha, 12);
                if err < best_err {
                    best_err = err;
                    best_shells = cand;
                }
                if best_err < 1e-4 {
                    break;
                }
            }
            if best_err < 1e-4 {
                break;
            }
        }
    }

    let occ_kind = if hint_kind == OrbitalOccupationKind::SpinDensity
        || orbitals.iter().any(|o| o.occ < -1e-3)
    {
        OrbitalOccupationKind::SpinDensity
    } else {
        OrbitalOccupationKind::TotalElectron
    };

    let unrestricted = n_spin >= 2;
    let (n_alpha, n_beta) = if occ_kind == OrbitalOccupationKind::SpinDensity {
        (0, 0)
    } else if unrestricted {
        let na = orbitals
            .iter()
            .filter(|o| o.spin == Spin::Alpha)
            .map(|o| o.occ)
            .sum::<f64>()
            .max(0.0)
            .round() as usize;
        let nb = orbitals
            .iter()
            .filter(|o| o.spin == Spin::Beta)
            .map(|o| o.occ)
            .sum::<f64>()
            .max(0.0)
            .round() as usize;
        (na, nb)
    } else {
        let total_e = orbitals
            .iter()
            .map(|o| o.occ)
            .sum::<f64>()
            .max(0.0)
            .round() as usize;
        (total_e.div_ceil(2), total_e / 2)
    };

    Ok(Wavefunction {
        atoms,
        coords_bohr,
        nuclear_charges,
        shells: best_shells,
        nbf: n_ao,
        n_alpha,
        n_beta,
        unrestricted,
        occ_kind,
        orbitals,
        densities: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::basis::{
        Shell, ShellConvention, Spin, compute_overlap_matrix, double_factorial,
        max_orthonormality_error, prim_norm_axial,
    };

    struct TestAtomSpec {
        z: i32,
        nuclear_charge: f64,
        mass: f64,
        xyz_bohr: [f64; 3],
    }

    struct TestShellSpec {
        atom_idx: usize,
        l: u32,
        exps: Vec<f64>,
        raw_unnorm_coefs: Vec<f64>,
    }

    struct TestSpinSpec {
        /// `coefs_cmd[mo][ao]` in CMDView spherical order (`p = px, py, pz`, `MoldenFlipFg`).
        coefs_cmd: Vec<Vec<f64>>,
        occ: Vec<f64>,
        ene: Vec<f64>,
    }

    fn push_prefixed_f64(buf: &mut Vec<u8>, d1: i64, d2: i64, vals: &[f64]) {
        buf.extend_from_slice(&8_i64.to_le_bytes());
        buf.extend_from_slice(&d1.to_le_bytes());
        buf.extend_from_slice(&d2.to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn push_prefixed_i32(buf: &mut Vec<u8>, d1: i64, d2: i64, vals: &[i32]) {
        buf.extend_from_slice(&4_i64.to_le_bytes());
        buf.extend_from_slice(&d1.to_le_bytes());
        buf.extend_from_slice(&d2.to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    /// Encode a synthetic binary `.gbw` buffer matching either ORCA 6 (`0x2494f`, `prefixed=false`)
    /// or ORCA 7 (`0x3494f`, `prefixed=true`) on-disk layout.
    fn encode_synthetic_gbw(
        format_version: u64,
        atoms: &[TestAtomSpec],
        shells: &[TestShellSpec],
        spins: &[TestSpinSpec],
    ) -> Vec<u8> {
        let prefixed = (format_version >> 16) >= 3;
        let mut buf = vec![0u8; 0x80];
        buf[0x00..0x08].copy_from_slice(&0xFFFF_FFFF_FFFF_FFFF_u64.to_le_bytes());
        buf[0x08..0x10].copy_from_slice(&format_version.to_le_bytes());
        buf[0x18..0x20].copy_from_slice(&0x48_u64.to_le_bytes());

        // Basis block first (matches typical on-disk order where basis precedes geometry & MOs).
        let basis_off = buf.len() as u64;
        buf.extend_from_slice(&6_i32.to_le_bytes());
        buf.extend_from_slice(&(atoms.len() as i32).to_le_bytes());
        let mut first_ao = 0_i32;
        for atom_idx in 0..atoms.len() {
            let atom_shells: Vec<&TestShellSpec> =
                shells.iter().filter(|s| s.atom_idx == atom_idx).collect();
            buf.extend_from_slice(&(atom_idx as i32).to_le_bytes());
            buf.extend_from_slice(&(atom_shells.len() as i32).to_le_bytes());
            for sh in atom_shells {
                let n_prim = sh.exps.len();
                buf.extend_from_slice(&(sh.l as i32).to_le_bytes());
                buf.extend_from_slice(&first_ao.to_le_bytes());
                buf.extend_from_slice(&(n_prim as i32).to_le_bytes());
                buf.extend_from_slice(&0_i32.to_le_bytes());
                first_ao += (2 * sh.l + 1) as i32;

                // Primitive exponents (37 f64 slots)
                for p in 0..37 {
                    let e = sh.exps.get(p).copied().unwrap_or(0.0);
                    buf.extend_from_slice(&e.to_le_bytes());
                }
                // Pre-scaled contraction coefficients: c_raw * N_axial(alpha, l) * sqrt((2l-1)!!)
                let scale_df = double_factorial(2 * sh.l as i32 - 1).sqrt();
                for p in 0..37 {
                    let c = if p < n_prim {
                        let l_u8 = (sh.l as u8).min(6);
                        sh.raw_unnorm_coefs[p] * prim_norm_axial(sh.exps[p], l_u8) * scale_df
                    } else {
                        0.0
                    };
                    buf.extend_from_slice(&c.to_le_bytes());
                }
            }
        }

        // Geometry block
        let geom_off = buf.len() as u64;
        buf.extend_from_slice(&(atoms.len() as i32).to_le_bytes());
        if prefixed {
            let mut coords = Vec::with_capacity(atoms.len() * 3);
            let mut charges = Vec::with_capacity(atoms.len());
            let mut tags = Vec::with_capacity(atoms.len());
            let mut masses = Vec::with_capacity(atoms.len());
            let mut numbers = Vec::with_capacity(atoms.len());
            for a in atoms {
                coords.extend_from_slice(&a.xyz_bohr);
                charges.push(a.nuclear_charge);
                tags.push(0.0);
                masses.push(a.mass);
                numbers.push(a.z);
            }
            push_prefixed_f64(&mut buf, atoms.len() as i64, 3, &coords);
            push_prefixed_f64(&mut buf, 1, atoms.len() as i64, &charges);
            push_prefixed_f64(&mut buf, 1, atoms.len() as i64, &tags);
            push_prefixed_f64(&mut buf, 1, atoms.len() as i64, &masses);
            push_prefixed_i32(&mut buf, 1, atoms.len() as i64, &numbers);
        } else {
            for a in atoms {
                for &c in &a.xyz_bohr {
                    buf.extend_from_slice(&c.to_le_bytes());
                }
                buf.extend_from_slice(&a.nuclear_charge.to_le_bytes());
                buf.extend_from_slice(&0.0_f64.to_le_bytes()); // internal tag
                buf.extend_from_slice(&a.mass.to_le_bytes());
                buf.extend_from_slice(&a.z.to_le_bytes());
                buf.extend_from_slice(&0_i32.to_le_bytes()); // padding
            }
        }

        // MO block
        let mo_off = buf.len() as u64;
        let n_spin = spins.len() as i32;
        let n_mo = spins.first().map_or(0, |s| s.coefs_cmd.len());
        let n_ao: usize = shells.iter().map(|s| (2 * s.l + 1) as usize).sum();
        buf.extend_from_slice(&n_spin.to_le_bytes());
        buf.extend_from_slice(&(n_mo as i32).to_le_bytes());
        buf.extend_from_slice(&0_i32.to_le_bytes());

        for sp in spins {
            assert_eq!(sp.coefs_cmd.len(), n_mo);
            // Convert each MO from CMDView order (p = px, py, pz) to file order (p = pz, px, py)
            // and store on disk in [ao][mo] row-major layout.
            let mut flat = vec![0.0_f64; n_ao * n_mo];
            for (mo_idx, mo_cmd) in sp.coefs_cmd.iter().enumerate() {
                assert_eq!(mo_cmd.len(), n_ao);
                let mut ao_base = 0usize;
                for sh in shells {
                    let dim = (2 * sh.l + 1) as usize;
                    if sh.l == 1 {
                        // File p order is (pz, px, py) = CMDView indices [2, 0, 1].
                        flat[ao_base * n_mo + mo_idx] = mo_cmd[ao_base + 2];
                        flat[(ao_base + 1) * n_mo + mo_idx] = mo_cmd[ao_base];
                        flat[(ao_base + 2) * n_mo + mo_idx] = mo_cmd[ao_base + 1];
                    } else {
                        for k in 0..dim {
                            flat[(ao_base + k) * n_mo + mo_idx] = mo_cmd[ao_base + k];
                        }
                    }
                    ao_base += dim;
                }
            }

            let irreps: Vec<i32> = (0..n_mo as i32).map(|i| i % 3).collect();
            let sym_nums: Vec<i32> = (1..=n_mo as i32).collect();
            if prefixed {
                push_prefixed_f64(&mut buf, n_ao as i64, n_mo as i64, &flat);
                push_prefixed_f64(&mut buf, 1, n_mo as i64, &sp.occ);
                push_prefixed_f64(&mut buf, 1, n_mo as i64, &sp.ene);
                push_prefixed_i32(&mut buf, 1, n_mo as i64, &irreps);
                push_prefixed_i32(&mut buf, 1, n_mo as i64, &sym_nums);
            } else {
                for &v in &flat {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                for &v in &sp.occ {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                for &v in &sp.ene {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                for &v in &irreps {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                for &v in &sym_nums {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        }

        buf[0x20..0x28].copy_from_slice(&geom_off.to_le_bytes());
        buf[0x28..0x30].copy_from_slice(&basis_off.to_le_bytes());
        buf[0x30..0x38].copy_from_slice(&mo_off.to_le_bytes());
        buf
    }

    /// Build `S`-orthonormal MO vectors `C` (`C^T S C = I`) via Cholesky factorization `S = L L^T`.
    fn orthonormal_mos_from_shells(shells: &[Shell]) -> Vec<Vec<f64>> {
        let n: usize = shells.iter().map(Shell::nbf).sum();
        let s = compute_overlap_matrix(shells);
        let mut l = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = s[i * n + j];
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    l[i * n + i] = sum.max(1e-14).sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }
        // Invert lower-triangular L: L * Linv = I, then each row `m` of `Linv` is an MO `c_m`
        // satisfying `Linv * S * Linv^T = Linv * L * L^T * Linv^T = I`.
        let mut linv = vec![0.0_f64; n * n];
        for i in 0..n {
            linv[i * n + i] = 1.0 / l[i * n + i];
            for j in 0..i {
                let mut sum = 0.0;
                for k in j..i {
                    sum -= l[i * n + k] * linv[k * n + j];
                }
                linv[i * n + j] = sum / l[i * n + i];
            }
        }
        (0..n).map(|m| linv[m * n..(m + 1) * n].to_vec()).collect()
    }

    #[test]
    fn orca6_and_orca7_rhf_and_uhf_orthonormality_and_p_f_g_conventions() {
        // Off-axis 2-atom system with s, p, d, f, g spherical shells so p=[1,2,0] permutation
        // and MoldenFlipFg f(+-3)/g(+-3,+-4) phase signs strongly couple across centers.
        let atoms = vec![
            TestAtomSpec {
                z: 8,
                nuclear_charge: 8.0,
                mass: 15.999,
                xyz_bohr: [0.15, -0.25, 0.10],
            },
            TestAtomSpec {
                z: 1,
                nuclear_charge: 1.0,
                mass: 1.008,
                xyz_bohr: [1.45, -1.07, 1.02],
            },
        ];
        let shell_specs = vec![
            TestShellSpec {
                atom_idx: 0,
                l: 0,
                exps: vec![18.0, 2.8],
                raw_unnorm_coefs: vec![0.35, 0.78],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 1,
                exps: vec![4.2, 0.9],
                raw_unnorm_coefs: vec![0.45, 0.68],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 2,
                exps: vec![1.5],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 3,
                exps: vec![1.2],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 4,
                exps: vec![0.95],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 1,
                l: 0,
                exps: vec![3.4, 0.55],
                raw_unnorm_coefs: vec![0.40, 0.72],
            },
            TestShellSpec {
                atom_idx: 1,
                l: 1,
                exps: vec![0.85],
                raw_unnorm_coefs: vec![1.0],
            },
        ];

        let ref_shells: Vec<Shell> = shell_specs
            .iter()
            .map(|s| {
                Shell::new(
                    atoms[s.atom_idx].xyz_bohr,
                    s.l as u8,
                    s.l >= 2,
                    ShellConvention::MoldenFlipFg,
                    s.exps.clone(),
                    &s.raw_unnorm_coefs,
                    true,
                    true,
                )
            })
            .collect();
        let alpha_mos = orthonormal_mos_from_shells(&ref_shells);
        let nbf = alpha_mos.len();
        assert_eq!(nbf, 1 + 3 + 5 + 7 + 9 + 1 + 3);

        // Construct a distinct orthonormal Beta basis via pairwise Givens rotations of Alpha MOs.
        let mut beta_mos = alpha_mos.clone();
        let (c, s) = (0.6_f64, 0.8_f64);
        for k in (0..nbf - 1).step_by(2) {
            let a = beta_mos[k].clone();
            let b = beta_mos[k + 1].clone();
            for j in 0..nbf {
                beta_mos[k][j] = c * a[j] + s * b[j];
                beta_mos[k + 1][j] = -s * a[j] + c * b[j];
            }
        }

        let mut rhf_occ = vec![0.0; nbf];
        for o in rhf_occ.iter_mut().take(5) {
            *o = 2.0;
        }
        let rhf_ene: Vec<f64> = (0..nbf).map(|i| -20.0 + i as f64 * 0.75).collect();

        let mut uhf_a_occ = vec![0.0; nbf];
        for o in uhf_a_occ.iter_mut().take(5) {
            *o = 1.0;
        }
        let mut uhf_b_occ = vec![0.0; nbf];
        for o in uhf_b_occ.iter_mut().take(4) {
            *o = 1.0;
        }
        let uhf_b_ene: Vec<f64> = (0..nbf).map(|i| -19.8 + i as f64 * 0.77).collect();

        for ver in [0x2494f_u64, 0x3494f_u64] {
            // 1. Restricted (n_spin = 1)
            let bytes_rhf = encode_synthetic_gbw(
                ver,
                &atoms,
                &shell_specs,
                &[TestSpinSpec {
                    coefs_cmd: alpha_mos.clone(),
                    occ: rhf_occ.clone(),
                    ene: rhf_ene.clone(),
                }],
            );
            let wf_r = parse_gbw_bytes(&bytes_rhf).expect("parse RHF .gbw");
            assert_eq!(wf_r.atoms.len(), 2);
            assert_eq!(wf_r.nbf, nbf);
            assert!(!wf_r.unrestricted);
            assert_eq!(wf_r.n_alpha, 5);
            assert_eq!(wf_r.n_beta, 5);
            assert_eq!(wf_r.orbitals.len(), nbf);
            let err_r = max_orthonormality_error(&wf_r.shells, &wf_r.orbitals, Spin::Alpha, nbf);
            assert!(err_r < 1e-10, "ver 0x{ver:X} RHF C^T S C error = {err_r}");
            assert!((wf_r.orbitals[4].energy_eh - rhf_ene[4]).abs() < 1e-13);

            // 2. Unrestricted (n_spin = 2)
            let bytes_uhf = encode_synthetic_gbw(
                ver,
                &atoms,
                &shell_specs,
                &[
                    TestSpinSpec {
                        coefs_cmd: alpha_mos.clone(),
                        occ: uhf_a_occ.clone(),
                        ene: rhf_ene.clone(),
                    },
                    TestSpinSpec {
                        coefs_cmd: beta_mos.clone(),
                        occ: uhf_b_occ.clone(),
                        ene: uhf_b_ene.clone(),
                    },
                ],
            );
            let wf_u = parse_gbw_bytes(&bytes_uhf).expect("parse UHF .gbw");
            assert!(wf_u.unrestricted);
            assert_eq!(wf_u.n_alpha, 5);
            assert_eq!(wf_u.n_beta, 4);
            assert_eq!(wf_u.orbitals.len(), 2 * nbf);
            assert!(wf_u.has_spin_density());
            let err_ua = max_orthonormality_error(&wf_u.shells, &wf_u.orbitals, Spin::Alpha, nbf);
            let err_ub = max_orthonormality_error(&wf_u.shells, &wf_u.orbitals, Spin::Beta, nbf);
            assert!(err_ua < 1e-10, "ver 0x{ver:X} UHF Alpha C^T S C error = {err_ua}");
            assert!(err_ub < 1e-10, "ver 0x{ver:X} UHF Beta C^T S C error = {err_ub}");
            assert!((wf_u.orbitals[nbf].energy_eh - uhf_b_ene[0]).abs() < 1e-13);
            assert_eq!(wf_u.orbitals[nbf].spin, Spin::Beta);
            assert_eq!(wf_u.orbitals[nbf].index_1based, 1);
        }
    }

    #[test]
    fn linear_dependency_ecp_ghost_and_dummy_atom_handling() {
        // Atom 0: dummy atom (Z = 119, charge = 0.0, 0 shells) -> must be omitted.
        // Atom 1: Pd with 28-electron ECP (Z = 46, nuclear_charge = 18.0, s + p shells).
        // Atom 2: Counterpoise ghost Oxygen (Z = 8, nuclear_charge = 0.0, s shell).
        let atoms = vec![
            TestAtomSpec {
                z: 119,
                nuclear_charge: 0.0,
                mass: 0.0,
                xyz_bohr: [9.0, 9.0, 9.0],
            },
            TestAtomSpec {
                z: 46,
                nuclear_charge: 18.0,
                mass: 106.42,
                xyz_bohr: [0.0, 0.0, 0.0],
            },
            TestAtomSpec {
                z: 8,
                nuclear_charge: 0.0,
                mass: 15.999,
                xyz_bohr: [0.0, 0.0, 3.8],
            },
        ];
        let shell_specs = vec![
            TestShellSpec {
                atom_idx: 1,
                l: 0,
                exps: vec![1.6],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 1,
                l: 1,
                exps: vec![0.9],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 2,
                l: 0,
                exps: vec![0.7],
                raw_unnorm_coefs: vec![1.0],
            },
        ];
        let ref_shells: Vec<Shell> = shell_specs
            .iter()
            .map(|s| {
                Shell::new(
                    atoms[s.atom_idx].xyz_bohr,
                    s.l as u8,
                    false,
                    ShellConvention::MoldenStandard,
                    s.exps.clone(),
                    &s.raw_unnorm_coefs,
                    true,
                    true,
                )
            })
            .collect();
        let full_mos = orthonormal_mos_from_shells(&ref_shells);
        let n_ao = full_mos.len(); // 5 AOs
        let n_mo = n_ao - 1; // 4 MOs kept after linear-dependency drop
        let kept_mos = full_mos[..n_mo].to_vec();

        for ver in [0x2494f_u64, 0x3494f_u64] {
            let bytes = encode_synthetic_gbw(
                ver,
                &atoms,
                &shell_specs,
                &[TestSpinSpec {
                    coefs_cmd: kept_mos.clone(),
                    occ: vec![2.0, 2.0, 0.0, 0.0],
                    ene: vec![-3.1, -1.2, 0.2, 0.9],
                }],
            );
            let wf = parse_gbw_bytes(&bytes).expect("parse ECP/ghost/linear-dep .gbw");
            assert_eq!(wf.atoms.len(), 2);
            assert_eq!(wf.atoms[0].s, "Pd");
            assert_eq!(wf.atoms[1].s, "O");
            assert_eq!(wf.nuclear_charges, vec![18.0, 0.0]);
            assert_eq!(wf.coords_bohr, vec![[0.0, 0.0, 0.0], [0.0, 0.0, 3.8]]);
            assert_eq!(wf.shells[0].center, [0.0, 0.0, 0.0]);
            assert_eq!(wf.shells[2].center, [0.0, 0.0, 3.8]);
            assert_eq!(wf.nbf, n_ao);
            assert_eq!(wf.orbitals.len(), n_mo);
            assert!(wf.orbitals.iter().all(|o| o.coefs.len() == n_ao));
            let err = max_orthonormality_error(&wf.shells, &wf.orbitals, Spin::Alpha, n_mo);
            assert!(err < 1e-10, "ver 0x{ver:X} linear-dep C^T S C error = {err}");
        }
    }

    #[test]
    fn rejects_bad_magic_old_version_high_l_and_corrupt_dimensions_safely() {
        // 1. Plain-text / bad magic
        assert_eq!(
            parse_gbw_bytes(b"[Molden Format]\n").unwrap_err(),
            GbwError::InvalidMagic
        );

        let atom = [TestAtomSpec {
            z: 1,
            nuclear_charge: 1.0,
            mass: 1.008,
            xyz_bohr: [0.0, 0.0, 0.0],
        }];
        let s_shell = [TestShellSpec {
            atom_idx: 0,
            l: 0,
            exps: vec![1.0],
            raw_unnorm_coefs: vec![1.0],
        }];
        let one_mo = [TestSpinSpec {
            coefs_cmd: vec![vec![1.0]],
            occ: vec![1.0],
            ene: vec![-0.5],
        }];

        // 2. Pre-ORCA 6 format version (major == 1)
        let old_ver_bytes = encode_synthetic_gbw(0x1494f, &atom, &s_shell, &one_mo);
        assert_eq!(
            parse_gbw_bytes(&old_ver_bytes).unwrap_err(),
            GbwError::UnsupportedVersion(0x1494f)
        );

        // 3. High angular momentum k-shell (l = 7, beyond supported s..i l <= 6)
        let k_shell = [TestShellSpec {
            atom_idx: 0,
            l: 7,
            exps: vec![1.0],
            raw_unnorm_coefs: vec![1.0],
        }];
        let k_mo = [TestSpinSpec {
            coefs_cmd: vec![vec![0.0; 15]; 15],
            occ: vec![0.0; 15],
            ene: vec![0.0; 15],
        }];
        let k_bytes = encode_synthetic_gbw(0x3494f, &atom, &k_shell, &k_mo);
        let k_err = parse_gbw_bytes(&k_bytes).unwrap_err();
        assert_eq!(k_err, GbwError::UnsupportedAngularMomentum { l: 7 });
        let k_msg = k_err.to_string();
        assert!(
            k_msg.contains("l=7") && k_msg.contains("k shell") && k_msg.contains("s..i"),
            "msg={k_msg}"
        );

        // 4. Truncated buffer
        let valid_bytes = encode_synthetic_gbw(0x3494f, &atom, &s_shell, &one_mo);
        assert!(matches!(
            parse_gbw_bytes(&valid_bytes[..valid_bytes.len() - 16]),
            Err(GbwError::Corrupt(_))
        ));

        // 5. Adversarial prefixed header claiming i64::MAX elements must fail bounds check without OOM
        let mut huge_dim = valid_bytes.clone();
        let geom_off = u64::from_le_bytes(huge_dim[0x20..0x28].try_into().unwrap()) as usize;
        // Overwrite dim1 of geometry coords prefixed header (at geom_off + 4 + 8)
        huge_dim[geom_off + 12..geom_off + 20].copy_from_slice(&(i64::MAX / 16).to_le_bytes());
        assert!(matches!(parse_gbw_bytes(&huge_dim), Err(GbwError::Corrupt(_))));
    }

    #[test]
    fn trans_americium_labels_clean_orbital_sym_and_adversarial_mo_bounds() {
        // 1. Z = 98 (Californium, beyond 95-entry TABLE) with basis shells must NOT be mislabeled
        //    as ghost "Bq"; Z = 0 with basis shells must remain "Bq"; orbital `sym` must be empty
        //    so unrestricted Beta orbitals do not display "1b   1a" in the UI.
        let atoms = vec![
            TestAtomSpec {
                z: 98,
                nuclear_charge: 98.0,
                mass: 251.0,
                xyz_bohr: [0.0, 0.0, 0.0],
            },
            TestAtomSpec {
                z: 0,
                nuclear_charge: 0.0,
                mass: 0.0,
                xyz_bohr: [0.0, 0.0, 3.0],
            },
        ];
        let shells = vec![
            TestShellSpec {
                atom_idx: 0,
                l: 0,
                exps: vec![1.5],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 1,
                l: 0,
                exps: vec![0.8],
                raw_unnorm_coefs: vec![1.0],
            },
        ];
        let ref_shells: Vec<Shell> = shells
            .iter()
            .map(|s| {
                Shell::new(
                    atoms[s.atom_idx].xyz_bohr,
                    0,
                    false,
                    ShellConvention::MoldenStandard,
                    s.exps.clone(),
                    &s.raw_unnorm_coefs,
                    true,
                    true,
                )
            })
            .collect();
        let mos = orthonormal_mos_from_shells(&ref_shells);
        let uhf_bytes = encode_synthetic_gbw(
            0x3494f,
            &atoms,
            &shells,
            &[
                TestSpinSpec {
                    coefs_cmd: mos.clone(),
                    occ: vec![1.0, 0.0],
                    ene: vec![-1.0, 0.5],
                },
                TestSpinSpec {
                    coefs_cmd: mos,
                    occ: vec![1.0, 0.0],
                    ene: vec![-0.9, 0.6],
                },
            ],
        );
        let wf = parse_gbw_bytes(&uhf_bytes).expect("parse Z=98 + Bq UHF .gbw");
        assert_eq!(wf.atoms[0].s, "X", "Z=98 must label as X, not ghost Bq");
        assert_eq!(wf.atoms[1].s, "Bq", "Z=0 basis center must label as Bq");
        assert!(
            wf.orbitals.iter().all(|o| o.sym.is_empty()),
            "orbital sym should be empty rather than fake '1a' on Beta orbitals"
        );

        // 2. Upper-bit format_version `0x0001_0000_0002_494f` must NOT truncate `(ver >> 16) as u32`
        //    to major == 2 (raw arrays); it has `major > 2` (prefixed) and must reject raw v2 data.
        let mut raw_v2 = encode_synthetic_gbw(
            0x2494f,
            &atoms[..1],
            &shells[..1],
            &[TestSpinSpec {
                coefs_cmd: vec![vec![1.0]],
                occ: vec![1.0],
                ene: vec![-0.5],
            }],
        );
        raw_v2[0x08..0x10].copy_from_slice(&0x0001_0000_0002_494f_u64.to_le_bytes());
        assert!(matches!(parse_gbw_bytes(&raw_v2), Err(GbwError::Corrupt(_))));

        // 3. Adversarial `n_mo = i32::MAX` in MO header must fail bounds check BEFORE
        //    `Vec::with_capacity(total_mos)` attempts a multi-hundred-GiB allocation.
        let mut huge_mo = encode_synthetic_gbw(
            0x2494f,
            &atoms[..1],
            &shells[..1],
            &[TestSpinSpec {
                coefs_cmd: vec![vec![1.0]],
                occ: vec![1.0],
                ene: vec![-0.5],
            }],
        );
        let mo_off = u64::from_le_bytes(huge_mo[0x30..0x38].try_into().unwrap()) as usize;
        huge_mo[mo_off..mo_off + 4].copy_from_slice(&2_i32.to_le_bytes());
        huge_mo[mo_off + 4..mo_off + 8].copy_from_slice(&i32::MAX.to_le_bytes());
        assert!(matches!(parse_gbw_bytes(&huge_mo), Err(GbwError::Corrupt(_))));
    }

    #[test]
    fn gbw_supports_g_h_i_shells_and_rejects_cartesian_first_ao_mismatch() {
        let atoms = vec![
            TestAtomSpec {
                z: 8,
                nuclear_charge: 8.0,
                mass: 15.999,
                xyz_bohr: [0.12, -0.21, 0.08],
            },
            TestAtomSpec {
                z: 1,
                nuclear_charge: 1.0,
                mass: 1.008,
                xyz_bohr: [1.38, -1.04, 0.96],
            },
        ];
        let shell_specs = vec![
            TestShellSpec {
                atom_idx: 0,
                l: 0,
                exps: vec![14.0, 2.2],
                raw_unnorm_coefs: vec![0.35, 0.78],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 1,
                exps: vec![3.6, 0.85],
                raw_unnorm_coefs: vec![0.45, 0.68],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 2,
                exps: vec![1.4],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 3,
                exps: vec![1.15],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 4,
                exps: vec![0.95],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 5,
                exps: vec![0.82],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 6,
                exps: vec![0.71],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 1,
                l: 0,
                exps: vec![2.9, 0.5],
                raw_unnorm_coefs: vec![0.4, 0.72],
            },
            TestShellSpec {
                atom_idx: 1,
                l: 1,
                exps: vec![0.8],
                raw_unnorm_coefs: vec![1.0],
            },
        ];
        let ref_shells: Vec<Shell> = shell_specs
            .iter()
            .map(|s| {
                Shell::new(
                    atoms[s.atom_idx].xyz_bohr,
                    s.l as u8,
                    s.l >= 2,
                    ShellConvention::MoldenFlipFg,
                    s.exps.clone(),
                    &s.raw_unnorm_coefs,
                    true,
                    true,
                )
            })
            .collect();
        let alpha_mos = orthonormal_mos_from_shells(&ref_shells);
        let nbf = alpha_mos.len();
        assert_eq!(nbf, 1 + 3 + 5 + 7 + 9 + 11 + 13 + 1 + 3);

        let mut beta_mos = alpha_mos.clone();
        for k in (0..nbf - 1).step_by(2) {
            let a = beta_mos[k].clone();
            let b = beta_mos[k + 1].clone();
            for j in 0..nbf {
                beta_mos[k][j] = 0.6 * a[j] + 0.8 * b[j];
                beta_mos[k + 1][j] = -0.8 * a[j] + 0.6 * b[j];
            }
        }

        let occ_a: Vec<f64> = (0..nbf).map(|i| if i < 5 { 1.0 } else { 0.0 }).collect();
        let occ_b: Vec<f64> = (0..nbf).map(|i| if i < 4 { 1.0 } else { 0.0 }).collect();
        let ene: Vec<f64> = (0..nbf).map(|i| -19.5 + i as f64 * 0.4).collect();

        for ver in [0x2494f_u64, 0x3494f_u64] {
            let bytes = encode_synthetic_gbw(
                ver,
                &atoms,
                &shell_specs,
                &[
                    TestSpinSpec {
                        coefs_cmd: alpha_mos.clone(),
                        occ: occ_a.clone(),
                        ene: ene.clone(),
                    },
                    TestSpinSpec {
                        coefs_cmd: beta_mos.clone(),
                        occ: occ_b.clone(),
                        ene: ene.clone(),
                    },
                ],
            );
            let wf = parse_gbw_bytes(&bytes).expect("parse g/h/i UHF .gbw");
            assert_eq!(wf.nbf, nbf);
            let err_a = max_orthonormality_error(&wf.shells, &wf.orbitals, Spin::Alpha, nbf);
            let err_b = max_orthonormality_error(&wf.shells, &wf.orbitals, Spin::Beta, nbf);
            assert!(err_a < 1e-10, "ver 0x{ver:X} Alpha C^T S C err = {err_a}");
            assert!(err_b < 1e-10, "ver 0x{ver:X} Beta C^T S C err = {err_b}");

            // Simulate a Cartesian 6D basis set where shell #3 (l=3, after s=1, p=3, 6D=6)
            // stores `first_ao = 10` instead of spherical `1 + 3 + 5 = 9`.
            let mut cart_mismatch = bytes.clone();
            let basis_off =
                u64::from_le_bytes(cart_mismatch[0x28..0x30].try_into().unwrap()) as usize;
            // Atom 0 header is at basis_off + 8; shell #3 starts at basis_off + 16 + 3 * 608
            let sh3_first_ao_off = basis_off + 16 + 3 * 608 + 4;
            cart_mismatch[sh3_first_ao_off..sh3_first_ao_off + 4]
                .copy_from_slice(&10_i32.to_le_bytes());
            match parse_gbw_bytes(&cart_mismatch) {
                Err(GbwError::Corrupt(msg)) => {
                    assert!(
                        msg.contains("first-AO") && msg.contains("spherical"),
                        "expected spherical first-AO diagnostic, got: {msg}"
                    );
                }
                other => panic!("expected Corrupt first-AO error, got: {}", other.is_ok()),
            }
        }
    }

    #[test]
    fn gbw_bounds_calibration_memory_and_work_under_256_mib_address_space() {
        // On Linux (where RLIMIT_AS / `ulimit -v` caps process virtual memory without macOS's
        // multi-GiB dyld shared cache), re-invoke this exact test inside a 256 MiB address-space
        // limit (`ulimit -v 262144`) so any unbounded multi-GB overlap allocation aborts cleanly.
        #[cfg(target_os = "linux")]
        if std::env::var_os("CMDVIEW_GBW_256M_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test binary path");
            let status = std::process::Command::new("sh")
                .arg("-c")
                .arg("ulimit -v 262144 && exec \"$1\" --exact io::volumetric::gbw::tests::gbw_bounds_calibration_memory_and_work_under_256_mib_address_space --nocapture")
                .arg("sh")
                .arg(&exe)
                .env("CMDVIEW_GBW_256M_CHILD", "1")
                .status()
                .expect("spawn 256 MiB bounded child");
            assert!(
                status.success(),
                "256 MiB bounded GBW parser child aborted or failed: {status}"
            );
            return;
        }

        let atom = [TestAtomSpec {
            z: 6,
            nuclear_charge: 6.0,
            mass: 12.0,
            xyz_bohr: [0.0, 0.0, 0.0],
        }];

        // 1. Control: 1 normalized pure i-shell (13 AOs) and 1 MO parses cleanly under 256 MiB.
        let one_i_shell = [TestShellSpec {
            atom_idx: 0,
            l: 6,
            exps: vec![1.2],
            raw_unnorm_coefs: vec![1.0],
        }];
        let mut one_mo = vec![0.0_f64; 13];
        one_mo[0] = 1.0;
        let ctrl_bytes = encode_synthetic_gbw(
            0x2494f,
            &atom,
            &one_i_shell,
            &[TestSpinSpec {
                coefs_cmd: vec![one_mo],
                occ: vec![2.0],
                ene: vec![-0.5],
            }],
        );
        let ctrl_wf = parse_gbw_bytes(&ctrl_bytes).expect("1-shell pure i control must parse");
        assert_eq!(ctrl_wf.nbf, 13);
        assert_eq!(ctrl_wf.orbitals.len(), 1);

        // 2. Adversarial 1,424,240-byte v2 file: 2,000 pure i-shells (26,000 AOs) with 1 MO.
        // Must return structured GbwError (not allocate 5.4 GB or abort under 256 MiB).
        let many_i_shells: Vec<TestShellSpec> = (0..2_000)
            .map(|k| TestShellSpec {
                atom_idx: 0,
                l: 6,
                exps: vec![0.5 + (k % 17) as f64 * 0.1],
                raw_unnorm_coefs: vec![1.0],
            })
            .collect();
        let mut big_mo = vec![0.0_f64; 2_000 * 13];
        big_mo[0] = 1.0;
        let big_bytes = encode_synthetic_gbw(
            0x2494f,
            &atom,
            &many_i_shells,
            &[TestSpinSpec {
                coefs_cmd: vec![big_mo],
                occ: vec![2.0],
                ene: vec![-0.5],
            }],
        );
        assert_eq!(big_bytes.len(), 1_424_240);
        assert!(
            matches!(parse_gbw_bytes(&big_bytes), Err(GbwError::LimitExceeded(_))),
            "2,000 pure i-shell checkpoint must return GbwError::LimitExceeded instead of allocating 5.4 GB"
        );
        assert!(
            matches!(
                parse_gbw_structure_bytes(&big_bytes),
                Err(GbwError::LimitExceeded(_))
            ),
            "geometry-only GBW decoder must also enforce basis limits"
        );

        // 3. Concentric high-contraction work bomb within moderate AO count (300 concentric
        // 37-primitive pure i-shells = 3,900 AOs, 1 MO): must fail fast via calibration work budget,
        // while geometry-only decoding skips MO/calibration work altogether.
        let exps_37: Vec<f64> = (0..37).map(|p| 0.15 * 1.22_f64.powi(p)).collect();
        let coefs_37 = vec![1.0 / 37.0; 37];
        let work_bomb_shells: Vec<TestShellSpec> = (0..300)
            .map(|_| TestShellSpec {
                atom_idx: 0,
                l: 6,
                exps: exps_37.clone(),
                raw_unnorm_coefs: coefs_37.clone(),
            })
            .collect();
        let mut bomb_mo = vec![0.0_f64; 300 * 13];
        bomb_mo[0] = 0.5; // intentionally non-unit so all calibration trials would run if unbounded
        let bomb_bytes = encode_synthetic_gbw(
            0x2494f,
            &atom,
            &work_bomb_shells,
            &[TestSpinSpec {
                coefs_cmd: vec![bomb_mo],
                occ: vec![2.0],
                ene: vec![-0.5],
            }],
        );
        let t0 = std::time::Instant::now();
        assert!(
            matches!(parse_gbw_bytes(&bomb_bytes), Err(GbwError::LimitExceeded(_))),
            "300x37-prim concentric i-shell work bomb must return GbwError::LimitExceeded"
        );
        let geom_only = parse_gbw_structure_bytes(&bomb_bytes)
            .expect("geometry-only leg must not run overlap calibration");
        assert_eq!(geom_only.atoms.len(), 1);
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(2),
            "work bomb check took too long: {:?}",
            t0.elapsed()
        );

        // 4. Streaming max_orthonormality_error directly on 5,000 s-shells (5,000 AOs, 1 MO;
        // dense S would be 200 MiB -> OOM under 256 MiB!) must succeed in O(k * nbf) memory.
        let spread_s_shells: Vec<Shell> = (0..5_000)
            .map(|i| {
                Shell::new(
                    [i as f64 * 12.0, 0.0, 0.0],
                    0,
                    false,
                    ShellConvention::MoldenStandard,
                    vec![2.0],
                    &[1.0],
                    true,
                    true,
                )
            })
            .collect();
        let mut s_mo_coefs = vec![0.0_f64; 5_000];
        s_mo_coefs[0] = 1.0;
        let s_mos = [Orbital {
            index_1based: 1,
            energy_eh: -0.5,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: String::new(),
            coefs: s_mo_coefs,
        }];
        let s_err = max_orthonormality_error(&spread_s_shells, &s_mos, Spin::Alpha, 12);
        assert!(s_err < 1e-12, "streaming max_orthonormality_error on 5,000 AOs = {s_err}");
    }

    #[test]
    fn gbw_bounds_orbital_record_count_and_decoded_bytes_under_256_mib() {
        #[cfg(target_os = "linux")]
        if std::env::var_os("CMDVIEW_GBW_MO_REC_256M_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test binary path");
            let status = std::process::Command::new("sh")
                .arg("-c")
                .arg("ulimit -v 262144 && exec \"$1\" --exact io::volumetric::gbw::tests::gbw_bounds_orbital_record_count_and_decoded_bytes_under_256_mib --nocapture")
                .arg("sh")
                .arg(&exe)
                .env("CMDVIEW_GBW_MO_REC_256M_CHILD", "1")
                .status()
                .expect("spawn 256 MiB bounded child");
            assert!(
                status.success(),
                "256 MiB bounded GBW orbital-record child aborted or failed: {status}"
            );
            return;
        }

        // Helper building a raw v2 (0x2494f) 1-atom, 1-s-shell (n_ao = 1) checkpoint of `n_mo` MOs
        // directly into a single flat buffer (`824 + 32 * n_mo` bytes).
        let build_v2_1ao = |n_mo: usize| -> Vec<u8> {
            let total_len = 824 + 32 * n_mo;
            let mut buf = vec![0u8; total_len];
            buf[0x00..0x08].copy_from_slice(&0xFFFF_FFFF_FFFF_FFFF_u64.to_le_bytes());
            buf[0x08..0x10].copy_from_slice(&0x2494f_u64.to_le_bytes());
            let basis_off = 0x80_usize;
            let geom_off = basis_off + 624;
            let mo_off = geom_off + 60;
            buf[0x20..0x28].copy_from_slice(&(geom_off as u64).to_le_bytes());
            buf[0x28..0x30].copy_from_slice(&(basis_off as u64).to_le_bytes());
            buf[0x30..0x38].copy_from_slice(&(mo_off as u64).to_le_bytes());

            // Basis: 1 atom, 1 s-shell (l=0, first_ao=0, n_prim=1, exp=1.0, coef=1.0)
            buf[basis_off..basis_off + 4].copy_from_slice(&6_i32.to_le_bytes());
            buf[basis_off + 4..basis_off + 8].copy_from_slice(&1_i32.to_le_bytes());
            buf[basis_off + 8..basis_off + 12].copy_from_slice(&0_i32.to_le_bytes());
            buf[basis_off + 12..basis_off + 16].copy_from_slice(&1_i32.to_le_bytes());
            let sh = basis_off + 16;
            buf[sh + 8..sh + 12].copy_from_slice(&1_i32.to_le_bytes()); // n_prim = 1
            buf[sh + 16..sh + 24].copy_from_slice(&1.0_f64.to_le_bytes()); // exp
            buf[sh + 16 + 37 * 8..sh + 24 + 37 * 8].copy_from_slice(&1.0_f64.to_le_bytes()); // coef

            // Geometry: 1 H atom (Z=1, charge=1.0, mass=1.008)
            buf[geom_off..geom_off + 4].copy_from_slice(&1_i32.to_le_bytes());
            let ar = geom_off + 4;
            buf[ar + 24..ar + 32].copy_from_slice(&1.0_f64.to_le_bytes());
            buf[ar + 40..ar + 48].copy_from_slice(&1.008_f64.to_le_bytes());
            buf[ar + 48..ar + 52].copy_from_slice(&1_i32.to_le_bytes());

            // MO header: n_spin = 1, n_mo
            buf[mo_off..mo_off + 4].copy_from_slice(&1_i32.to_le_bytes());
            buf[mo_off + 4..mo_off + 8].copy_from_slice(&(n_mo as i32).to_le_bytes());
            if n_mo >= 1 {
                buf[mo_off + 12..mo_off + 20].copy_from_slice(&1.0_f64.to_le_bytes());
                let occ_off = mo_off + 12 + n_mo * 8;
                buf[occ_off..occ_off + 8].copy_from_slice(&2.0_f64.to_le_bytes());
            }
            buf
        };

        // 1. One-MO control parses cleanly.
        let ctrl = build_v2_1ao(1);
        let wf = parse_gbw_bytes(&ctrl).expect("1-AO 1-MO control must parse");
        assert_eq!(wf.nbf, 1);
        assert_eq!(wf.orbitals.len(), 1);

        // 2. 64,000,824-byte v2 file with n_ao = 1 and n_mo = 2,000,000 must return
        // GbwError::LimitExceeded before reserving 160 MB of Orbital records + decoded vectors.
        let many_mos = build_v2_1ao(2_000_000);
        assert_eq!(many_mos.len(), 64_000_824);
        assert!(
            matches!(parse_gbw_bytes(&many_mos), Err(GbwError::LimitExceeded(_))),
            "n_ao=1, n_mo=2_000_000 must return GbwError::LimitExceeded instead of OOM-aborting"
        );
        assert!(
            matches!(
                parse_gbw_structure_bytes(&many_mos),
                Err(GbwError::LimitExceeded(_))
            ),
            "geometry-only decoder must also enforce orbital record bounds"
        );
    }

    fn encode_synthetic_legacy_gbw(
        shell_slots: usize,
        basename: &[u8],
        atoms: &[TestAtomSpec],
        shells: &[TestShellSpec],
        spins: &[TestSpinSpec],
    ) -> Vec<u8> {
        let mut buf = vec![0u8; 40];
        let name_off = buf.len() as u64;
        buf.extend_from_slice(basename);
        buf.push(0);
        while buf.len() < 104 {
            buf.push(0);
        }

        // Basis block (32 slots = 528 B for ORCA 4.2, 37 slots = 608 B for ORCA 5.0 / 6.0)
        let basis_off = buf.len() as u64;
        let basis_tag: i32 = if shell_slots == 32 { 5 } else { 6 };
        buf.extend_from_slice(&basis_tag.to_le_bytes());
        buf.extend_from_slice(&(atoms.len() as i32).to_le_bytes());
        let mut first_ao = 0_i32;
        for atom_idx in 0..atoms.len() {
            let atom_shells: Vec<&TestShellSpec> =
                shells.iter().filter(|s| s.atom_idx == atom_idx).collect();
            buf.extend_from_slice(&(atom_idx as i32).to_le_bytes());
            buf.extend_from_slice(&(atom_shells.len() as i32).to_le_bytes());
            for sh in atom_shells {
                let n_prim = sh.exps.len();
                buf.extend_from_slice(&(sh.l as i32).to_le_bytes());
                buf.extend_from_slice(&first_ao.to_le_bytes());
                buf.extend_from_slice(&(n_prim as i32).to_le_bytes());
                buf.extend_from_slice(&0_i32.to_le_bytes());
                first_ao += (2 * sh.l + 1) as i32;

                for p in 0..shell_slots {
                    let e = sh.exps.get(p).copied().unwrap_or(0.0);
                    buf.extend_from_slice(&e.to_le_bytes());
                }
                let scale_df = double_factorial(2 * sh.l as i32 - 1).sqrt();
                for p in 0..shell_slots {
                    let c = if p < n_prim {
                        let l_u8 = (sh.l as u8).min(6);
                        sh.raw_unnorm_coefs[p] * prim_norm_axial(sh.exps[p], l_u8) * scale_df
                    } else {
                        0.0
                    };
                    buf.extend_from_slice(&c.to_le_bytes());
                }
            }
        }

        // Geometry block: i32 n_atoms + 68-byte legacy AoS records (56-byte core + 12 trailing bytes)
        let geom_off = buf.len() as u64;
        buf.extend_from_slice(&(atoms.len() as i32).to_le_bytes());
        for a in atoms {
            for &c in &a.xyz_bohr {
                buf.extend_from_slice(&c.to_le_bytes());
            }
            buf.extend_from_slice(&a.nuclear_charge.to_le_bytes());
            buf.extend_from_slice(&0.0_f64.to_le_bytes());
            buf.extend_from_slice(&a.mass.to_le_bytes());
            buf.extend_from_slice(&a.z.to_le_bytes());
            buf.extend_from_slice(&[0u8; 16]);
        }

        // MO block: 8-byte header [n_spin: i32, n_mo: i32] (no trailing i32 pad)
        let mo_off = buf.len() as u64;
        let n_spin = spins.len() as i32;
        let n_mo = spins.first().map_or(0, |s| s.coefs_cmd.len());
        let n_ao: usize = shells.iter().map(|s| (2 * s.l + 1) as usize).sum();
        buf.extend_from_slice(&n_spin.to_le_bytes());
        buf.extend_from_slice(&(n_mo as i32).to_le_bytes());

        for sp in spins {
            assert_eq!(sp.coefs_cmd.len(), n_mo);
            let mut flat = vec![0.0_f64; n_ao * n_mo];
            for (mo_idx, mo_cmd) in sp.coefs_cmd.iter().enumerate() {
                assert_eq!(mo_cmd.len(), n_ao);
                let mut ao_base = 0usize;
                for sh in shells {
                    let dim = (2 * sh.l + 1) as usize;
                    if sh.l == 1 {
                        flat[ao_base * n_mo + mo_idx] = mo_cmd[ao_base + 2];
                        flat[(ao_base + 1) * n_mo + mo_idx] = mo_cmd[ao_base];
                        flat[(ao_base + 2) * n_mo + mo_idx] = mo_cmd[ao_base + 1];
                    } else {
                        for k in 0..dim {
                            flat[(ao_base + k) * n_mo + mo_idx] = mo_cmd[ao_base + k];
                        }
                    }
                    ao_base += dim;
                }
            }
            for &v in &flat {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &sp.occ {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &sp.ene {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for i in 0..n_mo as i32 {
                buf.extend_from_slice(&(i % 3).to_le_bytes());
            }
            for i in 1..=n_mo as i32 {
                buf.extend_from_slice(&i.to_le_bytes());
            }
        }

        buf[0x00..0x08].copy_from_slice(&name_off.to_le_bytes());
        buf[0x08..0x10].copy_from_slice(&geom_off.to_le_bytes());
        buf[0x10..0x18].copy_from_slice(&basis_off.to_le_bytes());
        buf[0x18..0x20].copy_from_slice(&mo_off.to_le_bytes());
        buf
    }

    #[test]
    fn legacy_no_magic_32_and_37_slot_rhf_uhf_single_shell_and_guards() {
        let atoms = vec![
            TestAtomSpec {
                z: 8,
                nuclear_charge: 8.0,
                mass: 15.999,
                xyz_bohr: [0.15, -0.25, 0.10],
            },
            TestAtomSpec {
                z: 1,
                nuclear_charge: 1.0,
                mass: 1.008,
                xyz_bohr: [1.45, -1.07, 1.02],
            },
        ];
        let shell_specs = vec![
            TestShellSpec {
                atom_idx: 0,
                l: 0,
                exps: vec![18.0, 2.8],
                raw_unnorm_coefs: vec![0.35, 0.78],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 1,
                exps: vec![4.2, 0.9],
                raw_unnorm_coefs: vec![0.45, 0.68],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 2,
                exps: vec![1.5],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 3,
                exps: vec![1.2],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 0,
                l: 4,
                exps: vec![0.95],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 1,
                l: 0,
                exps: vec![3.4, 0.55],
                raw_unnorm_coefs: vec![0.40, 0.72],
            },
        ];
        let ref_shells: Vec<Shell> = shell_specs
            .iter()
            .map(|s| {
                Shell::new(
                    atoms[s.atom_idx].xyz_bohr,
                    s.l as u8,
                    s.l >= 2,
                    ShellConvention::MoldenFlipFg,
                    s.exps.clone(),
                    &s.raw_unnorm_coefs,
                    true,
                    true,
                )
            })
            .collect();
        let alpha_mos = orthonormal_mos_from_shells(&ref_shells);
        let nbf = alpha_mos.len();
        let mut beta_mos = alpha_mos.clone();
        beta_mos.reverse();

        let mut rhf_occ = vec![0.0; nbf];
        for o in rhf_occ.iter_mut().take(5) {
            *o = 2.0;
        }
        let rhf_ene: Vec<f64> = (0..nbf).map(|i| -20.0 + i as f64 * 0.75).collect();
        let mut uhf_a_occ = vec![0.0; nbf];
        for o in uhf_a_occ.iter_mut().take(5) {
            *o = 1.0;
        }
        let mut uhf_b_occ = vec![0.0; nbf];
        for o in uhf_b_occ.iter_mut().take(4) {
            *o = 1.0;
        }

        for slots in [32usize, 37usize] {
            let rhf_bytes = encode_synthetic_legacy_gbw(
                slots,
                b"_legacy-job",
                &atoms,
                &shell_specs,
                &[TestSpinSpec {
                    coefs_cmd: alpha_mos.clone(),
                    occ: rhf_occ.clone(),
                    ene: rhf_ene.clone(),
                }],
            );
            let wf_r = parse_gbw_bytes(&rhf_bytes).expect("parse legacy RHF .gbw");
            assert_eq!(wf_r.atoms.len(), 2);
            assert_eq!(wf_r.nbf, nbf);
            assert!(!wf_r.unrestricted);
            assert_eq!((wf_r.n_alpha, wf_r.n_beta), (5, 5));
            let err_r = max_orthonormality_error(&wf_r.shells, &wf_r.orbitals, Spin::Alpha, nbf);
            assert!(err_r < 1e-10, "slots={slots} legacy RHF C^T S C error = {err_r}");

            let uhf_bytes = encode_synthetic_legacy_gbw(
                slots,
                b"/tmp/legacy_uhf",
                &atoms,
                &shell_specs,
                &[
                    TestSpinSpec {
                        coefs_cmd: alpha_mos.clone(),
                        occ: uhf_a_occ.clone(),
                        ene: rhf_ene.clone(),
                    },
                    TestSpinSpec {
                        coefs_cmd: beta_mos.clone(),
                        occ: uhf_b_occ.clone(),
                        ene: rhf_ene.clone(),
                    },
                ],
            );
            let wf_u = parse_gbw_bytes(&uhf_bytes).expect("parse legacy UHF .gbw");
            assert!(wf_u.unrestricted);
            assert_eq!((wf_u.n_alpha, wf_u.n_beta), (5, 4));
            assert_eq!(wf_u.orbitals.len(), 2 * nbf);
            let err_ua = max_orthonormality_error(&wf_u.shells, &wf_u.orbitals, Spin::Alpha, nbf);
            let err_ub = max_orthonormality_error(&wf_u.shells, &wf_u.orbitals, Spin::Beta, nbf);
            assert!(err_ua < 1e-10, "slots={slots} legacy UHF Alpha error = {err_ua}");
            assert!(err_ub < 1e-10, "slots={slots} legacy UHF Beta error = {err_ub}");
        }

        // In a 32-slot shell the sixth coefficient sits at the 37-slot coefficient offset.
        // The following geometry and MO blocks make the file long enough for either stride.
        let h_atom = [TestAtomSpec {
            z: 1,
            nuclear_charge: 1.0,
            mass: 1.008,
            xyz_bohr: [0.0, 0.0, 0.0],
        }];
        let h_shell = [TestShellSpec {
            atom_idx: 0,
            l: 0,
            exps: vec![18.0, 8.0, 3.4, 1.5, 0.6, 0.17],
            raw_unnorm_coefs: vec![0.03, 0.08, 0.15, 0.25, 0.54, 0.44],
        }];
        let h_ref = Shell::new(
            [0.0, 0.0, 0.0],
            0,
            false,
            ShellConvention::MoldenStandard,
            h_shell[0].exps.clone(),
            &h_shell[0].raw_unnorm_coefs,
            true,
            true,
        );
        let h_mos = orthonormal_mos_from_shells(std::slice::from_ref(&h_ref));
        let h_32_bytes = encode_synthetic_legacy_gbw(
            32,
            b"h_six_prim_421",
            &h_atom,
            &h_shell,
            &[TestSpinSpec {
                coefs_cmd: h_mos,
                occ: vec![1.0],
                ene: vec![-0.4666],
            }],
        );
        let wf_h = parse_gbw_bytes(&h_32_bytes).expect("parse 1-shell 32-slot legacy .gbw");
        assert_eq!(wf_h.shells[0].exps, h_ref.exps);
        assert_eq!(wf_h.shells[0].norm_coefs.len(), h_ref.norm_coefs.len());
        for (actual, expected) in wf_h.shells[0].norm_coefs.iter().zip(&h_ref.norm_coefs) {
            assert!(
                (actual - expected).abs() < 1e-12,
                "expected {expected}, got {actual}"
            );
        }
        let err_h = max_orthonormality_error(&wf_h.shells, &wf_h.orbitals, Spin::Alpha, 1);
        assert!(err_h < 1e-12, "1-shell 32-slot C^T S C error = {err_h}");

        // With c0..c4 == 0 (only c5 != 0) and 80 zero bytes added inside the basis section,
        // both 32-slot ([0,0,0,0,0,c5]) and 37-slot ([c5,0,0,0,0,0]) have all-zero unused slots.
        let mut ambiguous = h_32_bytes.clone();
        let header = BinSlice { buf: &h_32_bytes };
        let geom_off = header.u64_at(0x08).unwrap();
        let basis_off = header.u64_at(0x10).unwrap() as usize;
        let mo_off = header.u64_at(0x18).unwrap();
        let c0_off = basis_off + 16 + 16 + 32 * 8;
        ambiguous[c0_off..c0_off + 5 * 8].fill(0);
        ambiguous.splice(geom_off as usize..geom_off as usize, [0u8; 80]);
        ambiguous[0x08..0x10].copy_from_slice(&(geom_off + 80).to_le_bytes());
        ambiguous[0x18..0x20].copy_from_slice(&(mo_off + 80).to_le_bytes());
        assert!(matches!(
            parse_gbw_bytes(&ambiguous),
            Err(GbwError::Corrupt(msg)) if msg.contains("ambiguous shell layout")
        ));

        // Legacy 32-slot file containing unsupported l = 7 (k shell) must report UnsupportedAngularMomentum
        let k_shell = [TestShellSpec {
            atom_idx: 0,
            l: 7,
            exps: vec![1.0],
            raw_unnorm_coefs: vec![1.0],
        }];
        let k_mo = [TestSpinSpec {
            coefs_cmd: vec![vec![0.0; 15]; 15],
            occ: vec![0.0; 15],
            ene: vec![0.0; 15],
        }];
        let k_32_bytes = encode_synthetic_legacy_gbw(32, b"high_l_421", &h_atom, &k_shell, &k_mo);
        assert_eq!(
            parse_gbw_bytes(&k_32_bytes).unwrap_err(),
            GbwError::UnsupportedAngularMomentum { l: 7 }
        );

        // Adversarial n_mo = i32::MAX in legacy MO header must fail bounds check without OOM
        let mut huge_legacy_mo = h_32_bytes.clone();
        let mo_off = u64::from_le_bytes(huge_legacy_mo[0x18..0x20].try_into().unwrap()) as usize;
        huge_legacy_mo[mo_off + 4..mo_off + 8].copy_from_slice(&i32::MAX.to_le_bytes());
        assert!(matches!(
            parse_gbw_bytes(&huge_legacy_mo),
            Err(GbwError::Corrupt(_))
        ));

        // Legacy 32-slot layout with UTF-8 stem, 0-shell dummy (Z = 119), ECP atom, and Bq ghost
        let mixed_atoms = [
            TestAtomSpec {
                z: 119,
                nuclear_charge: 0.0,
                mass: 0.0,
                xyz_bohr: [8.0, 8.0, 8.0],
            },
            TestAtomSpec {
                z: 46,
                nuclear_charge: 18.0,
                mass: 106.42,
                xyz_bohr: [0.0, 0.0, 0.0],
            },
            TestAtomSpec {
                z: 0,
                nuclear_charge: 0.0,
                mass: 0.0,
                xyz_bohr: [0.0, 0.0, 3.5],
            },
        ];
        let mixed_shells = [
            TestShellSpec {
                atom_idx: 1,
                l: 0,
                exps: vec![1.6],
                raw_unnorm_coefs: vec![1.0],
            },
            TestShellSpec {
                atom_idx: 2,
                l: 0,
                exps: vec![0.7],
                raw_unnorm_coefs: vec![1.0],
            },
        ];
        let mixed_ref: Vec<Shell> = mixed_shells
            .iter()
            .map(|s| {
                Shell::new(
                    mixed_atoms[s.atom_idx].xyz_bohr,
                    0,
                    false,
                    ShellConvention::MoldenStandard,
                    s.exps.clone(),
                    &s.raw_unnorm_coefs,
                    true,
                    true,
                )
            })
            .collect();
        let mixed_mos = orthonormal_mos_from_shells(&mixed_ref);
        let mixed_bytes = encode_synthetic_legacy_gbw(
            32,
            "mẫu_thử/orca_421".as_bytes(),
            &mixed_atoms,
            &mixed_shells,
            &[TestSpinSpec {
                coefs_cmd: mixed_mos,
                occ: vec![2.0, 0.0],
                ene: vec![-1.5, 0.4],
            }],
        );
        let wf_mixed = parse_gbw_bytes(&mixed_bytes).expect("parse UTF-8 dummy/ECP/ghost legacy .gbw");
        assert_eq!(wf_mixed.atoms.len(), 2);
        assert_eq!(wf_mixed.atoms[0].s, "Pd");
        assert_eq!(wf_mixed.atoms[1].s, "Bq");
        assert_eq!(wf_mixed.nuclear_charges, vec![18.0, 0.0]);

        // Arbitrary binary / non-GBW payload without magic or valid legacy table must stay InvalidMagic
        assert_eq!(
            parse_gbw_bytes(&[0x28, 0, 0, 0, 0, 0, 0, 0, 0x40, 0, 0, 0, 0, 0, 0, 0]).unwrap_err(),
            GbwError::InvalidMagic
        );
    }

    #[test]
    fn real_orca_4_5_6_7_gbw_fixtures_parse_with_orthonormal_mos_and_ecp_charges() {
        // 1. ORCA 6.0.1 NH3 STO-3G legacy no-magic fixture (`Orca-6.gbw`)
        let wf_nh3 = parse_gbw_file(Path::new("tests/Orca_gbw/Orca-6.gbw"))
            .expect("parse ORCA 6.0.1 NH3 legacy .gbw");
        assert_eq!(wf_nh3.atoms.len(), 4);
        assert_eq!(wf_nh3.atoms[0].s, "N");
        assert!(wf_nh3.atoms[1..].iter().all(|a| a.s == "H"));
        assert_eq!(wf_nh3.shells.len(), 6);
        assert_eq!(wf_nh3.nbf, 8);
        assert_eq!(wf_nh3.orbitals.len(), 8);
        assert!(!wf_nh3.unrestricted);
        assert_eq!((wf_nh3.n_alpha, wf_nh3.n_beta), (5, 5));
        let err_nh3 = max_orthonormality_error(&wf_nh3.shells, &wf_nh3.orbitals, Spin::Alpha, 8);
        assert!(err_nh3 < 1e-6, "Orca-6.gbw C^T S C error = {err_nh3}");

        // 2. Cross-version RHF series (4.2.1 528-byte shells, 5.0.0..5.0.4 & 6.0.0 608-byte legacy,
        //    6.1.1 magic v2, 7.0.0 magic v3) on 5-atom Cu-C-H-H-Ir(ECP Z=77, q=17) complex (273 AOs)
        let ref_coords = parse_gbw_file(Path::new("tests/Orca_gbw/orca-700-rhf.gbw"))
            .expect("parse orca-700-rhf.gbw")
            .coords_bohr;
        for ver in ["421", "500", "501", "502", "504", "600", "601", "700"] {
            let path = format!("tests/Orca_gbw/orca-{ver}-rhf.gbw");
            let wf = parse_gbw_file(Path::new(&path))
                .unwrap_or_else(|e| panic!("failed to parse {path}: {e}"));
            assert_eq!(wf.atoms.len(), 5, "{path} atom count");
            let syms: Vec<&str> = wf.atoms.iter().map(|a| a.s.as_str()).collect();
            assert_eq!(syms, vec!["Cu", "C", "H", "H", "Ir"], "{path} symbols");
            assert_eq!(
                wf.nuclear_charges,
                vec![29.0, 6.0, 1.0, 1.0, 17.0],
                "{path} ECP effective nuclear charges"
            );
            for (a, b) in wf.coords_bohr.iter().zip(&ref_coords) {
                for axis in 0..3 {
                    assert!(
                        (a[axis] - b[axis]).abs() < 1e-5,
                        "{path} coord mismatch: {a:?} vs {b:?}"
                    );
                }
            }
            assert_eq!(wf.shells.len(), 83, "{path} shell count");
            assert_eq!(wf.nbf, 273, "{path} AO count");
            assert_eq!(wf.orbitals.len(), 273, "{path} MO count");
            assert!(!wf.unrestricted, "{path} must be restricted");
            assert_eq!((wf.n_alpha, wf.n_beta), (27, 27), "{path} electron counts");
            let err = max_orthonormality_error(&wf.shells, &wf.orbitals, Spin::Alpha, 273);
            assert!(err < 1e-5, "{path} full 273-MO C^T S C error = {err}");
        }

        // 3. Cross-version UHF series (4.2.1 through 7.0.0, including 5.0.3)
        for ver in ["421", "500", "501", "502", "503", "504", "600", "601", "700"] {
            let path = format!("tests/Orca_gbw/orca-{ver}-uhf.gbw");
            let wf = parse_gbw_file(Path::new(&path))
                .unwrap_or_else(|e| panic!("failed to parse {path}: {e}"));
            assert_eq!(wf.atoms.len(), 5, "{path} atom count");
            assert_eq!(wf.nuclear_charges, vec![29.0, 6.0, 1.0, 1.0, 17.0]);
            assert_eq!(wf.shells.len(), 83, "{path} shell count");
            assert_eq!(wf.nbf, 273, "{path} AO count");
            assert_eq!(wf.orbitals.len(), 546, "{path} UHF MO count");
            assert!(wf.unrestricted, "{path} must be unrestricted");
            assert_eq!((wf.n_alpha, wf.n_beta), (27, 27), "{path} electron counts");
            let err_a = max_orthonormality_error(&wf.shells, &wf.orbitals, Spin::Alpha, 273);
            let err_b = max_orthonormality_error(&wf.shells, &wf.orbitals, Spin::Beta, 273);
            assert!(err_a < 1e-5, "{path} full Alpha C^T S C error = {err_a}");
            assert!(err_b < 1e-5, "{path} full Beta C^T S C error = {err_b}");
        }
    }

    #[test]
    fn magic_v2_and_v3_single_six_primitive_shell_load_without_slot_ambiguity() {
        let h_atom = [TestAtomSpec {
            z: 1,
            nuclear_charge: 1.0,
            mass: 1.008,
            xyz_bohr: [0.0, 0.0, 0.0],
        }];
        let h_shell = [TestShellSpec {
            atom_idx: 0,
            l: 0,
            exps: vec![18.0, 8.0, 3.4, 1.5, 0.6, 0.17],
            raw_unnorm_coefs: vec![0.03, 0.08, 0.15, 0.25, 0.54, 0.44],
        }];
        let h_ref = Shell::new(
            [0.0, 0.0, 0.0],
            0,
            false,
            ShellConvention::MoldenStandard,
            h_shell[0].exps.clone(),
            &h_shell[0].raw_unnorm_coefs,
            true,
            true,
        );
        let h_mos = orthonormal_mos_from_shells(std::slice::from_ref(&h_ref));
        let spin = [TestSpinSpec {
            coefs_cmd: h_mos,
            occ: vec![1.0],
            ene: vec![-0.4666],
        }];

        for version in [0x2494f_u64, 0x3494f_u64] {
            let bytes = encode_synthetic_gbw(version, &h_atom, &h_shell, &spin);
            let st = parse_gbw_structure_bytes(&bytes)
                .unwrap_or_else(|e| panic!("version 0x{version:x} structure failed: {e}"));
            assert_eq!(st.atoms.len(), 1);
            let wf = parse_gbw_bytes(&bytes)
                .unwrap_or_else(|e| panic!("version 0x{version:x} wavefunction failed: {e}"));
            assert_eq!(wf.shells[0].exps, h_ref.exps);
            for (actual, expected) in wf.shells[0].norm_coefs.iter().zip(&h_ref.norm_coefs) {
                assert!(
                    (actual - expected).abs() < 1e-12,
                    "version 0x{version:x}: expected {expected}, got {actual}"
                );
            }
            let err = max_orthonormality_error(&wf.shells, &wf.orbitals, Spin::Alpha, 1);
            assert!(err < 1e-12, "version 0x{version:x}: C^T S C error = {err}");
        }
    }

    #[test]
    fn legacy_windows_ansi_non_utf8_basename_and_ecp_pointer_disambiguate_cleanly() {
        let h_atom = [TestAtomSpec {
            z: 1,
            nuclear_charge: 1.0,
            mass: 1.008,
            xyz_bohr: [0.0, 0.0, 0.0],
        }];
        let h_shell = [TestShellSpec {
            atom_idx: 0,
            l: 0,
            exps: vec![18.0, 8.0, 3.4, 1.5, 0.6, 0.17],
            raw_unnorm_coefs: vec![0.03, 0.08, 0.15, 0.25, 0.54, 0.44],
        }];
        let h_ref = Shell::new(
            [0.0, 0.0, 0.0],
            0,
            false,
            ShellConvention::MoldenStandard,
            h_shell[0].exps.clone(),
            &h_shell[0].raw_unnorm_coefs,
            true,
            true,
        );
        let h_mos = orthonormal_mos_from_shells(std::slice::from_ref(&h_ref));
        let spin = [TestSpinSpec {
            coefs_cmd: h_mos.clone(),
            occ: vec![1.0],
            ene: vec![-0.4666],
        }];

        // 1. Windows-1252 / non-UTF-8 local codepage path at `name_off` (`0xE9` = 'é' in CP1252)
        let ansi_bytes = encode_synthetic_legacy_gbw(
            32,
            b"C:\\Users\\Jos\xe9\\calc\\complex_421",
            &h_atom,
            &h_shell,
            &spin,
        );
        let wf_ansi = parse_gbw_bytes(&ansi_bytes)
            .expect("legacy .gbw with Windows ANSI non-UTF-8 path at name_off must parse");
        assert_eq!(wf_ansi.atoms.len(), 1);

        // 2. 1-atom 32-slot shell with realistic nonzero c0..c5 followed by 80 zero bytes of
        //    trailing basis metadata (ecp_off = 0): zero-unused-slot check must pick 32 slots
        //    rather than falsely rejecting as ambiguous.
        let mut padded_basis = encode_synthetic_legacy_gbw(32, b"padded_421", &h_atom, &h_shell, &spin);
        let geom_off = u64::from_le_bytes(padded_basis[0x08..0x10].try_into().unwrap());
        let mo_off = u64::from_le_bytes(padded_basis[0x18..0x20].try_into().unwrap());
        padded_basis.splice(geom_off as usize..geom_off as usize, [0u8; 80]);
        padded_basis[0x08..0x10].copy_from_slice(&(geom_off + 80).to_le_bytes());
        padded_basis[0x18..0x20].copy_from_slice(&(mo_off + 80).to_le_bytes());
        let wf_padded = parse_gbw_bytes(&padded_basis)
            .expect("nonzero c0..c4 in 32-slot shell must disambiguate from 37-slot unused exps");
        for (actual, expected) in wf_padded.shells[0].norm_coefs.iter().zip(&h_ref.norm_coefs) {
            assert!((actual - expected).abs() < 1e-12);
        }

        // 3. Even when c0..c4 == 0 (only c5 != 0), a valid 5th pointer `ecp_off` at 0x20
        //    bounding the basis section before an 80-byte ECP block must disambiguate cleanly.
        let c5_only_shell = [TestShellSpec {
            atom_idx: 0,
            l: 0,
            exps: vec![18.0, 8.0, 3.4, 1.5, 0.6, 0.17],
            raw_unnorm_coefs: vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        }];
        let c5_ref = Shell::new(
            [0.0, 0.0, 0.0],
            0,
            false,
            ShellConvention::MoldenStandard,
            c5_only_shell[0].exps.clone(),
            &c5_only_shell[0].raw_unnorm_coefs,
            true,
            true,
        );
        let c5_mos = orthonormal_mos_from_shells(std::slice::from_ref(&c5_ref));
        let mut with_ecp = encode_synthetic_legacy_gbw(
            32,
            b"ecp_421",
            &h_atom,
            &c5_only_shell,
            &[TestSpinSpec {
                coefs_cmd: c5_mos,
                occ: vec![1.0],
                ene: vec![-0.4666],
            }],
        );
        let ecp_off = u64::from_le_bytes(with_ecp[0x08..0x10].try_into().unwrap());
        let mo_off2 = u64::from_le_bytes(with_ecp[0x18..0x20].try_into().unwrap());
        with_ecp.splice(ecp_off as usize..ecp_off as usize, [0u8; 96]);
        with_ecp[0x08..0x10].copy_from_slice(&(ecp_off + 96).to_le_bytes());
        with_ecp[0x18..0x20].copy_from_slice(&(mo_off2 + 96).to_le_bytes());
        with_ecp[0x20..0x28].copy_from_slice(&ecp_off.to_le_bytes());
        let wf_ecp = parse_gbw_bytes(&with_ecp)
            .expect("legacy 0x20 ecp_off pointer must bound basis section cleanly");
        assert_eq!(wf_ecp.shells[0].exps.len(), 6);

        // 4. Geometry with dummy atom omitted from basis table (`basis_n_atoms = 1 < n_atoms = 2`)
        let mut partial_basis = encode_synthetic_legacy_gbw(
            37,
            b"dummy_omitted",
            &[
                TestAtomSpec {
                    z: 119,
                    nuclear_charge: 0.0,
                    mass: 0.0,
                    xyz_bohr: [5.0, 5.0, 5.0],
                },
                TestAtomSpec {
                    z: 1,
                    nuclear_charge: 1.0,
                    mass: 1.008,
                    xyz_bohr: [0.0, 0.0, 0.0],
                },
            ],
            &[TestShellSpec {
                atom_idx: 1,
                l: 0,
                exps: vec![1.2],
                raw_unnorm_coefs: vec![1.0],
            }],
            &[TestSpinSpec {
                coefs_cmd: vec![vec![1.0]],
                occ: vec![1.0],
                ene: vec![-0.5],
            }],
        );
        let b_off = u64::from_le_bytes(partial_basis[0x10..0x18].try_into().unwrap()) as usize;
        // Remove the 8-byte 0-shell header for atom 0 at `b_off + 8..b_off + 16` and set basis_n_atoms = 1
        partial_basis[b_off + 4..b_off + 8].copy_from_slice(&1_i32.to_le_bytes());
        partial_basis.drain(b_off + 8..b_off + 16);
        let g_off = u64::from_le_bytes(partial_basis[0x08..0x10].try_into().unwrap());
        let m_off = u64::from_le_bytes(partial_basis[0x18..0x20].try_into().unwrap());
        partial_basis[0x08..0x10].copy_from_slice(&(g_off - 8).to_le_bytes());
        partial_basis[0x18..0x20].copy_from_slice(&(m_off - 8).to_le_bytes());
        let wf_partial = parse_gbw_bytes(&partial_basis)
            .expect("dummy atom omitted from basis atom table must parse cleanly");
        assert_eq!(wf_partial.atoms.len(), 1);
        assert_eq!(wf_partial.atoms[0].s, "H");
    }

    #[test]
    fn github_html_and_lfs_pointer_gbw_downloads_return_actionable_diagnostics() {
        let html_err = parse_gbw_bytes(
            b"<!DOCTYPE html>\n<html lang=\"en\"><head><title>GitHub</title></head></html>",
        )
        .unwrap_err()
        .to_string();
        assert!(
            html_err.contains("HTML") && html_err.to_ascii_lowercase().contains("raw"),
            "HTML saved as .gbw must explain downloading the raw binary file, got: {html_err}"
        );

        let lfs_err = parse_gbw_bytes(
            b"version https://git-lfs.github.com/spec/v1\noid sha256:0123456789abcdef\nsize 1684145\n",
        )
        .unwrap_err()
        .to_string();
        assert!(
            lfs_err.contains("Git LFS"),
            "Git LFS pointer saved as .gbw must mention Git LFS, got: {lfs_err}"
        );

        assert_eq!(
            parse_gbw_bytes(b"[Molden Format]\n").unwrap_err(),
            GbwError::InvalidMagic
        );
    }

    #[test]
    fn zero_norm_leading_orbitals_do_not_break_high_l_calibration() {
        let atoms = [
            TestAtomSpec {
                z: 8,
                nuclear_charge: 8.0,
                mass: 15.999,
                xyz_bohr: [0.18, -0.27, 0.11],
            },
            TestAtomSpec {
                z: 6,
                nuclear_charge: 6.0,
                mass: 12.0,
                xyz_bohr: [1.55, -1.12, 0.94],
            },
        ];
        let shells = [
            TestShellSpec {
                atom_idx: 0,
                l: 3,
                exps: vec![1.3, 0.55],
                raw_unnorm_coefs: vec![0.45, 0.70],
            },
            TestShellSpec {
                atom_idx: 1,
                l: 3,
                exps: vec![1.1, 0.48],
                raw_unnorm_coefs: vec![0.50, 0.65],
            },
        ];
        let std_shells: Vec<Shell> = shells
            .iter()
            .map(|s| {
                Shell::new(
                    atoms[s.atom_idx].xyz_bohr,
                    3,
                    true,
                    ShellConvention::MoldenStandard,
                    s.exps.clone(),
                    &s.raw_unnorm_coefs,
                    true,
                    true,
                )
            })
            .collect();
        let mut mos = orthonormal_mos_from_shells(&std_shells);
        let nbf = mos.len();
        // Zero out the first 4 MOs (e.g. inactive NTO / dropped columns)
        for mo in mos.iter_mut().take(4) {
            mo.fill(0.0);
        }
        let occ = vec![0.0; nbf];
        let ene = vec![0.0; nbf];
        let bytes = encode_synthetic_gbw(
            0x3494f,
            &atoms,
            &shells,
            &[TestSpinSpec {
                coefs_cmd: mos,
                occ,
                ene,
            }],
        );
        let wf = parse_gbw_bytes(&bytes).expect("parse sparse/zero-leading-MO .gbw");
        let active_only: Vec<Orbital> = wf.orbitals[4..].to_vec();
        let err = max_orthonormality_error(&wf.shells, &active_only, Spin::Alpha, active_only.len());
        assert!(
            err < 1e-10,
            "calibration must skip zeroed leading MOs and pick MoldenStandard, got err = {err}"
        );
    }

    #[test]
    fn all_orca_gbw_directory_fixtures_parse_with_orthonormal_mos() {
        let dir = Path::new("tests/Orca_gbw");
        let mut count = 0usize;
        for entry in std::fs::read_dir(dir).expect("read tests/Orca_gbw") {
            let path = entry.unwrap().path();
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !matches!(ext.as_str(), "gbw" | "uno" | "unso" | "qro" | "loc" | "uco") {
                continue;
            }
            let wf = parse_gbw_file(&path)
                .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
            assert!(!wf.atoms.is_empty(), "{}: empty atoms", path.display());
            assert!(!wf.orbitals.is_empty(), "{}: empty orbitals", path.display());
            let err_a = max_orthonormality_error(&wf.shells, &wf.orbitals, Spin::Alpha, 24);
            assert!(
                err_a < 1e-5,
                "{}: Alpha orthonormality error = {err_a}",
                path.display()
            );
            if wf.unrestricted {
                let err_b = max_orthonormality_error(&wf.shells, &wf.orbitals, Spin::Beta, 24);
                assert!(
                    err_b < 1e-5,
                    "{}: Beta orthonormality error = {err_b}",
                    path.display()
                );
            }
            count += 1;
        }
        assert!(count >= 25, "expected at least 25 GBW-family fixtures, found {count}");
    }
}
