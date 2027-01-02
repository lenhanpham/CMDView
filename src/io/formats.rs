//! Đọc file cấu trúc đơn qua bảng đăng ký `LOADERS` (dễ mở rộng sang GRO, POSCAR/CONTCAR, ...).

pub(crate) mod cif;
pub(crate) mod gaussian_input;
pub(crate) mod gro;
pub(crate) mod mol;
pub(crate) mod mol2;
pub(crate) mod pdb;
pub(crate) mod qm_output;
pub(crate) mod vasp;
pub(crate) mod xyz;

pub(crate) use crate::io::cell::cell_vectors;
use crate::chem::{symbol, Atom};
use crate::io::trajectory::Trajectory;
use crate::io::volumetric::{self, FieldSource};
use std::io::BufReader;
#[cfg(test)]
use std::io::Cursor;
use std::path::Path;

/// (nguyên tử 1, nguyên tử 2, bậc); bậc 4 = liên kết thơm
pub type FileBonds = Vec<(usize, usize, u8)>;

/// Cấu trúc đã nạp: nguyên tử, liên kết từ file (nếu có) và thông số ô mạng đơn vị `[a, b, c, alpha, beta, gamma]`
pub struct Structure {
    pub atoms: Vec<Atom>,
    pub bonds: FileBonds,
    pub cell: Option<[f64; 6]>,
}

pub(crate) type FieldSnapshotResult = Result<(Structure, Option<FieldSource>), Option<String>>;

/// Một bộ nạp định dạng cấu trúc (đăng ký trong `LOADERS` để tự động tích hợp vào kéo-thả, DCD topology và gợi ý UI)
pub(crate) struct Loader {
    pub(crate) label: &'static str,
    pub(crate) matches: fn(&str) -> bool,
    pub(crate) load: fn(&Path) -> Option<Structure>,
    /// Nếu định dạng hỗ trợ quỹ đạo nhiều khung hình (như XYZ, PDB), trả về bộ lập chỉ mục để mở hộp thoại Start/Stop/Interval
    pub(crate) range_trajectory: Option<fn(&Path) -> Option<Trajectory>>,
    /// Volumetric scalar fields / wavefunctions loader for orbital & surface plotting
    pub(crate) field_source: Option<fn(&Path) -> Option<FieldSource>>,
    /// Atomic single-read `(Structure, FieldSource)` decoder used by `App::open` so geometry
    /// checks and installed wavefunctions/grids always come from one consistent file snapshot.
    pub(crate) open_snapshot: Option<fn(&Path) -> FieldSnapshotResult>,
}

fn load_xyz_path(path: &Path) -> Option<Structure> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    xyz::xyz_first_frame(&mut reader)
}

fn load_pdb_path(path: &Path) -> Option<Structure> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    pdb::pdb_first_frame(&mut reader)
}

fn load_gro_path(path: &Path) -> Option<Structure> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    gro::gro_first_frame(&mut reader)
}

fn load_mol_path(path: &Path) -> Option<Structure> {
    use std::io::BufRead as _;
    let file = std::fs::File::open(path).ok()?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut first_record = Vec::with_capacity(4096);
    let mut raw = Vec::with_capacity(256);
    loop {
        raw.clear();
        let n = reader.read_until(b'\n', &mut raw).ok()?;
        if n == 0 {
            break;
        }
        if raw.trim_ascii() == b"$$$$" {
            break;
        }
        first_record.extend_from_slice(&raw);
    }
    validate_structure(mol::mol(&String::from_utf8_lossy(&first_record))?)
}

fn load_mol2_path(path: &Path) -> Option<Structure> {
    let bytes = std::fs::read(path).ok()?;
    validate_structure(mol2::mol2(&String::from_utf8_lossy(&bytes))?)
}

fn load_cif_path(path: &Path) -> Option<Structure> {
    let bytes = std::fs::read(path).ok()?;
    validate_structure(cif::cif(&String::from_utf8_lossy(&bytes))?)
}

fn load_gaussian_input_path(path: &Path) -> Option<Structure> {
    let bytes = std::fs::read(path).ok()?;
    validate_structure(gaussian_input::gaussian_input(&String::from_utf8_lossy(&bytes))?)
}

fn load_qm_output_path(path: &Path) -> Option<Structure> {
    let mut file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    qm_output::parse_output_reader(&mut file, len, qm_output::OUTPUT_CHUNK)
}

fn load_poscar_path(path: &Path) -> Option<Structure> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    vasp::poscar_first_frame(&mut reader)
}

fn load_xdatcar_path(path: &Path) -> Option<Structure> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    vasp::xdatcar_first_frame(&mut reader)
}

fn load_vasprun_path(path: &Path) -> Option<Structure> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    vasp::vasprun_structure(&mut reader)
}

fn load_cube_path(path: &Path) -> Option<Structure> {
    validate_structure(volumetric::cube::load_cube_structure(path)?)
}

fn load_fchk_path(path: &Path) -> Option<Structure> {
    validate_structure(volumetric::fchk::load_fchk_structure(path)?)
}

fn load_molden_path(path: &Path) -> Option<Structure> {
    validate_structure(volumetric::molden::load_molden_structure(path)?)
}

fn load_gbw_path(path: &Path) -> Option<Structure> {
    validate_structure(volumetric::gbw::load_gbw_structure(path)?)
}

fn load_vasp_grid_path(path: &Path) -> Option<Structure> {
    validate_structure(volumetric::vasp_grid::load_vasp_grid_structure(path)?)
}

fn load_cube_snapshot_path(path: &Path) -> FieldSnapshotResult {
    let (s, src) = volumetric::cube::load_cube_snapshot(path)?;
    Ok((validate_structure(s).ok_or(None)?, Some(src)))
}

fn load_fchk_snapshot_path(path: &Path) -> FieldSnapshotResult {
    let (s, src) = volumetric::fchk::load_fchk_snapshot(path)?;
    Ok((validate_structure(s).ok_or(None)?, Some(src)))
}

fn load_molden_snapshot_path(path: &Path) -> FieldSnapshotResult {
    let (s, src) = volumetric::molden::load_molden_snapshot(path)?;
    Ok((validate_structure(s).ok_or(None)?, src))
}

fn load_gbw_snapshot_path(path: &Path) -> FieldSnapshotResult {
    let (s, src) = volumetric::gbw::load_gbw_snapshot(path).map_err(|e| Some(e.to_string()))?;
    Ok((validate_structure(s).ok_or(None)?, Some(src)))
}

fn load_vasp_grid_snapshot_path(path: &Path) -> FieldSnapshotResult {
    let (s, src) = volumetric::vasp_grid::load_vasp_grid_snapshot(path)?;
    Ok((validate_structure(s).ok_or(None)?, Some(src)))
}

fn validate_structure(s: Structure) -> Option<Structure> {
    let n = s.atoms.len();
    (n > 0
        && s.atoms
            .iter()
            .all(|a| a.p[0].is_finite() && a.p[1].is_finite() && a.p[2].is_finite())
        && s.bonds.iter().all(|b| b.0 < n && b.1 < n && b.0 != b.1))
    .then_some(s)
}

/// Bảng đăng ký tập trung tất cả định dạng cấu trúc được hỗ trợ.
/// Để thêm định dạng mới (ví dụ `.gro`, `POSCAR`, `CONTCAR`), chỉ cần thêm module + 1 mục vào mảng này.
pub(crate) const LOADERS: &[Loader] = &[
    Loader {
        label: "xyz",
        matches: |id| id == "xyz",
        load: load_xyz_path,
        range_trajectory: Some(Trajectory::from_file),
        field_source: None,
        open_snapshot: None,
    },
    Loader {
        label: "pdb",
        matches: |id| matches!(id, "pdb" | "ent"),
        load: load_pdb_path,
        range_trajectory: Some(Trajectory::from_file),
        field_source: None,
        open_snapshot: None,
    },
    Loader {
        label: "gro",
        matches: |id| id == "gro",
        load: load_gro_path,
        range_trajectory: Some(Trajectory::from_file),
        field_source: None,
        open_snapshot: None,
    },
    Loader {
        label: "mol, sdf",
        matches: |id| matches!(id, "mol" | "sdf"),
        load: load_mol_path,
        range_trajectory: None,
        field_source: None,
        open_snapshot: None,
    },
    Loader {
        label: "mol2",
        matches: |id| id == "mol2",
        load: load_mol2_path,
        range_trajectory: None,
        field_source: None,
        open_snapshot: None,
    },
    Loader {
        label: "cif",
        matches: |id| matches!(id, "cif" | "mmcif"),
        load: load_cif_path,
        range_trajectory: None,
        field_source: None,
        open_snapshot: None,
    },
    Loader {
        label: "com, gjf, inp, gau",
        matches: |id| matches!(id, "com" | "gjf" | "inp" | "gau"),
        load: load_gaussian_input_path,
        range_trajectory: None,
        field_source: None,
        open_snapshot: None,
    },
    Loader {
        label: "log, out",
        matches: |id| matches!(id, "log" | "out"),
        load: load_qm_output_path,
        range_trajectory: None,
        field_source: None,
        open_snapshot: None,
    },
    Loader {
        label: "POSCAR, CONTCAR, vasp",
        matches: |id| matches!(id, "poscar" | "contcar" | "vasp"),
        load: load_poscar_path,
        range_trajectory: None,
        field_source: None,
        open_snapshot: None,
    },
    Loader {
        label: "XDATCAR",
        matches: |id| id == "xdatcar",
        load: load_xdatcar_path,
        range_trajectory: Some(Trajectory::from_file),
        field_source: None,
        open_snapshot: None,
    },
    Loader {
        label: "vasprun.xml",
        matches: |id| id == "xml",
        load: load_vasprun_path,
        range_trajectory: None,
        field_source: None,
        open_snapshot: None,
    },
    Loader {
        label: "cube, cub",
        matches: |id| matches!(id, "cube" | "cub"),
        load: load_cube_path,
        range_trajectory: None,
        field_source: Some(volumetric::cube::load_cube_fields),
        open_snapshot: Some(load_cube_snapshot_path),
    },
    Loader {
        label: "fchk, fch",
        matches: |id| matches!(id, "fchk" | "fch"),
        load: load_fchk_path,
        range_trajectory: None,
        field_source: Some(volumetric::fchk::load_fchk_fields),
        open_snapshot: Some(load_fchk_snapshot_path),
    },
    Loader {
        label: "molden",
        matches: |id| matches!(id, "molden" | "molf" | "mold"),
        load: load_molden_path,
        range_trajectory: None,
        field_source: Some(volumetric::molden::load_molden_fields),
        open_snapshot: Some(load_molden_snapshot_path),
    },
    Loader {
        label: "gbw",
        matches: |id| {
            matches!(
                id,
                "gbw" | "uno" | "unso" | "qro" | "loc" | "uco" | "mp2nat" | "nat" | "nto"
            )
        },
        load: load_gbw_path,
        range_trajectory: None,
        field_source: Some(volumetric::gbw::load_gbw_fields),
        open_snapshot: Some(load_gbw_snapshot_path),
    },
    Loader {
        label: "CHGCAR, LOCPOT, ELFCAR, PARCHG",
        matches: volumetric::vasp_grid::is_vasp_grid_segment,
        load: load_vasp_grid_path,
        range_trajectory: None,
        field_source: Some(volumetric::vasp_grid::load_vasp_grid_fields),
        open_snapshot: Some(load_vasp_grid_snapshot_path),
    },
];

/// Chuỗi liệt kê định dạng được hỗ trợ (dùng thống nhất cho thanh trạng thái và hộp thoại lỗi DCD)
pub(crate) fn supported_formats_label() -> String {
    LOADERS.iter().map(|l| l.label).collect::<Vec<_>>().join(", ")
}

fn existing_file_is_gaussian_input(path: &Path) -> bool {
    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    reader_is_gaussian_input(file)
}

fn reader_is_gaussian_input<R: std::io::Read>(file: R) -> bool {
    use std::io::BufRead as _;
    const MAX_PEEK_BYTES: usize = 64 * 1024;
    let mut reader = BufReader::with_capacity(8 * 1024, file.take((MAX_PEEK_BYTES + 1) as u64));
    let mut raw = Vec::with_capacity(256);
    let mut total_bytes = 0usize;
    for _ in 0..256 {
        raw.clear();
        let Ok(n) = reader.read_until(b'\n', &mut raw) else {
            return false;
        };
        if n == 0 {
            return false;
        }
        total_bytes += n;
        if total_bytes > MAX_PEEK_BYTES {
            return false;
        }
        let s = String::from_utf8_lossy(&raw);
        let trimmed = s.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('!')
            || trimmed.starts_with('%')
            || trimmed
                .get(..9)
                .is_some_and(|p| p.eq_ignore_ascii_case("--link1--"))
        {
            continue;
        }
        return trimmed.starts_with('#');
    }
    false
}

fn base_format_id(path: &Path) -> String {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty())
        .map(|e| e.to_ascii_lowercase());
    if let Some(ref e) = ext {
        if matches!(
            e.as_str(),
            "xyz"
                | "pdb"
                | "ent"
                | "gro"
                | "mol"
                | "sdf"
                | "mol2"
                | "cif"
                | "mmcif"
                | "com"
                | "gjf"
                | "inp"
                | "gau"
                | "log"
                | "out"
                | "vasp"
                | "xml"
                | "dcd"
                | "xtc"
                | "cube"
                | "cub"
                | "fchk"
                | "fch"
                | "molden"
                | "molf"
                | "mold"
                | "gbw"
                | "uno"
                | "unso"
                | "qro"
                | "loc"
                | "uco"
                | "mp2nat"
                | "nat"
                | "nto"
        ) {
            return e.clone();
        }
    }
    for seg in name.split(['.', '_', '-']) {
        if matches!(seg, "poscar" | "contcar" | "xdatcar")
            || volumetric::vasp_grid::is_vasp_grid_segment(seg)
        {
            return seg.to_string();
        }
    }
    ext.unwrap_or(name)
}

/// Nhận diện định dạng từ đường dẫn (hỗ trợ cả đuôi mở rộng lẫn tên file đặc biệt như POSCAR/CONTCAR/XDATCAR)
pub fn format_id(path: &Path) -> String {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.ends_with(".molden.input") {
        return "molden".to_string();
    }
    if name.ends_with(".molden.inp") {
        if existing_file_is_gaussian_input(path) {
            return "inp".to_string();
        }
        return "molden".to_string();
    }
    base_format_id(path)
}

/// Identify output format for Save As and trajectory-coordinate export destinations, routing
/// compound `*.molden.input` and `*.molden.inp` filenames to `"molden"` while keeping plain
/// `*.inp` as Gaussian `"inp"`.
pub(crate) fn output_format_id(path: &Path) -> String {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.ends_with(".molden.input") || name.ends_with(".molden.inp") {
        return "molden".to_string();
    }
    base_format_id(path)
}

pub(crate) fn find_loader(path: &Path) -> Option<&'static Loader> {
    let id = format_id(path);
    LOADERS.iter().find(|l| (l.matches)(&id))
}

/// Đọc cấu trúc từ đường dẫn file qua bảng `LOADERS` (mặc định dự phòng đọc như XYZ nếu đuôi lạ)
pub fn open(path: &Path) -> Option<Structure> {
    if let Some(loader) = find_loader(path) {
        return (loader.load)(path);
    }
    load_xyz_path(path)
}

/// Return a format-specific failure explanation when opening `path` fails.
pub(crate) fn diagnose_open_error(path: &Path) -> Option<String> {
    match format_id(path).as_str() {
        "gbw" | "uno" | "unso" | "qro" | "loc" | "uco" | "mp2nat" | "nat" | "nto" => {
            volumetric::gbw::diagnose_gbw_error(path)
        }
        "densities" | "densitiesinfo" => Some(
            "ORCA .densities companion archive does not contain molecular geometry or basis shells; open the corresponding .gbw file instead"
                .to_string(),
        ),
        "chk" => Some(
            "binary .chk checkpoint is not directly readable; convert it to .fchk first"
                .to_string(),
        ),
        _ => None,
    }
}

#[cfg(test)]
pub fn parse(ext: &str, text: &str) -> Option<Structure> {
    let s = match ext {
        "pdb" | "ent" => pdb::pdb(text),
        "gro" => gro::gro(text),
        "poscar" | "contcar" | "vasp" => vasp::poscar(text),
        "xdatcar" => vasp::xdatcar(text),
        "xml" => vasp::vasprun(text),
        "mol" | "sdf" => mol::mol(text),
        "mol2" => mol2::mol2(text),
        "cif" | "mmcif" => cif::cif(text),
        "com" | "gjf" | "inp" | "gau" => gaussian_input::gaussian_input(text),
        "log" | "out" => {
            let bytes = text.as_bytes();
            let mut cur = Cursor::new(bytes);
            qm_output::parse_output_reader(&mut cur, bytes.len() as u64, qm_output::OUTPUT_CHUNK)
        }
        _ => xyz::xyz(text),
    }?;
    validate_structure(s)
}

pub(super) fn atom(name: &str, x: &str, y: &str, z: &str) -> Option<Atom> {
    let num = |v: &str| v.trim().split('(').next()?.parse::<f32>().ok();
    Some(Atom { s: symbol(name.trim()), p: [num(x)?, num(y)?, num(z)?] })
}

pub(super) fn words(l: &str) -> Vec<&str> {
    l.split_whitespace().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Infinite newline-free `Read` source that panics if the caller reads past `hard_cap` bytes.
    struct BoundedProbeReader {
        prefix: &'static [u8],
        pos: usize,
        hard_cap: usize,
    }

    impl std::io::Read for BoundedProbeReader {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            assert!(
                self.pos <= self.hard_cap,
                "reader_is_gaussian_input read past byte limit ({} > {})",
                self.pos,
                self.hard_cap
            );
            if out.is_empty() {
                return Ok(0);
            }
            for slot in out.iter_mut() {
                *slot = if self.pos < self.prefix.len() {
                    self.prefix[self.pos]
                } else {
                    b'A' // non-newline filler
                };
                self.pos += 1;
                assert!(
                    self.pos <= self.hard_cap,
                    "reader_is_gaussian_input read past byte limit ({} > {})",
                    self.pos,
                    self.hard_cap
                );
            }
            Ok(out.len())
        }
    }

    #[test]
    fn molden_inp_format_detection_bounds_bytes_before_read_until() {
        // 1. Short Gaussian header succeeds quickly.
        assert!(reader_is_gaussian_input(std::io::Cursor::new(
            b"%chk=job.chk\n# opt hf/sto-3g\n\ntitle\n\n0 1\nH 0 0 0\n"
        )));

        // 2. Newline-free stream (even one starting with `# opt `) must stop at 64 KiB + 1 byte
        // and reject rather than reading/allocating an arbitrarily large line.
        let probe = BoundedProbeReader {
            prefix: b"# opt hf/sto-3g ",
            pos: 0,
            hard_cap: 64 * 1024 + 1,
        };
        assert!(
            !reader_is_gaussian_input(probe),
            "oversized newline-free *.molden.inp header must be rejected within 64 KiB + 1 byte"
        );
    }
}
