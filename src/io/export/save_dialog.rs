//! Hộp thoại lưu file gốc theo từng hệ điều hành (không cần thư viện ngoài).

use crate::io::uvvis::OpticalKind;
use crate::io::vibrations::SpectrumKind;
use std::path::{Path, PathBuf};


#[derive(Clone, Copy, Debug)]
pub enum SaveDialog {
    Png,
    VisualExport,
    Structure,
    TrajectoryFrame(usize),
    Csv,
    VibCsv,
    SpectrumPng(SpectrumKind),
    UvVisPng(OpticalKind),
    UvVisCsv(OpticalKind),
    PropsCsv(crate::io::export::PropsCsvTab),
    Cube,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SaveFilter {
    pub desc: &'static str,
    pub win_pat: &'static str,
    pub unix_pat: &'static str,
    pub ext: Option<&'static str>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SaveDialogSpec {
    pub title: &'static str,
    pub default_ext: &'static str,
    pub filters: &'static [SaveFilter],
}

const ALL_FILES_FILTER: SaveFilter = SaveFilter {
    desc: "All Files (*)",
    win_pat: "*.*",
    unix_pat: "*",
    ext: None,
};

const PNG_FILTERS: &[SaveFilter] = &[
    ALL_FILES_FILTER,
    SaveFilter {
        desc: "PNG Image (*.png)",
        win_pat: "*.png",
        unix_pat: "*.png",
        ext: Some("png"),
    },
];

const VISUAL_EXPORT_FILTERS: &[SaveFilter] = &[
    ALL_FILES_FILTER,
    SaveFilter {
        desc: "PNG Live Screen (*.png)",
        win_pat: "*.png",
        unix_pat: "*.png",
        ext: Some("png"),
    },
    SaveFilter {
        desc: "SVG Vector Graphics (*.svg)",
        win_pat: "*.svg",
        unix_pat: "*.svg",
        ext: Some("svg"),
    },
    SaveFilter {
        desc: "EPS Vector Graphics (*.eps)",
        win_pat: "*.eps",
        unix_pat: "*.eps",
        ext: Some("eps"),
    },
    SaveFilter {
        desc: "glTF 2.0 3D Binary (*.glb)",
        win_pat: "*.glb",
        unix_pat: "*.glb",
        ext: Some("glb"),
    },
];

const SPECTRUM_EXPORT_FILTERS: &[SaveFilter] = &[
    ALL_FILES_FILTER,
    SaveFilter {
        desc: "PNG Image (*.png)",
        win_pat: "*.png",
        unix_pat: "*.png",
        ext: Some("png"),
    },
    SaveFilter {
        desc: "SVG Vector Graphics (*.svg)",
        win_pat: "*.svg",
        unix_pat: "*.svg",
        ext: Some("svg"),
    },
    SaveFilter {
        desc: "EPS Vector Graphics (*.eps)",
        win_pat: "*.eps",
        unix_pat: "*.eps",
        ext: Some("eps"),
    },
    SaveFilter {
        desc: "glTF 2.0 3D Binary (*.glb)",
        win_pat: "*.glb",
        unix_pat: "*.glb",
        ext: Some("glb"),
    },
];

const STRUCTURE_FILTERS: &[SaveFilter] = &[
    ALL_FILES_FILTER,
    SaveFilter {
        desc: "XYZ (*.xyz)",
        win_pat: "*.xyz",
        unix_pat: "*.xyz",
        ext: Some("xyz"),
    },
    SaveFilter {
        desc: "MDL Molfile (*.mol, *.sdf)",
        win_pat: "*.mol;*.sdf",
        unix_pat: "*.mol *.sdf",
        ext: Some("mol"),
    },
    SaveFilter {
        desc: "Tripos MOL2 (*.mol2)",
        win_pat: "*.mol2",
        unix_pat: "*.mol2",
        ext: Some("mol2"),
    },
    SaveFilter {
        desc: "CIF (*.cif, *.mmcif)",
        win_pat: "*.cif;*.mmcif",
        unix_pat: "*.cif *.mmcif",
        ext: Some("cif"),
    },
    SaveFilter {
        desc: "PDB (*.pdb, *.ent)",
        win_pat: "*.pdb;*.ent",
        unix_pat: "*.pdb *.ent",
        ext: Some("pdb"),
    },
    SaveFilter {
        desc: "GRO (*.gro)",
        win_pat: "*.gro",
        unix_pat: "*.gro",
        ext: Some("gro"),
    },
    SaveFilter {
        desc: "VASP POSCAR (*.vasp, POSCAR, CONTCAR)",
        win_pat: "*.vasp;POSCAR*;CONTCAR*",
        unix_pat: "*.vasp POSCAR* CONTCAR*",
        ext: Some("vasp"),
    },
    SaveFilter {
        desc: "Gaussian Input (*.com, *.gjf, *.inp, *.gau)",
        win_pat: "*.com;*.gjf;*.inp;*.gau",
        unix_pat: "*.com *.gjf *.inp *.gau",
        ext: Some("com"),
    },
    SaveFilter {
        desc: "Formatted Checkpoint (*.fchk, *.fch)",
        win_pat: "*.fchk;*.fch",
        unix_pat: "*.fchk *.fch",
        ext: Some("fchk"),
    },
    SaveFilter {
        desc: "Molden (*.molden, *.molf, *.mold, *.molden.input, *.molden.inp)",
        win_pat: "*.molden;*.molf;*.mold;*.molden.input;*.molden.inp",
        unix_pat: "*.molden *.molf *.mold *.molden.input *.molden.inp",
        ext: Some("molden"),
    },
];

const CSV_FILTERS: &[SaveFilter] = &[
    ALL_FILES_FILTER,
    SaveFilter {
        desc: "CSV Data (*.csv)",
        win_pat: "*.csv",
        unix_pat: "*.csv",
        ext: Some("csv"),
    },
];

const CUBE_FILTERS: &[SaveFilter] = &[
    ALL_FILES_FILTER,
    SaveFilter {
        desc: "Volumetric Cube (*.cube, *.cub)",
        win_pat: "*.cube;*.cub",
        unix_pat: "*.cube *.cub",
        ext: Some("cube"),
    },
];

pub(crate) fn save_dialog_spec(kind: SaveDialog) -> SaveDialogSpec {
    match kind {
        SaveDialog::Png => SaveDialogSpec {
            title: "Render Publication Image",
            default_ext: "png",
            filters: PNG_FILTERS,
        },
        SaveDialog::VisualExport => SaveDialogSpec {
            title: "Export Visualization",
            default_ext: "png",
            filters: VISUAL_EXPORT_FILTERS,
        },
        SaveDialog::Structure | SaveDialog::TrajectoryFrame(_) => SaveDialogSpec {
            title: "Save Coordinates",
            default_ext: "xyz",
            filters: STRUCTURE_FILTERS,
        },
        SaveDialog::Csv => SaveDialogSpec {
            title: "Export Energy CSV",
            default_ext: "csv",
            filters: CSV_FILTERS,
        },
        SaveDialog::VibCsv => SaveDialogSpec {
            title: "Export Vibrations CSV",
            default_ext: "csv",
            filters: CSV_FILTERS,
        },
        SaveDialog::SpectrumPng(SpectrumKind::Ir) => SaveDialogSpec {
            title: "Export IR Spectrum",
            default_ext: "png",
            filters: SPECTRUM_EXPORT_FILTERS,
        },
        SaveDialog::SpectrumPng(SpectrumKind::Raman) => SaveDialogSpec {
            title: "Export Raman Spectrum",
            default_ext: "png",
            filters: SPECTRUM_EXPORT_FILTERS,
        },
        SaveDialog::UvVisPng(OpticalKind::UvVis) => SaveDialogSpec {
            title: "Export UV-Vis Spectrum",
            default_ext: "png",
            filters: SPECTRUM_EXPORT_FILTERS,
        },
        SaveDialog::UvVisPng(OpticalKind::Ecd) => SaveDialogSpec {
            title: "Export ECD Spectrum",
            default_ext: "png",
            filters: SPECTRUM_EXPORT_FILTERS,
        },
        SaveDialog::UvVisCsv(OpticalKind::UvVis) => SaveDialogSpec {
            title: "Export UV-Vis CSV",
            default_ext: "csv",
            filters: CSV_FILTERS,
        },
        SaveDialog::UvVisCsv(OpticalKind::Ecd) => SaveDialogSpec {
            title: "Export ECD CSV",
            default_ext: "csv",
            filters: CSV_FILTERS,
        },
        SaveDialog::PropsCsv(crate::io::export::PropsCsvTab::Summary) => SaveDialogSpec {
            title: "Export Properties CSV",
            default_ext: "csv",
            filters: CSV_FILTERS,
        },
        SaveDialog::PropsCsv(crate::io::export::PropsCsvTab::Charges) => SaveDialogSpec {
            title: "Export Atomic Charges CSV",
            default_ext: "csv",
            filters: CSV_FILTERS,
        },
        SaveDialog::PropsCsv(crate::io::export::PropsCsvTab::Forces) => SaveDialogSpec {
            title: "Export Forces CSV",
            default_ext: "csv",
            filters: CSV_FILTERS,
        },
        SaveDialog::Cube => SaveDialogSpec {
            title: "Export Volumetric Cube",
            default_ext: "cube",
            filters: CUBE_FILTERS,
        },
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn encode_win32_filter(filters: &[SaveFilter]) -> Vec<u16> {
    let mut buf = Vec::<u16>::new();
    for f in filters {
        buf.extend(f.desc.encode_utf16());
        buf.push(0);
        buf.extend(f.win_pat.encode_utf16());
        buf.push(0);
    }
    buf.push(0);
    buf
}

#[cfg_attr(not(all(unix, not(target_os = "macos"))), allow(dead_code))]
pub(crate) fn build_zenity_filter_args(filters: &[SaveFilter]) -> Vec<String> {
    let mut args = Vec::with_capacity(filters.len() * 2);
    for f in filters {
        args.push("--file-filter".to_string());
        args.push(format!("{} | {}", f.desc, f.unix_pat));
    }
    args
}

#[cfg_attr(not(all(unix, not(target_os = "macos"))), allow(dead_code))]
pub(crate) fn build_kdialog_filter(filters: &[SaveFilter]) -> String {
    filters
        .iter()
        .map(|f| format!("{}|{}", f.unix_pat, f.desc))
        .collect::<Vec<_>>()
        .join("\n")
}

pub(crate) fn resolve_save_path(
    kind: SaveDialog,
    mut raw_path: PathBuf,
    selected_filter_1based: Option<usize>,
    default_name: &str,
) -> PathBuf {
    let spec = save_dialog_spec(kind);
    let chosen_ext = selected_filter_1based
        .and_then(|idx| idx.checked_sub(1))
        .and_then(|i| spec.filters.get(i))
        .and_then(|f| f.ext);

    let is_coord_dialog = matches!(kind, SaveDialog::Structure | SaveDialog::TrajectoryFrame(_));
    if raw_path.extension().is_none() {
        if is_coord_dialog
            && matches!(
                crate::io::formats::format_id(&raw_path).as_str(),
                "poscar" | "contcar"
            )
        {
            return raw_path;
        }
        raw_path.set_extension(chosen_ext.unwrap_or(spec.default_ext));
        return raw_path;
    }

    if let Some(ext) = chosen_ext
        && raw_path.file_name().and_then(|n| n.to_str()) == Some(default_name)
    {
        let lower_def = default_name.to_ascii_lowercase();
        let compound_len = if lower_def.ends_with(".molden.input") {
            Some(".molden.input".len())
        } else if lower_def.ends_with(".molden.inp") {
            Some(".molden.inp".len())
        } else {
            None
        };
        if let Some(strip_len) = compound_len {
            if ext == "molden" {
                return raw_path;
            }
            let base = &default_name[..default_name.len() - strip_len];
            if !base.is_empty() {
                let new_name = format!("{base}.{ext}");
                return match raw_path.parent() {
                    Some(p) if !p.as_os_str().is_empty() => p.join(new_name),
                    _ => PathBuf::from(new_name),
                };
            }
        }
        raw_path.set_extension(ext);
    }
    raw_path
}

pub(crate) fn needs_post_resolve_overwrite_confirm(raw_path: &Path, resolved_path: &Path) -> bool {
    raw_path != resolved_path && std::fs::symlink_metadata(resolved_path).is_ok()
}

pub(crate) fn finalize_resolved_save_path<F>(
    kind: SaveDialog,
    raw_path: PathBuf,
    selected_filter_1based: Option<usize>,
    default_name: &str,
    confirm_overwrite: F,
) -> Option<PathBuf>
where
    F: FnOnce(&Path) -> bool,
{
    let resolved = resolve_save_path(
        kind,
        raw_path.clone(),
        selected_filter_1based,
        default_name,
    );
    if needs_post_resolve_overwrite_confirm(&raw_path, &resolved) && !confirm_overwrite(&resolved) {
        return None;
    }
    Some(resolved)
}

pub(crate) fn default_save_dir_and_name(
    kind: SaveDialog,
    source_path: Option<&Path>,
) -> (PathBuf, String) {
    let dir = source_path
        .and_then(|p| p.parent())
        .filter(|p| !p.as_os_str().is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));
    let stem = source_path
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .map(|name| {
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".molden.input") {
                &name[..name.len() - ".molden.input".len()]
            } else if lower.ends_with(".molden.inp") {
                &name[..name.len() - ".molden.inp".len()]
            } else {
                Path::new(name)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("structure")
            }
        })
        .filter(|s| !s.is_empty())
        .unwrap_or("structure");
    let default_name = match kind {
        SaveDialog::Png | SaveDialog::VisualExport => format!("{stem}.png"),
        SaveDialog::Structure => format!("{stem}_export.xyz"),
        SaveDialog::TrajectoryFrame(frame_1based) => format!("{stem}_frame{frame_1based}.xyz"),
        SaveDialog::Csv => format!("{stem}_energy.csv"),
        SaveDialog::VibCsv => format!("{stem}_vibrations.csv"),
        SaveDialog::SpectrumPng(SpectrumKind::Ir) => format!("{stem}_ir.png"),
        SaveDialog::SpectrumPng(SpectrumKind::Raman) => format!("{stem}_raman.png"),
        SaveDialog::UvVisPng(OpticalKind::UvVis) => format!("{stem}_uvvis.png"),
        SaveDialog::UvVisPng(OpticalKind::Ecd) => format!("{stem}_ecd.png"),
        SaveDialog::UvVisCsv(OpticalKind::UvVis) => format!("{stem}_uvvis.csv"),
        SaveDialog::UvVisCsv(OpticalKind::Ecd) => format!("{stem}_ecd.csv"),
        SaveDialog::PropsCsv(crate::io::export::PropsCsvTab::Summary) => {
            format!("{stem}_properties.csv")
        }
        SaveDialog::PropsCsv(crate::io::export::PropsCsvTab::Charges) => {
            format!("{stem}_charges.csv")
        }
        SaveDialog::PropsCsv(crate::io::export::PropsCsvTab::Forces) => {
            format!("{stem}_forces.csv")
        }
        SaveDialog::Cube => format!("{stem}_field.cube"),
    };
    (dir, default_name)
}

#[cfg(not(test))]
pub fn pick_save_path(kind: SaveDialog, source_path: Option<&Path>) -> Option<PathBuf> {
    let (dir, default_name) = default_save_dir_and_name(kind, source_path);
    pick_save_path_platform(kind, &dir, &default_name)
}

/// Native open-file dialog for opening structures, trajectories, QM outputs, or volumetric files.
pub fn pick_open_file_path(source_path: Option<&Path>) -> Option<PathBuf> {
    let dir = source_path
        .and_then(|p| p.parent())
        .filter(|p| !p.as_os_str().is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));
    pick_open_file_platform(&dir, false)
}

/// Shared open-file glob lists (semicolon-separated for Win32; space-converted for Unix dialogs)
/// kept strictly below Win32 `MAX_PATH` (`< 260` UTF-16 code units) for `PathMatchSpecW`.
pub(crate) const OPEN_WAVEFUNC_FILTER_PATTERNS: &str =
    "*.cub*;*.fch*;*.molden;*.molf;*.mold;*.molden.input;*.molden.inp;*.gbw;*.uno;*.unso;*.qro;*.loc;*.uco;*.mp2nat;*.nat;*.nto;*CAR*;*CHG*;LOCPOT*";

pub(crate) const OPEN_ALL_SUPPORTED_FILTER_PATTERNS: &str =
    "*.xyz;*.pdb;*.ent;*.gro;*.mol*;*.sdf;*.cif;*.mmcif;*.com;*.gjf;*.inp;*.gau;*.log;*.out;*.vasp;*.xml;*.dcd;*.xtc;*.cub*;*.fch*;*.molden;*.molf;*.mold;*.molden.input;*.molden.inp;*.gbw;*.uno;*.unso;*.qro;*.loc;*.uco;*.mp2nat;*.nat;*.nto;*CAR*;*CHG*;LOCPOT*";

/// Native open-file dialog for loading volumetric cube / field files.
pub fn pick_open_field_path(source_path: Option<&Path>) -> Option<PathBuf> {
    let dir = source_path
        .and_then(|p| p.parent())
        .filter(|p| !p.as_os_str().is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));
    pick_open_file_platform(&dir, true)
}

#[cfg(windows)]
fn active_owner_hwnd() -> *mut std::ffi::c_void {
    use std::ffi::c_void;

    #[repr(C)]
    struct Msg {
        hwnd: *mut c_void,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt_x: i32,
        pt_y: i32,
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetActiveWindow() -> *mut c_void;
        fn IsWindow(hwnd: *mut c_void) -> i32;
        fn IsWindowVisible(hwnd: *mut c_void) -> i32;
        fn PeekMessageW(
            msg: *mut Msg,
            hwnd: *mut c_void,
            filter_min: u32,
            filter_max: u32,
            remove_msg: u32,
        ) -> i32;
        fn RegisterWindowMessageA(name: *const u8) -> u32;
    }

    const WM_DESTROY: u32 = 0x0002;
    const WM_CLOSE: u32 = 0x0010;
    const PM_NOREMOVE: u32 = 0x0000;

    // Never attach a Win32 modal file dialog or overwrite prompt to an HWND that already has a
    // pending close/destroy message queued (e.g. `winit`'s async `PostMessageW(Winit::DestroyMsg)`
    // on `Window::drop`), which would destroy the modal dialog's owner mid-`GetSaveFileNameW`.
    unsafe {
        let hwnd = GetActiveWindow();
        if hwnd.is_null() || IsWindow(hwnd) == 0 || IsWindowVisible(hwnd) == 0 {
            return std::ptr::null_mut();
        }
        let mut msg: Msg = std::mem::zeroed();
        if PeekMessageW(&mut msg, hwnd, WM_DESTROY, WM_DESTROY, PM_NOREMOVE) != 0
            || PeekMessageW(&mut msg, hwnd, WM_CLOSE, WM_CLOSE, PM_NOREMOVE) != 0
        {
            return std::ptr::null_mut();
        }
        let destroy_msg = RegisterWindowMessageA(b"Winit::DestroyMsg\0".as_ptr());
        if destroy_msg != 0
            && PeekMessageW(&mut msg, hwnd, destroy_msg, destroy_msg, PM_NOREMOVE) != 0
        {
            return std::ptr::null_mut();
        }
        hwnd
    }
}

#[cfg(windows)]
#[cfg(not(test))]
fn pick_save_path_platform(kind: SaveDialog, dir: &Path, default_name: &str) -> Option<PathBuf> {
    use std::ffi::c_void;

    #[repr(C)]
    struct OpenFileNameW {
        l_struct_size: u32,
        hwnd_owner: *mut c_void,
        h_instance: *mut c_void,
        lpstr_filter: *const u16,
        lpstr_custom_filter: *mut u16,
        n_max_cust_filter: u32,
        n_filter_index: u32,
        lpstr_file: *mut u16,
        n_max_file: u32,
        lpstr_file_title: *mut u16,
        n_max_file_title: u32,
        lpstr_initial_dir: *const u16,
        lpstr_title: *const u16,
        flags: u32,
        n_file_offset: u16,
        n_file_extension: u16,
        lpstr_def_ext: *const u16,
        l_cust_data: isize,
        lpfn_hook: *const c_void,
        lp_template_name: *const u16,
        pv_reserved: *mut c_void,
        dw_reserved: u32,
        flags_ex: u32,
    }

    #[link(name = "comdlg32")]
    unsafe extern "system" {
        fn GetSaveFileNameW(ofn: *mut OpenFileNameW) -> i32;
    }

    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let spec = save_dialog_spec(kind);
    let filter = encode_win32_filter(spec.filters);

    let mut file_buf = vec![0u16; 32768];
    let def_w: Vec<u16> = default_name.encode_utf16().collect();
    let copy_len = def_w.len().min(file_buf.len() - 1);
    file_buf[..copy_len].copy_from_slice(&def_w[..copy_len]);

    let init_dir = wide(&dir.to_string_lossy());
    let title = wide(spec.title);

    // OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR | OFN_PATHMUSTEXIST | OFN_EXPLORER
    let flags = 0x0000_0002 | 0x0000_0008 | 0x0000_0800 | 0x0008_0000;
    let mut ofn = OpenFileNameW {
        l_struct_size: std::mem::size_of::<OpenFileNameW>() as u32,
        hwnd_owner: active_owner_hwnd(),
        h_instance: std::ptr::null_mut(),
        lpstr_filter: filter.as_ptr(),
        lpstr_custom_filter: std::ptr::null_mut(),
        n_max_cust_filter: 0,
        n_filter_index: 1,
        lpstr_file: file_buf.as_mut_ptr(),
        n_max_file: file_buf.len() as u32,
        lpstr_file_title: std::ptr::null_mut(),
        n_max_file_title: 0,
        lpstr_initial_dir: init_dir.as_ptr(),
        lpstr_title: title.as_ptr(),
        flags,
        n_file_offset: 0,
        n_file_extension: 0,
        lpstr_def_ext: std::ptr::null(),
        l_cust_data: 0,
        lpfn_hook: std::ptr::null(),
        lp_template_name: std::ptr::null(),
        pv_reserved: std::ptr::null_mut(),
        dw_reserved: 0,
        flags_ex: 0,
    };

    let ok = unsafe { GetSaveFileNameW(&mut ofn) };
    if ok == 0 {
        return None;
    }
    let end = file_buf.iter().position(|&c| c == 0).unwrap_or(file_buf.len());
    let raw_path = PathBuf::from(String::from_utf16_lossy(&file_buf[..end]));
    finalize_resolved_save_path(
        kind,
        raw_path,
        Some(ofn.n_filter_index as usize),
        default_name,
        |resolved| confirm_overwrite(resolved, spec.title),
    )
}

#[cfg(windows)]
#[cfg(not(test))]
fn confirm_overwrite(path: &Path, title: &str) -> bool {
    use std::ffi::c_void;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn MessageBoxW(
            hwnd: *mut c_void,
            text: *const u16,
            caption: *const u16,
            utype: u32,
        ) -> i32;
    }

    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let display_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned)
        .unwrap_or_else(|| path.to_string_lossy().into_owned());
    let msg = wide(&format!(
        "{display_name} already exists.\nDo you want to replace it?"
    ));
    let cap = wide(title);
    // MB_YESNO (0x04) | MB_ICONWARNING (0x30) | MB_DEFBUTTON2 (0x100) => IDYES == 6
    let res = unsafe {
        MessageBoxW(active_owner_hwnd(), msg.as_ptr(), cap.as_ptr(), 0x0000_0134)
    };
    res == 6
}

#[cfg(windows)]
fn pick_open_file_platform(dir: &Path, fields_only: bool) -> Option<PathBuf> {
    use std::ffi::c_void;

    #[repr(C)]
    struct OpenFileNameW {
        l_struct_size: u32,
        hwnd_owner: *mut c_void,
        h_instance: *mut c_void,
        lpstr_filter: *const u16,
        lpstr_custom_filter: *mut u16,
        n_max_cust_filter: u32,
        n_filter_index: u32,
        lpstr_file: *mut u16,
        n_max_file: u32,
        lpstr_file_title: *mut u16,
        n_max_file_title: u32,
        lpstr_initial_dir: *const u16,
        lpstr_title: *const u16,
        flags: u32,
        n_file_offset: u16,
        n_file_extension: u16,
        lpstr_def_ext: *const u16,
        l_cust_data: isize,
        lpfn_hook: *const c_void,
        lp_template_name: *const u16,
        pv_reserved: *mut c_void,
        dw_reserved: u32,
        flags_ex: u32,
    }

    #[link(name = "comdlg32")]
    unsafe extern "system" {
        fn GetOpenFileNameW(ofn: *mut OpenFileNameW) -> i32;
    }

    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (filter_pairs, title_str): (&[(&str, &str)], &str) = if fields_only {
        (
            &[
                (
                    "Volumetric & Wavefunction (*.cube;*.cub;*.fchk;*.fch;*.molden;*.molf;*.gbw;CHGCAR*;LOCPOT*;ELFCAR*;PARCHG*)",
                    OPEN_WAVEFUNC_FILTER_PATTERNS,
                ),
                ("All Files (*.*)", "*.*"),
            ],
            "Load Volumetric Field",
        )
    } else {
        (
            &[
                (
                    "All Supported Files (*.xyz;*.pdb;*.gro;*.mol;*.mol2;*.cif;*.com;*.gjf;*.inp;*.gau;*.log;*.out;*.vasp;*.xml;*.dcd;*.xtc;*.cube;*.fchk;*.molden;*.gbw)",
                    OPEN_ALL_SUPPORTED_FILTER_PATTERNS,
                ),
                (
                    "Structures (*.xyz;*.pdb;*.gro;*.mol;*.sdf;*.mol2;*.cif;*.com;*.gjf;*.inp;*.gau;*.vasp;POSCAR*;CONTCAR*)",
                    "*.xyz;*.pdb;*.ent;*.gro;*.mol;*.sdf;*.mol2;*.cif;*.mmcif;*.com;*.gjf;*.inp;*.gau;*.vasp;POSCAR*;CONTCAR*",
                ),
                ("QM Outputs (*.log;*.out;*.xml)", "*.log;*.out;*.xml"),
                ("Trajectories (*.dcd;*.xtc;*.xyz;*.pdb;*.gro;XDATCAR*)", "*.dcd;*.xtc;*.xyz;*.pdb;*.gro;XDATCAR*"),
                (
                    "Volumetric & Wavefunction (*.cube;*.cub;*.fchk;*.fch;*.molden;*.gbw;CHGCAR*;LOCPOT*)",
                    OPEN_WAVEFUNC_FILTER_PATTERNS,
                ),
                ("All Files (*.*)", "*.*"),
            ],
            "Open File",
        )
    };
    let mut filter = Vec::<u16>::new();
    for &(desc, pat) in filter_pairs {
        filter.extend(desc.encode_utf16());
        filter.push(0);
        filter.extend(pat.encode_utf16());
        filter.push(0);
    }
    filter.push(0);

    let mut file_buf = vec![0u16; 32768];
    let init_dir = wide(&dir.to_string_lossy());
    let title = wide(title_str);
    // OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_EXPLORER
    let flags = 0x0000_1000 | 0x0000_0800 | 0x0000_0008 | 0x0008_0000;
    let mut ofn = OpenFileNameW {
        l_struct_size: std::mem::size_of::<OpenFileNameW>() as u32,
        hwnd_owner: active_owner_hwnd(),
        h_instance: std::ptr::null_mut(),
        lpstr_filter: filter.as_ptr(),
        lpstr_custom_filter: std::ptr::null_mut(),
        n_max_cust_filter: 0,
        n_filter_index: 1,
        lpstr_file: file_buf.as_mut_ptr(),
        n_max_file: file_buf.len() as u32,
        lpstr_file_title: std::ptr::null_mut(),
        n_max_file_title: 0,
        lpstr_initial_dir: init_dir.as_ptr(),
        lpstr_title: title.as_ptr(),
        flags,
        n_file_offset: 0,
        n_file_extension: 0,
        lpstr_def_ext: std::ptr::null(),
        l_cust_data: 0,
        lpfn_hook: std::ptr::null(),
        lp_template_name: std::ptr::null(),
        pv_reserved: std::ptr::null_mut(),
        dw_reserved: 0,
        flags_ex: 0,
    };
    let ok = unsafe { GetOpenFileNameW(&mut ofn) };
    if ok == 0 {
        return None;
    }
    let end = file_buf.iter().position(|&c| c == 0).unwrap_or(file_buf.len());
    Some(PathBuf::from(String::from_utf16_lossy(&file_buf[..end])))
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn macos_save_prompt(kind: SaveDialog) -> &'static str {
    match kind {
        SaveDialog::Png => "Render Publication Image (.png)",
        SaveDialog::VisualExport => "Export Visualization (.png, .svg, .eps, .glb)",
        SaveDialog::Structure | SaveDialog::TrajectoryFrame(_) => {
            "Save Structure / Wavefunction (.xyz, .mol, .sdf, .mol2, .cif, .pdb, .gro, .vasp, POSCAR, .com, .gjf, .inp, .gau, .fchk, .fch, .molden, .molf, .mold, .molden.input, .molden.inp)"
        }
        SaveDialog::Csv => "Export Energy CSV (.csv)",
        SaveDialog::VibCsv => "Export Vibrations CSV (.csv)",
        SaveDialog::SpectrumPng(SpectrumKind::Ir) => "Export IR Spectrum (.png, .svg, .eps, .glb)",
        SaveDialog::SpectrumPng(SpectrumKind::Raman) => {
            "Export Raman Spectrum (.png, .svg, .eps, .glb)"
        }
        SaveDialog::UvVisPng(OpticalKind::UvVis) => {
            "Export UV-Vis Spectrum (.png, .svg, .eps, .glb)"
        }
        SaveDialog::UvVisPng(OpticalKind::Ecd) => "Export ECD Spectrum (.png, .svg, .eps, .glb)",
        SaveDialog::UvVisCsv(OpticalKind::UvVis) => "Export UV-Vis CSV (.csv)",
        SaveDialog::UvVisCsv(OpticalKind::Ecd) => "Export ECD CSV (.csv)",
        SaveDialog::PropsCsv(crate::io::export::PropsCsvTab::Summary) => {
            "Export Properties CSV (.csv)"
        }
        SaveDialog::PropsCsv(crate::io::export::PropsCsvTab::Charges) => {
            "Export Atomic Charges CSV (.csv)"
        }
        SaveDialog::PropsCsv(crate::io::export::PropsCsvTab::Forces) => {
            "Export Forces CSV (.csv)"
        }
        SaveDialog::Cube => "Export Volumetric Cube (.cube, .cub)",
    }
}

#[cfg(target_os = "macos")]
#[cfg(not(test))]
fn pick_save_path_platform(kind: SaveDialog, dir: &Path, default_name: &str) -> Option<PathBuf> {
    let prompt = macos_save_prompt(kind);
    let script = format!(
        "POSIX path of (choose file name with prompt \"{prompt}\" default name \"{default_name}\" default location POSIX file \"{}\")",
        dir.display().to_string().replace('"', "\\\"")
    );
    match std::process::Command::new("osascript").args(["-e", &script]).output() {
        Ok(out) if out.status.success() => {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if p.is_empty() {
                return None;
            }
            finalize_resolved_save_path(kind, PathBuf::from(p), None, default_name, |resolved| {
                confirm_overwrite(resolved, save_dialog_spec(kind).title)
            })
        }
        Ok(_) => None,
        Err(_) => {
            let fallback = dir.join(default_name);
            std::fs::symlink_metadata(&fallback).is_err().then_some(fallback)
        }
    }
}

#[cfg(target_os = "macos")]
#[cfg(not(test))]
fn confirm_overwrite(path: &Path, title: &str) -> bool {
    let escaped_path = path
        .display()
        .to_string()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    let escaped_title = title.replace('\\', "\\\\").replace('"', "\\\"");
    let script = format!(
        "display dialog \"\\\"{escaped_path}\\\" already exists. Do you want to replace it?\" with title \"{escaped_title}\" buttons {{\"Cancel\", \"Replace\"}} default button \"Cancel\" cancel button \"Cancel\" with icon caution"
    );
    std::process::Command::new("osascript")
        .args(["-e", &script])
        .output()
        .is_ok_and(|out| out.status.success())
}

#[cfg(target_os = "macos")]
fn pick_open_file_platform(dir: &Path, fields_only: bool) -> Option<PathBuf> {
    let prompt = if fields_only {
        "Load Volumetric / Wavefunction (.cube, .fchk, .molden, .gbw)"
    } else {
        "Open File"
    };
    let script = format!(
        "POSIX path of (choose file with prompt \"{prompt}\" default location POSIX file \"{}\")",
        dir.display().to_string().replace('"', "\\\"")
    );
    match std::process::Command::new("osascript").args(["-e", &script]).output() {
        Ok(out) if out.status.success() => {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            (!p.is_empty()).then(|| PathBuf::from(p))
        }
        _ => None,
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
#[cfg(not(test))]
fn pick_save_path_platform(kind: SaveDialog, dir: &Path, default_name: &str) -> Option<PathBuf> {
    let default_full = dir.join(default_name);
    let default_str = default_full.to_string_lossy().into_owned();
    let spec = save_dialog_spec(kind);
    let mut zenity = std::process::Command::new("zenity");
    zenity.args([
        "--file-selection",
        "--save",
        "--confirm-overwrite",
        "--title",
        spec.title,
        "--filename",
        &default_str,
    ]);
    zenity.args(build_zenity_filter_args(spec.filters));
    if let Ok(out) = zenity.output() {
        if out.status.success() {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if p.is_empty() {
                return None;
            }
            return finalize_resolved_save_path(
                kind,
                PathBuf::from(p),
                None,
                default_name,
                |resolved| confirm_overwrite(resolved, spec.title, true),
            );
        }
        return None;
    }
    let kdialog_filter = build_kdialog_filter(spec.filters);
    if let Ok(out) = std::process::Command::new("kdialog")
        .args(["--getsavefilename", &default_str, &kdialog_filter])
        .output()
    {
        if out.status.success() {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if p.is_empty() {
                return None;
            }
            return finalize_resolved_save_path(
                kind,
                PathBuf::from(p),
                None,
                default_name,
                |resolved| confirm_overwrite(resolved, spec.title, false),
            );
        }
        return None;
    }
    std::fs::symlink_metadata(&default_full)
        .is_err()
        .then_some(default_full)
}

#[cfg(all(unix, not(target_os = "macos")))]
#[cfg(not(test))]
fn confirm_overwrite(path: &Path, title: &str, prefer_zenity: bool) -> bool {
    let msg = format!(
        "\"{}\" already exists.\nDo you want to replace it?",
        path.display()
    );
    let ask_zenity = || {
        std::process::Command::new("zenity")
            .args([
                "--question",
                "--no-markup",
                "--icon-name=dialog-warning",
                "--title",
                title,
                "--text",
                &msg,
            ])
            .output()
            .ok()
            .map(|o| o.status.success())
    };
    let ask_kdialog = || {
        std::process::Command::new("kdialog")
            .args(["--warningyesno", &msg, "--title", title])
            .output()
            .ok()
            .map(|o| o.status.success())
    };
    if prefer_zenity {
        ask_zenity().or_else(ask_kdialog).unwrap_or(false)
    } else {
        ask_kdialog().or_else(ask_zenity).unwrap_or(false)
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
fn pick_open_file_platform(dir: &Path, fields_only: bool) -> Option<PathBuf> {
    let dir_str = format!("{}/", dir.to_string_lossy().trim_end_matches('/'));
    let wf_unix = OPEN_WAVEFUNC_FILTER_PATTERNS.replace(';', " ");
    let all_unix = OPEN_ALL_SUPPORTED_FILTER_PATTERNS.replace(';', " ");
    let (title, zenity_filter, kdialog_filter) = if fields_only {
        (
            "Load Volumetric Field",
            format!("Volumetric & Wavefunction | {wf_unix}"),
            format!("{wf_unix}|Volumetric & Wavefunction"),
        )
    } else {
        (
            "Open File",
            format!("Supported Files | {all_unix}"),
            format!("{all_unix}|Supported Files"),
        )
    };
    if let Ok(out) = std::process::Command::new("zenity")
        .args([
            "--file-selection",
            "--title",
            title,
            "--filename",
            &dir_str,
            "--file-filter",
            &zenity_filter,
            "--file-filter",
            "All files | *",
        ])
        .output()
    {
        if out.status.success() {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return (!p.is_empty()).then(|| PathBuf::from(p));
        }
        return None;
    }
    if let Ok(out) = std::process::Command::new("kdialog")
        .args(["--getopenfilename", &dir_str, &kdialog_filter])
        .output()
    {
        if out.status.success() {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return (!p.is_empty()).then(|| PathBuf::from(p));
        }
        return None;
    }
    None
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_save_dialogs_list_all_files_first_and_individual_extensions_after() {
        let all_kinds = [
            SaveDialog::Png,
            SaveDialog::VisualExport,
            SaveDialog::Structure,
            SaveDialog::TrajectoryFrame(3),
            SaveDialog::Csv,
            SaveDialog::VibCsv,
            SaveDialog::SpectrumPng(SpectrumKind::Ir),
            SaveDialog::SpectrumPng(SpectrumKind::Raman),
            SaveDialog::UvVisPng(OpticalKind::UvVis),
            SaveDialog::UvVisPng(OpticalKind::Ecd),
            SaveDialog::UvVisCsv(OpticalKind::UvVis),
            SaveDialog::UvVisCsv(OpticalKind::Ecd),
            SaveDialog::PropsCsv(crate::io::export::PropsCsvTab::Summary),
            SaveDialog::PropsCsv(crate::io::export::PropsCsvTab::Charges),
            SaveDialog::PropsCsv(crate::io::export::PropsCsvTab::Forces),
            SaveDialog::Cube,
        ];
        for kind in all_kinds {
            let spec = save_dialog_spec(kind);
            assert!(!spec.title.is_empty());
            assert!(!macos_save_prompt(kind).is_empty());
            let (dir, def_name) =
                default_save_dir_and_name(kind, Some(Path::new("/tmp/job.molden.input")));
            assert_eq!(dir, PathBuf::from("/tmp"));
            assert!(def_name.starts_with("job"));
            assert!(
                spec.filters.len() >= 2,
                "dialog {kind:?} should list All Files (*) plus format filters"
            );
            assert_eq!(spec.filters[0].desc, "All Files (*)");
            assert_eq!(spec.filters[0].win_pat, "*.*");
            assert_eq!(spec.filters[0].unix_pat, "*");
            assert_eq!(spec.filters[0].ext, None);
        }

        let coord_exts: Vec<Option<&str>> = save_dialog_spec(SaveDialog::Structure)
            .filters
            .iter()
            .map(|f| f.ext)
            .collect();
        assert_eq!(
            coord_exts,
            vec![
                None,
                Some("xyz"),
                Some("mol"),
                Some("mol2"),
                Some("cif"),
                Some("pdb"),
                Some("gro"),
                Some("vasp"),
                Some("com"),
                Some("fchk"),
                Some("molden"),
            ]
        );

        let vis_exts: Vec<Option<&str>> = save_dialog_spec(SaveDialog::VisualExport)
            .filters
            .iter()
            .map(|f| f.ext)
            .collect();
        assert_eq!(
            vis_exts,
            vec![None, Some("png"), Some("svg"), Some("eps"), Some("glb")]
        );
    }

    #[test]
    fn filter_encoders_put_all_files_first_for_win32_zenity_and_kdialog() {
        let spec = save_dialog_spec(SaveDialog::VisualExport);

        let utf16 = encode_win32_filter(spec.filters);
        let decoded = String::from_utf16(&utf16).expect("valid UTF-16 filter block");
        assert!(decoded.starts_with("All Files (*)\0*.*\0PNG Live Screen (*.png)\0*.png\0"));
        assert!(decoded.ends_with("\0\0"));

        let zenity_args = build_zenity_filter_args(spec.filters);
        assert_eq!(zenity_args[0], "--file-filter");
        assert_eq!(zenity_args[1], "All Files (*) | *");
        assert_eq!(zenity_args[2], "--file-filter");
        assert_eq!(zenity_args[3], "PNG Live Screen (*.png) | *.png");
        assert_eq!(zenity_args.len(), spec.filters.len() * 2);

        let kdialog = build_kdialog_filter(spec.filters);
        let lines: Vec<&str> = kdialog.lines().collect();
        assert_eq!(lines[0], "*|All Files (*)");
        assert_eq!(lines[1], "*.png|PNG Live Screen (*.png)");
        assert_eq!(lines.len(), spec.filters.len());
    }

    #[test]
    fn resolve_save_path_preserves_typed_extensions_and_poscar_names_under_all_files() {
        let def_coord = "c2h4_export.xyz";
        assert_eq!(
            resolve_save_path(
                SaveDialog::Structure,
                PathBuf::from("/tmp/c2h4_export.xyz"),
                Some(1),
                def_coord,
            ),
            PathBuf::from("/tmp/c2h4_export.xyz")
        );
        assert_eq!(
            resolve_save_path(
                SaveDialog::Structure,
                PathBuf::from("/tmp/water.pdb"),
                Some(1),
                def_coord,
            ),
            PathBuf::from("/tmp/water.pdb")
        );
        assert_eq!(
            resolve_save_path(
                SaveDialog::Structure,
                PathBuf::from("/tmp/aspirin.sdf"),
                None,
                def_coord,
            ),
            PathBuf::from("/tmp/aspirin.sdf")
        );
        for vasp_name in ["/tmp/POSCAR", "/tmp/CONTCAR", "/tmp/POSCAR_relaxed"] {
            assert_eq!(
                resolve_save_path(
                    SaveDialog::Structure,
                    PathBuf::from(vasp_name),
                    Some(1),
                    def_coord,
                ),
                PathBuf::from(vasp_name)
            );
        }
        assert_eq!(
            resolve_save_path(
                SaveDialog::Structure,
                PathBuf::from("/tmp/bare_mol"),
                Some(1),
                def_coord,
            ),
            PathBuf::from("/tmp/bare_mol.xyz")
        );
        for wf_name in [
            "/tmp/out.fchk",
            "/tmp/out.fch",
            "/tmp/out.molden",
            "/tmp/out.molf",
            "/tmp/out.mold",
            "/tmp/out.molden.input",
            "/tmp/out.molden.inp",
        ] {
            assert_eq!(
                resolve_save_path(
                    SaveDialog::Structure,
                    PathBuf::from(wf_name),
                    Some(1),
                    def_coord,
                ),
                PathBuf::from(wf_name)
            );
        }
        assert_eq!(
            crate::io::formats::output_format_id(Path::new("job.molden.inp")),
            "molden"
        );
        assert_eq!(
            crate::io::formats::output_format_id(Path::new("job.molden.input")),
            "molden"
        );
        assert_eq!(
            crate::io::formats::output_format_id(Path::new("job.inp")),
            "inp"
        );
        assert_eq!(
            resolve_save_path(
                SaveDialog::VisualExport,
                PathBuf::from("/tmp/fig1.svg"),
                Some(1),
                "c2h4.png",
            ),
            PathBuf::from("/tmp/fig1.svg")
        );
        assert_eq!(
            resolve_save_path(
                SaveDialog::VisualExport,
                PathBuf::from("/tmp/bare_fig"),
                None,
                "c2h4.png",
            ),
            PathBuf::from("/tmp/bare_fig.png")
        );
    }

    #[test]
    fn resolve_save_path_applies_dropdown_extension_when_selected() {
        let def_coord = "c2h4_export.xyz";
        // Index 6 in Structure filters is PDB (*.pdb, *.ent)
        assert_eq!(
            resolve_save_path(
                SaveDialog::Structure,
                PathBuf::from("/tmp/protein"),
                Some(6),
                def_coord,
            ),
            PathBuf::from("/tmp/protein.pdb")
        );
        assert_eq!(
            resolve_save_path(
                SaveDialog::Structure,
                PathBuf::from("/tmp/c2h4_export.xyz"),
                Some(6),
                def_coord,
            ),
            PathBuf::from("/tmp/c2h4_export.pdb")
        );
        assert_eq!(
            resolve_save_path(
                SaveDialog::Structure,
                PathBuf::from("/tmp/protein.ent"),
                Some(6),
                def_coord,
            ),
            PathBuf::from("/tmp/protein.ent")
        );
        // Index 10 is Formatted Checkpoint (*.fchk, *.fch), index 11 is Molden
        assert_eq!(
            resolve_save_path(
                SaveDialog::Structure,
                PathBuf::from("/tmp/c2h4_export.xyz"),
                Some(10),
                def_coord,
            ),
            PathBuf::from("/tmp/c2h4_export.fchk")
        );
        assert_eq!(
            resolve_save_path(
                SaveDialog::Structure,
                PathBuf::from("/tmp/c2h4_export.xyz"),
                Some(11),
                def_coord,
            ),
            PathBuf::from("/tmp/c2h4_export.molden")
        );
        assert_eq!(
            resolve_save_path(
                SaveDialog::Structure,
                PathBuf::from("/tmp/job.molden.input"),
                Some(11),
                def_coord,
            ),
            PathBuf::from("/tmp/job.molden.input")
        );
        // Compound default_name ending in `.molden.input` / `.molden.inp` strips full compound suffix
        assert_eq!(
            resolve_save_path(
                SaveDialog::Structure,
                PathBuf::from("/tmp/job.molden.input"),
                Some(10),
                "job.molden.input",
            ),
            PathBuf::from("/tmp/job.fchk")
        );
        assert_eq!(
            resolve_save_path(
                SaveDialog::Structure,
                PathBuf::from("/tmp/job.molden.inp"),
                Some(10),
                "job.molden.inp",
            ),
            PathBuf::from("/tmp/job.fchk")
        );
        assert_eq!(
            resolve_save_path(
                SaveDialog::Structure,
                PathBuf::from("/tmp/job.molden.input"),
                Some(11),
                "job.molden.input",
            ),
            PathBuf::from("/tmp/job.molden.input")
        );
        // Index 3 in VisualExport filters is SVG (*.svg)
        assert_eq!(
            resolve_save_path(
                SaveDialog::VisualExport,
                PathBuf::from("/tmp/c2h4.png"),
                Some(3),
                "c2h4.png",
            ),
            PathBuf::from("/tmp/c2h4.svg")
        );
    }

    #[test]
    fn finalize_resolved_save_path_confirms_overwrite_when_resolver_changes_destination() {
        let tmp = std::env::temp_dir().join(format!("cmdview_save_confirm_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let existing_png = tmp.join("figure.png");
        std::fs::write(&existing_png, b"old png").unwrap();

        // 1. All Files (*) with extensionless "figure" resolves to existing "figure.png":
        //    must ask confirm_overwrite(&figure.png); declining cancels (None), accepting returns Some(figure.png)
        let mut prompted_path = None;
        let denied = finalize_resolved_save_path(
            SaveDialog::Png,
            tmp.join("figure"),
            Some(1),
            "c2h4.png",
            |p| {
                prompted_path = Some(p.to_path_buf());
                false
            },
        );
        assert_eq!(prompted_path.as_deref(), Some(existing_png.as_path()));
        assert_eq!(denied, None, "declining post-resolve overwrite must cancel");

        let accepted = finalize_resolved_save_path(
            SaveDialog::Png,
            tmp.join("figure"),
            Some(1),
            "c2h4.png",
            |_| true,
        );
        assert_eq!(accepted.as_deref(), Some(existing_png.as_path()));

        // 2. Default suffixed name "c2h4_export.xyz" changed by dropdown filter (PDB = index 6)
        //    to an existing "c2h4_export.pdb": must confirm overwrite on "c2h4_export.pdb"
        let existing_pdb = tmp.join("c2h4_export.pdb");
        std::fs::write(&existing_pdb, b"old pdb").unwrap();
        let mut prompted_pdb = false;
        let denied_pdb = finalize_resolved_save_path(
            SaveDialog::Structure,
            tmp.join("c2h4_export.xyz"),
            Some(6),
            "c2h4_export.xyz",
            |p| {
                assert_eq!(p, existing_pdb.as_path());
                prompted_pdb = true;
                false
            },
        );
        assert!(prompted_pdb, "filter-changed suffix onto existing file must prompt");
        assert_eq!(denied_pdb, None);

        // 3. Unchanged path (e.g. existing POSCAR or explicitly typed existing figure.png) was
        //    already checked by the native dialog, so post-resolve must NOT double-prompt
        let existing_poscar = tmp.join("POSCAR");
        std::fs::write(&existing_poscar, b"old poscar").unwrap();
        let mut double_prompted = false;
        let kept_poscar = finalize_resolved_save_path(
            SaveDialog::Structure,
            existing_poscar.clone(),
            Some(1),
            "c2h4_export.xyz",
            |_| {
                double_prompted = true;
                false
            },
        );
        assert!(!double_prompted, "unchanged POSCAR path must not trigger a second prompt");
        assert_eq!(kept_poscar.as_deref(), Some(existing_poscar.as_path()));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
