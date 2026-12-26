//! Hộp thoại lưu file gốc theo từng hệ điều hành (không cần thư viện ngoài).

use crate::io::uvvis::OpticalKind;
use crate::io::vibrations::SpectrumKind;
use std::path::{Path, PathBuf};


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
    Cube,
}

pub fn pick_save_path(kind: SaveDialog, source_path: Option<&Path>) -> Option<PathBuf> {
    let dir = source_path
        .and_then(|p| p.parent())
        .filter(|p| !p.as_os_str().is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));
    let stem = source_path
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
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
        SaveDialog::Cube => format!("{stem}_field.cube"),
    };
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
    let (filter_pairs, title_str, def_ext_str): (&[(&str, &str)], &str, &str) = match kind {
        SaveDialog::Png => (
            &[("PNG Image (*.png)", "*.png")],
            "Render Publication Image",
            "png",
        ),
        SaveDialog::VisualExport => (
            &[
                ("PNG Live Screen (*.png)", "*.png"),
                ("SVG Vector Graphics (*.svg)", "*.svg"),
                ("EPS Vector Graphics (*.eps)", "*.eps"),
                ("glTF 2.0 3D Binary (*.glb)", "*.glb"),
            ],
            "Export Visualization",
            "png",
        ),
        SaveDialog::Structure | SaveDialog::TrajectoryFrame(_) => (
            &[
                ("XYZ (*.xyz)", "*.xyz"),
                ("MDL Molfile (*.mol)", "*.mol"),
                ("Tripos MOL2 (*.mol2)", "*.mol2"),
                ("CIF (*.cif)", "*.cif"),
                ("PDB (*.pdb)", "*.pdb"),
                ("GRO (*.gro)", "*.gro"),
                ("VASP POSCAR (*.vasp)", "*.vasp"),
            ],
            "Save Coordinates",
            "xyz",
        ),
        SaveDialog::Csv => (
            &[("CSV Data (*.csv)", "*.csv")],
            "Export Energy CSV",
            "csv",
        ),
        SaveDialog::VibCsv => (
            &[("CSV Data (*.csv)", "*.csv")],
            "Export Vibrations CSV",
            "csv",
        ),
        SaveDialog::SpectrumPng(SpectrumKind::Ir) => (
            &[
                ("PNG Image (*.png)", "*.png"),
                ("SVG Vector Graphics (*.svg)", "*.svg"),
                ("EPS Vector Graphics (*.eps)", "*.eps"),
                ("glTF 2.0 3D Binary (*.glb)", "*.glb"),
            ],
            "Export IR Spectrum",
            "png",
        ),
        SaveDialog::SpectrumPng(SpectrumKind::Raman) => (
            &[
                ("PNG Image (*.png)", "*.png"),
                ("SVG Vector Graphics (*.svg)", "*.svg"),
                ("EPS Vector Graphics (*.eps)", "*.eps"),
                ("glTF 2.0 3D Binary (*.glb)", "*.glb"),
            ],
            "Export Raman Spectrum",
            "png",
        ),
        SaveDialog::UvVisPng(OpticalKind::UvVis) => (
            &[
                ("PNG Image (*.png)", "*.png"),
                ("SVG Vector Graphics (*.svg)", "*.svg"),
                ("EPS Vector Graphics (*.eps)", "*.eps"),
                ("glTF 2.0 3D Binary (*.glb)", "*.glb"),
            ],
            "Export UV-Vis Spectrum",
            "png",
        ),
        SaveDialog::UvVisPng(OpticalKind::Ecd) => (
            &[
                ("PNG Image (*.png)", "*.png"),
                ("SVG Vector Graphics (*.svg)", "*.svg"),
                ("EPS Vector Graphics (*.eps)", "*.eps"),
                ("glTF 2.0 3D Binary (*.glb)", "*.glb"),
            ],
            "Export ECD Spectrum",
            "png",
        ),
        SaveDialog::UvVisCsv(OpticalKind::UvVis) => (
            &[("CSV Data (*.csv)", "*.csv")],
            "Export UV-Vis CSV",
            "csv",
        ),
        SaveDialog::UvVisCsv(OpticalKind::Ecd) => (
            &[("CSV Data (*.csv)", "*.csv")],
            "Export ECD CSV",
            "csv",
        ),
        SaveDialog::Cube => (
            &[("Volumetric Cube (*.cube;*.cub)", "*.cube;*.cub")],
            "Export Volumetric Cube",
            "cube",
        ),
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
    let def_w: Vec<u16> = default_name.encode_utf16().collect();
    let copy_len = def_w.len().min(file_buf.len() - 1);
    file_buf[..copy_len].copy_from_slice(&def_w[..copy_len]);

    let init_dir = wide(&dir.to_string_lossy());
    let title = wide(title_str);
    let def_ext = wide(def_ext_str);

    // OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR | OFN_PATHMUSTEXIST | OFN_EXPLORER
    let flags = 0x0000_0002 | 0x0000_0008 | 0x0000_0800 | 0x0008_0000;
    let mut ofn = OpenFileNameW {
        l_struct_size: std::mem::size_of::<OpenFileNameW>() as u32,
        hwnd_owner: std::ptr::null_mut(),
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
        lpstr_def_ext: def_ext.as_ptr(),
        l_cust_data: 0,
        lpfn_hook: std::ptr::null(),
        lp_template_name: std::ptr::null(),
        pv_reserved: std::ptr::null_mut(),
        dw_reserved: 0,
        flags_ex: 0,
    };

    let ok = unsafe { GetSaveFileNameW(&mut ofn) };
    if ok == 0 { return None; }
    let end = file_buf.iter().position(|&c| c == 0).unwrap_or(file_buf.len());
    let mut path = PathBuf::from(String::from_utf16_lossy(&file_buf[..end]));
    if path.extension().is_none() {
        let ext = match kind {
            SaveDialog::Png => "png",
            SaveDialog::VisualExport | SaveDialog::SpectrumPng(_) | SaveDialog::UvVisPng(_) => {
                match ofn.n_filter_index {
                    2 => "svg",
                    3 => "eps",
                    4 => "glb",
                    _ => "png",
                }
            }
            SaveDialog::Csv | SaveDialog::VibCsv | SaveDialog::UvVisCsv(_) => "csv",
            SaveDialog::Cube => "cube",
            SaveDialog::Structure | SaveDialog::TrajectoryFrame(_) => match ofn.n_filter_index {
                2 => "mol",
                3 => "mol2",
                4 => "cif",
                5 => "pdb",
                6 => "gro",
                7 => "vasp",
                _ => "xyz",
            },
        };
        path.set_extension(ext);
    }
    Some(path)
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
                    "Volumetric & Wavefunction (*.cube;*.cub;*.fchk;*.fch;*.molden;*.molf;CHGCAR*;LOCPOT*;ELFCAR*;PARCHG*)",
                    "*.cube;*.cub;*.fchk;*.fch;*.molden;*.molf;CHGCAR*;CHG;LOCPOT*;ELFCAR*;PARCHG*;AECCAR*",
                ),
                ("All Files (*.*)", "*.*"),
            ],
            "Load Volumetric Field",
        )
    } else {
        (
            &[
                (
                    "All Supported Files (*.xyz;*.pdb;*.gro;*.mol;*.mol2;*.cif;*.log;*.out;*.vasp;*.xml;*.dcd;*.xtc;*.cube;*.fchk;*.molden)",
                    "*.xyz;*.pdb;*.ent;*.gro;*.mol;*.sdf;*.mol2;*.cif;*.mmcif;*.log;*.out;*.vasp;*.xml;*.dcd;*.xtc;*.cube;*.cub;*.fchk;*.fch;*.molden;*.molf;*.mold;POSCAR*;CONTCAR*;XDATCAR*;CHGCAR*;CHG;LOCPOT*;ELFCAR*;PARCHG*;AECCAR*",
                ),
                (
                    "Structures (*.xyz;*.pdb;*.gro;*.mol;*.sdf;*.mol2;*.cif;*.vasp;POSCAR*;CONTCAR*)",
                    "*.xyz;*.pdb;*.ent;*.gro;*.mol;*.sdf;*.mol2;*.cif;*.mmcif;*.vasp;POSCAR*;CONTCAR*",
                ),
                ("QM Outputs (*.log;*.out;*.xml)", "*.log;*.out;*.xml"),
                ("Trajectories (*.dcd;*.xtc;*.xyz;*.pdb;*.gro;XDATCAR*)", "*.dcd;*.xtc;*.xyz;*.pdb;*.gro;XDATCAR*"),
                (
                    "Volumetric & Wavefunction (*.cube;*.cub;*.fchk;*.fch;*.molden;CHGCAR*;LOCPOT*)",
                    "*.cube;*.cub;*.fchk;*.fch;*.molden;*.molf;*.mold;CHGCAR*;CHG;LOCPOT*;ELFCAR*;PARCHG*;AECCAR*",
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
        hwnd_owner: std::ptr::null_mut(),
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

#[cfg(target_os = "macos")]
fn pick_save_path_platform(kind: SaveDialog, dir: &Path, default_name: &str) -> Option<PathBuf> {
    let prompt = match kind {
        SaveDialog::Png => "Render Publication Image (.png)",
        SaveDialog::VisualExport => "Export Visualization (.png, .svg, .eps, .glb)",
        SaveDialog::Structure | SaveDialog::TrajectoryFrame(_) => "Save Coordinates (.xyz, .mol, .mol2, .cif, .pdb, .gro, .vasp)",
        SaveDialog::Csv => "Export Energy CSV (.csv)",
        SaveDialog::VibCsv => "Export Vibrations CSV (.csv)",
        SaveDialog::SpectrumPng(SpectrumKind::Ir) => "Export IR Spectrum (.png, .svg, .eps, .glb)",
        SaveDialog::SpectrumPng(SpectrumKind::Raman) => "Export Raman Spectrum (.png, .svg, .eps, .glb)",
        SaveDialog::UvVisPng(OpticalKind::UvVis) => "Export UV-Vis Spectrum (.png, .svg, .eps, .glb)",
        SaveDialog::UvVisPng(OpticalKind::Ecd) => "Export ECD Spectrum (.png, .svg, .eps, .glb)",
        SaveDialog::UvVisCsv(OpticalKind::UvVis) => "Export UV-Vis CSV (.csv)",
        SaveDialog::UvVisCsv(OpticalKind::Ecd) => "Export ECD CSV (.csv)",
        SaveDialog::Cube => "Export Volumetric Cube (.cube)",
    };
    let script = format!(
        "POSIX path of (choose file name with prompt \"{prompt}\" default name \"{default_name}\" default location POSIX file \"{}\")",
        dir.display().to_string().replace('"', "\\\"")
    );
    match std::process::Command::new("osascript").args(["-e", &script]).output() {
        Ok(out) if out.status.success() => {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            (!p.is_empty()).then(|| PathBuf::from(p))
        }
        Ok(_) => None, // Người dùng nhấn Cancel
        Err(_) => Some(dir.join(default_name)),
    }
}

#[cfg(target_os = "macos")]
fn pick_open_file_platform(dir: &Path, fields_only: bool) -> Option<PathBuf> {
    let prompt = if fields_only {
        "Load Volumetric / Wavefunction (.cube, .fchk, .molden)"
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
fn pick_save_path_platform(kind: SaveDialog, dir: &Path, default_name: &str) -> Option<PathBuf> {
    let default_full = dir.join(default_name);
    let default_str = default_full.to_string_lossy().into_owned();
    let (title, filter) = match kind {
        SaveDialog::Png => ("Render Publication Image", "PNG Image | *.png"),
        SaveDialog::VisualExport => (
            "Export Visualization",
            "Visual Exports (*.png, *.svg, *.eps, *.glb) | *.png *.svg *.eps *.glb",
        ),
        SaveDialog::Structure | SaveDialog::TrajectoryFrame(_) => ("Save Coordinates", "Structures | *.xyz *.mol *.mol2 *.cif *.pdb *.gro *.vasp"),
        SaveDialog::Csv => ("Export Energy CSV", "CSV Data | *.csv"),
        SaveDialog::VibCsv => ("Export Vibrations CSV", "CSV Data | *.csv"),
        SaveDialog::SpectrumPng(SpectrumKind::Ir) => (
            "Export IR Spectrum",
            "Spectrum Exports (*.png, *.svg, *.eps, *.glb) | *.png *.svg *.eps *.glb",
        ),
        SaveDialog::SpectrumPng(SpectrumKind::Raman) => (
            "Export Raman Spectrum",
            "Spectrum Exports (*.png, *.svg, *.eps, *.glb) | *.png *.svg *.eps *.glb",
        ),
        SaveDialog::UvVisPng(OpticalKind::UvVis) => (
            "Export UV-Vis Spectrum",
            "Spectrum Exports (*.png, *.svg, *.eps, *.glb) | *.png *.svg *.eps *.glb",
        ),
        SaveDialog::UvVisPng(OpticalKind::Ecd) => (
            "Export ECD Spectrum",
            "Spectrum Exports (*.png, *.svg, *.eps, *.glb) | *.png *.svg *.eps *.glb",
        ),
        SaveDialog::UvVisCsv(OpticalKind::UvVis) => ("Export UV-Vis CSV", "CSV Data | *.csv"),
        SaveDialog::UvVisCsv(OpticalKind::Ecd) => ("Export ECD CSV", "CSV Data | *.csv"),
        SaveDialog::Cube => ("Export Volumetric Cube", "Volumetric Cube | *.cube *.cub"),
    };
    if let Ok(out) = std::process::Command::new("zenity")
        .args([
            "--file-selection",
            "--save",
            "--confirm-overwrite",
            "--title",
            title,
            "--filename",
            &default_str,
            "--file-filter",
            filter,
        ])
        .output()
    {
        if out.status.success() {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return (!p.is_empty()).then(|| PathBuf::from(p));
        }
        return None; // Người dùng nhấn Cancel
    }
    if let Ok(out) = std::process::Command::new("kdialog")
        .args(["--getsavefilename", &default_str, filter])
        .output()
    {
        if out.status.success() {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return (!p.is_empty()).then(|| PathBuf::from(p));
        }
        return None;
    }
    Some(default_full)
}

#[cfg(all(unix, not(target_os = "macos")))]
fn pick_open_file_platform(dir: &Path, fields_only: bool) -> Option<PathBuf> {
    let dir_str = format!("{}/", dir.to_string_lossy().trim_end_matches('/'));
    let (title, zenity_filter, kdialog_filter) = if fields_only {
        (
            "Load Volumetric Field",
            "Volumetric & Wavefunction | *.cube *.cub *.fchk *.fch *.molden *.molf *.mold CHGCAR* CHG LOCPOT* ELFCAR* PARCHG* AECCAR*",
            "*.cube *.cub *.fchk *.fch *.molden *.molf|Volumetric & Wavefunction",
        )
    } else {
        (
            "Open File",
            "Supported Files | *.xyz *.pdb *.ent *.gro *.mol *.sdf *.mol2 *.cif *.mmcif *.log *.out *.vasp *.xml *.dcd *.xtc *.cube *.cub *.fchk *.fch *.molden *.molf *.mold POSCAR* CONTCAR* XDATCAR* CHGCAR* CHG LOCPOT* ELFCAR* PARCHG* AECCAR*",
            "*.xyz *.pdb *.gro *.mol *.mol2 *.cif *.log *.out *.vasp *.xml *.dcd *.xtc *.cube *.fchk *.molden|Supported Files",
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
            zenity_filter,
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
        .args(["--getopenfilename", &dir_str, kdialog_filter])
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
