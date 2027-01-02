//! Xuất ảnh PNG (DEFLATE thuần Rust), vector SVG/EPS, 3D glTF 2.0 (.glb), tọa độ cấu trúc, bảng CSV và hộp thoại lưu gốc của HĐH.

pub(crate) mod coords;
pub(crate) mod csv;
pub(crate) mod cube;
pub(crate) mod glb;
pub(crate) mod inplace;
pub(crate) mod plot_export;
pub(crate) mod png;
pub(crate) mod save_dialog;
pub(crate) mod vector;
pub(crate) mod wavefunction;

pub(crate) use coords::{is_gaussian_input_path, save_gaussian_with_template, save_structure};
pub(crate) use inplace::{
    classify_source_file, fingerprint_bytes, fingerprint_file, splice_coordinates_in_file,
    FileFingerprint, SaveTargetPolicy, SpliceOutcome,
};
#[cfg(test)]
pub(crate) use coords::{format_cif, format_gro, format_mol, format_mol2, format_pdb, format_poscar, format_xyz};
#[cfg(test)]
pub(crate) use csv::{format_properties_csv, format_trajectory_csv, format_uvvis_csv, format_vibrations_csv};
pub(crate) use csv::{PropsCsvTab, save_properties_csv, save_trajectory_csv, save_uvvis_csv, save_vibrations_csv};
#[cfg(test)]
pub(crate) use cube::format_cube;
pub(crate) use cube::save_cube;
pub(crate) use wavefunction::{MoldenExportOutcome, save_fchk, save_molden};
#[cfg(test)]
pub(crate) use glb::encode_glb;
pub(crate) use glb::save_glb;
pub(crate) use plot_export::{
    save_plot_eps, save_plot_glb, save_plot_svg, PlotDoc, PlotLine, PlotText, PlotTextAnchor,
};
#[cfg(test)]
pub(crate) use png::{encode_png, encode_png_rgb16, encode_png_rgba16, encode_png_rgba8, encode_pub_png};
pub(crate) use png::{save_png, save_pub_png};
#[cfg(not(test))]
pub(crate) use save_dialog::pick_save_path;
pub(crate) use save_dialog::{pick_open_field_path, pick_open_file_path, SaveDialog};
pub(crate) use vector::{
    save_eps, save_svg, ExportArrow, ExportAtom, ExportBg, ExportBond, ExportBondKind,
    ExportScene, ExportSurface,
};
