//! Xuất ảnh PNG (DEFLATE thuần Rust), tọa độ cấu trúc, bảng CSV và hộp thoại lưu gốc của HĐH.

pub(crate) mod coords;
pub(crate) mod csv;
pub(crate) mod png;
pub(crate) mod save_dialog;

pub(crate) use coords::save_structure;
#[cfg(test)]
pub(crate) use coords::{format_cif, format_gro, format_mol, format_mol2, format_pdb, format_poscar, format_xyz};
#[cfg(test)]
pub(crate) use csv::{format_trajectory_csv, format_uvvis_csv, format_vibrations_csv};
pub(crate) use csv::{save_trajectory_csv, save_uvvis_csv, save_vibrations_csv};
#[cfg(test)]
pub(crate) use png::encode_png;
pub(crate) use png::save_png;
pub(crate) use save_dialog::{pick_save_path, SaveDialog};
