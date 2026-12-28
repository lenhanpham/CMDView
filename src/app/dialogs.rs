//! Các hộp thoại modal trong cửa sổ chính (Info, Export PNG, chọn khoảng khung hình, báo lỗi).

pub(crate) mod error;
pub(crate) mod export_png;
pub(crate) mod info;
pub(crate) mod save_warn;
pub(crate) mod traj_range;

pub(crate) use save_warn::SaveWarnPrompt;
pub(crate) use traj_range::{PendingTraj, TrajPrompt};
