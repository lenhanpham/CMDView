//! Bố cục các cửa sổ phụ và hộp thoại nhập liệu.

pub(crate) type Rect = (i32, i32, i32, i32);

/// Quy đổi kích thước logic sang pixel vật lý theo hệ số DPI thực (hỗ trợ 1.0, 1.25, 1.5, 2.0...).
#[inline]
pub(crate) fn px(v: i32, scale: f32) -> i32 {
    (v as f32 * scale).round() as i32
}

pub(crate) struct PlotLayout {
    pub(crate) plot_r: Rect,
    pub(crate) prev_r: Rect,
    pub(crate) play_r: Rect,
    pub(crate) next_r: Rect,
    pub(crate) stride_minus_r: Rect,
    pub(crate) stride_r: Rect,
    pub(crate) stride_plus_r: Rect,
    pub(crate) unit_r: Rect,
    pub(crate) csv_r: Rect,
    pub(crate) coords_r: Rect,
}

pub(crate) struct VibLayout {
    pub(crate) play_r: Rect,
    pub(crate) minus_r: Rect,
    pub(crate) amp_r: Rect,
    pub(crate) plus_r: Rect,
    pub(crate) vec_r: Rect,
    pub(crate) spectra_r: Rect,
    pub(crate) csv_r: Rect,
    pub(crate) coords_r: Rect,
    pub(crate) scale_lbl_x: i32,
    pub(crate) scale_r: Rect,
    pub(crate) table_top: i32,
    pub(crate) row_h: i32,
}

pub(crate) struct SpectraLayout {
    pub(crate) plot_r: Rect,
    pub(crate) ir_r: Rect,
    pub(crate) raman_r: Rect,
    pub(crate) grid_r: Rect,
    pub(crate) sticks_r: Rect,
    pub(crate) mode_r: Rect,
    pub(crate) png_r: Rect,
    pub(crate) csv_r: Rect,
}

pub(crate) struct ExportBoxLayout {
    pub(crate) field_r: Rect,
    pub(crate) mode_r: [Rect; 3],
    pub(crate) size_r: [Rect; 5],
    pub(crate) samples_r: [Rect; 4],
    pub(crate) transparent_r: Rect,
    pub(crate) bit16_r: Rect,
    pub(crate) ok_r: Rect,
    pub(crate) cancel_r: Rect,
}

pub(crate) struct TrajBoxLayout {
    pub(crate) box_r: Rect,
    pub(crate) field_r: [Rect; 3],
    pub(crate) ok_r: Rect,
    pub(crate) cancel_r: Rect,
}

pub(crate) struct SubmenuLayout {
    pub(crate) panel_r: Rect,
    pub(crate) items: Vec<Rect>,
    pub(crate) dividers: Vec<i32>,
}

pub(crate) struct UvVisLayout {
    pub(crate) plot_r: Rect,
    pub(crate) uv_r: Rect,
    pub(crate) ecd_r: Rect,
    pub(crate) axis_r: Rect,
    pub(crate) aux_a_r: Rect,     // Gauss/Lorentz (discrete) or Abs/Eps2/Eps1 (VASP)
    pub(crate) aux_b_r: Rect,     // Spin filter (discrete) or Polarization (VASP)
    pub(crate) minus_r: Rect,     // FWHM -
    pub(crate) fwhm_r: Rect,      // FWHM TextInput
    pub(crate) plus_r: Rect,      // FWHM +
    pub(crate) grid_r: Rect,
    pub(crate) sticks_r: Rect,
    pub(crate) png_r: Rect,
    pub(crate) csv_r: Rect,
    pub(crate) table_hdr_y: i32,
    pub(crate) table_top: i32,
    pub(crate) row_h: i32,
}

pub(crate) struct PropsLayout {
    pub(crate) summary_r: Rect,
    pub(crate) charges_r: Rect,
    pub(crate) forces_r: Rect,
    pub(crate) scheme_r: Rect,
    pub(crate) csv_r: Rect,
    pub(crate) body_top: i32,
    pub(crate) table_hdr_y: i32,
    pub(crate) table_top: i32,
    pub(crate) row_h: i32,
}
