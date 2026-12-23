//! Bố cục các cửa sổ phụ và hộp thoại nhập liệu.

pub(crate) type Rect = (i32, i32, i32, i32);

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
    pub(crate) box_r: Rect,
    pub(crate) field_r: Rect,
    pub(crate) ok_r: Rect,
    pub(crate) cancel_r: Rect,
}

pub(crate) struct TrajBoxLayout {
    pub(crate) box_r: Rect,
    pub(crate) field_r: [Rect; 3],
    pub(crate) ok_r: Rect,
    pub(crate) cancel_r: Rect,
}
