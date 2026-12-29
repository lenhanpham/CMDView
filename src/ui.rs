//! Thành phần giao diện tái sử dụng (bố cục, kiểm tra va chạm chữ nhật, nút bấm, ô nhập số).

pub(crate) mod color_wheel;
pub(crate) mod layout;
pub(crate) mod rect;
pub(crate) mod scrollbar;
pub(crate) mod text_input;
pub(crate) mod tooltip;
pub(crate) mod widgets;

pub(crate) use layout::{
    px, ExportBoxLayout, PlotLayout, PropsLayout, SpectraLayout, TrajBoxLayout, UvVisLayout,
    VibLayout,
};
pub(crate) use scrollbar::{ScrollbarGeometry, ScrollbarState, VerticalScrollbar};
pub(crate) use text_input::TextInput;
pub(crate) use tooltip::TooltipState;
