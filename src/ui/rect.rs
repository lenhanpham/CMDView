//! Kiểm tra tọa độ điểm nằm trong hình chữ nhật `Rect`.

use super::layout::Rect;

#[inline]
pub(crate) fn contains(r: Rect, pt: (f32, f32)) -> bool {
    pt.0 >= r.0 as f32
        && pt.0 < (r.0 + r.2) as f32
        && pt.1 >= r.1 as f32
        && pt.1 < (r.1 + r.3) as f32
}
