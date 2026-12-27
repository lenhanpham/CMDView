//! Reusable vertical scrollbar widget with proportional thumb, click-drag, track jump, and wheel clamping.

use crate::render::Canvas;
use crate::ui::layout::{px, Rect};
use crate::ui::rect;

/// Persistent drag state for an interactive `VerticalScrollbar`.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct ScrollbarState {
    pub(crate) dragging: bool,
    pub(crate) grab_y: f32,
}

/// Computed geometry for a visible vertical scrollbar.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScrollbarGeometry {
    pub(crate) track_r: Rect,
    pub(crate) thumb_r: Rect,
    pub(crate) max_scroll: usize,
}

pub(crate) struct VerticalScrollbar;

impl VerticalScrollbar {
    /// Compute track and thumb rectangles; returns `None` when all `total` items fit in `visible`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn layout(
        track_x: i32,
        track_y: i32,
        track_w: i32,
        track_h: i32,
        scale: f32,
        total: usize,
        visible: usize,
        scroll: usize,
    ) -> Option<ScrollbarGeometry> {
        if total <= visible || visible == 0 {
            return None;
        }
        let sb_w = track_w.max(8);
        let h = track_h.max(px(24, scale));
        let max_scroll = total - visible;
        let clamped_scroll = scroll.min(max_scroll);
        let min_thumb = px(22, scale).min(h);
        let thumb_h = (((visible as f32 / total as f32) * h as f32).round() as i32)
            .clamp(min_thumb, h);
        let travel = (h - thumb_h).max(0);
        let thumb_y =
            track_y + ((clamped_scroll as f32 / max_scroll as f32) * travel as f32).round() as i32;
        let inset = px(1, scale).max(1);
        let track_r = (track_x, track_y, sb_w, h);
        let thumb_r = (
            track_x + inset,
            thumb_y,
            (sb_w - 2 * inset).max(4),
            thumb_h,
        );
        Some(ScrollbarGeometry {
            track_r,
            thumb_r,
            max_scroll,
        })
    }

    /// Layout a vertical scrollbar inset along the right edge of a rounded panel card.
    pub(crate) fn layout_in_card(
        card_r: Rect,
        list_top: i32,
        scale: f32,
        total: usize,
        visible: usize,
        scroll: usize,
    ) -> Option<ScrollbarGeometry> {
        let sb_w = px(10, scale).max(8);
        let pad = px(4, scale);
        let track_x = card_r.0 + card_r.2 - sb_w - pad;
        let track_h = card_r.1 + card_r.3 - list_top - pad;
        Self::layout(track_x, list_top, sb_w, track_h, scale, total, visible, scroll)
    }

    /// Layout a vertical scrollbar flush along the right edge of a full-width subwindow table.
    pub(crate) fn layout_edge(
        canvas_w: i32,
        canvas_h: i32,
        top_y: i32,
        scale: f32,
        total: usize,
        visible: usize,
        scroll: usize,
    ) -> Option<ScrollbarGeometry> {
        let sb_w = px(10, scale).max(8);
        let pad = px(2, scale);
        let track_x = (canvas_w - sb_w - pad).max(0);
        let track_h = canvas_h - top_y - pad;
        Self::layout(track_x, top_y, sb_w, track_h, scale, total, visible, scroll)
    }

    /// Paint the rounded scrollbar track and thumb with default, hover, and active-drag states.
    pub(crate) fn paint(
        canvas: &mut Canvas,
        geom: ScrollbarGeometry,
        mouse: (f32, f32),
        dragging: bool,
        scale: f32,
    ) {
        let hovered = rect::contains(geom.thumb_r, mouse);
        let track_rad = (geom.track_r.2 as f32 * 0.5).min(5.0 * scale);
        canvas.rounded_rect(
            geom.track_r.0,
            geom.track_r.1,
            geom.track_r.2,
            geom.track_r.3,
            track_rad,
            0xf1f5f9,
            0xe2e8f0,
            1.0,
        );
        let (fill, border) = if dragging {
            (0x2563eb, 0x1d4ed8)
        } else if hovered {
            (0x64748b, 0x475569)
        } else {
            (0x94a3b8, 0x94a3b8)
        };
        let thumb_rad = (geom.thumb_r.2 as f32 * 0.5).min(4.0 * scale);
        canvas.rounded_rect(
            geom.thumb_r.0,
            geom.thumb_r.1,
            geom.thumb_r.2,
            geom.thumb_r.3,
            thumb_rad,
            fill,
            border,
            1.0,
        );
    }

    /// Handle left mouse press: grabs the thumb in place or jumps the track and begins dragging.
    pub(crate) fn mouse_down(
        geom: ScrollbarGeometry,
        pt: (f32, f32),
        state: &mut ScrollbarState,
        scroll: &mut usize,
    ) -> bool {
        if !rect::contains(geom.track_r, pt) {
            return false;
        }
        *scroll = (*scroll).min(geom.max_scroll);
        state.dragging = true;
        if rect::contains(geom.thumb_r, pt) {
            state.grab_y = pt.1 - geom.thumb_r.1 as f32;
        } else {
            state.grab_y = geom.thumb_r.3 as f32 * 0.5;
            Self::update_scroll_from_y(geom, pt.1, state.grab_y, scroll);
        }
        true
    }

    /// Handle pointer motion while dragging the thumb; returns `true` if a drag is active.
    pub(crate) fn mouse_move(
        geom: ScrollbarGeometry,
        mouse_y: f32,
        state: &ScrollbarState,
        scroll: &mut usize,
    ) -> bool {
        if !state.dragging {
            return false;
        }
        Self::update_scroll_from_y(geom, mouse_y, state.grab_y, scroll);
        true
    }

    /// End an active thumb drag; returns `true` if a drag was active.
    pub(crate) fn mouse_up(state: &mut ScrollbarState) -> bool {
        if state.dragging {
            state.dragging = false;
            true
        } else {
            false
        }
    }

    /// Apply mouse-wheel step delta, clamped to `[0, total.saturating_sub(visible)]`.
    pub(crate) fn apply_wheel(
        scroll: &mut usize,
        delta_rows: isize,
        total: usize,
        visible: usize,
    ) -> bool {
        let max_scroll = total.saturating_sub(visible);
        let cur = (*scroll).min(max_scroll);
        let next = (cur as isize + delta_rows).clamp(0, max_scroll as isize) as usize;
        if next != *scroll {
            *scroll = next;
            true
        } else {
            false
        }
    }

    fn update_scroll_from_y(
        geom: ScrollbarGeometry,
        mouse_y: f32,
        grab_y: f32,
        scroll: &mut usize,
    ) {
        let travel = (geom.track_r.3 - geom.thumb_r.3).max(1) as f32;
        let thumb_top = mouse_y - grab_y;
        let frac = ((thumb_top - geom.track_r.1 as f32) / travel).clamp(0.0, 1.0);
        *scroll = ((frac * geom.max_scroll as f32).round() as usize).min(geom.max_scroll);
    }
}
