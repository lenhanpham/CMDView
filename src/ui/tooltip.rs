//! Máy trạng thái thời gian và hiệu ứng fade cho tooltip dùng chung giữa menu chính và cửa sổ phụ.

use std::time::{Duration, Instant};

pub(crate) const TOOLTIP_SHOW_DELAY: Duration = Duration::from_millis(450);
pub(crate) const TOOLTIP_FADE_IN: Duration = Duration::from_millis(120);
pub(crate) const TOOLTIP_HIDE_DELAY: Duration = Duration::from_millis(150);
pub(crate) const TOOLTIP_FADE_OUT: Duration = Duration::from_millis(100);
const TOOLTIP_FRAME_STEP: Duration = Duration::from_millis(16);

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum TooltipPhase {
    Pending { row: usize, since: Instant },
    FadingIn { row: usize, start: Instant, from_alpha: f32 },
    Visible { row: usize },
    HideDelay { row: usize, since: Instant },
    FadingOut { row: usize, start: Instant, from_alpha: f32 },
}

#[derive(Default)]
pub(crate) struct TooltipState {
    pub(crate) phase: Option<TooltipPhase>,
}

impl TooltipState {
    pub(crate) fn clear(&mut self) -> bool {
        self.phase.take().is_some()
    }

    pub(crate) fn active_row(&self) -> Option<usize> {
        match self.phase {
            Some(TooltipPhase::FadingIn { row, .. })
            | Some(TooltipPhase::Visible { row })
            | Some(TooltipPhase::HideDelay { row, .. }) => Some(row),
            _ => None,
        }
    }

    pub(crate) fn render_state_at(&self, now: Instant) -> Option<(usize, f32)> {
        match self.phase? {
            TooltipPhase::Pending { .. } => None,
            TooltipPhase::FadingIn { row, start, from_alpha } => {
                let t = (now.saturating_duration_since(start).as_secs_f32()
                    / TOOLTIP_FADE_IN.as_secs_f32())
                .clamp(0.0, 1.0);
                Some((row, from_alpha + (1.0 - from_alpha) * t))
            }
            TooltipPhase::Visible { row } | TooltipPhase::HideDelay { row, .. } => Some((row, 1.0)),
            TooltipPhase::FadingOut { row, start, from_alpha } => {
                let t = (now.saturating_duration_since(start).as_secs_f32()
                    / TOOLTIP_FADE_OUT.as_secs_f32())
                .clamp(0.0, 1.0);
                let alpha = from_alpha * (1.0 - t);
                (alpha > 0.001).then_some((row, alpha))
            }
        }
    }

    /// Cập nhật mục tiêu hover/focus cho tooltip tại thời điểm `now`.
    /// `immediate = true` (ví dụ khi điều hướng bằng phím Tab) sẽ fade-in ngay không chờ 450 ms.
    pub(crate) fn set_target_at(&mut self, target: Option<usize>, now: Instant, immediate: bool) -> bool {
        self.tick_at(now);
        match (self.phase, target) {
            (None, None) => false,
            (None, Some(row)) => {
                self.phase = Some(if immediate {
                    TooltipPhase::FadingIn { row, start: now, from_alpha: 0.0 }
                } else {
                    TooltipPhase::Pending { row, since: now }
                });
                immediate
            }
            (Some(TooltipPhase::Pending { row: cur, .. }), Some(next)) if cur == next => {
                if immediate {
                    self.phase = Some(TooltipPhase::FadingIn { row: next, start: now, from_alpha: 0.0 });
                    true
                } else {
                    false
                }
            }
            (Some(TooltipPhase::Pending { .. }), Some(next)) => {
                self.phase = Some(if immediate {
                    TooltipPhase::FadingIn { row: next, start: now, from_alpha: 0.0 }
                } else {
                    TooltipPhase::Pending { row: next, since: now }
                });
                immediate
            }
            (Some(TooltipPhase::Pending { .. }), None) => {
                self.phase = None;
                false
            }
            (Some(TooltipPhase::FadingIn { row: cur, start, from_alpha }), Some(next)) => {
                if cur == next {
                    false
                } else {
                    self.phase = Some(TooltipPhase::FadingIn { row: next, start, from_alpha });
                    true
                }
            }
            (Some(TooltipPhase::FadingIn { row, from_alpha, .. }), None) => {
                let cur_a = self.render_state_at(now).map_or(from_alpha, |(_, a)| a);
                self.phase = Some(TooltipPhase::FadingOut { row, start: now, from_alpha: cur_a });
                true
            }
            (Some(TooltipPhase::Visible { row: cur }), Some(next)) => {
                if cur == next {
                    false
                } else {
                    self.phase = Some(TooltipPhase::Visible { row: next });
                    true
                }
            }
            (Some(TooltipPhase::Visible { row }), None) => {
                self.phase = Some(TooltipPhase::HideDelay { row, since: now });
                false
            }
            (Some(TooltipPhase::HideDelay { row: cur, .. }), Some(next)) => {
                self.phase = Some(TooltipPhase::Visible { row: next });
                cur != next
            }
            (Some(TooltipPhase::HideDelay { .. }), None) => false,
            (Some(TooltipPhase::FadingOut { .. }), Some(next)) => {
                let cur_a = self.render_state_at(now).map_or(0.0, |(_, a)| a);
                self.phase = Some(TooltipPhase::FadingIn { row: next, start: now, from_alpha: cur_a });
                true
            }
            (Some(TooltipPhase::FadingOut { .. }), None) => false,
        }
    }

    /// Chuyển pha khi đến hạn delay/fade. Trả về `true` nếu cần vẽ lại khung hình.
    pub(crate) fn tick_at(&mut self, now: Instant) -> bool {
        match self.phase {
            Some(TooltipPhase::Pending { row, since }) if now >= since + TOOLTIP_SHOW_DELAY => {
                self.phase = Some(TooltipPhase::FadingIn { row, start: now, from_alpha: 0.0 });
                true
            }
            Some(TooltipPhase::FadingIn { row, start, .. }) => {
                if now >= start + TOOLTIP_FADE_IN {
                    self.phase = Some(TooltipPhase::Visible { row });
                }
                true
            }
            Some(TooltipPhase::HideDelay { row, since }) if now >= since + TOOLTIP_HIDE_DELAY => {
                self.phase = Some(TooltipPhase::FadingOut { row, start: now, from_alpha: 1.0 });
                true
            }
            Some(TooltipPhase::FadingOut { start, .. }) => {
                if now >= start + TOOLTIP_FADE_OUT {
                    self.phase = None;
                }
                true
            }
            _ => false,
        }
    }

    /// Thời điểm tiếp theo event loop cần thức dậy (`None` khi ổn định -> 0% CPU).
    pub(crate) fn next_wake(&self, now: Instant) -> Option<Instant> {
        match self.phase? {
            TooltipPhase::Pending { since, .. } => Some(since + TOOLTIP_SHOW_DELAY),
            TooltipPhase::FadingIn { start, .. } => Some((now + TOOLTIP_FRAME_STEP).min(start + TOOLTIP_FADE_IN)),
            TooltipPhase::Visible { .. } => None,
            TooltipPhase::HideDelay { since, .. } => Some(since + TOOLTIP_HIDE_DELAY),
            TooltipPhase::FadingOut { start, .. } => Some((now + TOOLTIP_FRAME_STEP).min(start + TOOLTIP_FADE_OUT)),
        }
    }
}
