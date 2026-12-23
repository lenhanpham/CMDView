//! Thanh menu góc trên trái, chuyển đổi kiểu hiển thị và trạng thái thời gian tooltip.

use super::{App, Style};
use crate::chem::bonds::Method;
use crate::ui::{
    layout::Rect,
    rect,
    widgets::{layout_tooltip, TooltipSpec},
};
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
    /// `immediate = true` (ví dụ khi di chuyển bằng phím Tab) sẽ fade-in ngay không cần chờ 450 ms.
    pub(crate) fn set_target_at(&mut self, target: Option<usize>, now: Instant, immediate: bool) -> bool {
        self.tick_at(now);
        match (self.phase.clone(), target) {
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
        match self.phase.clone() {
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

    /// Thời điểm tiếp theo event loop cần thức dậy (trả về `None` khi ổn định -> 0% CPU).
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

pub(crate) struct MenuItem {
    pub(crate) label: String,
    pub(crate) title: &'static str,
    pub(crate) shortcut: &'static str,
    pub(crate) desc: &'static str,
    pub(crate) active: Option<bool>,
}

impl MenuItem {
    pub(crate) fn tooltip_spec(&self) -> TooltipSpec<'_> {
        TooltipSpec {
            title: self.title,
            shortcut: self.shortcut,
            desc: self.desc,
        }
    }
}

impl App {
    pub(crate) fn menu_items(&self) -> [MenuItem; 14] {
        let method = match self.mol.method {
            Method::Valence => "Valence",
            Method::Length => "Length",
            Method::Single => "Single",
            Method::File => "From file",
        };
        let style = match self.view.style {
            Style::BallAndStick => "Ball stick",
            Style::Sphere => "Sphere",
            Style::Stick => "Stick",
        };
        [
            MenuItem {
                label: "Show H".into(),
                title: "Show/hide hydrogens",
                shortcut: "H",
                desc: "Toggle visibility of hydrogen atoms.",
                active: Some(self.view.show_h),
            },
            MenuItem {
                label: "Element".into(),
                title: "Element labels",
                shortcut: "L",
                desc: "Show or hide element symbols on atoms.",
                active: Some(self.view.symbols),
            },
            MenuItem {
                label: "Number".into(),
                title: "Atom indices",
                shortcut: "N",
                desc: "Show or hide 1-based atom numbers.",
                active: Some(self.view.numbers),
            },
            MenuItem {
                label: style.into(),
                title: "Display style",
                shortcut: "S",
                desc: "Cycle Ball & Stick, Sphere, and Stick views.",
                active: None,
            },
            MenuItem {
                label: "Axes".into(),
                title: "Coordinate axes",
                shortcut: "A",
                desc: "Show or hide the 3D X/Y/Z axes triad.",
                active: Some(self.view.axes),
            },
            MenuItem {
                label: "Reset".into(),
                title: "Reset view",
                shortcut: "R",
                desc: "Restore default camera rotation and zoom.",
                active: None,
            },
            MenuItem {
                label: method.into(),
                title: "Bond perception",
                shortcut: "B",
                desc: "Cycle Valence, Length, Single, and file bonds.",
                active: None,
            },
            MenuItem {
                label: "Kekule".into(),
                title: "Kekule bonds",
                shortcut: "K",
                desc: "Toggle alternating double vs aromatic rings.",
                active: Some(self.view.kekule),
            },
            MenuItem {
                label: "Trajectory".into(),
                title: "Trajectory plot",
                shortcut: "T",
                desc: "Open or close the energy/trajectory window.",
                active: Some(self.plot.want),
            },
            MenuItem {
                label: "Vibrations".into(),
                title: "Vibrations",
                shortcut: "V",
                desc: "Open or close vibrational modes and IR.",
                active: Some(self.vib_win.want),
            },
            MenuItem {
                label: "Export PNG".into(),
                title: "Export PNG",
                shortcut: "P",
                desc: "Save a high-resolution PNG image (custom DPI).",
                active: None,
            },
            MenuItem {
                label: "Save Coords".into(),
                title: "Save coordinates",
                shortcut: "E",
                desc: "Export geometry to XYZ, MOL, MOL2, CIF, or PDB.",
                active: None,
            },
            MenuItem {
                label: "Unit Cell".into(),
                title: "Unit cell box",
                shortcut: "U",
                desc: "Show or hide the periodic crystal cell edges.",
                active: Some(self.view.show_cell && self.mol.cell.is_some()),
            },
            MenuItem {
                label: "Info".into(),
                title: "Help & info",
                shortcut: "I",
                desc: "Show shortcuts, file formats, and version info.",
                active: Some(self.view.show_info),
            },
        ]
    }

    pub(crate) fn cycle_style(&mut self) {
        self.view.style = match self.view.style {
            Style::BallAndStick => Style::Sphere,
            Style::Sphere => Style::Stick,
            Style::Stick => Style::BallAndStick,
        };
    }

    pub(crate) fn trigger_menu(&mut self, index: usize) {
        match index {
            0 => self.view.show_h = !self.view.show_h,
            1 => self.view.symbols = !self.view.symbols,
            2 => self.view.numbers = !self.view.numbers,
            3 => self.cycle_style(),
            4 => self.view.axes = !self.view.axes,
            5 => self.reset(),
            6 => self.cycle_method(),
            7 => self.view.kekule = !self.view.kekule,
            8 => self.toggle_energy_plot(),
            9 => self.toggle_vibrations(),
            10 => self.open_export_prompt(),
            11 => self.save_coordinates(),
            12 => self.view.show_cell = !self.view.show_cell,
            13 => self.view.show_info = !self.view.show_info,
            _ => {}
        }
        if self.view.show_info
            || self.dialogs.export_prompt.is_some()
            || self.dialogs.traj_prompt.is_some()
            || self.dialogs.error_prompt.is_some()
        {
            self.clear_menu_tooltip();
        }
    }

    /// Khung tiêu đề menu góc trên trái (`☰ CMDView`), nhấp để ẩn/hiện toàn bộ menu.
    pub(crate) fn menu_toggle_rect(&self) -> Rect {
        let scale = self.scale();
        (6 * scale, 6 * scale, 128 * scale, 28 * scale)
    }

    pub(crate) fn menu_top(&self) -> i32 {
        36 * self.scale()
    }

    /// Khung bảng menu bao ngoài (thu gọn chỉ gồm tiêu đề `☰ CMDView`, mở rộng gồm đủ 14 nút).
    pub(crate) fn menu_panel_rect(&self) -> Rect {
        let scale = self.scale();
        let hdr = self.menu_toggle_rect();
        if !self.view.show_menu {
            return (hdr.0, hdr.1, 96 * scale, hdr.3);
        }
        let last = self.menu_item_rect(13);
        let pad = 8 * scale;
        (hdr.0, hdr.1, hdr.2, (last.1 + last.3 + pad) - hdr.1)
    }

    /// Khung chữ nhật bo góc đồng nhất cho mỗi mục menu bên trái (khoảng cách 4 px, cao 24 px).
    pub(crate) fn menu_item_rect(&self, row: usize) -> Rect {
        let scale = self.scale();
        let top = self.menu_top();
        (14 * scale, top + row as i32 * 28 * scale, 112 * scale, 24 * scale)
    }

    pub(crate) fn menu_tooltip_layout(&self, row: usize, canvas_w: i32, canvas_h: i32) -> (Rect, Vec<String>) {
        let scale = self.scale();
        let items = self.menu_items();
        let item = &items[row.min(items.len() - 1)];
        let anchor = self.menu_item_rect(row);
        let panel = self.menu_panel_rect();
        layout_tooltip(anchor, panel.0 + panel.2, &item.tooltip_spec(), canvas_w, canvas_h, scale)
    }

    /// Coi nút menu, khoảng đệm nối và bản thân tooltip là cùng một vùng hover để tránh nhấp nháy.
    fn is_over_tooltip_or_bridge(&self, row: usize, pt: (f32, f32)) -> bool {
        let (cw, ch) = self.view.last_size;
        if cw <= 0 || ch <= 0 {
            return false;
        }
        let (tip_r, _) = self.menu_tooltip_layout(row, cw, ch);
        if rect::contains(tip_r, pt) {
            return true;
        }
        let btn = self.menu_item_rect(row);
        if tip_r.0 >= btn.0 + btn.2 {
            let bridge_y0 = btn.1.min(tip_r.1);
            let bridge_y1 = (btn.1 + btn.3).max(tip_r.1 + tip_r.3);
            let bridge = (btn.0 + btn.2, bridge_y0, tip_r.0 - (btn.0 + btn.2), bridge_y1 - bridge_y0);
            rect::contains(bridge, pt)
        } else {
            let bridge_y0 = btn.1.min(tip_r.1);
            let bridge_y1 = (btn.1 + btn.3).max(tip_r.1 + tip_r.3);
            let bridge_x0 = btn.0.min(tip_r.0);
            let bridge_x1 = (btn.0 + btn.2).max(tip_r.0 + tip_r.2);
            let bridge = (bridge_x0, bridge_y0, bridge_x1 - bridge_x0, bridge_y1 - bridge_y0);
            rect::contains(bridge, pt)
        }
    }

    pub(crate) fn menu_hover_at(&self, pt: (f32, f32)) -> Option<usize> {
        if !self.view.show_menu
            || self.dialogs.error_prompt.is_some()
            || self.dialogs.traj_prompt.is_some()
            || self.dialogs.export_prompt.is_some()
            || self.view.show_info
        {
            return None;
        }
        (0..14).find(|&row| rect::contains(self.menu_item_rect(row), pt))
    }

    pub(crate) fn clear_menu_tooltip(&mut self) -> bool {
        let mut changed = false;
        if self.view.menu_hover.take().is_some() {
            changed = true;
        }
        if self.view.menu_focus.take().is_some() {
            changed = true;
        }
        if self.view.tooltip.clear() {
            changed = true;
        }
        changed
    }

    pub(crate) fn update_menu_hover(&mut self) -> bool {
        self.update_menu_hover_at(Instant::now())
    }

    pub(crate) fn update_menu_hover_at(&mut self, now: Instant) -> bool {
        let direct = self.menu_hover_at(self.input.mouse);
        let mut changed = false;
        if direct.is_some() && self.view.menu_focus.take().is_some() {
            changed = true;
        }
        let effective_hover = direct.or_else(|| {
            if !self.view.show_menu
                || self.dialogs.error_prompt.is_some()
                || self.dialogs.traj_prompt.is_some()
                || self.dialogs.export_prompt.is_some()
                || self.view.show_info
            {
                return None;
            }
            let row = self.view.tooltip.active_row()?;
            self.is_over_tooltip_or_bridge(row, self.input.mouse).then_some(row)
        });
        if effective_hover != self.view.menu_hover {
            self.view.menu_hover = effective_hover;
            changed = true;
        }
        let target = self.view.menu_hover.or(self.view.menu_focus);
        if self.view.tooltip.set_target_at(target, now, false) {
            changed = true;
        }
        changed
    }

    /// Điều hướng menu bằng phím Tab / Shift+Tab và hiện tooltip ngay cho mục đang chọn.
    pub(crate) fn step_menu_focus(&mut self, delta: isize) -> bool {
        if !self.view.show_menu
            || self.dialogs.error_prompt.is_some()
            || self.dialogs.traj_prompt.is_some()
            || self.dialogs.export_prompt.is_some()
            || self.view.show_info
        {
            return false;
        }
        let n = 14isize;
        let next = match self.view.menu_focus {
            None => if delta >= 0 { 0 } else { (n - 1) as usize },
            Some(cur) => ((cur as isize + delta).rem_euclid(n)) as usize,
        };
        self.view.menu_focus = Some(next);
        self.view.menu_hover = None;
        self.view.tooltip.set_target_at(Some(next), Instant::now(), true);
        true
    }

    pub(crate) fn tick_tooltip(&mut self) -> bool {
        self.view.tooltip.tick_at(Instant::now())
    }

    pub(crate) fn click_menu(&mut self) -> bool {
        let hdr = if self.view.show_menu {
            self.menu_toggle_rect()
        } else {
            self.menu_panel_rect()
        };
        if rect::contains(hdr, self.input.mouse) {
            self.view.show_menu = !self.view.show_menu;
            if !self.view.show_menu {
                self.clear_menu_tooltip();
            }
            return true;
        }
        if let Some(row) = self.menu_hover_at(self.input.mouse) {
            self.view.menu_focus = None;
            self.trigger_menu(row);
            return true;
        }
        false
    }
}
