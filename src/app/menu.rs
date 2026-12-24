//! Thanh menu góc trên trái, chuyển đổi kiểu hiển thị và trạng thái thời gian tooltip.

use super::{App, Style};
use crate::chem::bonds::Method;
use crate::io::uvvis::UvVisSpectrum;
use crate::io::vibrations::Vibrations;
use crate::ui::{
    layout::{px, Rect, SubmenuLayout},
    rect,
    widgets::{layout_tooltip, TooltipSpec},
};
use std::time::Instant;

pub(crate) const PROPS_MENU_ROW: usize = 9;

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

pub(crate) struct PropertyMenuItem {
    pub(crate) label: &'static str,
    pub(crate) title: &'static str,
    pub(crate) shortcut: &'static str,
    pub(crate) desc: &'static str,
    pub(crate) active: bool,
    pub(crate) enabled: bool,
}

impl PropertyMenuItem {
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
                label: "Properties".into(),
                title: "Properties & analysis",
                shortcut: "V / O / F",
                desc: "Open Vibrations, UV-Vis / ECD, and Orbitals / Surfaces.",
                active: Some(
                    self.view.props_open
                        || self.vib_win.want
                        || self.uvvis.want
                        || self.surf_win.want,
                ),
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
                desc: "Export geometry to XYZ, MOL, MOL2, CIF, PDB, GRO, or POSCAR.",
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
            8 => {
                self.close_props_submenu();
                self.toggle_energy_plot();
            }
            9 => self.toggle_props_submenu(),
            10 => {
                self.close_props_submenu();
                self.open_export_prompt();
            }
            11 => {
                self.close_props_submenu();
                self.save_coordinates();
            }
            12 => self.view.show_cell = !self.view.show_cell,
            13 => {
                self.close_props_submenu();
                self.view.show_info = !self.view.show_info;
            }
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

    pub(crate) fn ensure_props_availability(&mut self) -> (bool, bool, bool) {
        if let Some(cached) = self.view.props_avail {
            let has_vib = cached.0 || self.vib.vibrations.is_some();
            let has_uv = cached.1 || self.uvvis.spectrum.is_some();
            let has_surf = cached.2 || self.fields.has_any();
            self.view.props_avail = Some((has_vib, has_uv, has_surf));
            return (has_vib, has_uv, has_surf);
        }
        let has_vib = self.vib.vibrations.is_some()
            || self.mol.source_path.as_deref().and_then(Vibrations::from_file).is_some();
        let has_uv = self.uvvis.spectrum.is_some()
            || self.mol.source_path.as_deref().and_then(UvVisSpectrum::from_file).is_some();
        let has_surf = self.fields.has_any();
        self.view.props_avail = Some((has_vib, has_uv, has_surf));
        (has_vib, has_uv, has_surf)
    }

    pub(crate) fn props_menu_items(&self) -> [PropertyMenuItem; 3] {
        let (has_vib, has_uv, has_surf) = self.view.props_avail.unwrap_or((
            self.vib.vibrations.is_some(),
            self.uvvis.spectrum.is_some(),
            self.fields.has_any(),
        ));
        let has_vib = has_vib || self.vib.vibrations.is_some();
        let has_uv = has_uv || self.uvvis.spectrum.is_some();
        let has_surf = has_surf || self.fields.has_any();
        [
            PropertyMenuItem {
                label: "Vibrations",
                title: if has_vib { "Vibrations" } else { "Vibrations (unavailable)" },
                shortcut: if has_vib { "V" } else { "" },
                desc: if has_vib {
                    "Open vibrational normal modes and IR / Raman spectra."
                } else {
                    "No vibrational frequency data found in this file."
                },
                active: self.vib_win.want,
                enabled: has_vib,
            },
            PropertyMenuItem {
                label: "UV-Vis / ECD",
                title: if has_uv { "UV-Vis / ECD" } else { "UV-Vis / ECD (unavailable)" },
                shortcut: if has_uv { "O" } else { "" },
                desc: if has_uv {
                    "Open excited-state transitions and UV-Vis / ECD spectra."
                } else {
                    "No TD-DFT or optical absorption data found in this file."
                },
                active: self.uvvis.want,
                enabled: has_uv,
            },
            PropertyMenuItem {
                label: "Surfaces",
                title: if has_surf { "Surfaces & Orbitals" } else { "Surfaces (unavailable)" },
                shortcut: if has_surf { "F" } else { "" },
                desc: if has_surf {
                    "Orbitals, densities, and mapped potentials from cube / fchk / molden / VASP files."
                } else {
                    "Drop a .cube / .fchk / .molden / CHGCAR / LOCPOT file to plot surfaces."
                },
                active: self.surf_win.want,
                enabled: has_surf,
            },
        ]
    }

    pub(crate) fn toggle_props_submenu(&mut self) {
        if self.view.props_open {
            self.close_props_submenu();
        } else {
            self.ensure_props_availability();
            self.view.props_open = true;
            self.view.props_hover = None;
            self.view.props_focus = None;
            self.view.props_tooltip.clear();
            self.view.tooltip.clear();
        }
    }

    pub(crate) fn close_props_submenu(&mut self) {
        self.view.props_open = false;
        self.view.props_hover = None;
        self.view.props_focus = None;
        self.view.props_tooltip.clear();
    }

    pub(crate) fn trigger_props_item(&mut self, idx: usize) -> bool {
        let items = self.props_menu_items();
        if !items.get(idx).is_some_and(|it| it.enabled) {
            return false;
        }
        self.close_props_submenu();
        match idx {
            0 => self.toggle_vibrations(),
            1 => self.toggle_uvvis(),
            2 => self.toggle_surfaces(),
            _ => return false,
        }
        true
    }

    /// Computes right-hand flyout submenu geometry, automatically opening downward or flipping
    /// upward to stay inside the main window bounds.
    pub(crate) fn props_submenu_layout_at(&self, canvas_w: i32, canvas_h: i32, scale: f32) -> SubmenuLayout {
        let anchor = self.menu_item_rect_at(PROPS_MENU_ROW, scale);
        let main_panel = self.menu_panel_rect_at(scale);
        let n = self.props_menu_items().len() as i32;
        let gap = px(6, scale);
        let pad = px(8, scale);
        let item_w = px(124, scale);
        let item_h = px(24, scale);
        let item_gap = px(4, scale);
        let margin = px(4, scale);

        let sub_w = item_w + pad * 2;
        let sub_h = pad * 2 + n * item_h + (n - 1).max(0) * item_gap;

        let x = (main_panel.0 + main_panel.2 + gap).min((canvas_w - margin - sub_w).max(margin));
        let down_y = anchor.1 - pad;
        let up_y = anchor.1 + anchor.3 + pad - sub_h;
        let y = if down_y >= margin && down_y + sub_h <= canvas_h - margin {
            down_y
        } else if up_y >= margin && up_y + sub_h <= canvas_h - margin {
            up_y
        } else {
            down_y.clamp(margin, (canvas_h - margin - sub_h).max(margin))
        };

        let items = (0..n)
            .map(|i| (x + pad, y + pad + i * (item_h + item_gap), item_w, item_h))
            .collect();
        SubmenuLayout { panel_r: (x, y, sub_w, sub_h), items }
    }

    pub(crate) fn props_submenu_tooltip_layout_at(
        &self,
        row: usize,
        canvas_w: i32,
        canvas_h: i32,
        scale: f32,
    ) -> (Rect, Vec<String>) {
        let items = self.props_menu_items();
        let item = &items[row.min(items.len() - 1)];
        let sub = self.props_submenu_layout_at(canvas_w, canvas_h, scale);
        let anchor = sub.items[row.min(sub.items.len() - 1)];
        layout_tooltip(anchor, sub.panel_r.0 + sub.panel_r.2, &item.tooltip_spec(), canvas_w, canvas_h, scale)
    }

    pub(crate) fn props_hover_at(&self, pt: (f32, f32)) -> Option<usize> {
        if !self.view.show_menu
            || !self.view.props_open
            || self.dialogs.error_prompt.is_some()
            || self.dialogs.traj_prompt.is_some()
            || self.dialogs.export_prompt.is_some()
            || self.view.show_info
        {
            return None;
        }
        let (cw, ch) = self.view.last_size;
        if cw <= 0 || ch <= 0 {
            return None;
        }
        let sub = self.props_submenu_layout_at(cw, ch, self.scale());
        sub.items.iter().position(|&r| rect::contains(r, pt))
    }

    fn is_over_props_tooltip_or_bridge(&self, row: usize, pt: (f32, f32)) -> bool {
        let (cw, ch) = self.view.last_size;
        if cw <= 0 || ch <= 0 {
            return false;
        }
        let scale = self.scale();
        let (tip_r, _) = self.props_submenu_tooltip_layout_at(row, cw, ch, scale);
        if rect::contains(tip_r, pt) {
            return true;
        }
        let sub = self.props_submenu_layout_at(cw, ch, scale);
        let Some(&btn) = sub.items.get(row) else {
            return false;
        };
        let bridge_y0 = btn.1.min(tip_r.1);
        let bridge_y1 = (btn.1 + btn.3).max(tip_r.1 + tip_r.3);
        if tip_r.0 >= btn.0 + btn.2 {
            let bridge = (btn.0 + btn.2, bridge_y0, tip_r.0 - (btn.0 + btn.2), bridge_y1 - bridge_y0);
            rect::contains(bridge, pt)
        } else {
            let bridge_x0 = btn.0.min(tip_r.0);
            let bridge_x1 = (btn.0 + btn.2).max(tip_r.0 + tip_r.2);
            let bridge = (bridge_x0, bridge_y0, bridge_x1 - bridge_x0, bridge_y1 - bridge_y0);
            rect::contains(bridge, pt)
        }
    }

    /// Khung tiêu đề menu góc trên trái (`☰ CMDView`), nhấp để ẩn/hiện toàn bộ menu.
    pub(crate) fn menu_toggle_rect(&self) -> Rect {
        self.menu_toggle_rect_at(self.scale())
    }

    pub(crate) fn menu_toggle_rect_at(&self, scale: f32) -> Rect {
        (px(6, scale), px(6, scale), px(128, scale), px(28, scale))
    }

    /// Khung bảng menu bao ngoài (thu gọn chỉ gồm tiêu đề `☰ CMDView`, mở rộng gồm đủ 14 nút).
    pub(crate) fn menu_panel_rect(&self) -> Rect {
        self.menu_panel_rect_at(self.scale())
    }

    pub(crate) fn menu_panel_rect_at(&self, scale: f32) -> Rect {
        let hdr = self.menu_toggle_rect_at(scale);
        if !self.view.show_menu {
            return (hdr.0, hdr.1, px(102, scale), hdr.3);
        }
        let last = self.menu_item_rect_at(13, scale);
        let pad = px(8, scale);
        (hdr.0, hdr.1, hdr.2, (last.1 + last.3 + pad) - hdr.1)
    }

    /// Khung chữ nhật bo góc đồng nhất cho mỗi mục menu bên trái (khoảng cách 4 px, cao 24 px).
    pub(crate) fn menu_item_rect(&self, row: usize) -> Rect {
        self.menu_item_rect_at(row, self.scale())
    }

    pub(crate) fn menu_item_rect_at(&self, row: usize, scale: f32) -> Rect {
        let top = px(36, scale);
        (px(14, scale), top + px(row as i32 * 28, scale), px(112, scale), px(24, scale))
    }

    pub(crate) fn menu_tooltip_layout(&self, row: usize, canvas_w: i32, canvas_h: i32) -> (Rect, Vec<String>) {
        self.menu_tooltip_layout_at(row, canvas_w, canvas_h, self.scale())
    }

    pub(crate) fn menu_tooltip_layout_at(&self, row: usize, canvas_w: i32, canvas_h: i32, scale: f32) -> (Rect, Vec<String>) {
        let items = self.menu_items();
        let item = &items[row.min(items.len() - 1)];
        let anchor = self.menu_item_rect_at(row, scale);
        let panel = self.menu_panel_rect_at(scale);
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
        if self.view.props_open {
            self.view.props_open = false;
            changed = true;
        }
        if self.view.props_hover.take().is_some() {
            changed = true;
        }
        if self.view.props_focus.take().is_some() {
            changed = true;
        }
        if self.view.props_tooltip.clear() {
            changed = true;
        }
        changed
    }

    pub(crate) fn update_menu_hover(&mut self) -> bool {
        self.update_menu_hover_at(Instant::now())
    }

    pub(crate) fn update_menu_hover_at(&mut self, now: Instant) -> bool {
        let mut changed = false;

        // 1. Submenu hover & tooltip (when Properties flyout is open)
        if self.view.props_open {
            let direct_sub = self.props_hover_at(self.input.mouse);
            if direct_sub.is_some() && self.view.props_focus.take().is_some() {
                changed = true;
            }
            let effective_sub = direct_sub.or_else(|| {
                let row = self.view.props_tooltip.active_row()?;
                self.is_over_props_tooltip_or_bridge(row, self.input.mouse).then_some(row)
            });
            if effective_sub != self.view.props_hover {
                self.view.props_hover = effective_sub;
                changed = true;
            }
            let sub_target = self.view.props_hover.or(self.view.props_focus);
            if self.view.props_tooltip.set_target_at(sub_target, now, false) {
                changed = true;
            }
        }

        // 2. Main menu hover & tooltip (suppress parent Properties tooltip while submenu is open)
        let direct = self.menu_hover_at(self.input.mouse);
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
        let raw_target = self.view.menu_hover.or(self.view.menu_focus);
        let target = if self.view.props_open && raw_target == Some(PROPS_MENU_ROW) {
            None
        } else {
            raw_target
        };
        if self.view.tooltip.set_target_at(target, now, false) {
            changed = true;
        }
        changed
    }

    pub(crate) fn step_props_focus(&mut self, delta: isize) -> bool {
        if !self.view.props_open {
            return false;
        }
        let items = self.props_menu_items();
        let n = items.len();
        if !items.iter().any(|it| it.enabled) {
            return false;
        }
        let step = if delta >= 0 { 1isize } else { -1isize };
        let mut cur = match self.view.props_focus {
            None => if step > 0 { 0 } else { n - 1 },
            Some(c) => ((c as isize + step).rem_euclid(n as isize)) as usize,
        };
        for _ in 0..n {
            if items[cur].enabled {
                self.view.props_focus = Some(cur);
                self.view.props_hover = None;
                self.view.props_tooltip.set_target_at(Some(cur), Instant::now(), true);
                return true;
            }
            cur = ((cur as isize + step).rem_euclid(n as isize)) as usize;
        }
        false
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
        if self.view.props_open {
            return self.step_props_focus(delta);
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
        let now = Instant::now();
        let a = self.view.tooltip.tick_at(now);
        let b = self.view.props_tooltip.tick_at(now);
        a || b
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
        if self.view.props_open {
            if let Some(sub_idx) = self.props_hover_at(self.input.mouse) {
                self.view.props_focus = None;
                let _ = self.trigger_props_item(sub_idx);
                return true;
            }
            let (cw, ch) = self.view.last_size;
            if cw > 0 && ch > 0 {
                let sub = self.props_submenu_layout_at(cw, ch, self.scale());
                if rect::contains(sub.panel_r, self.input.mouse) {
                    return true;
                }
            }
            if let Some(row) = self.menu_hover_at(self.input.mouse) {
                self.view.menu_focus = None;
                self.trigger_menu(row);
                return true;
            }
            // Click outside closes the open Properties submenu without picking atoms behind it
            self.close_props_submenu();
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
