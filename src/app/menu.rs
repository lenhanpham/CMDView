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

pub(crate) const MENU_COUNT: usize = 5;
pub(crate) const FILE_MENU_ROW: usize = 0;
pub(crate) const VIEW_MENU_ROW: usize = 1;
pub(crate) const ANALYSE_MENU_ROW: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum OpenSubmenu {
    File,
    View,
    Analyse,
}

impl OpenSubmenu {
    pub(crate) const fn menu_row(self) -> usize {
        match self {
            OpenSubmenu::File => FILE_MENU_ROW,
            OpenSubmenu::View => VIEW_MENU_ROW,
            OpenSubmenu::Analyse => ANALYSE_MENU_ROW,
        }
    }

    pub(crate) const fn from_menu_row(row: usize) -> Option<Self> {
        match row {
            FILE_MENU_ROW => Some(OpenSubmenu::File),
            VIEW_MENU_ROW => Some(OpenSubmenu::View),
            ANALYSE_MENU_ROW => Some(OpenSubmenu::Analyse),
            _ => None,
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

pub(crate) struct SubmenuItem {
    pub(crate) label: String,
    pub(crate) title: &'static str,
    pub(crate) shortcut: &'static str,
    pub(crate) desc: &'static str,
    pub(crate) active: bool,
    pub(crate) enabled: bool,
}

impl SubmenuItem {
    pub(crate) fn tooltip_spec(&self) -> TooltipSpec<'_> {
        TooltipSpec {
            title: self.title,
            shortcut: self.shortcut,
            desc: self.desc,
        }
    }
}

impl App {
    pub(crate) fn menu_items(&self) -> [MenuItem; MENU_COUNT] {
        [
            MenuItem {
                label: "File".into(),
                title: "File",
                shortcut: "Ctrl+O / S / Shift+S / R / E",
                desc: "Open files, save or save as coordinates, render publication PNG, or export SVG/EPS/GLB/PNG.",
                active: Some(
                    self.view.open_submenu == Some(OpenSubmenu::File)
                        || self.dialogs.export_prompt.is_some(),
                ),
            },
            MenuItem {
                label: "View".into(),
                title: "View & display",
                shortcut: "H / S / R / G",
                desc: "Hydrogens, labels, style, axes, bonds, unit cell, and Settings.",
                active: Some(self.view.open_submenu == Some(OpenSubmenu::View) || self.render_win.want),
            },
            MenuItem {
                label: "Trajectory".into(),
                title: "Trajectory plot",
                shortcut: "T",
                desc: "Open or close the energy/trajectory window.",
                active: Some(self.plot.want),
            },
            MenuItem {
                label: "Analyse".into(),
                title: "Analyse",
                shortcut: "P / V / O / F",
                desc: "Open molecular Properties, Vibrations, UV-Vis / ECD, and Orbitals / Surfaces.",
                active: Some(
                    self.view.open_submenu == Some(OpenSubmenu::Analyse)
                        || self.props_win.want
                        || self.vib_win.want
                        || self.uvvis.want
                        || self.surf_win.want,
                ),
            },
            MenuItem {
                label: "About".into(),
                title: "About CMDView",
                shortcut: "I",
                desc: "Show application info, active renderer, and loaded file summary.",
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
        self.bump_style_rev();
    }

    pub(crate) fn trigger_menu(&mut self, index: usize) {
        match index {
            FILE_MENU_ROW => self.toggle_submenu(OpenSubmenu::File),
            VIEW_MENU_ROW => self.toggle_submenu(OpenSubmenu::View),
            2 => {
                self.close_submenu();
                self.toggle_energy_plot();
            }
            ANALYSE_MENU_ROW => self.toggle_submenu(OpenSubmenu::Analyse),
            4 => {
                self.close_submenu();
                self.view.show_info = !self.view.show_info;
            }
            _ => {}
        }
        if self.view.show_info
            || self.dialogs.traj_prompt.is_some()
            || self.dialogs.error_prompt.is_some() || self.dialogs.save_warn_prompt.is_some()
        {
            self.clear_menu_tooltip();
        }
    }

    pub(crate) fn file_menu_items(&self) -> [SubmenuItem; 5] {
        let has_atoms = !self.mol.atoms.is_empty();
        let save_policy = self.save_target_policy();
        [
            SubmenuItem {
                label: "Open".into(),
                title: "Open file",
                shortcut: "Ctrl+O",
                desc: "Locate and open a structure, trajectory, or volumetric file.",
                active: false,
                enabled: true,
            },
            SubmenuItem {
                label: "Save".into(),
                title: if has_atoms {
                    "Save coordinates"
                } else {
                    "Save (unavailable)"
                },
                shortcut: if has_atoms { "Ctrl+S" } else { "" },
                desc: if !has_atoms {
                    "Open a structure file first to save coordinates."
                } else {
                    match save_policy {
                        crate::io::export::SaveTargetPolicy::InPlaceSingleSet => {
                            "Update coordinates in the current file while preserving all other text."
                        }
                        crate::io::export::SaveTargetPolicy::MultiSetWarnSaveAs => {
                            "Multi-frame/multi-set file; warns and saves coordinates via Save As."
                        }
                        crate::io::export::SaveTargetPolicy::DirectSaveAs => {
                            "Save current coordinates to a new supported file (Save As)."
                        }
                    }
                },
                active: self.dialogs.save_warn_prompt.is_some(),
                enabled: has_atoms,
            },
            SubmenuItem {
                label: "Save As".into(),
                title: if has_atoms {
                    "Save coordinates as"
                } else {
                    "Save As (unavailable)"
                },
                shortcut: if has_atoms { "Ctrl+Shift+S" } else { "" },
                desc: if has_atoms {
                    "Save geometry to a new XYZ, MOL, MOL2, CIF, PDB, GRO, POSCAR, or Gaussian input file."
                } else {
                    "Open a structure file first to save coordinates."
                },
                active: false,
                enabled: has_atoms,
            },
            SubmenuItem {
                label: "Render".into(),
                title: if has_atoms {
                    "Render publication image"
                } else {
                    "Render (unavailable)"
                },
                shortcut: if has_atoms { "Ctrl+R" } else { "" },
                desc: if has_atoms {
                    "Render a high-resolution PNG using Fast, HQ, or Path Traced engine."
                } else {
                    "Open a structure file first to render."
                },
                active: self.dialogs.export_prompt.is_some(),
                enabled: has_atoms,
            },
            SubmenuItem {
                label: "Export".into(),
                title: if has_atoms {
                    "Export visualization"
                } else {
                    "Export (unavailable)"
                },
                shortcut: if has_atoms { "Ctrl+E" } else { "" },
                desc: if has_atoms {
                    "Export the live view directly to PNG, SVG, EPS, or 3D glTF (.glb)."
                } else {
                    "Open a structure file first to export."
                },
                active: false,
                enabled: has_atoms,
            },
        ]
    }

    pub(crate) fn ensure_analyse_availability(&mut self) -> (bool, bool, bool, bool) {
        if let Some(cached) = self.view.analyse_avail {
            let has_props = cached.0 || self.props_win.data.is_some() || self.fields.wavefunction.is_some();
            let has_vib = cached.1 || self.vib.vibrations.is_some();
            let has_uv = cached.2 || self.uvvis.spectrum.is_some();
            let has_surf = cached.3 || self.fields.has_any();
            self.view.analyse_avail = Some((has_props, has_vib, has_uv, has_surf));
            return (has_props, has_vib, has_uv, has_surf);
        }
        let analysis_src = self
            .mol
            .analysis_path
            .as_deref()
            .or(self.mol.source_path.as_deref());
        let attached_wf = self.props_win.attached_wf_path.as_deref();
        let has_props = self.props_win.data.is_some()
            || crate::io::properties::has_metadata_fast(
                analysis_src.or(attached_wf),
                self.fields.wavefunction.is_some(),
            );
        let has_vib = self.vib.vibrations.is_some()
            || analysis_src.and_then(Vibrations::from_file).is_some()
            || attached_wf
                .filter(|ap| Some(*ap) != analysis_src)
                .and_then(Vibrations::from_file)
                .is_some();
        let has_uv = self.uvvis.spectrum.is_some()
            || analysis_src.and_then(UvVisSpectrum::from_file).is_some();
        let has_surf = self.fields.has_any();
        self.view.analyse_avail = Some((has_props, has_vib, has_uv, has_surf));
        (has_props, has_vib, has_uv, has_surf)
    }

    pub(crate) fn view_menu_items(&self) -> [SubmenuItem; 10] {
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
            SubmenuItem {
                label: "Show H".into(),
                title: "Show/hide hydrogens",
                shortcut: "H",
                desc: "Toggle visibility of hydrogen atoms.",
                active: self.view.show_h,
                enabled: true,
            },
            SubmenuItem {
                label: "Element".into(),
                title: "Element labels",
                shortcut: "L",
                desc: "Show or hide element symbols on atoms.",
                active: self.view.symbols,
                enabled: true,
            },
            SubmenuItem {
                label: "Number".into(),
                title: "Atom indices",
                shortcut: "N",
                desc: "Show or hide 1-based atom numbers.",
                active: self.view.numbers,
                enabled: true,
            },
            SubmenuItem {
                label: style.into(),
                title: "Display style",
                shortcut: "S",
                desc: "Cycle Ball & Stick, Sphere, and Stick views.",
                active: false,
                enabled: true,
            },
            SubmenuItem {
                label: "Axes".into(),
                title: "Coordinate axes",
                shortcut: "A",
                desc: "Show or hide the 3D X/Y/Z axes triad.",
                active: self.view.axes,
                enabled: true,
            },
            SubmenuItem {
                label: "Reset".into(),
                title: "Reset view",
                shortcut: "R",
                desc: "Restore default camera rotation and zoom.",
                active: false,
                enabled: true,
            },
            SubmenuItem {
                label: method.into(),
                title: "Bond perception",
                shortcut: "B",
                desc: "Cycle Valence, Length, Single, and file bonds.",
                active: false,
                enabled: true,
            },
            SubmenuItem {
                label: "Kekule".into(),
                title: "Kekule bonds",
                shortcut: "K",
                desc: "Toggle alternating double vs aromatic rings.",
                active: self.view.kekule,
                enabled: true,
            },
            SubmenuItem {
                label: "Unit Cell".into(),
                title: "Unit cell box",
                shortcut: "U",
                desc: "Show or hide the periodic crystal cell edges.",
                active: self.view.show_cell && self.mol.cell.is_some(),
                enabled: true,
            },
            SubmenuItem {
                label: "Settings".into(),
                title: "Render & camera settings",
                shortcut: "G",
                desc: "Open Settings for GPU/CPU, materials, lighting, effects, and camera.",
                active: self.render_win.want,
                enabled: true,
            },
        ]
    }

    pub(crate) fn analyse_menu_items(&self) -> [SubmenuItem; 4] {
        let (has_props, has_vib, has_uv, has_surf) = self.view.analyse_avail.unwrap_or((
            self.props_win.data.is_some() || self.fields.wavefunction.is_some(),
            self.vib.vibrations.is_some(),
            self.uvvis.spectrum.is_some(),
            self.fields.has_any(),
        ));
        let has_props = has_props || self.props_win.data.is_some() || self.fields.wavefunction.is_some();
        let has_vib = has_vib || self.vib.vibrations.is_some();
        let has_uv = has_uv || self.uvvis.spectrum.is_some();
        let has_surf = has_surf || self.fields.has_any();
        [
            SubmenuItem {
                label: "Properties".into(),
                title: if has_props { "Molecular Properties" } else { "Properties (unavailable)" },
                shortcut: if has_props { "P" } else { "" },
                desc: if has_props {
                    "View extracted calculation metadata, energies, thermochemistry, dipole, charges, and forces."
                } else {
                    "No calculation metadata found in this file."
                },
                active: self.props_win.want,
                enabled: has_props,
            },
            SubmenuItem {
                label: "Vibrations".into(),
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
            SubmenuItem {
                label: "UV-Vis / ECD".into(),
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
            SubmenuItem {
                label: "Surfaces".into(),
                title: if has_surf { "Surfaces & Orbitals" } else { "Surfaces (unavailable)" },
                shortcut: if has_surf { "F" } else { "" },
                desc: if has_surf {
                    "Orbitals, densities, and mapped potentials from cube / fchk / gbw / molden / VASP files."
                } else {
                    "Drop a .cube / .fchk / .gbw / .molden / CHGCAR / LOCPOT file to plot surfaces."
                },
                active: self.surf_win.want,
                enabled: has_surf,
            },
        ]
    }

    pub(crate) fn submenu_items(&self, kind: OpenSubmenu) -> Vec<SubmenuItem> {
        match kind {
            OpenSubmenu::File => self.file_menu_items().into(),
            OpenSubmenu::View => self.view_menu_items().into(),
            OpenSubmenu::Analyse => self.analyse_menu_items().into(),
        }
    }

    pub(crate) fn toggle_submenu(&mut self, kind: OpenSubmenu) {
        if self.view.open_submenu == Some(kind) {
            self.close_submenu();
        } else {
            if kind == OpenSubmenu::Analyse {
                self.ensure_analyse_availability();
            }
            self.view.open_submenu = Some(kind);
            self.view.sub_hover = None;
            self.view.sub_focus = None;
            self.view.sub_tooltip.clear();
            self.view.tooltip.clear();
        }
    }

    pub(crate) fn close_submenu(&mut self) {
        self.view.open_submenu = None;
        self.view.sub_hover = None;
        self.view.sub_focus = None;
        self.view.sub_tooltip.clear();
    }

    pub(crate) fn trigger_submenu_item(&mut self, idx: usize) -> bool {
        let Some(kind) = self.view.open_submenu else {
            return false;
        };
        let items = self.submenu_items(kind);
        if !items.get(idx).is_some_and(|it| it.enabled) {
            return false;
        }
        self.close_submenu();
        match kind {
            OpenSubmenu::File => match idx {
                0 => self.open_file_dialog(),
                1 => self.save_coordinates(),
                2 => self.save_coordinates_as(),
                3 => self.open_export_prompt(),
                4 => self.export_visualization(),
                _ => return false,
            },
            OpenSubmenu::View => match idx {
                0 => self.view.show_h = !self.view.show_h,
                1 => self.view.symbols = !self.view.symbols,
                2 => self.view.numbers = !self.view.numbers,
                3 => self.cycle_style(),
                4 => self.view.axes = !self.view.axes,
                5 => self.reset(),
                6 => self.cycle_method(),
                7 => self.view.kekule = !self.view.kekule,
                8 => self.view.show_cell = !self.view.show_cell,
                9 => self.toggle_render_window(),
                _ => return false,
            },
            OpenSubmenu::Analyse => match idx {
                0 => self.toggle_properties_window(),
                1 => self.toggle_vibrations(),
                2 => self.toggle_uvvis(),
                3 => self.toggle_surfaces(),
                _ => return false,
            },
        }
        true
    }

    /// Computes right-hand flyout submenu geometry, automatically opening downward or flipping
    /// upward to stay inside the main window bounds.
    pub(crate) fn submenu_layout_at(
        &self,
        kind: OpenSubmenu,
        canvas_w: i32,
        canvas_h: i32,
        scale: f32,
    ) -> SubmenuLayout {
        let anchor = self.menu_item_rect_at(kind.menu_row(), scale);
        let main_panel = self.menu_panel_rect_at(scale);
        let n = self.submenu_items(kind).len() as i32;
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

    pub(crate) fn submenu_tooltip_layout_at(
        &self,
        kind: OpenSubmenu,
        row: usize,
        canvas_w: i32,
        canvas_h: i32,
        scale: f32,
    ) -> (Rect, Vec<String>) {
        let items = self.submenu_items(kind);
        let item = &items[row.min(items.len() - 1)];
        let sub = self.submenu_layout_at(kind, canvas_w, canvas_h, scale);
        let anchor = sub.items[row.min(sub.items.len() - 1)];
        layout_tooltip(anchor, sub.panel_r.0 + sub.panel_r.2, &item.tooltip_spec(), canvas_w, canvas_h, scale)
    }

    pub(crate) fn submenu_hover_at(&self, pt: (f32, f32)) -> Option<usize> {
        let kind = self.view.open_submenu?;
        if !self.view.show_menu
            || self.dialogs.error_prompt.is_some() || self.dialogs.save_warn_prompt.is_some()
            || self.dialogs.traj_prompt.is_some()
            || self.view.show_info
        {
            return None;
        }
        let (cw, ch) = self.view.last_size;
        if cw <= 0 || ch <= 0 {
            return None;
        }
        let sub = self.submenu_layout_at(kind, cw, ch, self.scale());
        sub.items.iter().position(|&r| rect::contains(r, pt))
    }

    fn is_over_submenu_tooltip_or_bridge(&self, kind: OpenSubmenu, row: usize, pt: (f32, f32)) -> bool {
        let (cw, ch) = self.view.last_size;
        if cw <= 0 || ch <= 0 {
            return false;
        }
        let scale = self.scale();
        let (tip_r, _) = self.submenu_tooltip_layout_at(kind, row, cw, ch, scale);
        if rect::contains(tip_r, pt) {
            return true;
        }
        let sub = self.submenu_layout_at(kind, cw, ch, scale);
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

    /// Khung bảng menu bao ngoài (thu gọn chỉ gồm tiêu đề `☰ CMDView`, mở rộng gồm đủ các nút chính).
    pub(crate) fn menu_panel_rect(&self) -> Rect {
        self.menu_panel_rect_at(self.scale())
    }

    pub(crate) fn menu_panel_rect_at(&self, scale: f32) -> Rect {
        let hdr = self.menu_toggle_rect_at(scale);
        if !self.view.show_menu {
            return (hdr.0, hdr.1, px(102, scale), hdr.3);
        }
        let last = self.menu_item_rect_at(MENU_COUNT - 1, scale);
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
            || self.dialogs.error_prompt.is_some() || self.dialogs.save_warn_prompt.is_some()
            || self.dialogs.traj_prompt.is_some()
            || self.view.show_info
        {
            return None;
        }
        (0..MENU_COUNT).find(|&row| rect::contains(self.menu_item_rect(row), pt))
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
        if self.view.open_submenu.take().is_some() {
            changed = true;
        }
        if self.view.sub_hover.take().is_some() {
            changed = true;
        }
        if self.view.sub_focus.take().is_some() {
            changed = true;
        }
        if self.view.sub_tooltip.clear() {
            changed = true;
        }
        changed
    }

    pub(crate) fn update_menu_hover(&mut self) -> bool {
        self.update_menu_hover_at(Instant::now())
    }

    pub(crate) fn update_menu_hover_at(&mut self, now: Instant) -> bool {
        let mut changed = false;

        // 1. Submenu hover & tooltip (when View or Properties flyout is open)
        if let Some(kind) = self.view.open_submenu {
            let direct_sub = self.submenu_hover_at(self.input.mouse);
            if direct_sub.is_some() && self.view.sub_focus.take().is_some() {
                changed = true;
            }
            let effective_sub = direct_sub.or_else(|| {
                let row = self.view.sub_tooltip.active_row()?;
                self.is_over_submenu_tooltip_or_bridge(kind, row, self.input.mouse).then_some(row)
            });
            if effective_sub != self.view.sub_hover {
                self.view.sub_hover = effective_sub;
                changed = true;
            }
            let sub_target = self.view.sub_hover.or(self.view.sub_focus);
            if self.view.sub_tooltip.set_target_at(sub_target, now, false) {
                changed = true;
            }
        }

        // 2. Main menu hover & tooltip (suppress parent submenu button tooltip while its flyout is open)
        let direct = self.menu_hover_at(self.input.mouse);
        if direct.is_some() && self.view.menu_focus.take().is_some() {
            changed = true;
        }
        let effective_hover = direct.or_else(|| {
            if !self.view.show_menu
                || self.dialogs.error_prompt.is_some() || self.dialogs.save_warn_prompt.is_some()
                || self.dialogs.traj_prompt.is_some()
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
        let open_row = self.view.open_submenu.map(OpenSubmenu::menu_row);
        let target = if raw_target.is_some() && raw_target == open_row {
            None
        } else {
            raw_target
        };
        if self.view.tooltip.set_target_at(target, now, false) {
            changed = true;
        }
        changed
    }

    pub(crate) fn step_submenu_focus(&mut self, delta: isize) -> bool {
        let Some(kind) = self.view.open_submenu else {
            return false;
        };
        let items = self.submenu_items(kind);
        let n = items.len();
        if !items.iter().any(|it| it.enabled) {
            return false;
        }
        let step = if delta >= 0 { 1isize } else { -1isize };
        let mut cur = match self.view.sub_focus {
            None => if step > 0 { 0 } else { n - 1 },
            Some(c) => ((c as isize + step).rem_euclid(n as isize)) as usize,
        };
        for _ in 0..n {
            if items[cur].enabled {
                self.view.sub_focus = Some(cur);
                self.view.sub_hover = None;
                self.view.sub_tooltip.set_target_at(Some(cur), Instant::now(), true);
                return true;
            }
            cur = ((cur as isize + step).rem_euclid(n as isize)) as usize;
        }
        false
    }

    /// Điều hướng menu bằng phím Tab / Shift+Tab và hiện tooltip ngay cho mục đang chọn.
    pub(crate) fn step_menu_focus(&mut self, delta: isize) -> bool {
        if !self.view.show_menu
            || self.dialogs.error_prompt.is_some() || self.dialogs.save_warn_prompt.is_some()
            || self.dialogs.traj_prompt.is_some()
            || self.view.show_info
        {
            return false;
        }
        if self.view.open_submenu.is_some() {
            return self.step_submenu_focus(delta);
        }
        let n = MENU_COUNT as isize;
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
        let b = self.view.sub_tooltip.tick_at(now);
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
        if let Some(kind) = self.view.open_submenu {
            if let Some(sub_idx) = self.submenu_hover_at(self.input.mouse) {
                self.view.sub_focus = None;
                let _ = self.trigger_submenu_item(sub_idx);
                return true;
            }
            let (cw, ch) = self.view.last_size;
            if cw > 0 && ch > 0 {
                let sub = self.submenu_layout_at(kind, cw, ch, self.scale());
                if rect::contains(sub.panel_r, self.input.mouse) {
                    return true;
                }
            }
            if let Some(row) = self.menu_hover_at(self.input.mouse) {
                self.view.menu_focus = None;
                self.trigger_menu(row);
                return true;
            }
            // Click outside closes the open submenu without picking atoms behind it
            self.close_submenu();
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
