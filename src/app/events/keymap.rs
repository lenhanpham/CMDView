//! Bảng phím tắt cho cửa sổ chính.

use crate::app::App;
use std::time::{Duration, Instant};
use winit::keyboard::{Key, NamedKey};

impl App {
    /// Trả về `true` nếu phím đã được xử lý và cần đồng bộ/vẽ lại cửa sổ.
    pub(in crate::app) fn handle_main_key(&mut self, key: &Key) -> bool {
        match key.as_ref() {
            Key::Character("h" | "H") => self.view.show_h = !self.view.show_h,
            Key::Character("m" | "M") => {
                self.view.show_menu = !self.view.show_menu;
                if !self.view.show_menu {
                    self.clear_menu_tooltip();
                }
            }
            Key::Character("l" | "L") => self.view.symbols = !self.view.symbols,
            Key::Character("n" | "N") => self.view.numbers = !self.view.numbers,
            Key::Character("\u{0013}") if self.input.mods.shift_key() => self.save_coordinates_as(),
            Key::Character("\u{0013}") => self.save_coordinates(),
            Key::Character("s" | "S")
                if self.input.mods.control_key() && self.input.mods.shift_key() =>
            {
                self.save_coordinates_as()
            }
            Key::Character("s" | "S") if self.input.mods.control_key() => self.save_coordinates(),
            Key::Character("s" | "S") => self.cycle_style(),
            Key::Character("\u{0005}") => self.export_visualization(),
            Key::Character("e" | "E") if self.input.mods.control_key() => self.export_visualization(),
            Key::Character("t" | "T") => self.toggle_energy_plot(),
            Key::Character("p" | "P") if !self.input.mods.control_key() => {
                self.toggle_properties_window()
            }
            Key::Character("v" | "V") => self.toggle_vibrations(),
            Key::Character("\u{000f}") => self.open_file_dialog(),
            Key::Character("o" | "O") if self.input.mods.control_key() => self.open_file_dialog(),
            Key::Character("o" | "O") => self.toggle_uvvis(),
            Key::Character("f" | "F") => self.toggle_surfaces(),
            Key::Character("\u{0012}") => self.open_export_prompt(),
            Key::Character("r" | "R") if self.input.mods.control_key() => self.open_export_prompt(),
            Key::Character("r" | "R") => self.reset(),
            Key::Character("a" | "A") => self.view.axes = !self.view.axes,
            Key::Character("u" | "U") => self.view.show_cell = !self.view.show_cell,
            Key::Character("k" | "K") => self.view.kekule = !self.view.kekule,
            Key::Character(",")
                if self.input.mods.control_key() && !self.input.mods.alt_key() =>
            {
                self.toggle_settings_window()
            }
            Key::Character("g" | "G") => self.open_appearance_settings(),
            Key::Character("q" | "Q") => self.cycle_quality_preset(),
            Key::Character("c" | "C") => self.toggle_projection(),
            Key::Character("x" | "X") => {
                use crate::render::camera::CameraDirection;
                let dir = if self.input.mods.shift_key() {
                    CameraDirection::NegX
                } else {
                    CameraDirection::PosX
                };
                self.view_along_direction(dir);
            }
            Key::Character("y" | "Y") => {
                use crate::render::camera::CameraDirection;
                let dir = if self.input.mods.shift_key() {
                    CameraDirection::NegY
                } else {
                    CameraDirection::PosY
                };
                self.view_along_direction(dir);
            }
            Key::Character("z" | "Z") => {
                use crate::render::camera::CameraDirection;
                let dir = if self.input.mods.shift_key() {
                    CameraDirection::NegZ
                } else {
                    CameraDirection::PosZ
                };
                self.view_along_direction(dir);
            }
            Key::Character("\u{0002}") => self.add_bond(),
            Key::Character("b" | "B") if self.input.mods.control_key() => self.add_bond(),
            Key::Character("b" | "B") => self.cycle_method(),
            Key::Character("i" | "I") => self.view.show_info = !self.view.show_info,
            Key::Character("[") if self.traj.trajectory.is_some() => self.change_stride(-1),
            Key::Character("]") if self.traj.trajectory.is_some() => self.change_stride(1),
            Key::Named(NamedKey::ArrowUp) if self.view.open_flyout.is_some() => {
                return self.step_flyout_focus(-1);
            }
            Key::Named(NamedKey::ArrowDown) if self.view.open_flyout.is_some() => {
                return self.step_flyout_focus(1);
            }
            Key::Named(NamedKey::ArrowUp) if self.view.open_submenu.is_some() => {
                return self.step_submenu_focus(-1);
            }
            Key::Named(NamedKey::ArrowDown) if self.view.open_submenu.is_some() => {
                return self.step_submenu_focus(1);
            }
            Key::Named(NamedKey::ArrowLeft) if self.view.open_flyout.is_some() => {
                let parent_row = self
                    .view
                    .open_flyout
                    .map(super::super::menu::OpenFlyout::view_row);
                self.close_flyout();
                self.view.sub_focus = parent_row;
                self.view
                    .sub_tooltip
                    .set_target_at(parent_row, Instant::now(), true);
            }
            Key::Named(NamedKey::ArrowLeft) if self.view.open_submenu.is_some() => {
                let parent_row = self
                    .view
                    .open_submenu
                    .map(super::super::menu::OpenSubmenu::menu_row);
                self.close_submenu();
                self.view.menu_focus = parent_row;
            }
            Key::Named(NamedKey::ArrowRight)
                if self.view.open_submenu == Some(super::super::menu::OpenSubmenu::View)
                    && ((self.view.open_flyout.is_some() && self.view.fly_focus.is_none())
                        || self
                            .view
                            .sub_focus
                            .or(self.view.sub_hover)
                            .and_then(super::super::menu::OpenFlyout::from_view_row)
                            .is_some()) =>
            {
                if let Some(fkind) = self
                    .view
                    .sub_focus
                    .or(self.view.sub_hover)
                    .and_then(super::super::menu::OpenFlyout::from_view_row)
                    .or(self.view.open_flyout)
                {
                    self.open_flyout_panel(fkind);
                    if self.view.fly_focus.is_none() {
                        let _ = self.step_flyout_focus(1);
                    }
                }
            }
            Key::Named(NamedKey::ArrowRight)
                if self.view.open_submenu.is_none()
                    && self
                        .view
                        .menu_focus
                        .and_then(super::super::menu::OpenSubmenu::from_menu_row)
                        .is_some() =>
            {
                if let Some(kind) = self
                    .view
                    .menu_focus
                    .and_then(super::super::menu::OpenSubmenu::from_menu_row)
                {
                    self.toggle_submenu(kind);
                    let _ = self.step_submenu_focus(1);
                }
            }
            Key::Named(NamedKey::ArrowRight) if self.view.open_submenu.is_some() => {}
            Key::Named(NamedKey::ArrowLeft) if self.traj.trajectory.is_some() => {
                self.traj.playing = false;
                self.step_by(-1);
            }
            Key::Named(NamedKey::ArrowRight) if self.traj.trajectory.is_some() => {
                self.traj.playing = false;
                self.step_by(1);
            }
            Key::Named(NamedKey::Home) if self.traj.trajectory.is_some() => {
                self.traj.playing = false;
                self.select_step(0);
            }
            Key::Named(NamedKey::End) if self.traj.trajectory.is_some() => {
                if let Some(t) = &self.traj.trajectory {
                    let last = t.len().saturating_sub(1);
                    self.traj.playing = false;
                    self.select_step(last);
                }
            }
            Key::Named(NamedKey::Space) if self.vib.mode.is_some() => self.toggle_vib_play(),
            Key::Named(NamedKey::Space) if self.traj.trajectory.is_some() => {
                self.traj.playing = !self.traj.playing;
                self.traj.next_frame = self.traj.playing.then(|| Instant::now() + Duration::from_millis(65));
            }
            Key::Named(NamedKey::Tab) => {
                let delta = if self.input.mods.shift_key() { -1 } else { 1 };
                return self.step_menu_focus(delta);
            }
            Key::Named(NamedKey::Enter) => {
                if self.view.open_flyout.is_some() {
                    if let Some(fly_idx) = self.view.fly_focus {
                        let _ = self.trigger_flyout_item(fly_idx);
                    } else {
                        self.close_flyout();
                    }
                } else if self.view.open_submenu.is_some() {
                    if let Some(sub_idx) = self.view.sub_focus {
                        let _ = self.trigger_submenu_item(sub_idx);
                        if self.view.open_flyout.is_some() {
                            let _ = self.step_flyout_focus(1);
                        }
                    } else {
                        self.close_submenu();
                    }
                } else if let Some(row) = self.view.menu_focus {
                    self.trigger_menu(row);
                    if self.view.open_submenu.is_some() {
                        let _ = self.step_submenu_focus(1);
                    }
                } else {
                    return false;
                }
            }
            Key::Named(NamedKey::Escape) => {
                if self.cancel_pub_export() {
                    return true;
                }
                self.view.show_info = false;
                self.input.pick.clear();
                self.clear_menu_tooltip();
            }
            _ => return false,
        }
        true
    }
}
