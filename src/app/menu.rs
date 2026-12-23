//! Thanh menu góc trên trái và chuyển đổi kiểu hiển thị.

use super::{App, Style};
use crate::chem::bonds::Method;

impl App {
    pub(crate) fn menu_items(&self) -> [(String, Option<bool>); 14] {
        let method = match self.mol.method {
            Method::Valence => "Valence",
            Method::Length => "Length",
            Method::Single => "Single",
            Method::File => "from file",
        };
        let style = match self.view.style {
            Style::BallAndStick => "S: Ball Stick",
            Style::Sphere => "S: Sphere",
            Style::Stick => "S: Stick",
        };
        [
            ("H: Show H".to_string(), Some(self.view.show_h)),
            ("L: Name".to_string(), Some(self.view.symbols)),
            ("N: Number".to_string(), Some(self.view.numbers)),
            (style.to_string(), None),
            ("A: Axes".to_string(), Some(self.view.axes)),
            ("R: Reset".to_string(), None),
            (format!("B: {method}"), None),
            ("K: Kekule".to_string(), Some(self.view.kekule)),
            ("T: Trajectory".to_string(), Some(self.plot.want)),
            ("V: Vibrations".to_string(), Some(self.vib_win.want)),
            ("P: Export PNG".to_string(), None),
            ("E: Save Coords".to_string(), None),
            ("U: Unit Cell".to_string(), Some(self.view.show_cell && self.mol.cell.is_some())),
            ("I: Info".to_string(), Some(self.view.show_info)),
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
    }


    pub(crate) fn menu_toggle_rect(&self) -> (i32, i32, i32, i32) {
        let scale = self.scale();
        (8, 6 * scale, 20 * scale, 16 * scale)
    }

    pub(crate) fn menu_top(&self) -> i32 {
        26 * self.scale()
    }

    pub(crate) fn click_menu(&mut self) -> bool {
        let scale = self.scale();
        let (mx, my) = self.input.mouse;
        let (tx, ty, tw, th) = self.menu_toggle_rect();
        if mx >= (tx - 2 * scale) as f32
            && mx <= (tx + tw + 2 * scale) as f32
            && my >= (ty - 2 * scale) as f32
            && my <= (ty + th + 2 * scale) as f32
        {
            self.view.show_menu = !self.view.show_menu;
            return true;
        }
        if !self.view.show_menu { return false; }
        let top = self.menu_top();
        let items = self.menu_items();
        for (row, (label, _)) in items.iter().enumerate() {
            let y0 = (top + row as i32 * 12 * scale - 2 * scale) as f32;
            let y1 = y0 + (12 * scale) as f32;
            let x0 = 4.0;
            let x1 = (12 + label.chars().count() as i32 * 8 * scale) as f32;
            if mx >= x0 && mx <= x1 && my >= y0 && my < y1 {
                self.trigger_menu(row);
                return true;
            }
        }
        false
    }

}
