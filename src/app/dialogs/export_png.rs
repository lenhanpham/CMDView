//! Hộp thoại chọn độ phân giải DPI để xuất ảnh PNG.

use crate::app::App;
use crate::ui::{rect, ExportBoxLayout, TextInput};
use winit::keyboard::{Key, NamedKey};

impl App {
    pub(crate) fn export_dims(&self, dpi: u32) -> (i32, i32, f32) {
        let (base_w, base_h) = (self.view.last_size.0.max(300), self.view.last_size.1.max(200));
        let dpi = dpi.clamp(36, 2400);
        let mut ratio = dpi as f32 / 96.0;
        let long = base_w.max(base_h) as f32;
        if long * ratio > 10_000.0 {
            ratio = 10_000.0 / long;
        }
        let out_w = (base_w as f32 * ratio).round().max(100.0) as i32;
        let out_h = (base_h as f32 * ratio).round().max(100.0) as i32;
        (out_w, out_h, ratio)
    }

    pub(crate) fn parsed_prompt_dpi(&self) -> u32 {
        self.dialogs.export_prompt
            .as_ref()
            .and_then(|inp| inp.text.trim().parse::<u32>().ok())
            .filter(|&d| d > 0)
            .unwrap_or(300)
            .clamp(36, 2400)
    }

    pub(crate) fn export_box(&self) -> ExportBoxLayout {
        let scale = self.scale();
        let box_w = 340 * scale;
        let box_h = 114 * scale;
        let bx = (self.view.last_size.0 - box_w) / 2;
        let by = (self.view.last_size.1 - box_h) / 2;
        let btn_w = 88 * scale;
        let btn_h = 24 * scale;
        let btn_y = by + box_h - btn_h - 12 * scale;
        let field_r = (bx + 158 * scale, by + 29 * scale, 96 * scale, 18 * scale);
        let ok_r = (bx + box_w - btn_w * 2 - 22 * scale, btn_y, btn_w, btn_h);
        let cancel_r = (bx + box_w - btn_w - 12 * scale, btn_y, btn_w, btn_h);
        ExportBoxLayout { box_r: (bx, by, box_w, box_h), field_r, ok_r, cancel_r }
    }

    pub(crate) fn open_export_prompt(&mut self) {
        if self.mol.atoms.is_empty() {
            self.message = "No structure loaded to export".into();
            return;
        }
        self.view.show_info = false;
        self.dialogs.traj_prompt = None;
        self.dialogs.export_prompt = Some(TextInput::new_selected(self.dialogs.export_dpi.to_string(), false, 4));
    }

    pub(crate) fn confirm_export_prompt(&mut self) {
        let dpi = self.parsed_prompt_dpi();
        self.dialogs.export_dpi = dpi;
        self.dialogs.export_prompt = None;
        self.export_image(dpi);
    }

    pub(crate) fn handle_export_prompt_key(&mut self, key: &Key) -> bool {
        let Some(input) = self.dialogs.export_prompt.as_mut() else { return false };
        match key.as_ref() {
            Key::Named(NamedKey::Enter) => self.confirm_export_prompt(),
            Key::Named(NamedKey::Escape) => {
                self.dialogs.export_prompt = None;
            }
            _ => {
                input.handle_key(key, self.input.mods);
            }
        }
        true
    }

    pub(crate) fn export_mouse_down(&mut self) -> bool {
        if self.dialogs.export_prompt.is_none() { return false; }
        let scale = self.scale();
        let lay = self.export_box();
        if rect::contains(lay.field_r, self.input.mouse) {
            if let Some(inp) = self.dialogs.export_prompt.as_mut() {
                inp.mouse_down(self.input.mouse.0, lay.field_r.0, scale, false);
            }
            return true;
        }
        false
    }

    pub(crate) fn export_mouse_move(&mut self) -> bool {
        let scale = self.scale();
        let lay = self.export_box();
        if let Some(inp) = self.dialogs.export_prompt.as_mut() {
            if inp.dragging {
                return inp.mouse_move(self.input.mouse.0, lay.field_r.0, scale);
            }
        }
        false
    }

    pub(crate) fn export_mouse_up(&mut self) -> bool {
        if let Some(inp) = self.dialogs.export_prompt.as_mut() {
            if inp.dragging {
                inp.mouse_up();
                return true;
            }
        }
        false
    }

}
