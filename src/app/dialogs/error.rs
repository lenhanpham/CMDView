//! Hộp thoại báo lỗi modal (ví dụ nạp DCD thiếu/sai cấu trúc nền).

use crate::app::App;
use crate::ui::widgets::wrap_text;

impl App {
    pub(crate) fn show_dcd_error(&mut self, msg: &str) {
        self.message = msg.to_string();
        self.view.show_info = false;
        self.dialogs.export_prompt = None;
        self.dialogs.traj_prompt = None;
        self.dialogs.error_prompt = Some(wrap_text(msg, 52));
        self.plot.win.set_title(&format!("CMDView — DCD Trajectory | {msg}"));
    }

    pub(crate) fn error_box(&self, lines: &[String]) -> (i32, i32, i32, i32, (i32, i32, i32, i32)) {
        let scale = self.scale();
        let max_chars = lines.iter().map(|s| s.chars().count()).max().unwrap_or(26).max(26) as i32;
        let box_w = max_chars * 8 * scale + 28 * scale;
        let box_h = 84 * scale + lines.len() as i32 * 14 * scale;
        let bx = (self.view.last_size.0 - box_w) / 2;
        let by = (self.view.last_size.1 - box_h) / 2;
        let btn_w = 88 * scale;
        let btn_h = 24 * scale;
        let ok_r = (bx + (box_w - btn_w) / 2, by + box_h - btn_h - 12 * scale, btn_w, btn_h);
        (bx, by, box_w, box_h, ok_r)
    }
}
