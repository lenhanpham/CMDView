//! Hộp thoại báo lỗi modal (ví dụ nạp DCD/XTC thiếu hoặc sai cấu trúc nền).

use crate::app::App;
use crate::render::Canvas;
use crate::ui::{px, widgets::wrap_text};

impl App {
    pub(crate) fn show_traj_error(&mut self, kind: &str, msg: &str) {
        self.message = msg.to_string();
        self.view.show_info = false;
        self.close_export_prompt();
        self.dialogs.traj_prompt = None;
        self.dialogs.save_warn_prompt = None;
        self.dialogs.error_prompt = Some(crate::app::ErrorPrompt {
            title: format!("Cannot Load {kind} Trajectory"),
            lines: wrap_text(msg, 52),
        });
        self.plot.win.set_title(&format!("CMDView — {kind} Trajectory | {msg}"));
    }

    pub(crate) fn show_open_error(&mut self, msg: &str) {
        self.message = msg.to_string();
        self.view.show_info = false;
        self.close_export_prompt();
        self.dialogs.traj_prompt = None;
        self.dialogs.save_warn_prompt = None;
        self.dialogs.error_prompt = Some(crate::app::ErrorPrompt {
            title: "Cannot Open File".to_string(),
            lines: wrap_text(msg, 52),
        });
    }

    pub(crate) fn error_box(
        &self,
        prompt: &crate::app::ErrorPrompt,
    ) -> (i32, i32, i32, i32, (i32, i32, i32, i32)) {
        let scale = self.scale();
        let max_tw = prompt
            .lines
            .iter()
            .map(|s| Canvas::measure_text(s, scale))
            .chain(std::iter::once(Canvas::measure_text(&prompt.title, scale)))
            .max()
            .unwrap_or(px(200, scale))
            .max(px(220, scale));
        let box_w = max_tw + px(28, scale);
        let box_h = px(84, scale) + prompt.lines.len() as i32 * px(15, scale);
        let bx = (self.view.last_size.0 - box_w) / 2;
        let by = (self.view.last_size.1 - box_h) / 2;
        let btn_w = px(88, scale);
        let btn_h = px(24, scale);
        let ok_r = (bx + (box_w - btn_w) / 2, by + box_h - btn_h - px(12, scale), btn_w, btn_h);
        (bx, by, box_w, box_h, ok_r)
    }
}
