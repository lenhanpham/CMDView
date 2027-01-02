//! Hộp thoại báo lỗi modal (ví dụ nạp DCD/XTC thiếu hoặc sai cấu trúc nền).

use crate::app::App;
use crate::render::Canvas;
use crate::ui::{px, widgets::wrap_text};

impl App {
    pub(crate) fn note_native_dialog_closed(&mut self) {
        self.dialogs.native_dialog_closed_at = Some(std::time::Instant::now());
        self.input.pressed_button = None;
        self.input.drag = None;
    }

    fn open_modal(&mut self, title: String, msg: &str, is_error: bool) {
        let now = std::time::Instant::now();
        let shield_until = self
            .dialogs
            .native_dialog_closed_at
            .take()
            .filter(|t| now.saturating_duration_since(*t) <= std::time::Duration::from_secs(1))
            .map(|_| now + std::time::Duration::from_millis(300));
        self.message = msg.to_string();
        self.view.show_info = false;
        self.close_export_prompt();
        self.dialogs.traj_prompt = None;
        self.dialogs.save_warn_prompt = None;
        self.input.pressed_button = None;
        self.input.drag = None;
        self.view.overlay_dirty = true;
        self.dialogs.error_prompt = Some(crate::app::ErrorPrompt {
            title,
            lines: wrap_text(msg, 52),
            is_error,
            presented: false,
            shield_until,
        });
    }

    pub(crate) fn error_modal_ready_for_dismiss(&self, allow_ok_click: bool) -> bool {
        let Some(prompt) = &self.dialogs.error_prompt else {
            return false;
        };
        if self.window.is_some() && !prompt.presented {
            return false;
        }
        if !allow_ok_click
            && prompt
                .shield_until
                .is_some_and(|until| std::time::Instant::now() < until)
        {
            return false;
        }
        true
    }

    pub(crate) fn show_traj_error(&mut self, kind: &str, msg: &str) {
        self.open_modal(format!("Cannot Load {kind} Trajectory"), msg, true);
        self.plot
            .win
            .set_title(&format!("CMDView — {kind} Trajectory | {msg}"));
    }

    pub(crate) fn show_open_error(&mut self, msg: &str) {
        self.open_modal("Cannot Open File".to_string(), msg, true);
    }

    pub(crate) fn show_save_error(&mut self, msg: &str) {
        self.open_modal("Cannot Save File".to_string(), msg, true);
    }

    pub(crate) fn show_inplace_save_notice(&mut self, path: &std::path::Path) {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .map(str::to_owned)
            .unwrap_or_else(|| path.display().to_string());
        let modal_msg = format!("Original coordinates in {fname} have been overwritten.");
        self.open_modal("Coordinates Overwritten".to_string(), &modal_msg, false);
        self.message = format!("Saved coordinates: {}", path.display());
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
