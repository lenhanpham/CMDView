//! Hộp thoại báo lỗi modal (ví dụ nạp DCD/XTC thiếu hoặc sai cấu trúc nền).

use crate::app::App;
use crate::render::Canvas;
use crate::ui::{px, widgets::wrap_text_ui};

impl App {
    pub(crate) fn note_native_dialog_closed(&mut self) {
        self.dialogs.native_dialog_closed_at = Some(std::time::Instant::now());
        self.input.pressed_button = None;
        self.input.drag = None;
    }

    fn error_modal_max_box_w(&self, scale: f32) -> i32 {
        let default_max = px(460, scale);
        let win_w = self.view.last_size.0;
        if win_w > 0 {
            default_max.min((win_w - px(16, scale)).max(px(96, scale)))
        } else {
            default_max
        }
    }

    fn wrap_error_modal_lines(&self, msg: &str) -> (Vec<String>, (i32, i32)) {
        let scale = self.scale();
        let max_box_w = self.error_modal_max_box_w(scale);
        let max_text_w = (max_box_w - px(28, scale)).max(px(40, scale));
        let key = (self.view.last_size.0, (scale * 100.0).round() as i32);
        (wrap_text_ui(msg, max_text_w, 12.0 * scale, false), key)
    }

    pub(crate) fn sync_error_modal_wrap(&mut self) {
        if self.dialogs.error_prompt.is_none() {
            return;
        }
        let key = (self.view.last_size.0, (self.scale() * 100.0).round() as i32);
        if self
            .dialogs
            .error_prompt
            .as_ref()
            .is_some_and(|p| p.wrapped_key == key)
        {
            return;
        }
        let raw_msg = self
            .dialogs
            .error_prompt
            .as_ref()
            .map(|p| p.raw_msg.clone())
            .unwrap_or_default();
        let (lines, new_key) = self.wrap_error_modal_lines(&raw_msg);
        if let Some(prompt) = self.dialogs.error_prompt.as_mut() {
            prompt.lines = lines;
            prompt.wrapped_key = new_key;
            self.view.overlay_dirty = true;
        }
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
        if is_error {
            self.close_export_prompt();
        }
        self.dialogs.traj_prompt = None;
        self.dialogs.save_warn_prompt = None;
        self.input.pressed_button = None;
        self.input.drag = None;
        self.view.overlay_dirty = true;
        let (lines, wrapped_key) = self.wrap_error_modal_lines(msg);
        self.dialogs.error_prompt = Some(crate::app::ErrorPrompt {
            title,
            raw_msg: msg.to_string(),
            lines,
            wrapped_key,
            is_error,
            presented: false,
            shield_until,
            retry_redraw_due: None,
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
        let max_box_w = self.error_modal_max_box_w(scale);
        let max_text_w = (max_box_w - px(28, scale)).max(px(40, scale));
        let min_tw = px(220, scale).min(max_text_w);
        let max_tw = prompt
            .lines
            .iter()
            .map(|s| Canvas::measure_text(s, scale))
            .chain(std::iter::once(Canvas::measure_text(&prompt.title, scale)))
            .max()
            .unwrap_or(min_tw)
            .clamp(min_tw, max_text_w);
        let box_w = (max_tw + px(28, scale)).min(max_box_w);
        let box_h = px(84, scale) + prompt.lines.len() as i32 * px(15, scale);
        let bx = (self.view.last_size.0 - box_w) / 2;
        let by = (self.view.last_size.1 - box_h) / 2;
        let btn_w = px(88, scale).min((box_w - px(20, scale)).max(px(40, scale)));
        let btn_h = px(24, scale);
        let ok_r = (bx + (box_w - btn_w) / 2, by + box_h - btn_h - px(12, scale), btn_w, btn_h);
        (bx, by, box_w, box_h, ok_r)
    }

    pub(crate) fn note_error_modal_presented(&mut self) {
        if let Some(prompt) = self.dialogs.error_prompt.as_mut() {
            prompt.presented = true;
            prompt.retry_redraw_due = None;
        }
    }

    pub(crate) fn note_error_modal_draw_skipped(&mut self, now: std::time::Instant) {
        if let Some(prompt) = self.dialogs.error_prompt.as_mut()
            && !prompt.presented
        {
            self.view.overlay_dirty = true;
            if prompt.retry_redraw_due.is_none() {
                prompt.retry_redraw_due = Some(now + std::time::Duration::from_millis(32));
            }
        }
    }

    pub(crate) fn tick_unpresented_error_modal(
        &mut self,
        now: std::time::Instant,
    ) -> (bool, Option<std::time::Instant>) {
        let Some(prompt) = self.dialogs.error_prompt.as_mut() else {
            return (false, None);
        };
        if prompt.presented {
            prompt.retry_redraw_due = None;
            return (false, None);
        }
        let Some(due) = prompt.retry_redraw_due else {
            return (false, None);
        };
        if now >= due {
            prompt.retry_redraw_due = None;
            self.view.overlay_dirty = true;
            self.request_main_redraw_immediate();
            (true, None)
        } else {
            (false, Some(due))
        }
    }
}
