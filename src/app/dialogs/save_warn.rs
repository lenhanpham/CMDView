//! Modal warning dialog protecting multi-frame trajectories and multi-record SDF files
//! from accidental single-frame overwrite on `Save` (`Ctrl+S`).

use crate::app::App;
use crate::io::export;
use crate::io::trajectory::Trajectory;
use crate::render::Canvas;
use crate::ui::layout::{px, Rect};
use crate::ui::rect;
use crate::ui::widgets::draw_ui_button_state;
use winit::keyboard::{Key, NamedKey};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SaveWarnReason {
    MultiFrame { total_records: usize },
    ExternalChange,
}

#[derive(Clone, Debug)]
pub(crate) struct SaveWarnPrompt {
    pub reason: SaveWarnReason,
    pub frame_1based: Option<usize>,
    /// `None` / `Some(0)` = `Save As...` (primary), `Some(1)` = `Cancel`
    pub btn_focus: Option<usize>,
}

pub(crate) struct SaveWarnBoxLayout {
    pub box_r: Rect,
    pub save_as_r: Rect,
    pub cancel_r: Rect,
}

impl App {
    pub(crate) fn open_save_warn_prompt(&mut self) {
        let total_records = self
            .traj
            .trajectory
            .as_ref()
            .and_then(|t| t.range.map(|r| r.total_frames))
            .or_else(|| self.traj.trajectory.as_ref().map(Trajectory::len))
            .or_else(|| {
                let p = self.mol.source_path.as_deref()?;
                matches!(crate::io::formats::format_id(p).as_str(), "mol" | "sdf")
                    .then(|| crate::io::formats::mol::count_mol_records(p))
            })
            .unwrap_or(self.mol.source_record_count)
            .max(2);
        let frame_1based = if self.traj.trajectory.is_some() {
            Some(self.traj.current_step + 1)
        } else {
            Some(1)
        };
        self.traj.playing = false;
        self.view.show_info = false;
        self.clear_menu_tooltip();
        self.close_export_prompt();
        self.dialogs.traj_prompt = None;
        self.dialogs.error_prompt = None;
        self.dialogs.save_warn_prompt = Some(SaveWarnPrompt {
            reason: SaveWarnReason::MultiFrame { total_records },
            frame_1based,
            btn_focus: None,
        });
        self.view.overlay_dirty = true;
        self.message = format!(
            "Multi-frame file ({total_records} frames): confirm Save As to save a new file"
        );
    }

    pub(crate) fn open_external_change_warn_prompt(&mut self) {
        self.traj.playing = false;
        self.view.show_info = false;
        self.clear_menu_tooltip();
        self.close_export_prompt();
        self.dialogs.traj_prompt = None;
        self.dialogs.error_prompt = None;
        self.dialogs.save_warn_prompt = Some(SaveWarnPrompt {
            reason: SaveWarnReason::ExternalChange,
            frame_1based: None,
            btn_focus: None,
        });
        self.view.overlay_dirty = true;
        self.message =
            "File changed on disk since opened: confirm Save As to avoid overwriting external edits"
                .into();
    }

    pub(crate) fn save_warn_box(&self) -> SaveWarnBoxLayout {
        let scale = self.scale();
        let avail_w = (self.view.last_size.0 - px(16, scale)).max(px(240, scale));
        let box_w = px(408, scale).min(avail_w);
        let box_h = px(146, scale);
        let bx = (self.view.last_size.0 - box_w) / 2;
        let by = (self.view.last_size.1 - box_h) / 2;
        let btn_w = px(96, scale);
        let btn_h = px(24, scale);
        let btn_y = by + box_h - btn_h - px(12, scale);
        let save_as_r = (
            bx + box_w - btn_w * 2 - px(22, scale),
            btn_y,
            btn_w,
            btn_h,
        );
        let cancel_r = (bx + box_w - btn_w - px(12, scale), btn_y, btn_w, btn_h);
        SaveWarnBoxLayout {
            box_r: (bx, by, box_w, box_h),
            save_as_r,
            cancel_r,
        }
    }

    pub(crate) fn paint_save_warn_prompt(&self, canvas: &mut Canvas, scale: f32) {
        let Some(prompt) = &self.dialogs.save_warn_prompt else {
            return;
        };
        let lay = self.save_warn_box();
        let (bx, by, box_w, box_h) = lay.box_r;
        canvas.rounded_rect(
            bx + px(2, scale),
            by + px(3, scale),
            box_w,
            box_h,
            8.0 * scale,
            0x0f172a,
            0x0f172a,
            0.14,
        );
        canvas.rounded_rect(bx, by, box_w, box_h, 8.0 * scale, 0xffffff, 0xcbd5e1, 0.98);

        let title_px = 13.5 * scale;
        let body_px = 12.0 * scale;
        let (title_text, line1, line2, line3) = match prompt.reason {
            SaveWarnReason::MultiFrame { total_records } => (
                "Multi-Frame File Warning",
                format!("This file contains {total_records} frames/records. Saving in place would"),
                "overwrite all frames with only the current structure.",
                "Use Save As to save the current structure to a new file?",
            ),
            SaveWarnReason::ExternalChange => (
                "File Changed on Disk",
                "This file was modified or replaced outside CMDView since".to_string(),
                "it was opened. Saving in place would overwrite external edits.",
                "Use Save As to save the current structure to a new file?",
            ),
        };
        canvas.text_ui(
            bx + px(16, scale),
            by + px(20, scale),
            title_text,
            0xb45309,
            title_px,
            true,
            1.0,
        );

        let lines = [line1.as_str(), line2, line3];
        for (i, line) in lines.iter().enumerate() {
            canvas.text_ui(
                bx + px(16, scale),
                by + px(46, scale) + i as i32 * px(18, scale),
                line,
                0x334155,
                body_px,
                false,
                1.0,
            );
        }

        let m = self.input.mouse;
        let focus = prompt.btn_focus.unwrap_or(0);
        draw_ui_button_state(
            canvas,
            lay.save_as_r,
            "Save As...",
            focus == 0,
            rect::contains(lay.save_as_r, m),
            true,
            false,
            scale,
        );
        draw_ui_button_state(
            canvas,
            lay.cancel_r,
            "Cancel",
            focus == 1,
            rect::contains(lay.cancel_r, m),
            true,
            false,
            scale,
        );
    }

    pub(crate) fn confirm_save_warn_prompt(&mut self) {
        let Some(prompt) = self.dialogs.save_warn_prompt.take() else {
            return;
        };
        self.view.overlay_dirty = true;
        self.traj.playing = false;
        let dialog_kind = match prompt.frame_1based {
            Some(frame_1based) => export::SaveDialog::TrajectoryFrame(frame_1based),
            None => export::SaveDialog::Structure,
        };
        let path_hint = self
            .traj
            .trajectory_path
            .clone()
            .or_else(|| self.mol.source_path.clone());
        let Some(path) = self.pick_save_dialog_path(dialog_kind, path_hint.as_deref()) else {
            return;
        };
        match prompt.reason {
            SaveWarnReason::MultiFrame { .. } => self.complete_multi_frame_save_as(path),
            SaveWarnReason::ExternalChange => self.complete_external_conflict_save_as(path),
        }
    }

    pub(crate) fn handle_save_warn_key(&mut self, key: &Key) -> bool {
        if self.dialogs.save_warn_prompt.is_none() {
            return false;
        }
        match key.as_ref() {
            Key::Named(NamedKey::Escape) => {
                self.dialogs.save_warn_prompt = None;
                self.view.overlay_dirty = true;
            }
            Key::Named(NamedKey::Tab | NamedKey::ArrowLeft | NamedKey::ArrowRight) => {
                if let Some(p) = self.dialogs.save_warn_prompt.as_mut() {
                    let cur = p.btn_focus.unwrap_or(0);
                    p.btn_focus = Some((cur + 1) % 2);
                }
                self.view.overlay_dirty = true;
            }
            Key::Named(NamedKey::Enter) => {
                let focus = self
                    .dialogs
                    .save_warn_prompt
                    .as_ref()
                    .and_then(|p| p.btn_focus)
                    .unwrap_or(0);
                if focus == 1 {
                    self.dialogs.save_warn_prompt = None;
                    self.view.overlay_dirty = true;
                } else {
                    self.confirm_save_warn_prompt();
                }
            }
            _ => {}
        }
        true
    }
}
