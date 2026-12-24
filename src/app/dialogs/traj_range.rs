//! Hộp thoại chọn khoảng khung hình (Start, Stop, Interval) cho quỹ đạo DCD/XTC/XYZ/PDB/GRO.

use crate::app::App;
use crate::io::trajectory::{Program, Trajectory};
use crate::io::xtc::XtcReader;
use crate::ui::{px, rect, TextInput, TrajBoxLayout};
use std::fs::File;
use std::path::PathBuf;
use winit::keyboard::{Key, NamedKey};

pub(crate) enum PendingTraj {
    Dcd(PathBuf),
    Xtc(XtcReader<File>, PathBuf),
    Indexed(Trajectory),
}

pub(crate) struct TrajPrompt {
    pub(crate) program: Program,
    pub(crate) path: PathBuf,
    pub(crate) natom: usize,
    pub(crate) total_frames: usize,
    pub(crate) pending: PendingTraj,
    pub(crate) fields: [TextInput; 3], // 0: Start frame, 1: Stop frame, 2: Interval
    pub(crate) focused: usize,
}

impl App {
    pub(crate) fn parsed_traj_range(&self) -> (usize, usize, usize, usize) {
        let Some(p) = &self.dialogs.traj_prompt else { return (1, 1, 1, 1) };
        let total = p.total_frames.max(1);
        let start = p.fields[0].text.trim().parse::<usize>().ok().filter(|&v| v > 0).unwrap_or(1).clamp(1, total);
        let stop = p.fields[1].text.trim().parse::<usize>().ok().filter(|&v| v > 0).unwrap_or(total).clamp(start, total);
        let interval = p.fields[2].text.trim().parse::<usize>().ok().filter(|&v| v > 0).unwrap_or(1);
        let count = (stop - start) / interval + 1;
        (start, stop, interval, count)
    }

    pub(crate) fn traj_box(&self) -> TrajBoxLayout {
        let scale = self.scale();
        let box_w = px(396, scale);
        let box_h = px(188, scale);
        let bx = (self.view.last_size.0 - box_w) / 2;
        let by = (self.view.last_size.1 - box_h) / 2;
        let fx = bx + px(178, scale);
        let fw = px(112, scale);
        let fh = px(20, scale);
        let field_r = [
            (fx, by + px(54, scale), fw, fh),
            (fx, by + px(80, scale), fw, fh),
            (fx, by + px(106, scale), fw, fh),
        ];
        let btn_w = px(88, scale);
        let btn_h = px(24, scale);
        let btn_y = by + box_h - btn_h - px(12, scale);
        let ok_r = (bx + box_w - btn_w * 2 - px(22, scale), btn_y, btn_w, btn_h);
        let cancel_r = (bx + box_w - btn_w - px(12, scale), btn_y, btn_w, btn_h);
        TrajBoxLayout { box_r: (bx, by, box_w, box_h), field_r, ok_r, cancel_r }
    }

    pub(crate) fn confirm_traj_prompt(&mut self) {
        let (start, stop, interval, _) = self.parsed_traj_range();
        let Some(prompt) = self.dialogs.traj_prompt.take() else { return };
        match prompt.pending {
            PendingTraj::Dcd(path) => self.attach_dcd(&path, start, stop, interval),
            PendingTraj::Xtc(reader, path) => self.attach_xtc(&path, reader, start, stop, interval),
            PendingTraj::Indexed(traj) => self.attach_indexed_traj(&prompt.path, traj, start, stop, interval),
        }
    }

    pub(crate) fn handle_traj_prompt_key(&mut self, key: &Key) -> bool {
        if self.dialogs.traj_prompt.is_none() { return false; }
        match key.as_ref() {
            Key::Named(NamedKey::Enter) => self.confirm_traj_prompt(),
            Key::Named(NamedKey::Escape) => {
                self.dialogs.traj_prompt = None;
            }
            Key::Named(NamedKey::Tab) => {
                if let Some(p) = self.dialogs.traj_prompt.as_mut() {
                    p.focused = if self.input.mods.shift_key() { (p.focused + 2) % 3 } else { (p.focused + 1) % 3 };
                    let f = &mut p.fields[p.focused];
                    f.anchor = 0;
                    f.cursor = f.text.len();
                }
            }
            Key::Named(NamedKey::ArrowDown) => {
                if let Some(p) = self.dialogs.traj_prompt.as_mut() {
                    p.focused = (p.focused + 1) % 3;
                    let f = &mut p.fields[p.focused];
                    f.anchor = 0;
                    f.cursor = f.text.len();
                }
            }
            Key::Named(NamedKey::ArrowUp) => {
                if let Some(p) = self.dialogs.traj_prompt.as_mut() {
                    p.focused = (p.focused + 2) % 3;
                    let f = &mut p.fields[p.focused];
                    f.anchor = 0;
                    f.cursor = f.text.len();
                }
            }
            _ => {
                if let Some(p) = self.dialogs.traj_prompt.as_mut() {
                    p.fields[p.focused].handle_key(key, self.input.mods);
                }
            }
        }
        true
    }

    pub(crate) fn traj_mouse_down(&mut self) -> bool {
        if self.dialogs.traj_prompt.is_none() { return false; }
        let scale = self.scale();
        let lay = self.traj_box();
        for (i, &fr) in lay.field_r.iter().enumerate() {
            if rect::contains(fr, self.input.mouse) {
                if let Some(p) = self.dialogs.traj_prompt.as_mut() {
                    let switched = p.focused != i;
                    p.focused = i;
                    p.fields[i].mouse_down(self.input.mouse.0, fr.0, scale, switched);
                }
                return true;
            }
        }
        false
    }

    pub(crate) fn traj_mouse_move(&mut self) -> bool {
        if self.dialogs.traj_prompt.is_none() { return false; }
        let scale = self.scale();
        let lay = self.traj_box();
        if let Some(p) = self.dialogs.traj_prompt.as_mut() {
            let inp = &mut p.fields[p.focused];
            if inp.dragging {
                return inp.mouse_move(self.input.mouse.0, lay.field_r[p.focused].0, scale);
            }
        }
        false
    }

    pub(crate) fn traj_mouse_up(&mut self) -> bool {
        if let Some(p) = self.dialogs.traj_prompt.as_mut() {
            let inp = &mut p.fields[p.focused];
            if inp.dragging {
                inp.mouse_up();
                return true;
            }
        }
        false
    }
}
