//! Xử lý nhấp chuột trái/phải trong cửa sổ chính.

use super::App;
use crate::ui::rect;
use std::time::{Duration, Instant};

impl App {
    pub(crate) fn click(&mut self) {
        if let Some(prompt) = &self.dialogs.error_prompt {
            self.input.last_bond_click = None;
            let (bx, by, box_w, box_h, ok_r) = self.error_box(prompt);
            let on_ok = rect::contains(ok_r, self.input.mouse);
            let outside_box = !rect::contains((bx, by, box_w, box_h), self.input.mouse);
            if (on_ok && self.error_modal_ready_for_dismiss(true))
                || (outside_box && self.error_modal_ready_for_dismiss(false))
            {
                self.dialogs.error_prompt = None;
                self.view.overlay_dirty = true;
            }
            return;
        }
        if self.dialogs.save_warn_prompt.is_some() {
            self.input.last_bond_click = None;
            let lay = self.save_warn_box();
            if rect::contains(lay.save_as_r, self.input.mouse) {
                self.confirm_save_warn_prompt();
            } else if rect::contains(lay.cancel_r, self.input.mouse)
                || !rect::contains(lay.box_r, self.input.mouse)
            {
                self.dialogs.save_warn_prompt = None;
                self.view.overlay_dirty = true;
            }
            return;
        }
        if self.dialogs.traj_prompt.is_some() {
            self.input.last_bond_click = None;
            let lay = self.traj_box();
            if rect::contains(lay.ok_r, self.input.mouse) {
                self.confirm_traj_prompt();
            } else if rect::contains(lay.cancel_r, self.input.mouse) || !rect::contains(lay.box_r, self.input.mouse) {
                self.dialogs.traj_prompt = None;
            }
            return;
        }
        if self.dialogs.pub_job.is_some() {
            let (card_r, cancel_r) = self.export_progress_card();
            if rect::contains(cancel_r, self.input.mouse) {
                self.cancel_pub_export();
                return;
            }
            if rect::contains(card_r, self.input.mouse) {
                return;
            }
        }
        if self.view.show_info {
            self.input.last_bond_click = None;
            if !self.in_info_box() {
                self.view.show_info = false;
            }
            return;
        }
        if self.click_menu() {
            self.input.last_bond_click = None;
            return;
        }
        self.ensure_projected();
        let atom = self.hit_atom();
        let bond = self.hit_bond();
        match (atom, bond) {
            (Some((i, za)), Some((_, zb))) if za >= zb => {
                self.input.last_bond_click = None;
                if self.input.pick.len() == 4 { self.input.pick.clear(); }
                if !self.input.pick.contains(&i) { self.input.pick.push(i); }
                self.bump_style_rev();
            }
            (Some((i, _)), None) => {
                self.input.last_bond_click = None;
                if self.input.pick.len() == 4 { self.input.pick.clear(); }
                if !self.input.pick.contains(&i) { self.input.pick.push(i); }
                self.bump_style_rev();
            }
            (_, Some((n, _))) => {
                let now = Instant::now();
                let is_double = self.input.last_bond_click
                    .is_some_and(|(prev, t)| prev == n && now.duration_since(t) <= Duration::from_millis(400));
                let bond = &mut self.mol.bonds[n];
                if is_double {
                    // Nhấp đúp chuột trái: chuyển sang liên kết cho-nhận / trạng thái chuyển tiếp (nét đứt)
                    bond.dative = true;
                    bond.aromatic = false;
                    bond.order = 1;
                    self.input.last_bond_click = None;
                } else {
                    // Nhấp chuột trái: tăng bậc liên kết 1 -> 2 -> 3 -> 1 (từ dative quay về liên kết đơn)
                    if bond.dative {
                        bond.dative = false;
                        bond.order = 1;
                    } else {
                        bond.aromatic = false;
                        bond.order = (bond.order % 3) + 1;
                    }
                    self.input.last_bond_click = Some((n, now));
                }
                self.bump_topology_rev();
            }
            (None, None) => {
                self.input.last_bond_click = None;
                if !self.input.pick.is_empty() {
                    self.input.pick.clear();
                    self.bump_style_rev();
                }
            }
        }
    }

    pub(crate) fn right_click(&mut self) {
        if let Some(prompt) = &self.dialogs.error_prompt {
            let (bx, by, box_w, box_h, _) = self.error_box(prompt);
            if !rect::contains((bx, by, box_w, box_h), self.input.mouse)
                && self.error_modal_ready_for_dismiss(false)
            {
                self.dialogs.error_prompt = None;
                self.view.overlay_dirty = true;
            }
            return;
        }
        if self.dialogs.save_warn_prompt.is_some() {
            if !rect::contains(self.save_warn_box().box_r, self.input.mouse) {
                self.dialogs.save_warn_prompt = None;
                self.view.overlay_dirty = true;
            }
            return;
        }
        if self.dialogs.traj_prompt.is_some() {
            if !rect::contains(self.traj_box().box_r, self.input.mouse) {
                self.dialogs.traj_prompt = None;
            }
            return;
        }
        if self.view.show_info {
            if !self.in_info_box() {
                self.view.show_info = false;
            }
            return;
        }
        self.ensure_projected();
        let Some((n, zb)) = self.hit_bond() else { return };
        if let Some((_, za)) = self.hit_atom() {
            if za >= zb { return; }
        }
        // Nhấp chuột phải vào liên kết để xóa liên kết đó
        self.mol.bonds.remove(n);
        self.input.last_bond_click = None;
        self.bump_topology_rev();
    }
}
