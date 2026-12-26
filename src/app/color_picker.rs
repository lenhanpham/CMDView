//! Dedicated continuous HSV color wheel picker subwindow for surface lobe colors.
//! Delegates HSV math and wheel/value-bar rendering & hit-testing to `crate::ui::color_wheel`.

use super::{App, ColorDrag, ColorTarget, SubWindow};
use crate::render::Canvas;
use crate::ui::{
    color_wheel::{
        hit_value_bar, hit_wheel, hsv_to_rgb, paint_hsv_wheel, paint_value_bar, rgb_to_hsv,
        value_from_x, wheel_hs_from_point,
    },
    layout::Rect,
    px, rect,
    widgets::{ToolbarButton, TooltipSpec},
};
use std::time::Instant;
use winit::keyboard::{Key, NamedKey};

pub(crate) struct ColorPickerLayout {
    pub(crate) wheel_cx: f32,
    pub(crate) wheel_cy: f32,
    pub(crate) wheel_r: f32,
    pub(crate) val_bar_r: Rect,
    pub(crate) orig_swatch_r: Rect,
    pub(crate) cur_swatch_r: Rect,
    pub(crate) ok_r: Rect,
    pub(crate) cancel_r: Rect,
}

impl App {
    pub(crate) fn open_surface_color_picker(&mut self, target: ColorTarget) -> bool {
        let Some(si) = self.fields.selected_surface else {
            return false;
        };
        let Some(surf) = self.fields.surfaces.get(si) else {
            return false;
        };
        let cur_rgb = match target {
            ColorTarget::SurfacePos => surf.appearance.pos_color,
            ColorTarget::SurfaceNeg => surf.appearance.neg_color,
        };
        let (h, s, v) = rgb_to_hsv(cur_rgb);
        self.color_win.target = Some(target);
        self.color_win.surface_id = Some(surf.id);
        self.color_win.original_rgb = cur_rgb;
        self.color_win.hue = h;
        self.color_win.sat = s;
        self.color_win.val = v;
        self.color_win.drag = None;
        self.color_win.win.btn_focus = None;
        let title = self.color_picker_title();
        self.color_win.win.set_title(title);
        if let Some(w) = &self.color_win.win.window {
            w.focus_window();
            w.request_redraw();
        }
        true
    }

    pub(crate) fn color_picker_title(&self) -> &'static str {
        match self.color_win.target {
            Some(ColorTarget::SurfacePos) => "CMDView — Pick (+) Color",
            Some(ColorTarget::SurfaceNeg) => "CMDView — Pick (-) Color",
            None => "CMDView — Color Picker",
        }
    }

    pub(crate) fn color_picker_current_rgb(&self) -> u32 {
        hsv_to_rgb(self.color_win.hue, self.color_win.sat, self.color_win.val)
    }

    fn apply_color_to_target(&mut self, rgb: u32) {
        let Some(target) = self.color_win.target else {
            return;
        };
        let surf_opt = if let Some(sid) = self.color_win.surface_id {
            self.fields.surfaces.iter_mut().find(|s| s.id == sid)
        } else {
            self.fields
                .selected_surface
                .and_then(|i| self.fields.surfaces.get_mut(i))
        };
        if let Some(surf) = surf_opt {
            match target {
                ColorTarget::SurfacePos => surf.appearance.pos_color = rgb,
                ColorTarget::SurfaceNeg => surf.appearance.neg_color = rgb,
            }
            self.fields.bump_surface_rev();
        }
    }

    pub(crate) fn confirm_color_picker(&mut self) {
        let rgb = self.color_picker_current_rgb();
        self.apply_color_to_target(rgb);
        self.close_color_picker();
    }

    pub(crate) fn cancel_color_picker(&mut self) {
        let orig = self.color_win.original_rgb;
        self.apply_color_to_target(orig);
        self.close_color_picker();
    }

    pub(crate) fn close_color_picker(&mut self) {
        self.color_win.target = None;
        self.color_win.surface_id = None;
        self.color_win.drag = None;
        self.color_win.win.close();
    }

    pub(crate) fn color_picker_layout(&self, w: i32, h: i32, scale: f32) -> ColorPickerLayout {
        let pad = px(14, scale);
        let gap = px(8, scale);
        let avail_w = (w - 2 * pad).max(px(160, scale));

        let btn_h = px(24, scale);
        let btn_y = (h - pad - btn_h).max(px(260, scale));
        let btn_w = (avail_w - gap) / 2;
        let ok_r = (pad, btn_y, btn_w, btn_h);
        let cancel_r = (pad + btn_w + gap, btn_y, avail_w - btn_w - gap, btn_h);

        let swatch_h = px(24, scale);
        let swatch_y = btn_y - px(10, scale) - swatch_h;
        let sw_w = px(44, scale);
        let orig_swatch_r = (pad, swatch_y, sw_w, swatch_h);
        let cur_swatch_r = (pad + sw_w, swatch_y, sw_w, swatch_h);

        let val_h = px(18, scale);
        let val_y = swatch_y - px(14, scale) - val_h;
        let val_bar_r = (pad, val_y, avail_w, val_h);

        let wheel_top = pad + px(6, scale);
        let wheel_avail_h = (val_y - px(14, scale) - wheel_top).max(px(80, scale));
        let wheel_d = avail_w.min(wheel_avail_h);
        let wheel_r = (wheel_d as f32 * 0.5).max(36.0 * scale);
        let wheel_cx = w as f32 * 0.5;
        let wheel_cy = wheel_top as f32 + wheel_avail_h as f32 * 0.5;

        ColorPickerLayout {
            wheel_cx,
            wheel_cy,
            wheel_r,
            val_bar_r,
            orig_swatch_r,
            cur_swatch_r,
            ok_r,
            cancel_r,
        }
    }

    pub(crate) fn color_picker_buttons(&self, lay: &ColorPickerLayout) -> [ToolbarButton<'static>; 2] {
        [
            ToolbarButton {
                rect: lay.ok_r,
                label: "OK",
                active: true,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Apply selected color",
                    shortcut: "Enter",
                    desc: "Keep the selected color and close the color wheel picker.",
                },
            },
            ToolbarButton {
                rect: lay.cancel_r,
                label: "Cancel",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Cancel and revert",
                    shortcut: "Esc",
                    desc: "Restore the previous color and close the color wheel picker.",
                },
            },
        ]
    }

    pub(crate) fn draw_color_picker(&mut self) {
        let Some(mut surf) = self.color_win.win.surface.take() else {
            return;
        };
        let win = self.color_win.win.window.clone();
        if let Some(sz) = SubWindow::render_into(win.as_ref(), &mut surf, |canvas, scale| {
            self.paint_color_picker(canvas, scale);
        }) {
            self.color_win.win.size = sz;
        }
        self.color_win.win.surface = Some(surf);
    }

    pub(crate) fn paint_color_picker(&self, canvas: &mut Canvas, scale: f32) {
        let lay = self.color_picker_layout(canvas.w, canvas.h, scale);
        let btns = self.color_picker_buttons(&lay);
        let bg_col = 0xf8fafcu32;

        canvas.rect(0, 0, canvas.w, canvas.h, bg_col, bg_col, 1.0);

        // 1. Continuous anti-aliased HSV color wheel disc
        paint_hsv_wheel(
            canvas,
            lay.wheel_cx,
            lay.wheel_cy,
            lay.wheel_r,
            self.color_win.hue,
            self.color_win.sat,
            self.color_win.val,
            bg_col,
            scale,
        );

        // 2. Continuous Brightness / Value gradient bar
        paint_value_bar(
            canvas,
            lay.val_bar_r,
            self.color_win.hue,
            self.color_win.sat,
            self.color_win.val,
            self.color_win.drag == Some(ColorDrag::Value),
            scale,
        );

        // 3. Original vs New color comparison swatches + RGB/Hex readout
        let cur_rgb = self.color_picker_current_rgb();
        let or = lay.orig_swatch_r;
        let cr = lay.cur_swatch_r;
        canvas.rounded_rect(or.0, or.1, or.2, or.3, 4.0 * scale, self.color_win.original_rgb, 0x94a3b8, 1.0);
        canvas.rounded_rect(cr.0, cr.1, cr.2, cr.3, 4.0 * scale, cur_rgb, 0x64748b, 1.0);

        let r8 = (cur_rgb >> 16) & 0xff;
        let g8 = (cur_rgb >> 8) & 0xff;
        let b8 = cur_rgb & 0xff;
        let tx = cr.0 + cr.2 + px(10, scale);
        canvas.text_ui(
            tx,
            cr.1 + px(7, scale),
            &format!("#{cur_rgb:06X}"),
            0x0f172a,
            12.0 * scale,
            true,
            1.0,
        );
        canvas.text_ui(
            tx,
            cr.1 + px(19, scale),
            &format!("RGB({r8}, {g8}, {b8})"),
            0x64748b,
            10.2 * scale,
            false,
            1.0,
        );

        // 4. OK / Cancel buttons & tooltips
        self.color_win.win.paint_toolbar(canvas, &btns, scale);
        self.color_win.win.paint_toolbar_tooltip(canvas, &btns, scale);
    }

    fn update_wheel_from_point(&mut self, lay: &ColorPickerLayout, pt: (f32, f32)) {
        let (h, s) = wheel_hs_from_point(
            lay.wheel_cx,
            lay.wheel_cy,
            lay.wheel_r,
            pt,
            self.color_win.hue,
        );
        self.color_win.hue = h;
        self.color_win.sat = s;
        let rgb = self.color_picker_current_rgb();
        self.apply_color_to_target(rgb);
    }

    fn update_value_from_x(&mut self, lay: &ColorPickerLayout, mx: f32) {
        self.color_win.val = value_from_x(lay.val_bar_r, mx);
        let rgb = self.color_picker_current_rgb();
        self.apply_color_to_target(rgb);
    }

    pub(crate) fn color_picker_mouse_down(&mut self) -> bool {
        if self.color_win.target.is_none() {
            return false;
        }
        let (w, h) = self.color_win.win.size;
        let scale = self.color_win.win.scale();
        let lay = self.color_picker_layout(w, h, scale);
        let pt = self.color_win.win.mouse;

        let btns = self.color_picker_buttons(&lay);
        for (i, b) in btns.iter().enumerate() {
            if rect::contains(b.rect, pt) {
                self.color_win.win.btn_focus = None;
                if i == 0 {
                    self.confirm_color_picker();
                } else {
                    self.cancel_color_picker();
                }
                return true;
            }
        }

        if hit_wheel(lay.wheel_cx, lay.wheel_cy, lay.wheel_r, pt, scale) {
            self.color_win.win.btn_focus = None;
            self.color_win.drag = Some(ColorDrag::Wheel);
            self.update_wheel_from_point(&lay, pt);
            return true;
        }

        if hit_value_bar(lay.val_bar_r, pt, scale) {
            self.color_win.win.btn_focus = None;
            self.color_win.drag = Some(ColorDrag::Value);
            self.update_value_from_x(&lay, pt.0);
            return true;
        }

        if rect::contains(lay.orig_swatch_r, pt) {
            let orig = self.color_win.original_rgb;
            let (h, s, v) = rgb_to_hsv(orig);
            self.color_win.hue = h;
            self.color_win.sat = s;
            self.color_win.val = v;
            self.apply_color_to_target(orig);
            return true;
        }

        false
    }

    pub(crate) fn color_picker_mouse_move(&mut self) -> (bool, bool) {
        if self.color_win.target.is_none() {
            return (false, false);
        }
        let (w, h) = self.color_win.win.size;
        let scale = self.color_win.win.scale();
        let lay = self.color_picker_layout(w, h, scale);
        let pt = self.color_win.win.mouse;

        if let Some(drag) = self.color_win.drag {
            match drag {
                ColorDrag::Wheel => self.update_wheel_from_point(&lay, pt),
                ColorDrag::Value => self.update_value_from_x(&lay, pt.0),
            }
            return (true, true);
        }

        let btns = self.color_picker_buttons(&lay);
        let hover_changed = self.color_win.win.update_toolbar_hover_at(&btns, Instant::now());
        (hover_changed, false)
    }

    pub(crate) fn color_picker_mouse_up(&mut self) -> bool {
        self.color_win.drag.take().is_some()
    }

    pub(crate) fn handle_color_picker_key(&mut self, key: &Key) -> bool {
        if self.color_win.target.is_none() {
            return false;
        }
        match key.as_ref() {
            Key::Named(NamedKey::Tab) => {
                let delta = if self.input.mods.shift_key() { -1 } else { 1 };
                self.color_win.win.step_toolbar_focus_enabled(&[true, true], delta);
                true
            }
            Key::Named(NamedKey::Enter) => {
                match self.color_win.win.btn_focus.take() {
                    Some(1) => self.cancel_color_picker(),
                    _ => self.confirm_color_picker(),
                }
                true
            }
            Key::Named(NamedKey::Escape) => {
                if self.color_win.win.btn_focus.take().is_some() {
                    self.color_win.win.tooltip.clear();
                } else {
                    self.cancel_color_picker();
                }
                true
            }
            _ => false,
        }
    }
}
