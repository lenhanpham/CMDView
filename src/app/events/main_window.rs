//! Xử lý sự kiện cho cửa sổ hiển thị 3D chính.

use crate::app::{App, MAX_ZOOM, MIN_ZOOM};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;

impl App {
    pub(super) fn handle_main_event(&mut self, el: &ActiveEventLoop, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.plot.win.close();
                self.vib_win.win.close();
                self.spectra.win.close();
                self.uvvis.win.close();
                self.surf_win.win.close();
                self.render_win.win.close();
                self.export_win.win.close();
                self.color_win.win.close();
                return el.exit();
            }
            WindowEvent::RedrawRequested => return self.draw(),
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.on_main_scale_factor_changed(scale_factor);
                self.request_main_redraw_immediate();
                return;
            }
            WindowEvent::Resized(_) => {
                self.view.overlay_dirty = true;
                self.cancel_dynamic_res();
                self.reset_gpu_refinement();
                self.backend.invalidate_cpu_ssaa_cache();
                if self.dialogs.export_prompt.is_some() {
                    self.export_win.cached_bounds = None;
                    self.export_win.win.request_redraw();
                }
                self.request_main_redraw_immediate();
                return;
            }
            WindowEvent::DroppedFile(path) => self.open(&path),
            WindowEvent::ModifiersChanged(m) => {
                self.input.mods = m.state();
                return;
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.on_main_cursor_moved(position.x as f32, position.y as f32);
                return;
            }
            WindowEvent::CursorLeft { .. } => {
                let mut redraw = self.view.menu_hover.take().is_some();
                if self.view.sub_hover.take().is_some() {
                    redraw = true;
                }
                if self.view.fly_hover.take().is_some() {
                    redraw = true;
                }
                let now = std::time::Instant::now();
                let target = self.view.menu_focus;
                if self.view.tooltip.set_target_at(target, now, false) {
                    redraw = true;
                }
                if self.view.sub_tooltip.set_target_at(self.view.sub_focus, now, false) {
                    redraw = true;
                }
                if self.view.fly_tooltip.set_target_at(self.view.fly_focus, now, false) {
                    redraw = true;
                }
                if redraw {
                    self.request_main_redraw_immediate();
                }
                return;
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if !self.on_main_mouse_button(state, button) {
                    return;
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 50.0,
                };
                // Giới hạn mức thu phóng
                self.view.zoom = (self.view.zoom * (steps * 0.1).exp()).clamp(MIN_ZOOM, MAX_ZOOM);
                self.reset_gpu_refinement();
                if self.dialogs.export_prompt.is_some() {
                    self.export_win.cached_bounds = None;
                    self.export_win.win.request_redraw();
                }
                let now = std::time::Instant::now();
                self.begin_interactive_camera_motion(now);
                self.request_main_redraw_paced(now);
                return;
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.on_main_key_press_for_error(&event.logical_key, event.repeat) {
                    return;
                }
                if self.handle_save_warn_key(&event.logical_key) {
                    self.sync_subwindows(el);
                    self.request_redraw_all();
                    return;
                }
                if self.handle_traj_prompt_key(&event.logical_key) {
                    self.sync_subwindows(el);
                    self.request_redraw_all();
                    return;
                }
                if !self.handle_main_key(&event.logical_key) {
                    return;
                }
            }
            _ => return,
        }
        self.sync_subwindows(el);
        self.request_redraw_all();
    }

    /// Handle a mouse press/release on the main 3D window; returns `true` when `sync_subwindows`
    /// and `request_redraw_all` should run afterwards.
    pub(crate) fn on_main_mouse_button(&mut self, state: ElementState, button: MouseButton) -> bool {
        if state == ElementState::Pressed {
            self.input.pressed_button = Some(button);
            let focus_cleared = self.clear_menu_focus_at(std::time::Instant::now());
            if button == MouseButton::Left && self.traj_mouse_down() {
                self.request_main_redraw_immediate();
                return false;
            }
            if self.dialogs.traj_prompt.is_none()
                && self.dialogs.save_warn_prompt.is_none()
                && self.dialogs.error_prompt.is_none()
            {
                self.input.drag = Some(button);
            }
            self.input.moved = 0.0;
            if focus_cleared {
                self.request_main_redraw_immediate();
            }
            false
        } else {
            if button == MouseButton::Left && self.traj_mouse_up() {
                self.input.pressed_button = None;
                self.request_main_redraw_immediate();
                return false;
            }
            let had_press = self.input.pressed_button.take() == Some(button);
            self.input.drag = None;
            if had_press && self.input.moved < 5.0 {
                self.cancel_dynamic_res();
                if button == MouseButton::Left {
                    self.click();
                } else if button == MouseButton::Right {
                    self.right_click();
                }
                true
            } else {
                if self.dialogs.export_prompt.is_some() {
                    self.export_win.cached_bounds = None;
                    self.export_win.win.request_redraw();
                }
                let now = std::time::Instant::now();
                self.schedule_full_res_restore(now);
                self.schedule_gpu_refinement_idle(now);
                false
            }
        }
    }

    pub(crate) fn on_main_cursor_moved(&mut self, x: f32, y: f32) {
        let (dx, dy) = (x - self.input.mouse.0, y - self.input.mouse.1);
        self.input.mouse = (x, y);
        if self.input.pressed_button.is_some() || self.input.drag.is_some() {
            self.input.moved += dx.abs() + dy.abs();
        }
        if self.traj_mouse_move() {
            self.request_main_redraw_immediate();
            return;
        }
        let Some(button) = self.input.drag else {
            let modal_open = self.dialogs.traj_prompt.is_some()
                || self.dialogs.error_prompt.is_some()
                || self.dialogs.save_warn_prompt.is_some();
            if self.update_menu_hover() || modal_open {
                self.request_main_redraw_immediate();
            }
            return;
        };
        if button == MouseButton::Right || self.input.mods.shift_key() {
            self.view.pan.0 += dx;
            self.view.pan.1 += dy;
        } else {
            self.rotate(dy * 0.01, dx * 0.01);
        }
        self.view.cam_transition = None;
        self.reset_gpu_refinement();
        let now = std::time::Instant::now();
        self.begin_interactive_camera_motion(now);
        self.request_main_redraw_paced(now);
    }

    pub(crate) fn on_main_key_press_for_error(
        &mut self,
        key: &winit::keyboard::Key,
        repeat: bool,
    ) -> bool {
        self.dismiss_error_on_key(key, repeat)
    }
}
