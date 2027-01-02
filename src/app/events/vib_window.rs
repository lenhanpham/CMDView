//! Xử lý sự kiện cho cửa sổ bảng tần số dao động.

use crate::app::App;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, NamedKey};

impl App {
    pub(super) fn handle_vib_event(&mut self, el: &ActiveEventLoop, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.vib_win.want = false;
                self.spectra.want = false;
                self.stop_vibration_and_restore();
            }
            WindowEvent::RedrawRequested => return self.draw_vib(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.vib_win.win.request_redraw();
                return;
            }
            WindowEvent::ModifiersChanged(m) => {
                self.input.mods = m.state();
                return;
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.vib_win.win.mouse = (position.x as f32, position.y as f32);
                if self.vib_mouse_move() {
                    self.vib_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::CursorLeft { .. } => {
                let mut redraw = self.vib_win.win.clear_toolbar_hover_at(std::time::Instant::now());
                if self.vib_win.hover.take().is_some() {
                    redraw = true;
                }
                if redraw {
                    self.vib_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => -y.round() as isize,
                    MouseScrollDelta::PixelDelta(p) => -(p.y / 24.0).round() as isize,
                };
                if let Some(vib) = &self.vib.vibrations {
                    let visible = self.vib_visible_rows();
                    let total = vib.modes.len();
                    if crate::ui::VerticalScrollbar::apply_wheel(&mut self.vib_win.scroll, steps, total, visible) {
                        self.vib_win.win.request_redraw();
                    }
                }
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if self.vib_mouse_down() {
                    self.vib_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                let was_scroll = self.vib_win.scrollbar.dragging;
                if !self.vib_mouse_up() {
                    return;
                }
                if was_scroll {
                    self.vib_win.win.request_redraw();
                    return;
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.dismiss_error_on_key(&event.logical_key, event.repeat) {
                    return;
                }
                if self.handle_vib_amp_key(&event.logical_key)
                    || self.handle_vib_scale_key(&event.logical_key)
                {
                    self.request_redraw_all();
                    return;
                }
                match event.logical_key.as_ref() {
                    Key::Named(NamedKey::ArrowUp) => {
                        let next = self.vib.mode.map_or(0, |i| i.saturating_sub(1));
                        self.select_vib_mode(next);
                    }
                    Key::Named(NamedKey::ArrowDown) => {
                        if let Some(vib) = &self.vib.vibrations {
                            let last = vib.modes.len().saturating_sub(1);
                            let next = self.vib.mode.map_or(0, |i| (i + 1).min(last));
                            self.select_vib_mode(next);
                        }
                    }
                    Key::Named(NamedKey::Space) => self.toggle_vib_play(),
                    Key::Character("c" | "C") => self.export_vibrations_csv(),
                    Key::Named(NamedKey::Tab) => {
                        let delta = if self.input.mods.shift_key() { -1 } else { 1 };
                        self.vib_win.win.step_toolbar_focus(7, delta);
                    }
                    Key::Named(NamedKey::Enter) => {
                        let Some(idx) = self.vib_win.win.btn_focus else { return };
                        if !self.trigger_vib_button(idx) {
                            return;
                        }
                    }
                    Key::Character("v" | "V") | Key::Named(NamedKey::Escape) => {
                        self.vib_win.want = false;
                        self.spectra.want = false;
                        self.stop_vibration_and_restore();
                    }
                    _ => return,
                }
            }
            _ => return,
        }
        self.sync_subwindows(el);
        self.request_redraw_all();
    }
}
