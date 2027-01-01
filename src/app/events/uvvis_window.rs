//! Event handler for the UV-Vis / ECD spectrum and excited-states subwindow.

use crate::app::App;
use crate::io::uvvis::OpticalKind;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, NamedKey};

impl App {
    pub(super) fn handle_uvvis_event(&mut self, el: &ActiveEventLoop, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.uvvis.want = false;
            }
            WindowEvent::RedrawRequested => return self.draw_uvvis(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.uvvis.win.request_redraw();
                return;
            }
            WindowEvent::ModifiersChanged(m) => {
                self.input.mods = m.state();
                return;
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.uvvis.win.mouse = (position.x as f32, position.y as f32);
                if self.uvvis_mouse_move() {
                    self.uvvis.win.request_redraw();
                }
                return;
            }
            WindowEvent::CursorLeft { .. } => {
                let mut redraw = self.uvvis.win.clear_toolbar_hover_at(std::time::Instant::now());
                if self.uvvis.hover_row.take().is_some() {
                    redraw = true;
                }
                if redraw {
                    self.uvvis.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => -y.round() as isize,
                    MouseScrollDelta::PixelDelta(p) => -(p.y / 24.0).round() as isize,
                };
                let n = self.uvvis_filtered_indices().len();
                let visible = self.uvvis_visible_rows();
                if crate::ui::VerticalScrollbar::apply_wheel(&mut self.uvvis.scroll, steps, n, visible) {
                    self.uvvis.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if self.uvvis_mouse_down() {
                    self.uvvis.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                let was_scroll = self.uvvis.scrollbar.dragging;
                if !self.uvvis_mouse_up() {
                    return;
                }
                if was_scroll {
                    self.uvvis.win.request_redraw();
                    return;
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.dismiss_error_on_key(&event.logical_key, event.repeat) {
                    return;
                }
                if self.handle_uvvis_fwhm_key(&event.logical_key) {
                    self.uvvis.win.request_redraw();
                    return;
                }
                match event.logical_key.as_ref() {
                    Key::Named(NamedKey::ArrowUp) => {
                        let filtered = self.uvvis_filtered_indices();
                        if !filtered.is_empty() {
                            let cur = self
                                .uvvis
                                .selected
                                .and_then(|s| filtered.iter().position(|&i| i == s))
                                .unwrap_or(0);
                            self.select_uvvis_row(cur.saturating_sub(1));
                        }
                    }
                    Key::Named(NamedKey::ArrowDown) => {
                        let filtered = self.uvvis_filtered_indices();
                        if !filtered.is_empty() {
                            let cur = self
                                .uvvis
                                .selected
                                .and_then(|s| filtered.iter().position(|&i| i == s));
                            let next = cur.map_or(0, |c| (c + 1).min(filtered.len() - 1));
                            self.select_uvvis_row(next);
                        }
                    }
                    Key::Character("u" | "U") => {
                        if !self.set_optical_kind(OpticalKind::UvVis) {
                            return;
                        }
                    }
                    Key::Character("d" | "D") => {
                        if !self.set_optical_kind(OpticalKind::Ecd) {
                            return;
                        }
                    }
                    Key::Character("x" | "X") => {
                        self.trigger_uvvis_button(2);
                    }
                    Key::Character("l" | "L" | "q" | "Q") => {
                        self.trigger_uvvis_button(3);
                    }
                    Key::Character("f" | "F" | "r" | "R") => {
                        if !self.trigger_uvvis_button(4) {
                            return;
                        }
                    }
                    Key::Character("[") => {
                        if !self.trigger_uvvis_button(5) {
                            return;
                        }
                    }
                    Key::Character("]") => {
                        if !self.trigger_uvvis_button(6) {
                            return;
                        }
                    }
                    Key::Character("g" | "G") => {
                        self.trigger_uvvis_button(7);
                    }
                    Key::Character("s" | "S") => {
                        self.trigger_uvvis_button(8);
                    }
                    Key::Character("p" | "P") => {
                        self.trigger_uvvis_button(9);
                    }
                    Key::Character("c" | "C") => {
                        self.trigger_uvvis_button(10);
                    }
                    Key::Named(NamedKey::Tab) => {
                        let delta = if self.input.mods.shift_key() { -1 } else { 1 };
                        let mask = self.uvvis_enabled_mask();
                        self.uvvis.win.step_toolbar_focus_enabled(&mask, delta);
                    }
                    Key::Named(NamedKey::Enter) => {
                        let Some(idx) = self.uvvis.win.btn_focus else {
                            return;
                        };
                        if !self.trigger_uvvis_button(idx) {
                            return;
                        }
                    }
                    Key::Character("o" | "O") | Key::Named(NamedKey::Escape) => {
                        self.uvvis.want = false;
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
