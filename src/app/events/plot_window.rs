//! Xử lý sự kiện cho cửa sổ biểu đồ năng lượng / điều khiển quỹ đạo.

use crate::app::App;
use crate::ui::rect;
use std::time::{Duration, Instant};
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, NamedKey};

impl App {
    pub(super) fn handle_plot_event(&mut self, el: &ActiveEventLoop, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.plot.want = false;
                self.traj.playing = false;
            }
            WindowEvent::RedrawRequested => return self.draw_plot(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.plot.win.request_redraw();
                return;
            }
            WindowEvent::ModifiersChanged(m) => {
                self.input.mods = m.state();
                return;
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.plot.win.mouse = (position.x as f32, position.y as f32);
                let scale = self.plot_scale();
                let lay = self.plot_layout(self.plot.win.size.0, self.plot.win.size.1, scale);
                let mx = self.plot.win.mouse.0;
                if let Some(inp) = self.traj.stride_input.as_mut() {
                    if inp.dragging {
                        if inp.mouse_move(mx, lay.stride_r.0, scale) {
                            self.plot.win.request_redraw();
                        }
                        return;
                    }
                }
                if self.plot.dragging {
                    if let Some(i) = self.nearest_plot_point(18.0 * scale, true) {
                        if i != self.traj.current_step {
                            self.select_step(i);
                            self.request_redraw_all();
                        }
                    }
                    return;
                }
                let mut redraw = self.update_plot_toolbar_hover();
                let hover = self.nearest_plot_point(16.0 * scale, false);
                if hover != self.plot.hover {
                    self.plot.hover = hover;
                    redraw = true;
                }
                if redraw {
                    self.plot.win.request_redraw();
                }
                return;
            }
            WindowEvent::CursorLeft { .. } => {
                let mut redraw = self.plot.win.clear_toolbar_hover_at(Instant::now());
                if self.plot.hover.take().is_some() {
                    redraw = true;
                }
                if redraw {
                    self.plot.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if self.plot_mouse_down() {
                    self.plot.win.request_redraw();
                    return;
                }
                let scale = self.plot_scale();
                let plot_r = self.plot_layout(self.plot.win.size.0, self.plot.win.size.1, scale).plot_r;
                if rect::contains(plot_r, self.plot.win.mouse) {
                    if self.traj.stride_input.is_some() {
                        self.commit_traj_stride();
                    }
                    self.plot.dragging = true;
                    self.traj.playing = false;
                    if let Some(i) = self.nearest_plot_point(18.0 * scale, true) {
                        self.select_step(i);
                    }
                } else {
                    return;
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                if self.plot.dragging {
                    self.plot.dragging = false;
                    return;
                }
                if !self.plot_mouse_up() {
                    return;
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.dismiss_error_on_key(&event.logical_key, event.repeat) {
                    return;
                }
                if self.handle_plot_stride_key(&event.logical_key) {
                    self.request_redraw_all();
                    return;
                }
                match event.logical_key.as_ref() {
                    Key::Named(NamedKey::ArrowLeft) => {
                        self.traj.playing = false;
                        self.step_by(-1);
                    }
                    Key::Named(NamedKey::ArrowRight) => {
                        self.traj.playing = false;
                        self.step_by(1);
                    }
                    Key::Character("[") => self.change_stride(-1),
                    Key::Character("]") => self.change_stride(1),
                    Key::Named(NamedKey::Home) => {
                        self.traj.playing = false;
                        self.select_step(0);
                    }
                    Key::Named(NamedKey::End) => {
                        if let Some(t) = &self.traj.trajectory {
                            let last = t.len().saturating_sub(1);
                            self.traj.playing = false;
                            self.select_step(last);
                        }
                    }
                    Key::Named(NamedKey::Space) => {
                        self.traj.playing = !self.traj.playing;
                        self.traj.next_frame = self.traj.playing.then(|| Instant::now() + Duration::from_millis(65));
                    }
                    Key::Character("u" | "U") => {
                        self.traj.energy_unit = self.traj.energy_unit.next();
                        let idx = self.traj.current_step;
                        self.select_step(idx);
                    }
                    Key::Character("c" | "C") => self.export_trajectory_csv(),
                    Key::Character("s" | "S") => self.export_trajectory_coordinates(),
                    Key::Named(NamedKey::Tab) => {
                        let delta = if self.input.mods.shift_key() { -1 } else { 1 };
                        self.plot.win.step_toolbar_focus(8, delta);
                    }
                    Key::Named(NamedKey::Enter) => {
                        let Some(idx) = self.plot.win.btn_focus else { return };
                        if !self.trigger_plot_button(idx) {
                            return;
                        }
                    }
                    Key::Character("t" | "T") | Key::Named(NamedKey::Escape) => {
                        self.plot.want = false;
                        self.traj.playing = false;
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
