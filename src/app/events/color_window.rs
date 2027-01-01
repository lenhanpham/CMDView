//! Event handler for the continuous HSV Color Picker subwindow.

use crate::app::App;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;

impl App {
    pub(super) fn handle_color_event(&mut self, el: &ActiveEventLoop, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.close_color_picker();
                self.sync_subwindows(el);
                self.surf_win.win.request_redraw();
                return;
            }
            WindowEvent::RedrawRequested => return self.draw_color_picker(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.color_win.win.request_redraw();
                return;
            }
            WindowEvent::ModifiersChanged(m) => {
                self.input.mods = m.state();
                return;
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.color_win.win.mouse = (position.x as f32, position.y as f32);
                let (changed, color_updated) = self.color_picker_mouse_move();
                if color_updated {
                    self.request_redraw_all();
                } else if changed {
                    self.color_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::CursorLeft { .. } => {
                if self
                    .color_win
                    .win
                    .clear_toolbar_hover_at(std::time::Instant::now())
                {
                    self.color_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !self.color_picker_mouse_down() {
                    return;
                }
                if self.color_win.target.is_none() {
                    self.sync_subwindows(el);
                }
                self.request_redraw_all();
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                if self.color_picker_mouse_up() {
                    self.color_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.dismiss_error_on_key(&event.logical_key, event.repeat) {
                    return;
                }
                if !self.handle_color_picker_key(&event.logical_key) {
                    return;
                }
                if self.color_win.target.is_none() {
                    self.sync_subwindows(el);
                    self.request_redraw_all();
                } else {
                    self.color_win.win.request_redraw();
                }
                return;
            }
            _ => return,
        }
    }
}
