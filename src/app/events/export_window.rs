//! Event handler for the dedicated `Render Publication Image` subwindow.

use crate::app::App;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;

impl App {
    pub(super) fn handle_export_event(&mut self, el: &ActiveEventLoop, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.close_export_prompt();
                self.sync_subwindows(el);
                self.request_main_redraw_immediate();
                return;
            }
            WindowEvent::RedrawRequested => return self.draw_export_window(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.export_win.win.request_redraw();
                return;
            }
            WindowEvent::ModifiersChanged(m) => {
                self.input.mods = m.state();
                return;
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.export_win.win.mouse = (position.x as f32, position.y as f32);
                if self.export_mouse_move() {
                    self.export_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::CursorLeft { .. } => {
                if self
                    .export_win
                    .win
                    .clear_toolbar_hover_at(std::time::Instant::now())
                {
                    self.export_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !self.export_mouse_down() {
                    return;
                }
                if self.dialogs.export_prompt.is_none() {
                    self.sync_subwindows(el);
                    self.request_redraw_all();
                } else {
                    self.export_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                if self.export_mouse_up() {
                    self.export_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.dismiss_error_on_key(&event.logical_key, event.repeat) {
                    return;
                }
                if !self.handle_export_prompt_key(&event.logical_key) {
                    return;
                }
                if self.dialogs.export_prompt.is_none() {
                    self.sync_subwindows(el);
                    self.request_redraw_all();
                } else {
                    self.export_win.win.request_redraw();
                }
                return;
            }
            _ => return,
        }
    }
}
