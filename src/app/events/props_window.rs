//! Event handler for the Molecular Properties (`Analyse -> Properties`, shortcut `P`) subwindow.

use crate::app::App;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;

impl App {
    pub(super) fn handle_props_event(&mut self, el: &ActiveEventLoop, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.close_properties_window();
            }
            WindowEvent::RedrawRequested => return self.draw_properties(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.props_win.win.request_redraw();
                return;
            }
            WindowEvent::ModifiersChanged(m) => {
                self.input.mods = m.state();
                return;
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.props_win.win.mouse = (position.x as f32, position.y as f32);
                if self.props_mouse_move() {
                    self.props_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::CursorLeft { .. } => {
                let mut redraw = self
                    .props_win
                    .win
                    .clear_toolbar_hover_at(std::time::Instant::now());
                if self.props_win.hover_row.take().is_some() {
                    redraw = true;
                }
                if redraw {
                    self.props_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => -y.round() as isize,
                    MouseScrollDelta::PixelDelta(p) => -(p.y / 24.0).round() as isize,
                };
                let total = self.props_total_rows();
                let visible = self.props_visible_rows();
                if crate::ui::VerticalScrollbar::apply_wheel(
                    &mut self.props_win.scroll,
                    steps,
                    total,
                    visible,
                ) {
                    self.props_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !self.props_mouse_down() {
                    return;
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                if self.props_mouse_up() {
                    self.props_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.dismiss_error_on_key(&event.logical_key, event.repeat) {
                    return;
                }
                if !self.handle_props_key_action(&event.logical_key) {
                    return;
                }
            }
            _ => return,
        }
        self.sync_subwindows(el);
        self.request_redraw_all();
    }
}
