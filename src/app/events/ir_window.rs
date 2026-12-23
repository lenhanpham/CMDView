//! Xử lý sự kiện cho cửa sổ phổ hồng ngoại IR.

use crate::app::App;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, NamedKey};

impl App {
    pub(super) fn handle_ir_event(&mut self, el: &ActiveEventLoop, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.ir.want = false;
            }
            WindowEvent::RedrawRequested => return self.draw_ir(),
            WindowEvent::Resized(_) => {
                self.ir.win.request_redraw();
                return;
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.ir.win.mouse = (position.x as f32, position.y as f32);
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                if !self.click_ir() {
                    return;
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.dismiss_error_on_key(&event.logical_key) {
                    return;
                }
                match event.logical_key.as_ref() {
                    Key::Character("g" | "G") => self.ir.show_grid = !self.ir.show_grid,
                    Key::Character("s" | "S") => self.ir.show_sticks = !self.ir.show_sticks,
                    Key::Character("c" | "C") => self.export_vibrations_csv(),
                    Key::Character("p" | "P") => self.export_ir_png(),
                    Key::Named(NamedKey::Escape) => self.ir.want = false,
                    _ => return,
                }
            }
            _ => return,
        }
        self.sync_subwindows(el);
        self.request_redraw_all();
    }
}
