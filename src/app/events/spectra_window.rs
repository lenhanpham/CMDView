//! Xử lý sự kiện cho cửa sổ phổ dao động (IR / Raman).

use crate::app::App;
use crate::io::vibrations::SpectrumKind;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, NamedKey};

impl App {
    pub(super) fn handle_spectra_event(&mut self, el: &ActiveEventLoop, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.spectra.want = false;
            }
            WindowEvent::RedrawRequested => return self.draw_spectra(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.spectra.win.request_redraw();
                return;
            }
            WindowEvent::ModifiersChanged(m) => {
                self.input.mods = m.state();
                return;
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.spectra.win.mouse = (position.x as f32, position.y as f32);
                if self.update_spectra_toolbar_hover() {
                    self.spectra.win.request_redraw();
                }
                return;
            }
            WindowEvent::CursorLeft { .. } => {
                if self.spectra.win.clear_toolbar_hover_at(std::time::Instant::now()) {
                    self.spectra.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                if !self.click_spectra() {
                    return;
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.dismiss_error_on_key(&event.logical_key, event.repeat) {
                    return;
                }
                match event.logical_key.as_ref() {
                    Key::Character("i" | "I") => {
                        if !self.set_spectrum_kind(SpectrumKind::Ir) {
                            return;
                        }
                    }
                    Key::Character("r" | "R") => {
                        if !self.set_spectrum_kind(SpectrumKind::Raman) {
                            return;
                        }
                    }
                    Key::Character("g" | "G") => self.spectra.show_grid = !self.spectra.show_grid,
                    Key::Character("s" | "S") => self.spectra.show_sticks = !self.spectra.show_sticks,
                    Key::Character("c" | "C") => self.export_vibrations_csv(),
                    Key::Character("p" | "P") => self.export_spectrum_png(),
                    Key::Named(NamedKey::Tab) => {
                        let delta = if self.input.mods.shift_key() { -1 } else { 1 };
                        let mask = self.spectra_enabled_mask();
                        self.spectra.win.step_toolbar_focus_enabled(&mask, delta);
                    }
                    Key::Named(NamedKey::Enter) => {
                        let Some(idx) = self.spectra.win.btn_focus else { return };
                        if !self.trigger_spectra_button(idx) {
                            return;
                        }
                    }
                    Key::Named(NamedKey::Escape) => self.spectra.want = false,
                    _ => return,
                }
            }
            _ => return,
        }
        self.sync_subwindows(el);
        self.request_redraw_all();
    }
}
