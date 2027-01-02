//! Event handler for the `Render & Camera` subwindow.

use crate::app::{App, RenderTab};
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, NamedKey};

impl App {
    pub(super) fn handle_render_event(&mut self, el: &ActiveEventLoop, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.render_win.want = false;
            }
            WindowEvent::RedrawRequested => return self.draw_render_window(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.render_win.win.request_redraw();
                return;
            }
            WindowEvent::ModifiersChanged(m) => {
                self.input.mods = m.state();
                return;
            }
            WindowEvent::DroppedFile(path) => {
                self.open(&path);
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.render_win.win.mouse = (position.x as f32, position.y as f32);
                let dragging = self.render_win.drag.is_some();
                if self.render_mouse_move() {
                    if dragging {
                        self.request_redraw_all();
                    } else {
                        self.render_win.win.request_redraw();
                    }
                }
                return;
            }
            WindowEvent::CursorLeft { .. } => {
                if self.render_win.win.clear_toolbar_hover_at(std::time::Instant::now()) {
                    self.render_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !self.render_mouse_down() {
                    return;
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                if !self.render_mouse_up() {
                    return;
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                if self.render_mouse_wheel(steps) {
                    self.render_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.dismiss_error_on_key(&event.logical_key, event.repeat) {
                    return;
                }
                if !self.handle_render_key(&event.logical_key) {
                    return;
                }
            }
            _ => return,
        }
        self.sync_subwindows(el);
        self.request_redraw_all();
    }

    pub(in crate::app) fn handle_render_key(&mut self, key: &Key) -> bool {
        match key.as_ref() {
            Key::Named(NamedKey::Tab) => {
                let (w, h) = self.render_win.win.size;
                let scale = self.render_win.win.scale();
                let layout = self.render_layout(w, h, scale);
                let mask: Vec<bool> = layout.controls.iter().map(|c| c.enabled).collect();
                let delta = if self.input.mods.shift_key() { -1 } else { 1 };
                self.render_win.win.step_toolbar_focus_enabled(&mask, delta);
                self.render_win.win.request_redraw();
                return false;
            }
            Key::Named(NamedKey::Enter) => {
                let Some(idx) = self.render_win.win.btn_focus else {
                    return false;
                };
                let (w, h) = self.render_win.win.size;
                let scale = self.render_win.win.scale();
                let layout = self.render_layout(w, h, scale);
                let Some(ctrl) = layout.controls.get(idx) else {
                    return false;
                };
                if !ctrl.enabled || !self.trigger_render_action(ctrl.action) {
                    return false;
                }
                if matches!(
                    ctrl.action,
                    crate::app::render_view::RenderAction::ResetGpuCompute
                ) {
                    self.render_win.win.btn_focus = None;
                    self.render_win.win.tooltip.clear();
                }
            }
            Key::Character("1") => {
                self.trigger_render_action(crate::app::render_view::RenderAction::Tab(RenderTab::Renderer));
            }
            Key::Character("2") => {
                self.trigger_render_action(crate::app::render_view::RenderAction::Tab(RenderTab::Materials));
            }
            Key::Character("3") => {
                self.trigger_render_action(crate::app::render_view::RenderAction::Tab(RenderTab::Lighting));
            }
            Key::Character("4") => {
                self.trigger_render_action(crate::app::render_view::RenderAction::Tab(RenderTab::Effects));
            }
            Key::Character("5") => {
                self.trigger_render_action(crate::app::render_view::RenderAction::Tab(RenderTab::Camera));
            }
            Key::Character("6") => {
                self.trigger_render_action(crate::app::render_view::RenderAction::Tab(RenderTab::Compute));
            }
            Key::Character("q" | "Q") => self.cycle_quality_preset(),
            Key::Character("c" | "C") => self.toggle_projection(),
            Key::Character(",")
                if self.input.mods.control_key() && !self.input.mods.alt_key() =>
            {
                self.render_win.win.btn_focus = None;
                self.render_win.win.tooltip.clear();
                self.render_win.want = false;
            }
            Key::Character("g" | "G") => {
                if !self.render_win.tab.is_visual() {
                    self.set_render_tab(self.render_win.last_visual_tab);
                } else {
                    self.render_win.win.btn_focus = None;
                    self.render_win.win.tooltip.clear();
                    self.render_win.want = false;
                }
            }
            Key::Named(NamedKey::Escape) => {
                if self.render_win.win.btn_focus.take().is_some() {
                    self.render_win.win.tooltip.clear();
                    self.render_win.win.request_redraw();
                    return false;
                }
                self.render_win.want = false;
            }
            _ => return false,
        }
        true
    }
}
