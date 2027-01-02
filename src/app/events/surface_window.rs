//! Event handler for the Surfaces & Orbitals subwindow.

use crate::app::{App, SurfaceTab};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, NamedKey};

impl App {
    pub(super) fn handle_surface_event(&mut self, el: &ActiveEventLoop, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                if self.surf_win.drag.take() == Some(crate::app::SurfaceDrag::Iso) {
                    self.flush_pending_iso_rebuild();
                }
                self.surf_win.want = false;
                self.close_color_picker();
            }
            WindowEvent::Focused(false) => {
                if let Some(drag) = self.surf_win.drag.take() {
                    if drag == crate::app::SurfaceDrag::Iso {
                        self.flush_pending_iso_rebuild();
                    } else if drag == crate::app::SurfaceDrag::ListScroll {
                        crate::ui::VerticalScrollbar::mouse_up(&mut self.surf_win.scrollbar);
                    }
                    self.request_redraw_all();
                }
                return;
            }
            WindowEvent::RedrawRequested => return self.draw_surfaces(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                self.surf_win.win.request_redraw();
                return;
            }
            WindowEvent::ModifiersChanged(m) => {
                self.input.mods = m.state();
                return;
            }
            WindowEvent::DroppedFile(path) => {
                self.open(&path);
                if self.fields.has_any() {
                    self.surf_win.want = true;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.surf_win.win.mouse = (position.x as f32, position.y as f32);
                let dragging_3d = matches!(
                    self.surf_win.drag,
                    Some(
                        crate::app::SurfaceDrag::Iso
                            | crate::app::SurfaceDrag::Opacity
                            | crate::app::SurfaceDrag::Gloss
                            | crate::app::SurfaceDrag::OutlineWidth
                    )
                );
                if self.surface_mouse_move() {
                    if dragging_3d {
                        self.request_redraw_all();
                    } else {
                        self.surf_win.win.request_redraw();
                    }
                }
                return;
            }
            WindowEvent::CursorLeft { .. } => {
                let mut redraw = self.surf_win.win.clear_toolbar_hover_at(std::time::Instant::now());
                if self.surf_win.hover_field.take().is_some()
                    || self.surf_win.hover_mo.take().is_some()
                    || self.surf_win.hover_dens.take().is_some()
                {
                    redraw = true;
                }
                if redraw {
                    self.surf_win.win.request_redraw();
                }
                return;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => -y.round() as isize,
                    MouseScrollDelta::PixelDelta(p) => -(p.y / 24.0).round() as isize,
                };
                let visible = self.surface_visible_list_rows();
                match self.surf_win.tab {
                    SurfaceTab::Orbitals => {
                        let n = self.fields.filtered_mo_indices(self.surf_win.spin_filter).len();
                        let _ = crate::ui::VerticalScrollbar::apply_wheel(
                            &mut self.surf_win.mo_scroll,
                            steps,
                            n,
                            visible,
                        );
                    }
                    SurfaceTab::Densities => {
                        let n = self.fields.density_options().len();
                        let _ = crate::ui::VerticalScrollbar::apply_wheel(
                            &mut self.surf_win.dens_scroll,
                            steps,
                            n,
                            visible,
                        );
                    }
                    SurfaceTab::Fields => {
                        let n = self.fields.grids.len();
                        let _ = crate::ui::VerticalScrollbar::apply_wheel(
                            &mut self.surf_win.field_scroll,
                            steps,
                            n,
                            visible,
                        );
                    }
                }
                self.surf_win.win.request_redraw();
                return;
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !self.surface_mouse_down() {
                    return;
                }
                if self.surf_win.drag == Some(crate::app::SurfaceDrag::ListScroll) {
                    self.surf_win.win.request_redraw();
                    return;
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                let was_scroll = self.surf_win.drag == Some(crate::app::SurfaceDrag::ListScroll);
                if !self.surface_mouse_up() {
                    return;
                }
                if was_scroll {
                    self.surf_win.win.request_redraw();
                    return;
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if self.dismiss_error_on_key(&event.logical_key, event.repeat) {
                    return;
                }
                if self.handle_surface_input_key(&event.logical_key) {
                    self.request_redraw_all();
                    return;
                }
                match event.logical_key.as_ref() {
                    Key::Named(NamedKey::ArrowUp) => {
                        self.step_surface_list(-1);
                    }
                    Key::Named(NamedKey::ArrowDown) => {
                        self.step_surface_list(1);
                    }
                    Key::Named(NamedKey::Tab) => {
                        let delta = if self.input.mods.shift_key() { -1 } else { 1 };
                        let mask = self.surface_toolbar_enabled_mask();
                        if self
                            .surf_win
                            .win
                            .btn_focus
                            .is_some_and(|i| i >= mask.len())
                        {
                            self.surf_win.win.btn_focus = None;
                        }
                        self.surf_win.win.step_toolbar_focus_enabled(&mask, delta);
                    }
                    Key::Named(NamedKey::Enter) => {
                        let Some(idx) = self.surf_win.win.btn_focus else {
                            return;
                        };
                        if !self.trigger_surface_toolbar(idx) {
                            return;
                        }
                    }
                    Key::Character("1") => {
                        if !self.trigger_surface_toolbar(0) {
                            return;
                        }
                    }
                    Key::Character("2") => {
                        if !self.trigger_surface_toolbar(1) {
                            return;
                        }
                    }
                    Key::Character("3") => {
                        self.trigger_surface_toolbar(2);
                    }
                    Key::Character("l" | "L") => {
                        self.trigger_surface_toolbar(3);
                    }
                    Key::Character("+") => {
                        if !self.trigger_surface_toolbar(4) {
                            return;
                        }
                    }
                    Key::Character("e" | "E") => {
                        if !self.trigger_surface_toolbar(5) {
                            return;
                        }
                    }
                    Key::Character("k" | "K") => {
                        if !self.trigger_surface_toolbar(6) {
                            return;
                        }
                    }
                    Key::Character("s" | "S") => {
                        if !self.trigger_surface_toolbar(7) {
                            return;
                        }
                    }
                    Key::Named(NamedKey::Delete | NamedKey::Backspace)
                        if self.surf_win.tab == SurfaceTab::Fields =>
                    {
                        let Some(fi) = self.fields.selected_field else {
                            return;
                        };
                        if !self.remove_loaded_field(fi) {
                            return;
                        }
                    }
                    Key::Character("f" | "F") | Key::Named(NamedKey::Escape) => {
                        if self.surf_win.win.btn_focus.take().is_some() {
                            self.surf_win.win.tooltip.clear();
                        } else {
                            if self.surf_win.drag.take() == Some(crate::app::SurfaceDrag::Iso) {
                                self.flush_pending_iso_rebuild();
                            }
                            self.surf_win.want = false;
                        }
                    }
                    _ => return,
                }
            }
            _ => return,
        }
        self.sync_subwindows(el);
        self.request_redraw_all();
    }

    fn step_surface_list(&mut self, delta: isize) {
        let vis = self.surface_visible_list_rows();
        match self.surf_win.tab {
            SurfaceTab::Orbitals => {
                let filtered = self.fields.filtered_mo_indices(self.surf_win.spin_filter);
                if filtered.is_empty() {
                    return;
                }
                let cur_pos = self
                    .surf_win
                    .selected_mo
                    .and_then(|m| filtered.iter().position(|&i| i == m))
                    .unwrap_or(0);
                let next_pos = (cur_pos as isize + delta).clamp(0, (filtered.len() - 1) as isize) as usize;
                let mo_idx = filtered[next_pos];
                self.surf_win.selected_mo = Some(mo_idx);
                let max_scroll = filtered.len().saturating_sub(vis);
                self.surf_win.mo_scroll = self.surf_win.mo_scroll.min(max_scroll);
                if next_pos < self.surf_win.mo_scroll {
                    self.surf_win.mo_scroll = next_pos;
                } else if next_pos >= self.surf_win.mo_scroll + vis {
                    self.surf_win.mo_scroll = next_pos + 1 - vis;
                }
                self.fields.request_orbital(mo_idx, false, self.mol.origin);
            }
            SurfaceTab::Densities => {}
            SurfaceTab::Fields => {
                if self.fields.grids.is_empty() {
                    return;
                }
                let cur = self.fields.selected_field.unwrap_or(0);
                let next = (cur as isize + delta).clamp(0, (self.fields.grids.len() - 1) as isize) as usize;
                self.fields.selected_field = Some(next);
                let max_scroll = self.fields.grids.len().saturating_sub(vis);
                self.surf_win.field_scroll = self.surf_win.field_scroll.min(max_scroll);
                if next < self.surf_win.field_scroll {
                    self.surf_win.field_scroll = next;
                } else if next >= self.surf_win.field_scroll + vis {
                    self.surf_win.field_scroll = next + 1 - vis;
                }
                if let Some(si) = self.fields.selected_surface {
                    self.fields.switch_surface_to_field(si, next, self.mol.origin);
                }
            }
        }
    }
}
