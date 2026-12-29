//! Định tuyến sự kiện `winit::ApplicationHandler` tới từng cửa sổ và vòng lặp hoạt ảnh `about_to_wait`.

mod color_window;
mod export_window;
mod keymap;
mod main_window;
mod plot_window;
mod props_window;
mod render_window;
mod spectra_window;
mod surface_window;
mod uvvis_window;
mod vib_window;

use super::App;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Icon, Window, WindowId};

impl App {
    /// Đóng hộp thoại báo lỗi modal khi người dùng nhấn Enter/Esc/Space (trả về `true` nếu modal đang mở)
    pub(super) fn dismiss_error_on_key(&mut self, key: &Key) -> bool {
        if self.dialogs.error_prompt.is_none() {
            return false;
        }
        if matches!(
            key.as_ref(),
            Key::Named(NamedKey::Enter | NamedKey::Escape | NamedKey::Space)
        ) {
            self.dialogs.error_prompt = None;
            self.request_redraw_all();
        }
        true
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("CMD Viewer")
            .with_inner_size(LogicalSize::new(900, 700))
            // Icon trên thanh tiêu đề và thanh tác vụ (ảnh RGBA 64×64)
            .with_window_icon(
                Icon::from_rgba(include_bytes!("../../assets/icon.rgba").to_vec(), 64, 64).ok(),
            );
        let window = Arc::new(el.create_window(attrs).expect("failed to create window"));
        // First paint is always CPU (instant startup); GPU probe runs off-thread if enabled.
        self.backend.attach_window(&window);
        window.request_redraw();
        self.window = Some(window);
        self.start_gpu_probe_if_needed();
    }

    fn window_event(&mut self, el: &ActiveEventLoop, wid: WindowId, event: WindowEvent) {
        if self.plot.win.is(wid) {
            self.handle_plot_event(el, event);
            return;
        }
        if self.vib_win.win.is(wid) {
            self.handle_vib_event(el, event);
            return;
        }
        if self.spectra.win.is(wid) {
            self.handle_spectra_event(el, event);
            return;
        }
        if self.uvvis.win.is(wid) {
            self.handle_uvvis_event(el, event);
            return;
        }
        if self.props_win.win.is(wid) {
            self.handle_props_event(el, event);
            return;
        }
        if self.surf_win.win.is(wid) {
            self.handle_surface_event(el, event);
            return;
        }
        if self.render_win.win.is(wid) {
            self.handle_render_event(el, event);
            return;
        }
        if self.export_win.win.is(wid) {
            self.handle_export_event(el, event);
            return;
        }
        if self.color_win.win.is(wid) {
            self.handle_color_event(el, event);
            return;
        }
        self.handle_main_event(el, event);
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        let now = Instant::now();
        let mut next_wake: Option<Instant> = None;
        let mut schedule = |t: Instant| {
            next_wake = Some(match next_wake {
                Some(prev) => prev.min(t),
                None => t,
            });
        };

        if let Some(t) = self.poll_gpu_probe(now) {
            schedule(t);
        }
        if let Some(t) = self.poll_pub_export(now) {
            schedule(t);
        }
        let (_, pacer_wake) = self.tick_main_redraw_pacer(now);
        if let Some(t) = pacer_wake {
            schedule(t);
        }
        let (_, restore_wake) = self.tick_full_res_restore(now);
        if let Some(t) = restore_wake {
            schedule(t);
        }
        let (cam_moved, cam_wake) = self.tick_camera_transition(now);
        if cam_moved {
            if let Some(w) = &self.window {
                w.request_redraw();
            }
        }
        if let Some(t) = cam_wake {
            schedule(t);
        }
        let (_, refine_wake) = self.tick_gpu_refinement(now);
        if let Some(t) = refine_wake {
            schedule(t);
        }

        if self.tick_tooltip() {
            self.view.overlay_dirty = true;
            if let Some(w) = &self.window {
                w.request_redraw();
            }
        }
        if let Some(t) = self.view.tooltip.next_wake(now) {
            schedule(t);
        }
        if let Some(t) = self.view.sub_tooltip.next_wake(now) {
            schedule(t);
        }
        if self.plot.win.tooltip.tick_at(now) {
            self.plot.win.request_redraw();
        }
        if let Some(t) = self.plot.win.tooltip.next_wake(now) {
            schedule(t);
        }
        if self.vib_win.win.tooltip.tick_at(now) {
            self.vib_win.win.request_redraw();
        }
        if let Some(t) = self.vib_win.win.tooltip.next_wake(now) {
            schedule(t);
        }
        if self.spectra.win.tooltip.tick_at(now) {
            self.spectra.win.request_redraw();
        }
        if let Some(t) = self.spectra.win.tooltip.next_wake(now) {
            schedule(t);
        }
        if self.uvvis.win.tooltip.tick_at(now) {
            self.uvvis.win.request_redraw();
        }
        if let Some(t) = self.uvvis.win.tooltip.next_wake(now) {
            schedule(t);
        }
        if self.props_win.win.tooltip.tick_at(now) {
            self.props_win.win.request_redraw();
        }
        if let Some(t) = self.props_win.win.tooltip.next_wake(now) {
            schedule(t);
        }
        if self.surf_win.win.tooltip.tick_at(now) {
            self.surf_win.win.request_redraw();
        }
        if let Some(t) = self.surf_win.win.tooltip.next_wake(now) {
            schedule(t);
        }
        if self.render_win.win.tooltip.tick_at(now) {
            self.render_win.win.request_redraw();
        }
        if let Some(t) = self.render_win.win.tooltip.next_wake(now) {
            schedule(t);
        }
        if self.export_win.win.tooltip.tick_at(now) {
            self.export_win.win.request_redraw();
        }
        if let Some(t) = self.export_win.win.tooltip.next_wake(now) {
            schedule(t);
        }
        if self.color_win.win.tooltip.tick_at(now) {
            self.color_win.win.request_redraw();
        }
        if let Some(t) = self.color_win.win.tooltip.next_wake(now) {
            schedule(t);
        }
        if self.fields.active_job.is_some() {
            if let Some(msg) = self.fields.poll_job(self.mol.origin) {
                self.message = msg;
                self.request_redraw_all();
            } else {
                self.surf_win.win.request_redraw();
                schedule(now + Duration::from_millis(50));
            }
        }

        if self.vib.playing && self.vib.mode.is_some() && self.vib.vibrations.is_some() {
            let dt = self
                .vib
                .last_tick
                .map_or(0.0, |t| now.duration_since(t).as_secs_f32())
                .min(0.1);
            if dt >= 0.030 || self.vib.last_tick.is_none() {
                self.vib.last_tick = Some(now);
                self.vib.phase = (self.vib.phase + dt * std::f32::consts::TAU) % std::f32::consts::TAU;
                self.apply_vib_frame();
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            schedule(now + Duration::from_millis(33));
        } else if self.traj.playing {
            if let Some(traj) = &self.traj.trajectory {
                let n = traj.len();
                if n >= 2 {
                    let due = self.traj.next_frame.unwrap_or(now);
                    if now >= due {
                        let next = (self.traj.current_step + self.stride()) % n;
                        self.select_step(next);
                        let target = Instant::now() + Duration::from_millis(65);
                        self.traj.next_frame = Some(target);
                        self.request_redraw_all();
                        schedule(target);
                    } else {
                        schedule(due);
                    }
                } else {
                    self.traj.playing = false;
                }
            } else {
                self.traj.playing = false;
            }
        }

        if let Some(t) = next_wake {
            el.set_control_flow(ControlFlow::WaitUntil(t));
        } else {
            el.set_control_flow(ControlFlow::Wait);
        }
    }
}
