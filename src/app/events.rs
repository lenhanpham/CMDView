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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoopProxy};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Icon, Window, WindowId};

const PROGRESS_WAKE_INTERVAL_MS: u64 = 100;

/// Target window classification for incoming `winit` `WindowEvent`s.
///
/// Closed subwindows whose `WindowId` still has trailing OS events queued classify as `Orphan`
/// rather than falling through to `Main` (where `CloseRequested` exits the entire application).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RoutedWindow {
    Plot,
    Vib,
    Spectra,
    UvVis,
    Props,
    Surface,
    Render,
    Export,
    Color,
    Main,
    Orphan,
}

/// Background-worker events sent through `EventLoopProxy` to wake the main event loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UserEvent {
    ComputeProgress,
    ComputeDone,
    SurfaceBuilt,
}

/// Lock-free throttle gate ensuring progress wakeups are spaced by at least 100 ms while never
/// suppressing the very first progress update at elapsed `0 ms`.
pub(crate) fn try_claim_progress_slot(last_ms_tag: &AtomicU64, elapsed_ms: u64) -> bool {
    let now_tag = elapsed_ms.saturating_add(1);
    let mut prev = last_ms_tag.load(Ordering::Acquire);
    loop {
        if prev != 0 && now_tag < prev.saturating_add(PROGRESS_WAKE_INTERVAL_MS) {
            return false;
        }
        match last_ms_tag.compare_exchange_weak(
            prev,
            now_tag,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return true,
            Err(actual) => prev = actual,
        }
    }
}

/// Cross-thread waker backed by `EventLoopProxy<UserEvent>`.
///
/// Progress notifications are throttled to `>= 100 ms`; completion events wake immediately.
#[derive(Clone)]
pub(crate) struct Waker {
    proxy: EventLoopProxy<UserEvent>,
    origin: Instant,
    /// Monotonic ms since `origin` offset by `+1` (`0` means no progress event has been sent yet).
    last_progress_ms: Arc<AtomicU64>,
}

impl Waker {
    pub(crate) fn new(proxy: EventLoopProxy<UserEvent>) -> Self {
        Self {
            proxy,
            origin: Instant::now(),
            last_progress_ms: Arc::new(AtomicU64::new(0)),
        }
    }

    pub(crate) fn wake_progress(&self) {
        let elapsed_ms = self.origin.elapsed().as_millis().min(u64::MAX as u128) as u64;
        if try_claim_progress_slot(&self.last_progress_ms, elapsed_ms) {
            let _ = self.proxy.send_event(UserEvent::ComputeProgress);
        }
    }

    pub(crate) fn wake_compute_done(&self) {
        let _ = self.proxy.send_event(UserEvent::ComputeDone);
    }

    pub(crate) fn wake_surface_built(&self) {
        let _ = self.proxy.send_event(UserEvent::SurfaceBuilt);
    }

    pub(crate) fn progress_callback(&self) -> Arc<dyn Fn() + Send + Sync> {
        let w = self.clone();
        Arc::new(move || w.wake_progress())
    }
}

impl App {
    /// Classify which open window (if any) owns `wid`.
    pub(crate) fn route_window(&self, wid: WindowId) -> RoutedWindow {
        if self.plot.win.is(wid) {
            RoutedWindow::Plot
        } else if self.vib_win.win.is(wid) {
            RoutedWindow::Vib
        } else if self.spectra.win.is(wid) {
            RoutedWindow::Spectra
        } else if self.uvvis.win.is(wid) {
            RoutedWindow::UvVis
        } else if self.props_win.win.is(wid) {
            RoutedWindow::Props
        } else if self.surf_win.win.is(wid) {
            RoutedWindow::Surface
        } else if self.render_win.win.is(wid) {
            RoutedWindow::Render
        } else if self.export_win.win.is(wid) {
            RoutedWindow::Export
        } else if self.color_win.win.is(wid) {
            RoutedWindow::Color
        } else if self.window.as_ref().is_some_and(|w| w.id() == wid) {
            RoutedWindow::Main
        } else {
            RoutedWindow::Orphan
        }
    }

    /// Attach the event-loop waker so compute jobs and surface builds wake the UI directly.
    pub(crate) fn set_waker(&mut self, waker: Waker) {
        self.fields.set_waker(Some(waker));
    }

    /// Periodic timer deadline for background compute jobs or surface builds.
    /// Always `None` because workers wake the event loop via `EventLoopProxy`.
    pub(crate) fn job_wake_deadline(&self) -> Option<Instant> {
        None
    }

    /// Poll completed surface builds and the active compute job without losing redraw signals
    /// if `poll_job` internally installs a surface build while the compute job is still pending.
    pub(crate) fn poll_compute_and_surfaces(&mut self) -> bool {
        let mut redraw = self.fields.poll_surface_builds();
        if self.fields.active_job.is_some()
            && let Some(msg) = self.fields.poll_job(self.mol.origin)
        {
            self.message = msg;
            redraw = true;
        }
        if self.fields.poll_surface_builds() {
            redraw = true;
        }
        if self.fields.take_surface_redraw() {
            redraw = true;
        }
        if redraw {
            self.reset_gpu_refinement();
        }
        redraw
    }

    /// Đóng hộp thoại báo lỗi modal khi người dùng nhấn Enter/Esc/Space (trả về `true` nếu modal đang mở)
    pub(super) fn dismiss_error_on_key(&mut self, key: &Key, repeat: bool) -> bool {
        if self.dialogs.error_prompt.is_none() {
            return false;
        }
        if self.window.is_some()
            && self
                .dialogs
                .error_prompt
                .as_ref()
                .is_some_and(|p| !p.presented)
        {
            self.note_error_modal_draw_skipped(Instant::now());
            return true;
        }
        if !repeat
            && self.error_modal_ready_for_dismiss(false)
            && matches!(
                key.as_ref(),
                Key::Named(NamedKey::Enter | NamedKey::Escape | NamedKey::Space)
            )
        {
            self.dialogs.error_prompt = None;
            self.view.overlay_dirty = true;
            self.request_redraw_all();
        }
        true
    }
}

impl ApplicationHandler<UserEvent> for App {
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
        self.view.last_scale_factor = Some(window.scale_factor());
        self.backend.attach_window(&window);
        window.request_redraw();
        self.window = Some(window);
        self.start_gpu_probe_if_needed();
    }

    fn window_event(&mut self, el: &ActiveEventLoop, wid: WindowId, event: WindowEvent) {
        match self.route_window(wid) {
            RoutedWindow::Plot => self.handle_plot_event(el, event),
            RoutedWindow::Vib => self.handle_vib_event(el, event),
            RoutedWindow::Spectra => self.handle_spectra_event(el, event),
            RoutedWindow::UvVis => self.handle_uvvis_event(el, event),
            RoutedWindow::Props => self.handle_props_event(el, event),
            RoutedWindow::Surface => self.handle_surface_event(el, event),
            RoutedWindow::Render => self.handle_render_event(el, event),
            RoutedWindow::Export => self.handle_export_event(el, event),
            RoutedWindow::Color => self.handle_color_event(el, event),
            RoutedWindow::Main => self.handle_main_event(el, event),
            RoutedWindow::Orphan => {}
        }
    }

    fn user_event(&mut self, _el: &ActiveEventLoop, event: UserEvent) {
        match event {
            UserEvent::ComputeProgress => {
                let redraw_surfaces = self.poll_compute_and_surfaces();
                #[cfg(feature = "gpu")]
                if let Some(failure) = self.fields.take_compute_failure() {
                    self.handle_compute_failure(failure);
                }
                if redraw_surfaces {
                    self.request_redraw_all();
                } else if self.fields.active_job.is_some() {
                    self.surf_win.win.request_redraw();
                }
            }
            UserEvent::ComputeDone => {
                let redraw_surfaces = self.poll_compute_and_surfaces();
                #[cfg(feature = "gpu")]
                if let Some(failure) = self.fields.take_compute_failure() {
                    self.handle_compute_failure(failure);
                }
                if redraw_surfaces {
                    self.request_redraw_all();
                }
            }
            UserEvent::SurfaceBuilt => {
                if self.fields.poll_surface_builds() || self.fields.take_surface_redraw() {
                    self.request_redraw_all();
                }
            }
        }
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
        let (_, modal_wake) = self.tick_unpresented_error_modal(now);
        if let Some(t) = modal_wake {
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
        if self.poll_compute_and_surfaces() {
            self.request_redraw_all();
        }
        if let Some(t) = self.job_wake_deadline() {
            schedule(t);
        }
        #[cfg(feature = "gpu")]
        if let Some(failure) = self.fields.take_compute_failure() {
            self.handle_compute_failure(failure);
        }
        #[cfg(feature = "gpu")]
        if self.poll_compute_init() {
            self.view.overlay_dirty = true;
            self.request_redraw_all();
        } else if self.compute_init_pending() {
            schedule(now + Duration::from_millis(50));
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
        if let Some(t) = self.view.fly_tooltip.next_wake(now) {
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
