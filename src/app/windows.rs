//! Quản lý cửa sổ phụ (`SubWindow`), vẽ cửa sổ chính và đồng bộ vòng đời các cửa sổ.

use super::App;
use crate::io::trajectory::Program;
use crate::render::{Buffers, Canvas};
use crate::ui::{
    rect,
    widgets::{draw_button_state, draw_tooltip_box, layout_toolbar_tooltip, ToolbarButton},
    TooltipState,
};
use std::num::NonZeroU32;
use std::rc::Rc;
use std::time::Instant;
use winit::dpi::LogicalSize;
use winit::event_loop::ActiveEventLoop;
use winit::window::{Icon, Window, WindowId};

/// Trạng thái và bề mặt vẽ dùng chung cho mọi cửa sổ phụ (Trajectory, Vibrations, Spectra).
pub(crate) struct SubWindow {
    pub(crate) window: Option<Rc<Window>>,
    pub(crate) surface: Option<softbuffer::Surface<Rc<Window>, Rc<Window>>>,
    pub(crate) mouse: (f32, f32),
    pub(crate) size: (i32, i32),
    pub(crate) btn_hover: Option<usize>,
    pub(crate) btn_focus: Option<usize>,
    pub(crate) tooltip: TooltipState,
}

impl SubWindow {
    pub(crate) fn new(default_size: (i32, i32)) -> Self {
        Self {
            window: None,
            surface: None,
            mouse: (0.0, 0.0),
            size: default_size,
            btn_hover: None,
            btn_focus: None,
            tooltip: TooltipState::default(),
        }
    }

    /// Cập nhật trạng thái hover và tooltip (kèm vùng cầu nối tránh nhấp nháy) cho thanh công cụ cửa sổ phụ.
    pub(crate) fn update_toolbar_hover_at(&mut self, btns: &[ToolbarButton<'_>], now: Instant) -> bool {
        let pt = self.mouse;
        let direct = btns.iter().position(|b| rect::contains(b.rect, pt));
        let mut changed = false;
        if direct.is_some() && self.btn_focus.take().is_some() {
            changed = true;
        }
        let scale = self.scale();
        let (cw, ch) = self.size;
        let effective = direct.or_else(|| {
            let idx = self.tooltip.active_row()?;
            let btn = btns.get(idx)?;
            if cw <= 0 || ch <= 0 {
                return None;
            }
            let (tip_r, _) = layout_toolbar_tooltip(btn.rect, &btn.tooltip, cw, ch, scale);
            if rect::contains(tip_r, pt) {
                return Some(idx);
            }
            let x0 = btn.rect.0.min(tip_r.0);
            let x1 = (btn.rect.0 + btn.rect.2).max(tip_r.0 + tip_r.2);
            let y0 = btn.rect.1.min(tip_r.1);
            let y1 = (btn.rect.1 + btn.rect.3).max(tip_r.1 + tip_r.3);
            rect::contains((x0, y0, x1 - x0, y1 - y0), pt).then_some(idx)
        });
        if effective != self.btn_hover {
            self.btn_hover = effective;
            changed = true;
        }
        let target = self.btn_hover.or(self.btn_focus);
        if self.tooltip.set_target_at(target, now, false) {
            changed = true;
        }
        changed
    }

    pub(crate) fn clear_toolbar_hover_at(&mut self, now: Instant) -> bool {
        let mut changed = self.btn_hover.take().is_some();
        let target = self.btn_focus;
        if self.tooltip.set_target_at(target, now, false) {
            changed = true;
        }
        changed
    }

    pub(crate) fn step_toolbar_focus(&mut self, count: usize, delta: isize) -> bool {
        if count == 0 {
            return false;
        }
        let n = count as isize;
        let next = match self.btn_focus {
            None => if delta >= 0 { 0 } else { (n - 1) as usize },
            Some(cur) => ((cur as isize + delta).rem_euclid(n)) as usize,
        };
        self.btn_focus = Some(next);
        self.btn_hover = None;
        self.tooltip.set_target_at(Some(next), Instant::now(), true);
        true
    }

    pub(crate) fn step_toolbar_focus_enabled(&mut self, enabled: &[bool], delta: isize) -> bool {
        let count = enabled.len();
        if count == 0 || !enabled.iter().any(|&e| e) {
            return false;
        }
        let n = count as isize;
        let step = if delta >= 0 { 1isize } else { -1isize };
        let mut cur = match self.btn_focus {
            None => if step > 0 { -1isize } else { n },
            Some(i) => i as isize,
        };
        for _ in 0..count {
            cur = (cur + step).rem_euclid(n);
            let idx = cur as usize;
            if enabled[idx] {
                self.btn_focus = Some(idx);
                self.btn_hover = None;
                self.tooltip.set_target_at(Some(idx), Instant::now(), true);
                return true;
            }
        }
        false
    }

    pub(crate) fn paint_toolbar(&self, canvas: &mut Canvas, btns: &[ToolbarButton<'_>], scale: f32) {
        for (i, b) in btns.iter().enumerate() {
            let hovered = b.enabled && (self.btn_hover == Some(i) || self.btn_focus == Some(i));
            draw_button_state(canvas, b.rect, b.label, b.active, hovered, b.enabled, scale);
        }
    }

    pub(crate) fn paint_toolbar_tooltip(&self, canvas: &mut Canvas, btns: &[ToolbarButton<'_>], scale: f32) {
        if let Some((idx, opacity)) = self.tooltip.render_state_at(Instant::now()) {
            if let Some(b) = btns.get(idx) {
                let (tip_r, lines) = layout_toolbar_tooltip(b.rect, &b.tooltip, canvas.w, canvas.h, scale);
                draw_tooltip_box(canvas, tip_r, &b.tooltip, &lines, opacity, scale);
            }
        }
    }

    pub(crate) fn is(&self, wid: WindowId) -> bool {
        self.window.as_ref().is_some_and(|w| w.id() == wid)
    }

    pub(crate) fn scale(&self) -> f32 {
        self.window
            .as_ref()
            .map_or(1.0, |w| w.scale_factor())
            .max(1.0) as f32
    }

    pub(crate) fn request_redraw(&self) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }

    pub(crate) fn set_title(&self, title: &str) {
        if let Some(w) = &self.window {
            w.set_title(title);
        }
    }

    pub(crate) fn ensure_open(&mut self, el: &ActiveEventLoop, title: &str, size: (u32, u32)) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(title)
            .with_inner_size(LogicalSize::new(size.0, size.1))
            .with_window_icon(
                Icon::from_rgba(include_bytes!("../../assets/icon.rgba").to_vec(), 64, 64).ok(),
            );
        if let Ok(win) = el.create_window(attrs) {
            let win = Rc::new(win);
            if let Ok(ctx) = softbuffer::Context::new(win.clone()) {
                if let Ok(surf) = softbuffer::Surface::new(&ctx, win.clone()) {
                    self.surface = Some(surf);
                    win.request_redraw();
                    self.window = Some(win);
                }
            }
        }
    }

    pub(crate) fn close(&mut self) -> bool {
        let was_open = self.window.is_some();
        self.surface = None;
        self.window = None;
        self.btn_hover = None;
        self.btn_focus = None;
        self.tooltip.clear();
        was_open
    }

    pub(crate) fn render_into(
        window: Option<&Rc<Window>>,
        surface: &mut softbuffer::Surface<Rc<Window>, Rc<Window>>,
        paint: impl FnOnce(&mut Canvas, f32),
    ) -> Option<(i32, i32)> {
        let win = window?;
        let size = win.inner_size();
        let (w, h) = (NonZeroU32::new(size.width)?, NonZeroU32::new(size.height)?);
        surface.resize(w, h).expect("failed to resize subwindow surface");
        let mut buffer = surface.buffer_mut().expect("failed to acquire subwindow buffer");
        buffer.fill(0xffffff);
        let mut buf = Buffers::default();
        let scale = win.scale_factor().max(1.0) as f32;
        let mut canvas = Canvas {
            px: &mut buffer,
            buf: &mut buf,
            w: w.get() as i32,
            h: h.get() as i32,
        };
        paint(&mut canvas, scale);
        buffer.present().expect("failed to present subwindow buffer");
        Some((w.get() as i32, h.get() as i32))
    }
}

impl App {
    /// Target interval between paced interactive main-window redraws (tracks monitor refresh, default 60 Hz).
    pub(crate) fn main_frame_interval(&self) -> std::time::Duration {
        let mhz = self
            .window
            .as_ref()
            .and_then(|w| w.current_monitor())
            .and_then(|m| m.refresh_rate_millihertz())
            .filter(|&hz| (24_000..=480_000).contains(&hz));
        match mhz {
            Some(hz) => std::time::Duration::from_secs_f64(1000.0 / hz as f64),
            None => std::time::Duration::from_micros(16_667),
        }
    }

    pub(crate) fn renderer_status_line(&self) -> String {
        self.view
            .active_renderer_status
            .clone()
            .unwrap_or_else(|| self.backend.status_line(&self.renderer_reason))
    }

    /// Spawn the non-blocking background GPU probe if configured (`Auto` or `Gpu`).
    pub(crate) fn start_gpu_probe_if_needed(&mut self) {
        #[cfg(not(feature = "gpu"))]
        {
            self.renderer_reason = "Built without GPU feature".into();
        }
        #[cfg(feature = "gpu")]
        {
            use crate::app::settings::{self, RendererPreference};
            use crate::gpu::probe::PendingGpuProbe;
            use crate::platform;

            if self.renderer_pref == RendererPreference::Cpu {
                self.renderer_reason = "User selected CPU".into();
                return;
            }
            let crash_marker = settings::has_crash_marker();
            if crash_marker && self.renderer_pref != RendererPreference::Gpu {
                self.renderer_reason =
                    "Disabled after previous GPU driver crash (choose GPU to retry)".into();
                self.message =
                    "GPU disabled after a previous driver crash — using CPU renderer".into();
                self.view.overlay_dirty = true;
                return;
            }
            let allow_sw = settings::env_allow_software_gpu();
            let remote = platform::is_remote_session();
            if remote && self.renderer_pref == RendererPreference::Auto && !allow_sw {
                self.renderer_reason = "Remote display session (auto CPU)".into();
                return;
            }
            self.gpu_probe = Some(PendingGpuProbe::spawn(
                self.renderer_pref,
                crash_marker,
                remote,
                allow_sw,
                std::time::Duration::from_secs(3),
            ));
        }
    }

    /// Poll the background GPU probe from `about_to_wait`. Returns a `WaitUntil` wake time while still probing.
    pub(crate) fn poll_gpu_probe(&mut self, now: Instant) -> Option<Instant> {
        #[cfg(not(feature = "gpu"))]
        {
            let _ = now;
            None
        }
        #[cfg(feature = "gpu")]
        {
            let decision = {
                let probe = self.gpu_probe.as_ref()?;
                match probe.poll(now) {
                    Some(d) => d,
                    None => return Some(probe.next_wake(now)),
                }
            };
            self.gpu_probe = None;
            match decision {
                crate::gpu::probe::Decision::UseCpu { reason } => {
                    self.renderer_reason = reason;
                    self.view.overlay_dirty = true;
                    if self.view.show_info {
                        self.request_main_redraw_immediate();
                    }
                }
                crate::gpu::probe::Decision::UseGpu { tier, adapter } => {
                    self.activate_gpu(&adapter, tier);
                }
            }
            None
        }
    }

    /// Hot-switch the main window from CPU to GPU (main thread only; drops `softbuffer` before swapchain creation).
    #[cfg(feature = "gpu")]
    pub(crate) fn activate_gpu(
        &mut self,
        adapter: &crate::gpu::probe::AdapterSummary,
        tier: crate::gpu::probe::GpuTier,
    ) {
        let Some(window) = self.window.clone() else {
            return;
        };
        self.backend.detach_window();
        match crate::render::gpu::GpuBackend::new(window.clone(), adapter, tier) {
            Ok(gpu) => {
                #[cfg(feature = "gpu")]
                if tier == crate::gpu::probe::GpuTier::TierA {
                    self.fields
                        .compute
                        .set_unavailable_next_gen("initializing GPU compute...".into());
                }
                self.backend = super::render_backend::RenderBackend::Gpu(Box::new(gpu));
                self.gpu_last_adapter = Some((adapter.clone(), tier));
                self.renderer_reason.clear();
                self.cancel_dynamic_res();
                self.refresh_compute_source();
                self.view.overlay_dirty = true;
                self.request_main_redraw_immediate();
            }
            Err(err) => {
                // Clean Rust error (not a driver segfault): remove crash marker and restore CPU surface.
                super::settings::clear_crash_marker();
                crate::platform::log_error(&err);
                self.switch_to_cpu(err);
            }
        }
    }

    /// Hot-switch the main window back to the pure-CPU `softbuffer` renderer cleanly.
    #[allow(dead_code)]
    pub(crate) fn switch_to_cpu(&mut self, reason: String) {
        #[cfg(feature = "gpu")]
        if self
            .fields
            .compute
            .current_device()
            .is_some_and(|d| d.shared_with_renderer)
        {
            self.fields
                .compute
                .set_unavailable_next_gen("switching compute source...".into());
        }
        self.backend = super::render_backend::RenderBackend::default();
        if let Some(window) = self.window.clone() {
            self.backend.attach_window(&window);
        }
        self.renderer_reason = reason;
        self.refresh_compute_source();
        self.view.overlay_dirty = true;
        self.request_main_redraw_immediate();
    }

    /// Reconcile `self.fields.compute` with the current preference, renderer tier, crash lock,
    /// and wavefunction state. Headless GPU devices are opened only once a wavefunction is loaded.
    pub(crate) fn refresh_compute_source(&mut self) {
        use super::compute_slot::{decide_compute_source, ComputeSource};

        self.fields.compute_pref = self.compute_pref;
        self.fields
            .sync_compute_settings(self.settings.cpu_threads, self.settings.screening);

        #[cfg(feature = "gpu")]
        {
            self.poll_compute_init();
        }
        let renderer_tier_a = self.backend.is_tier_a();
        let source = decide_compute_source(
            self.compute_pref,
            renderer_tier_a,
            cfg!(feature = "gpu"),
            self.compute_crash_locked,
        );
        match source {
            ComputeSource::Cpu(reason) => {
                self.fields
                    .compute
                    .set_unavailable_next_gen(reason.to_string());
            }
            ComputeSource::SharedRenderer => {
                #[cfg(feature = "gpu")]
                {
                    if let Some(dev) = self
                        .fields
                        .compute
                        .current_device()
                        .filter(|d| d.shared_with_renderer && !d.has_failed())
                    {
                        if self.fields.wavefunction.is_some() {
                            dev.maybe_precompile_esp_kernels(true);
                        }
                        return;
                    }
                    let shared = match &self.backend {
                        super::render_backend::RenderBackend::Gpu(gpu)
                            if gpu.ctx.tier == crate::gpu::probe::GpuTier::TierA =>
                        {
                            Some((&gpu.ctx, gpu.ctx.adapter.name.clone()))
                        }
                        _ => None,
                    };
                    if let Some((ctx, name)) = shared {
                        #[cfg(test)]
                        let probe_guard =
                            ComputeProbeGuard::acquire(self.test_compute_marker_path.as_deref());
                        #[cfg(not(test))]
                        let probe_guard = ComputeProbeGuard::acquire();
                        let dev =
                            crate::gpu::compute::device::ComputeDevice::from_context(ctx, name);
                        let res = crate::gpu::compute::validate::run_compute_smoke_test(&dev);
                        drop(probe_guard);
                        match res {
                            Ok(()) => {
                                if self.fields.wavefunction.is_some() {
                                    dev.maybe_precompile_esp_kernels(true);
                                }
                                self.fields.compute.set_ready_next_gen(dev);
                            }
                            Err(err) if dev.has_failed() => {
                                crate::platform::log_error(&format!(
                                    "Shared GPU compute smoke test hit device failure: {err}"
                                ));
                                self.handle_gpu_runtime_fallback(err);
                            }
                            Err(err) => {
                                crate::platform::log_error(&format!(
                                    "Shared GPU compute smoke test failed: {err}"
                                ));
                                self.fields.compute.set_unavailable_next_gen(err);
                            }
                        }
                    } else {
                        self.fields
                            .compute
                            .set_unavailable_next_gen("shared Tier-A renderer unavailable".into());
                    }
                }
            }
            ComputeSource::Headless => {
                #[cfg(feature = "gpu")]
                {
                    if self.compute_headless_disabled {
                        return;
                    }
                    if let Some(dev) = self
                        .fields
                        .compute
                        .current_device()
                        .filter(|d| !d.shared_with_renderer && !d.has_failed())
                    {
                        if self.fields.wavefunction.is_some() {
                            dev.maybe_precompile_esp_kernels(true);
                        }
                        return;
                    }
                    if self.fields.wavefunction.is_none() {
                        self.fields
                            .compute
                            .set_unavailable_next_gen("no wavefunction loaded".into());
                        return;
                    }
                    self.spawn_headless_compute();
                }
            }
        }
    }

    #[cfg(feature = "gpu")]
    fn spawn_headless_compute(&mut self) {
        if let Some(inflight_gen) = self.compute_headless_inflight {
            if self.fields.compute.generation() != inflight_gen {
                self.fields.compute.set_pending_next_gen();
            }
            return;
        }
        let slot = self.fields.compute.clone();
        let gen_id = slot.set_pending_next_gen();
        let allow_sw = super::settings::env_allow_software_gpu();
        let (tx, rx) = std::sync::mpsc::channel();
        self.compute_headless_inflight = Some(gen_id);
        self.compute_init_rx = Some((gen_id, rx));
        #[cfg(test)]
        let marker_path = self.test_compute_marker_path.clone();

        std::thread::spawn(move || {
            #[cfg(test)]
            let probe_guard = ComputeProbeGuard::acquire(marker_path.as_deref());
            #[cfg(not(test))]
            let probe_guard = ComputeProbeGuard::acquire();
            let res = crate::gpu::compute::device::ComputeDevice::open_headless(allow_sw).and_then(
                |dev| {
                    crate::gpu::compute::validate::run_compute_smoke_test(&dev)?;
                    Ok(dev)
                },
            );
            drop(probe_guard);
            match res {
                Ok(dev) => {
                    if slot.set_ready_if_gen(gen_id, std::sync::Arc::clone(&dev)) {
                        dev.maybe_precompile_esp_kernels(true);
                    }
                }
                Err(err) => {
                    if slot.set_unavailable_if_gen(gen_id, err.clone()) {
                        crate::platform::log_error(&format!(
                            "Headless GPU compute init fallback to CPU: {err}"
                        ));
                    }
                }
            }
            let _ = tx.send(gen_id);
        });
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn compute_init_pending(&self) -> bool {
        self.compute_headless_inflight.is_some()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn poll_compute_init(&mut self) -> bool {
        use std::sync::mpsc::TryRecvError;

        let (inflight_gen, done_gen) = {
            let Some((inflight_gen, rx)) = self.compute_init_rx.as_ref() else {
                return false;
            };
            match rx.try_recv() {
                Ok(g) => (*inflight_gen, Some(g)),
                Err(TryRecvError::Disconnected) => (*inflight_gen, None),
                Err(TryRecvError::Empty) => return false,
            }
        };
        self.compute_init_rx = None;
        self.compute_headless_inflight = None;
        if done_gen.is_none() {
            let _ = self.fields.compute.set_unavailable_if_gen(
                inflight_gen,
                "GPU compute init thread terminated unexpectedly".into(),
            );
            #[cfg(test)]
            let locked = self
                .test_compute_marker_path
                .as_deref()
                .is_some_and(std::path::Path::exists);
            #[cfg(not(test))]
            let locked = super::settings::has_compute_marker();
            self.compute_crash_locked = locked;
        }
        if inflight_gen != self.fields.compute.generation() {
            self.refresh_compute_source();
        }
        true
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn handle_compute_failure(&mut self, failure: super::fields::ComputeFailure) {
        use super::compute_slot::{decide_compute_source, ComputeSource};
        use std::sync::Arc;

        let is_current = self
            .fields
            .compute
            .current_device()
            .is_some_and(|cur| Arc::ptr_eq(&cur, &failure.device));
        if !is_current {
            return;
        }
        if failure.device.shared_with_renderer {
            self.handle_gpu_runtime_fallback(failure.reason);
        } else if self.compute_headless_loss.allow_reinit(Instant::now()) {
            crate::platform::log_error(&format!(
                "Headless GPU compute failed, retrying once: {}",
                failure.reason
            ));
            self.fields
                .compute
                .set_unavailable_next_gen("re-initializing GPU compute...".into());
            let source = decide_compute_source(
                self.compute_pref,
                self.backend.is_tier_a(),
                cfg!(feature = "gpu"),
                self.compute_crash_locked,
            );
            if source == ComputeSource::Headless && self.fields.wavefunction.is_some() {
                self.spawn_headless_compute();
            }
        } else {
            crate::platform::log_error(&format!(
                "Headless GPU compute disabled after repeated failures: {}",
                failure.reason
            ));
            self.compute_headless_disabled = true;
            self.fields.compute.set_unavailable_next_gen(format!(
                "disabled after repeated GPU compute errors: {}",
                failure.reason
            ));
        }
        self.view.overlay_dirty = true;
        if self.view.show_info {
            self.request_main_redraw_immediate();
        }
    }

    /// Request an immediate redraw of the main 3D window only (does not repaint subwindows).
    pub(crate) fn request_main_redraw_immediate(&mut self) {
        self.view.pending_main_redraw = false;
        self.view.overlay_dirty = true;
        self.reset_gpu_refinement();
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }

    /// Request a refresh-rate paced redraw of the main 3D window only; coalesces rapid camera events.
    pub(crate) fn request_main_redraw_paced(&mut self, now: Instant) -> bool {
        self.reset_gpu_refinement();
        let interval = self.main_frame_interval();
        let ready = self
            .view
            .last_draw_start
            .is_none_or(|t| now.saturating_duration_since(t) >= interval);
        if ready {
            self.view.pending_main_redraw = false;
            if let Some(w) = &self.window {
                w.request_redraw();
            }
            true
        } else {
            self.view.pending_main_redraw = true;
            false
        }
    }

    /// Advance the main-window frame pacer in `about_to_wait`.
    /// Returns `(redraw_requested, next_wake)` so callers can schedule `WaitUntil` without busy-polling.
    pub(crate) fn tick_main_redraw_pacer(&mut self, now: Instant) -> (bool, Option<Instant>) {
        if !self.view.pending_main_redraw {
            return (false, None);
        }
        let interval = self.main_frame_interval();
        let due = self.view.last_draw_start.map_or(now, |t| t + interval);
        if now >= due {
            self.view.pending_main_redraw = false;
            if let Some(w) = &self.window {
                w.request_redraw();
            }
            (true, None)
        } else {
            (false, Some(due))
        }
    }

    pub(crate) fn has_active_visible_surfaces(&self) -> bool {
        !self.surfaces_hidden_by_motion()
            && self
                .fields
                .surfaces
                .iter()
                .any(|s| s.visible && !s.meshes.is_empty())
    }

    pub(crate) fn cpu_idle_ssaa_eligible(&self) -> bool {
        let size_ok = if let Some(w) = &self.window {
            let sz = w.inner_size();
            (sz.width as usize).saturating_mul(sz.height as usize)
                <= super::render_backend::CPU_IDLE_SSAA_MAX_PIXELS
        } else {
            let (lw, lh) = self.view.last_size;
            lw <= 0
                || lh <= 0
                || (lw as usize).saturating_mul(lh as usize)
                    <= super::render_backend::CPU_IDLE_SSAA_MAX_PIXELS
        };
        !self.backend.is_gpu()
            && size_ok
            && self.render_settings.quality != crate::render::material::QualityPreset::Performance
            && self.view.full_res_frame_ms <= 75.0
    }

    /// Choose an interactive dynamic-resolution divisor (`1`, `2`, or `3`) based on recent full-res frame time.
    /// Keeps visible 3D orbital/surface rotation at native `1x` up to `42 ms` (`div=2` up to `95 ms`).
    pub(crate) fn begin_interactive_camera_motion(&mut self, now: Instant) {
        let (t_div2, t_div3) = if self.has_active_visible_surfaces() {
            (42.0, 95.0)
        } else {
            (16.0, 60.0)
        };
        let div = if self.view.full_res_frame_ms > t_div3 {
            3
        } else if self.view.full_res_frame_ms > t_div2 {
            2
        } else {
            1
        };
        self.view.interactive_div = div;
        if div > 1 {
            self.view.full_res_due = Some(now + std::time::Duration::from_millis(120));
        } else {
            self.view.full_res_due = None;
        }
    }

    /// Cancel interactive dynamic resolution so the next frame renders at full resolution immediately.
    pub(crate) fn cancel_dynamic_res(&mut self) {
        self.view.interactive_div = 1;
        self.view.full_res_due = None;
    }

    /// Handle monitor DPI scale-factor transitions on the main 3D window:
    /// rescale physical-pixel `view.pan`, clear stale hover/dynamic-res state, and dirty overlays.
    pub(crate) fn on_main_scale_factor_changed(&mut self, new_scale: f64) {
        if !(new_scale.is_finite() && new_scale > 0.0) {
            return;
        }
        let prev = self
            .view
            .last_scale_factor
            .or_else(|| self.window.as_ref().map(|w| w.scale_factor()))
            .filter(|s| s.is_finite() && *s > 0.0);
        if let Some(old_scale) = prev
            && (new_scale - old_scale).abs() > 1e-6
        {
            let ratio = (new_scale / old_scale) as f32;
            self.view.pan.0 *= ratio;
            self.view.pan.1 *= ratio;
        }
        self.view.last_scale_factor = Some(new_scale);
        self.view.menu_hover = None;
        self.view.sub_hover = None;
        self.view.fly_hover = None;
        self.view.overlay_dirty = true;
        self.cancel_dynamic_res();
        self.reset_gpu_refinement();
        self.backend.invalidate_cpu_ssaa_cache();
        if self.dialogs.export_prompt.is_some() {
            self.export_win.cached_bounds = None;
            self.export_win.win.request_redraw();
        }
    }

    /// Schedule full-resolution restore 120 ms after interactive drag ends (if currently downscaled).
    pub(crate) fn schedule_full_res_restore(&mut self, now: Instant) {
        if self.view.interactive_div > 1 {
            self.view.full_res_due = Some(now + std::time::Duration::from_millis(120));
        }
    }

    /// Advance the 120 ms full-resolution restore timer in `about_to_wait`.
    pub(crate) fn tick_full_res_restore(&mut self, now: Instant) -> (bool, Option<Instant>) {
        let Some(due) = self.view.full_res_due else {
            return (false, None);
        };
        if now >= due {
            self.view.interactive_div = 1;
            self.view.full_res_due = None;
            self.request_main_redraw_immediate();
            (true, None)
        } else {
            (false, Some(due))
        }
    }

    /// Schedule idle progressive AA refinement after an interactive drag ends (Tier-A GPU RGSS/Halton,
    /// or one-shot `2x2` CPU supersampling 90 ms after motion stops).
    pub(crate) fn schedule_gpu_refinement_idle(&mut self, now: Instant) {
        if self.traj.playing
            || self.vib.playing
            || self.input.drag.is_some()
            || self.view.cam_transition.is_some()
            || self.view.pending_main_redraw
        {
            return;
        }
        if self.backend.is_tier_a() {
            let target = self.render_settings.quality.refinement_samples();
            if target == 0 {
                return;
            }
            if self.view.refine_samples_done == 0 {
                self.view.refine_samples_done = 1;
            }
            if self.view.refine_samples_done < target {
                self.view.refine_due = Some(now + std::time::Duration::from_millis(35));
            }
        } else if self.cpu_idle_ssaa_eligible()
            && self.view.interactive_div <= 1
            && !self.backend.has_valid_cpu_ssaa_cache()
        {
            self.view.refine_samples_done = 1;
            self.view.refine_due = Some(now + std::time::Duration::from_millis(90));
        }
    }

    /// Advance idle AA refinement in `about_to_wait` (0% idle CPU immediately after convergence).
    pub(crate) fn tick_gpu_refinement(&mut self, now: Instant) -> (bool, Option<Instant>) {
        let Some(due) = self.view.refine_due else {
            return (false, None);
        };
        let is_tier_a = self.backend.is_tier_a();
        let is_cpu_ssaa = self.cpu_idle_ssaa_eligible();
        if (!is_tier_a && !is_cpu_ssaa)
            || self.traj.playing
            || self.vib.playing
            || self.input.drag.is_some()
            || self.view.cam_transition.is_some()
            || self.view.pending_main_redraw
        {
            self.view.refine_due = None;
            return (false, None);
        }
        if is_tier_a {
            let target = self.render_settings.quality.refinement_samples();
            if self.view.refine_samples_done >= target || target == 0 {
                self.view.refine_due = None;
                return (false, None);
            }
        } else if self.backend.has_valid_cpu_ssaa_cache() || self.view.interactive_div > 1 {
            self.view.refine_due = None;
            return (false, None);
        }
        if now >= due {
            self.view.refine_due = None;
            self.view.refine_step_pending = true;
            if let Some(w) = &self.window {
                w.request_redraw();
            }
            (true, None)
        } else {
            (false, Some(due))
        }
    }

    /// Determine `(is_refine_step, sample_index, sample_count)` for the upcoming main-window draw.
    pub(crate) fn begin_frame_samples(&mut self) -> (bool, u32, u32) {
        let is_refine_step = std::mem::take(&mut self.view.refine_step_pending);
        if !self.backend.is_gpu() {
            if is_refine_step && self.cpu_idle_ssaa_eligible() && self.view.interactive_div <= 1 {
                return (true, 0, 4);
            }
            if !self.backend.has_valid_cpu_ssaa_cache() {
                self.view.refine_samples_done = 0;
                self.view.refine_due = None;
            }
            return (false, 0, 1);
        }
        let target_spp = self.render_settings.quality.refinement_samples();
        if is_refine_step {
            let start = self.view.refine_samples_done;
            let remaining = target_spp.saturating_sub(start).max(1);
            let batch = if self.view.full_res_frame_ms <= 22.0 {
                4
            } else if self.view.full_res_frame_ms <= 40.0 {
                2
            } else {
                1
            };
            (true, start, batch.min(remaining))
        } else {
            self.view.refine_samples_done = 0;
            self.view.refine_due = None;
            let interactive_spp = if self.backend.is_tier_a()
                && target_spp >= 5
                && !self.view.gpu_interactive_1x
            {
                5
            } else {
                1
            };
            (false, 0, interactive_spp)
        }
    }

    /// Update post-draw AA convergence state and schedule next idle wakeup (or clear to `None` for 0% idle CPU).
    pub(crate) fn finish_frame_refinement(
        &mut self,
        eff_div: i32,
        is_refine_step: bool,
        sample_index: u32,
        sample_count: u32,
        now: Instant,
    ) {
        let target_spp = self.render_settings.quality.refinement_samples();
        if self.backend.is_tier_a() {
            let done = sample_index + sample_count;
            self.view.refine_samples_done = done;
            if !self.traj.playing
                && !self.vib.playing
                && self.input.drag.is_none()
                && self.view.cam_transition.is_none()
                && done < target_spp
            {
                let delay_ms = if !is_refine_step { 35 } else { 16 };
                self.view.refine_due = Some(now + std::time::Duration::from_millis(delay_ms));
            } else {
                self.view.refine_due = None;
            }
            if self.render_win.want && (!is_refine_step || done >= target_spp || done % 4 == 0) {
                self.render_win.win.request_redraw();
            }
        } else if self.cpu_idle_ssaa_eligible() {
            if self.backend.has_valid_cpu_ssaa_cache() {
                self.view.refine_samples_done = 4;
                self.view.refine_due = None;
            } else if is_refine_step {
                self.view.refine_due = None;
            } else if eff_div <= 1
                && !self.traj.playing
                && !self.vib.playing
                && self.input.drag.is_none()
                && self.view.cam_transition.is_none()
            {
                self.view.refine_samples_done = 1;
                self.view.refine_due = Some(now + std::time::Duration::from_millis(90));
            } else {
                self.view.refine_due = None;
            }
        } else {
            self.view.refine_due = None;
        }
    }

    pub(crate) fn draw(&mut self) {
        let Some(window) = self.window.clone() else {
            return;
        };
        let t0 = Instant::now();
        self.view.last_draw_start = Some(t0);
        self.view.pending_main_redraw = false;
        let div = self.view.interactive_div;
        let (is_refine_step, sample_index, sample_count) = self.begin_frame_samples();
        let size = window.inner_size();
        if size.width > 0 && size.height > 0 {
            let (wi, hi) = (size.width as i32, size.height as i32);
            let scale = self.scale();
            let eff_div = if self.backend.is_gpu() { 1 } else { div };
            match self.draw_window_via_backend(
                &window,
                wi,
                hi,
                scale,
                eff_div,
                sample_index,
                sample_count,
            ) {
                super::render_backend::DrawOutcome::Presented(elapsed_ms) => {
                    self.note_error_modal_presented();
                    if eff_div <= 1 && !is_refine_step && !self.backend.has_valid_cpu_ssaa_cache() {
                        self.view.full_res_frame_ms = elapsed_ms;
                    }
                    // Adaptive interactive AA & GPU frame-time watchdog
                    if self.backend.is_gpu() && !is_refine_step {
                        if sample_count > 1 && elapsed_ms > 28.0 {
                            self.view.gpu_slow_frames = self.view.gpu_slow_frames.saturating_add(1);
                            if self.view.gpu_slow_frames >= 2 {
                                self.view.gpu_slow_frames = 0;
                                self.view.gpu_interactive_1x = true;
                            }
                        } else if elapsed_ms > 50.0 {
                            self.view.gpu_slow_frames = self.view.gpu_slow_frames.saturating_add(1);
                            if self.view.gpu_slow_frames >= 12 {
                                self.view.gpu_slow_frames = 0;
                                if let Some(lower) = lower_quality(self.render_settings.quality) {
                                    self.render_settings.quality = lower;
                                    self.message = format!(
                                        "Auto-adjusted render quality to {} for smoother interaction",
                                        lower.label()
                                    );
                                    self.render_win.win.request_redraw();
                                }
                            }
                        } else if elapsed_ms <= 24.0 {
                            self.view.gpu_slow_frames = 0;
                        }
                    }
                    self.finish_frame_refinement(
                        eff_div,
                        is_refine_step,
                        sample_index,
                        sample_count,
                        Instant::now(),
                    );
                }
                super::render_backend::DrawOutcome::Skipped => {
                    self.note_error_modal_draw_skipped(Instant::now());
                }
                #[cfg(feature = "gpu")]
                super::render_backend::DrawOutcome::Fallback(reason) => {
                    self.handle_gpu_runtime_fallback(reason);
                }
            }
        }
        // Ensure playback always yields after rendering so OS input/window events are never starved
        if self.traj.playing {
            let min_next = Instant::now() + std::time::Duration::from_millis(16);
            if self.traj.next_frame.is_none_or(|t| t < min_next) {
                self.traj.next_frame = Some(min_next);
            }
        }
        let info = if self.input.pick.is_empty() { self.message.clone() } else { self.measure() };
        window.set_title(&format!("CMDView | {info}"));
    }

    pub(crate) fn scale(&self) -> f32 {
        self.window.as_ref().map_or(1.0, |x| x.scale_factor()).max(1.0) as f32
    }

    pub(crate) fn sync_subwindows(&mut self, el: &ActiveEventLoop) {
        if self.plot.want && self.traj.trajectory.is_some() {
            let title = match &self.traj.trajectory {
                Some(t) if matches!(t.program, Program::Dcd | Program::Xtc | Program::Xyz | Program::Pdb | Program::Gro | Program::Xdatcar) => {
                    let kind = match t.program {
                        Program::Dcd => "DCD",
                        Program::Xtc => "XTC",
                        Program::Xyz => "XYZ",
                        Program::Pdb => "PDB",
                        Program::Gro => "GRO",
                        Program::Xdatcar => "XDATCAR",
                        _ => "Trajectory",
                    };
                    let rtag = t.range.filter(|r| r.is_sliced()).map_or_else(String::new, |r| {
                        format!(" [{}..={}, step {}]", r.start_frame, r.stop_frame, r.interval)
                    });
                    format!("CMDView — {kind} Trajectory ({} atoms, {} frames{rtag})", t.natom, t.len())
                }
                _ => "CMDView — Energy Evolution".to_string(),
            };
            self.plot.win.ensure_open(el, &title, (720, 420));
        } else if self.plot.win.close() {
            self.traj.playing = false;
        }

        if self.vib_win.want && self.vib.vibrations.is_some() {
            self.vib_win.win
                .ensure_open(el, "CMDView — Vibrational Frequencies", (540, 520));
        } else if self.vib_win.win.close() {
            self.stop_vibration_and_restore();
            self.spectra.want = false;
        }

        if self.spectra.want && self.vib.vibrations.is_some() {
            let title = self.spectra_window_title();
            self.spectra.win.ensure_open(el, title, (700, 420));
        } else {
            self.spectra.win.close();
        }

        if self.uvvis.want && self.uvvis.spectrum.is_some() {
            let title = self.uvvis_window_title();
            self.uvvis.win.ensure_open(el, &title, (780, 560));
        } else {
            self.uvvis.win.close();
        }

        if self.props_win.want && self.props_win.data.is_some() {
            let title = self.properties_window_title();
            self.props_win.win.ensure_open(el, &title, (660, 520));
        } else {
            self.props_win.win.close();
            self.props_win.scrollbar = crate::ui::ScrollbarState::default();
            self.props_win.hover_row = None;
        }

        if self.surf_win.want {
            let title = self.surface_window_title();
            self.surf_win.win.ensure_open(el, &title, (840, 620));
        } else {
            self.surf_win.win.close();
        }

        if self.render_win.want {
            if self.render_win.win.window.is_none() {
                self.render_win
                    .win
                    .ensure_open(el, "CMDView — Settings", (520, 560));
                if let Some(window) = &self.render_win.win.window {
                    window.set_min_inner_size(Some(LogicalSize::new(
                        1,
                        super::render_view::SETTINGS_MIN_HEIGHT,
                    )));
                }
            }
        } else {
            self.render_win.win.close();
            self.render_win.scrollbar = crate::ui::ScrollbarState::default();
        }

        if self.dialogs.export_prompt.is_some() {
            self.export_win
                .win
                .ensure_open(el, "CMDView — Render Publication Image", (460, 276));
        } else {
            self.export_win.win.close();
        }

        if self.color_win.target.is_some() && self.surf_win.want && self.fields.has_any() {
            let title = self.color_picker_title();
            self.color_win.win.ensure_open(el, title, (280, 326));
        } else {
            self.color_win.win.close();
            if !self.surf_win.want || !self.fields.has_any() {
                self.color_win.target = None;
            }
        }
    }

    #[cfg(feature = "gpu")]
    fn handle_gpu_runtime_fallback(&mut self, reason: String) {
        let now = Instant::now();
        // Drop broken GPU context before attempting re-init or CPU re-attach.
        if self
            .fields
            .compute
            .current_device()
            .is_some_and(|d| d.shared_with_renderer)
        {
            self.fields
                .compute
                .set_unavailable_next_gen("re-initializing GPU compute...".into());
        }
        self.backend = super::render_backend::RenderBackend::default();
        if self.gpu_loss_tracker.allow_reinit(now) {
            if let (Some(window), Some((adapter, tier))) =
                (self.window.clone(), self.gpu_last_adapter.clone())
            {
                if let Ok(gpu) = crate::render::gpu::GpuBackend::new(window, &adapter, tier) {
                    self.backend = super::render_backend::RenderBackend::Gpu(Box::new(gpu));
                    self.refresh_compute_source();
                    self.view.overlay_dirty = true;
                    self.request_main_redraw_immediate();
                    return;
                }
                super::settings::clear_crash_marker();
            }
        }
        self.message = format!("Switched to CPU renderer ({reason})");
        self.switch_to_cpu(reason);
    }

    pub(crate) fn request_redraw_all(&mut self) {
        self.view.pending_main_redraw = false;
        self.view.overlay_dirty = true;
        self.cancel_dynamic_res();
        self.reset_gpu_refinement();
        if let Some(w) = &self.window {
            w.request_redraw();
        }
        self.plot.win.request_redraw();
        self.vib_win.win.request_redraw();
        self.spectra.win.request_redraw();
        self.uvvis.win.request_redraw();
        self.props_win.win.request_redraw();
        self.surf_win.win.request_redraw();
        self.render_win.win.request_redraw();
        if self.dialogs.export_prompt.is_some() {
            self.export_win.cached_bounds = None;
            self.export_win.win.request_redraw();
        }
        self.color_win.win.request_redraw();
    }
}

fn lower_quality(q: crate::render::material::QualityPreset) -> Option<crate::render::material::QualityPreset> {
    use crate::render::material::QualityPreset;
    match q {
        QualityPreset::Ultra => Some(QualityPreset::High),
        QualityPreset::High => Some(QualityPreset::Balanced),
        QualityPreset::Balanced => Some(QualityPreset::Performance),
        QualityPreset::Performance => None,
    }
}

#[cfg(feature = "gpu")]
static ACTIVE_COMPUTE_PROBES: std::sync::Mutex<usize> = std::sync::Mutex::new(0);

#[cfg(feature = "gpu")]
struct ComputeProbeGuard {
    #[cfg(test)]
    isolated_path: Option<std::path::PathBuf>,
}

#[cfg(feature = "gpu")]
impl ComputeProbeGuard {
    #[cfg(not(test))]
    fn acquire() -> Self {
        let mut count = ACTIVE_COMPUTE_PROBES
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if *count == 0 {
            super::settings::write_compute_marker();
        }
        *count += 1;
        Self {}
    }

    #[cfg(test)]
    fn acquire(isolated_path: Option<&std::path::Path>) -> Self {
        if let Some(path) = isolated_path {
            super::settings::write_compute_marker_at(path);
            return Self {
                isolated_path: Some(path.to_path_buf()),
            };
        }
        let mut count = ACTIVE_COMPUTE_PROBES
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if *count == 0 {
            super::settings::write_compute_marker();
        }
        *count += 1;
        Self {
            isolated_path: None,
        }
    }
}

#[cfg(feature = "gpu")]
impl Drop for ComputeProbeGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        #[cfg(test)]
        if let Some(path) = &self.isolated_path {
            super::settings::clear_compute_marker_at(path);
            return;
        }
        let mut count = ACTIVE_COMPUTE_PROBES
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        if *count == 0 {
            super::settings::clear_compute_marker();
        }
    }
}
