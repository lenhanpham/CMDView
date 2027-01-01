//! `wgpu` instance, device, queue, surface configuration, and runtime error/device-lost handling.

use crate::app::settings;
use crate::gpu::block_on::block_on;
use crate::gpu::probe::{AdapterSummary, GpuTier};
use crate::platform;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use winit::window::Window;

/// Owned `wgpu` device, queue, and window swapchain state with crash-safe error tracking.
pub(crate) struct GpuContext {
    pub(crate) instance: wgpu::Instance,
    pub(crate) surface: wgpu::Surface<'static>,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) config: wgpu::SurfaceConfiguration,
    pub(crate) tier: GpuTier,
    pub(crate) adapter: AdapterSummary,
    pub(crate) adapter_info: wgpu::AdapterInfo,
    uncaptured_error: Arc<AtomicBool>,
    device_lost: Arc<AtomicBool>,
    last_error_msg: Arc<Mutex<Option<String>>>,
    first_present_done: bool,
    consecutive_surface_failures: u32,
}

/// Outcome of acquiring a swapchain texture for the current frame.
pub(crate) enum FrameAcquire {
    Ready(wgpu::SurfaceTexture),
    Skip,
    Fallback(String),
}

/// Tracks device-loss timestamps so one transient reset recovers while a second within 60 s falls back to CPU.
#[derive(Default)]
pub(crate) struct LossTracker {
    last_loss: Option<Instant>,
}

impl LossTracker {
    /// Record a device loss at `now`. Returns `true` if a silent re-init should be attempted,
    /// or `false` if this is the second loss within 60 s (must fall back to CPU).
    pub(crate) fn allow_reinit(&mut self, now: Instant) -> bool {
        if let Some(prev) = self.last_loss {
            if now.saturating_duration_since(prev) <= Duration::from_secs(60) {
                return false;
            }
        }
        self.last_loss = Some(now);
        true
    }
}



impl GpuContext {
    /// Initialize `wgpu` surface, adapter, device, and queue on the main thread.
    /// Writes `gpu-init.lock` before driver calls; the marker is removed after the first successful present.
    pub(crate) fn new(
        window: Arc<Window>,
        expected: &AdapterSummary,
        tier: GpuTier,
    ) -> Result<Self, String> {
        settings::write_crash_marker();

        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let mut desc = if std::env::var("WGPU_BACKEND")
            .ok()
            .is_some_and(|s| !s.trim().is_empty())
        {
            wgpu::InstanceDescriptor::new_without_display_handle_from_env()
        } else {
            let mut d = wgpu::InstanceDescriptor::new_without_display_handle();
            d.backends = expected.backend.to_wgpu();
            d
        };
        desc.flags = crate::gpu::safe_instance_flags();

        let instance = wgpu::Instance::new(desc);
        let surface = instance
            .create_surface(window)
            .map_err(|e| format!("Failed to create GPU surface: {e}"))?;

        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("No surface-compatible GPU adapter: {e}"))?;

        let adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let mut required_limits = match tier {
            GpuTier::TierA => crate::gpu::compute::device::compute_required_limits(&adapter_limits),
            GpuTier::TierB => {
                wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter_limits.clone())
            }
        };
        required_limits.max_texture_dimension_2d =
            required_limits.max_texture_dimension_2d.min(adapter_limits.max_texture_dimension_2d);
        let dx12_comp = (adapter_info.backend == wgpu::Backend::Dx12)
            .then(crate::gpu::resolve_dx12_compiler);
        let required_features = if tier == GpuTier::TierA {
            crate::gpu::compute::device::compute_optional_features(
                adapter.features(),
                adapter_info.backend,
                dx12_comp,
            )
            .0
        } else {
            wgpu::Features::empty()
        };

        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("CMDView GPU Device"),
            required_features,
            required_limits,
            ..Default::default()
        }))
        .map_err(|e| format!("Failed to create GPU device: {e}"))?;

        let uncaptured_error = Arc::new(AtomicBool::new(false));
        let device_lost = Arc::new(AtomicBool::new(false));
        let last_error_msg = Arc::new(Mutex::new(None));

        {
            let err_flag = uncaptured_error.clone();
            let err_msg = last_error_msg.clone();
            device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
                let msg = format!("wgpu uncaptured error: {error}");
                platform::log_error(&msg);
                if let Ok(mut guard) = err_msg.lock() {
                    *guard = Some(msg);
                }
                err_flag.store(true, Ordering::Release);
            }));
        }
        {
            let lost_flag = device_lost.clone();
            let lost_msg = last_error_msg.clone();
            device.set_device_lost_callback(move |reason, message| {
                let text = format!("GPU device lost ({reason:?}): {message}");
                platform::log_error(&text);
                if let Ok(mut guard) = lost_msg.lock() {
                    *guard = Some(text);
                }
                lost_flag.store(true, Ordering::Release);
            });
        }

        let caps = surface.get_capabilities(&adapter);
        if caps.formats.is_empty() {
            return Err("GPU surface reported no supported texture formats".into());
        }
        // Prefer non-sRGB formats so gamma-space UI compositing matches the CPU path exactly.
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::AutoVsync) {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::Fifo
        };
        let alpha_mode = caps
            .alpha_modes
            .iter()
            .copied()
            .find(|m| *m == wgpu::CompositeAlphaMode::Opaque)
            .unwrap_or(caps.alpha_modes[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width,
            height,
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        Ok(Self {
            instance,
            surface,
            device,
            queue,
            config,
            tier,
            adapter: expected.clone(),
            adapter_info,
            uncaptured_error,
            device_lost,
            last_error_msg,
            first_present_done: false,
            consecutive_surface_failures: 0,
        })
    }

    pub(crate) fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if self.config.width == width && self.config.height == height {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }

    pub(crate) fn has_uncaptured_error(&self) -> bool {
        self.uncaptured_error.load(Ordering::Acquire)
    }

    pub(crate) fn is_device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Acquire)
    }

    pub(crate) fn last_error(&self) -> Option<String> {
        self.last_error_msg.lock().ok().and_then(|g| g.clone())
    }

    /// Clone shared error and device-lost handles without replacing this context's callbacks.
    #[allow(dead_code)]
    pub(crate) fn error_handles(
        &self,
    ) -> (
        Arc<AtomicBool>,
        Arc<AtomicBool>,
        Arc<Mutex<Option<String>>>,
    ) {
        (
            self.uncaptured_error.clone(),
            self.device_lost.clone(),
            self.last_error_msg.clone(),
        )
    }

    /// Acquire the next presentable swapchain texture, automatically reconfiguring on Outdated/Lost.
    pub(crate) fn acquire_frame(&mut self, window: &Arc<Window>) -> FrameAcquire {
        if self.is_device_lost() {
            return FrameAcquire::Fallback(
                self.last_error().unwrap_or_else(|| "GPU device lost".into()),
            );
        }
        if self.has_uncaptured_error() {
            return FrameAcquire::Fallback(
                self.last_error()
                    .unwrap_or_else(|| "Uncaptured GPU validation/driver error".into()),
            );
        }
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return FrameAcquire::Skip;
        }
        self.resize(size.width, size.height);

        for attempt in 0..2 {
            match self.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(tex) => {
                    self.consecutive_surface_failures = 0;
                    return FrameAcquire::Ready(tex);
                }
                wgpu::CurrentSurfaceTexture::Suboptimal(tex) => {
                    self.surface.configure(&self.device, &self.config);
                    self.consecutive_surface_failures = 0;
                    return FrameAcquire::Ready(tex);
                }
                wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                    return FrameAcquire::Skip;
                }
                wgpu::CurrentSurfaceTexture::Outdated => {
                    self.surface.configure(&self.device, &self.config);
                }
                wgpu::CurrentSurfaceTexture::Lost => {
                    if attempt == 0 {
                        match self.instance.create_surface(window.clone()) {
                            Ok(new_surf) => {
                                self.surface = new_surf;
                                self.surface.configure(&self.device, &self.config);
                            }
                            Err(e) => {
                                return FrameAcquire::Fallback(format!(
                                    "Failed to recreate GPU surface: {e}"
                                ));
                            }
                        }
                    }
                }
                wgpu::CurrentSurfaceTexture::Validation => {
                    return FrameAcquire::Fallback("GPU surface validation error".into());
                }
            }
        }

        self.consecutive_surface_failures += 1;
        if self.consecutive_surface_failures >= 3 {
            FrameAcquire::Fallback("Repeated GPU surface acquisition failures".into())
        } else {
            FrameAcquire::Skip
        }
    }

    /// Clear the startup crash marker once the first frame presents cleanly.
    pub(crate) fn mark_present_succeeded(&mut self) {
        if !self.first_present_done {
            self.first_present_done = true;
            settings::clear_crash_marker();
        }
    }
}
