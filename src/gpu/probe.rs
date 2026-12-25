//! Non-blocking GPU hardware probe and pure, unit-testable CPU/GPU fallback policy.

use crate::app::settings::RendererPreference;
use crate::gpu::block_on::block_on;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

/// Capability tier of an accepted GPU adapter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GpuTier {
    /// Compute + storage buffers + `Rgba16Float` render targets + >= 8192 textures.
    TierA,
    /// Raster-only / downlevel backend (>= 4096 textures; no compute/path-tracing/SSAO).
    TierB,
}

impl GpuTier {
    pub(crate) fn label(self) -> &'static str {
        match self {
            GpuTier::TierA => "Tier A",
            GpuTier::TierB => "Tier B",
        }
    }
}

/// Simplified hardware classification independent of `wgpu` types for unit tests.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AdapterKind {
    DiscreteGpu,
    IntegratedGpu,
    VirtualGpu,
    Cpu,
    Other,
}

/// Selected graphics API backend.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ApiBackend {
    Dx12,
    Metal,
    Vulkan,
    Gl,
    Other,
}

impl ApiBackend {
    pub(crate) fn label(self) -> &'static str {
        match self {
            ApiBackend::Dx12 => "DX12",
            ApiBackend::Metal => "Metal",
            ApiBackend::Vulkan => "Vulkan",
            ApiBackend::Gl => "OpenGL",
            ApiBackend::Other => "Other",
        }
    }

    pub(crate) fn to_wgpu(self) -> wgpu::Backends {
        match self {
            ApiBackend::Dx12 => wgpu::Backends::DX12,
            ApiBackend::Metal => wgpu::Backends::METAL,
            ApiBackend::Vulkan => wgpu::Backends::VULKAN,
            ApiBackend::Gl => wgpu::Backends::GL,
            ApiBackend::Other => wgpu::Backends::all(),
        }
    }

    fn from_wgpu(b: wgpu::Backend) -> Self {
        match b {
            wgpu::Backend::Dx12 => ApiBackend::Dx12,
            wgpu::Backend::Metal => ApiBackend::Metal,
            wgpu::Backend::Vulkan => ApiBackend::Vulkan,
            wgpu::Backend::Gl => ApiBackend::Gl,
            _ => ApiBackend::Other,
        }
    }
}

/// Probe metadata describing one discovered adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AdapterSummary {
    pub(crate) name: String,
    pub(crate) driver: String,
    pub(crate) backend: ApiBackend,
    pub(crate) kind: AdapterKind,
    pub(crate) max_texture_dimension_2d: u32,
    pub(crate) max_storage_buffers_per_shader_stage: u32,
    pub(crate) has_compute: bool,
    pub(crate) supports_rgba16f_render: bool,
}

/// Pure inputs to the renderer selection policy (`decide`).
#[derive(Clone, Debug)]
pub(crate) struct ProbeInputs {
    pub(crate) preference: RendererPreference,
    pub(crate) crash_marker: bool,
    pub(crate) remote_session: bool,
    pub(crate) allow_software_gpu: bool,
    pub(crate) timed_out: bool,
    pub(crate) adapter: Option<AdapterSummary>,
}

/// Final renderer selection decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    UseGpu {
        tier: GpuTier,
        adapter: AdapterSummary,
    },
    UseCpu {
        reason: String,
    },
}

/// Detect well-known software rasterizers and paravirtual VM drivers by name/driver string.
pub(crate) fn is_software_adapter_name(name: &str, driver: &str) -> bool {
    let hay = format!("{} {}", name.to_ascii_lowercase(), driver.to_ascii_lowercase());
    const SOFTWARE_MARKERS: [&str; 10] = [
        "llvmpipe",
        "lavapipe",
        "softpipe",
        "swiftshader",
        "microsoft basic render driver",
        "warp",
        "svga3d",
        "vmware",
        "virgl",
        "paravirtual",
    ];
    SOFTWARE_MARKERS.iter().any(|m| hay.contains(m))
}

/// Classify an adapter's capability tier (`None` means unsupported / reject).
pub(crate) fn classify_tier(a: &AdapterSummary) -> Option<GpuTier> {
    if a.max_texture_dimension_2d < 4096 {
        return None;
    }
    if a.has_compute
        && a.max_storage_buffers_per_shader_stage >= 4
        && a.max_texture_dimension_2d >= 8192
        && a.supports_rgba16f_render
    {
        Some(GpuTier::TierA)
    } else {
        Some(GpuTier::TierB)
    }
}

/// Pure renderer selection state machine (unit-tested with no GPU hardware required).
pub(crate) fn decide(inputs: &ProbeInputs) -> Decision {
    if inputs.preference == RendererPreference::Cpu {
        return Decision::UseCpu {
            reason: "User selected CPU".into(),
        };
    }
    if inputs.crash_marker && inputs.preference != RendererPreference::Gpu {
        return Decision::UseCpu {
            reason: "Disabled after previous GPU driver crash".into(),
        };
    }
    if inputs.remote_session
        && inputs.preference == RendererPreference::Auto
        && !inputs.allow_software_gpu
    {
        return Decision::UseCpu {
            reason: "Remote display session (auto CPU)".into(),
        };
    }
    if inputs.timed_out {
        return Decision::UseCpu {
            reason: "GPU probe timed out".into(),
        };
    }
    let Some(adapter) = &inputs.adapter else {
        return Decision::UseCpu {
            reason: "No compatible GPU adapter found".into(),
        };
    };

    let is_sw = adapter.kind == AdapterKind::Cpu
        || adapter.kind == AdapterKind::VirtualGpu
        || is_software_adapter_name(&adapter.name, &adapter.driver);
    if is_sw && inputs.preference == RendererPreference::Auto && !inputs.allow_software_gpu {
        return Decision::UseCpu {
            reason: format!("Software/virtual adapter '{}' skipped in auto mode", adapter.name),
        };
    }

    let Some(tier) = classify_tier(adapter) else {
        return Decision::UseCpu {
            reason: format!(
                "Adapter '{}' below minimum texture limit ({} < 4096)",
                adapter.name, adapter.max_texture_dimension_2d
            ),
        };
    };

    Decision::UseGpu {
        tier,
        adapter: adapter.clone(),
    }
}

/// Query hardware adapters off-thread (never creates a surface; safe off main thread on macOS).
fn probe_adapter_blocking() -> Option<AdapterSummary> {
    let env_backend = std::env::var("WGPU_BACKEND").ok().filter(|s| !s.trim().is_empty());
    let adapter = if env_backend.is_some() {
        let desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        let instance = wgpu::Instance::new(desc);
        request_best_adapter(&instance)
    } else {
        // Prefer native modern APIs (DX12 / Metal / Vulkan) before falling back to OpenGL.
        let mut primary_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        primary_desc.backends = wgpu::Backends::PRIMARY;
        let primary_instance = wgpu::Instance::new(primary_desc);
        request_best_adapter(&primary_instance).or_else(|| {
            let mut secondary_desc = wgpu::InstanceDescriptor::new_without_display_handle();
            secondary_desc.backends = wgpu::Backends::SECONDARY;
            let secondary_instance = wgpu::Instance::new(secondary_desc);
            request_best_adapter(&secondary_instance)
        })
    }?;

    let info = adapter.get_info();
    let limits = adapter.limits();
    let downlevel = adapter.get_downlevel_capabilities();
    let rgba16f_caps = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba16Float);
    let supports_rgba16f_render = rgba16f_caps
        .allowed_usages
        .contains(wgpu::TextureUsages::RENDER_ATTACHMENT);

    let kind = match info.device_type {
        wgpu::DeviceType::DiscreteGpu => AdapterKind::DiscreteGpu,
        wgpu::DeviceType::IntegratedGpu => AdapterKind::IntegratedGpu,
        wgpu::DeviceType::VirtualGpu => AdapterKind::VirtualGpu,
        wgpu::DeviceType::Cpu => AdapterKind::Cpu,
        wgpu::DeviceType::Other => AdapterKind::Other,
    };

    Some(AdapterSummary {
        name: info.name,
        driver: info.driver,
        backend: ApiBackend::from_wgpu(info.backend),
        kind,
        max_texture_dimension_2d: limits.max_texture_dimension_2d,
        max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
        has_compute: downlevel
            .flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS),
        supports_rgba16f_render,
    })
}

fn request_best_adapter(instance: &wgpu::Instance) -> Option<wgpu::Adapter> {
    let opts = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    };
    block_on(instance.request_adapter(&opts)).ok()
}

/// Handle to an in-flight background GPU probe with a hard timeout deadline.
pub(crate) struct PendingGpuProbe {
    rx: Receiver<Option<AdapterSummary>>,
    deadline: Instant,
    preference: RendererPreference,
    crash_marker: bool,
    remote_session: bool,
    allow_software_gpu: bool,
}

impl PendingGpuProbe {
    /// Spawn a background probe thread with a bounded timeout (default 3 s).
    pub(crate) fn spawn(
        preference: RendererPreference,
        crash_marker: bool,
        remote_session: bool,
        allow_software_gpu: bool,
        timeout: Duration,
    ) -> Self {
        let (tx, rx) = mpsc::channel();
        let _ = std::thread::Builder::new()
            .name("cmdview-gpu-probe".into())
            .spawn(move || {
                let res = probe_adapter_blocking();
                let _ = tx.send(res);
            });
        Self {
            rx,
            deadline: Instant::now() + timeout,
            preference,
            crash_marker,
            remote_session,
            allow_software_gpu,
        }
    }

    /// Non-blocking poll for `about_to_wait`. Returns `Some(Decision)` when resolved or timed out.
    pub(crate) fn poll(&self, now: Instant) -> Option<Decision> {
        match self.rx.try_recv() {
            Ok(adapter) => Some(decide(&ProbeInputs {
                preference: self.preference,
                crash_marker: self.crash_marker,
                remote_session: self.remote_session,
                allow_software_gpu: self.allow_software_gpu,
                timed_out: false,
                adapter,
            })),
            Err(TryRecvError::Disconnected) => Some(decide(&ProbeInputs {
                preference: self.preference,
                crash_marker: self.crash_marker,
                remote_session: self.remote_session,
                allow_software_gpu: self.allow_software_gpu,
                timed_out: false,
                adapter: None,
            })),
            Err(TryRecvError::Empty) => {
                if now >= self.deadline {
                    Some(decide(&ProbeInputs {
                        preference: self.preference,
                        crash_marker: self.crash_marker,
                        remote_session: self.remote_session,
                        allow_software_gpu: self.allow_software_gpu,
                        timed_out: true,
                        adapter: None,
                    }))
                } else {
                    None
                }
            }
        }
    }

    /// Next poll wake time for `ControlFlow::WaitUntil` (avoids busy-looping).
    pub(crate) fn next_wake(&self, now: Instant) -> Instant {
        (now + Duration::from_millis(25)).min(self.deadline)
    }
}
