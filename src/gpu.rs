//! Cross-platform `wgpu` bootstrap, hardware probe, smart fallback policy, and device context.

pub(crate) mod block_on;
pub(crate) mod bytes;
pub(crate) mod compute;
pub(crate) mod context;
pub(crate) mod probe;

use block_on::block_on;
use std::sync::{Mutex, OnceLock};

/// `wgpu::InstanceFlags` safe across platforms and repeated/multi-threaded device creation:
/// - Always omits `InstanceFlags::DEBUG` so DX12 FXC/DXC never skips shader optimizations.
/// - On Windows, also omits `InstanceFlags::VALIDATION` because D3D12's legacy
///   `ID3D12Debug::EnableDebugLayer()` is process-global and removes existing `ID3D12Device`s
///   when invoked after a device is already live, and `wgpu-hal` 31's DXGI debug vectored
///   exception handler cannot cleanly unregister. (`wgpu-core`'s own WebGPU API validation and
///   error scopes remain active regardless of `InstanceFlags`.)
pub(crate) fn safe_instance_flags() -> wgpu::InstanceFlags {
    let flags = wgpu::InstanceFlags::default().difference(wgpu::InstanceFlags::DEBUG);
    #[cfg(windows)]
    let flags = flags.difference(wgpu::InstanceFlags::VALIDATION);
    flags
}

/// Serialize shader module and pipeline compilation across threads/devices.
/// On Windows DX12 (`wgpu-hal` 31), `IDxcCompiler3` (`dxcompiler.dll`) is shared across
/// devices without internal locking and is not thread-safe for concurrent `Compile` calls.
pub(crate) fn with_shader_compile_lock<R>(f: impl FnOnce() -> R) -> R {
    static SHADER_COMPILE_LOCK: Mutex<()> = Mutex::new(());
    let _guard = SHADER_COMPILE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    f()
}

fn request_adapter_on(instance: &wgpu::Instance) -> Option<wgpu::Adapter> {
    let opts = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    };
    block_on(instance.request_adapter(&opts)).ok()
}

/// Request the best surface-less `wgpu::Adapter` while keeping backing `wgpu::Instance`s alive
/// for the lifetime of the process so dynamic driver/compiler libraries (`d3d12.dll`,
/// `dxcompiler.dll`, `libvulkan_lvp.so`) are never unloaded mid-run while worker threads exist.
pub(crate) fn request_headless_adapter() -> Option<wgpu::Adapter> {
    static PRIMARY_INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();
    static SECONDARY_INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();
    static ENV_INSTANCES: Mutex<Vec<wgpu::Instance>> = Mutex::new(Vec::new());

    let flags = safe_instance_flags();
    let env_backend = std::env::var("WGPU_BACKEND")
        .ok()
        .filter(|s| !s.trim().is_empty());
    if env_backend.is_some() {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        desc.flags = flags;
        let instance = wgpu::Instance::new(desc);
        let adapter = request_adapter_on(&instance);
        let mut guard = ENV_INSTANCES.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(instance);
        return adapter;
    }

    let primary = PRIMARY_INSTANCE.get_or_init(|| {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::PRIMARY;
        desc.flags = flags;
        wgpu::Instance::new(desc)
    });
    request_adapter_on(primary).or_else(|| {
        let secondary = SECONDARY_INSTANCE.get_or_init(|| {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = wgpu::Backends::SECONDARY;
            desc.flags = flags;
            wgpu::Instance::new(desc)
        });
        request_adapter_on(secondary)
    })
}
