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

/// Effective DirectX 12 HLSL compiler selected by `Dx12Compiler::default()` (`Auto`):
/// `Dxc` when `dxcompiler.dll` is present next to the executable or on `PATH`, else `Fxc`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Dx12ShaderCompiler {
    Fxc,
    Dxc,
}

pub(crate) fn resolve_dx12_compiler_from(
    exe_path: Option<&std::path::Path>,
    path_env: Option<&std::ffi::OsStr>,
) -> Dx12ShaderCompiler {
    if let Some(dir) = exe_path.and_then(std::path::Path::parent)
        && dir.join("dxcompiler.dll").is_file()
    {
        return Dx12ShaderCompiler::Dxc;
    }
    if let Some(paths) = path_env
        && std::env::split_paths(paths).any(|dir| dir.join("dxcompiler.dll").is_file())
    {
        return Dx12ShaderCompiler::Dxc;
    }
    Dx12ShaderCompiler::Fxc
}

pub(crate) fn resolve_dx12_compiler() -> Dx12ShaderCompiler {
    let exe = std::env::current_exe().ok();
    let path_env = std::env::var_os("PATH");
    resolve_dx12_compiler_from(exe.as_deref(), path_env.as_deref())
}

/// Ordered backend preference list for `os` (`std::env::consts::OS`):
/// prefers Vulkan over DX12 on Windows (avoiding legacy FXC slowness when Vulkan drivers exist,
/// while still falling back to DX12 on DX12-only systems), Metal on macOS, and Vulkan on Linux,
/// followed by `SECONDARY` on every platform.
pub(crate) fn compute_backend_order_for_os(os: &str) -> &'static [wgpu::Backends] {
    const WINDOWS_ORDER: [wgpu::Backends; 3] = [
        wgpu::Backends::VULKAN,
        wgpu::Backends::DX12,
        wgpu::Backends::SECONDARY,
    ];
    const MACOS_ORDER: [wgpu::Backends; 2] = [wgpu::Backends::METAL, wgpu::Backends::SECONDARY];
    const LINUX_ORDER: [wgpu::Backends; 2] = [wgpu::Backends::VULKAN, wgpu::Backends::SECONDARY];

    match os {
        "windows" => &WINDOWS_ORDER,
        "macos" => &MACOS_ORDER,
        _ => &LINUX_ORDER,
    }
}

/// Ordered backend preference list for the active host platform.
pub(crate) fn compute_backend_order() -> &'static [wgpu::Backends] {
    compute_backend_order_for_os(std::env::consts::OS)
}

/// Request the best surface-less `wgpu::Adapter` in `compute_backend_order()` while keeping
/// backing `wgpu::Instance`s alive for the lifetime of the process so dynamic driver/compiler
/// libraries (`d3d12.dll`, `dxcompiler.dll`, `libvulkan_lvp.so`) are never unloaded mid-run
/// while worker threads exist. Honors `WGPU_BACKEND` when explicitly set.
pub(crate) fn request_headless_adapter() -> Option<wgpu::Adapter> {
    static ORDERED_INSTANCES: OnceLock<Vec<wgpu::Instance>> = OnceLock::new();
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

    let instances = ORDERED_INSTANCES.get_or_init(|| {
        compute_backend_order()
            .iter()
            .map(|&backends| {
                let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
                desc.backends = backends;
                desc.flags = flags;
                wgpu::Instance::new(desc)
            })
            .collect()
    });
    let mut software = None;
    for adapter in instances.iter().filter_map(request_adapter_on) {
        let info = adapter.get_info();
        let is_software = matches!(
            info.device_type,
            wgpu::DeviceType::Cpu | wgpu::DeviceType::VirtualGpu
        ) || probe::is_software_adapter_name(&info.name, &info.driver);
        if !is_software {
            return Some(adapter);
        }
        software.get_or_insert(adapter);
    }
    software
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_backend_order_per_platform() {
        let order = compute_backend_order();
        #[cfg(windows)]
        assert_eq!(
            order,
            &[
                wgpu::Backends::VULKAN,
                wgpu::Backends::DX12,
                wgpu::Backends::SECONDARY,
            ]
        );
        #[cfg(target_os = "macos")]
        assert_eq!(order, &[wgpu::Backends::METAL, wgpu::Backends::SECONDARY]);
        #[cfg(all(not(windows), not(target_os = "macos")))]
        assert_eq!(order, &[wgpu::Backends::VULKAN, wgpu::Backends::SECONDARY]);

        // Also test platform-parameterized helper across all three target OS families.
        assert_eq!(
            compute_backend_order_for_os("windows"),
            &[
                wgpu::Backends::VULKAN,
                wgpu::Backends::DX12,
                wgpu::Backends::SECONDARY,
            ]
        );
        assert_eq!(
            compute_backend_order_for_os("macos"),
            &[wgpu::Backends::METAL, wgpu::Backends::SECONDARY]
        );
        assert_eq!(
            compute_backend_order_for_os("linux"),
            &[wgpu::Backends::VULKAN, wgpu::Backends::SECONDARY]
        );

        let tmp = std::env::temp_dir().join(format!(
            "cmdview-dx12-compiler-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create temp dir");
        let fake_exe = tmp.join("cmdview.exe");
        assert_eq!(
            resolve_dx12_compiler_from(Some(&fake_exe), None),
            Dx12ShaderCompiler::Fxc
        );
        std::fs::write(tmp.join("dxcompiler.dll"), b"stub").expect("write stub dll");
        assert_eq!(
            resolve_dx12_compiler_from(Some(&fake_exe), None),
            Dx12ShaderCompiler::Dxc
        );
        assert_eq!(
            resolve_dx12_compiler_from(None, Some(tmp.as_os_str())),
            Dx12ShaderCompiler::Dxc
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
