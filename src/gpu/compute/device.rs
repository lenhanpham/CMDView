//! Headless/shared `wgpu` compute device, adapter policy, storage budget, and error tracking.

use super::esp_buffers::{EspGpuPlan, MAX_ESP_CACHE_BYTES};
use super::kernels::KernelCache;
use crate::chem::esp::EspEvaluator;
use crate::gpu::block_on::block_on;
use crate::gpu::probe::is_software_adapter_name;
use crate::platform;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

const MAX_COMPUTE_BUFFER_BYTES: u64 = 1 << 30;

#[cfg(test)]
type AfterChunkHook = Box<dyn FnOnce(&wgpu::Device) + Send>;

/// Owned or renderer-shared `wgpu` device dedicated to volumetric compute offload.
#[allow(dead_code)]
pub(crate) struct ComputeDevice {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) adapter_name: String,
    pub(crate) shared_with_renderer: bool,
    pub(crate) kernels: KernelCache,
    esp_plan_cache: Mutex<Option<(Weak<EspEvaluator>, Arc<EspGpuPlan>)>>,
    pub(crate) last_error: Arc<Mutex<Option<String>>>,
    uncaptured_error: Arc<AtomicBool>,
    device_lost: Arc<AtomicBool>,
    budget_override: Option<u64>,
    esp_cache_ceiling_override: Option<u64>,
    #[cfg(test)]
    hw_error: Option<(Arc<AtomicBool>, Arc<AtomicBool>, Arc<Mutex<Option<String>>>)>,
    #[cfg(test)]
    after_chunk_hook: Mutex<Option<(usize, AfterChunkHook)>>,
}

#[cfg(test)]
struct PooledHeadlessDevice {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    has_compute: bool,
    hw_uncaptured: Arc<AtomicBool>,
    hw_lost: Arc<AtomicBool>,
    hw_last_error: Arc<Mutex<Option<String>>>,
    shared_kernels: super::kernels::SharedKernelMap,
}

/// Pure adapter acceptance policy for compute offload.
/// Accepts `DiscreteGpu`, `IntegratedGpu`, and `Other` hardware adapters with compute shaders.
/// Rejects `Cpu`, `VirtualGpu`, and known software adapter names unless `allow_software` is set.
pub(crate) fn adapter_allowed_for_compute(
    name: &str,
    kind: wgpu::DeviceType,
    has_compute: bool,
    allow_software: bool,
) -> Result<(), String> {
    if !has_compute {
        return Err(format!("Adapter '{name}' does not support compute shaders"));
    }
    let is_software = matches!(kind, wgpu::DeviceType::Cpu | wgpu::DeviceType::VirtualGpu)
        || is_software_adapter_name(name, "");
    if is_software && !allow_software {
        return Err(format!(
            "Software/virtual adapter '{name}' is not allowed for GPU compute"
        ));
    }
    Ok(())
}

/// Compute required device limits starting from defaults resolved against `adapter`,
/// capping storage-binding and buffer sizes at `min(adapter, 1 GiB)`.
pub(crate) fn compute_required_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    let mut limits = wgpu::Limits::default().using_resolution(adapter.clone());
    limits.max_storage_buffer_binding_size = adapter
        .max_storage_buffer_binding_size
        .min(MAX_COMPUTE_BUFFER_BYTES);
    limits.max_buffer_size = adapter.max_buffer_size.min(MAX_COMPUTE_BUFFER_BYTES);
    limits
}



#[allow(dead_code)]
fn install_error_callbacks(
    device: &wgpu::Device,
    last_error: &Arc<Mutex<Option<String>>>,
    uncaptured_error: &Arc<AtomicBool>,
    device_lost: &Arc<AtomicBool>,
) {
    {
        let err_flag = uncaptured_error.clone();
        let err_msg = last_error.clone();
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            let msg = format!("wgpu compute uncaptured error: {error}");
            platform::log_error(&msg);
            if let Ok(mut guard) = err_msg.lock() {
                *guard = Some(msg);
            }
            err_flag.store(true, Ordering::Release);
        }));
    }
    {
        let lost_flag = device_lost.clone();
        let lost_msg = last_error.clone();
        device.set_device_lost_callback(move |reason, message| {
            let text = format!("Compute GPU device lost ({reason:?}): {message}");
            platform::log_error(&text);
            if let Ok(mut guard) = lost_msg.lock() {
                *guard = Some(text);
            }
            lost_flag.store(true, Ordering::Release);
        });
    }
}

#[allow(dead_code)]
fn error_state_failed(
    uncaptured_error: &AtomicBool,
    device_lost: &AtomicBool,
    last_error: &Mutex<Option<String>>,
) -> bool {
    uncaptured_error.load(Ordering::Acquire)
        || device_lost.load(Ordering::Acquire)
        || last_error.lock().ok().is_some_and(|g| g.is_some())
}

#[allow(dead_code)]
impl ComputeDevice {
    /// Wrap a standalone `wgpu` device and queue (e.g. a test harness device) and install
    /// compute error/device-lost callbacks on it. For a live Tier-A renderer `GpuContext`,
    /// use `from_context` so the renderer's callbacks are preserved.
    pub(crate) fn shared(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
    ) -> Arc<Self> {
        let last_error = Arc::new(Mutex::new(None));
        let uncaptured_error = Arc::new(AtomicBool::new(false));
        let device_lost = Arc::new(AtomicBool::new(false));
        install_error_callbacks(&device, &last_error, &uncaptured_error, &device_lost);
        Arc::new(Self {
            device,
            queue,
            adapter_name,
            shared_with_renderer: true,
            #[allow(clippy::default_constructed_unit_structs)]
            kernels: KernelCache::default(),
            esp_plan_cache: Mutex::new(None),
            last_error,
            uncaptured_error,
            device_lost,
            budget_override: None,
            esp_cache_ceiling_override: None,
            #[cfg(test)]
            hw_error: None,
            #[cfg(test)]
            after_chunk_hook: Mutex::new(None),
        })
    }

    /// Share the Tier-A renderer's `GpuContext` device and queue without replacing its callbacks.
    pub(crate) fn from_context(
        ctx: &crate::gpu::context::GpuContext,
        adapter_name: String,
    ) -> Arc<Self> {
        let (uncaptured_error, device_lost, last_error) = ctx.error_handles();
        Arc::new(Self {
            device: ctx.device.clone(),
            queue: ctx.queue.clone(),
            adapter_name,
            shared_with_renderer: true,
            #[allow(clippy::default_constructed_unit_structs)]
            kernels: KernelCache::default(),
            esp_plan_cache: Mutex::new(None),
            last_error,
            uncaptured_error,
            device_lost,
            budget_override: None,
            esp_cache_ceiling_override: None,
            #[cfg(test)]
            hw_error: None,
            #[cfg(test)]
            after_chunk_hook: Mutex::new(None),
        })
    }

    fn open_headless_fresh(
        allow_software: bool,
    ) -> Result<(Arc<Self>, wgpu::AdapterInfo, bool), String> {
        let adapter = crate::gpu::request_headless_adapter()
            .ok_or_else(|| "No compatible GPU adapter found for compute".to_string())?;

        let info = adapter.get_info();
        let downlevel = adapter.get_downlevel_capabilities();
        let has_compute = downlevel
            .flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS);
        adapter_allowed_for_compute(&info.name, info.device_type, has_compute, allow_software)?;
        if !allow_software && is_software_adapter_name(&info.name, &info.driver) {
            return Err(format!(
                "Software/virtual adapter '{}' (driver '{}') is not allowed for GPU compute",
                info.name, info.driver
            ));
        }

        let required_limits = compute_required_limits(&adapter.limits());
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("CMDView Compute Device"),
            required_features: wgpu::Features::empty(),
            required_limits,
            ..Default::default()
        }))
        .map_err(|e| format!("Failed to create compute GPU device: {e}"))?;

        let last_error = Arc::new(Mutex::new(None));
        let uncaptured_error = Arc::new(AtomicBool::new(false));
        let device_lost = Arc::new(AtomicBool::new(false));
        install_error_callbacks(&device, &last_error, &uncaptured_error, &device_lost);

        let dev = Arc::new(Self {
            device,
            queue,
            adapter_name: info.name.clone(),
            shared_with_renderer: false,
            #[allow(clippy::default_constructed_unit_structs)]
            kernels: KernelCache::default(),
            esp_plan_cache: Mutex::new(None),
            last_error,
            uncaptured_error,
            device_lost,
            budget_override: None,
            esp_cache_ceiling_override: None,
            #[cfg(test)]
            hw_error: None,
            #[cfg(test)]
            after_chunk_hook: Mutex::new(None),
        });
        Ok((dev, info, has_compute))
    }

    /// Open a dedicated unpooled headless `ComputeDevice` for destructive device-loss testing.
    #[cfg(test)]
    pub(crate) fn open_headless_isolated(allow_software: bool) -> Result<Arc<Self>, String> {
        Self::open_headless_fresh(allow_software).map(|(dev, _, _)| dev)
    }

    /// Open a surface-less hardware compute device following the same backend priority as probing.
    #[cfg(not(test))]
    pub(crate) fn open_headless(allow_software: bool) -> Result<Arc<Self>, String> {
        Self::open_headless_fresh(allow_software).map(|(dev, _, _)| dev)
    }

    /// In tests, reuse a single healthy pooled raw `wgpu::Device` + `Queue` + compiled kernel map
    /// across parallel test threads (avoiding 80+ concurrent WARP/Lavapipe driver instances) while
    /// giving each caller an isolated per-wrapper `KernelCache` view, `esp_plan_cache`, budget,
    /// and `mark_failed` flag.
    #[cfg(test)]
    pub(crate) fn open_headless(allow_software: bool) -> Result<Arc<Self>, String> {
        static HEADLESS_TEST_POOL: Mutex<Option<PooledHeadlessDevice>> = Mutex::new(None);

        let mut guard = HEADLESS_TEST_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let needs_init = match guard.as_ref() {
            Some(p) => error_state_failed(&p.hw_uncaptured, &p.hw_lost, &p.hw_last_error),
            None => true,
        };
        if needs_init {
            let (raw, info, has_compute) = Self::open_headless_fresh(allow_software)?;
            *guard = Some(PooledHeadlessDevice {
                device: raw.device.clone(),
                queue: raw.queue.clone(),
                info,
                has_compute,
                hw_uncaptured: Arc::clone(&raw.uncaptured_error),
                hw_lost: Arc::clone(&raw.device_lost),
                hw_last_error: Arc::clone(&raw.last_error),
                shared_kernels: Arc::new(Mutex::new(std::collections::HashMap::new())),
            });
        }
        let p = guard.as_ref().expect("headless pool initialized");
        adapter_allowed_for_compute(&p.info.name, p.info.device_type, p.has_compute, allow_software)?;
        if !allow_software && is_software_adapter_name(&p.info.name, &p.info.driver) {
            return Err(format!(
                "Software/virtual adapter '{}' (driver '{}') is not allowed for GPU compute",
                p.info.name, p.info.driver
            ));
        }

        Ok(Arc::new(Self {
            device: p.device.clone(),
            queue: p.queue.clone(),
            adapter_name: p.info.name.clone(),
            shared_with_renderer: false,
            kernels: KernelCache::with_shared_pool(Arc::clone(&p.shared_kernels)),
            esp_plan_cache: Mutex::new(None),
            last_error: Arc::new(Mutex::new(None)),
            uncaptured_error: Arc::new(AtomicBool::new(false)),
            device_lost: Arc::new(AtomicBool::new(false)),
            budget_override: None,
            esp_cache_ceiling_override: None,
            hw_error: Some((
                Arc::clone(&p.hw_uncaptured),
                Arc::clone(&p.hw_lost),
                Arc::clone(&p.hw_last_error),
            )),
            after_chunk_hook: Mutex::new(None),
        }))
    }

    /// Return cached multipole/tiered GPU plan for `eval` keyed by `Arc` identity via `Weak`,
    /// building on a miss.
    pub(crate) fn esp_plan(&self, eval: &Arc<EspEvaluator>) -> Result<Arc<EspGpuPlan>, String> {
        let weak = Arc::downgrade(eval);
        {
            let guard = self
                .esp_plan_cache
                .lock()
                .map_err(|_| "ESP plan cache mutex poisoned".to_string())?;
            if let Some((cached_weak, cached_plan)) = guard.as_ref()
                && Weak::ptr_eq(cached_weak, &weak)
            {
                return Ok(Arc::clone(cached_plan));
            }
        }
        let built = Arc::new(EspGpuPlan::build(self, eval)?);
        let mut guard = self
            .esp_plan_cache
            .lock()
            .map_err(|_| "ESP plan cache mutex poisoned".to_string())?;
        *guard = Some((weak, Arc::clone(&built)));
        Ok(built)
    }

    #[cfg(test)]
    pub(crate) fn has_esp_cache(&self) -> usize {
        self.esp_plan_cache
            .lock()
            .ok()
            .is_some_and(|g| g.is_some()) as usize
    }

    /// Register a one-shot callback invoked in `run_grid_chunks` after 1-based chunk `after_chunk`
    /// has been dispatched.
    #[cfg(test)]
    pub(crate) fn set_after_chunk_hook(
        &self,
        after_chunk: usize,
        hook: impl FnOnce(&wgpu::Device) + Send + 'static,
    ) {
        if let Ok(mut guard) = self.after_chunk_hook.lock() {
            *guard = Some((after_chunk, Box::new(hook)));
        }
    }

    #[cfg(test)]
    pub(crate) fn take_after_chunk_hook(&self, chunk_idx: usize) -> Option<AfterChunkHook> {
        let mut guard = self.after_chunk_hook.lock().ok()?;
        if guard
            .as_ref()
            .is_some_and(|(target, _)| *target == chunk_idx)
        {
            guard.take().map(|(_, hook)| hook)
        } else {
            None
        }
    }

    /// Maximum single-buffer byte budget usable for compute storage buffers.
    pub(crate) fn storage_budget(&self) -> u64 {
        self.budget_override.unwrap_or_else(|| {
            let limits = self.device.limits();
            limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
        })
    }

    /// Maximum total GPU byte footprint for caching all ESP tier partitions resident in VRAM.
    pub(crate) fn esp_cache_ceiling(&self) -> u64 {
        self.esp_cache_ceiling_override
            .unwrap_or(MAX_ESP_CACHE_BYTES)
    }

    #[cfg(test)]
    pub(crate) fn with_budget_override(self: Arc<Self>, bytes: u64) -> Arc<Self> {
        let mut dev = Arc::try_unwrap(self).unwrap_or_else(|_| {
            panic!("with_budget_override requires an unshared ComputeDevice Arc")
        });
        dev.budget_override = Some(bytes);
        Arc::new(dev)
    }

    #[cfg(test)]
    pub(crate) fn with_esp_cache_ceiling(self: Arc<Self>, bytes: u64) -> Arc<Self> {
        let mut dev = Arc::try_unwrap(self).unwrap_or_else(|_| {
            panic!("with_esp_cache_ceiling requires an unshared ComputeDevice Arc")
        });
        dev.esp_cache_ceiling_override = Some(bytes);
        Arc::new(dev)
    }

    /// Returns `true` if the device has reported an uncaptured error or device loss.
    pub(crate) fn has_failed(&self) -> bool {
        if error_state_failed(&self.uncaptured_error, &self.device_lost, &self.last_error) {
            return true;
        }
        #[cfg(test)]
        if let Some((u, l, msg)) = &self.hw_error
            && error_state_failed(u, l, msg)
        {
            if let (Ok(mut dst), Ok(src)) = (self.last_error.lock(), msg.lock())
                && dst.is_none()
            {
                *dst = src.clone();
            }
            return true;
        }
        false
    }

    /// Record a captured Validation or OutOfMemory scope failure on this device.
    pub(crate) fn mark_failed(&self, msg: String) {
        platform::log_error(&msg);
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = Some(msg);
        }
        self.uncaptured_error.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_policy_accepts_hardware_and_rejects_software_or_no_compute() {
        assert!(
            adapter_allowed_for_compute("NVIDIA RTX", wgpu::DeviceType::DiscreteGpu, true, false)
                .is_ok()
        );
        assert!(adapter_allowed_for_compute(
            "Intel(R) UHD Graphics",
            wgpu::DeviceType::IntegratedGpu,
            true,
            false
        )
        .is_ok());
        assert!(
            adapter_allowed_for_compute("Custom HW", wgpu::DeviceType::Other, true, false).is_ok()
        );
        assert!(adapter_allowed_for_compute(
            "llvmpipe (LLVM 17)",
            wgpu::DeviceType::Cpu,
            true,
            false
        )
        .is_err());
        assert!(
            adapter_allowed_for_compute("virgl", wgpu::DeviceType::VirtualGpu, true, false)
                .is_err()
        );
        assert!(adapter_allowed_for_compute(
            "llvmpipe (LLVM 17)",
            wgpu::DeviceType::DiscreteGpu,
            true,
            false
        )
        .is_err());
        assert!(adapter_allowed_for_compute(
            "llvmpipe (LLVM 17)",
            wgpu::DeviceType::Cpu,
            true,
            true
        )
        .is_ok());
        assert!(adapter_allowed_for_compute(
            "Intel UHD",
            wgpu::DeviceType::IntegratedGpu,
            false,
            true
        )
        .is_err());
    }

    #[test]
    fn compute_required_limits_caps_storage_and_buffer_size() {
        let a = wgpu::Limits {
            max_storage_buffer_binding_size: 4 << 30,
            max_buffer_size: 8 << 30,
            ..Default::default()
        };
        let req = compute_required_limits(&a);
        assert_eq!(req.max_storage_buffer_binding_size, 1 << 30);
        assert_eq!(req.max_buffer_size, 1 << 30);
    }

    #[test]
    fn compute_required_limits_respects_smaller_adapter_limits() {
        let a = wgpu::Limits {
            max_storage_buffer_binding_size: 256 << 20,
            max_buffer_size: 512 << 20,
            ..Default::default()
        };
        let req = compute_required_limits(&a);
        assert_eq!(req.max_storage_buffer_binding_size, 256 << 20);
        assert_eq!(req.max_buffer_size, 512 << 20);
    }

    #[test]
    fn shared_error_handles_propagate_failure_state() {
        let uncaptured = Arc::new(AtomicBool::new(false));
        let lost = Arc::new(AtomicBool::new(false));
        let last_error = Arc::new(Mutex::new(None));
        let ctx_uncaptured = Arc::clone(&uncaptured);
        let ctx_lost = Arc::clone(&lost);
        let ctx_last_error = Arc::clone(&last_error);

        assert!(!error_state_failed(&uncaptured, &lost, &last_error));

        ctx_uncaptured.store(true, Ordering::Release);
        assert!(error_state_failed(&uncaptured, &lost, &last_error));
        ctx_uncaptured.store(false, Ordering::Release);
        assert!(!error_state_failed(&uncaptured, &lost, &last_error));

        ctx_lost.store(true, Ordering::Release);
        assert!(error_state_failed(&uncaptured, &lost, &last_error));
        ctx_lost.store(false, Ordering::Release);
        assert!(!error_state_failed(&uncaptured, &lost, &last_error));

        *ctx_last_error.lock().unwrap() = Some("boom".into());
        assert!(error_state_failed(&uncaptured, &lost, &last_error));
    }

    #[test]
    fn safe_instance_flags_strips_debug_and_windows_validation() {
        let flags = crate::gpu::safe_instance_flags();
        assert!(
            !flags.contains(wgpu::InstanceFlags::DEBUG),
            "safe_instance_flags must never enable shader DEBUG / skip-opt flags"
        );
        #[cfg(windows)]
        assert!(
            !flags.contains(wgpu::InstanceFlags::VALIDATION),
            "safe_instance_flags on Windows must omit VALIDATION so D3D12 EnableDebugLayer never removes active devices"
        );
    }

    #[test]
    fn headless_pool_reuses_raw_device_isolates_local_failure_and_supports_isolated_destroy() {
        use crate::gpu::compute::kernels::KernelId;

        let allow_sw = crate::app::settings::env_allow_software_gpu();
        let Ok(d1) = ComputeDevice::open_headless(allow_sw) else {
            return;
        };
        let d2 = ComputeDevice::open_headless(allow_sw).expect("second pooled headless device");
        assert_eq!(d1.device, d2.device, "pooled headless devices must share raw wgpu::Device");
        assert_eq!(d1.kernels.len(), 0);
        assert_eq!(d2.kernels.len(), 0);

        let k1 = d1
            .kernels
            .get_checked(&d1, KernelId::OrbitalGrid)
            .expect("compile OrbitalGrid on d1");
        assert_eq!(d1.kernels.len(), 1);
        assert_eq!(d2.kernels.len(), 0, "per-wrapper KernelCache view must start empty");
        let k2 = d2
            .kernels
            .get_checked(&d2, KernelId::OrbitalGrid)
            .expect("reuse compiled OrbitalGrid on d2");
        assert!(
            Arc::ptr_eq(&k1, &k2),
            "pooled wrappers must share compiled Arc<Kernel> pipelines across tests"
        );

        // Local mark_failed on d1 must not poison d2 or the shared raw device.
        d1.mark_failed("simulated local wrapper failure".into());
        assert!(d1.has_failed());
        assert!(!d2.has_failed(), "local mark_failed on d1 must not poison sibling wrapper d2");

        // Isolated headless device must hold an independent wgpu::Device safe to destroy().
        let iso =
            ComputeDevice::open_headless_isolated(allow_sw).expect("isolated headless device");
        assert_ne!(iso.device, d2.device, "isolated device must not alias pooled wgpu::Device");
        iso.device.destroy();
        assert!(!d2.has_failed(), "destroying isolated device must leave pooled device healthy");
    }
}
