//! Headless/shared `wgpu` compute device, adapter policy, storage budget, and error tracking.

use super::esp_buffers::{EspGpuPlan, MAX_ESP_CACHE_BYTES};
use super::kernels::KernelCache;
use crate::chem::esp::EspEvaluator;
use crate::gpu::block_on::block_on;
use crate::gpu::probe::is_software_adapter_name;
use crate::platform;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, Weak};

const MAX_COMPUTE_BUFFER_BYTES: u64 = 1 << 30;

/// Optional hardware/driver capabilities used to specialize ESP WGSL kernels and chunk timing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub(crate) struct ShaderCaps {
    pub(crate) int64: bool,
    pub(crate) subgroup: bool,
    pub(crate) timestamp: bool,
}

/// Filter optional `wgpu::Features` supported by `adapter_features` for compute offload.
/// Avoids SM6-only features (`SHADER_INT64`, `SUBGROUP`) when DX12 falls back to legacy `FXC`.
pub(crate) fn compute_optional_features(
    adapter_features: wgpu::Features,
    backend: wgpu::Backend,
    dx12_compiler: Option<crate::gpu::Dx12ShaderCompiler>,
) -> (wgpu::Features, ShaderCaps) {
    let mut req = wgpu::Features::empty();
    if adapter_features.contains(wgpu::Features::PIPELINE_CACHE) {
        req |= wgpu::Features::PIPELINE_CACHE;
    }
    let sm6_ok = !(backend == wgpu::Backend::Dx12
        && dx12_compiler == Some(crate::gpu::Dx12ShaderCompiler::Fxc));
    let int64 = sm6_ok && adapter_features.contains(wgpu::Features::SHADER_INT64);
    if int64 {
        req |= wgpu::Features::SHADER_INT64;
    }
    let subgroup = sm6_ok && adapter_features.contains(wgpu::Features::SUBGROUP);
    if subgroup {
        req |= wgpu::Features::SUBGROUP;
    }
    let timestamp = adapter_features.contains(wgpu::Features::TIMESTAMP_QUERY);
    if timestamp {
        req |= wgpu::Features::TIMESTAMP_QUERY;
    }
    (
        req,
        ShaderCaps {
            int64,
            subgroup,
            timestamp,
        },
    )
}

#[cfg(test)]
type AfterChunkHook = Box<dyn FnOnce(&wgpu::Device) + Send>;

/// Owned or renderer-shared `wgpu` device dedicated to volumetric compute offload.
#[allow(dead_code)]
pub(crate) struct ComputeDevice {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) adapter_name: String,
    pub(crate) backend: wgpu::Backend,
    pub(crate) dx12_compiler: Option<crate::gpu::Dx12ShaderCompiler>,
    pub(crate) caps: ShaderCaps,
    adapter_info: Option<wgpu::AdapterInfo>,
    pub(crate) shared_with_renderer: bool,
    pub(crate) kernels: KernelCache,
    pub(crate) pipeline_cache: Option<Arc<wgpu::PipelineCache>>,
    pub(crate) pipeline_cache_path: Option<std::path::PathBuf>,
    precompiled_mask: AtomicU8,
    esp_plan_cache: Mutex<Option<(Weak<EspEvaluator>, Arc<EspGpuPlan>)>>,
    boys_table_buf: Mutex<Option<Arc<wgpu::Buffer>>>,
    rys_table_buf: Mutex<Option<Arc<wgpu::Buffer>>>,
    pub(crate) last_error: Arc<Mutex<Option<String>>>,
    uncaptured_error: Arc<AtomicBool>,
    device_lost: Arc<AtomicBool>,
    budget_override: Option<u64>,
    esp_cache_ceiling_override: Option<u64>,
    #[cfg(test)]
    hw_error: Option<(Arc<AtomicBool>, Arc<AtomicBool>, Arc<Mutex<Option<String>>>)>,
    #[cfg(test)]
    after_chunk_hook: Mutex<Option<(usize, AfterChunkHook)>>,
    #[cfg(test)]
    pub(crate) force_esp_pass_major: bool,
    #[cfg(test)]
    pub(crate) hybrid_after_first_chunk: Mutex<Option<AfterChunkHook>>,
}

#[cfg(test)]
struct PooledHeadlessDevice {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    caps: ShaderCaps,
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
        let (_, caps) = compute_optional_features(device.features(), wgpu::Backend::Noop, None);
        Arc::new(Self {
            device,
            queue,
            adapter_name,
            backend: wgpu::Backend::Noop,
            dx12_compiler: None,
            caps,
            adapter_info: None,
            shared_with_renderer: true,
            #[allow(clippy::default_constructed_unit_structs)]
            kernels: KernelCache::default(),
            pipeline_cache: None,
            pipeline_cache_path: None,
            precompiled_mask: AtomicU8::new(0),
            esp_plan_cache: Mutex::new(None),
            boys_table_buf: Mutex::new(None),
            rys_table_buf: Mutex::new(None),
            last_error,
            uncaptured_error,
            device_lost,
            budget_override: None,
            esp_cache_ceiling_override: None,
            #[cfg(test)]
            hw_error: None,
            #[cfg(test)]
            after_chunk_hook: Mutex::new(None),
            #[cfg(test)]
            force_esp_pass_major: false,
            #[cfg(test)]
            hybrid_after_first_chunk: Mutex::new(None),
        })
    }

    /// Share the Tier-A renderer's `GpuContext` device and queue without replacing its callbacks.
    pub(crate) fn from_context(
        ctx: &crate::gpu::context::GpuContext,
        adapter_name: String,
    ) -> Arc<Self> {
        let (uncaptured_error, device_lost, last_error) = ctx.error_handles();
        #[cfg(not(test))]
        let cache_dir = platform::config_dir();
        #[cfg(test)]
        let cache_dir: Option<std::path::PathBuf> = None;
        let (cache_opt, cache_path) =
            super::kernels::pipeline_cache_in(&ctx.device, &ctx.adapter_info, cache_dir.as_deref());
        let backend = ctx.adapter_info.backend;
        let dx12_compiler =
            (backend == wgpu::Backend::Dx12).then(crate::gpu::resolve_dx12_compiler);
        let (_, caps) = compute_optional_features(ctx.device.features(), backend, dx12_compiler);
        let dev = Arc::new(Self {
            device: ctx.device.clone(),
            queue: ctx.queue.clone(),
            adapter_name,
            backend,
            dx12_compiler,
            caps,
            adapter_info: Some(ctx.adapter_info.clone()),
            shared_with_renderer: true,
            #[allow(clippy::default_constructed_unit_structs)]
            kernels: KernelCache::default(),
            pipeline_cache: cache_opt.map(Arc::new),
            pipeline_cache_path: cache_path,
            precompiled_mask: AtomicU8::new(0),
            esp_plan_cache: Mutex::new(None),
            boys_table_buf: Mutex::new(None),
            rys_table_buf: Mutex::new(None),
            last_error,
            uncaptured_error,
            device_lost,
            budget_override: None,
            esp_cache_ceiling_override: None,
            #[cfg(test)]
            hw_error: None,
            #[cfg(test)]
            after_chunk_hook: Mutex::new(None),
            #[cfg(test)]
            force_esp_pass_major: false,
            #[cfg(test)]
            hybrid_after_first_chunk: Mutex::new(None),
        });
        dev.maybe_trace_open();
        dev
    }

    fn open_headless_fresh_in(
        allow_software: bool,
        cache_dir: Option<&std::path::Path>,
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

        let backend = info.backend;
        let dx12_compiler =
            (backend == wgpu::Backend::Dx12).then(crate::gpu::resolve_dx12_compiler);
        let required_limits = compute_required_limits(&adapter.limits());
        let (required_features, caps) =
            compute_optional_features(adapter.features(), backend, dx12_compiler);
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("CMDView Compute Device"),
            required_features,
            required_limits,
            ..Default::default()
        }))
        .map_err(|e| format!("Failed to create compute GPU device: {e}"))?;

        let last_error = Arc::new(Mutex::new(None));
        let uncaptured_error = Arc::new(AtomicBool::new(false));
        let device_lost = Arc::new(AtomicBool::new(false));
        install_error_callbacks(&device, &last_error, &uncaptured_error, &device_lost);
        let (cache_opt, cache_path) = super::kernels::pipeline_cache_in(&device, &info, cache_dir);

        let dev = Arc::new(Self {
            device,
            queue,
            adapter_name: info.name.clone(),
            backend,
            dx12_compiler,
            caps,
            adapter_info: Some(info.clone()),
            shared_with_renderer: false,
            #[allow(clippy::default_constructed_unit_structs)]
            kernels: KernelCache::default(),
            pipeline_cache: cache_opt.map(Arc::new),
            pipeline_cache_path: cache_path,
            precompiled_mask: AtomicU8::new(0),
            esp_plan_cache: Mutex::new(None),
            boys_table_buf: Mutex::new(None),
            rys_table_buf: Mutex::new(None),
            last_error,
            uncaptured_error,
            device_lost,
            budget_override: None,
            esp_cache_ceiling_override: None,
            #[cfg(test)]
            hw_error: None,
            #[cfg(test)]
            after_chunk_hook: Mutex::new(None),
            #[cfg(test)]
            force_esp_pass_major: false,
            #[cfg(test)]
            hybrid_after_first_chunk: Mutex::new(None),
        });
        dev.maybe_trace_open();
        Ok((dev, info, has_compute))
    }

    /// Open a dedicated unpooled headless `ComputeDevice` for destructive device-loss testing.
    #[cfg(test)]
    pub(crate) fn open_headless_isolated(allow_software: bool) -> Result<Arc<Self>, String> {
        Self::open_headless_fresh_in(allow_software, None).map(|(dev, _, _)| dev)
    }

    /// Open a dedicated unpooled headless `ComputeDevice` persisting `PipelineCache` in `cache_dir`.
    #[cfg(test)]
    pub(crate) fn open_headless_with_cache_dir(
        allow_software: bool,
        cache_dir: &std::path::Path,
    ) -> Result<Arc<Self>, String> {
        Self::open_headless_fresh_in(allow_software, Some(cache_dir)).map(|(dev, _, _)| dev)
    }

    /// Open a surface-less hardware compute device following the same backend priority as probing.
    #[cfg(not(test))]
    pub(crate) fn open_headless(allow_software: bool) -> Result<Arc<Self>, String> {
        let dir = platform::config_dir();
        Self::open_headless_fresh_in(allow_software, dir.as_deref()).map(|(dev, _, _)| dev)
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
            let (raw, info, has_compute) = Self::open_headless_fresh_in(allow_software, None)?;
            *guard = Some(PooledHeadlessDevice {
                device: raw.device.clone(),
                queue: raw.queue.clone(),
                info,
                caps: raw.caps,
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

        let backend = p.info.backend;
        let dx12_compiler =
            (backend == wgpu::Backend::Dx12).then(crate::gpu::resolve_dx12_compiler);
        Ok(Arc::new(Self {
            device: p.device.clone(),
            queue: p.queue.clone(),
            adapter_name: p.info.name.clone(),
            backend,
            dx12_compiler,
            caps: p.caps,
            adapter_info: Some(p.info.clone()),
            shared_with_renderer: false,
            kernels: KernelCache::with_shared_pool(Arc::clone(&p.shared_kernels)),
            pipeline_cache: None,
            pipeline_cache_path: None,
            precompiled_mask: AtomicU8::new(0),
            esp_plan_cache: Mutex::new(None),
            boys_table_buf: Mutex::new(None),
            rys_table_buf: Mutex::new(None),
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
            #[cfg(test)]
            force_esp_pass_major: false,
            #[cfg(test)]
            hybrid_after_first_chunk: Mutex::new(None),
        }))
    }

    /// Return the lazily uploaded immutable `f32` Boys function lookup table buffer.
    pub(crate) fn boys_table_buffer(&self) -> Result<Arc<wgpu::Buffer>, String> {
        {
            let guard = self
                .boys_table_buf
                .lock()
                .map_err(|_| "Boys table buffer cache mutex poisoned".to_string())?;
            if let Some(buf) = guard.as_ref() {
                return Ok(Arc::clone(buf));
            }
        }
        let tab_f64 = crate::chem::boys::boys_table();
        let tab_f32: Vec<f32> = tab_f64.iter().map(|&v| v as f32).collect();
        let bytes = crate::gpu::bytes::slice_as_bytes(&tab_f32);
        let hw_limits = self.device.limits();
        let hw_budget = hw_limits
            .max_storage_buffer_binding_size
            .min(hw_limits.max_buffer_size);
        crate::gpu::compute::stream::fits_storage(bytes.len() as u64, hw_budget)?;

        let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let res = crate::gpu::compute::create_storage_init(
            &self.device,
            &self.queue,
            bytes,
            "CMDView Boys Table",
        );
        let oom_err = block_on(oom_scope.pop());
        let val_err = block_on(val_scope.pop());
        if let Some(err) = val_err.or(oom_err) {
            let msg = format!("CMDView Boys Table GPU upload error: {err}");
            self.mark_failed(msg.clone());
            return Err(msg);
        }
        let buf = Arc::new(res?);
        let mut guard = self
            .boys_table_buf
            .lock()
            .map_err(|_| "Boys table buffer cache mutex poisoned".to_string())?;
        let out = guard.get_or_insert_with(|| Arc::clone(&buf));
        Ok(Arc::clone(out))
    }

    /// Return the lazily uploaded immutable `vec4<f32>` Rys quadrature cubic-Hermite table buffer.
    pub(crate) fn rys_table_buffer(&self) -> Result<Arc<wgpu::Buffer>, String> {
        {
            let guard = self
                .rys_table_buf
                .lock()
                .map_err(|_| "Rys table buffer cache mutex poisoned".to_string())?;
            if let Some(buf) = guard.as_ref() {
                return Ok(Arc::clone(buf));
            }
        }
        let tab = crate::chem::rys::rys_table();
        let bytes = crate::gpu::bytes::slice_as_bytes(&tab.gpu_coeffs);
        let hw_limits = self.device.limits();
        let hw_budget = hw_limits
            .max_storage_buffer_binding_size
            .min(hw_limits.max_buffer_size);
        crate::gpu::compute::stream::fits_storage(bytes.len() as u64, hw_budget)?;

        let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let res = crate::gpu::compute::create_storage_init(
            &self.device,
            &self.queue,
            bytes,
            "CMDView Rys Table",
        );
        let oom_err = block_on(oom_scope.pop());
        let val_err = block_on(val_scope.pop());
        if let Some(err) = val_err.or(oom_err) {
            let msg = format!("CMDView Rys Table GPU upload error: {err}");
            self.mark_failed(msg.clone());
            return Err(msg);
        }
        let buf = Arc::new(res?);
        let mut guard = self
            .rys_table_buf
            .lock()
            .map_err(|_| "Rys table buffer cache mutex poisoned".to_string())?;
        let out = guard.get_or_insert_with(|| Arc::clone(&buf));
        Ok(Arc::clone(out))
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

    #[cfg(test)]
    pub(crate) fn with_caps_override(self: Arc<Self>, caps: ShaderCaps) -> Arc<Self> {
        let mut dev = Arc::try_unwrap(self).unwrap_or_else(|_| {
            panic!("with_caps_override requires an unshared ComputeDevice Arc")
        });
        dev.caps = ShaderCaps {
            int64: caps.int64 && dev.caps.int64,
            subgroup: caps.subgroup && dev.caps.subgroup,
            timestamp: caps.timestamp && dev.caps.timestamp,
        };
        dev.kernels = KernelCache::default();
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

    pub(crate) fn adapter_info(&self) -> Option<&wgpu::AdapterInfo> {
        self.adapter_info.as_ref()
    }

    /// Human-readable backend tag including DX12 shader compiler (`DX12/DXC` vs `DX12/FXC`).
    pub(crate) fn backend_label(&self) -> &'static str {
        match self.backend {
            wgpu::Backend::Vulkan => "Vulkan",
            wgpu::Backend::Dx12 => match self.dx12_compiler {
                Some(crate::gpu::Dx12ShaderCompiler::Dxc) => "DX12/DXC",
                _ => "DX12/FXC",
            },
            wgpu::Backend::Metal => "Metal",
            wgpu::Backend::Gl => "GL",
            wgpu::Backend::BrowserWebGpu => "WebGPU",
            wgpu::Backend::Noop => "Noop",
        }
    }

    /// Spawn a background worker thread compiling all ESP point kernels (and grid kernels when
    /// `grid` is true) through `KernelCache::get_checked`.
    pub(crate) fn precompile_esp_kernels(
        self: &Arc<Self>,
        grid: bool,
    ) -> std::thread::JoinHandle<()> {
        let dev = Arc::clone(self);
        let run = move || {
            for id in super::kernels::KernelId::ESP_POINTS {
                if dev.has_failed() {
                    return;
                }
                let _ = dev.kernels.get_checked(&dev, id);
            }
            if grid {
                for id in super::kernels::KernelId::ESP_GRID {
                    if dev.has_failed() {
                        return;
                    }
                    let _ = dev.kernels.get_checked(&dev, id);
                }
            }
        };
        std::thread::Builder::new()
            .name("cmdview-esp-precompile".into())
            .spawn(run)
            .unwrap_or_else(|_| std::thread::spawn(|| {}))
    }

    /// Trigger background ESP kernel pre-compilation at most once per `(points, grid)` mask on
    /// this device.
    pub(crate) fn maybe_precompile_esp_kernels(self: &Arc<Self>, grid: bool) {
        let want: u8 = if grid { 0b11 } else { 0b01 };
        let prev = self.precompiled_mask.fetch_or(want, Ordering::AcqRel);
        if (prev & want) != want {
            let _ = self.precompile_esp_kernels(grid);
        }
    }


    #[cfg(test)]
    pub(crate) fn has_boys_table_buffer(&self) -> bool {
        self.boys_table_buf.lock().ok().is_some_and(|g| g.is_some())
    }

    #[cfg(test)]
    pub(crate) fn has_rys_table_buffer(&self) -> bool {
        self.rys_table_buf.lock().ok().is_some_and(|g| g.is_some())
    }

    pub(crate) fn open_trace_line(&self) -> String {
        format!(
            "[compute trace] device adapter={:?} backend={} shared={} int64={} subgroup={} timestamp={}",
            self.adapter_name,
            self.backend_label(),
            self.shared_with_renderer,
            self.caps.int64,
            self.caps.subgroup,
            self.caps.timestamp,
        )
    }

    fn maybe_trace_open(&self) {
        if std::env::var("CMDVIEW_COMPUTE_TRACE")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "2" | "true" | "yes"))
        {
            eprintln!("{}", self.open_trace_line());
        }
    }

    /// Record a captured Validation or OutOfMemory scope failure on this device.
    pub(crate) fn mark_failed(&self, msg: String) {
        let label = self.backend_label();
        let tagged = if msg.contains(label) {
            msg
        } else {
            format!("[{label}] {msg}")
        };
        platform::log_error(&tagged);
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = Some(tagged);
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

    #[test]
    fn device_open_trace_and_failure_record_backend_label() {
        let allow_sw = crate::app::settings::env_allow_software_gpu();
        let Ok(dev) = ComputeDevice::open_headless(allow_sw) else {
            return;
        };
        let label = dev.backend_label();
        let open_line = dev.open_trace_line();
        assert!(
            open_line.contains(&dev.adapter_name) && open_line.contains(label),
            "open_trace_line must include adapter name and backend label ({label}): got {open_line:?}"
        );
        dev.mark_failed("synthetic timeout".into());
        let recorded = dev
            .last_error
            .lock()
            .expect("last_error lock")
            .clone()
            .expect("last_error populated");
        assert!(
            recorded.contains(label) && recorded.contains("synthetic timeout"),
            "mark_failed must record backend label ({label}) in diagnostic message: got {recorded:?}"
        );
    }
}
