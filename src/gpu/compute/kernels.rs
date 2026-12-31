//! Compiled GPU compute pipeline cache and WGSL variant generator.

use crate::gpu::block_on::block_on;
use crate::gpu::compute::storage_entry;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Identifier for each GPU volumetric compute kernel variant.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum KernelId {
    OrbitalGrid,
    DensityOrbitalsGrid,
    DensityMatrixGrid,
    EspMultipolePoints,
    EspMultipoleGrid,
    EspTier0Points,
    EspTier1Points,
    EspTier2Points,
    EspTier3Points,
    EspTier0Grid,
    EspTier1Grid,
    EspTier2Grid,
    EspTier3Grid,
}

impl KernelId {
    #[cfg(test)]
    pub(crate) const ALL: [KernelId; 13] = [
        KernelId::OrbitalGrid,
        KernelId::DensityOrbitalsGrid,
        KernelId::DensityMatrixGrid,
        KernelId::EspMultipolePoints,
        KernelId::EspMultipoleGrid,
        KernelId::EspTier0Points,
        KernelId::EspTier1Points,
        KernelId::EspTier2Points,
        KernelId::EspTier3Points,
        KernelId::EspTier0Grid,
        KernelId::EspTier1Grid,
        KernelId::EspTier2Grid,
        KernelId::EspTier3Grid,
    ];
}

/// Uniform buffer layout consumed by a compiled compute kernel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum UniformKind {
    Grid,
    Esp,
}

/// Compiled compute pipeline paired with its bind group layout and executor-owned binding indices.
pub(crate) struct Kernel {
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) bgl: wgpu::BindGroupLayout,
    pub(crate) out_binding: u32,
    pub(crate) points_binding: Option<u32>,
    pub(crate) wg_size: [u32; 3],
    pub(crate) uniform_kind: UniformKind,
}

pub(crate) type SharedKernelMap = Arc<Mutex<HashMap<KernelId, Arc<Kernel>>>>;

/// Per-device cache of compiled compute kernels; caches only after error-free compilation.
#[derive(Default)]
pub(crate) struct KernelCache {
    entries: Mutex<HashMap<KernelId, Arc<Kernel>>>,
    shared_pool: Option<SharedKernelMap>,
}

/// Return the WGSL source string for `id`, pruning unused ESP kernel families and applying
/// per-tier angular constants so DX12/FXC/WARP compiles only the active entry point's code.
pub(crate) fn kernel_source(id: KernelId) -> String {
    fn strip_section(src: &mut String, begin_marker: &str, end_marker: &str) {
        let start = src
            .find(begin_marker)
            .unwrap_or_else(|| panic!("missing WGSL section marker: {begin_marker}"));
        let end_rel = src[start..]
            .find(end_marker)
            .unwrap_or_else(|| panic!("missing WGSL section marker: {end_marker}"));
        let mut end = start + end_rel + end_marker.len();
        if src[end..].starts_with("\r\n") {
            end += 2;
        } else if src[end..].starts_with('\n') {
            end += 1;
        }
        src.replace_range(start..end, "");
    }

    let build_esp = |is_grid: bool, strip: &[(&str, &str)]| -> String {
        let mut src = super::esp::ESP_WGSL.to_string();
        if is_grid {
            strip_section(
                &mut src,
                "// --- BEGIN ESP_POINTS_BINDING ---",
                "// --- END ESP_POINTS_BINDING ---",
            );
            strip_section(
                &mut src,
                "// --- BEGIN ESP_POINTS_HELPER ---",
                "// --- END ESP_POINTS_HELPER ---",
            );
        } else {
            strip_section(
                &mut src,
                "// --- BEGIN ESP_GRID_HELPER ---",
                "// --- END ESP_GRID_HELPER ---",
            );
        }
        for &(b, e) in strip {
            strip_section(&mut src, b, e);
        }
        src
    };

    match id {
        KernelId::OrbitalGrid => super::orbitals::ORBITAL_WGSL.to_string(),
        KernelId::DensityOrbitalsGrid | KernelId::DensityMatrixGrid => {
            super::density::DENSITY_WGSL.to_string()
        }
        KernelId::EspMultipolePoints | KernelId::EspMultipoleGrid => {
            let is_grid = matches!(id, KernelId::EspMultipoleGrid);
            let unused_ep = if is_grid {
                ("// --- BEGIN ESP_MP_POINTS_EP ---", "// --- END ESP_MP_POINTS_EP ---")
            } else {
                ("// --- BEGIN ESP_MP_GRID_EP ---", "// --- END ESP_MP_GRID_EP ---")
            };
            build_esp(
                is_grid,
                &[
                    ("// --- BEGIN ESP_TIER_BINDINGS ---", "// --- END ESP_TIER_BINDINGS ---"),
                    ("// --- BEGIN ESP_BOYS_COMMON ---", "// --- END ESP_BOYS_COMMON ---"),
                    ("// --- BEGIN ESP_TIER0_SECTION ---", "// --- END ESP_TIER0_SECTION ---"),
                    (
                        "// --- BEGIN ESP_TIER_HIGH_SECTION ---",
                        "// --- END ESP_TIER_HIGH_SECTION ---",
                    ),
                    unused_ep,
                ],
            )
            .replace(
                "@group(0) @binding(7) var<storage, read> moments: array<f32>;",
                "@group(0) @binding(3) var<storage, read> moments: array<f32>;",
            )
        }
        KernelId::EspTier0Points | KernelId::EspTier0Grid => {
            let is_grid = matches!(id, KernelId::EspTier0Grid);
            let unused_ep = if is_grid {
                ("// --- BEGIN ESP_T0_POINTS_EP ---", "// --- END ESP_T0_POINTS_EP ---")
            } else {
                ("// --- BEGIN ESP_T0_GRID_EP ---", "// --- END ESP_T0_GRID_EP ---")
            };
            build_esp(
                is_grid,
                &[
                    ("// --- BEGIN ESP_MP_BINDINGS ---", "// --- END ESP_MP_BINDINGS ---"),
                    (
                        "// --- BEGIN ESP_MULTIPOLE_SECTION ---",
                        "// --- END ESP_MULTIPOLE_SECTION ---",
                    ),
                    (
                        "// --- BEGIN ESP_TIER_HIGH_SECTION ---",
                        "// --- END ESP_TIER_HIGH_SECTION ---",
                    ),
                    unused_ep,
                ],
            )
        }
        KernelId::EspTier1Points
        | KernelId::EspTier1Grid
        | KernelId::EspTier2Points
        | KernelId::EspTier2Grid
        | KernelId::EspTier3Points
        | KernelId::EspTier3Grid => {
            let is_grid = matches!(
                id,
                KernelId::EspTier1Grid | KernelId::EspTier2Grid | KernelId::EspTier3Grid
            );
            let unused_ep = if is_grid {
                ("// --- BEGIN ESP_TH_POINTS_EP ---", "// --- END ESP_TH_POINTS_EP ---")
            } else {
                ("// --- BEGIN ESP_TH_GRID_EP ---", "// --- END ESP_TH_GRID_EP ---")
            };
            let src = build_esp(
                is_grid,
                &[
                    ("// --- BEGIN ESP_MP_BINDINGS ---", "// --- END ESP_MP_BINDINGS ---"),
                    (
                        "// --- BEGIN ESP_MULTIPOLE_SECTION ---",
                        "// --- END ESP_MULTIPOLE_SECTION ---",
                    ),
                    ("// --- BEGIN ESP_TIER0_SECTION ---", "// --- END ESP_TIER0_SECTION ---"),
                    unused_ep,
                ],
            );
            match id {
                KernelId::EspTier1Points | KernelId::EspTier1Grid => src
                    .replace("const MAX_L: u32 = 8u;", "const MAX_L: u32 = 4u;")
                    .replace("const MAX_R: u32 = 165u;", "const MAX_R: u32 = 35u;"),
                KernelId::EspTier2Points | KernelId::EspTier2Grid => src,
                KernelId::EspTier3Points => src
                    .replace("const MAX_L: u32 = 8u;", "const MAX_L: u32 = 12u;")
                    .replace("const MAX_R: u32 = 165u;", "const MAX_R: u32 = 455u;")
                    .replace("const WG_POINTS: u32 = 64u;", "const WG_POINTS: u32 = 32u;"),
                KernelId::EspTier3Grid => src
                    .replace("const MAX_L: u32 = 8u;", "const MAX_L: u32 = 12u;")
                    .replace("const MAX_R: u32 = 165u;", "const MAX_R: u32 = 455u;")
                    .replace("const WG_GRID_Z: u32 = 4u;", "const WG_GRID_Z: u32 = 2u;"),
                _ => unreachable!(),
            }
        }
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn compile_kernel(device: &wgpu::Device, id: KernelId) -> Result<Kernel, (String, bool)> {
    let (label, entry_point, bgl_entries, out_binding, points_binding, wg_size, uniform_kind): (
        &str,
        &str,
        Vec<wgpu::BindGroupLayoutEntry>,
        u32,
        Option<u32>,
        [u32; 3],
        UniformKind,
    ) = match id {
        KernelId::OrbitalGrid => (
            "CMDView Orbital Compute",
            "cs_orbital",
            vec![
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
            ],
            5,
            None,
            [4, 4, 4],
            UniformKind::Grid,
        ),
        KernelId::DensityOrbitalsGrid => (
            "CMDView Density Orbitals Compute",
            "cs_density_orbitals",
            vec![
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
            5,
            None,
            [4, 4, 4],
            UniformKind::Grid,
        ),
        KernelId::DensityMatrixGrid => (
            "CMDView Density Matrix Compute",
            "cs_density_matrix",
            vec![
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, true),
                storage_entry(7, false),
            ],
            5,
            None,
            [4, 4, 4],
            UniformKind::Grid,
        ),
        KernelId::EspMultipolePoints => (
            "CMDView ESP Multipole Points Compute",
            "cs_esp_multipole_points",
            vec![
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(5, false),
            ],
            5,
            Some(1),
            [64, 1, 1],
            UniformKind::Esp,
        ),
        KernelId::EspMultipoleGrid => (
            "CMDView ESP Multipole Grid Compute",
            "cs_esp_multipole_grid",
            vec![
                uniform_entry(0),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(5, false),
            ],
            5,
            None,
            [4, 4, 4],
            UniformKind::Esp,
        ),
        KernelId::EspTier0Points => (
            "CMDView ESP Tier0 Points Compute",
            "cs_esp_tier0_points",
            vec![
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
            5,
            Some(1),
            [64, 1, 1],
            UniformKind::Esp,
        ),
        KernelId::EspTier1Points => (
            "CMDView ESP Tier1 Points Compute",
            "cs_esp_tier_points",
            vec![
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
            5,
            Some(1),
            [64, 1, 1],
            UniformKind::Esp,
        ),
        KernelId::EspTier2Points => (
            "CMDView ESP Tier2 Points Compute",
            "cs_esp_tier_points",
            vec![
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
            5,
            Some(1),
            [64, 1, 1],
            UniformKind::Esp,
        ),
        KernelId::EspTier3Points => (
            "CMDView ESP Tier3 Points Compute",
            "cs_esp_tier_points",
            vec![
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
            5,
            Some(1),
            [32, 1, 1],
            UniformKind::Esp,
        ),
        KernelId::EspTier0Grid => (
            "CMDView ESP Tier0 Grid Compute",
            "cs_esp_tier0_grid",
            vec![
                uniform_entry(0),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
            5,
            None,
            [4, 4, 4],
            UniformKind::Esp,
        ),
        KernelId::EspTier1Grid => (
            "CMDView ESP Tier1 Grid Compute",
            "cs_esp_tier_grid",
            vec![
                uniform_entry(0),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
            5,
            None,
            [4, 4, 4],
            UniformKind::Esp,
        ),
        KernelId::EspTier2Grid => (
            "CMDView ESP Tier2 Grid Compute",
            "cs_esp_tier_grid",
            vec![
                uniform_entry(0),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
            5,
            None,
            [4, 4, 4],
            UniformKind::Esp,
        ),
        KernelId::EspTier3Grid => (
            "CMDView ESP Tier3 Grid Compute",
            "cs_esp_tier_grid",
            vec![
                uniform_entry(0),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, true),
            ],
            5,
            None,
            [4, 4, 2],
            UniformKind::Esp,
        ),
    };

    let src = kernel_source(id);
    let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &bgl_entries,
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = crate::gpu::with_shader_compile_lock(|| {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some(entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    });

    let oom_err = block_on(oom_scope.pop());
    let val_err = block_on(val_scope.pop());
    if let Some(err) = val_err.or(oom_err) {
        return Err((format!("Kernel {id:?} compile error: {err}"), true));
    }

    Ok(Kernel {
        pipeline,
        bgl,
        out_binding,
        points_binding,
        wg_size,
        uniform_kind,
    })
}

impl KernelCache {
    #[cfg(test)]
    pub(crate) fn with_shared_pool(pool: SharedKernelMap) -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            shared_pool: Some(pool),
        }
    }

    /// Retrieve or compile and cache the requested compute kernel on `device`.
    #[cfg(test)]
    pub(crate) fn get(&self, device: &wgpu::Device, id: KernelId) -> Result<Arc<Kernel>, String> {
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "Kernel cache mutex poisoned".to_string())?;
        if let Some(k) = entries.get(&id) {
            return Ok(Arc::clone(k));
        }
        if let Some(pool) = &self.shared_pool {
            let mut shared = pool
                .lock()
                .map_err(|_| "Shared kernel pool mutex poisoned".to_string())?;
            if let Some(k) = shared.get(&id) {
                let cloned = Arc::clone(k);
                entries.insert(id, Arc::clone(&cloned));
                return Ok(cloned);
            }
            let compiled = Arc::new(compile_kernel(device, id).map_err(|(msg, _)| msg)?);
            shared.insert(id, Arc::clone(&compiled));
            entries.insert(id, Arc::clone(&compiled));
            return Ok(compiled);
        }
        let compiled = Arc::new(compile_kernel(device, id).map_err(|(msg, _)| msg)?);
        entries.insert(id, Arc::clone(&compiled));
        Ok(compiled)
    }

    /// Retrieve or compile and cache the requested compute kernel on `dev`, marking `dev` failed
    /// if a Validation or OutOfMemory error scope triggers during compilation.
    pub(crate) fn get_checked(
        &self,
        dev: &super::device::ComputeDevice,
        id: KernelId,
    ) -> Result<Arc<Kernel>, String> {
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "Kernel cache mutex poisoned".to_string())?;
        if let Some(k) = entries.get(&id) {
            return Ok(Arc::clone(k));
        }
        if let Some(pool) = &self.shared_pool {
            let mut shared = pool
                .lock()
                .map_err(|_| "Shared kernel pool mutex poisoned".to_string())?;
            if let Some(k) = shared.get(&id) {
                let cloned = Arc::clone(k);
                entries.insert(id, Arc::clone(&cloned));
                return Ok(cloned);
            }
            return match compile_kernel(&dev.device, id) {
                Ok(kernel) => {
                    let compiled = Arc::new(kernel);
                    shared.insert(id, Arc::clone(&compiled));
                    entries.insert(id, Arc::clone(&compiled));
                    Ok(compiled)
                }
                Err((msg, is_scope_err)) => {
                    if is_scope_err {
                        dev.mark_failed(msg.clone());
                    }
                    Err(msg)
                }
            };
        }
        match compile_kernel(&dev.device, id) {
            Ok(kernel) => {
                let compiled = Arc::new(kernel);
                entries.insert(id, Arc::clone(&compiled));
                Ok(compiled)
            }
            Err((msg, is_scope_err)) => {
                if is_scope_err {
                    dev.mark_failed(msg.clone());
                }
                Err(msg)
            }
        }
    }

    /// Number of successfully compiled kernels held in this cache.
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.entries.lock().map(|g| g.len()).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::compute::device::ComputeDevice;
    use std::sync::Arc;

    #[test]
    fn kernel_source_returns_non_empty_wgsl_for_all_variants() {
        for id in KernelId::ALL {
            assert!(!kernel_source(id).is_empty(), "empty WGSL for {id:?}");
        }
    }

    #[test]
    fn kernel_cache_reuses_compiled_pipeline_for_all_variants() {
        let allow_sw = std::env::var("CMDVIEW_ALLOW_SOFTWARE_GPU")
            .ok()
            .is_some_and(|v| v == "1");
        let Ok(dev) = ComputeDevice::open_headless(allow_sw) else {
            return;
        };
        for (i, &id) in KernelId::ALL.iter().enumerate() {
            let k1 = dev
                .kernels
                .get(&dev.device, id)
                .unwrap_or_else(|e| panic!("compile {id:?} failed: {e}"));
            let k2 = dev
                .kernels
                .get(&dev.device, id)
                .unwrap_or_else(|e| panic!("cached {id:?} failed: {e}"));
            assert!(Arc::ptr_eq(&k1, &k2));
            assert_eq!(dev.kernels.len(), i + 1);
        }
    }
}
