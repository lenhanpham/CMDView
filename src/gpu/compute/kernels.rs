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
    pub(crate) const ESP_POINTS: [KernelId; 5] = [
        KernelId::EspMultipolePoints,
        KernelId::EspTier0Points,
        KernelId::EspTier1Points,
        KernelId::EspTier2Points,
        KernelId::EspTier3Points,
    ];

    pub(crate) const ESP_GRID: [KernelId; 5] = [
        KernelId::EspMultipoleGrid,
        KernelId::EspTier0Grid,
        KernelId::EspTier1Grid,
        KernelId::EspTier2Grid,
        KernelId::EspTier3Grid,
    ];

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
    pub(crate) acc_binding: Option<u32>,
    pub(crate) boys_binding: Option<u32>,
    pub(crate) rys_binding: Option<u32>,
    pub(crate) wg_size: [u32; 3],
    pub(crate) uniform_kind: UniformKind,
}

pub(crate) type SharedKernelMap =
    Arc<Mutex<HashMap<(KernelId, super::device::ShaderCaps), Arc<Kernel>>>>;

/// Per-device cache of compiled compute kernels; caches only after error-free compilation.
#[derive(Default)]
pub(crate) struct KernelCache {
    entries: Mutex<HashMap<(KernelId, super::device::ShaderCaps), Arc<Kernel>>>,
    shared_pool: Option<SharedKernelMap>,
}

const ESP_FX_I64_WGSL: &str = r#"
fn fx_zero() -> vec4<u32> {
    return vec4<u32>(0u, 0u, 0u, 0u);
}

fn fx_extract_u64_top24(lo32: u32, hi32: u32, msb: i32) -> f32 {
    let shift = msb - 23;
    if (shift <= 0) {
        return f32(lo32) * bitcast<f32>(95u << 23u);
    }
    var top24 = 0u;
    if (shift < 32) {
        let sh = u32(shift);
        top24 = lo32 >> sh;
        if (sh != 0u) {
            top24 = top24 | (hi32 << (32u - sh));
        }
    } else {
        top24 = hi32 >> u32(shift - 32);
    }
    top24 = top24 & 0xFFFFFFu;
    return f32(top24) * bitcast<f32>(u32(shift + 95) << 23u);
}

fn fx_u64_msb(lo32: u32, hi32: u32) -> i32 {
    if (hi32 != 0u) {
        return 32 + i32(firstLeadingBit(hi32));
    }
    if (lo32 != 0u) {
        return i32(firstLeadingBit(lo32));
    }
    return -1;
}

fn fx_add_f32(acc: vec4<u32>, x: f32) -> vec4<u32> {
    let ux = bitcast<u32>(x);
    let exp = (ux >> 23u) & 0xFFu;
    if (exp == 0xFFu) {
        return vec4<u32>(acc.x, acc.y, 0u, 1u);
    }
    if (exp == 0u) {
        return acc;
    }
    let bit_pos = i32(exp) - 118;
    if (bit_pos <= -25) {
        return acc;
    }
    if (bit_pos >= 40) {
        return vec4<u32>(acc.x, acc.y, 0u, 1u);
    }
    let mant = (ux & 0x7FFFFFu) | 0x800000u;
    var mag: u64 = u64(0u);
    if (bit_pos >= 0) {
        mag = u64(mant) << u32(bit_pos);
    } else {
        let rsh = u32(-bit_pos);
        if (rsh == 24u) {
            mag = u64(select(0u, 1u, mant > 0x800000u));
        } else {
            let q = mant >> rsh;
            let rem = mant & ((1u << rsh) - 1u);
            let half = 1u << (rsh - 1u);
            let up = select(0u, 1u, (rem > half) || (rem == half && (q & 1u) != 0u));
            mag = u64(q + up);
        }
    }
    let neg = (ux & 0x80000000u) != 0u;
    let term: i64 = select(i64(mag), -i64(mag), neg);
    let a_u64: u64 = (u64(acc.y) << 32u) | u64(acc.x);
    let a_i64: i64 = i64(a_u64);
    let sum_i64: i64 = a_i64 + term;
    let zero64: i64 = i64(0);
    let same_sign = (a_i64 >= zero64 && term >= zero64) || (a_i64 < zero64 && term < zero64);
    let flip_sign = (a_i64 >= zero64 && sum_i64 < zero64) || (a_i64 < zero64 && sum_i64 >= zero64);
    let ovf = select(acc.w, 1u, same_sign && flip_sign);
    let s_u64: u64 = u64(sum_i64);
    return vec4<u32>(u32(s_u64), u32(s_u64 >> 32u), 0u, ovf);
}

fn fx_to_df32(acc: vec4<u32>) -> vec2<f32> {
    if (acc.w != 0u) {
        return vec2<f32>(bitcast<f32>(0x7FC00000u), 0.0);
    }
    let a_u64: u64 = (u64(acc.y) << 32u) | u64(acc.x);
    let a_i64: i64 = i64(a_u64);
    let neg = a_i64 < i64(0);
    let mag_u64: u64 = select(a_u64, u64(0u) - a_u64, neg);
    let lo32 = u32(mag_u64);
    let hi32 = u32(mag_u64 >> 32u);
    let msb = fx_u64_msb(lo32, hi32);
    if (msb < 0) {
        return vec2<f32>(0.0, 0.0);
    }
    let hi_mag = fx_extract_u64_top24(lo32, hi32, msb);
    let shift = msb - 23;
    var lo_mag = 0.0;
    if (shift > 0) {
        var r0 = lo32;
        var r1 = hi32;
        if (shift < 32) {
            r0 = lo32 & ((1u << u32(shift)) - 1u);
            r1 = 0u;
        } else {
            r1 = hi32 & ((1u << u32(shift - 32)) - 1u);
        }
        let msb2 = fx_u64_msb(r0, r1);
        if (msb2 >= 0) {
            lo_mag = fx_extract_u64_top24(r0, r1, msb2);
        }
    }
    let sgn = select(1.0, -1.0, neg);
    return vec2<f32>(sgn * hi_mag, sgn * lo_mag);
}
"#;

const ESP_SUBGROUP_POINTS_HELPER_WGSL: &str = r#"
var<workgroup> wg_lo: array<vec3<f32>, 64>;
var<workgroup> wg_hi: array<vec3<f32>, 64>;
var<workgroup> wg_brick_lo: vec3<f32>;
var<workgroup> wg_brick_hi: vec3<f32>;

fn compute_canonical_point_brick_wg(
    lid: u32,
    is_active: bool,
    c: vec3<f32>,
    out_lo: ptr<function, vec3<f32>>,
    out_hi: ptr<function, vec3<f32>>,
) {
    let my_lo = select(vec3<f32>(INF_POS), c, is_active);
    let my_hi = select(vec3<f32>(-INF_POS), c, is_active);
    let sg_lo = subgroupMin(my_lo);
    let sg_hi = subgroupMax(my_hi);
    let elected = lid == subgroupBroadcastFirst(lid);
    wg_lo[lid] = select(vec3<f32>(INF_POS), sg_lo, elected);
    wg_hi[lid] = select(vec3<f32>(-INF_POS), sg_hi, elected);
    workgroupBarrier();
    if (lid == 0u) {
        var lo0 = vec3<f32>(INF_POS);
        var hi0 = vec3<f32>(-INF_POS);
        for (var k = 0u; k < 64u; k = k + 1u) {
            if (wg_lo[k].x < INF_POS) {
                lo0 = min(lo0, wg_lo[k]);
                hi0 = max(hi0, wg_hi[k]);
            }
        }
        let has_any = lo0.x <= hi0.x;
        wg_brick_lo = select(vec3<f32>(0.0), lo0 - vec3<f32>(1e-5), has_any);
        wg_brick_hi = select(vec3<f32>(0.0), hi0 + vec3<f32>(1e-5), has_any);
    }
    *out_lo = workgroupUniformLoad(&wg_brick_lo);
    *out_hi = workgroupUniformLoad(&wg_brick_hi);
}
"#;




const ESP_SUBGROUP_LEAF_NEAR_COUNT_WGSL: &str = r#"
fn load_near_count_leaf_wg(lid: u32) -> u32 {
    var sg_cnt = 0u;
    if (lid == subgroupBroadcastFirst(lid)) {
        sg_cnt = atomicLoad(&wg_near_count);
    }
    return subgroupBroadcastFirst(sg_cnt);
}
"#;

const ESP_SUBGROUP_TILE_WSPAN_WGSL: &str = r#"
fn load_tile_weight_span_wg(lid: u32, tile_len: u32) -> vec2<u32> {
    var sg_span = vec2<u32>(0u);
    if (lid == subgroupBroadcastFirst(lid)) {
        let w_base_0 = wg_pair_info[0].x;
        let last_inf = wg_pair_info[tile_len - 1u];
        sg_span = vec2<u32>(w_base_0, (last_inf.x + last_inf.y) - w_base_0);
    }
    return subgroupBroadcastFirst(sg_span);
}
"#;

/// Return the baseline (`ShaderCaps::default()`) WGSL source string for `id`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn kernel_source(id: KernelId) -> String {
    kernel_source_with_caps(id, super::device::ShaderCaps::default())
}

/// Return the WGSL source string for `id` specialized for `caps`, pruning unused ESP kernel
/// families and applying per-tier angular constants.
pub(crate) fn kernel_source_with_caps(
    id: KernelId,
    caps: super::device::ShaderCaps,
) -> String {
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
        let replace_section =
            |src: &mut String, begin_marker: &str, end_marker: &str, repl: &str| {
                let start = src
                    .find(begin_marker)
                    .unwrap_or_else(|| panic!("missing WGSL section marker: {begin_marker}"));
                let end_rel = src[start..]
                    .find(end_marker)
                    .unwrap_or_else(|| panic!("missing WGSL section marker: {end_marker}"));
                let end = start + end_rel + end_marker.len();
                src.replace_range(start..end, repl.trim());
            };
        if caps.int64 {
            replace_section(
                &mut src,
                "// --- BEGIN ESP_FX96_SECTION ---",
                "// --- END ESP_FX96_SECTION ---",
                ESP_FX_I64_WGSL,
            );
        }
        if caps.subgroup {
            if !is_grid {
                replace_section(
                    &mut src,
                    "// --- BEGIN ESP_POINTS_HELPER ---",
                    "// --- END ESP_POINTS_HELPER ---",
                    ESP_SUBGROUP_POINTS_HELPER_WGSL,
                );
            }
            if src.contains("// --- BEGIN ESP_NEAR_COUNT_LEAF_LOAD ---") {
                replace_section(
                    &mut src,
                    "// --- BEGIN ESP_NEAR_COUNT_LEAF_LOAD ---",
                    "// --- END ESP_NEAR_COUNT_LEAF_LOAD ---",
                    ESP_SUBGROUP_LEAF_NEAR_COUNT_WGSL,
                );
            }
            if src.contains("// --- BEGIN ESP_TILE_WSPAN_LOAD ---") {
                replace_section(
                    &mut src,
                    "// --- BEGIN ESP_TILE_WSPAN_LOAD ---",
                    "// --- END ESP_TILE_WSPAN_LOAD ---",
                    ESP_SUBGROUP_TILE_WSPAN_WGSL,
                );
            }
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
                    ("// --- BEGIN ESP_BOYS_BINDING ---", "// --- END ESP_BOYS_BINDING ---"),
                    ("// --- BEGIN ESP_RYS_BINDING ---", "// --- END ESP_RYS_BINDING ---"),
                    ("// --- BEGIN ESP_TIER_WG ---", "// --- END ESP_TIER_WG ---"),
                    ("// --- BEGIN ESP_DENSE_WG ---", "// --- END ESP_DENSE_WG ---"),
                    ("// --- BEGIN ESP_BOYS_COMMON ---", "// --- END ESP_BOYS_COMMON ---"),
                    ("// --- BEGIN ESP_PAIR_COMMON ---", "// --- END ESP_PAIR_COMMON ---"),
                    ("// --- BEGIN ESP_L2P_FALLBACK ---", "// --- END ESP_L2P_FALLBACK ---"),
                    (
                        "// --- BEGIN ESP_DENSE_ACC_SECTION ---",
                        "// --- END ESP_DENSE_ACC_SECTION ---",
                    ),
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
            .replace(
                "// --- ESP_GENERATED_L2P ---",
                &super::esp_codegen::gen_l2p_wgsl(crate::chem::esp_local::P_LOC),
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
                    ("// --- BEGIN ESP_RYS_BINDING ---", "// --- END ESP_RYS_BINDING ---"),
                    ("// --- BEGIN ESP_DENSE_FALLBACK ---", "// --- END ESP_DENSE_FALLBACK ---"),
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
            .replace(
                "// --- ESP_GENERATED_PAIR_EVAL ---",
                &super::esp_codegen::gen_tier_block_wgsl(0, 2),
            )
        }
        KernelId::EspTier1Points | KernelId::EspTier1Grid => {
            let is_grid = matches!(id, KernelId::EspTier1Grid);
            let unused_ep = if is_grid {
                ("// --- BEGIN ESP_TH_POINTS_EP ---", "// --- END ESP_TH_POINTS_EP ---")
            } else {
                ("// --- BEGIN ESP_TH_GRID_EP ---", "// --- END ESP_TH_GRID_EP ---")
            };
            build_esp(
                is_grid,
                &[
                    ("// --- BEGIN ESP_MP_BINDINGS ---", "// --- END ESP_MP_BINDINGS ---"),
                    ("// --- BEGIN ESP_RYS_BINDING ---", "// --- END ESP_RYS_BINDING ---"),
                    ("// --- BEGIN ESP_DENSE_FALLBACK ---", "// --- END ESP_DENSE_FALLBACK ---"),
                    (
                        "// --- BEGIN ESP_MULTIPOLE_SECTION ---",
                        "// --- END ESP_MULTIPOLE_SECTION ---",
                    ),
                    ("// --- BEGIN ESP_TIER0_SECTION ---", "// --- END ESP_TIER0_SECTION ---"),
                    unused_ep,
                ],
            )
            .replace("const WMAX: u32 = 10u;", "const WMAX: u32 = 35u;")
            .replace(
                "// --- ESP_GENERATED_PAIR_EVAL ---",
                &super::esp_codegen::gen_tier_block_wgsl(3, 4),
            )
        }
        KernelId::EspTier2Points
        | KernelId::EspTier2Grid
        | KernelId::EspTier3Points
        | KernelId::EspTier3Grid => {
            let is_grid = matches!(id, KernelId::EspTier2Grid | KernelId::EspTier3Grid);
            let unused_ep = if is_grid {
                ("// --- BEGIN ESP_TH_POINTS_EP ---", "// --- END ESP_TH_POINTS_EP ---")
            } else {
                ("// --- BEGIN ESP_TH_GRID_EP ---", "// --- END ESP_TH_GRID_EP ---")
            };
            let src = build_esp(
                is_grid,
                &[
                    ("// --- BEGIN ESP_MP_BINDINGS ---", "// --- END ESP_MP_BINDINGS ---"),
                    ("// --- BEGIN ESP_BOYS_BINDING ---", "// --- END ESP_BOYS_BINDING ---"),
                    ("// --- BEGIN ESP_BOYS_COMMON ---", "// --- END ESP_BOYS_COMMON ---"),
                    ("// --- BEGIN ESP_DENSE_FALLBACK ---", "// --- END ESP_DENSE_FALLBACK ---"),
                    (
                        "// --- BEGIN ESP_MULTIPOLE_SECTION ---",
                        "// --- END ESP_MULTIPOLE_SECTION ---",
                    ),
                    ("// --- BEGIN ESP_TIER0_SECTION ---", "// --- END ESP_TIER0_SECTION ---"),
                    unused_ep,
                ],
            );
            match id {
                KernelId::EspTier2Points | KernelId::EspTier2Grid => src
                    .replace("const PAIR_TILE: u32 = 64u;", "const PAIR_TILE: u32 = 16u;")
                    .replace("const WMAX: u32 = 10u;", "const WMAX: u32 = 165u;")
                    .replace(
                        "// --- ESP_GENERATED_PAIR_EVAL ---",
                        &super::esp_codegen::gen_rys_tier_block_wgsl(5, 8),
                    ),
                KernelId::EspTier3Points | KernelId::EspTier3Grid => src
                    .replace("const PAIR_TILE: u32 = 64u;", "const PAIR_TILE: u32 = 4u;")
                    .replace("const WMAX: u32 = 10u;", "const WMAX: u32 = 455u;")
                    .replace(
                        "// --- ESP_GENERATED_PAIR_EVAL ---",
                        &super::esp_codegen::gen_rys_tier_block_wgsl(9, 12),
                    ),
                _ => unreachable!(),
            }
        }
    }
}

/// Resolve `wgpu::ShaderRuntimeChecks` for internal compute shaders from an optional
/// `CMDVIEW_SHADER_CHECKS` value (`"full"` restores `ShaderRuntimeChecks::checked()`).
pub(crate) fn compute_shader_checks_from(env: Option<&str>) -> wgpu::ShaderRuntimeChecks {
    if env.is_some_and(|v| v.trim().eq_ignore_ascii_case("full")) {
        wgpu::ShaderRuntimeChecks::checked()
    } else {
        wgpu::ShaderRuntimeChecks {
            force_loop_bounding: false,
            ..wgpu::ShaderRuntimeChecks::checked()
        }
    }
}

/// Return `wgpu::ShaderRuntimeChecks` for internal compute shaders, disabling injected Naga
/// loop-bounding counters unless `CMDVIEW_SHADER_CHECKS=full` is set.
pub(crate) fn compute_shader_checks() -> wgpu::ShaderRuntimeChecks {
    let env = std::env::var("CMDVIEW_SHADER_CHECKS").ok();
    compute_shader_checks_from(env.as_deref())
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

/// Resolve the on-disk pipeline cache file path inside `base_dir` for `adapter_info`.
pub(crate) fn pipeline_cache_path_in(
    base_dir: &std::path::Path,
    adapter_info: &wgpu::AdapterInfo,
) -> Option<std::path::PathBuf> {
    wgpu::util::pipeline_cache_key(adapter_info)
        .map(|key| base_dir.join(format!("gpu-pipeline-cache-{key}.bin")))
}

/// Create a `wgpu::PipelineCache` when `Features::PIPELINE_CACHE` is enabled on `device`,
/// loading any existing cache file inside `base_dir` with `fallback: true` so corrupt,
/// stale, or foreign cache files are ignored cleanly.
pub(crate) fn pipeline_cache_in(
    device: &wgpu::Device,
    adapter_info: &wgpu::AdapterInfo,
    base_dir: Option<&std::path::Path>,
) -> (Option<wgpu::PipelineCache>, Option<std::path::PathBuf>) {
    if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
        return (None, None);
    }
    let path = base_dir.and_then(|dir| pipeline_cache_path_in(dir, adapter_info));
    let initial_data = path.as_ref().and_then(|p| std::fs::read(p).ok());

    let create_with = |bytes: Option<&[u8]>| -> Option<wgpu::PipelineCache> {
        let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let cache = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("CMDView Compute Pipeline Cache"),
                data: bytes,
                fallback: true,
            })
        };
        let oom_err = block_on(oom_scope.pop());
        let val_err = block_on(val_scope.pop());
        if val_err.or(oom_err).is_some() {
            None
        } else {
            Some(cache)
        }
    };

    let cache = match initial_data.as_deref() {
        Some(bytes) => create_with(Some(bytes)).or_else(|| create_with(None)),
        None => create_with(None),
    };
    let effective_path = if cache.is_some() { path } else { None };
    (cache, effective_path)
}

/// Create a `wgpu::PipelineCache` backed by `platform::config_dir()` when supported.
#[allow(dead_code)]
pub(crate) fn pipeline_cache(
    device: &wgpu::Device,
    adapter_info: &wgpu::AdapterInfo,
) -> Option<wgpu::PipelineCache> {
    pipeline_cache_in(
        device,
        adapter_info,
        crate::platform::config_dir().as_deref(),
    )
    .0
}

fn persist_pipeline_cache(cache: &wgpu::PipelineCache, path: &std::path::Path) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let Some(bytes) = cache.get_data() else {
        return;
    };
    let Some(parent) = path.parent() else {
        return;
    };
    if std::fs::create_dir_all(parent).is_err() {
        return;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let stem = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("gpu-pipeline-cache.bin");
    let tmp_path = parent.join(format!(".{stem}.{}.{seq}.tmp", std::process::id()));
    if std::fs::write(&tmp_path, &bytes).is_ok() && std::fs::rename(&tmp_path, path).is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
}



fn compile_kernel_with_cache(
    device: &wgpu::Device,
    id: KernelId,
    caps: super::device::ShaderCaps,
    cache: Option<&wgpu::PipelineCache>,
    cache_path: Option<&std::path::Path>,
) -> Result<Kernel, (String, bool)> {
    let (
        label,
        entry_point,
        bgl_entries,
        out_binding,
        points_binding,
        acc_binding,
        boys_binding,
        rys_binding,
        wg_size,
        uniform_kind,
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
            None,
            None,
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
            None,
            None,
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
            None,
            None,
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
                storage_entry(8, false),
                storage_entry(10, true),
                storage_entry(11, true),
            ],
            5,
            Some(1),
            Some(8),
            None,
            None,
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
                storage_entry(8, false),
                storage_entry(10, true),
                storage_entry(11, true),
            ],
            5,
            None,
            Some(8),
            None,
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
                storage_entry(8, false),
                storage_entry(9, true),
            ],
            5,
            Some(1),
            Some(8),
            Some(9),
            None,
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
                storage_entry(8, false),
                storage_entry(9, true),
            ],
            5,
            Some(1),
            Some(8),
            Some(9),
            None,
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
                storage_entry(8, false),
                storage_entry(12, true),
            ],
            5,
            Some(1),
            Some(8),
            None,
            Some(12),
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
                storage_entry(8, false),
                storage_entry(12, true),
            ],
            5,
            Some(1),
            Some(8),
            None,
            Some(12),
            [64, 1, 1],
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
                storage_entry(8, false),
                storage_entry(9, true),
            ],
            5,
            None,
            Some(8),
            Some(9),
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
                storage_entry(8, false),
                storage_entry(9, true),
            ],
            5,
            None,
            Some(8),
            Some(9),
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
                storage_entry(8, false),
                storage_entry(12, true),
            ],
            5,
            None,
            Some(8),
            None,
            Some(12),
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
                storage_entry(8, false),
                storage_entry(12, true),
            ],
            5,
            None,
            Some(8),
            None,
            Some(12),
            [4, 4, 4],
            UniformKind::Esp,
        ),
    };

    let src = kernel_source_with_caps(id, caps);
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
        let shader = unsafe {
            device.create_shader_module_trusted(
                wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                },
                compute_shader_checks(),
            )
        };
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some(entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache,
        })
    });

    let oom_err = block_on(oom_scope.pop());
    let val_err = block_on(val_scope.pop());
    if let Some(err) = val_err.or(oom_err) {
        return Err((format!("Kernel {id:?} compile error: {err}"), true));
    }
    if let (Some(c), Some(p)) = (cache, cache_path) {
        persist_pipeline_cache(c, p);
    }

    Ok(Kernel {
        pipeline,
        bgl,
        out_binding,
        points_binding,
        acc_binding,
        boys_binding,
        rys_binding,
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

    /// Retrieve or compile and cache the requested compute kernel on `dev`, marking `dev` failed
    /// if a Validation or OutOfMemory error scope triggers during compilation.
    pub(crate) fn get_checked(
        &self,
        dev: &super::device::ComputeDevice,
        id: KernelId,
    ) -> Result<Arc<Kernel>, String> {
        let key = (id, dev.caps);
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| "Kernel cache mutex poisoned".to_string())?;
        if let Some(k) = entries.get(&key) {
            return Ok(Arc::clone(k));
        }
        if let Some(pool) = &self.shared_pool {
            let mut shared = pool
                .lock()
                .map_err(|_| "Shared kernel pool mutex poisoned".to_string())?;
            if let Some(k) = shared.get(&key) {
                let cloned = Arc::clone(k);
                entries.insert(key, Arc::clone(&cloned));
                return Ok(cloned);
            }
            return match compile_kernel_with_cache(
                &dev.device,
                id,
                dev.caps,
                dev.pipeline_cache.as_deref(),
                dev.pipeline_cache_path.as_deref(),
            ) {
                Ok(kernel) => {
                    let compiled = Arc::new(kernel);
                    shared.insert(key, Arc::clone(&compiled));
                    entries.insert(key, Arc::clone(&compiled));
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
        match compile_kernel_with_cache(
            &dev.device,
            id,
            dev.caps,
            dev.pipeline_cache.as_deref(),
            dev.pipeline_cache_path.as_deref(),
        ) {
            Ok(kernel) => {
                let compiled = Arc::new(kernel);
                entries.insert(key, Arc::clone(&compiled));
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
                .get_checked(&dev, id)
                .unwrap_or_else(|e| panic!("compile {id:?} failed: {e}"));
            let k2 = dev
                .kernels
                .get_checked(&dev, id)
                .unwrap_or_else(|e| panic!("cached {id:?} failed: {e}"));
            assert!(Arc::ptr_eq(&k1, &k2));
            assert_eq!(dev.kernels.len(), i + 1);
        }
    }

    fn block_has_break_or_return(block: &[naga::Statement]) -> bool {
        block.iter().any(|st| match st {
            naga::Statement::Break | naga::Statement::Return { .. } => true,
            naga::Statement::Block(inner) => block_has_break_or_return(inner),
            naga::Statement::If { accept, reject, .. } => {
                block_has_break_or_return(accept) || block_has_break_or_return(reject)
            }
            naga::Statement::Switch { cases, .. } => {
                cases.iter().any(|c| block_has_break_or_return(&c.body))
            }
            _ => false,
        })
    }

    fn audit_wgsl_loops_bounded(src: &str) -> Result<(), String> {
        let compact: String = src.chars().filter(|c| !c.is_whitespace()).collect();
        if compact.contains("while(true)") {
            return Err("contains literal while (true)".to_string());
        }
        let module = naga::front::wgsl::parse_str(src)
            .map_err(|e| format!("WGSL parse failed: {}", e.emit_to_string(src)))?;

        fn check_block(
            fn_name: &str,
            exprs: &naga::Arena<naga::Expression>,
            block: &[naga::Statement],
        ) -> Result<(), String> {
            for st in block {
                match st {
                    naga::Statement::Block(inner) => check_block(fn_name, exprs, inner)?,
                    naga::Statement::If { accept, reject, .. } => {
                        check_block(fn_name, exprs, accept)?;
                        check_block(fn_name, exprs, reject)?;
                    }
                    naga::Statement::Switch { cases, .. } => {
                        for c in cases {
                            check_block(fn_name, exprs, &c.body)?;
                        }
                    }
                    naga::Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    } => {
                        let has_break_if = break_if.is_some_and(|h| {
                            !matches!(exprs[h], naga::Expression::Literal(naga::Literal::Bool(false)))
                        });
                        let first_non_emit_breaks = body
                            .iter()
                            .find(|s| !matches!(s, naga::Statement::Emit(_)))
                            .is_some_and(|first| match first {
                                naga::Statement::If {
                                    condition,
                                    accept,
                                    reject,
                                } => {
                                    let const_false = matches!(
                                        exprs[*condition],
                                        naga::Expression::Literal(naga::Literal::Bool(false))
                                    );
                                    let const_true = matches!(
                                        exprs[*condition],
                                        naga::Expression::Literal(naga::Literal::Bool(true))
                                    );
                                    (!const_false && block_has_break_or_return(accept))
                                        || (!const_true && block_has_break_or_return(reject))
                                }
                                _ => false,
                            });
                        let top_level_if_breaks = body.iter().any(|s| match s {
                            naga::Statement::If {
                                condition,
                                accept,
                                reject,
                            } => {
                                let const_false = matches!(
                                    exprs[*condition],
                                    naga::Expression::Literal(naga::Literal::Bool(false))
                                );
                                let const_true = matches!(
                                    exprs[*condition],
                                    naga::Expression::Literal(naga::Literal::Bool(true))
                                );
                                (!const_false && block_has_break_or_return(accept))
                                    || (!const_true && block_has_break_or_return(reject))
                            }
                            _ => false,
                        });
                        if !(has_break_if || first_non_emit_breaks || top_level_if_breaks) {
                            return Err(format!("unbounded loop in function `{fn_name}`"));
                        }
                        check_block(fn_name, exprs, body)?;
                        check_block(fn_name, exprs, continuing)?;
                    }
                    _ => {}
                }
            }
            Ok(())
        }

        for (_, f) in module.functions.iter() {
            let name = f.name.as_deref().unwrap_or("<anon>");
            check_block(name, &f.expressions, &f.body)?;
        }
        for ep in &module.entry_points {
            check_block(&ep.name, &ep.function.expressions, &ep.function.body)?;
        }
        Ok(())
    }

    #[test]
    fn compute_shader_checks_disable_only_loop_bounding() {
        let default_checks = compute_shader_checks_from(None);
        assert!(default_checks.bounds_checks);
        assert!(!default_checks.force_loop_bounding);
        assert!(default_checks.ray_query_initialization_tracking);
        assert!(default_checks.task_shader_dispatch_tracking);
        assert!(default_checks.mesh_shader_primitive_indices_clamp);
        assert!(default_checks.int_div_checks);

        let full_checks = compute_shader_checks_from(Some("full"));
        assert!(full_checks.bounds_checks);
        assert!(full_checks.force_loop_bounding);

        let other_checks = compute_shader_checks_from(Some("fast"));
        assert!(other_checks.bounds_checks);
        assert!(!other_checks.force_loop_bounding);
    }

    #[test]
    fn compute_wgsl_has_no_unbounded_loops() {
        assert!(
            audit_wgsl_loops_bounded("@compute @workgroup_size(1) fn bad() { loop { var x = 1u; x = x + 1u; } }")
                .is_err(),
            "audit must reject bare loop without break"
        );
        assert!(
            audit_wgsl_loops_bounded("@compute @workgroup_size(1) fn bad() { while (true) { var x = 1u; } }")
                .is_err(),
            "audit must reject while (true)"
        );

        for id in KernelId::ALL {
            let src = kernel_source(id);
            audit_wgsl_loops_bounded(&src)
                .unwrap_or_else(|e| panic!("Kernel {id:?} failed loop-termination audit: {e}"));
        }
        let _ = compute_shader_checks();
    }

    #[test]
    fn esp_workgroup_storage_within_16k_limit() {
        let mut layouter = naga::proc::Layouter::default();
        for id in KernelId::ALL {
            let src = kernel_source(id);
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{id:?} parse failed:\n{}", e.emit_to_string(&src)));
            layouter.clear();
            layouter
                .update(module.to_ctx())
                .unwrap_or_else(|e| panic!("{id:?} layout failed: {e:?}"));
            let mut wg_bytes = 0u32;
            for (_, gv) in module.global_variables.iter() {
                if gv.space == naga::AddressSpace::WorkGroup {
                    let layout = layouter[gv.ty];
                    wg_bytes = wg_bytes.div_ceil(layout.alignment.round_up(1))
                        * layout.alignment.round_up(1)
                        + layout.size;
                }
            }
            assert!(
                wg_bytes <= 16_384,
                "Kernel {id:?} workgroup storage {wg_bytes} B exceeds 16384 B WebGPU limit"
            );
        }
    }

    #[test]
    fn pipeline_cache_roundtrip_and_corrupt_file_ignored() {
        let allow_sw = std::env::var("CMDVIEW_ALLOW_SOFTWARE_GPU")
            .ok()
            .is_some_and(|v| v == "1");
        let tmp_dir = std::env::temp_dir().join(format!(
            "cmdview-pipeline-cache-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create temp cache dir");

        let Ok(dev) = ComputeDevice::open_headless_with_cache_dir(allow_sw, &tmp_dir) else {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return;
        };
        if !dev.device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            eprintln!("SKIP pipeline_cache_roundtrip_and_corrupt_file_ignored: PIPELINE_CACHE unsupported");
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return;
        }
        let info = dev
            .adapter_info()
            .expect("headless ComputeDevice must record AdapterInfo");
        let cache_file =
            pipeline_cache_path_in(&tmp_dir, info).expect("supported adapter has pipeline_cache_key");
        assert!(!cache_file.exists(), "cache file should not exist before compile");

        dev.kernels
            .get_checked(&dev, KernelId::EspMultipolePoints)
            .expect("compile EspMultipolePoints with empty cache");
        assert!(
            cache_file.exists(),
            "pipeline cache file should be written atomically after compile"
        );
        let written = std::fs::read(&cache_file).expect("read persisted cache");
        assert!(!written.is_empty(), "persisted pipeline cache should be non-empty");

        // Reloading from the valid persisted cache file succeeds cleanly.
        let dev_reload =
            ComputeDevice::open_headless_with_cache_dir(allow_sw, &tmp_dir).expect("reload device");
        dev_reload
            .kernels
            .get_checked(&dev_reload, KernelId::EspMultipolePoints)
            .expect("compile from reloaded pipeline cache");
        assert!(!dev_reload.has_failed());

        // Overwrite with corrupt/foreign bytes and verify fallback: true ignores it without error.
        std::fs::write(&cache_file, b"CORRUPT_FOREIGN_PIPELINE_CACHE_HEADER_0123456789")
            .expect("write corrupt cache file");
        let dev_corrupt = ComputeDevice::open_headless_with_cache_dir(allow_sw, &tmp_dir)
            .expect("corrupt cache file must be ignored via fallback: true");
        dev_corrupt
            .kernels
            .get_checked(&dev_corrupt, KernelId::EspTier0Points)
            .expect("compile after corrupt cache fallback");
        assert!(!dev_corrupt.has_failed());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn subgroup_tier_shader_keeps_workgroup_uniform_near_count() {
        let caps = super::super::device::ShaderCaps {
            int64: false,
            subgroup: true,
            timestamp: false,
        };
        let pts_src = kernel_source_with_caps(KernelId::EspTier0Points, caps);
        let grid_src = kernel_source_with_caps(KernelId::EspTier2Grid, caps);
        assert!(
            pts_src.contains("subgroupMin"),
            "subgroup points shader must still use subgroup AABB reduction"
        );
        assert!(
            pts_src.contains("return workgroupUniformLoad(&wg_count_uniform);")
                && !pts_src.contains("return subgroupBroadcastFirst(sg_cnt);"),
            "subgroup points shader must load near_cnt via workgroupUniformLoad for WGSL barrier uniformity"
        );
        assert!(
            grid_src.contains("return workgroupUniformLoad(&wg_count_uniform);")
                && !grid_src.contains("return subgroupBroadcastFirst(sg_cnt);"),
            "subgroup grid shader must load near_cnt via workgroupUniformLoad for WGSL barrier uniformity"
        );
    }

    #[test]
    fn shared_kernel_pool_isolates_distinct_shader_caps() {
        let allow_sw = std::env::var("CMDVIEW_ALLOW_SOFTWARE_GPU")
            .ok()
            .is_some_and(|v| v == "1");
        let Ok(base) = ComputeDevice::open_headless(allow_sw) else {
            return;
        };
        if !base.caps.int64 && !base.caps.subgroup {
            eprintln!("SKIP shared_kernel_pool_isolates_distinct_shader_caps: no optional shader caps");
            return;
        }
        let pool: SharedKernelMap = Arc::new(Mutex::new(HashMap::new()));
        let mut dev_off = ComputeDevice::open_headless(allow_sw)
            .expect("open off wrapper")
            .with_caps_override(super::super::device::ShaderCaps::default());
        Arc::get_mut(&mut dev_off).expect("unique off").kernels =
            KernelCache::with_shared_pool(Arc::clone(&pool));

        let mut dev_on = ComputeDevice::open_headless(allow_sw)
            .expect("open on wrapper")
            .with_caps_override(base.caps);
        Arc::get_mut(&mut dev_on).expect("unique on").kernels =
            KernelCache::with_shared_pool(Arc::clone(&pool));

        let k_off = dev_off
            .kernels
            .get_checked(&dev_off, KernelId::EspMultipolePoints)
            .expect("compile off");
        let k_on = dev_on
            .kernels
            .get_checked(&dev_on, KernelId::EspMultipolePoints)
            .expect("compile on");
        assert!(
            !Arc::ptr_eq(&k_off, &k_on),
            "SharedKernelMap must key compiled pipelines by (KernelId, ShaderCaps) so distinct caps never alias"
        );
    }
}
