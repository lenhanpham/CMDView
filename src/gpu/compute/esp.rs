//! GPU compute offload for analytic molecular electrostatic potential (ESP) using error-bounded
//! `L_mp = 6` far-field multipole contraction and angular-tiered near-field McMurchie-Davidson
//! Hermite pairs (`Tier 0`: `l_sum <= 2` register-only, `Tier 1`: `3..=4`, `Tier 2`: `5..=8`,
//! `Tier 3`: `9..=12`), accumulated in `vec2<f32>` double-float and streamed in `<= 64 MiB`
//! partitions.

use crate::chem::esp::{EspEvaluator, NUM_ESP_TIERS};
use crate::chem::esp_multipole::brick_pack_points;
use crate::chem::grid::{FieldKind, ScalarGrid};
use crate::chem::orbital_eval::{voxel_bohr, EvalControl, GridSpec};
use crate::chem::probes::{select_grid_probes, select_point_probes, within_tolerance, ProbeKind};
use crate::chem::screening::ScreeningAccuracy;
use crate::gpu::block_on::block_on;
use crate::gpu::bytes::as_bytes;
use crate::gpu::compute::device::ComputeDevice;
use crate::gpu::compute::esp_buffers::{EspGpuPlan, EspGpuTreeBuffers, EspTierBatch};
use crate::gpu::compute::kernels::{Kernel, KernelId};
use crate::gpu::compute::stream::{
    copy_df32_le_add_f64_with_stats, finalize_f64_to_f32, fits_storage,
    run_grid_chunks_add_df32_f64, run_grid_passes_chunked, run_point_chunks_add_df32_f64,
    run_point_passes_chunked, ComputeTimings, EspPassSpec, EspUniform, GridJob,
    ESP_FLAG_ACC_LOAD, ESP_FLAG_ACC_STORE,
};
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::{mpsc, Arc};
use std::time::Instant;

pub(crate) const ESP_WGSL: &str = include_str!("shaders/esp.wgsl");

const ESP_FLAG_FLAT_RANGE: u32 = 4;

/// Throughput measurement returned by GPU ESP pre-flight probe validation to seed `ChunkPlanner`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PreflightReport {
    pub(crate) ns_per_item: f64,
}

#[cfg(test)]
pub(crate) static FORCE_PASS_MAJOR: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn use_chunk_major(plan: &EspGpuPlan) -> bool {
    #[cfg(test)]
    if FORCE_PASS_MAJOR.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    !plan.is_streamed()
}

fn make_mp_bindings<'a>(
    plan: &'a EspGpuPlan,
    nodes_buf: &'a wgpu::Buffer,
    tree_bufs: &'a EspGpuTreeBuffers,
) -> [wgpu::BindGroupEntry<'a>; 4] {
    [
        wgpu::BindGroupEntry {
            binding: 2,
            resource: nodes_buf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 3,
            resource: plan.node_bufs.moments.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 10,
            resource: tree_bufs.clusters.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 11,
            resource: tree_bufs.cluster_moments.as_entire_binding(),
        },
    ]
}

#[inline]
fn mp_counts_meta(plan: &EspGpuPlan, tree_bufs: &EspGpuTreeBuffers) -> [u32; 4] {
    [
        tree_bufs.n_clusters,
        tree_bufs.sigma_bits,
        if tree_bufs.n_clusters > 0 {
            tree_bufs.m2l_v_offset.max(1)
        } else {
            0
        },
        plan.node_bufs.n_nodes,
    ]
}

struct CachedPassBindings<'a> {
    mp: [wgpu::BindGroupEntry<'a>; 4],
    mp_meta: [u32; 4],
    tiers: Vec<[wgpu::BindGroupEntry<'a>; 4]>,
}

impl<'a> CachedPassBindings<'a> {
    fn new(
        plan: &'a EspGpuPlan,
        nodes_buf: &'a wgpu::Buffer,
        tree_bufs: &'a EspGpuTreeBuffers,
        batches: &'a [EspTierBatch],
    ) -> Self {
        let mp = make_mp_bindings(plan, nodes_buf, tree_bufs);
        let mp_meta = mp_counts_meta(plan, tree_bufs);
        let tiers = batches
            .iter()
            .map(|batch| {
                [
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: nodes_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: plan.node_bufs.node_tier_ranges.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: batch.pairs.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: batch.terms.as_entire_binding(),
                    },
                ]
            })
            .collect();
        Self { mp, mp_meta, tiers }
    }

    fn specs<'b>(
        &'b self,
        plan: &'b EspGpuPlan,
        kernels: &'b EspKernels,
    ) -> Result<Vec<EspPassSpec<'b>>, String>
    where
        'a: 'b,
    {
        let mut passes =
            Vec::with_capacity(usize::from(plan.node_bufs.n_nodes > 0) + plan.partitions.len());
        if plan.node_bufs.n_nodes > 0 {
            passes.push(EspPassSpec {
                kernel: kernels.multipole_ref()?,
                bindings: &self.mp,
                counts_meta: self.mp_meta,
                flags_tier: [0, 0],
                seed_cost_per_item: multipole_seed_cost(plan),
            });
        }
        for (p_idx, spec) in plan.partitions.iter().enumerate() {
            passes.push(EspPassSpec {
                kernel: kernels.tier_ref(spec.tier)?,
                bindings: &self.tiers[p_idx],
                counts_meta: [
                    spec.node_range.start,
                    spec.pair_range.start as u32,
                    spec.pair_range.end as u32,
                    spec.node_range.end,
                ],
                flags_tier: [0, spec.tier as u32],
                seed_cost_per_item: spec.seed_cost,
            });
        }
        Ok(passes)
    }
}

struct EspKernels {
    multipole: Option<Arc<Kernel>>,
    tiers: [Option<Arc<Kernel>>; NUM_ESP_TIERS],
}

impl EspKernels {
    fn multipole_ref(&self) -> Result<&Kernel, String> {
        self.multipole
            .as_deref()
            .ok_or_else(|| "Missing ESP multipole kernel".to_string())
    }

    fn tier_ref(&self, tier: usize) -> Result<&Kernel, String> {
        self.tiers
            .get(tier)
            .and_then(Option::as_deref)
            .ok_or_else(|| format!("Missing ESP tier {tier} kernel"))
    }
}

fn tier_kernel_id(tier: usize, grid: bool) -> KernelId {
    match (tier, grid) {
        (0, false) => KernelId::EspTier0Points,
        (1, false) => KernelId::EspTier1Points,
        (2, false) => KernelId::EspTier2Points,
        (_, false) => KernelId::EspTier3Points,
        (0, true) => KernelId::EspTier0Grid,
        (1, true) => KernelId::EspTier1Grid,
        (2, true) => KernelId::EspTier2Grid,
        (_, true) => KernelId::EspTier3Grid,
    }
}

fn compile_needed_kernels(
    dev: &ComputeDevice,
    need_multipole: bool,
    need_tiers: [bool; NUM_ESP_TIERS],
    grid: bool,
) -> Result<EspKernels, String> {
    Ok(
        compile_needed_kernels_while(dev, need_multipole, need_tiers, grid, || true)?
            .expect("unconditional compile_needed_kernels_while must return Some"),
    )
}

fn compile_needed_kernels_while(
    dev: &ComputeDevice,
    need_multipole: bool,
    need_tiers: [bool; NUM_ESP_TIERS],
    grid: bool,
    keep_going: impl Fn() -> bool,
) -> Result<Option<EspKernels>, String> {
    let multipole = if need_multipole {
        if !keep_going() {
            return Ok(None);
        }
        let id = if grid {
            KernelId::EspMultipoleGrid
        } else {
            KernelId::EspMultipolePoints
        };
        Some(dev.kernels.get_checked(dev, id)?)
    } else {
        None
    };
    let mut tiers: [Option<Arc<Kernel>>; NUM_ESP_TIERS] = [None, None, None, None];
    for (tier, needed) in need_tiers.into_iter().enumerate() {
        if needed {
            if !keep_going() {
                return Ok(None);
            }
            tiers[tier] = Some(dev.kernels.get_checked(dev, tier_kernel_id(tier, grid))?);
        }
    }
    Ok(Some(EspKernels { multipole, tiers }))
}

fn effective_screening(ctrl: Option<&EvalControl>) -> ScreeningAccuracy {
    if ctrl.is_some_and(|c| c.exact) {
        ScreeningAccuracy::Exact
    } else {
        ctrl.map_or(ScreeningAccuracy::Standard, |c| c.screening)
    }
}

const ESP_MULTIPOLE_SEED_NS_PER_NODE: f64 = 1.6;

fn multipole_seed_cost(plan: &EspGpuPlan) -> f64 {
    (plan.node_bufs.n_nodes.max(1) as f64) * ESP_MULTIPOLE_SEED_NS_PER_NODE
}

fn esp_progress_ranges(plan: &EspGpuPlan, p0: u32, p1: u32) -> ((u32, u32), Vec<(u32, u32)>) {
    let p0 = p0.min(1000);
    let p1 = p1.max(p0).min(1000);
    if p0 == p1 || plan.partitions.is_empty() {
        return ((p0, p1), vec![(p1, p1); plan.partitions.len()]);
    }
    let span = (p1 - p0) as f64;
    let mp_cost = if plan.node_bufs.n_nodes > 0 {
        multipole_seed_cost(plan)
    } else {
        0.0
    };
    let part_cost: f64 = plan.partitions.iter().map(|p| p.seed_cost).sum();
    let total = mp_cost + part_cost;
    if total <= 0.0 {
        return ((p0, p1), vec![(p1, p1); plan.partitions.len()]);
    }

    let mp_end = if mp_cost > 0.0 {
        (p0 + ((mp_cost / total) * span).round() as u32)
            .max(p0)
            .min(p1)
    } else {
        p0
    };
    let mut cum = mp_cost;
    let last_idx = plan.partitions.len() - 1;
    let mut cur = mp_end;
    let mut part_ranges = Vec::with_capacity(plan.partitions.len());
    for (idx, spec) in plan.partitions.iter().enumerate() {
        let start = cur;
        cum += spec.seed_cost;
        let end = if idx == last_idx {
            p1
        } else {
            (p0 + ((cum / total) * span).round() as u32)
                .max(start)
                .min(p1)
        };
        part_ranges.push((start, end));
        cur = end;
    }
    ((p0, mp_end), part_ranges)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_esp_points_accum(
    dev: &ComputeDevice,
    eval: &EspEvaluator,
    plan: &EspGpuPlan,
    nodes_buf: &wgpu::Buffer,
    tree_bufs: &EspGpuTreeBuffers,
    kernels: &EspKernels,
    points_bohr: &[[f64; 3]],
    accum: &mut [f64],
    ns_per_item: Option<f64>,
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
    timings: &mut ComputeTimings,
) -> Result<Option<usize>, String> {
    if use_chunk_major(plan)
        && let Some(batches) = plan.cached_batches()
    {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let storage = CachedPassBindings::new(plan, nodes_buf, tree_bufs, batches);
        let passes = storage.specs(plan, kernels)?;
        let Some(stats) = run_point_passes_chunked(
            dev,
            &passes,
            points_bohr,
            accum,
            ns_per_item,
            ctrl,
            progress,
            timings,
        )?
        else {
            return Ok(None);
        };
        return Ok(Some(stats.non_finite));
    }

    let (mp_range, part_ranges) = esp_progress_ranges(plan, progress.0, progress.1);
    let mut non_finite = 0usize;

    if plan.node_bufs.n_nodes > 0 {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let mp_kernel = kernels.multipole_ref()?;
        let mp_bindings = make_mp_bindings(plan, nodes_buf, tree_bufs);
        let Some(stats) = run_point_chunks_add_df32_f64(
            dev,
            mp_kernel,
            points_bohr,
            &mp_bindings,
            multipole_seed_cost(plan),
            mp_counts_meta(plan, tree_bufs),
            [0, 0],
            accum,
            ctrl,
            mp_range,
            timings,
        )?
        else {
            return Ok(None);
        };
        non_finite += stats.non_finite;
    }

    for (p_idx, spec) in plan.partitions.iter().enumerate() {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let batch = plan.batch_for(dev, eval, p_idx)?;
        let kernel = kernels.tier_ref(spec.tier)?;
        let bindings = [
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nodes_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: plan.node_bufs.node_tier_ranges.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: batch.pairs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: batch.terms.as_entire_binding(),
            },
        ];
        let Some(stats) = run_point_chunks_add_df32_f64(
            dev,
            kernel,
            points_bohr,
            &bindings,
            spec.seed_cost,
            [
                spec.node_range.start,
                spec.pair_range.start as u32,
                spec.pair_range.end as u32,
                spec.node_range.end,
            ],
            [0, spec.tier as u32],
            accum,
            ctrl,
            part_ranges[p_idx],
            timings,
        )?
        else {
            return Ok(None);
        };
        non_finite += stats.non_finite;
        drop(batch);
    }

    Ok(Some(non_finite))
}


fn join_cpu_probe_handle<T>(res: std::thread::Result<Option<T>>) -> Result<Option<T>, String> {
    match res {
        Ok(opt) => Ok(opt),
        Err(payload) => {
            let detail = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("unknown panic payload");
            Err(format!("CPU ESP pre-flight probe thread panicked: {detail}"))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn preflight_esp_points(
    dev: &ComputeDevice,
    eval: &EspEvaluator,
    plan: &EspGpuPlan,
    nodes_buf: &wgpu::Buffer,
    tree_bufs: &EspGpuTreeBuffers,
    kernels: &EspKernels,
    sorted_pts: &[[f64; 3]],
    probe_indices: &[usize],
    ctrl: Option<&EvalControl>,
) -> Result<Option<PreflightReport>, String> {
    if probe_indices.is_empty() {
        return Ok(Some(PreflightReport::default()));
    }
    let mut probe_coords = Vec::with_capacity(probe_indices.len());
    for &idx in probe_indices {
        let Some(&p) = sorted_pts.get(idx) else {
            return Err(format!(
                "GPU ESP pre-flight probe index {idx} out of bounds for {} points",
                sorted_pts.len()
            ));
        };
        probe_coords.push(p);
    }

    // Pack unique enclosing canonical 64-point bricks in ascending order so any partial tail brick
    // stays last and every earlier brick has exact length 64.
    let mut brick_ids: Vec<usize> = probe_indices.iter().map(|&i| i / 64).collect();
    brick_ids.sort_unstable();
    brick_ids.dedup();
    let mut packed_pts = Vec::with_capacity(brick_ids.len() * 64);
    for &bid in &brick_ids {
        let b_start = bid * 64;
        let b_end = (b_start + 64).min(sorted_pts.len());
        packed_pts.extend_from_slice(&sorted_pts[b_start..b_end]);
    }

    let mut accum = vec![0.0_f64; packed_pts.len()];
    let mut pf_timings = ComputeTimings::default();
    // Overlap exact CPU probe evaluation on a scoped thread with single-chunk GPU pre-flight.
    let (cpu_join, gpu_res) = std::thread::scope(|s| {
        let cpu_handle = s.spawn(|| eval.eval_probes_exact(&probe_coords, ctrl));
        let gpu = dispatch_esp_points_accum(
            dev,
            eval,
            plan,
            nodes_buf,
            tree_bufs,
            kernels,
            &packed_pts,
            &mut accum,
            Some(1.0),
            ctrl,
            (0, 0),
            &mut pf_timings,
        );
        (cpu_handle.join(), gpu)
    });
    let non_finite_opt = gpu_res?;
    let cpu_vals_opt = join_cpu_probe_handle(cpu_join)?;
    let (Some(cpu_vals), Some(non_finite)) = (cpu_vals_opt, non_finite_opt) else {
        return Ok(None);
    };
    if non_finite > 0 {
        return Err(format!(
            "GPU ESP pre-flight produced {non_finite} non-finite values"
        ));
    }

    for (k, &p_idx) in probe_indices.iter().enumerate() {
        let bid = p_idx / 64;
        let packed_brick = brick_ids
            .binary_search(&bid)
            .map_err(|_| format!("GPU ESP pre-flight internal brick lookup failed for {p_idx}"))?;
        let gpu_v = (accum[packed_brick * 64 + (p_idx % 64)] as f32) as f64;
        let cpu_v = cpu_vals[k];
        if !within_tolerance(ProbeKind::Esp, gpu_v, cpu_v) {
            return Err(format!(
                "GPU ESP pre-flight mismatch at probe point {p_idx}: gpu={gpu_v:.6e}, cpu={cpu_v:.6e}"
            ));
        }
    }
    let ns_per_item =
        pf_timings.dispatch_and_readback.as_nanos() as f64 / (packed_pts.len().max(1) as f64);
    Ok(Some(PreflightReport { ns_per_item }))
}

fn select_packed_point_probes(
    packed_pts: &[[f64; 3]],
    orig_idx: &[u32],
    nuclei_bohr: &[[f64; 3]],
) -> Vec<usize> {
    let mut real_pts = Vec::with_capacity(packed_pts.len());
    let mut real_to_packed = Vec::with_capacity(packed_pts.len());
    for (si, (&pt, &oi)) in packed_pts.iter().zip(orig_idx.iter()).enumerate() {
        if oi != u32::MAX {
            real_pts.push(pt);
            real_to_packed.push(si);
        }
    }
    select_point_probes(&real_pts, nuclei_bohr)
        .into_iter()
        .map(|ri| real_to_packed[ri])
        .collect()
}

#[cfg(test)]
pub(crate) fn preflight_report_points_for_test(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    points_bohr: &[[f64; 3]],
) -> Result<Option<PreflightReport>, String> {
    let (sorted_pts, orig_idx) = brick_pack_points(points_bohr);
    let plan = dev.esp_plan(eval)?;
    let nodes_buf = plan.nodes_buffer(dev, eval, ScreeningAccuracy::Standard, false)?;
    let tree_bufs = plan.tree_buffers(dev, eval, ScreeningAccuracy::Standard, true)?;
    let mut need_tiers = [false; NUM_ESP_TIERS];
    for spec in &plan.partitions {
        need_tiers[spec.tier] = true;
    }
    let kernels = compile_needed_kernels(dev, plan.node_bufs.n_nodes > 0, need_tiers, false)?;
    let probe_indices = select_packed_point_probes(&sorted_pts, &orig_idx, &eval.nuc_coords);
    preflight_esp_points(
        dev,
        eval,
        &plan,
        &nodes_buf,
        &tree_bufs,
        &kernels,
        &sorted_pts,
        &probe_indices,
        None,
    )
}

/// Evaluate ESP at arbitrary Bohr points on GPU using Morton-sorted canonical 64-point bricks,
/// `L_mp = 6` far-field multipoles, angular-tiered near-field Hermite kernels, and `vec2<f32>`
/// double-float accumulation read back into host `f64`.
/// Pre-flight probe mismatches return `Err` without marking `dev` failed.
pub(crate) fn eval_esp_points_gpu(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    points_bohr: &[[f64; 3]],
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
) -> Result<Option<Vec<f32>>, String> {
    eval_esp_points_gpu_inner(dev, eval, points_bohr, ctrl, progress, false, true)
        .map(|res| res.map(|(v, _)| v))
}

/// Test/benchmark helper returning ESP point values together with `ComputeTimings`.
#[cfg(test)]
pub(crate) fn eval_esp_points_gpu_with_timings(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    points_bohr: &[[f64; 3]],
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
) -> Result<Option<(Vec<f32>, ComputeTimings)>, String> {
    eval_esp_points_gpu_inner(dev, eval, points_bohr, ctrl, progress, false, true)
}

/// Test helper running GPU ESP points with flat per-node multipole evaluation (`n_clusters = 0`).
#[cfg(test)]
pub(crate) fn eval_esp_points_gpu_flat_for_test(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    points_bohr: &[[f64; 3]],
    ctrl: Option<&EvalControl>,
) -> Result<Option<Vec<f32>>, String> {
    Ok(
        eval_esp_points_gpu_inner(dev, eval, points_bohr, ctrl, (0, 1000), false, false)?
            .map(|(out, _)| out),
    )
}

/// Test helper forcing `r_far = +inf` on every multipole node to exercise uncollapsed near-field kernels.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn eval_esp_points_gpu_force_direct(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    points_bohr: &[[f64; 3]],
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
) -> Result<Option<Vec<f32>>, String> {
    Ok(
        eval_esp_points_gpu_inner(dev, eval, points_bohr, ctrl, progress, true, false)?
            .map(|(v, _)| v),
    )
}

fn eval_esp_points_gpu_inner(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    points_bohr: &[[f64; 3]],
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
    force_direct_all: bool,
    use_tree: bool,
) -> Result<Option<(Vec<f32>, ComputeTimings)>, String> {
    let n = points_bohr.len();
    if n == 0 {
        return Ok(Some((Vec::new(), ComputeTimings::default())));
    }
    if ctrl.is_some_and(EvalControl::is_cancelled) {
        return Ok(None);
    }

    let total_start = Instant::now();
    let mut timings = ComputeTimings::default();

    let (sorted_pts, orig_idx) = brick_pack_points(points_bohr);

    let upload_start = Instant::now();
    let plan = dev.esp_plan(eval)?;
    let acc = effective_screening(ctrl);
    let nodes_buf = plan.nodes_buffer(dev, eval, acc, force_direct_all)?;
    let tree_bufs = plan.tree_buffers(dev, eval, acc, use_tree && !force_direct_all)?;
    timings.upload += upload_start.elapsed();

    let mut need_tiers = [false; NUM_ESP_TIERS];
    for spec in &plan.partitions {
        need_tiers[spec.tier] = true;
    }

    let compile_start = Instant::now();
    let kernels = compile_needed_kernels(dev, plan.node_bufs.n_nodes > 0, need_tiers, false)?;
    timings.kernel_compile = compile_start.elapsed();

    let val_start = Instant::now();
    let probe_indices = select_packed_point_probes(&sorted_pts, &orig_idx, &eval.nuc_coords);
    let Some(pf_report) = preflight_esp_points(
        dev,
        eval,
        &plan,
        &nodes_buf,
        &tree_bufs,
        &kernels,
        &sorted_pts,
        &probe_indices,
        ctrl,
    )?
    else {
        return Ok(None);
    };
    let val_dur = val_start.elapsed();
    timings.cpu_validation = val_dur;
    timings.preflight = val_dur;
    #[cfg(test)]
    plan.reset_test_partition_uploads();

    let ns_seed = (pf_report.ns_per_item > 0.0).then_some(pf_report.ns_per_item);
    let mut accum = vec![0.0_f64; sorted_pts.len()];
    let Some(batch_non_finite) = dispatch_esp_points_accum(
        dev,
        eval,
        &plan,
        &nodes_buf,
        &tree_bufs,
        &kernels,
        &sorted_pts,
        &mut accum,
        ns_seed,
        ctrl,
        progress,
        &mut timings,
    )?
    else {
        return Ok(None);
    };

    let (sorted_out, fin_stats) = finalize_f64_to_f32(&accum);
    let non_finite = batch_non_finite + fin_stats.non_finite;
    if non_finite > 0 {
        return Err(format!(
            "GPU ESP compute produced {non_finite} non-finite values"
        ));
    }

    let mut out = vec![0.0f32; n];
    for (si, &oi) in orig_idx.iter().enumerate() {
        if oi != u32::MAX {
            out[oi as usize] = sorted_out[si];
        }
    }

    timings.total = total_start.elapsed();
    timings.trace(dev, "esp_points");

    Ok(Some((out, timings)))
}

#[allow(clippy::too_many_arguments)]
fn preflight_esp_grid(
    dev: &ComputeDevice,
    eval: &EspEvaluator,
    plan: &EspGpuPlan,
    nodes_buf: &wgpu::Buffer,
    tree_bufs: &EspGpuTreeBuffers,
    kernels: &EspKernels,
    spec: GridSpec,
    probes: &[[usize; 3]],
    ctrl: Option<&EvalControl>,
) -> Result<Option<PreflightReport>, String> {
    if probes.is_empty() {
        return Ok(Some(PreflightReport::default()));
    }
    let [nx, ny, nz] = spec.dims;
    let mut probe_coords = Vec::with_capacity(probes.len());
    for &[pi, pj, pk] in probes {
        if pi >= nx || pj >= ny || pk >= nz {
            return Err(format!(
                "GPU ESP pre-flight probe ({pi},{pj},{pk}) out of bounds for dims {dims:?}",
                dims = spec.dims
            ));
        }
        probe_coords.push(voxel_bohr(&spec, pi, pj, pk));
    }

    // Deduplicate enclosing canonical 4x4x4 bricks so pre-flight validates the exact split used by
    // full grid dispatch.
    let mut bricks: Vec<[usize; 3]> = probes
        .iter()
        .map(|&[pi, pj, pk]| [(pi / 4) * 4, (pj / 4) * 4, (pk / 4) * 4])
        .collect();
    bricks.sort_unstable();
    bricks.dedup();

    let brick_specs: Vec<GridSpec> = bricks
        .iter()
        .map(|&[bi, bj, bk]| GridSpec {
            origin: voxel_bohr(&spec, bi, bj, bk),
            axes: spec.axes,
            dims: [4.min(nx - bi), 4.min(ny - bj), 4.min(nz - bk)],
        })
        .collect();
    let b_count = brick_specs.len();
    let mut brick_accums: Vec<Vec<f64>> = brick_specs
        .iter()
        .map(|bs| vec![0.0_f64; bs.dims[0] * bs.dims[1] * bs.dims[2]])
        .collect();
    let total_preflight_vox: usize = brick_accums.iter().map(Vec::len).sum();
    let brick_bytes: Vec<u64> = brick_accums.iter().map(|v| (v.len() * 8) as u64).collect();

    const BRICK_SLOT_BYTES: u64 = 64 * 8;
    const BRICK_ACC_BYTES: u64 = 64 * 16;
    fits_storage(BRICK_SLOT_BYTES, dev.storage_budget())?;
    let staging_bytes = (b_count as u64)
        .checked_mul(BRICK_SLOT_BYTES)
        .ok_or("GPU ESP grid pre-flight staging size overflow")?;
    if staging_bytes > dev.device.limits().max_buffer_size {
        return Err(format!(
            "GPU ESP grid pre-flight staging size {staging_bytes} exceeds max_buffer_size"
        ));
    }

    let u_size = std::mem::size_of::<EspUniform>() as u64;
    let u_align = (dev.device.limits().min_uniform_buffer_offset_alignment as u64).max(256);
    let u_stride = u_size.div_ceil(u_align) * u_align;

    let need_boys = kernels
        .tiers
        .iter()
        .flatten()
        .any(|k| k.boys_binding.is_some());
    let need_rys = kernels
        .tiers
        .iter()
        .flatten()
        .any(|k| k.rys_binding.is_some());
    let boys_buf = if need_boys {
        Some(dev.boys_table_buffer()?)
    } else {
        None
    };
    let rys_buf = if need_rys {
        Some(dev.rys_table_buffer()?)
    } else {
        None
    };
    let run_gpu_preflight = |brick_accums: &mut [Vec<f64>]| -> Result<Option<(usize, std::time::Duration)>, String> {
        let can_single_submit = use_chunk_major(plan)
            && plan.cached_batches().is_some()
            && BRICK_ACC_BYTES <= dev.storage_budget();

        if can_single_submit
            && let Some(batches) = plan.cached_batches()
        {
            let storage = CachedPassBindings::new(plan, nodes_buf, tree_bufs, batches);
            let passes = storage.specs(plan, kernels)?;
            let n_passes = passes.len();
            if n_passes == 0 {
                return Ok(Some((0, std::time::Duration::ZERO)));
            }
            let total_uniforms = (b_count as u64)
                .checked_mul(n_passes as u64)
                .and_then(|c| c.checked_mul(u_stride))
                .ok_or("GPU ESP grid pre-flight uniform size overflow")?;
            if total_uniforms <= dev.device.limits().max_buffer_size {
                if ctrl.is_some_and(EvalControl::is_cancelled) {
                    return Ok(None);
                }
                let val_scope = dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
                let oom_scope = dev.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

                let uniform_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("CMDView ESP Preflight Chunked Uniforms"),
                    size: total_uniforms.max(u_size),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let acc_bufs: Vec<wgpu::Buffer> = (0..b_count)
                    .map(|_| {
                        dev.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("CMDView ESP Preflight Fx96 Acc"),
                            size: BRICK_ACC_BYTES,
                            usage: wgpu::BufferUsages::STORAGE,
                            mapped_at_creation: false,
                        })
                    })
                    .collect();
                let out_bufs: Vec<wgpu::Buffer> = (0..b_count)
                    .map(|_| {
                        dev.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("CMDView ESP Preflight Out"),
                            size: BRICK_SLOT_BYTES,
                            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                            mapped_at_creation: false,
                        })
                    })
                    .collect();
                let staging_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("CMDView ESP Preflight Staging"),
                    size: staging_bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });

                let single_res = (|| -> Result<(usize, std::time::Duration), String> {
                    let mut u_bytes = vec![0u8; total_uniforms.max(u_size) as usize];
                    for (p_idx, pass) in passes.iter().enumerate() {
                        let mut flag0 = pass.flags_tier[0]
                            & !(2u32 | ESP_FLAG_ACC_LOAD | ESP_FLAG_ACC_STORE);
                        if p_idx > 0 {
                            flag0 |= ESP_FLAG_ACC_LOAD;
                        }
                        if p_idx + 1 < n_passes {
                            flag0 |= ESP_FLAG_ACC_STORE;
                        }
                        for (b, bs) in brick_specs.iter().enumerate() {
                            let [bx, by, bz] = bs.dims;
                            let u = EspUniform {
                                counts: [
                                    (bx * by * bz) as u32,
                                    pass.counts_meta[0],
                                    pass.counts_meta[1],
                                    pass.counts_meta[2],
                                ],
                                flags: [flag0, pass.counts_meta[3], pass.flags_tier[1], 0],
                                origin_slab: [
                                    bs.origin[0] as f32,
                                    bs.origin[1] as f32,
                                    bs.origin[2] as f32,
                                    0.0,
                                ],
                                ax0: [
                                    bs.axes[0][0] as f32,
                                    bs.axes[0][1] as f32,
                                    bs.axes[0][2] as f32,
                                    0.0,
                                ],
                                ax1: [
                                    bs.axes[1][0] as f32,
                                    bs.axes[1][1] as f32,
                                    bs.axes[1][2] as f32,
                                    0.0,
                                ],
                                ax2: [
                                    bs.axes[2][0] as f32,
                                    bs.axes[2][1] as f32,
                                    bs.axes[2][2] as f32,
                                    0.0,
                                ],
                                dims: [bx as u32, by as u32, bz as u32, 0],
                            };
                            let off = (p_idx * b_count + b) * (u_stride as usize);
                            u_bytes[off..off + (u_size as usize)].copy_from_slice(as_bytes(&u));
                        }
                    }
                    dev.queue.write_buffer(&uniform_buf, 0, &u_bytes);

                    let mut enc =
                        dev.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("CMDView ESP Preflight Single Encoder"),
                            });
                    for (p_idx, pass) in passes.iter().enumerate() {
                        let acc_binding = pass.kernel.acc_binding.unwrap_or(8);
                        for (b, bs) in brick_specs.iter().enumerate() {
                            let [bx, by, bz] = bs.dims;
                            let u_off = ((p_idx * b_count + b) as u64) * u_stride;
                            let mut entries = Vec::with_capacity(4 + pass.bindings.len());
                            entries.push(wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &uniform_buf,
                                    offset: u_off,
                                    size: NonZeroU64::new(u_size),
                                }),
                            });
                            entries.push(wgpu::BindGroupEntry {
                                binding: pass.kernel.out_binding,
                                resource: out_bufs[b].as_entire_binding(),
                            });
                            entries.push(wgpu::BindGroupEntry {
                                binding: acc_binding,
                                resource: acc_bufs[b].as_entire_binding(),
                            });
                            if let (Some(boys_b), Some(buf)) =
                                (pass.kernel.boys_binding, boys_buf.as_ref())
                            {
                                entries.push(wgpu::BindGroupEntry {
                                    binding: boys_b,
                                    resource: buf.as_entire_binding(),
                                });
                            }
                            if let (Some(rys_b), Some(buf)) =
                                (pass.kernel.rys_binding, rys_buf.as_ref())
                            {
                                entries.push(wgpu::BindGroupEntry {
                                    binding: rys_b,
                                    resource: buf.as_entire_binding(),
                                });
                            }
                            entries.extend_from_slice(pass.bindings);

                            let bind_group =
                                dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("CMDView ESP Preflight Single BG"),
                                    layout: &pass.kernel.bgl,
                                    entries: &entries,
                                });
                            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("CMDView ESP Preflight Single Pass"),
                                timestamp_writes: None,
                            });
                            cp.set_pipeline(&pass.kernel.pipeline);
                            cp.set_bind_group(0, &bind_group, &[]);
                            cp.dispatch_workgroups(
                                (bx as u32).div_ceil(pass.kernel.wg_size[0].max(1)),
                                (by as u32).div_ceil(pass.kernel.wg_size[1].max(1)),
                                (bz as u32).div_ceil(pass.kernel.wg_size[2].max(1)),
                            );
                        }
                    }
                    for b in 0..b_count {
                        enc.copy_buffer_to_buffer(
                            &out_bufs[b],
                            0,
                            &staging_buf,
                            b as u64 * BRICK_SLOT_BYTES,
                            brick_bytes[b],
                        );
                    }

                    let submit_at = Instant::now();
                    let submission = dev.queue.submit(std::iter::once(enc.finish()));
                    let (tx, rx) = mpsc::channel();
                    staging_buf
                        .slice(..staging_bytes)
                        .map_async(wgpu::MapMode::Read, move |res| {
                            let _ = tx.send(res);
                        });
                    dev.device
                        .poll(wgpu::PollType::Wait {
                            submission_index: submission,
                            timeout: None,
                        })
                        .map_err(|e| {
                            let msg = format!("GPU ESP pre-flight poll failed: {e}");
                            dev.mark_failed(msg.clone());
                            msg
                        })?;
                    rx.recv()
                        .map_err(|e| {
                            let msg = format!("GPU ESP pre-flight readback channel failed: {e}");
                            dev.mark_failed(msg.clone());
                            msg
                        })?
                        .map_err(|e| {
                            let msg = format!("GPU ESP pre-flight buffer map failed: {e}");
                            dev.mark_failed(msg.clone());
                            msg
                        })?;
                    let gpu_exec = submit_at.elapsed();
                    let slice = staging_buf.slice(..staging_bytes);
                    let mapped = slice.get_mapped_range().map_err(|e| {
                        let msg = format!("GPU ESP pre-flight get_mapped_range failed: {e}");
                        dev.mark_failed(msg.clone());
                        msg
                    })?;
                    let mut non_finite = 0usize;
                    for (b, acc_buf) in brick_accums.iter_mut().enumerate() {
                        let start = b * BRICK_SLOT_BYTES as usize;
                        let end = start + brick_bytes[b] as usize;
                        let stats = copy_df32_le_add_f64_with_stats(&mapped[start..end], acc_buf);
                        non_finite += stats.non_finite;
                    }
                    drop(mapped);
                    staging_buf.unmap();
                    if dev.has_failed() {
                        let detail = dev
                            .last_error
                            .lock()
                            .ok()
                            .and_then(|g| g.clone())
                            .unwrap_or_else(|| "Compute GPU device error or lost".into());
                        return Err(detail);
                    }
                    Ok((non_finite, gpu_exec))
                })();

                let oom_err = block_on(oom_scope.pop());
                let val_err = block_on(val_scope.pop());
                if let Some(err) = val_err.or(oom_err) {
                    let msg = format!("GPU ESP grid pre-flight error: {err}");
                    dev.mark_failed(msg.clone());
                    return Err(msg);
                }
                return single_res.map(Some);
            }
        }

        let u_total_bytes = (b_count as u64)
            .checked_mul(u_stride)
            .ok_or("GPU ESP grid pre-flight uniform size overflow")?;
        let val_scope = dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = dev.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

        let uniform_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Preflight Uniforms"),
            size: u_total_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_bufs: Vec<wgpu::Buffer> = (0..b_count)
            .map(|_| {
                dev.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("CMDView ESP Preflight Out"),
                    size: BRICK_SLOT_BYTES,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let staging_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Preflight Staging"),
            size: staging_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let dummy_acc_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Preflight Dummy Acc"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let run_pass = |kernel: &Kernel,
                        extra_bindings: &[wgpu::BindGroupEntry<'_>],
                        meta: [u32; 4],
                        tier: u32,
                        brick_accums: &mut [Vec<f64>]|
         -> Result<Option<(usize, std::time::Duration)>, String> {
            if ctrl.is_some_and(EvalControl::is_cancelled) {
                return Ok(None);
            }
            let mut enc = dev
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("CMDView ESP Preflight Encoder"),
                });
            for (b, bs) in brick_specs.iter().enumerate() {
                let [bx, by, bz] = bs.dims;
                let u = EspUniform {
                    counts: [(bx * by * bz) as u32, meta[0], meta[1], meta[2]],
                    flags: [0, meta[3], tier, 0],
                    origin_slab: [
                        bs.origin[0] as f32,
                        bs.origin[1] as f32,
                        bs.origin[2] as f32,
                        0.0,
                    ],
                    ax0: [
                        bs.axes[0][0] as f32,
                        bs.axes[0][1] as f32,
                        bs.axes[0][2] as f32,
                        0.0,
                    ],
                    ax1: [
                        bs.axes[1][0] as f32,
                        bs.axes[1][1] as f32,
                        bs.axes[1][2] as f32,
                        0.0,
                    ],
                    ax2: [
                        bs.axes[2][0] as f32,
                        bs.axes[2][1] as f32,
                        bs.axes[2][2] as f32,
                        0.0,
                    ],
                    dims: [bx as u32, by as u32, bz as u32, 0],
                };
                let u_off = b as u64 * u_stride;
                dev.queue.write_buffer(&uniform_buf, u_off, as_bytes(&u));

                let mut entries = Vec::with_capacity(3 + extra_bindings.len());
                entries.push(wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buf,
                        offset: u_off,
                        size: NonZeroU64::new(u_size),
                    }),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: kernel.out_binding,
                    resource: out_bufs[b].as_entire_binding(),
                });
                if let Some(acc_b) = kernel.acc_binding {
                    entries.push(wgpu::BindGroupEntry {
                        binding: acc_b,
                        resource: dummy_acc_buf.as_entire_binding(),
                    });
                }
                if let (Some(boys_b), Some(buf)) = (kernel.boys_binding, boys_buf.as_ref()) {
                    entries.push(wgpu::BindGroupEntry {
                        binding: boys_b,
                        resource: buf.as_entire_binding(),
                    });
                }
                if let (Some(rys_b), Some(buf)) = (kernel.rys_binding, rys_buf.as_ref()) {
                    entries.push(wgpu::BindGroupEntry {
                        binding: rys_b,
                        resource: buf.as_entire_binding(),
                    });
                }
                entries.extend_from_slice(extra_bindings);

                let bind_group = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("CMDView ESP Preflight BG"),
                    layout: &kernel.bgl,
                    entries: &entries,
                });
                {
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("CMDView ESP Preflight Pass"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(&kernel.pipeline);
                    cp.set_bind_group(0, &bind_group, &[]);
                    cp.dispatch_workgroups(
                        (bx as u32).div_ceil(kernel.wg_size[0].max(1)),
                        (by as u32).div_ceil(kernel.wg_size[1].max(1)),
                        (bz as u32).div_ceil(kernel.wg_size[2].max(1)),
                    );
                }
                enc.copy_buffer_to_buffer(
                    &out_bufs[b],
                    0,
                    &staging_buf,
                    b as u64 * BRICK_SLOT_BYTES,
                    brick_bytes[b],
                );
            }

            let submit_at = Instant::now();
            let submission = dev.queue.submit(std::iter::once(enc.finish()));
            let (tx, rx) = mpsc::channel();
            staging_buf
                .slice(..staging_bytes)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            let poll_res = dev.device.poll(wgpu::PollType::Wait {
                submission_index: submission,
                timeout: None,
            });
            if let Err(e) = poll_res {
                let msg = format!("GPU ESP pre-flight poll failed: {e}");
                dev.mark_failed(msg.clone());
                return Err(msg);
            }
            rx.recv()
                .map_err(|e| {
                    let msg = format!("GPU ESP pre-flight readback channel failed: {e}");
                    dev.mark_failed(msg.clone());
                    msg
                })?
                .map_err(|e| {
                    let msg = format!("GPU ESP pre-flight buffer map failed: {e}");
                    dev.mark_failed(msg.clone());
                    msg
                })?;
            let pass_exec = submit_at.elapsed();
            let slice = staging_buf.slice(..staging_bytes);
            let mapped = slice.get_mapped_range().map_err(|e| {
                let msg = format!("GPU ESP pre-flight get_mapped_range failed: {e}");
                dev.mark_failed(msg.clone());
                msg
            })?;
            let mut non_finite = 0usize;
            for (b, acc_buf) in brick_accums.iter_mut().enumerate() {
                let start = b * BRICK_SLOT_BYTES as usize;
                let end = start + brick_bytes[b] as usize;
                let stats = copy_df32_le_add_f64_with_stats(&mapped[start..end], acc_buf);
                non_finite += stats.non_finite;
            }
            drop(mapped);
            staging_buf.unmap();
            if dev.has_failed() {
                let detail = dev
                    .last_error
                    .lock()
                    .ok()
                    .and_then(|g| g.clone())
                    .unwrap_or_else(|| "Compute GPU device error or lost".into());
                return Err(detail);
            }
            Ok(Some((non_finite, pass_exec)))
        };

        let run_res = (|| -> Result<Option<(usize, std::time::Duration)>, String> {
            let mut non_finite = 0usize;
            let mut total_exec = std::time::Duration::ZERO;
            if plan.node_bufs.n_nodes > 0 {
                let mp_kernel = kernels.multipole_ref()?;
                let mp_bindings = make_mp_bindings(plan, nodes_buf, tree_bufs);
                let Some((nf, dt)) = run_pass(
                    mp_kernel,
                    &mp_bindings,
                    mp_counts_meta(plan, tree_bufs),
                    0,
                    brick_accums,
                )?
                else {
                    return Ok(None);
                };
                non_finite += nf;
                total_exec += dt;
            }

            for (p_idx, pspec) in plan.partitions.iter().enumerate() {
                if ctrl.is_some_and(EvalControl::is_cancelled) {
                    return Ok(None);
                }
                let batch = plan.batch_for(dev, eval, p_idx)?;
                let kernel = kernels.tier_ref(pspec.tier)?;
                let bindings = [
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: nodes_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: plan.node_bufs.node_tier_ranges.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: batch.pairs.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: batch.terms.as_entire_binding(),
                    },
                ];
                let Some((nf, dt)) = run_pass(
                    kernel,
                    &bindings,
                    [
                        pspec.node_range.start,
                        pspec.pair_range.start as u32,
                        pspec.pair_range.end as u32,
                        pspec.node_range.end,
                    ],
                    pspec.tier as u32,
                    brick_accums,
                )?
                else {
                    return Ok(None);
                };
                non_finite += nf;
                total_exec += dt;
                drop(batch);
            }
            Ok(Some((non_finite, total_exec)))
        })();

        let oom_err = block_on(oom_scope.pop());
        let val_err = block_on(val_scope.pop());
        if let Some(err) = val_err.or(oom_err) {
            let msg = format!("GPU ESP grid pre-flight error: {err}");
            dev.mark_failed(msg.clone());
            return Err(msg);
        }
        run_res
    };

    let (cpu_join, gpu_res) = std::thread::scope(|s| {
        let cpu_handle = s.spawn(|| eval.eval_probes_exact(&probe_coords, ctrl));
        let gpu = run_gpu_preflight(&mut brick_accums);
        (cpu_handle.join(), gpu)
    });
    let gpu_opt = gpu_res?;
    let cpu_vals_opt = join_cpu_probe_handle(cpu_join)?;
    let (Some(cpu_vals), Some((non_finite, gpu_exec))) = (cpu_vals_opt, gpu_opt) else {
        return Ok(None);
    };
    if non_finite > 0 {
        return Err(format!(
            "GPU ESP grid pre-flight produced {non_finite} non-finite values"
        ));
    }

    for (k, &[pi, pj, pk]) in probes.iter().enumerate() {
        let key = [(pi / 4) * 4, (pj / 4) * 4, (pk / 4) * 4];
        let b_idx = bricks.binary_search(&key).map_err(|_| {
            format!("GPU ESP grid pre-flight brick lookup failed for ({pi},{pj},{pk})")
        })?;
        let bs = brick_specs[b_idx];
        let li = pi - key[0];
        let lj = pj - key[1];
        let lk = pk - key[2];
        let local_idx = (li * bs.dims[1] + lj) * bs.dims[2] + lk;
        let gpu_v = (brick_accums[b_idx][local_idx] as f32) as f64;
        let cpu_v = cpu_vals[k];
        if !within_tolerance(ProbeKind::Esp, gpu_v, cpu_v) {
            return Err(format!(
                "GPU ESP pre-flight mismatch at probe ({pi},{pj},{pk}): gpu={gpu_v:.6e}, cpu={cpu_v:.6e}"
            ));
        }
    }
    let ns_per_item = gpu_exec.as_nanos() as f64 / (total_preflight_vox.max(1) as f64);
    Ok(Some(PreflightReport { ns_per_item }))
}

/// Evaluate ESP on a coordinate-free 3D Bohr grid using canonical `4x4x4` bricks,
/// `L_mp = 6` far-field multipoles, angular-tiered near-field Hermite kernels, and `vec2<f32>`
/// double-float accumulation read back into host `f64`.
/// Pre-flight probe mismatches return `Err` without marking `dev` failed.
pub(crate) fn eval_esp_grid_gpu(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
) -> Result<Option<ScalarGrid>, String> {
    eval_esp_grid_gpu_inner(dev, eval, spec, label, ctrl, progress)
        .map(|res| res.map(|(g, _)| g))
}

/// Test/benchmark helper returning the computed ESP grid together with `ComputeTimings`.
#[cfg(test)]
pub(crate) fn eval_esp_grid_gpu_with_timings(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
) -> Result<Option<(ScalarGrid, ComputeTimings)>, String> {
    eval_esp_grid_gpu_inner(dev, eval, spec, label, ctrl, progress)
}

fn eval_esp_grid_gpu_inner(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
) -> Result<Option<(ScalarGrid, ComputeTimings)>, String> {
    let [nx, ny, nz] = spec.dims;
    let slab_vox = ny.checked_mul(nz).ok_or("Grid slab size overflow")?;
    let total_vox = nx.checked_mul(slab_vox).ok_or("Grid size overflow")?;
    if total_vox == 0 {
        return Ok(Some((
            ScalarGrid::with_range(
                spec.origin,
                spec.axes,
                spec.dims,
                Vec::new(),
                FieldKind::Potential,
                label,
                false,
                0.0,
                0.0,
            ),
            ComputeTimings::default(),
        )));
    }
    if ctrl.is_some_and(EvalControl::is_cancelled) {
        return Ok(None);
    }

    let total_start = Instant::now();
    let mut timings = ComputeTimings::default();

    let upload_start = Instant::now();
    let plan = dev.esp_plan(eval)?;
    let acc = effective_screening(ctrl);
    let nodes_buf = plan.nodes_buffer(dev, eval, acc, false)?;
    let tree_bufs = plan.tree_buffers(dev, eval, acc, true)?;
    timings.upload += upload_start.elapsed();

    let mut need_tiers = [false; NUM_ESP_TIERS];
    for pspec in &plan.partitions {
        need_tiers[pspec.tier] = true;
    }

    let compile_start = Instant::now();
    let kernels = compile_needed_kernels(dev, plan.node_bufs.n_nodes > 0, need_tiers, true)?;
    timings.kernel_compile = compile_start.elapsed();

    let val_start = Instant::now();
    let probes = select_grid_probes(&spec, &eval.nuc_coords, &|_| 0.0, ProbeKind::Esp);
    let Some(pf_report) = preflight_esp_grid(
        dev,
        eval,
        &plan,
        &nodes_buf,
        &tree_bufs,
        &kernels,
        spec,
        &probes,
        ctrl,
    )?
    else {
        return Ok(None);
    };
    let val_dur = val_start.elapsed();
    timings.cpu_validation = val_dur;
    timings.preflight = val_dur;
    #[cfg(test)]
    plan.reset_test_partition_uploads();

    let ns_seed = (pf_report.ns_per_item > 0.0).then_some(pf_report.ns_per_item);
    let mut accum = vec![0.0_f64; total_vox];
    let mut batch_non_finite = 0usize;

    let chunk_major_fits_slab = (slab_vox as u64)
        .checked_mul(16)
        .is_some_and(|b| b.max(16) <= dev.storage_budget());
    if use_chunk_major(&plan)
        && chunk_major_fits_slab
        && let Some(batches) = plan.cached_batches()
    {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let storage = CachedPassBindings::new(&plan, &nodes_buf, &tree_bufs, batches);
        let passes = storage.specs(&plan, &kernels)?;
        let Some(stats) = run_grid_passes_chunked(
            dev,
            &passes,
            spec,
            &mut accum,
            ns_seed,
            ctrl,
            progress,
            &mut timings,
        )?
        else {
            return Ok(None);
        };
        batch_non_finite += stats.non_finite;
    } else {
        let (mp_range, part_ranges) = esp_progress_ranges(&plan, progress.0, progress.1);

    if plan.node_bufs.n_nodes > 0 {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let mp_kernel = kernels.multipole_ref()?;
        let mp_bindings = make_mp_bindings(&plan, &nodes_buf, &tree_bufs);
        let mut job = GridJob {
            dev,
            kernel: mp_kernel,
            spec,
            bindings: &mp_bindings,
            seed_cost_per_voxel: multipole_seed_cost(&plan),
            meta: mp_counts_meta(&plan, &tree_bufs),
            meta_flags: 0,
            max_slab_nx: None,
            accumulate: false,
            per_chunk: None,
        };
        let Some(stats) =
            run_grid_chunks_add_df32_f64(&mut job, &mut accum, ctrl, mp_range, &mut timings)?
        else {
            return Ok(None);
        };
        batch_non_finite += stats.non_finite;
    }

    for (p_idx, pspec) in plan.partitions.iter().enumerate() {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let batch = plan.batch_for(dev, eval, p_idx)?;
        let kernel = kernels.tier_ref(pspec.tier)?;
        let bindings = [
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nodes_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: plan.node_bufs.node_tier_ranges.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: batch.pairs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: batch.terms.as_entire_binding(),
            },
        ];
        let mut job = GridJob {
            dev,
            kernel,
            spec,
            bindings: &bindings,
            seed_cost_per_voxel: pspec.seed_cost,
            meta: [
                pspec.node_range.start,
                pspec.pair_range.start as u32,
                pspec.pair_range.end as u32,
                pspec.node_range.end,
            ],
            meta_flags: (pspec.tier as u32) << 16,
            max_slab_nx: None,
            accumulate: false,
            per_chunk: None,
        };
        let Some(stats) = run_grid_chunks_add_df32_f64(
            &mut job,
            &mut accum,
            ctrl,
            part_ranges[p_idx],
            &mut timings,
        )?
        else {
            return Ok(None);
        };
        batch_non_finite += stats.non_finite;
        drop(batch);
    }
    }

    let (data, fin_stats) = finalize_f64_to_f32(&accum);
    let non_finite = batch_non_finite + fin_stats.non_finite;
    if non_finite > 0 {
        return Err(format!(
            "GPU ESP grid compute produced {non_finite} non-finite values"
        ));
    }

    timings.total = total_start.elapsed();
    timings.trace(dev, "esp_grid");

    Ok(Some((
        ScalarGrid::with_range(
            spec.origin,
            spec.axes,
            spec.dims,
            data,
            FieldKind::Potential,
            label,
            false,
            fin_stats.min,
            fin_stats.max,
        ),
        timings,
    )))
}

/// Run GPU pre-flight on `sorted_pts` and then feed queue-supplied 64-point brick ranges through
/// `run_point_passes_on_range`. Exits early without compiling cold shaders or running pre-flight
/// whenever `has_remaining_work()` becomes `false` (CPU workers already drained `BrickQueue`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_hybrid_esp_points_gpu_feeder(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    sorted_pts: &[[f64; 3]],
    orig_idx: &[u32],
    ctrl: Option<&EvalControl>,
    has_remaining_work: impl Fn() -> bool,
    next_brick_range: impl FnMut(usize) -> Option<std::ops::Range<usize>>,
    on_retired_chunk: impl FnMut(std::ops::Range<usize>, &[f32]),
    on_aborted_range: impl FnMut(std::ops::Range<usize>),
) -> Result<bool, String> {
    if sorted_pts.is_empty() {
        return Ok(true);
    }
    if ctrl.is_some_and(EvalControl::is_cancelled) {
        return Ok(false);
    }
    let total_start = Instant::now();
    let mut timings = ComputeTimings::default();

    let upload_start = Instant::now();
    let plan = dev.esp_plan(eval)?;
    if !use_chunk_major(&plan) {
        return Err("Streamed ESP plan uses non-chunked fallback".into());
    }
    if !has_remaining_work() {
        return Ok(!ctrl.is_some_and(EvalControl::is_cancelled));
    }
    let acc = effective_screening(ctrl);
    let nodes_buf = plan.nodes_buffer(dev, eval, acc, false)?;
    let tree_bufs = plan.tree_buffers(dev, eval, acc, true)?;
    timings.upload += upload_start.elapsed();

    let mut need_tiers = [false; NUM_ESP_TIERS];
    for spec in &plan.partitions {
        need_tiers[spec.tier] = true;
    }

    let compile_start = Instant::now();
    let Some(kernels) = compile_needed_kernels_while(
        dev,
        plan.node_bufs.n_nodes > 0,
        need_tiers,
        false,
        &has_remaining_work,
    )?
    else {
        return Ok(!ctrl.is_some_and(EvalControl::is_cancelled));
    };
    timings.kernel_compile = compile_start.elapsed();
    if !has_remaining_work() {
        return Ok(!ctrl.is_some_and(EvalControl::is_cancelled));
    }

    let val_start = Instant::now();
    let probe_indices = select_packed_point_probes(sorted_pts, orig_idx, &eval.nuc_coords);
    let Some(pf_report) = preflight_esp_points(
        dev,
        eval,
        &plan,
        &nodes_buf,
        &tree_bufs,
        &kernels,
        sorted_pts,
        &probe_indices,
        ctrl,
    )?
    else {
        return Ok(false);
    };
    let val_dur = val_start.elapsed();
    timings.cpu_validation = val_dur;
    timings.preflight = val_dur;
    if !has_remaining_work() {
        return Ok(!ctrl.is_some_and(EvalControl::is_cancelled));
    }

    let Some(batches) = plan.cached_batches() else {
        return Err("ESP plan missing cached batches for hybrid chunked execution".into());
    };
    let storage = CachedPassBindings::new(&plan, &nodes_buf, &tree_bufs, batches);
    let passes = storage.specs(&plan, &kernels)?;
    let ns_seed = (pf_report.ns_per_item > 0.0).then_some(pf_report.ns_per_item);

    let ok = super::stream::run_point_passes_on_range(
        dev,
        &passes,
        sorted_pts,
        ns_seed,
        ctrl,
        &mut timings,
        next_brick_range,
        on_retired_chunk,
        on_aborted_range,
    )?;
    timings.total = total_start.elapsed();
    timings.trace(dev, "esp_points_hybrid");
    Ok(ok)
}

/// Run GPU pre-flight on `spec` and then feed queue-supplied 4-x-slab brick ranges through
/// `run_grid_passes_on_range`. Exits early without compiling cold shaders or running pre-flight
/// whenever `has_remaining_work()` becomes `false` (CPU workers already drained `BrickQueue`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_hybrid_esp_grid_gpu_feeder(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    spec: GridSpec,
    ctrl: Option<&EvalControl>,
    has_remaining_work: impl Fn() -> bool,
    next_xbrick_range: impl FnMut(usize) -> Option<std::ops::Range<usize>>,
    on_retired_chunk: impl FnMut(std::ops::Range<usize>, &[f32]),
    on_aborted_range: impl FnMut(std::ops::Range<usize>),
) -> Result<bool, String> {
    let [nx, ny, nz] = spec.dims;
    let slab_vox = ny.checked_mul(nz).ok_or("Grid slab size overflow")?;
    let total_vox = nx.checked_mul(slab_vox).ok_or("Grid size overflow")?;
    if total_vox == 0 {
        return Ok(true);
    }
    if ctrl.is_some_and(EvalControl::is_cancelled) {
        return Ok(false);
    }
    let min_xbrick_slabs = 4usize.min(nx);
    let fits_xbrick = ((min_xbrick_slabs * slab_vox) as u64)
        .checked_mul(16)
        .is_some_and(|b| b.max(16) <= dev.storage_budget());
    if !fits_xbrick {
        return Err("Grid 4-x-slab brick exceeds GPU storage budget".into());
    }

    let total_start = Instant::now();
    let mut timings = ComputeTimings::default();

    let upload_start = Instant::now();
    let plan = dev.esp_plan(eval)?;
    if !use_chunk_major(&plan) {
        return Err("Streamed ESP plan uses non-chunked fallback".into());
    }
    if !has_remaining_work() {
        return Ok(!ctrl.is_some_and(EvalControl::is_cancelled));
    }
    let acc = effective_screening(ctrl);
    let nodes_buf = plan.nodes_buffer(dev, eval, acc, false)?;
    let tree_bufs = plan.tree_buffers(dev, eval, acc, true)?;
    timings.upload += upload_start.elapsed();

    let mut need_tiers = [false; NUM_ESP_TIERS];
    for pspec in &plan.partitions {
        need_tiers[pspec.tier] = true;
    }

    let compile_start = Instant::now();
    let Some(kernels) = compile_needed_kernels_while(
        dev,
        plan.node_bufs.n_nodes > 0,
        need_tiers,
        true,
        &has_remaining_work,
    )?
    else {
        return Ok(!ctrl.is_some_and(EvalControl::is_cancelled));
    };
    timings.kernel_compile = compile_start.elapsed();
    if !has_remaining_work() {
        return Ok(!ctrl.is_some_and(EvalControl::is_cancelled));
    }

    let val_start = Instant::now();
    let probes = select_grid_probes(&spec, &eval.nuc_coords, &|_| 0.0, ProbeKind::Esp);
    let Some(pf_report) = preflight_esp_grid(
        dev,
        eval,
        &plan,
        &nodes_buf,
        &tree_bufs,
        &kernels,
        spec,
        &probes,
        ctrl,
    )?
    else {
        return Ok(false);
    };
    let val_dur = val_start.elapsed();
    timings.cpu_validation = val_dur;
    timings.preflight = val_dur;
    if !has_remaining_work() {
        return Ok(!ctrl.is_some_and(EvalControl::is_cancelled));
    }

    let Some(batches) = plan.cached_batches() else {
        return Err("ESP plan missing cached batches for hybrid chunked execution".into());
    };
    let storage = CachedPassBindings::new(&plan, &nodes_buf, &tree_bufs, batches);
    let passes = storage.specs(&plan, &kernels)?;
    let ns_seed = (pf_report.ns_per_item > 0.0).then_some(pf_report.ns_per_item);

    let ok = super::stream::run_grid_passes_on_range(
        dev,
        &passes,
        spec,
        ns_seed,
        ctrl,
        &mut timings,
        next_xbrick_range,
        on_retired_chunk,
        on_aborted_range,
    )?;
    timings.total = total_start.elapsed();
    timings.trace(dev, "esp_grid_hybrid");
    Ok(ok)
}

/// Benchmark helper dispatching `EspMultipolePoints` on `points_bohr` without pre-flight validation.
#[cfg(test)]
pub(crate) fn bench_esp_multipole_points(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    points_bohr: &[[f64; 3]],
    acc: ScreeningAccuracy,
) -> Result<(usize, ComputeTimings), String> {
    let (sorted_pts, _) = brick_pack_points(points_bohr);
    let plan = dev.esp_plan(eval)?;
    let nodes_buf = plan.nodes_buffer(dev, eval, acc, false)?;
    let tree_bufs = plan.tree_buffers(dev, eval, acc, true)?;
    let kernel = dev.kernels.get_checked(dev, KernelId::EspMultipolePoints)?;
    let mp_bindings = make_mp_bindings(&plan, &nodes_buf, &tree_bufs);
    let mut timings = ComputeTimings::default();
    let mut accum = vec![0.0_f64; sorted_pts.len()];
    run_point_chunks_add_df32_f64(
        dev,
        &kernel,
        &sorted_pts,
        &mp_bindings,
        multipole_seed_cost(&plan),
        mp_counts_meta(&plan, &tree_bufs),
        [0, 0],
        &mut accum,
        None,
        (0, 1000),
        &mut timings,
    )?
    .ok_or_else(|| "ESP multipole benchmark unexpectedly cancelled".to_string())?;
    Ok((plan.node_bufs.n_nodes as usize, timings))
}

/// Benchmark helper dispatching `EspMultipoleGrid` on `spec` without pre-flight validation.
#[cfg(test)]
pub(crate) fn bench_esp_multipole_grid(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    spec: GridSpec,
    acc: ScreeningAccuracy,
) -> Result<(usize, ComputeTimings), String> {
    let plan = dev.esp_plan(eval)?;
    let nodes_buf = plan.nodes_buffer(dev, eval, acc, false)?;
    let tree_bufs = plan.tree_buffers(dev, eval, acc, true)?;
    let kernel = dev.kernels.get_checked(dev, KernelId::EspMultipoleGrid)?;
    let mp_bindings = make_mp_bindings(&plan, &nodes_buf, &tree_bufs);
    let total_vox = spec.dims[0] * spec.dims[1] * spec.dims[2];
    let mut timings = ComputeTimings::default();
    let mut accum = vec![0.0_f64; total_vox];
    let mut job = GridJob {
        dev,
        kernel: &kernel,
        spec,
        bindings: &mp_bindings,
        seed_cost_per_voxel: multipole_seed_cost(&plan),
        meta: mp_counts_meta(&plan, &tree_bufs),
        meta_flags: 0,
        max_slab_nx: None,
        accumulate: false,
        per_chunk: None,
    };
    run_grid_chunks_add_df32_f64(&mut job, &mut accum, None, (0, 1000), &mut timings)?
        .ok_or_else(|| "ESP multipole grid benchmark unexpectedly cancelled".to_string())?;
    Ok((plan.node_bufs.n_nodes as usize, timings))
}

/// Benchmark helper dispatching only partitions in angular `tier` (`0..=3`) in flat-range mode
/// on `points_bohr` without pre-flight validation.
#[cfg(test)]
pub(crate) fn bench_esp_tier_points(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    points_bohr: &[[f64; 3]],
    tier: usize,
) -> Result<(usize, usize, ComputeTimings), String> {
    let plan = dev.esp_plan(eval)?;
    let nodes_buf = plan.nodes_buffer(dev, eval, ScreeningAccuracy::Standard, true)?;
    let mut timings = ComputeTimings::default();
    let mut accum = vec![0.0_f64; points_bohr.len()];
    let mut n_pairs = 0usize;
    let mut n_terms = 0usize;
    for (p_idx, spec) in plan.partitions.iter().enumerate() {
        if spec.tier != tier {
            continue;
        }
        let kernel = dev.kernels.get_checked(dev, tier_kernel_id(spec.tier, false))?;
        let batch = plan.batch_for(dev, eval, p_idx)?;
        let bindings = [
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nodes_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: plan.node_bufs.node_tier_ranges.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: batch.pairs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: batch.terms.as_entire_binding(),
            },
        ];
        run_point_chunks_add_df32_f64(
            dev,
            &kernel,
            points_bohr,
            &bindings,
            spec.seed_cost,
            [0, 0, spec.pair_range.len() as u32, 0],
            [ESP_FLAG_FLAT_RANGE, spec.tier as u32],
            &mut accum,
            None,
            (0, 1000),
            &mut timings,
        )?
        .ok_or_else(|| "ESP benchmark unexpectedly cancelled".to_string())?;
        n_pairs += spec.pair_range.len();
        n_terms += eval.pairs[spec.pair_range.clone()]
            .iter()
            .map(|p| p.term_count as usize)
            .sum::<usize>();
    }
    Ok((n_pairs, n_terms, timings))
}

/// Benchmark helper dispatching only partitions in angular `tier` (`0..=3`) in flat-range mode
/// on `spec` without pre-flight validation.
#[cfg(test)]
pub(crate) fn bench_esp_tier_grid(
    dev: &ComputeDevice,
    eval: &Arc<EspEvaluator>,
    spec: GridSpec,
    tier: usize,
) -> Result<(usize, usize, ComputeTimings), String> {
    let plan = dev.esp_plan(eval)?;
    let nodes_buf = plan.nodes_buffer(dev, eval, ScreeningAccuracy::Standard, true)?;
    let total_vox = spec.dims[0] * spec.dims[1] * spec.dims[2];
    let mut timings = ComputeTimings::default();
    let mut accum = vec![0.0_f64; total_vox];
    let mut n_pairs = 0usize;
    let mut n_terms = 0usize;
    for (p_idx, pspec) in plan.partitions.iter().enumerate() {
        if pspec.tier != tier {
            continue;
        }
        let kernel = dev.kernels.get_checked(dev, tier_kernel_id(pspec.tier, true))?;
        let batch = plan.batch_for(dev, eval, p_idx)?;
        let bindings = [
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nodes_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: plan.node_bufs.node_tier_ranges.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: batch.pairs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: batch.terms.as_entire_binding(),
            },
        ];
        let mut job = GridJob {
            dev,
            kernel: &kernel,
            spec,
            bindings: &bindings,
            seed_cost_per_voxel: pspec.seed_cost,
            meta: [0, 0, pspec.pair_range.len() as u32, 0],
            meta_flags: ((pspec.tier as u32) << 16) | ESP_FLAG_FLAT_RANGE,
            max_slab_nx: None,
            accumulate: false,
            per_chunk: None,
        };
        run_grid_chunks_add_df32_f64(&mut job, &mut accum, None, (0, 1000), &mut timings)?
            .ok_or_else(|| "ESP grid benchmark unexpectedly cancelled".to_string())?;
        n_pairs += pspec.pair_range.len();
        n_terms += eval.pairs[pspec.pair_range.clone()]
            .iter()
            .map(|p| p.term_count as usize)
            .sum::<usize>();
    }
    Ok((n_pairs, n_terms, timings))
}

/// Evaluate ESP on GPU for an explicit half-open `pair_range` without pre-flight validation.
/// Returns `v_nuc - v_elec` when `include_nuclear` is true, or `-v_elec` when false
/// (matching `-eval.eval_pair_at(k, p)` for single-pair range `k..(k + 1)`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn eval_esp_pair_range_gpu(
    dev: &ComputeDevice,
    eval: &EspEvaluator,
    points_bohr: &[[f64; 3]],
    pair_range: Range<usize>,
    include_nuclear: bool,
) -> Result<Vec<f32>, String> {
    let n = points_bohr.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if pair_range.start > pair_range.end || pair_range.end > eval.pairs.len() {
        return Err(format!(
            "ESP pair_range {pair_range:?} out of bounds for {} pairs",
            eval.pairs.len()
        ));
    }
    let mut accum: Vec<f64> = if include_nuclear {
        points_bohr.iter().map(|&p| eval.eval_nuclear_at(p)).collect()
    } else {
        vec![0.0; n]
    };
    if pair_range.is_empty() {
        let (out, fin_stats) = finalize_f64_to_f32(&accum);
        if fin_stats.non_finite > 0 {
            return Err(format!(
                "GPU ESP pair-range compute produced {} non-finite values",
                fin_stats.non_finite
            ));
        }
        return Ok(out);
    }

    let plan = EspGpuPlan::build(dev, eval)?;
    let nodes_buf = plan.nodes_buffer(dev, eval, ScreeningAccuracy::Standard, true)?;
    let mut active = Vec::new();
    let mut need_tiers = [false; NUM_ESP_TIERS];
    for (p_idx, spec) in plan.partitions.iter().enumerate() {
        let sub_start = pair_range.start.max(spec.pair_range.start);
        let sub_end = pair_range.end.min(spec.pair_range.end);
        if sub_start < sub_end {
            need_tiers[spec.tier] = true;
            active.push((
                p_idx,
                (sub_start - spec.pair_range.start) as u32,
                (sub_end - spec.pair_range.start) as u32,
            ));
        }
    }
    let kernels = compile_needed_kernels(dev, false, need_tiers, false)?;

    let mut timings = ComputeTimings::default();
    let mut batch_non_finite = 0usize;
    for (p_idx, local_start, local_end) in active {
        let spec = &plan.partitions[p_idx];
        let batch = plan.batch_for(dev, eval, p_idx)?;
        let kernel = kernels.tier_ref(spec.tier)?;
        let bindings = [
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nodes_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: plan.node_bufs.node_tier_ranges.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: batch.pairs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: batch.terms.as_entire_binding(),
            },
        ];
        let stats = run_point_chunks_add_df32_f64(
            dev,
            kernel,
            points_bohr,
            &bindings,
            spec.seed_cost,
            [0, local_start, local_end, 0],
            [ESP_FLAG_FLAT_RANGE, spec.tier as u32],
            &mut accum,
            None,
            (0, 1000),
            &mut timings,
        )?
        .ok_or_else(|| "ESP pair-range evaluation unexpectedly cancelled".to_string())?;
        batch_non_finite += stats.non_finite;
    }

    let (out, fin_stats) = finalize_f64_to_f32(&accum);
    let non_finite = batch_non_finite + fin_stats.non_finite;
    if non_finite > 0 {
        return Err(format!(
            "GPU ESP pair-range compute produced {non_finite} non-finite values"
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::basis::{
        DensityMatrix, Orbital, OrbitalOccupationKind, Shell, ShellConvention, Spin, Wavefunction,
    };
    use crate::chem::esp_multipole::MULTIPOLE_LEN;
    use crate::chem::screening::ScreeningAccuracy;
    use crate::chem::Atom;
    use crate::gpu::bytes::slice_as_bytes;
    use crate::gpu::compute::esp_buffers::GpuMultipoleNode;
    use crate::gpu::compute::stream::{run_point_chunks_add_df32_f64, upload_storage};
    use std::sync::atomic::AtomicBool;

    fn make_atom(sym: &str, bohr: [f64; 3]) -> Atom {
        Atom {
            s: sym.to_string(),
            p: [
                (bohr[0] * 0.529_177_210_9) as f32,
                (bohr[1] * 0.529_177_210_9) as f32,
                (bohr[2] * 0.529_177_210_9) as f32,
            ],
        }
    }

    fn test_dev() -> Option<Arc<ComputeDevice>> {
        ComputeDevice::open_headless(crate::app::settings::env_allow_software_gpu()).ok()
    }

    #[test]
    fn esp_points_planar_and_partial_tail_brick_preserve_order_and_origin_distance() {
        let Some(dev) = test_dev() else {
            eprintln!("SKIP esp_points_planar_and_partial_tail_brick_preserve_order_and_origin_distance: no GPU");
            return;
        };

        // Molecule at origin with compact r_far (< 15 bohr).
        let c0 = [0.0, 0.0, 0.0];
        let sh_s = Shell::new(c0, 0, true, ShellConvention::Fchk, vec![2.5, 0.8], &[0.6, 0.4], true, true);
        let sh_p = Shell::new(c0, 1, true, ShellConvention::Fchk, vec![1.6], &[1.0], true, true);
        let nbf = sh_s.nbf() + sh_p.nbf();
        let mut wf = Wavefunction {
            atoms: vec![make_atom("C", c0)],
            coords_bohr: vec![c0],
            nuclear_charges: vec![6.0],
            shells: vec![sh_s, sh_p],
            nbf,
            n_alpha: 1,
            n_beta: 1,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: vec![Orbital {
                index_1based: 1,
                energy_eh: -0.5,
                occ: 2.0,
                spin: Spin::Alpha,
                sym: String::new(),
                coefs: (0..nbf).map(|i| 0.4 + 0.1 * (i as f64)).collect(),
            }],
            densities: Vec::new(),
        };
        let dm = wf.density_from_orbitals(false);
        wf.densities.push(DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: dm.clone(),
        });
        let eval = Arc::new(EspEvaluator::new(&wf, &dm));

        // 65 strictly planar vertices at x = 25.0 bohr (zero x-span) in scrambled order.
        let mut pts = Vec::with_capacity(65);
        for k in 0..65usize {
            let s = (k * 37) % 65;
            let row = s / 8;
            let col = s % 8;
            let y = -2.0 + 0.5 * (col as f64);
            let z = -2.0 + 0.5 * (row as f64);
            pts.push([25.0, y, z]);
        }

        let ctrl = EvalControl {
            screening: ScreeningAccuracy::Standard,
            ..Default::default()
        };
        let gpu = eval_esp_points_gpu(&dev, &eval, &pts, Some(&ctrl), (0, 1000))
            .expect("planar tail ESP GPU failed")
            .expect("not cancelled");
        assert_eq!(gpu.len(), 65);
        for (i, (&g, &p)) in gpu.iter().zip(&pts).enumerate() {
            let c = eval.eval_point_exact(p);
            assert!(
                within_tolerance(ProbeKind::Esp, g as f64, c),
                "planar order/value mismatch at idx {i} ({p:?}): gpu={g:.6e} cpu={c:.6e}"
            );
        }

        // Directly verify that inactive tail slots [65..128] do NOT pull (0,0,0) into the
        // partial 1-point tail brick's AABB by running cs_esp_multipole_points with a single
        // pure-monopole node at (0,0,0), r_far = 5.0, nuc_charge = 0.0, moments[0] = 10.0.
        let mp_kernel = dev
            .kernels
            .get_checked(&dev, KernelId::EspMultipolePoints)
            .expect("EspMultipolePoints kernel");
        let node = [GpuMultipoleNode {
            center_rfar: [0.0, 0.0, 0.0, 5.0],
            nuc_charge: 0.0,
            max_ord: 0,
            moment_offset: 0,
            flags: 0,
        }];
        let mut moments = vec![0.0f32; MULTIPOLE_LEN];
        moments[0] = 10.0;
        let nodes_buf = upload_storage(&dev, slice_as_bytes(&node), "Tail Test Node").unwrap();
        let moments_buf = upload_storage(&dev, slice_as_bytes(&moments), "Tail Test Moments").unwrap();
        let dummy_tree = dev
            .esp_plan(&eval)
            .unwrap()
            .tree_buffers(&dev, &eval, ScreeningAccuracy::Exact, false)
            .unwrap();
        let bindings = [
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nodes_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: moments_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: dummy_tree.clusters.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: dummy_tree.cluster_moments.as_entire_binding(),
            },
        ];
        let mut accum = vec![0.0f64; 65];
        let mut timings = ComputeTimings::default();
        run_point_chunks_add_df32_f64(
            &dev,
            &mp_kernel,
            &pts,
            &bindings,
            1.0,
            [0, 0, 0, 1],
            [0, 0],
            &mut accum,
            None,
            (0, 1000),
            &mut timings,
        )
        .expect("tail multipole dispatch ok")
        .expect("not cancelled");
        let p_tail = pts[64];
        let r_tail = (p_tail[0] * p_tail[0] + p_tail[1] * p_tail[1] + p_tail[2] * p_tail[2]).sqrt();
        let exp_tail = 10.0 / r_tail;
        assert!(
            (accum[64] - exp_tail).abs() <= 1e-4,
            "partial tail brick pulled origin into AABB: got={:.6e} exp={exp_tail:.6e}",
            accum[64]
        );
    }

    #[test]
    fn esp_tier3_canonical_brick_straddling_rfar_has_zero_boundary_drop() {
        let Some(dev) = test_dev() else {
            eprintln!("SKIP esp_tier3_canonical_brick_straddling_rfar_has_zero_boundary_drop: no GPU");
            return;
        };

        // Pure i-i (l_sum = 12, Tier 3) two-center pair with finite r_far under Standard.
        let ca = [-0.25, 0.0, 0.0];
        let cb = [0.25, 0.0, 0.0];
        let sha = Shell::new(ca, 6, true, ShellConvention::Fchk, vec![1.0], &[1.0], true, true);
        let shb = Shell::new(cb, 6, true, ShellConvention::Fchk, vec![1.0], &[1.0], true, true);
        let na = sha.nbf();
        let nb = shb.nbf();
        let nbf = na + nb;
        let coefs: Vec<f64> = (0..nbf)
            .map(|k| {
                let s = if k % 2 == 0 { 1.0 } else { -1.0 };
                s * (0.4 + 0.3 * ((k as f64) * 1.13).sin())
            })
            .collect();
        let mut wf = Wavefunction {
            atoms: vec![make_atom("C", ca), make_atom("C", cb)],
            coords_bohr: vec![ca, cb],
            nuclear_charges: vec![6.0, 6.0],
            shells: vec![sha, shb],
            nbf,
            n_alpha: 1,
            n_beta: 1,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: vec![Orbital {
                index_1based: 1,
                energy_eh: -0.5,
                occ: 2.0,
                spin: Spin::Alpha,
                sym: String::new(),
                coefs,
            }],
            densities: Vec::new(),
        };
        let dm = wf.density_from_orbitals(false);
        wf.densities.push(DensityMatrix {
            label: "Total SCF Density".into(),
            is_spin: false,
            lower_tri: dm.clone(),
        });
        let eval = Arc::new(EspEvaluator::new(&wf, &dm));
        assert!(
            eval.tier_offsets[4] > eval.tier_offsets[3],
            "fixture must contain Tier-3 (l_sum=12) pairs"
        );

        let acc = ScreeningAccuracy::Standard;
        let n_active = eval.multipole.n_active_approx;
        let (tier3_node_idx, tier3_node) = eval
            .multipole
            .nodes
            .iter()
            .enumerate()
            .find(|(_, nd)| nd.tier_ranges[3].0 < nd.tier_ranges[3].1)
            .expect("must have a node owning Tier-3 pairs");
        let r_far = tier3_node.r_far(acc, n_active, false) as f64;
        assert!(
            r_far.is_finite(),
            "Standard mode must yield finite r_far for Tier-3 node {tier3_node_idx}"
        );
        let cz = tier3_node.center[2];
        let cx = tier3_node.center[0];
        let cy = tier3_node.center[1];

        // 1. 64-point brick straddling r_far along z (Morton order along z keeps indices 0..32 < r_far, 32..64 >= r_far).
        let mut pts = Vec::with_capacity(64);
        for i in 0..64usize {
            let z = cz + r_far - 0.8 + (i as f64) * (1.6 / 63.0);
            pts.push([cx, cy, z]);
        }
        let ctrl = EvalControl {
            screening: acc,
            ..Default::default()
        };
        let gpu_pts = eval_esp_points_gpu(&dev, &eval, &pts, Some(&ctrl), (0, 1000))
            .expect("Tier-3 straddling points GPU failed")
            .expect("not cancelled");
        let mut max_pt_err = 0.0_f64;
        for (i, (&g, &p)) in gpu_pts.iter().zip(&pts).enumerate() {
            let c = eval.eval_point_exact(p);
            let d = (g as f64 - c).abs();
            max_pt_err = max_pt_err.max(d);
            assert!(
                d <= 2e-5,
                "Tier-3 point straddle error at {i} (z={:.4}, r_far={r_far:.4}): gpu={g:.6e} cpu={c:.6e} |d|={d:.3e}",
                p[2] - cz
            );
        }

        // 2. 4x4x4 grid brick straddling r_far across z=0..2 (near) and z=2..4 (far) halves (WG_GRID_Z = 2).
        let spec = GridSpec {
            origin: [cx - 0.15, cy - 0.15, cz + r_far - 0.75],
            axes: [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.5]],
            dims: [4, 4, 4],
        };
        let gpu_grid = eval_esp_grid_gpu(&dev, &eval, spec, "t3".into(), Some(&ctrl), (0, 1000))
            .expect("Tier-3 straddling grid GPU failed")
            .expect("not cancelled");
        let mut max_grid_err = 0.0_f64;
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    let p = voxel_bohr(&spec, i, j, k);
                    let g = gpu_grid.data[(i * 4 + j) * 4 + k] as f64;
                    let c = eval.eval_point_exact(p);
                    let d = (g - c).abs();
                    max_grid_err = max_grid_err.max(d);
                    assert!(
                        d <= 2e-5,
                        "Tier-3 grid straddle error at ({i},{j},{k}): gpu={g:.6e} cpu={c:.6e} |d|={d:.3e}"
                    );
                }
            }
        }
        assert!(max_pt_err <= 2e-5 && max_grid_err <= 2e-5);
    }

    #[test]
    fn esp_cached_evaluator_respects_screening_accuracy_switches() {
        let Some(dev) = test_dev() else {
            eprintln!("SKIP esp_cached_evaluator_respects_screening_accuracy_switches: no GPU");
            return;
        };

        // Pure two-center s-s dipole inside one 1.5-bohr cell (zero monopole, zero high-l rounding):
        // 3 primitives per shell give 3x3 = 9 >= MIN_TWOCENTER_MP_PAIRS pairs per mirrored cluster,
        // yielding tiny |V|, large rho ~ 0.273 bohr, rf_fast < rf_std < +inf, and a measurable Fast vs Exact gap.
        let ca = [0.40, 0.0, 0.0];
        let cb = [1.10, 0.0, 0.0];
        let tight_exp = vec![16.0, 16.5, 17.0];
        let valence_exp = vec![2.0, 2.05, 2.1];
        let prim_c = [0.4, 0.3, 0.3];
        let sh_a0 = Shell::new(ca, 0, true, ShellConvention::Fchk, tight_exp.clone(), &prim_c, true, true);
        let sh_a1 = Shell::new(ca, 0, true, ShellConvention::Fchk, valence_exp.clone(), &prim_c, true, true);
        let sh_b0 = Shell::new(cb, 0, true, ShellConvention::Fchk, valence_exp, &prim_c, true, true);
        let sh_b1 = Shell::new(cb, 0, true, ShellConvention::Fchk, tight_exp, &prim_c, true, true);
        let mut dm = vec![0.0f64; 4 * 5 / 2];
        dm[2 * 3 / 2] = 30.0; // (sh_a0=0, sh_b0=2)
        dm[3 * 4 / 2 + 1] = -30.0; // (sh_a1=1, sh_b1=3)
        let wf = Wavefunction {
            atoms: vec![make_atom("C", ca), make_atom("C", cb)],
            coords_bohr: vec![ca, cb],
            nuclear_charges: vec![0.0, 0.0],
            shells: vec![sh_a0, sh_a1, sh_b0, sh_b1],
            nbf: 4,
            n_alpha: 0,
            n_beta: 0,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: vec![DensityMatrix {
                label: "Total SCF Density".into(),
                is_spin: false,
                lower_tri: dm.clone(),
            }],
        };
        let eval = Arc::new(EspEvaluator::new(&wf, &dm));
        let n_active = eval.multipole.n_active_approx;

        // Locate the core-band two-center node where Fast uses a strictly smaller finite r_far than Exact (+inf).
        let tc = eval
            .multipole
            .nodes
            .iter()
            .find(|nd| nd.c_shift > 0.0 && nd.nuc_charge == 0.0 && nd.gamma_min >= 8.0)
            .expect("fixture must contain a core two-center multipole node");
        let rf_fast = tc.r_far(ScreeningAccuracy::Fast, n_active, false) as f64;
        let rf_std = tc.r_far(ScreeningAccuracy::Standard, n_active, false) as f64;
        let rf_exact = tc.r_far(ScreeningAccuracy::Exact, n_active, false) as f64;
        assert!(rf_fast < rf_std && rf_exact.is_infinite());

        // Place all 64 points in a tight +x brick strictly beyond rf_fast (d_brick >= rf_fast + 0.05)
        // and inside rf_std so Fast genuinely evaluates the multipole branch while Standard and Exact
        // evaluate the near-field direct branch.
        let pts: Vec<[f64; 3]> = (0..64)
            .map(|i| {
                let r = rf_fast + 0.05 + (i as f64) * 0.004;
                let y = 0.005 * ((i % 8) as f64 - 3.5);
                let z = 0.005 * ((i / 8) as f64 - 3.5);
                [tc.center[0] + r, tc.center[1] + y, tc.center[2] + z]
            })
            .collect();
        let cpu_exact: Vec<f64> = pts.iter().map(|&p| eval.eval_point_exact(p)).collect();

        let ctrl_fast = EvalControl {
            screening: ScreeningAccuracy::Fast,
            ..Default::default()
        };
        let ctrl_std = EvalControl {
            screening: ScreeningAccuracy::Standard,
            ..Default::default()
        };
        let ctrl_exact = EvalControl {
            exact: true,
            screening: ScreeningAccuracy::Exact,
            ..Default::default()
        };

        let g_fast = eval_esp_points_gpu(&dev, &eval, &pts, Some(&ctrl_fast), (0, 1000))
            .expect("Fast failed")
            .expect("Fast cancelled");
        let plan_after_fast = dev.esp_plan(&eval).expect("plan after Fast");
        let g_std = eval_esp_points_gpu(&dev, &eval, &pts, Some(&ctrl_std), (0, 1000))
            .expect("Standard failed")
            .expect("Standard cancelled");
        let g_exact = eval_esp_points_gpu(&dev, &eval, &pts, Some(&ctrl_exact), (0, 1000))
            .expect("Exact failed")
            .expect("Exact cancelled");
        let plan_after_exact = dev.esp_plan(&eval).expect("plan after Exact");
        assert!(
            Arc::ptr_eq(&plan_after_fast, &plan_after_exact),
            "Switching ScreeningAccuracy must reuse cached EspGpuPlan"
        );

        let max_err = |got: &[f32]| -> f64 {
            got.iter()
                .zip(&cpu_exact)
                .map(|(&g, &c)| (g as f64 - c).abs())
                .fold(0.0_f64, f64::max)
        };
        let err_fast = max_err(&g_fast);
        let err_std = max_err(&g_std);
        let err_exact = max_err(&g_exact);
        eprintln!(
            "screening_switch: rf_fast={rf_fast:.4} rf_std={rf_std:.4} err_fast={err_fast:.3e} err_std={err_std:.3e} err_exact={err_exact:.3e}"
        );
        assert!(
            err_exact < err_fast,
            "Exact must be more accurate than Fast on cached evaluator: exact={err_exact:.3e} std={err_std:.3e} fast={err_fast:.3e}"
        );
        assert!(err_std <= 2e-4 && err_fast <= 2e-4);

        // force_direct_all helper also matches Exact accurately.
        let g_direct = eval_esp_points_gpu_force_direct(&dev, &eval, &pts, Some(&ctrl_fast), (0, 1000))
            .expect("force_direct failed")
            .expect("force_direct cancelled");
        assert!(max_err(&g_direct) <= 2e-5);

        // Pre-cancelled EvalControl returns Ok(None) cleanly without marking device failed.
        let cancel_flag = Arc::new(AtomicBool::new(true));
        let ctrl_cancel = EvalControl {
            cancel: cancel_flag,
            screening: ScreeningAccuracy::Standard,
            ..Default::default()
        };
        let cancelled = eval_esp_points_gpu(&dev, &eval, &pts, Some(&ctrl_cancel), (0, 1000))
            .expect("cancelled call must return Ok(None)");
        assert!(cancelled.is_none());
        assert!(!dev.has_failed(), "cancellation must not mark device failed");
    }

    #[test]
    fn join_cpu_probe_thread_propagates_panic_as_err() {
        let panic_res = std::thread::spawn(|| -> Option<Vec<f64>> {
            panic!("synthetic probe failure");
        })
        .join();
        let err = super::join_cpu_probe_handle(panic_res)
            .expect_err("panicked CPU probe thread must return Err rather than Ok(None)");
        assert!(
            err.contains("panicked") && err.contains("synthetic probe failure"),
            "unexpected panic error string: {err}"
        );
    }
}
