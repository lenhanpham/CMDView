//! Double-buffered streaming compute executor, adaptive chunk planner, and readback statistics.

use crate::chem::orbital_eval::{EvalControl, GridSpec};
use crate::gpu::block_on::block_on;
use crate::gpu::bytes::{as_bytes, slice_as_bytes, PodBytes};
use crate::gpu::compute::device::ComputeDevice;
use crate::gpu::compute::kernels::{Kernel, UniformKind};
use crate::gpu::compute::{create_storage_init, GridUniform};
use std::ops::Range;
use std::sync::mpsc;
use std::time::{Duration, Instant};

const TARGET_CHUNK_MS: f64 = 30.0;
const SEED_COST_PER_SEC: f64 = 1e9;
pub(crate) const MAX_GRID_CHUNK_BYTES: u64 = 16 << 20;
const MAX_POINT_CHUNK_COUNT: usize = 262_144;

/// Uniform header shared by point- and grid-evaluation ESP compute kernels.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct EspUniform {
    /// `[n_items, n_nuc, pair_begin, pair_end]`
    pub(crate) counts: [u32; 4],
    /// `[flags, node_end, tier, 0]`; bit 0 = include nuclear term, bit 1 = accumulate into `out_esp`.
    pub(crate) flags: [u32; 4],
    /// Grid geometry used by `cs_esp_grid` (zeroed for `cs_esp_points`).
    pub(crate) origin_slab: [f32; 4],
    pub(crate) ax0: [f32; 4],
    pub(crate) ax1: [f32; 4],
    pub(crate) ax2: [f32; 4],
    /// `[slab_nx, ny, nz, 0]`
    pub(crate) dims: [u32; 4],
}

unsafe impl PodBytes for EspUniform {}

/// Adaptive chunk size controller aiming for `TARGET_CHUNK_MS` per GPU submission.
pub(crate) struct ChunkPlanner {
    total_units: usize,
    granularity: usize,
    max_aligned: usize,
    cursor: usize,
    chunk_size: usize,
}

impl ChunkPlanner {
    /// Create a planner over `total_units`, emitting multiples of `unit_granularity` (except the last)
    /// bounded by `max_units_per_chunk`, seeded from `seed_cost_per_unit` at `1e9` cost units/s.
    pub(crate) fn new(
        total_units: usize,
        unit_granularity: usize,
        seed_cost_per_unit: f64,
        max_units_per_chunk: usize,
    ) -> Self {
        let max_cap = max_units_per_chunk.max(1);
        let eff_gran = unit_granularity.max(1).min(max_cap);
        let max_aligned = (max_cap / eff_gran) * eff_gran;
        let seed_units = if seed_cost_per_unit.is_finite() && seed_cost_per_unit > 0.0 {
            (TARGET_CHUNK_MS * 1e-3 * SEED_COST_PER_SEC) / seed_cost_per_unit
        } else {
            max_aligned as f64
        };
        let initial = if seed_units.is_finite() {
            seed_units.clamp(eff_gran as f64, max_aligned as f64) as usize
        } else {
            max_aligned
        };
        let chunk_size = ((initial / eff_gran) * eff_gran).clamp(eff_gran, max_aligned);
        Self {
            total_units,
            granularity: eff_gran,
            max_aligned,
            cursor: 0,
            chunk_size,
        }
    }

    /// Return the next half-open chunk range, or `None` when all units have been issued.
    pub(crate) fn next_chunk(&mut self) -> Option<Range<usize>> {
        if self.cursor >= self.total_units {
            return None;
        }
        let len = self.chunk_size.min(self.total_units - self.cursor).max(1);
        let start = self.cursor;
        self.cursor += len;
        Some(start..self.cursor)
    }

    /// Feed measured submit-to-map wall time for a chunk of `units` to adapt subsequent chunk sizes.
    pub(crate) fn record(&mut self, units: usize, elapsed: Duration) {
        if units == 0 {
            return;
        }
        let elapsed_ms = elapsed.as_secs_f64() * 1e3;
        let raw_target = if elapsed_ms <= 1e-6 {
            self.chunk_size.saturating_mul(2) as f64
        } else {
            (units as f64) * (TARGET_CHUNK_MS / elapsed_ms)
        };
        let growth_cap = self.chunk_size.saturating_mul(2).min(self.max_aligned);
        let clamped = raw_target.clamp(self.granularity as f64, growth_cap as f64) as usize;
        let aligned = (clamped / self.granularity) * self.granularity;
        self.chunk_size = aligned.clamp(self.granularity, self.max_aligned);
    }
}

/// Finite extrema and non-finite element count accumulated during GPU readback copy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ReadbackStats {
    pub(crate) min: f32,
    pub(crate) max: f32,
    pub(crate) non_finite: usize,
}

impl Default for ReadbackStats {
    fn default() -> Self {
        Self {
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            non_finite: 0,
        }
    }
}

impl ReadbackStats {
    pub(crate) fn merge(&mut self, other: ReadbackStats) {
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
        self.non_finite += other.non_finite;
    }
}

/// Decode little-endian `f32` bytes into `dst` while computing finite min/max and non-finite count.
pub(crate) fn copy_f32_le_with_stats(src: &[u8], dst: &mut [f32]) -> ReadbackStats {
    debug_assert_eq!(src.len(), dst.len() * 4);
    let mut stats = ReadbackStats::default();
    for (&[b0, b1, b2, b3], out) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
        let v = f32::from_le_bytes([b0, b1, b2, b3]);
        *out = v;
        if v.is_finite() {
            if v < stats.min {
                stats.min = v;
            }
            if v > stats.max {
                stats.max = v;
            }
        } else {
            stats.non_finite += 1;
        }
    }
    stats
}

/// Decode little-endian double-float `(hi, lo)` `f32` pairs and accumulate `(hi as f64) + (lo as f64)`
/// into `dst`. Non-finite `hi` or `lo` poisons the element to `f64::NAN` and increments `non_finite`.
pub(crate) fn copy_df32_le_add_f64_with_stats(src: &[u8], dst: &mut [f64]) -> ReadbackStats {
    debug_assert_eq!(src.len(), dst.len() * 8);
    let mut stats = ReadbackStats::default();
    for (&[h0, h1, h2, h3, l0, l1, l2, l3], out) in
        src.as_chunks::<8>().0.iter().zip(dst.iter_mut())
    {
        let hi = f32::from_le_bytes([h0, h1, h2, h3]);
        let lo = f32::from_le_bytes([l0, l1, l2, l3]);
        if !hi.is_finite() || !lo.is_finite() {
            *out = f64::NAN;
            stats.non_finite += 1;
            continue;
        }
        let sum = (hi as f64) + (lo as f64);
        *out += sum;
        let v = sum as f32;
        if v.is_finite() {
            if v < stats.min {
                stats.min = v;
            }
            if v > stats.max {
                stats.max = v;
            }
        } else {
            stats.non_finite += 1;
        }
    }
    stats
}

/// Cast accumulated `f64` values to `f32` while computing final finite min/max and non-finite count.
pub(crate) fn finalize_f64_to_f32(src: &[f64]) -> (Vec<f32>, ReadbackStats) {
    let mut out = Vec::with_capacity(src.len());
    let mut stats = ReadbackStats::default();
    for &acc in src {
        let v = acc as f32;
        out.push(v);
        if v.is_finite() {
            if v < stats.min {
                stats.min = v;
            }
            if v > stats.max {
                stats.max = v;
            }
        } else {
            stats.non_finite += 1;
        }
    }
    (out, stats)
}

/// Return `Ok(())` if `bytes` fits within `budget`, otherwise an explanatory error.
pub(crate) fn fits_storage(bytes: u64, budget: u64) -> Result<(), String> {
    if bytes <= budget {
        Ok(())
    } else {
        Err(format!(
            "Buffer size {bytes} bytes exceeds GPU compute storage budget ({budget} bytes)"
        ))
    }
}

/// Upload an immutable storage buffer after verifying it fits within `dev.storage_budget()`.
pub(crate) fn upload_storage(
    dev: &ComputeDevice,
    bytes: &[u8],
    label: &str,
) -> Result<wgpu::Buffer, String> {
    let size = (bytes.len() as u64).max(16);
    fits_storage(size, dev.storage_budget())?;
    let val_scope = dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let oom_scope = dev.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let res = create_storage_init(&dev.device, &dev.queue, bytes, label);
    let oom_err = block_on(oom_scope.pop());
    let val_err = block_on(val_scope.pop());
    if let Some(err) = val_err.or(oom_err) {
        let msg = format!("{label} GPU upload error: {err}");
        dev.mark_failed(msg.clone());
        return Err(msg);
    }
    let buf = res?;
    check_device_failed(dev)?;
    Ok(buf)
}

/// Per-stage GPU compute timing breakdown, printed when `CMDVIEW_COMPUTE_TRACE=1`.
#[derive(Default, Clone, Debug)]
pub(crate) struct ComputeTimings {
    pub(crate) device_init: Duration,
    pub(crate) kernel_compile: Duration,
    pub(crate) upload: Duration,
    pub(crate) dispatch_and_readback: Duration,
    pub(crate) cpu_validation: Duration,
    pub(crate) total: Duration,
    #[cfg(test)]
    pub(crate) chunk0_units: usize,
    #[cfg(test)]
    pub(crate) chunk0_elapsed: Duration,
    #[cfg(test)]
    pub(crate) chunk_count: usize,
}

impl ComputeTimings {
    pub(crate) fn trace(&self, label: &str) {
        if std::env::var("CMDVIEW_COMPUTE_TRACE")
            .ok()
            .is_some_and(|v| v == "1")
        {
            eprintln!(
                "[compute trace] {label}: init={:.2}ms compile={:.2}ms upload={:.2}ms dispatch+read={:.2}ms validate={:.2}ms total={:.2}ms",
                self.device_init.as_secs_f64() * 1e3,
                self.kernel_compile.as_secs_f64() * 1e3,
                self.upload.as_secs_f64() * 1e3,
                self.dispatch_and_readback.as_secs_f64() * 1e3,
                self.cpu_validation.as_secs_f64() * 1e3,
                self.total.as_secs_f64() * 1e3,
            );
        }
    }
}

/// Descriptor for a chunked 3D grid compute job executed across x-slabs.
/// `meta` maps to `[u_grid.info.x, u_grid.info.y, u_grid.info.z, u_grid.dims.w]`.
/// `meta_flags` occupies bits `1..=31` of `u_grid.info.w`, while bit `0` stays `accumulate`.
pub(crate) struct GridJob<'a, 'b> {
    pub(crate) dev: &'a ComputeDevice,
    pub(crate) kernel: &'a Kernel,
    pub(crate) spec: GridSpec,
    pub(crate) bindings: &'a [wgpu::BindGroupEntry<'a>],
    pub(crate) seed_cost_per_voxel: f64,
    pub(crate) meta: [u32; 4],
    pub(crate) meta_flags: u32,
    pub(crate) max_slab_nx: Option<usize>,
    pub(crate) accumulate: bool,
    #[allow(clippy::type_complexity)]
    pub(crate) per_chunk:
        Option<&'b mut dyn FnMut(Range<usize>) -> Result<Vec<(u32, wgpu::Buffer)>, String>>,
}

struct GridSlot {
    uniform_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
}

struct PointSlot {
    uniform_buf: wgpu::Buffer,
    points_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
}

struct InFlight {
    slot: usize,
    range: Range<usize>,
    elem_range: Range<usize>,
    submission: Option<wgpu::SubmissionIndex>,
    submit_at: Instant,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

fn check_device_failed(dev: &ComputeDevice) -> Result<(), String> {
    if dev.has_failed() {
        let detail = dev
            .last_error
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .unwrap_or_else(|| "Compute GPU device error or lost".into());
        Err(detail)
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum ProgressScale {
    Linear { offset: u32, total: u32 },
    Permille { start: u32, end: u32, total: u32 },
}

enum ReadbackDst<'a> {
    ReplaceF32(&'a mut [f32]),
    AddDf32ToF64(&'a mut [f64]),
}

impl ReadbackDst<'_> {
    fn elem_bytes(&self) -> usize {
        match self {
            Self::ReplaceF32(_) => 4,
            Self::AddDf32ToF64(_) => 8,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::ReplaceF32(s) => s.len(),
            Self::AddDf32ToF64(s) => s.len(),
        }
    }

    fn copy_chunk(&mut self, mapped: &[u8], elem_range: Range<usize>) -> ReadbackStats {
        match self {
            Self::ReplaceF32(s) => copy_f32_le_with_stats(mapped, &mut s[elem_range]),
            Self::AddDf32ToF64(s) => copy_df32_le_add_f64_with_stats(mapped, &mut s[elem_range]),
        }
    }

    fn as_f32_slice(&self, elem_range: Range<usize>) -> Option<&[f32]> {
        match self {
            Self::ReplaceF32(s) => Some(&s[elem_range]),
            Self::AddDf32ToF64(_) => None,
        }
    }
}

struct DrainCtx<'a, 'b, 'c> {
    dev: &'a ComputeDevice,
    out: &'b mut ReadbackDst<'c>,
    stats: &'b mut ReadbackStats,
    planner: &'b mut ChunkPlanner,
    ctrl: Option<&'a EvalControl>,
    progress: ProgressScale,
    timings: &'b mut ComputeTimings,
}

fn drain_in_flight(
    ctx: &mut DrainCtx<'_, '_, '_>,
    staging: &wgpu::Buffer,
    in_flight: InFlight,
) -> Result<(), String> {
    let byte_len = (in_flight.elem_range.len() * ctx.out.elem_bytes()) as u64;
    let poll_res = ctx.dev.device.poll(wgpu::PollType::Wait {
        submission_index: in_flight.submission,
        timeout: None,
    });
    if let Err(e) = poll_res {
        let msg = format!("GPU compute poll failed: {e}");
        ctx.dev.mark_failed(msg.clone());
        return Err(msg);
    }
    in_flight
        .rx
        .recv()
        .map_err(|e| {
            let msg = format!("GPU compute readback channel failed: {e}");
            ctx.dev.mark_failed(msg.clone());
            msg
        })?
        .map_err(|e| {
            let msg = format!("GPU compute buffer map failed: {e}");
            ctx.dev.mark_failed(msg.clone());
            msg
        })?;
    let elapsed = in_flight.submit_at.elapsed();

    let slice = staging.slice(..byte_len);
    let mapped = slice.get_mapped_range().map_err(|e| {
        let msg = format!("GPU compute get_mapped_range failed: {e}");
        ctx.dev.mark_failed(msg.clone());
        msg
    })?;
    let chunk_stats = ctx.out.copy_chunk(&mapped, in_flight.elem_range);
    drop(mapped);
    staging.unmap();

    check_device_failed(ctx.dev)?;
    ctx.stats.merge(chunk_stats);
    let chunk_units = in_flight.range.len();
    ctx.planner.record(chunk_units, elapsed);
    ctx.timings.dispatch_and_readback += elapsed;
    #[cfg(test)]
    {
        if ctx.timings.chunk_count == 0 {
            ctx.timings.chunk0_units = chunk_units;
            ctx.timings.chunk0_elapsed = elapsed;
        }
        ctx.timings.chunk_count += 1;
    }
    if let Some(c) = ctx.ctrl {
        match ctx.progress {
            ProgressScale::Linear { offset, total } => {
                c.set_progress(offset as usize + in_flight.range.end, total as usize);
            }
            ProgressScale::Permille { start, end, total } => {
                if total > 0 {
                    let s = start.min(1000);
                    let e = end.max(s).min(1000);
                    let span = (e - s) as u64;
                    let pm = s + ((in_flight.range.end as u64 * span) / total as u64).min(span) as u32;
                    c.advance_progress(pm);
                }
            }
        }
    }
    Ok(())
}

/// Execute a 3D grid compute kernel in double-buffered x-slabs, returning `Ok(None)` if cancelled.
pub(crate) fn run_grid_chunks(
    job: &mut GridJob<'_, '_>,
    out: &mut [f32],
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
    timings: &mut ComputeTimings,
) -> Result<Option<ReadbackStats>, String> {
    run_grid_chunks_scaled(
        job,
        ReadbackDst::ReplaceF32(out),
        ctrl,
        ProgressScale::Linear {
            offset: progress.0,
            total: progress.1,
        },
        timings,
    )
}

/// Execute a 3D grid compute kernel mapping slab completion monotonically into `progress_range` (permille).
pub(crate) fn run_grid_chunks_permille(
    job: &mut GridJob<'_, '_>,
    out: &mut [f32],
    ctrl: Option<&EvalControl>,
    progress_range: (u32, u32),
    timings: &mut ComputeTimings,
) -> Result<Option<ReadbackStats>, String> {
    let scale = ProgressScale::Permille {
        start: progress_range.0,
        end: progress_range.1,
        total: job.spec.dims[0] as u32,
    };
    run_grid_chunks_scaled(job, ReadbackDst::ReplaceF32(out), ctrl, scale, timings)
}

/// Execute a 3D grid compute kernel mapping slab completion monotonically into `progress_range` (permille)
/// and accumulating `vec2<f32>` double-float readbacks directly into `out_f64` on the host.
/// For `UniformKind::Esp`, `job.meta[3]` maps to `flags[1]` (`node_end`) and `job.meta_flags >> 16`
/// maps to `flags[2]` (`tier`).
pub(crate) fn run_grid_chunks_add_df32_f64(
    job: &mut GridJob<'_, '_>,
    out_f64: &mut [f64],
    ctrl: Option<&EvalControl>,
    progress_range: (u32, u32),
    timings: &mut ComputeTimings,
) -> Result<Option<ReadbackStats>, String> {
    let scale = ProgressScale::Permille {
        start: progress_range.0,
        end: progress_range.1,
        total: job.spec.dims[0] as u32,
    };
    run_grid_chunks_scaled(
        job,
        ReadbackDst::AddDf32ToF64(out_f64),
        ctrl,
        scale,
        timings,
    )
}

fn run_grid_chunks_scaled(
    job: &mut GridJob<'_, '_>,
    mut out_dst: ReadbackDst<'_>,
    ctrl: Option<&EvalControl>,
    progress: ProgressScale,
    timings: &mut ComputeTimings,
) -> Result<Option<ReadbackStats>, String> {
    let [nx, ny, nz] = job.spec.dims;
    if nx == 0 || ny == 0 || nz == 0 {
        return Ok(Some(ReadbackStats::default()));
    }
    let slab_vox = ny.checked_mul(nz).ok_or("Grid slab size overflow")?;
    let total_vox = nx.checked_mul(slab_vox).ok_or("Grid size overflow")?;
    if out_dst.len() != total_vox {
        return Err(format!(
            "Grid output length {} does not match dims product {total_vox}",
            out_dst.len()
        ));
    }

    let budget = job.dev.storage_budget();
    let elem_bytes = out_dst.elem_bytes();
    let min_slab_bytes = (slab_vox as u64)
        .checked_mul(elem_bytes as u64)
        .ok_or("Grid slab byte size overflow")?;
    fits_storage(min_slab_bytes.max(16), budget)?;
    let max_bind_vox = (budget.min(MAX_GRID_CHUNK_BYTES) / elem_bytes as u64) as usize;
    let base_max_slab_nx = (max_bind_vox / slab_vox).clamp(1, nx);
    let max_slab_nx = match job.max_slab_nx {
        Some(cap) => cap.clamp(1, base_max_slab_nx),
        None => base_max_slab_nx,
    };
    let slot_out_bytes = ((max_slab_nx * slab_vox * elem_bytes) as u64).max(16);
    let uniform_size = match job.kernel.uniform_kind {
        UniformKind::Grid => std::mem::size_of::<GridUniform>() as u64,
        UniformKind::Esp => std::mem::size_of::<EspUniform>() as u64,
    };
    let eff_accumulate = job.accumulate && matches!(out_dst, ReadbackDst::ReplaceF32(_));

    let dev = job.dev;
    let val_scope = dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let oom_scope = dev.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

    let make_slot = || GridSlot {
        uniform_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView Grid Compute Uniform"),
            size: uniform_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        out_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView Grid Compute Out"),
            size: slot_out_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        staging_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView Grid Compute Staging"),
            size: slot_out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }),
    };
    let slots = [make_slot(), make_slot()];

    let run_res = (|| -> Result<Option<ReadbackStats>, String> {
        let mut planner = ChunkPlanner::new(
            nx,
            4,
            job.seed_cost_per_voxel * slab_vox as f64,
            max_slab_nx,
        );
        let mut stats = ReadbackStats::default();
        let mut prev: Option<InFlight> = None;
        let mut slot_idx = 0usize;
        #[cfg(test)]
        let mut chunk_idx = 0usize;

        while let Some(range) = planner.next_chunk() {
            if ctrl.is_some_and(EvalControl::is_cancelled) {
                return Ok(None);
            }
            let slab_nx = range.len();
            let elem_range = (range.start * slab_vox)..(range.end * slab_vox);
            let byte_len = (elem_range.len() * elem_bytes) as u64;
            let slot = &slots[slot_idx];

            let upload_start = Instant::now();
            let origin_slab = [
                job.spec.origin[0] as f32,
                job.spec.origin[1] as f32,
                job.spec.origin[2] as f32,
                range.start as f32,
            ];
            let ax0 = [
                job.spec.axes[0][0] as f32,
                job.spec.axes[0][1] as f32,
                job.spec.axes[0][2] as f32,
                0.0,
            ];
            let ax1 = [
                job.spec.axes[1][0] as f32,
                job.spec.axes[1][1] as f32,
                job.spec.axes[1][2] as f32,
                0.0,
            ];
            let ax2 = [
                job.spec.axes[2][0] as f32,
                job.spec.axes[2][1] as f32,
                job.spec.axes[2][2] as f32,
                0.0,
            ];
            match job.kernel.uniform_kind {
                UniformKind::Grid => {
                    let u = GridUniform {
                        origin_slab,
                        ax0,
                        ax1,
                        ax2,
                        dims: [slab_nx as u32, ny as u32, nz as u32, job.meta[3]],
                        meta: [
                            job.meta[0],
                            job.meta[1],
                            job.meta[2],
                            (job.meta_flags & !1u32) | u32::from(eff_accumulate),
                        ],
                    };
                    dev.queue.write_buffer(&slot.uniform_buf, 0, as_bytes(&u));
                }
                UniformKind::Esp => {
                    let u = EspUniform {
                        counts: [
                            (slab_nx * slab_vox) as u32,
                            job.meta[0],
                            job.meta[1],
                            job.meta[2],
                        ],
                        flags: [
                            ((job.meta_flags & 0xFFFF) & !2u32) | (u32::from(eff_accumulate) << 1),
                            job.meta[3],
                            job.meta_flags >> 16,
                            0,
                        ],
                        origin_slab,
                        ax0,
                        ax1,
                        ax2,
                        dims: [slab_nx as u32, ny as u32, nz as u32, 0],
                    };
                    dev.queue.write_buffer(&slot.uniform_buf, 0, as_bytes(&u));
                }
            }
            if eff_accumulate
                && let Some(prev_out) = out_dst.as_f32_slice(elem_range.clone())
            {
                dev.queue
                    .write_buffer(&slot.out_buf, 0, slice_as_bytes(prev_out));
            }
            timings.upload += upload_start.elapsed();

            let extra = if let Some(f) = job.per_chunk.as_deref_mut() {
                f(range.clone())?
            } else {
                Vec::new()
            };
            let mut entries = Vec::with_capacity(2 + job.bindings.len() + extra.len());
            entries.push(wgpu::BindGroupEntry {
                binding: 0,
                resource: slot.uniform_buf.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: job.kernel.out_binding,
                resource: slot.out_buf.as_entire_binding(),
            });
            entries.extend_from_slice(job.bindings);
            for (binding, buf) in &extra {
                entries.push(wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buf.as_entire_binding(),
                });
            }

            let bind_group = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("CMDView Grid Compute BG"),
                layout: &job.kernel.bgl,
                entries: &entries,
            });

            let mut enc = dev
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("CMDView Grid Compute Encoder"),
                });
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("CMDView Grid Compute Pass"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&job.kernel.pipeline);
                cp.set_bind_group(0, &bind_group, &[]);
                cp.dispatch_workgroups(
                    (slab_nx as u32).div_ceil(job.kernel.wg_size[0].max(1)),
                    (ny as u32).div_ceil(job.kernel.wg_size[1].max(1)),
                    (nz as u32).div_ceil(job.kernel.wg_size[2].max(1)),
                );
            }
            enc.copy_buffer_to_buffer(&slot.out_buf, 0, &slot.staging_buf, 0, byte_len);
            let submit_at = Instant::now();
            let submission = dev.queue.submit(std::iter::once(enc.finish()));

            let (tx, rx) = mpsc::channel();
            slot.staging_buf
                .slice(..byte_len)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });

            if let Some(in_flight) = prev.take() {
                let mut dctx = DrainCtx {
                    dev,
                    out: &mut out_dst,
                    stats: &mut stats,
                    planner: &mut planner,
                    ctrl,
                    progress,
                    timings,
                };
                drain_in_flight(&mut dctx, &slots[in_flight.slot].staging_buf, in_flight)?;
            }

            prev = Some(InFlight {
                slot: slot_idx,
                range,
                elem_range,
                submission,
                submit_at,
                rx,
            });
            slot_idx ^= 1;
            #[cfg(test)]
            {
                chunk_idx += 1;
                if let Some(hook) = dev.take_after_chunk_hook(chunk_idx) {
                    hook(&dev.device);
                }
            }
        }

        if let Some(in_flight) = prev.take() {
            let mut dctx = DrainCtx {
                dev,
                out: &mut out_dst,
                stats: &mut stats,
                planner: &mut planner,
                ctrl,
                progress,
                timings,
            };
            drain_in_flight(&mut dctx, &slots[in_flight.slot].staging_buf, in_flight)?;
        }

        Ok(Some(stats))
    })();

    let oom_err = block_on(oom_scope.pop());
    let val_err = block_on(val_scope.pop());
    if let Some(err) = val_err.or(oom_err) {
        let msg = format!("Grid GPU compute error: {err}");
        dev.mark_failed(msg.clone());
        return Err(msg);
    }
    run_res
}

/// Execute a point-based compute kernel in double-buffered chunks, returning `Ok(None)` if cancelled.
/// `meta` fills `[n_nuc, pair_begin, pair_end, flags]`, where `flags` bit 0 selects the nuclear term
/// and `accumulate` sets `flags` bit 1.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_point_chunks(
    dev: &ComputeDevice,
    kernel: &Kernel,
    points_bohr: &[[f64; 3]],
    bindings: &[wgpu::BindGroupEntry<'_>],
    seed_cost_per_point: f64,
    meta: [u32; 4],
    out: &mut [f32],
    accumulate: bool,
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
    timings: &mut ComputeTimings,
) -> Result<Option<ReadbackStats>, String> {
    run_point_chunks_scaled(
        dev,
        kernel,
        points_bohr,
        bindings,
        seed_cost_per_point,
        [meta[0], meta[1], meta[2], 0],
        [meta[3], 0],
        ReadbackDst::ReplaceF32(out),
        accumulate,
        ctrl,
        ProgressScale::Linear {
            offset: progress.0,
            total: progress.1,
        },
        timings,
    )
}

/// Execute a point-based compute kernel mapping chunk completion monotonically into `progress_range` (permille)
/// and accumulating `vec2<f32>` double-float readbacks directly into `out_f64` on the host.
/// `counts_meta` maps `[counts[1], counts[2], counts[3], flags[1]]` and `flags_tier` maps `[flags[0], flags[2]]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_point_chunks_add_df32_f64(
    dev: &ComputeDevice,
    kernel: &Kernel,
    points_bohr: &[[f64; 3]],
    bindings: &[wgpu::BindGroupEntry<'_>],
    seed_cost_per_point: f64,
    counts_meta: [u32; 4],
    flags_tier: [u32; 2],
    out_f64: &mut [f64],
    ctrl: Option<&EvalControl>,
    progress_range: (u32, u32),
    timings: &mut ComputeTimings,
) -> Result<Option<ReadbackStats>, String> {
    let scale = ProgressScale::Permille {
        start: progress_range.0,
        end: progress_range.1,
        total: points_bohr.len() as u32,
    };
    run_point_chunks_scaled(
        dev,
        kernel,
        points_bohr,
        bindings,
        seed_cost_per_point,
        counts_meta,
        flags_tier,
        ReadbackDst::AddDf32ToF64(out_f64),
        false,
        ctrl,
        scale,
        timings,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_point_chunks_scaled(
    dev: &ComputeDevice,
    kernel: &Kernel,
    points_bohr: &[[f64; 3]],
    bindings: &[wgpu::BindGroupEntry<'_>],
    seed_cost_per_point: f64,
    counts_meta: [u32; 4],
    flags_tier: [u32; 2],
    mut out: ReadbackDst<'_>,
    accumulate: bool,
    ctrl: Option<&EvalControl>,
    progress: ProgressScale,
    timings: &mut ComputeTimings,
) -> Result<Option<ReadbackStats>, String> {
    let n = points_bohr.len();
    if n == 0 {
        return Ok(Some(ReadbackStats::default()));
    }
    if out.len() != n {
        return Err(format!(
            "Point output length {} does not match points length {n}",
            out.len()
        ));
    }

    let budget = dev.storage_budget();
    fits_storage(16, budget)?;
    let elem_bytes = out.elem_bytes();
    let eff_accumulate = accumulate && matches!(out, ReadbackDst::ReplaceF32(_));
    let max_pts_budget = (budget / 16) as usize;
    let max_chunk_pts = MAX_POINT_CHUNK_COUNT.min(max_pts_budget).min(n).max(1);
    let slot_pts_bytes = ((max_chunk_pts * 16) as u64).max(16);
    let slot_out_bytes = ((max_chunk_pts * elem_bytes) as u64).max(16);
    let points_binding = kernel.points_binding.unwrap_or(1);

    let val_scope = dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let oom_scope = dev.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

    let make_slot = || PointSlot {
        uniform_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView Point Compute Uniform"),
            size: std::mem::size_of::<EspUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        points_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView Point Compute Points"),
            size: slot_pts_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        out_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView Point Compute Out"),
            size: slot_out_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        staging_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView Point Compute Staging"),
            size: slot_out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }),
    };
    let slots = [make_slot(), make_slot()];

    let run_res = (|| -> Result<Option<ReadbackStats>, String> {
        let mut planner = ChunkPlanner::new(n, 64, seed_cost_per_point, max_chunk_pts);
        let mut scratch_pts: Vec<[f32; 4]> = Vec::with_capacity(max_chunk_pts);
        let mut stats = ReadbackStats::default();
        let mut prev: Option<InFlight> = None;
        let mut slot_idx = 0usize;

        while let Some(range) = planner.next_chunk() {
            if ctrl.is_some_and(EvalControl::is_cancelled) {
                return Ok(None);
            }
            let count = range.len();
            let byte_len = (count * elem_bytes) as u64;
            let slot = &slots[slot_idx];

            let upload_start = Instant::now();
            scratch_pts.clear();
            for p in &points_bohr[range.clone()] {
                scratch_pts.push([p[0] as f32, p[1] as f32, p[2] as f32, 0.0]);
            }
            dev.queue
                .write_buffer(&slot.points_buf, 0, slice_as_bytes(&scratch_pts));
            let u = EspUniform {
                counts: [count as u32, counts_meta[0], counts_meta[1], counts_meta[2]],
                flags: [
                    (flags_tier[0] & !2u32) | (u32::from(eff_accumulate) << 1),
                    counts_meta[3],
                    flags_tier[1],
                    0,
                ],
                origin_slab: [0.0; 4],
                ax0: [0.0; 4],
                ax1: [0.0; 4],
                ax2: [0.0; 4],
                dims: [0; 4],
            };
            dev.queue.write_buffer(&slot.uniform_buf, 0, as_bytes(&u));
            if eff_accumulate
                && let Some(prev_out) = out.as_f32_slice(range.clone())
            {
                dev.queue
                    .write_buffer(&slot.out_buf, 0, slice_as_bytes(prev_out));
            }
            timings.upload += upload_start.elapsed();

            let mut entries = Vec::with_capacity(3 + bindings.len());
            entries.push(wgpu::BindGroupEntry {
                binding: 0,
                resource: slot.uniform_buf.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: points_binding,
                resource: slot.points_buf.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: kernel.out_binding,
                resource: slot.out_buf.as_entire_binding(),
            });
            entries.extend_from_slice(bindings);

            let bind_group = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("CMDView Point Compute BG"),
                layout: &kernel.bgl,
                entries: &entries,
            });

            let mut enc = dev
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("CMDView Point Compute Encoder"),
                });
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("CMDView Point Compute Pass"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&kernel.pipeline);
                cp.set_bind_group(0, &bind_group, &[]);
                cp.dispatch_workgroups((count as u32).div_ceil(kernel.wg_size[0].max(1)), 1, 1);
            }
            enc.copy_buffer_to_buffer(&slot.out_buf, 0, &slot.staging_buf, 0, byte_len);
            let submit_at = Instant::now();
            let submission = dev.queue.submit(std::iter::once(enc.finish()));

            let (tx, rx) = mpsc::channel();
            slot.staging_buf
                .slice(..byte_len)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });

            if let Some(in_flight) = prev.take() {
                let mut dctx = DrainCtx {
                    dev,
                    out: &mut out,
                    stats: &mut stats,
                    planner: &mut planner,
                    ctrl,
                    progress,
                    timings,
                };
                drain_in_flight(&mut dctx, &slots[in_flight.slot].staging_buf, in_flight)?;
            }

            prev = Some(InFlight {
                slot: slot_idx,
                range: range.clone(),
                elem_range: range,
                submission,
                submit_at,
                rx,
            });
            slot_idx ^= 1;
        }

        if let Some(in_flight) = prev.take() {
            let mut dctx = DrainCtx {
                dev,
                out: &mut out,
                stats: &mut stats,
                planner: &mut planner,
                ctrl,
                progress,
                timings,
            };
            drain_in_flight(&mut dctx, &slots[in_flight.slot].staging_buf, in_flight)?;
        }

        Ok(Some(stats))
    })();

    let oom_err = block_on(oom_scope.pop());
    let val_err = block_on(val_scope.pop());
    if let Some(err) = val_err.or(oom_err) {
        let msg = format!("Point GPU compute error: {err}");
        dev.mark_failed(msg.clone());
        return Err(msg);
    }
    run_res
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn chunk_planner_grows_bounded_aligns_and_covers_total() {
        let mut p = ChunkPlanner::new(200, 4, 1e7, 64);
        let first = p.next_chunk().unwrap();
        assert_eq!(first.start, 0);
        assert_eq!(first.len() % 4, 0);
        p.record(first.len(), Duration::from_millis(1));
        let second = p.next_chunk().unwrap();
        assert!(second.len() <= 2 * first.len() && second.len() <= 64 && second.len() % 4 == 0);
        let mut covered = first.len() + second.len();
        while let Some(r) = p.next_chunk() {
            assert!(r.end == 200 || r.len() % 4 == 0);
            p.record(r.len(), Duration::from_millis(30));
            covered += r.len();
        }
        assert_eq!(covered, 200);
    }

    #[test]
    fn chunk_planner_shrinks_to_granularity_and_handles_remainder() {
        let mut p = ChunkPlanner::new(18, 4, 1.0, 8);
        let r0 = p.next_chunk().unwrap();
        assert_eq!(r0, 0..8);
        p.record(r0.len(), Duration::from_millis(500));
        let r1 = p.next_chunk().unwrap();
        assert_eq!(r1, 8..12);
        p.record(r1.len(), Duration::from_millis(500));
        let r2 = p.next_chunk().unwrap();
        assert_eq!(r2, 12..16);
        let r3 = p.next_chunk().unwrap();
        assert_eq!(r3, 16..18);
        assert!(p.next_chunk().is_none());
    }

    #[test]
    fn copy_f32_le_with_stats_tracks_min_max_and_non_finite() {
        let bytes: Vec<u8> = [1.0f32, -2.0, f32::NAN, 3.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut dst = [0.0f32; 4];
        let st = copy_f32_le_with_stats(&bytes, &mut dst);
        assert_eq!((st.min, st.max, st.non_finite), (-2.0, 3.5, 1));
        assert_eq!(dst[0], 1.0);
        assert_eq!(dst[1], -2.0);
        assert!(dst[2].is_nan());
        assert_eq!(dst[3], 3.5);
    }

    #[test]
    fn readback_stats_merge_combines_ranges_and_non_finite() {
        let mut a = ReadbackStats::default();
        a.merge(ReadbackStats {
            min: -1.0,
            max: 2.0,
            non_finite: 1,
        });
        a.merge(ReadbackStats {
            min: -3.5,
            max: 1.5,
            non_finite: 2,
        });
        assert_eq!((a.min, a.max, a.non_finite), (-3.5, 2.0, 3));
    }

    #[test]
    fn finalize_f64_to_f32_tracks_stats_and_non_finite() {
        let accum = vec![1e-6_f64, f64::NAN, -2.5_f64];
        let (out, fin) = finalize_f64_to_f32(&accum);
        assert_eq!(out[0], 1e-6_f32);
        assert!(out[1].is_nan());
        assert_eq!(out[2], -2.5_f32);
        assert_eq!((fin.min, fin.max, fin.non_finite), (-2.5_f32, 1e-6_f32, 1));
    }

    #[test]
    fn fits_storage_rejects_oversized_buffers() {
        assert!(fits_storage(1024, 1024).is_ok());
        assert!(fits_storage(1025, 1024).is_err());
    }

    #[test]
    fn uniform_sizes_match_wgsl_layouts() {
        assert_eq!(std::mem::size_of::<GridUniform>(), 96);
        assert_eq!(std::mem::size_of::<EspUniform>(), 112);
    }

    #[test]
    fn copy_df32_le_add_f64_preserves_sub_ulp_cancellation_and_flags_non_finite() {
        let encode = |pairs: &[(f32, f32)]| -> Vec<u8> {
            pairs
                .iter()
                .flat_map(|&(hi, lo)| hi.to_le_bytes().into_iter().chain(lo.to_le_bytes()))
                .collect()
        };
        let mut accum = vec![0.0_f64; 4];
        let b0 = encode(&[
            (1500.0_f32, 1.25e-5_f32),
            (2.0_f32, 0.25_f32),
            (3.0_f32, 0.5_f32),
            (4.0_f32, 0.0_f32),
        ]);
        let b1 = encode(&[
            (-1500.0_f32, 2.50e-5_f32),
            (f32::NAN, 0.0_f32),
            (1.0_f32, f32::NAN),
            (1.0_f32, f32::INFINITY),
        ]);
        let s0 = copy_df32_le_add_f64_with_stats(&b0, &mut accum);
        assert_eq!(s0.non_finite, 0);
        let s1 = copy_df32_le_add_f64_with_stats(&b1, &mut accum);
        assert_eq!(s1.non_finite, 3);
        assert!(
            (accum[0] - 3.75e-5_f64).abs() <= 1e-11,
            "unexpected df32 cancellation result: {:.17e}",
            accum[0]
        );
        assert!(accum[1].is_nan());
        assert!(accum[2].is_nan());
        assert!(accum[3].is_nan());
    }

    #[test]
    fn df32_point_and_grid_dispatch_pack_node_end_and_tier_uniforms() {
        let allow_sw = std::env::var("CMDVIEW_ALLOW_SOFTWARE_GPU").is_ok_and(|v| v == "1");
        let Ok(dev) = ComputeDevice::open_headless(allow_sw) else {
            eprintln!("SKIP df32_point_and_grid_dispatch_pack_node_end_and_tier_uniforms: no GPU");
            return;
        };
        let src = r#"
struct EspUniform {
    counts: vec4<u32>,
    flags: vec4<u32>,
    origin_slab: vec4<f32>,
    ax0: vec4<f32>,
    ax1: vec4<f32>,
    ax2: vec4<f32>,
    dims: vec4<u32>,
};
@group(0) @binding(0) var<uniform> u_esp: EspUniform;
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_df: array<vec2<f32>>;

@compute @workgroup_size(64, 1, 1)
fn cs_pts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_esp.counts.x) { return; }
    let packed = f32(u_esp.flags.y * 10u + u_esp.flags.z) + f32(u_esp.counts.y + u_esp.counts.z + u_esp.counts.w);
    out_df[i] = vec2<f32>(1500.0 + packed, 1.25e-5 + points[i].x * 1e-6);
}

@compute @workgroup_size(1, 1, 1)
fn cs_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_esp.dims.x || gid.y >= u_esp.dims.y || gid.z >= u_esp.dims.z) { return; }
    let idx = (gid.x * u_esp.dims.y + gid.y) * u_esp.dims.z + gid.z;
    let packed = f32(u_esp.flags.y * 10u + u_esp.flags.z + (u_esp.flags.x & 1u));
    out_df[idx] = vec2<f32>(-1500.0 + packed, 2.50e-5 + f32(gid.x) * 1e-6);
}
"#;
        let module = crate::gpu::with_shader_compile_lock(|| {
            dev.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("df32 test shader"),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                })
        });
        let make_kernel = |entry: &str, with_points: bool, out_binding: u32, wg_size: [u32; 3]| {
            let mut entries = vec![wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }];
            if with_points {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
            }
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: out_binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
            let bgl = dev
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("df32 test bgl"),
                    entries: &entries,
                });
            let layout = dev
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("df32 test layout"),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });
            let pipeline = crate::gpu::with_shader_compile_lock(|| {
                dev.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("df32 test pipeline"),
                        layout: Some(&layout),
                        module: &module,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        cache: None,
                    })
            });
            Kernel {
                bgl,
                pipeline,
                wg_size,
                uniform_kind: UniformKind::Esp,
                out_binding,
                points_binding: with_points.then_some(1),
            }
        };

        let pts_kernel = make_kernel("cs_pts", true, 2, [64, 1, 1]);
        let pts: Vec<[f64; 3]> = (0..70).map(|i| [i as f64, 0.0, 0.0]).collect();
        let mut pts_acc = vec![-1500.0_f64; pts.len()];
        let mut timings = ComputeTimings::default();
        // counts_meta = [n_nuc=1, pair_begin=2, pair_end=3, node_end=7], flags_tier = [flags=1, tier=2]
        let st_pts = run_point_chunks_add_df32_f64(
            &dev,
            &pts_kernel,
            &pts,
            &[],
            1.0,
            [1, 2, 3, 7],
            [1, 2],
            &mut pts_acc,
            None,
            (0, 500),
            &mut timings,
        )
        .expect("point df32 ok")
        .expect("not cancelled");
        assert_eq!(st_pts.non_finite, 0);
        // 7*10 + 2 + (1+2+3) = 78.0
        for (i, &v) in pts_acc.iter().enumerate() {
            let exp = 78.0 + 1.25e-5 + (i as f64) * 1e-6;
            assert!(
                (v - exp).abs() <= 1e-9,
                "pts[{i}] got={v:.12e} exp={exp:.12e}"
            );
        }

        let grid_kernel = make_kernel("cs_grid", false, 2, [1, 1, 1]);
        let spec = GridSpec {
            origin: [0.0; 3],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dims: [4, 2, 2],
        };
        let mut grid_acc = vec![1500.0_f64; 16];
        // meta[3]=5 -> flags[1], meta_flags=(3<<16)|1 -> flags[2]=3, flags[0]&1=1
        let mut job = GridJob {
            dev: &dev,
            kernel: &grid_kernel,
            spec,
            bindings: &[],
            seed_cost_per_voxel: 1.0,
            meta: [0, 0, 0, 5],
            meta_flags: (3u32 << 16) | 1u32,
            max_slab_nx: None,
            accumulate: true, // must be forced off for AddDf32ToF64
            per_chunk: None,
        };
        let st_grid = run_grid_chunks_add_df32_f64(&mut job, &mut grid_acc, None, (500, 1000), &mut timings)
            .expect("grid df32 ok")
            .expect("not cancelled");
        assert_eq!(st_grid.non_finite, 0);
        // 5*10 + 3 + 1 = 54.0
        for ix in 0..4 {
            for iy in 0..2 {
                for iz in 0..2 {
                    let idx = (ix * 2 + iy) * 2 + iz;
                    let exp = 54.0 + 2.50e-5 + (ix as f64) * 1e-6;
                    assert!(
                        (grid_acc[idx] - exp).abs() <= 1e-9,
                        "grid[{idx}] got={:.12e} exp={exp:.12e}",
                        grid_acc[idx]
                    );
                }
            }
        }
    }
}
