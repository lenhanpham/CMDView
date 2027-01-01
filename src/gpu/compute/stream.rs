//! Double-buffered streaming compute executor, adaptive chunk planner, and readback statistics.

use crate::chem::orbital_eval::{EvalControl, GridSpec};
use crate::gpu::block_on::block_on;
use crate::gpu::bytes::{as_bytes, slice_as_bytes, PodBytes};
use crate::gpu::compute::device::ComputeDevice;
use crate::gpu::compute::kernels::{Kernel, UniformKind};
use crate::gpu::compute::{create_storage_init, GridUniform};
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::mpsc;
use std::time::{Duration, Instant};

const TARGET_CHUNK_MS: f64 = 30.0;
pub(crate) const ESP_FLAG_ACC_LOAD: u32 = 8;
pub(crate) const ESP_FLAG_ACC_STORE: u32 = 16;
const SEED_COST_PER_SEC: f64 = 1e9;
pub(crate) const MIN_CHUNK_ITEMS: usize = 8192;
pub(crate) const MAX_SAFE_CHUNK_MS: f64 = 250.0;
pub(crate) const PLANNER_GROWTH_CAP: usize = 4;
pub(crate) const MAX_GRID_CHUNK_BYTES: u64 = 16 << 20;
const MAX_POINT_CHUNK_COUNT: usize = 262_144;

/// Compute non-queued GPU execution duration for an in-flight chunk by excluding time spent
/// waiting behind the previous chunk's completion.
pub(crate) fn exec_duration(
    submit_at: Instant,
    prev_done_at: Option<Instant>,
    done_at: Instant,
) -> Duration {
    let start = match prev_done_at {
        Some(prev) => submit_at.max(prev),
        None => submit_at,
    };
    done_at.saturating_duration_since(start)
}

#[inline]
pub(crate) fn grid_esp_floor_units(slab_vox: usize) -> usize {
    let raw = MIN_CHUNK_ITEMS.div_ceil(slab_vox.max(1));
    raw.div_ceil(4).max(1) * 4
}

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

/// Adaptive chunk size controller aiming for `TARGET_CHUNK_MS` per GPU submission while
/// enforcing a minimum utilization floor (`floor_units`) unless `MAX_SAFE_CHUNK_MS` is exceeded.
pub(crate) struct ChunkPlanner {
    total_units: usize,
    granularity: usize,
    max_aligned: usize,
    floor_aligned: usize,
    cursor: usize,
    chunk_size: usize,
}

impl ChunkPlanner {
    /// Create a planner over `total_units`, emitting multiples of `unit_granularity` (except the last)
    /// bounded by `max_units_per_chunk`, seeded from `seed_cost_per_unit` at `1e9` cost units/s,
    /// with steady-state utilization floor `floor_units`.
    pub(crate) fn new(
        total_units: usize,
        unit_granularity: usize,
        seed_cost_per_unit: f64,
        max_units_per_chunk: usize,
        floor_units: usize,
    ) -> Self {
        let max_cap = max_units_per_chunk.max(1);
        let eff_gran = unit_granularity.max(1).min(max_cap);
        let max_aligned = (max_cap / eff_gran) * eff_gran;
        let raw_floor = floor_units.max(eff_gran).min(max_aligned);
        let floor_aligned = ((raw_floor / eff_gran) * eff_gran).clamp(eff_gran, max_aligned);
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
            floor_aligned,
            cursor: 0,
            chunk_size,
        }
    }

    /// Create a planner seeded directly from a measured pre-flight cost `ns_per_unit`,
    /// clamping the initial chunk to `[floor_units, MAX_SAFE_CHUNK_MS / 2]` (with watchdog cap
    /// taking precedence over `floor_units` on slow devices).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn with_throughput(
        total_units: usize,
        unit_granularity: usize,
        ns_per_unit: f64,
        max_units_per_chunk: usize,
        floor_units: usize,
    ) -> Self {
        let max_cap = max_units_per_chunk.max(1);
        let eff_gran = unit_granularity.max(1).min(max_cap);
        let max_aligned = (max_cap / eff_gran) * eff_gran;
        let raw_floor = floor_units.max(eff_gran).min(max_aligned);
        let base_floor = ((raw_floor / eff_gran) * eff_gran).clamp(eff_gran, max_aligned);
        let (chunk_size, floor_aligned) = if ns_per_unit.is_finite() && ns_per_unit > 0.0 {
            let target_units = (TARGET_CHUNK_MS * 1e6) / ns_per_unit;
            let safe_cap_f = ((MAX_SAFE_CHUNK_MS * 0.5) * 1e6) / ns_per_unit;
            let safe_cap_u = if safe_cap_f.is_finite() {
                safe_cap_f.clamp(eff_gran as f64, max_aligned as f64) as usize
            } else {
                max_aligned
            };
            let safe_cap_aligned =
                ((safe_cap_u / eff_gran) * eff_gran).clamp(eff_gran, max_aligned);
            let eff_floor = if safe_cap_f < base_floor as f64 {
                eff_gran
            } else {
                base_floor
            };
            let desired = target_units
                .max(eff_floor as f64)
                .min(safe_cap_aligned as f64)
                .clamp(eff_gran as f64, max_aligned as f64) as usize;
            let aligned = ((desired / eff_gran) * eff_gran).clamp(eff_gran, max_aligned);
            (aligned, eff_floor)
        } else {
            (max_aligned, base_floor)
        };
        Self {
            total_units,
            granularity: eff_gran,
            max_aligned,
            floor_aligned,
            cursor: 0,
            chunk_size,
        }
    }

    /// Return the next half-open chunk range, or `None` when all units have been issued.
    pub(crate) fn total_units(&self) -> usize {
        self.total_units
    }

    /// Current adaptive target chunk size in planner units (`granularity`-aligned).
    pub(crate) fn current_chunk_units(&self) -> usize {
        self.chunk_size
    }

    pub(crate) fn next_chunk(&mut self) -> Option<Range<usize>> {
        if self.cursor >= self.total_units {
            return None;
        }
        let len = self.chunk_size.min(self.total_units - self.cursor).max(1);
        let start = self.cursor;
        self.cursor += len;
        Some(start..self.cursor)
    }

    /// Feed measured non-queued execution time `exec` for a chunk of `units` to adapt subsequent chunk sizes.
    pub(crate) fn record(&mut self, units: usize, exec: Duration) {
        if units == 0 {
            return;
        }
        let exec_ms = exec.as_secs_f64() * 1e3;
        if exec_ms > MAX_SAFE_CHUNK_MS {
            self.floor_aligned = self.granularity;
            let safe_raw = (units as f64) * ((MAX_SAFE_CHUNK_MS * 0.5) / exec_ms);
            let clamped = safe_raw.clamp(self.granularity as f64, self.max_aligned as f64) as usize;
            let aligned = (clamped / self.granularity) * self.granularity;
            self.chunk_size = aligned.clamp(self.granularity, self.max_aligned);
            return;
        }
        let projected = if exec_ms <= 1e-6 {
            self.chunk_size.saturating_mul(PLANNER_GROWTH_CAP) as f64
        } else {
            (units as f64) * (TARGET_CHUNK_MS / exec_ms)
        };
        let lower = self.floor_aligned.max(self.granularity);
        let growth_cap = self
            .chunk_size
            .saturating_mul(PLANNER_GROWTH_CAP)
            .max(lower)
            .min(self.max_aligned);
        let clamped = projected.clamp(lower as f64, growth_cap as f64) as usize;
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

/// Decode little-endian double-float `(hi, lo)` `f32` pairs directly into `dst: &mut Vec<f32>`
/// via `((hi as f64) + (lo as f64)) as f32` while tracking finite min/max and non-finite count.
fn copy_df32_le_to_f32_with_stats(src: &[u8], count: usize, dst: &mut Vec<f32>) -> ReadbackStats {
    debug_assert_eq!(src.len(), count * 8);
    dst.clear();
    dst.reserve(count);
    let mut stats = ReadbackStats::default();
    for &[h0, h1, h2, h3, l0, l1, l2, l3] in src.as_chunks::<8>().0.iter().take(count) {
        let hi = f32::from_le_bytes([h0, h1, h2, h3]);
        let lo = f32::from_le_bytes([l0, l1, l2, l3]);
        if !hi.is_finite() || !lo.is_finite() {
            dst.push(f32::NAN);
            stats.non_finite += 1;
            continue;
        }
        let v = ((hi as f64) + (lo as f64)) as f32;
        dst.push(v);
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

/// Per-stage GPU compute timing breakdown, printed when `CMDVIEW_COMPUTE_TRACE=1` (or `2`).
#[derive(Default, Clone, Debug)]
pub(crate) struct ComputeTimings {
    pub(crate) device_init: Duration,
    pub(crate) kernel_compile: Duration,
    pub(crate) upload: Duration,
    pub(crate) dispatch_and_readback: Duration,
    pub(crate) gpu_timestamp_exec: Duration,
    pub(crate) cpu_validation: Duration,
    pub(crate) preflight: Duration,
    pub(crate) total: Duration,
    pub(crate) chunk_count: usize,
    pub(crate) min_chunk_units: usize,
    pub(crate) max_chunk_units: usize,
    #[cfg(test)]
    pub(crate) chunk0_units: usize,
    #[cfg(test)]
    pub(crate) chunk0_elapsed: Duration,
}

fn record_chunk_timing_bounds(
    timings: &mut ComputeTimings,
    chunk_units: usize,
    is_tail_remainder: bool,
) {
    if timings.chunk_count == 0 || (!is_tail_remainder && chunk_units < timings.min_chunk_units) {
        timings.min_chunk_units = chunk_units;
    }
    if chunk_units > timings.max_chunk_units {
        timings.max_chunk_units = chunk_units;
    }
    timings.chunk_count += 1;
}

fn format_chunk_trace_line(
    label: &str,
    units: usize,
    exec: Duration,
    queued: Duration,
) -> String {
    format!(
        "[compute trace] chunk label={label} units={units} exec_ms={:.2} queued_ms={:.2}",
        exec.as_secs_f64() * 1e3,
        queued.as_secs_f64() * 1e3,
    )
}

impl ComputeTimings {
    pub(crate) fn trace(&self, dev: &ComputeDevice, label: &str) {
        if std::env::var("CMDVIEW_COMPUTE_TRACE")
            .ok()
            .is_some_and(|v| v == "1" || v == "2")
        {
            eprintln!(
                "[compute trace] {label} (backend={}): init={:.2}ms compile={:.2}ms upload={:.2}ms preflight={:.2}ms dispatch+read={:.2}ms validate={:.2}ms chunks={} min_chunk={} max_chunk={} total={:.2}ms",
                dev.backend_label(),
                self.device_init.as_secs_f64() * 1e3,
                self.kernel_compile.as_secs_f64() * 1e3,
                self.upload.as_secs_f64() * 1e3,
                self.preflight.as_secs_f64() * 1e3,
                self.dispatch_and_readback.as_secs_f64() * 1e3,
                self.cpu_validation.as_secs_f64() * 1e3,
                self.chunk_count,
                self.min_chunk_units,
                self.max_chunk_units,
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

/// Descriptor for one ESP pass inside a chunk-major multi-pass submission.
pub(crate) struct EspPassSpec<'a> {
    pub(crate) kernel: &'a Kernel,
    pub(crate) bindings: &'a [wgpu::BindGroupEntry<'a>],
    pub(crate) counts_meta: [u32; 4],
    pub(crate) flags_tier: [u32; 2],
    pub(crate) seed_cost_per_item: f64,
}

struct GridSlot {
    uniform_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    dummy_acc_buf: Option<wgpu::Buffer>,
}

struct PointSlot {
    uniform_buf: wgpu::Buffer,
    points_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    dummy_acc_buf: Option<wgpu::Buffer>,
}

struct TimestampSlot {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
}

impl TimestampSlot {
    fn new(dev: &ComputeDevice) -> Option<Self> {
        if !dev.caps.timestamp {
            return None;
        }
        let query_set = dev.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("CMDView ESP Timestamp QuerySet"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let resolve_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Timestamp Resolve"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Timestamp Staging"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Some(Self {
            query_set,
            resolve_buf,
            staging_buf,
        })
    }

    fn pass_writes(
        &self,
        p_idx: usize,
        n_passes: usize,
    ) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let begin = (p_idx == 0).then_some(0);
        let end = (p_idx + 1 == n_passes).then_some(1);
        (begin.is_some() || end.is_some()).then_some(wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: begin,
            end_of_pass_write_index: end,
        })
    }

    fn resolve(&self, enc: &mut wgpu::CommandEncoder) {
        enc.resolve_query_set(&self.query_set, 0..2, &self.resolve_buf, 0);
        enc.copy_buffer_to_buffer(&self.resolve_buf, 0, &self.staging_buf, 0, 16);
    }

    fn map_read(&self) -> mpsc::Receiver<Result<(), wgpu::BufferAsyncError>> {
        let (tx, rx) = mpsc::channel();
        self.staging_buf
            .slice(..16)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        rx
    }

    fn read_duration(
        &self,
        dev: &ComputeDevice,
        rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    ) -> Option<Duration> {
        rx.recv().ok()?.ok()?;
        let slice = self.staging_buf.slice(..16);
        let Ok(mapped) = slice.get_mapped_range() else {
            self.staging_buf.unmap();
            return None;
        };
        let mut b0 = [0u8; 8];
        let mut b1 = [0u8; 8];
        b0.copy_from_slice(&mapped[0..8]);
        b1.copy_from_slice(&mapped[8..16]);
        drop(mapped);
        self.staging_buf.unmap();
        let t0 = u64::from_le_bytes(b0);
        let t1 = u64::from_le_bytes(b1);
        let period_ns = dev.queue.get_timestamp_period() as f64;
        if t1 >= t0 && period_ns.is_finite() && period_ns > 0.0 {
            let ns = ((t1 - t0) as f64 * period_ns).max(0.0);
            Some(Duration::from_secs_f64(ns * 1e-9))
        } else {
            None
        }
    }

    fn cancel(&self, rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>) {
        if rx.recv().ok().and_then(Result::ok).is_some() {
            self.staging_buf.unmap();
        }
    }
}

struct ChunkedPointSlot {
    uniform_buf: wgpu::Buffer,
    points_buf: wgpu::Buffer,
    acc_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    ts: Option<TimestampSlot>,
}

struct ChunkedGridSlot {
    uniform_buf: wgpu::Buffer,
    acc_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    ts: Option<TimestampSlot>,
}

fn cancel_in_flight_ts(
    dev: &ComputeDevice,
    staging: &wgpu::Buffer,
    ts: Option<&TimestampSlot>,
    in_flight: InFlight,
) {
    let _ = dev.device.poll(wgpu::PollType::Wait {
        submission_index: in_flight.submission,
        timeout: None,
    });
    if in_flight.rx.recv().ok().and_then(Result::ok).is_some() {
        staging.unmap();
    }
    if let (Some(ts_slot), Some(ts_rx)) = (ts, in_flight.ts_rx) {
        ts_slot.cancel(ts_rx);
    }
}



struct InFlight {
    slot: usize,
    range: Range<usize>,
    elem_range: Range<usize>,
    submission: Option<wgpu::SubmissionIndex>,
    submit_at: Instant,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    ts_rx: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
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
    label: &'static str,
    out: &'b mut ReadbackDst<'c>,
    stats: &'b mut ReadbackStats,
    planner: &'b mut ChunkPlanner,
    prev_done_at: &'b mut Option<Instant>,
    ctrl: Option<&'a EvalControl>,
    progress: ProgressScale,
    timings: &'b mut ComputeTimings,
}

fn drain_in_flight(
    ctx: &mut DrainCtx<'_, '_, '_>,
    staging: &wgpu::Buffer,
    in_flight: InFlight,
) -> Result<(), String> {
    drain_in_flight_ts(ctx, staging, None, in_flight)
}

fn drain_in_flight_ts(
    ctx: &mut DrainCtx<'_, '_, '_>,
    staging: &wgpu::Buffer,
    ts_slot: Option<&TimestampSlot>,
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
    let done_at = Instant::now();
    let elapsed = done_at.saturating_duration_since(in_flight.submit_at);
    let exec = exec_duration(in_flight.submit_at, *ctx.prev_done_at, done_at);
    let queued = elapsed.saturating_sub(exec);
    *ctx.prev_done_at = Some(done_at);

    let slice = staging.slice(..byte_len);
    let mapped = slice.get_mapped_range().map_err(|e| {
        let msg = format!("GPU compute get_mapped_range failed: {e}");
        ctx.dev.mark_failed(msg.clone());
        msg
    })?;
    let chunk_stats = ctx.out.copy_chunk(&mapped, in_flight.elem_range);
    drop(mapped);
    staging.unmap();

    let ts_dur = match (ts_slot, in_flight.ts_rx) {
        (Some(ts), Some(ts_rx)) => ts.read_duration(ctx.dev, ts_rx),
        _ => None,
    };
    check_device_failed(ctx.dev)?;
    ctx.stats.merge(chunk_stats);
    let chunk_units = in_flight.range.len();
    let planner_exec = match ts_dur {
        Some(d) if d > Duration::ZERO => d,
        _ => exec,
    };
    if let Some(d) = ts_dur {
        ctx.timings.gpu_timestamp_exec += d;
    }
    ctx.planner.record(chunk_units, planner_exec);
    ctx.timings.dispatch_and_readback += exec;
    #[cfg(test)]
    if ctx.timings.chunk_count == 0 {
        ctx.timings.chunk0_units = chunk_units;
        ctx.timings.chunk0_elapsed = exec;
    }
    let is_tail_remainder =
        ctx.timings.chunk_count > 0 && in_flight.range.end >= ctx.planner.total_units();
    record_chunk_timing_bounds(ctx.timings, chunk_units, is_tail_remainder);
    if std::env::var("CMDVIEW_COMPUTE_TRACE")
        .ok()
        .is_some_and(|v| v == "2")
    {
        eprintln!(
            "{}",
            format_chunk_trace_line(ctx.label, chunk_units, exec, queued)
        );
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
    let boys_buf = if job.kernel.boys_binding.is_some() {
        Some(dev.boys_table_buffer()?)
    } else {
        None
    };
    let rys_buf = if job.kernel.rys_binding.is_some() {
        Some(dev.rys_table_buffer()?)
    } else {
        None
    };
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
        dummy_acc_buf: job.kernel.acc_binding.map(|_| {
            dev.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("CMDView Grid Dummy Acc"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        }),
    };
    let slots = [make_slot(), make_slot()];

    let run_res = (|| -> Result<Option<ReadbackStats>, String> {
        let grid_floor = match job.kernel.uniform_kind {
            UniformKind::Grid => 4,
            UniformKind::Esp => grid_esp_floor_units(slab_vox),
        };
        let mut planner = ChunkPlanner::new(
            nx,
            4,
            job.seed_cost_per_voxel * slab_vox as f64,
            max_slab_nx,
            grid_floor,
        );
        let mut stats = ReadbackStats::default();
        let mut prev: Option<InFlight> = None;
        let mut prev_done_at: Option<Instant> = None;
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
            let mut entries = Vec::with_capacity(4 + job.bindings.len() + extra.len());
            entries.push(wgpu::BindGroupEntry {
                binding: 0,
                resource: slot.uniform_buf.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: job.kernel.out_binding,
                resource: slot.out_buf.as_entire_binding(),
            });
            if let Some((acc_b, acc_buf)) =
                job.kernel.acc_binding.zip(slot.dummy_acc_buf.as_ref())
            {
                entries.push(wgpu::BindGroupEntry {
                    binding: acc_b,
                    resource: acc_buf.as_entire_binding(),
                });
            }
            if let Some((boys_b, b_buf)) = job.kernel.boys_binding.zip(boys_buf.as_ref()) {
                entries.push(wgpu::BindGroupEntry {
                    binding: boys_b,
                    resource: b_buf.as_entire_binding(),
                });
            }
            if let Some((rys_b, r_buf)) = job.kernel.rys_binding.zip(rys_buf.as_ref()) {
                entries.push(wgpu::BindGroupEntry {
                    binding: rys_b,
                    resource: r_buf.as_entire_binding(),
                });
            }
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
                    label: "grid",
                    out: &mut out_dst,
                    stats: &mut stats,
                    planner: &mut planner,
                    prev_done_at: &mut prev_done_at,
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
                ts_rx: None,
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
                label: "grid",
                out: &mut out_dst,
                stats: &mut stats,
                planner: &mut planner,
                prev_done_at: &mut prev_done_at,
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
    let boys_buf = if kernel.boys_binding.is_some() {
        Some(dev.boys_table_buffer()?)
    } else {
        None
    };
    let rys_buf = if kernel.rys_binding.is_some() {
        Some(dev.rys_table_buffer()?)
    } else {
        None
    };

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
        dummy_acc_buf: kernel.acc_binding.map(|_| {
            dev.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("CMDView Point Dummy Acc"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        }),
    };
    let slots = [make_slot(), make_slot()];

    let run_res = (|| -> Result<Option<ReadbackStats>, String> {
        let pt_floor = match kernel.uniform_kind {
            UniformKind::Grid => 64,
            UniformKind::Esp => MIN_CHUNK_ITEMS,
        };
        let mut planner = ChunkPlanner::new(n, 64, seed_cost_per_point, max_chunk_pts, pt_floor);
        let mut scratch_pts: Vec<[f32; 4]> = Vec::with_capacity(max_chunk_pts);
        let mut stats = ReadbackStats::default();
        let mut prev: Option<InFlight> = None;
        let mut prev_done_at: Option<Instant> = None;
        let mut slot_idx = 0usize;
        #[cfg(test)]
        let mut chunk_idx = 0usize;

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

            let mut entries = Vec::with_capacity(5 + bindings.len());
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
            if let Some((acc_b, acc_buf)) = kernel.acc_binding.zip(slot.dummy_acc_buf.as_ref()) {
                entries.push(wgpu::BindGroupEntry {
                    binding: acc_b,
                    resource: acc_buf.as_entire_binding(),
                });
            }
            if let Some((boys_b, b_buf)) = kernel.boys_binding.zip(boys_buf.as_ref()) {
                entries.push(wgpu::BindGroupEntry {
                    binding: boys_b,
                    resource: b_buf.as_entire_binding(),
                });
            }
            if let Some((rys_b, r_buf)) = kernel.rys_binding.zip(rys_buf.as_ref()) {
                entries.push(wgpu::BindGroupEntry {
                    binding: rys_b,
                    resource: r_buf.as_entire_binding(),
                });
            }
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
                    label: "points",
                    out: &mut out,
                    stats: &mut stats,
                    planner: &mut planner,
                    prev_done_at: &mut prev_done_at,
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
                ts_rx: None,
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
                label: "points",
                out: &mut out,
                stats: &mut stats,
                planner: &mut planner,
                prev_done_at: &mut prev_done_at,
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

/// Execute all cached ESP passes (`Multipole` + active `Tier 0..3` partitions) per point chunk in
/// a single command buffer using a GPU-resident `Fx96` (`vec4<u32>`) accumulator buffer, reading
/// back `vec2<f32>` once per chunk. Leaves `out_f64` unmodified if cancelled mid-run.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_point_passes_chunked(
    dev: &ComputeDevice,
    passes: &[EspPassSpec<'_>],
    points_bohr: &[[f64; 3]],
    out_f64: &mut [f64],
    ns_per_item: Option<f64>,
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
    timings: &mut ComputeTimings,
) -> Result<Option<ReadbackStats>, String> {
    let n = points_bohr.len();
    if n == 0 || passes.is_empty() {
        return Ok(Some(ReadbackStats::default()));
    }
    if out_f64.len() != n {
        return Err(format!(
            "Point output length {} does not match points length {n}",
            out_f64.len()
        ));
    }

    let budget = dev.storage_budget();
    fits_storage(16, budget)?;
    let max_pts_budget = (budget / 16) as usize;
    let max_chunk_pts = MAX_POINT_CHUNK_COUNT.min(max_pts_budget).min(n).max(1);
    let slot_pts_bytes = ((max_chunk_pts * 16) as u64).max(16);
    let slot_acc_bytes = ((max_chunk_pts * 16) as u64).max(16);
    let slot_out_bytes = ((max_chunk_pts * 8) as u64).max(16);

    let n_passes = passes.len();
    let u_size = std::mem::size_of::<EspUniform>() as u64;
    let u_align = (dev.device.limits().min_uniform_buffer_offset_alignment as u64).max(256);
    let u_stride = u_size.div_ceil(u_align) * u_align;
    let u_total_bytes = ((n_passes as u64)
        .checked_mul(u_stride)
        .ok_or("ESP chunked uniform buffer size overflow")?)
    .max(u_size);
    if u_total_bytes > dev.device.limits().max_buffer_size {
        return Err(format!(
            "ESP chunked uniform buffer size {u_total_bytes} exceeds max_buffer_size"
        ));
    }
    let boys_buf = if passes.iter().any(|p| p.kernel.boys_binding.is_some()) {
        Some(dev.boys_table_buffer()?)
    } else {
        None
    };
    let rys_buf = if passes.iter().any(|p| p.kernel.rys_binding.is_some()) {
        Some(dev.rys_table_buffer()?)
    } else {
        None
    };

    let val_scope = dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let oom_scope = dev.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

    let make_slot = || ChunkedPointSlot {
        uniform_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Chunked Point Uniforms"),
            size: u_total_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        points_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Chunked Point Coords"),
            size: slot_pts_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        acc_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Chunked Point Fx96 Acc"),
            size: slot_acc_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        }),
        out_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Chunked Point Out"),
            size: slot_out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }),
        staging_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Chunked Point Staging"),
            size: slot_out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }),
        ts: TimestampSlot::new(dev),
    };
    let slots = [make_slot(), make_slot()];

    let mut local_out = vec![0.0_f64; n];
    let scale = ProgressScale::Permille {
        start: progress.0,
        end: progress.1,
        total: n as u32,
    };

    let run_res = (|| -> Result<Option<ReadbackStats>, String> {
        let mut out_dst = ReadbackDst::AddDf32ToF64(&mut local_out);
        let total_seed_cost: f64 = passes.iter().map(|p| p.seed_cost_per_item.max(0.0)).sum();
        let mut planner = match ns_per_item {
            Some(ns) if ns.is_finite() && ns > 0.0 => {
                ChunkPlanner::with_throughput(n, 64, ns, max_chunk_pts, MIN_CHUNK_ITEMS)
            }
            _ => ChunkPlanner::new(n, 64, total_seed_cost, max_chunk_pts, MIN_CHUNK_ITEMS),
        };
        let mut scratch_pts: Vec<[f32; 4]> = Vec::with_capacity(max_chunk_pts);
        let mut u_bytes = vec![0u8; u_total_bytes as usize];
        let mut stats = ReadbackStats::default();
        let mut prev: Option<InFlight> = None;
        let mut prev_done_at: Option<Instant> = None;
        let mut slot_idx = 0usize;
        #[cfg(test)]
        let mut chunk_idx = 0usize;

        while let Some(range) = planner.next_chunk() {
            if ctrl.is_some_and(EvalControl::is_cancelled) {
                if let Some(in_flight) = prev.take() {
                    cancel_in_flight_ts(
                        dev,
                        &slots[in_flight.slot].staging_buf,
                        slots[in_flight.slot].ts.as_ref(),
                        in_flight,
                    );
                }
                return Ok(None);
            }
            let count = range.len();
            let byte_len = (count * 8) as u64;
            let slot = &slots[slot_idx];

            let upload_start = Instant::now();
            scratch_pts.clear();
            for p in &points_bohr[range.clone()] {
                scratch_pts.push([p[0] as f32, p[1] as f32, p[2] as f32, 0.0]);
            }
            dev.queue
                .write_buffer(&slot.points_buf, 0, slice_as_bytes(&scratch_pts));

            for (p_idx, pass) in passes.iter().enumerate() {
                let mut flag0 =
                    pass.flags_tier[0] & !(2u32 | ESP_FLAG_ACC_LOAD | ESP_FLAG_ACC_STORE);
                if p_idx > 0 {
                    flag0 |= ESP_FLAG_ACC_LOAD;
                }
                if p_idx + 1 < n_passes {
                    flag0 |= ESP_FLAG_ACC_STORE;
                }
                let u = EspUniform {
                    counts: [
                        count as u32,
                        pass.counts_meta[0],
                        pass.counts_meta[1],
                        pass.counts_meta[2],
                    ],
                    flags: [flag0, pass.counts_meta[3], pass.flags_tier[1], 0],
                    origin_slab: [0.0; 4],
                    ax0: [0.0; 4],
                    ax1: [0.0; 4],
                    ax2: [0.0; 4],
                    dims: [0; 4],
                };
                let off = p_idx * (u_stride as usize);
                u_bytes[off..off + (u_size as usize)].copy_from_slice(as_bytes(&u));
            }
            dev.queue.write_buffer(&slot.uniform_buf, 0, &u_bytes);
            timings.upload += upload_start.elapsed();

            let mut enc = dev
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("CMDView ESP Chunked Point Encoder"),
                });
            for (p_idx, pass) in passes.iter().enumerate() {
                let u_off = (p_idx as u64) * u_stride;
                let points_binding = pass.kernel.points_binding.unwrap_or(1);
                let acc_binding = pass.kernel.acc_binding.unwrap_or(8);
                let mut entries = Vec::with_capacity(5 + pass.bindings.len());
                entries.push(wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &slot.uniform_buf,
                        offset: u_off,
                        size: NonZeroU64::new(u_size),
                    }),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: points_binding,
                    resource: slot.points_buf.as_entire_binding(),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: pass.kernel.out_binding,
                    resource: slot.out_buf.as_entire_binding(),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: acc_binding,
                    resource: slot.acc_buf.as_entire_binding(),
                });
                if let Some((boys_b, b_buf)) = pass.kernel.boys_binding.zip(boys_buf.as_ref()) {
                    entries.push(wgpu::BindGroupEntry {
                        binding: boys_b,
                        resource: b_buf.as_entire_binding(),
                    });
                }
                if let Some((rys_b, r_buf)) = pass.kernel.rys_binding.zip(rys_buf.as_ref()) {
                    entries.push(wgpu::BindGroupEntry {
                        binding: rys_b,
                        resource: r_buf.as_entire_binding(),
                    });
                }
                entries.extend_from_slice(pass.bindings);

                let bind_group = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("CMDView ESP Chunked Point BG"),
                    layout: &pass.kernel.bgl,
                    entries: &entries,
                });
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("CMDView ESP Chunked Point Pass"),
                    timestamp_writes: slot
                        .ts
                        .as_ref()
                        .and_then(|ts| ts.pass_writes(p_idx, n_passes)),
                });
                cp.set_pipeline(&pass.kernel.pipeline);
                cp.set_bind_group(0, &bind_group, &[]);
                cp.dispatch_workgroups(
                    (count as u32).div_ceil(pass.kernel.wg_size[0].max(1)),
                    1,
                    1,
                );
            }
            enc.copy_buffer_to_buffer(&slot.out_buf, 0, &slot.staging_buf, 0, byte_len);
            if let Some(ts) = &slot.ts {
                ts.resolve(&mut enc);
            }
            let submit_at = Instant::now();
            let submission = dev.queue.submit(std::iter::once(enc.finish()));

            let (tx, rx) = mpsc::channel();
            slot.staging_buf
                .slice(..byte_len)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            let ts_rx = slot.ts.as_ref().map(TimestampSlot::map_read);

            if let Some(in_flight) = prev.take() {
                let mut dctx = DrainCtx {
                    dev,
                    label: "esp_points",
                    out: &mut out_dst,
                    stats: &mut stats,
                    planner: &mut planner,
                    prev_done_at: &mut prev_done_at,
                    ctrl,
                    progress: scale,
                    timings,
                };
                drain_in_flight_ts(
                    &mut dctx,
                    &slots[in_flight.slot].staging_buf,
                    slots[in_flight.slot].ts.as_ref(),
                    in_flight,
                )?;
            }

            prev = Some(InFlight {
                slot: slot_idx,
                range: range.clone(),
                elem_range: range,
                submission,
                submit_at,
                rx,
                ts_rx,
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

        if ctrl.is_some_and(EvalControl::is_cancelled) {
            if let Some(in_flight) = prev.take() {
                cancel_in_flight_ts(
                    dev,
                    &slots[in_flight.slot].staging_buf,
                    slots[in_flight.slot].ts.as_ref(),
                    in_flight,
                );
            }
            return Ok(None);
        }

        if let Some(in_flight) = prev.take() {
            let mut dctx = DrainCtx {
                dev,
                label: "esp_points",
                out: &mut out_dst,
                stats: &mut stats,
                planner: &mut planner,
                prev_done_at: &mut prev_done_at,
                ctrl,
                progress: scale,
                timings,
            };
            drain_in_flight_ts(
                &mut dctx,
                &slots[in_flight.slot].staging_buf,
                slots[in_flight.slot].ts.as_ref(),
                in_flight,
            )?;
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
    if let Ok(Some(_)) = &run_res {
        for (dst, &v) in out_f64.iter_mut().zip(&local_out) {
            *dst += v;
        }
    }
    run_res
}

/// Execute all cached ESP passes (`Multipole` + active `Tier 0..3` partitions) per grid x-slab
/// chunk in a single command buffer using a GPU-resident `Fx96` (`vec4<u32>`) accumulator buffer,
/// reading back `vec2<f32>` once per chunk. Leaves `out_f64` unmodified if cancelled mid-run.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_grid_passes_chunked(
    dev: &ComputeDevice,
    passes: &[EspPassSpec<'_>],
    spec: GridSpec,
    out_f64: &mut [f64],
    ns_per_item: Option<f64>,
    ctrl: Option<&EvalControl>,
    progress: (u32, u32),
    timings: &mut ComputeTimings,
) -> Result<Option<ReadbackStats>, String> {
    let [nx, ny, nz] = spec.dims;
    if nx == 0 || ny == 0 || nz == 0 || passes.is_empty() {
        return Ok(Some(ReadbackStats::default()));
    }
    let slab_vox = ny.checked_mul(nz).ok_or("Grid slab size overflow")?;
    let total_vox = nx.checked_mul(slab_vox).ok_or("Grid size overflow")?;
    if out_f64.len() != total_vox {
        return Err(format!(
            "Grid output length {} does not match dims product {total_vox}",
            out_f64.len()
        ));
    }

    let budget = dev.storage_budget();
    let min_slab_acc_bytes = (slab_vox as u64)
        .checked_mul(16)
        .ok_or("Grid slab byte size overflow")?;
    fits_storage(min_slab_acc_bytes.max(16), budget)?;
    let max_bind_vox = (budget.min(MAX_GRID_CHUNK_BYTES * 2) / 16) as usize;
    let max_slab_nx = (max_bind_vox / slab_vox).clamp(1, nx);
    let slot_acc_bytes = ((max_slab_nx * slab_vox * 16) as u64).max(16);
    let slot_out_bytes = ((max_slab_nx * slab_vox * 8) as u64).max(16);

    let n_passes = passes.len();
    let u_size = std::mem::size_of::<EspUniform>() as u64;
    let u_align = (dev.device.limits().min_uniform_buffer_offset_alignment as u64).max(256);
    let u_stride = u_size.div_ceil(u_align) * u_align;
    let u_total_bytes = ((n_passes as u64)
        .checked_mul(u_stride)
        .ok_or("ESP chunked grid uniform buffer size overflow")?)
    .max(u_size);
    if u_total_bytes > dev.device.limits().max_buffer_size {
        return Err(format!(
            "ESP chunked grid uniform buffer size {u_total_bytes} exceeds max_buffer_size"
        ));
    }
    let boys_buf = if passes.iter().any(|p| p.kernel.boys_binding.is_some()) {
        Some(dev.boys_table_buffer()?)
    } else {
        None
    };
    let rys_buf = if passes.iter().any(|p| p.kernel.rys_binding.is_some()) {
        Some(dev.rys_table_buffer()?)
    } else {
        None
    };

    let val_scope = dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let oom_scope = dev.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

    let make_slot = || ChunkedGridSlot {
        uniform_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Chunked Grid Uniforms"),
            size: u_total_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        acc_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Chunked Grid Fx96 Acc"),
            size: slot_acc_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        }),
        out_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Chunked Grid Out"),
            size: slot_out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }),
        staging_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Chunked Grid Staging"),
            size: slot_out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }),
        ts: TimestampSlot::new(dev),
    };
    let slots = [make_slot(), make_slot()];

    let mut local_out = vec![0.0_f64; total_vox];
    let scale = ProgressScale::Permille {
        start: progress.0,
        end: progress.1,
        total: nx as u32,
    };

    let run_res = (|| -> Result<Option<ReadbackStats>, String> {
        let mut out_dst = ReadbackDst::AddDf32ToF64(&mut local_out);
        let grid_floor = grid_esp_floor_units(slab_vox);
        let total_seed_per_vox: f64 = passes.iter().map(|p| p.seed_cost_per_item.max(0.0)).sum();
        let mut planner = match ns_per_item {
            Some(ns) if ns.is_finite() && ns > 0.0 => ChunkPlanner::with_throughput(
                nx,
                4,
                ns * (slab_vox as f64),
                max_slab_nx,
                grid_floor,
            ),
            _ => ChunkPlanner::new(
                nx,
                4,
                total_seed_per_vox * (slab_vox as f64),
                max_slab_nx,
                grid_floor,
            ),
        };
        let mut u_bytes = vec![0u8; u_total_bytes as usize];
        let mut stats = ReadbackStats::default();
        let mut prev: Option<InFlight> = None;
        let mut prev_done_at: Option<Instant> = None;
        let mut slot_idx = 0usize;
        #[cfg(test)]
        let mut chunk_idx = 0usize;

        let ax0 = [
            spec.axes[0][0] as f32,
            spec.axes[0][1] as f32,
            spec.axes[0][2] as f32,
            0.0,
        ];
        let ax1 = [
            spec.axes[1][0] as f32,
            spec.axes[1][1] as f32,
            spec.axes[1][2] as f32,
            0.0,
        ];
        let ax2 = [
            spec.axes[2][0] as f32,
            spec.axes[2][1] as f32,
            spec.axes[2][2] as f32,
            0.0,
        ];

        while let Some(range) = planner.next_chunk() {
            if ctrl.is_some_and(EvalControl::is_cancelled) {
                if let Some(in_flight) = prev.take() {
                    cancel_in_flight_ts(
                        dev,
                        &slots[in_flight.slot].staging_buf,
                        slots[in_flight.slot].ts.as_ref(),
                        in_flight,
                    );
                }
                return Ok(None);
            }
            let slab_nx = range.len();
            let elem_range = (range.start * slab_vox)..(range.end * slab_vox);
            let byte_len = (elem_range.len() * 8) as u64;
            let slot = &slots[slot_idx];

            let upload_start = Instant::now();
            let origin_slab = [
                spec.origin[0] as f32,
                spec.origin[1] as f32,
                spec.origin[2] as f32,
                range.start as f32,
            ];
            for (p_idx, pass) in passes.iter().enumerate() {
                let mut flag0 =
                    pass.flags_tier[0] & !(2u32 | ESP_FLAG_ACC_LOAD | ESP_FLAG_ACC_STORE);
                if p_idx > 0 {
                    flag0 |= ESP_FLAG_ACC_LOAD;
                }
                if p_idx + 1 < n_passes {
                    flag0 |= ESP_FLAG_ACC_STORE;
                }
                let u = EspUniform {
                    counts: [
                        (slab_nx * slab_vox) as u32,
                        pass.counts_meta[0],
                        pass.counts_meta[1],
                        pass.counts_meta[2],
                    ],
                    flags: [flag0, pass.counts_meta[3], pass.flags_tier[1], 0],
                    origin_slab,
                    ax0,
                    ax1,
                    ax2,
                    dims: [slab_nx as u32, ny as u32, nz as u32, 0],
                };
                let off = p_idx * (u_stride as usize);
                u_bytes[off..off + (u_size as usize)].copy_from_slice(as_bytes(&u));
            }
            dev.queue.write_buffer(&slot.uniform_buf, 0, &u_bytes);
            timings.upload += upload_start.elapsed();

            let mut enc = dev
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("CMDView ESP Chunked Grid Encoder"),
                });
            for (p_idx, pass) in passes.iter().enumerate() {
                let u_off = (p_idx as u64) * u_stride;
                let acc_binding = pass.kernel.acc_binding.unwrap_or(8);
                let mut entries = Vec::with_capacity(4 + pass.bindings.len());
                entries.push(wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &slot.uniform_buf,
                        offset: u_off,
                        size: NonZeroU64::new(u_size),
                    }),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: pass.kernel.out_binding,
                    resource: slot.out_buf.as_entire_binding(),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: acc_binding,
                    resource: slot.acc_buf.as_entire_binding(),
                });
                if let Some((boys_b, b_buf)) = pass.kernel.boys_binding.zip(boys_buf.as_ref()) {
                    entries.push(wgpu::BindGroupEntry {
                        binding: boys_b,
                        resource: b_buf.as_entire_binding(),
                    });
                }
                if let Some((rys_b, r_buf)) = pass.kernel.rys_binding.zip(rys_buf.as_ref()) {
                    entries.push(wgpu::BindGroupEntry {
                        binding: rys_b,
                        resource: r_buf.as_entire_binding(),
                    });
                }
                entries.extend_from_slice(pass.bindings);

                let bind_group = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("CMDView ESP Chunked Grid BG"),
                    layout: &pass.kernel.bgl,
                    entries: &entries,
                });
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("CMDView ESP Chunked Grid Pass"),
                    timestamp_writes: slot
                        .ts
                        .as_ref()
                        .and_then(|ts| ts.pass_writes(p_idx, n_passes)),
                });
                cp.set_pipeline(&pass.kernel.pipeline);
                cp.set_bind_group(0, &bind_group, &[]);
                cp.dispatch_workgroups(
                    (slab_nx as u32).div_ceil(pass.kernel.wg_size[0].max(1)),
                    (ny as u32).div_ceil(pass.kernel.wg_size[1].max(1)),
                    (nz as u32).div_ceil(pass.kernel.wg_size[2].max(1)),
                );
            }
            enc.copy_buffer_to_buffer(&slot.out_buf, 0, &slot.staging_buf, 0, byte_len);
            if let Some(ts) = &slot.ts {
                ts.resolve(&mut enc);
            }
            let submit_at = Instant::now();
            let submission = dev.queue.submit(std::iter::once(enc.finish()));

            let (tx, rx) = mpsc::channel();
            slot.staging_buf
                .slice(..byte_len)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            let ts_rx = slot.ts.as_ref().map(TimestampSlot::map_read);

            if let Some(in_flight) = prev.take() {
                let mut dctx = DrainCtx {
                    dev,
                    label: "esp_grid",
                    out: &mut out_dst,
                    stats: &mut stats,
                    planner: &mut planner,
                    prev_done_at: &mut prev_done_at,
                    ctrl,
                    progress: scale,
                    timings,
                };
                drain_in_flight_ts(
                    &mut dctx,
                    &slots[in_flight.slot].staging_buf,
                    slots[in_flight.slot].ts.as_ref(),
                    in_flight,
                )?;
            }

            prev = Some(InFlight {
                slot: slot_idx,
                range,
                elem_range,
                submission,
                submit_at,
                rx,
                ts_rx,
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

        if ctrl.is_some_and(EvalControl::is_cancelled) {
            if let Some(in_flight) = prev.take() {
                cancel_in_flight_ts(
                    dev,
                    &slots[in_flight.slot].staging_buf,
                    slots[in_flight.slot].ts.as_ref(),
                    in_flight,
                );
            }
            return Ok(None);
        }

        if let Some(in_flight) = prev.take() {
            let mut dctx = DrainCtx {
                dev,
                label: "esp_grid",
                out: &mut out_dst,
                stats: &mut stats,
                planner: &mut planner,
                prev_done_at: &mut prev_done_at,
                ctrl,
                progress: scale,
                timings,
            };
            drain_in_flight_ts(
                &mut dctx,
                &slots[in_flight.slot].staging_buf,
                slots[in_flight.slot].ts.as_ref(),
                in_flight,
            )?;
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
    if let Ok(Some(_)) = &run_res {
        for (dst, &v) in out_f64.iter_mut().zip(&local_out) {
            *dst += v;
        }
    }
    run_res
}

struct QueueInFlight {
    slot: usize,
    brick_range: Range<usize>,
    unit_count: usize,
    elem_count: usize,
    submission: Option<wgpu::SubmissionIndex>,
    submit_at: Instant,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    ts_rx: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
}

#[allow(clippy::too_many_arguments)]
fn drain_queue_in_flight(
    dev: &ComputeDevice,
    staging: &wgpu::Buffer,
    ts_slot: Option<&TimestampSlot>,
    in_flight: QueueInFlight,
    planner: &mut ChunkPlanner,
    prev_done_at: &mut Option<Instant>,
    timings: &mut ComputeTimings,
    label: &'static str,
    chunk_f32: &mut Vec<f32>,
) -> Result<Range<usize>, (Range<usize>, String)> {
    let byte_len = (in_flight.elem_count * 8) as u64;
    let poll_res = dev.device.poll(wgpu::PollType::Wait {
        submission_index: in_flight.submission.clone(),
        timeout: None,
    });
    let brick_range = in_flight.brick_range;
    if let Err(e) = poll_res {
        let msg = format!("GPU compute poll failed: {e}");
        dev.mark_failed(msg.clone());
        return Err((brick_range, msg));
    }
    if let Err(msg) = in_flight
        .rx
        .recv()
        .map_err(|e| {
            let msg = format!("GPU compute readback channel failed: {e}");
            dev.mark_failed(msg.clone());
            msg
        })
        .and_then(|r| {
            r.map_err(|e| {
                let msg = format!("GPU compute buffer map failed: {e}");
                dev.mark_failed(msg.clone());
                msg
            })
        })
    {
        if let (Some(ts), Some(ts_rx)) = (ts_slot, in_flight.ts_rx) {
            ts.cancel(ts_rx);
        }
        return Err((brick_range, msg));
    }
    let done_at = Instant::now();
    let elapsed = done_at.saturating_duration_since(in_flight.submit_at);
    let exec = exec_duration(in_flight.submit_at, *prev_done_at, done_at);
    let queued = elapsed.saturating_sub(exec);
    *prev_done_at = Some(done_at);

    let slice = staging.slice(..byte_len);
    let mapped = match slice.get_mapped_range() {
        Ok(m) => m,
        Err(e) => {
            if let (Some(ts), Some(ts_rx)) = (ts_slot, in_flight.ts_rx) {
                ts.cancel(ts_rx);
            }
            let msg = format!("GPU compute get_mapped_range failed: {e}");
            dev.mark_failed(msg.clone());
            return Err((brick_range, msg));
        }
    };
    let chunk_stats = copy_df32_le_to_f32_with_stats(&mapped, in_flight.elem_count, chunk_f32);
    drop(mapped);
    staging.unmap();
    let ts_dur = match (ts_slot, in_flight.ts_rx) {
        (Some(ts), Some(ts_rx)) => ts.read_duration(dev, ts_rx),
        _ => None,
    };

    if let Err(err) = check_device_failed(dev) {
        return Err((brick_range, err));
    }
    if chunk_stats.non_finite > 0 {
        return Err((
            brick_range,
            format!(
                "GPU ESP chunk produced {} non-finite values",
                chunk_stats.non_finite
            ),
        ));
    }
    let planner_exec = match ts_dur {
        Some(d) if d > Duration::ZERO => d,
        _ => exec,
    };
    if let Some(d) = ts_dur {
        timings.gpu_timestamp_exec += d;
    }
    planner.record(in_flight.unit_count, planner_exec);
    timings.dispatch_and_readback += exec;
    record_chunk_timing_bounds(timings, in_flight.unit_count, false);
    if std::env::var("CMDVIEW_COMPUTE_TRACE")
        .ok()
        .is_some_and(|v| v == "2")
    {
        eprintln!(
            "{}",
            format_chunk_trace_line(label, in_flight.unit_count, exec, queued)
        );
    }
    Ok(brick_range)
}

fn cancel_queue_in_flight(
    dev: &ComputeDevice,
    staging: &wgpu::Buffer,
    ts_slot: Option<&TimestampSlot>,
    in_flight: QueueInFlight,
) {
    let _ = dev.device.poll(wgpu::PollType::Wait {
        submission_index: in_flight.submission,
        timeout: None,
    });
    if let Ok(Ok(())) = in_flight.rx.recv() {
        staging.unmap();
    }
    if let (Some(ts), Some(ts_rx)) = (ts_slot, in_flight.ts_rx) {
        ts.cancel(ts_rx);
    }
}

/// Execute all cached ESP point passes across queue-supplied 64-point brick ranges using the
/// double-buffered GPU-resident `Fx96` chunked executor. Any claimed brick range that is not
/// cleanly retired (or tainted by a device/validation/OOM failure) is returned via
/// `on_aborted_range` so CPU workers finish the job seamlessly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_point_passes_on_range(
    dev: &ComputeDevice,
    passes: &[EspPassSpec<'_>],
    points_bohr: &[[f64; 3]],
    ns_per_item: Option<f64>,
    ctrl: Option<&EvalControl>,
    timings: &mut ComputeTimings,
    mut next_brick_range: impl FnMut(usize) -> Option<Range<usize>>,
    mut on_retired_chunk: impl FnMut(Range<usize>, &[f32]),
    mut on_aborted_range: impl FnMut(Range<usize>),
) -> Result<bool, String> {
    let n = points_bohr.len();
    if n == 0 || passes.is_empty() {
        return Ok(true);
    }
    let budget = dev.storage_budget();
    fits_storage(16, budget)?;
    let max_pts_budget = ((budget / 16) as usize / 64).max(1) * 64;
    let max_chunk_pts = MAX_POINT_CHUNK_COUNT.min(max_pts_budget).min(n).max(64.min(n));
    let slot_pts_bytes = ((max_chunk_pts * 16) as u64).max(16);
    let slot_acc_bytes = ((max_chunk_pts * 16) as u64).max(16);
    let slot_out_bytes = ((max_chunk_pts * 8) as u64).max(16);

    let n_passes = passes.len();
    let u_size = std::mem::size_of::<EspUniform>() as u64;
    let u_align = (dev.device.limits().min_uniform_buffer_offset_alignment as u64).max(256);
    let u_stride = u_size.div_ceil(u_align) * u_align;
    let u_total_bytes = ((n_passes as u64)
        .checked_mul(u_stride)
        .ok_or("ESP chunked uniform buffer size overflow")?)
    .max(u_size);
    if u_total_bytes > dev.device.limits().max_buffer_size {
        return Err(format!(
            "ESP chunked uniform buffer size {u_total_bytes} exceeds max_buffer_size"
        ));
    }
    let boys_buf = if passes.iter().any(|p| p.kernel.boys_binding.is_some()) {
        Some(dev.boys_table_buffer()?)
    } else {
        None
    };
    let rys_buf = if passes.iter().any(|p| p.kernel.rys_binding.is_some()) {
        Some(dev.rys_table_buffer()?)
    } else {
        None
    };

    let val_scope = dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let oom_scope = dev.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

    let make_slot = || ChunkedPointSlot {
        uniform_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Hybrid Point Uniforms"),
            size: u_total_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        points_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Hybrid Point Coords"),
            size: slot_pts_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        acc_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Hybrid Point Fx96 Acc"),
            size: slot_acc_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        }),
        out_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Hybrid Point Out"),
            size: slot_out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }),
        staging_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Hybrid Point Staging"),
            size: slot_out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }),
        ts: TimestampSlot::new(dev),
    };
    let slots = [make_slot(), make_slot()];
    let mut retired_ranges: Vec<Range<usize>> = Vec::new();

    let run_res = (|| -> Result<bool, String> {
        let total_seed_cost: f64 = passes.iter().map(|p| p.seed_cost_per_item.max(0.0)).sum();
        let mut planner = match ns_per_item {
            Some(ns) if ns.is_finite() && ns > 0.0 => {
                ChunkPlanner::with_throughput(n, 64, ns, max_chunk_pts, MIN_CHUNK_ITEMS)
            }
            _ => ChunkPlanner::new(n, 64, total_seed_cost, max_chunk_pts, MIN_CHUNK_ITEMS),
        };
        let max_bricks_per_slot = (max_chunk_pts / 64).max(1);
        let mut scratch_pts: Vec<[f32; 4]> = Vec::with_capacity(max_chunk_pts);
        let mut chunk_f32: Vec<f32> = Vec::with_capacity(max_chunk_pts);
        let mut u_bytes = vec![0u8; u_total_bytes as usize];
        let mut prev: Option<QueueInFlight> = None;
        let mut prev_done_at: Option<Instant> = None;
        let mut slot_idx = 0usize;
        #[cfg(test)]
        let mut chunk_idx = 0usize;

        loop {
            if ctrl.is_some_and(EvalControl::is_cancelled) {
                if let Some(in_flight) = prev.take() {
                    cancel_queue_in_flight(
                        dev,
                        &slots[in_flight.slot].staging_buf,
                        slots[in_flight.slot].ts.as_ref(),
                        in_flight,
                    );
                }
                return Ok(false);
            }
            let want_bricks = (planner.current_chunk_units() / 64).clamp(1, max_bricks_per_slot);
            let Some(brick_range) = next_brick_range(want_bricks) else {
                break;
            };
            let item_start = brick_range.start * 64;
            let item_end = (brick_range.end * 64).min(n);
            if item_start >= item_end {
                break;
            }
            let count = item_end - item_start;
            let byte_len = (count * 8) as u64;
            let slot = &slots[slot_idx];

            let upload_start = Instant::now();
            scratch_pts.clear();
            for p in &points_bohr[item_start..item_end] {
                scratch_pts.push([p[0] as f32, p[1] as f32, p[2] as f32, 0.0]);
            }
            dev.queue
                .write_buffer(&slot.points_buf, 0, slice_as_bytes(&scratch_pts));

            for (p_idx, pass) in passes.iter().enumerate() {
                let mut flag0 =
                    pass.flags_tier[0] & !(2u32 | ESP_FLAG_ACC_LOAD | ESP_FLAG_ACC_STORE);
                if p_idx > 0 {
                    flag0 |= ESP_FLAG_ACC_LOAD;
                }
                if p_idx + 1 < n_passes {
                    flag0 |= ESP_FLAG_ACC_STORE;
                }
                let u = EspUniform {
                    counts: [
                        count as u32,
                        pass.counts_meta[0],
                        pass.counts_meta[1],
                        pass.counts_meta[2],
                    ],
                    flags: [flag0, pass.counts_meta[3], pass.flags_tier[1], 0],
                    origin_slab: [0.0; 4],
                    ax0: [0.0; 4],
                    ax1: [0.0; 4],
                    ax2: [0.0; 4],
                    dims: [0; 4],
                };
                let off = p_idx * (u_stride as usize);
                u_bytes[off..off + (u_size as usize)].copy_from_slice(as_bytes(&u));
            }
            dev.queue.write_buffer(&slot.uniform_buf, 0, &u_bytes);
            timings.upload += upload_start.elapsed();

            let mut enc = dev
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("CMDView ESP Hybrid Point Encoder"),
                });
            for (p_idx, pass) in passes.iter().enumerate() {
                let u_off = (p_idx as u64) * u_stride;
                let points_binding = pass.kernel.points_binding.unwrap_or(1);
                let acc_binding = pass.kernel.acc_binding.unwrap_or(8);
                let mut entries = Vec::with_capacity(5 + pass.bindings.len());
                entries.push(wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &slot.uniform_buf,
                        offset: u_off,
                        size: NonZeroU64::new(u_size),
                    }),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: points_binding,
                    resource: slot.points_buf.as_entire_binding(),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: pass.kernel.out_binding,
                    resource: slot.out_buf.as_entire_binding(),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: acc_binding,
                    resource: slot.acc_buf.as_entire_binding(),
                });
                if let Some((boys_b, b_buf)) = pass.kernel.boys_binding.zip(boys_buf.as_ref()) {
                    entries.push(wgpu::BindGroupEntry {
                        binding: boys_b,
                        resource: b_buf.as_entire_binding(),
                    });
                }
                if let Some((rys_b, r_buf)) = pass.kernel.rys_binding.zip(rys_buf.as_ref()) {
                    entries.push(wgpu::BindGroupEntry {
                        binding: rys_b,
                        resource: r_buf.as_entire_binding(),
                    });
                }
                entries.extend_from_slice(pass.bindings);

                let bind_group = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("CMDView ESP Hybrid Point BG"),
                    layout: &pass.kernel.bgl,
                    entries: &entries,
                });
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("CMDView ESP Hybrid Point Pass"),
                    timestamp_writes: slot
                        .ts
                        .as_ref()
                        .and_then(|ts| ts.pass_writes(p_idx, n_passes)),
                });
                cp.set_pipeline(&pass.kernel.pipeline);
                cp.set_bind_group(0, &bind_group, &[]);
                cp.dispatch_workgroups(
                    (count as u32).div_ceil(pass.kernel.wg_size[0].max(1)),
                    1,
                    1,
                );
            }
            enc.copy_buffer_to_buffer(&slot.out_buf, 0, &slot.staging_buf, 0, byte_len);
            if let Some(ts) = &slot.ts {
                ts.resolve(&mut enc);
            }
            let submit_at = Instant::now();
            let submission = dev.queue.submit(std::iter::once(enc.finish()));

            let (tx, rx) = mpsc::channel();
            slot.staging_buf
                .slice(..byte_len)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            let ts_rx = slot.ts.as_ref().map(TimestampSlot::map_read);

            if let Some(in_flight) = prev.take() {
                match drain_queue_in_flight(
                    dev,
                    &slots[in_flight.slot].staging_buf,
                    slots[in_flight.slot].ts.as_ref(),
                    in_flight,
                    &mut planner,
                    &mut prev_done_at,
                    timings,
                    "esp_points_hybrid",
                    &mut chunk_f32,
                ) {
                    Ok(done_range) => {
                        on_retired_chunk(done_range.clone(), &chunk_f32);
                        retired_ranges.push(done_range);
                    }
                    Err((failed_range, err)) => {
                        on_aborted_range(failed_range);
                        cancel_queue_in_flight(
                            dev,
                            &slot.staging_buf,
                            slot.ts.as_ref(),
                            QueueInFlight {
                                slot: slot_idx,
                                brick_range: brick_range.clone(),
                                unit_count: count,
                                elem_count: count,
                                submission,
                                submit_at,
                                rx,
                                ts_rx,
                            },
                        );
                        on_aborted_range(brick_range);
                        return Err(err);
                    }
                }
            }

            prev = Some(QueueInFlight {
                slot: slot_idx,
                brick_range,
                unit_count: count,
                elem_count: count,
                submission,
                submit_at,
                rx,
                ts_rx,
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

        if ctrl.is_some_and(EvalControl::is_cancelled) {
            if let Some(in_flight) = prev.take() {
                cancel_queue_in_flight(
                    dev,
                    &slots[in_flight.slot].staging_buf,
                    slots[in_flight.slot].ts.as_ref(),
                    in_flight,
                );
            }
            return Ok(false);
        }

        if let Some(in_flight) = prev.take() {
            match drain_queue_in_flight(
                dev,
                &slots[in_flight.slot].staging_buf,
                slots[in_flight.slot].ts.as_ref(),
                in_flight,
                &mut planner,
                &mut prev_done_at,
                timings,
                "esp_points_hybrid",
                &mut chunk_f32,
            ) {
                Ok(done_range) => {
                    on_retired_chunk(done_range.clone(), &chunk_f32);
                    retired_ranges.push(done_range);
                }
                Err((failed_range, err)) => {
                    on_aborted_range(failed_range);
                    return Err(err);
                }
            }
        }

        Ok(true)
    })();

    let oom_err = block_on(oom_scope.pop());
    let val_err = block_on(val_scope.pop());
    if let Some(err) = val_err.or(oom_err) {
        let msg = format!("Point GPU compute error: {err}");
        dev.mark_failed(msg.clone());
        for r in retired_ranges {
            on_aborted_range(r);
        }
        return Err(msg);
    }
    run_res
}

/// Execute all cached ESP grid passes across queue-supplied 4-x-slab brick ranges using the
/// double-buffered GPU-resident `Fx96` chunked executor, returning any unretired/tainted ranges
/// via `on_aborted_range` on GPU failure.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_grid_passes_on_range(
    dev: &ComputeDevice,
    passes: &[EspPassSpec<'_>],
    spec: GridSpec,
    ns_per_item: Option<f64>,
    ctrl: Option<&EvalControl>,
    timings: &mut ComputeTimings,
    mut next_xbrick_range: impl FnMut(usize) -> Option<Range<usize>>,
    mut on_retired_chunk: impl FnMut(Range<usize>, &[f32]),
    mut on_aborted_range: impl FnMut(Range<usize>),
) -> Result<bool, String> {
    let [nx, ny, nz] = spec.dims;
    if nx == 0 || ny == 0 || nz == 0 || passes.is_empty() {
        return Ok(true);
    }
    let slab_vox = ny.checked_mul(nz).ok_or("Grid slab size overflow")?;
    let budget = dev.storage_budget();
    let min_xbrick_slabs = 4usize.min(nx);
    let min_xbrick_acc_bytes = ((min_xbrick_slabs * slab_vox) as u64)
        .checked_mul(16)
        .ok_or("Grid x-brick byte size overflow")?;
    fits_storage(min_xbrick_acc_bytes.max(16), budget)?;
    let max_bind_vox = (budget.min(MAX_GRID_CHUNK_BYTES * 2) / 16) as usize;
    let raw_max_slabs = (max_bind_vox / slab_vox).clamp(min_xbrick_slabs, nx);
    let max_xbricks_per_slot = (raw_max_slabs / 4).max(1);
    let max_slab_nx = (max_xbricks_per_slot * 4).min(nx).max(min_xbrick_slabs);
    let slot_acc_bytes = ((max_slab_nx * slab_vox * 16) as u64).max(16);
    let slot_out_bytes = ((max_slab_nx * slab_vox * 8) as u64).max(16);

    let n_passes = passes.len();
    let u_size = std::mem::size_of::<EspUniform>() as u64;
    let u_align = (dev.device.limits().min_uniform_buffer_offset_alignment as u64).max(256);
    let u_stride = u_size.div_ceil(u_align) * u_align;
    let u_total_bytes = ((n_passes as u64)
        .checked_mul(u_stride)
        .ok_or("ESP chunked grid uniform buffer size overflow")?)
    .max(u_size);
    if u_total_bytes > dev.device.limits().max_buffer_size {
        return Err(format!(
            "ESP chunked grid uniform buffer size {u_total_bytes} exceeds max_buffer_size"
        ));
    }
    let boys_buf = if passes.iter().any(|p| p.kernel.boys_binding.is_some()) {
        Some(dev.boys_table_buffer()?)
    } else {
        None
    };
    let rys_buf = if passes.iter().any(|p| p.kernel.rys_binding.is_some()) {
        Some(dev.rys_table_buffer()?)
    } else {
        None
    };

    let val_scope = dev.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let oom_scope = dev.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

    let make_slot = || ChunkedGridSlot {
        uniform_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Hybrid Grid Uniforms"),
            size: u_total_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        acc_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Hybrid Grid Fx96 Acc"),
            size: slot_acc_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        }),
        out_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Hybrid Grid Out"),
            size: slot_out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }),
        staging_buf: dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView ESP Hybrid Grid Staging"),
            size: slot_out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }),
        ts: TimestampSlot::new(dev),
    };
    let slots = [make_slot(), make_slot()];
    let mut retired_ranges: Vec<Range<usize>> = Vec::new();

    let run_res = (|| -> Result<bool, String> {
        let grid_floor = grid_esp_floor_units(slab_vox);
        let total_seed_per_vox: f64 = passes.iter().map(|p| p.seed_cost_per_item.max(0.0)).sum();
        let mut planner = match ns_per_item {
            Some(ns) if ns.is_finite() && ns > 0.0 => ChunkPlanner::with_throughput(
                nx,
                4,
                ns * (slab_vox as f64),
                max_slab_nx,
                grid_floor,
            ),
            _ => ChunkPlanner::new(
                nx,
                4,
                total_seed_per_vox * (slab_vox as f64),
                max_slab_nx,
                grid_floor,
            ),
        };
        let mut chunk_f32: Vec<f32> = Vec::with_capacity(max_slab_nx * slab_vox);
        let mut u_bytes = vec![0u8; u_total_bytes as usize];
        let mut prev: Option<QueueInFlight> = None;
        let mut prev_done_at: Option<Instant> = None;
        let mut slot_idx = 0usize;
        #[cfg(test)]
        let mut chunk_idx = 0usize;

        let ax0 = [
            spec.axes[0][0] as f32,
            spec.axes[0][1] as f32,
            spec.axes[0][2] as f32,
            0.0,
        ];
        let ax1 = [
            spec.axes[1][0] as f32,
            spec.axes[1][1] as f32,
            spec.axes[1][2] as f32,
            0.0,
        ];
        let ax2 = [
            spec.axes[2][0] as f32,
            spec.axes[2][1] as f32,
            spec.axes[2][2] as f32,
            0.0,
        ];

        loop {
            if ctrl.is_some_and(EvalControl::is_cancelled) {
                if let Some(in_flight) = prev.take() {
                    cancel_queue_in_flight(
                        dev,
                        &slots[in_flight.slot].staging_buf,
                        slots[in_flight.slot].ts.as_ref(),
                        in_flight,
                    );
                }
                return Ok(false);
            }
            let want_xbricks = (planner.current_chunk_units() / 4).clamp(1, max_xbricks_per_slot);
            let Some(xbrick_range) = next_xbrick_range(want_xbricks) else {
                break;
            };
            let slab_start = xbrick_range.start * 4;
            let slab_end = (xbrick_range.end * 4).min(nx);
            if slab_start >= slab_end {
                break;
            }
            let slab_nx = slab_end - slab_start;
            let elem_count = slab_nx * slab_vox;
            let byte_len = (elem_count * 8) as u64;
            let slot = &slots[slot_idx];

            let upload_start = Instant::now();
            let origin_slab = [
                spec.origin[0] as f32,
                spec.origin[1] as f32,
                spec.origin[2] as f32,
                slab_start as f32,
            ];
            for (p_idx, pass) in passes.iter().enumerate() {
                let mut flag0 =
                    pass.flags_tier[0] & !(2u32 | ESP_FLAG_ACC_LOAD | ESP_FLAG_ACC_STORE);
                if p_idx > 0 {
                    flag0 |= ESP_FLAG_ACC_LOAD;
                }
                if p_idx + 1 < n_passes {
                    flag0 |= ESP_FLAG_ACC_STORE;
                }
                let u = EspUniform {
                    counts: [
                        elem_count as u32,
                        pass.counts_meta[0],
                        pass.counts_meta[1],
                        pass.counts_meta[2],
                    ],
                    flags: [flag0, pass.counts_meta[3], pass.flags_tier[1], 0],
                    origin_slab,
                    ax0,
                    ax1,
                    ax2,
                    dims: [slab_nx as u32, ny as u32, nz as u32, 0],
                };
                let off = p_idx * (u_stride as usize);
                u_bytes[off..off + (u_size as usize)].copy_from_slice(as_bytes(&u));
            }
            dev.queue.write_buffer(&slot.uniform_buf, 0, &u_bytes);
            timings.upload += upload_start.elapsed();

            let mut enc = dev
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("CMDView ESP Hybrid Grid Encoder"),
                });
            for (p_idx, pass) in passes.iter().enumerate() {
                let u_off = (p_idx as u64) * u_stride;
                let acc_binding = pass.kernel.acc_binding.unwrap_or(8);
                let mut entries = Vec::with_capacity(4 + pass.bindings.len());
                entries.push(wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &slot.uniform_buf,
                        offset: u_off,
                        size: NonZeroU64::new(u_size),
                    }),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: pass.kernel.out_binding,
                    resource: slot.out_buf.as_entire_binding(),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: acc_binding,
                    resource: slot.acc_buf.as_entire_binding(),
                });
                if let Some((boys_b, b_buf)) = pass.kernel.boys_binding.zip(boys_buf.as_ref()) {
                    entries.push(wgpu::BindGroupEntry {
                        binding: boys_b,
                        resource: b_buf.as_entire_binding(),
                    });
                }
                if let Some((rys_b, r_buf)) = pass.kernel.rys_binding.zip(rys_buf.as_ref()) {
                    entries.push(wgpu::BindGroupEntry {
                        binding: rys_b,
                        resource: r_buf.as_entire_binding(),
                    });
                }
                entries.extend_from_slice(pass.bindings);

                let bind_group = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("CMDView ESP Hybrid Grid BG"),
                    layout: &pass.kernel.bgl,
                    entries: &entries,
                });
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("CMDView ESP Hybrid Grid Pass"),
                    timestamp_writes: slot
                        .ts
                        .as_ref()
                        .and_then(|ts| ts.pass_writes(p_idx, n_passes)),
                });
                cp.set_pipeline(&pass.kernel.pipeline);
                cp.set_bind_group(0, &bind_group, &[]);
                cp.dispatch_workgroups(
                    (slab_nx as u32).div_ceil(pass.kernel.wg_size[0].max(1)),
                    (ny as u32).div_ceil(pass.kernel.wg_size[1].max(1)),
                    (nz as u32).div_ceil(pass.kernel.wg_size[2].max(1)),
                );
            }
            enc.copy_buffer_to_buffer(&slot.out_buf, 0, &slot.staging_buf, 0, byte_len);
            if let Some(ts) = &slot.ts {
                ts.resolve(&mut enc);
            }
            let submit_at = Instant::now();
            let submission = dev.queue.submit(std::iter::once(enc.finish()));

            let (tx, rx) = mpsc::channel();
            slot.staging_buf
                .slice(..byte_len)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            let ts_rx = slot.ts.as_ref().map(TimestampSlot::map_read);

            if let Some(in_flight) = prev.take() {
                match drain_queue_in_flight(
                    dev,
                    &slots[in_flight.slot].staging_buf,
                    slots[in_flight.slot].ts.as_ref(),
                    in_flight,
                    &mut planner,
                    &mut prev_done_at,
                    timings,
                    "esp_grid_hybrid",
                    &mut chunk_f32,
                ) {
                    Ok(done_range) => {
                        on_retired_chunk(done_range.clone(), &chunk_f32);
                        retired_ranges.push(done_range);
                    }
                    Err((failed_range, err)) => {
                        on_aborted_range(failed_range);
                        cancel_queue_in_flight(
                            dev,
                            &slot.staging_buf,
                            slot.ts.as_ref(),
                            QueueInFlight {
                                slot: slot_idx,
                                brick_range: xbrick_range.clone(),
                                unit_count: slab_nx,
                                elem_count,
                                submission,
                                submit_at,
                                rx,
                                ts_rx,
                            },
                        );
                        on_aborted_range(xbrick_range);
                        return Err(err);
                    }
                }
            }

            prev = Some(QueueInFlight {
                slot: slot_idx,
                brick_range: xbrick_range,
                unit_count: slab_nx,
                elem_count,
                submission,
                submit_at,
                rx,
                ts_rx,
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

        if ctrl.is_some_and(EvalControl::is_cancelled) {
            if let Some(in_flight) = prev.take() {
                cancel_queue_in_flight(
                    dev,
                    &slots[in_flight.slot].staging_buf,
                    slots[in_flight.slot].ts.as_ref(),
                    in_flight,
                );
            }
            return Ok(false);
        }

        if let Some(in_flight) = prev.take() {
            match drain_queue_in_flight(
                dev,
                &slots[in_flight.slot].staging_buf,
                slots[in_flight.slot].ts.as_ref(),
                in_flight,
                &mut planner,
                &mut prev_done_at,
                timings,
                "esp_grid_hybrid",
                &mut chunk_f32,
            ) {
                Ok(done_range) => {
                    on_retired_chunk(done_range.clone(), &chunk_f32);
                    retired_ranges.push(done_range);
                }
                Err((failed_range, err)) => {
                    on_aborted_range(failed_range);
                    return Err(err);
                }
            }
        }

        Ok(true)
    })();

    let oom_err = block_on(oom_scope.pop());
    let val_err = block_on(val_scope.pop());
    if let Some(err) = val_err.or(oom_err) {
        let msg = format!("Grid GPU compute error: {err}");
        dev.mark_failed(msg.clone());
        for r in retired_ranges {
            on_aborted_range(r);
        }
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
        let mut p = ChunkPlanner::new(200, 4, 1e7, 64, 4);
        let first = p.next_chunk().unwrap();
        assert_eq!(first.start, 0);
        assert_eq!(first.len() % 4, 0);
        p.record(first.len(), Duration::from_millis(1));
        let second = p.next_chunk().unwrap();
        assert!(
            second.len() <= PLANNER_GROWTH_CAP * first.len()
                && second.len() <= 64
                && second.len() % 4 == 0
        );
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
        let mut p = ChunkPlanner::new(18, 4, 1.0, 8, 4);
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
    fn planner_latency_bound_small_chunks_still_grow() {
        let exec = |n: usize| -> Duration {
            let ms = if n <= 2048 {
                20.0
            } else {
                20.0 * (n as f64) / 2048.0
            };
            Duration::from_secs_f64(ms * 1e-3)
        };
        let mut p = ChunkPlanner::new(1_000_000, 64, 1e6, 262_144, 8192);
        let mut last_len = 0usize;
        for step in 0..10 {
            let r = p.next_chunk().expect("chunk available");
            let n = r.len();
            if step > 0 {
                assert!(n >= 8192, "step {step} chunk {n} fell below floor 8192");
            }
            p.record(n, exec(n));
            last_len = n;
        }
        assert_eq!(last_len, 8192);
    }

    #[test]
    fn planner_shrinks_below_floor_only_past_watchdog_cap() {
        let exec = |n: usize| -> Duration { Duration::from_secs_f64((0.1 * n as f64) * 1e-3) };
        let mut p = ChunkPlanner::new(1_000_000, 64, 1e6, 262_144, 8192);
        for _ in 0..3 {
            let r = p.next_chunk().expect("chunk available");
            let n = r.len();
            p.record(n, exec(n));
        }
        let next = p.next_chunk().expect("fourth chunk");
        assert!(
            next.len() <= 1250,
            "expected watchdog-shrunk chunk <= 1250, got {}",
            next.len()
        );
    }

    #[test]
    fn planner_growth_capped_at_4x() {
        let seed_for_8192 = (TARGET_CHUNK_MS * 1e-3 * SEED_COST_PER_SEC) / 8192.0;
        let mut p = ChunkPlanner::new(1_000_000, 64, seed_for_8192, 262_144, 8192);
        let mut got = Vec::new();
        for _ in 0..4 {
            let r = p.next_chunk().expect("chunk");
            got.push(r.len());
            p.record(r.len(), Duration::from_millis(1));
        }
        assert_eq!(got, vec![8192, 32768, 131072, 262144]);
    }

    #[test]
    fn exec_duration_excludes_queue_wait() {
        let t0 = Instant::now();
        let prev_done = t0 + Duration::from_millis(40);
        let done = t0 + Duration::from_millis(70);
        assert_eq!(
            exec_duration(t0, Some(prev_done), done),
            Duration::from_millis(30)
        );
        assert_eq!(exec_duration(t0, None, done), Duration::from_millis(70));
        assert_eq!(
            exec_duration(prev_done, Some(t0), done),
            Duration::from_millis(30)
        );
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
                acc_binding: None,
                boys_binding: None,
                rys_binding: None,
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

    #[test]
    fn compute_timings_records_chunk_bounds_and_preflight() {
        let mut t = ComputeTimings::default();
        assert_eq!(t.chunk_count, 0);
        assert_eq!(t.min_chunk_units, 0);
        assert_eq!(t.max_chunk_units, 0);
        assert_eq!(t.preflight, Duration::ZERO);

        record_chunk_timing_bounds(&mut t, 256, false);
        record_chunk_timing_bounds(&mut t, 64, false);
        record_chunk_timing_bounds(&mut t, 1024, false);
        record_chunk_timing_bounds(&mut t, 16, true);
        t.preflight = Duration::from_millis(7);

        assert_eq!(t.chunk_count, 4);
        assert_eq!(t.min_chunk_units, 64);
        assert_eq!(t.max_chunk_units, 1024);
        assert_eq!(t.preflight, Duration::from_millis(7));
        let line = format_chunk_trace_line("esp_points", 256, Duration::from_micros(1250), Duration::from_micros(500));
        assert_eq!(
            line,
            "[compute trace] chunk label=esp_points units=256 exec_ms=1.25 queued_ms=0.50"
        );
    }

    #[test]
    fn planner_seeded_from_preflight_respects_watchdog_cap() {
        let mut p = ChunkPlanner::with_throughput(1_000_000, 64, 200_000.0, 262_144, 8192);
        let first = p.next_chunk().expect("first chunk");
        assert!(
            first.len() <= 625,
            "watchdog cap (125 ms / 200 us = 625) must beat floor 8192, got {}",
            first.len()
        );
        assert_eq!(first.len() % 64, 0);
    }
}
