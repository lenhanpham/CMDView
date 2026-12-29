//! GPU compute offload for analytic molecular electrostatic potential (ESP) using pre-contracted
//! McMurchie-Davidson Hermite pairs, cross-checked against CPU f64 `EspEvaluator::eval_point`.

use crate::chem::esp::EspEvaluator;
use crate::chem::orbital_eval::EvalControl;
use crate::gpu::block_on::block_on;
use crate::gpu::bytes::{as_bytes, slice_as_bytes, PodBytes};
use crate::gpu::compute::{create_storage_init, readback_f32_buffer, storage_entry};

pub(crate) const ESP_WGSL: &str = include_str!("shaders/esp.wgsl");

#[repr(C)]
#[derive(Clone, Copy)]
struct EspUniform {
    counts: [u32; 4],
}

unsafe impl PodBytes for EspUniform {}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuNucleus {
    pos_q: [f32; 4],
}

unsafe impl PodBytes for GpuNucleus {}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuHermitePair {
    p_gamma: [f32; 4],
    meta: [u32; 4],
}

unsafe impl PodBytes for GpuHermitePair {}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuHermiteTerm {
    packed_tuv: u32,
    weight: f32,
}

unsafe impl PodBytes for GpuHermiteTerm {}

/// Evaluate ESP at arbitrary Bohr points on GPU in watchdog-safe batches of <= 8,192 points.
/// Cross-checks 16 strided probe points against CPU f64; returns `Err` on mismatch so caller falls back cleanly.
pub(crate) fn eval_esp_points_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    eval: &EspEvaluator,
    points_bohr: &[[f64; 3]],
    ctrl: Option<&EvalControl>,
) -> Result<Option<Vec<f32>>, String> {
    let n = points_bohr.len();
    if n == 0 {
        return Ok(Some(Vec::new()));
    }
    if eval.pairs.iter().any(|pr| pr.l_sum > 8) {
        return Err("ESP shell-pair l_sum > 8 uses CPU f64 evaluator".into());
    }

    let mut nuclei: Vec<GpuNucleus> = eval
        .nuc_coords
        .iter()
        .zip(&eval.nuc_charges)
        .map(|(r, &q)| GpuNucleus {
            pos_q: [r[0] as f32, r[1] as f32, r[2] as f32, q as f32],
        })
        .collect();
    let n_nuc = nuclei.len() as u32;
    if nuclei.is_empty() {
        nuclei.push(GpuNucleus { pos_q: [0.0; 4] });
    }

    let mut gpu_pairs = Vec::with_capacity(eval.pairs.len());
    let mut gpu_terms = Vec::new();
    for pr in &eval.pairs {
        let t_start = gpu_terms.len() as u32;
        for &(t, u, v, w) in &pr.terms {
            gpu_terms.push(GpuHermiteTerm {
                packed_tuv: ((t as u32) << 16) | ((u as u32) << 8) | (v as u32),
                weight: w as f32,
            });
        }
        gpu_pairs.push(GpuHermitePair {
            p_gamma: [pr.p[0] as f32, pr.p[1] as f32, pr.p[2] as f32, pr.gamma as f32],
            meta: [t_start, pr.terms.len() as u32, pr.l_sum as u32, 0],
        });
    }
    let n_pairs = gpu_pairs.len() as u32;
    if gpu_pairs.is_empty() {
        gpu_pairs.push(GpuHermitePair { p_gamma: [0.0; 4], meta: [0; 4] });
    }
    if gpu_terms.is_empty() {
        gpu_terms.push(GpuHermiteTerm { packed_tuv: 0, weight: 0.0 });
    }

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("CMDView ESP Compute BGL"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, false),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("CMDView ESP Compute Layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("CMDView ESP Compute Shader"),
        source: wgpu::ShaderSource::Wgsl(ESP_WGSL.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("CMDView ESP Compute Pipeline"),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("cs_esp"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let nuc_buf = create_storage_init(device, queue, slice_as_bytes(&nuclei), "ESP Nuclei")?;
    let pair_buf = create_storage_init(device, queue, slice_as_bytes(&gpu_pairs), "ESP Pairs")?;
    let term_buf = create_storage_init(device, queue, slice_as_bytes(&gpu_terms), "ESP Terms")?;

    let batch_max = 8_192usize.min(n).max(1);
    let pts_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CMDView ESP Points"),
        size: ((batch_max * 16) as u64).max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CMDView ESP Out"),
        size: ((batch_max * 4) as u64).max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CMDView ESP Staging"),
        size: ((batch_max * 4) as u64).max(16),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CMDView ESP Uniform"),
        size: std::mem::size_of::<EspUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("CMDView ESP Compute BG"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: pts_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: nuc_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: pair_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: term_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: out_buf.as_entire_binding() },
        ],
    });

    if let Some(err) = block_on(scope.pop()) {
        return Err(format!("ESP GPU compute validation error: {err}"));
    }

    let mut out = vec![0.0f32; n];
    let mut batch_pts: Vec<[f32; 4]> = Vec::with_capacity(batch_max);
    let mut offset = 0usize;
    while offset < n {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let count = batch_max.min(n - offset);
        batch_pts.clear();
        for p in &points_bohr[offset..offset + count] {
            batch_pts.push([p[0] as f32, p[1] as f32, p[2] as f32, 0.0]);
        }
        queue.write_buffer(&pts_buf, 0, slice_as_bytes(&batch_pts));
        let u = EspUniform {
            counts: [count as u32, n_nuc, n_pairs, 0],
        };
        queue.write_buffer(&uniform_buf, 0, as_bytes(&u));

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("CMDView ESP Batch Encoder"),
        });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("CMDView ESP Batch Pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&pipeline);
            cp.set_bind_group(0, &bind_group, &[]);
            cp.dispatch_workgroups((count as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, (count * 4) as u64);
        queue.submit(std::iter::once(enc.finish()));

        let vals = readback_f32_buffer(device, &staging_buf, count)?;
        out[offset..offset + count].copy_from_slice(&vals);
        offset += count;
        if let Some(c) = ctrl {
            c.set_progress(offset, n);
        }
    }

    // Validate 16 probe vertices against CPU f64 `EspEvaluator::eval_point`
    let step = (n / 17).max(1);
    for p_idx in 0..16 {
        let idx = ((p_idx + 1) * step).min(n - 1);
        let cpu_v = eval.eval_point(points_bohr[idx]);
        let gpu_v = out[idx] as f64;
        let tol = (5e-4_f64 * cpu_v.abs()).max(5e-4);
        if !gpu_v.is_finite() || (gpu_v - cpu_v).abs() > tol {
            return Err(format!(
                "GPU ESP precision mismatch at point {idx}: gpu={gpu_v:.6e}, cpu={cpu_v:.6e} (tol={tol:.2e})"
            ));
        }
    }

    Ok(Some(out))
}
