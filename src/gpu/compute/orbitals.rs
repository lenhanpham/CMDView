//! Screened GPU compute evaluation of molecular orbitals on 3D Bohr grids, validated against CPU f64.

use crate::chem::basis::Wavefunction;
use crate::chem::grid::{FieldKind, ScalarGrid};
use crate::chem::orbital_eval::{eval_orbital_at_point, EvalControl, GridSpec};
use crate::gpu::block_on::block_on;
use crate::gpu::bytes::{as_bytes, slice_as_bytes};
use crate::gpu::compute::{
    create_storage_init, pack_wavefunction_shells, readback_f32_buffer, storage_entry, voxel_bohr,
    GridUniform,
};

pub(crate) const ORBITAL_WGSL: &str = include_str!("shaders/orbital.wgsl");

/// Evaluate a single molecular orbital on `spec` using GPU compute x-slabs.
/// Returns `Ok(Some(grid))` on validated success, `Ok(None)` if cancelled, or `Err(reason)` to fall back to CPU.
pub(crate) fn eval_orbital_on_grid_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    wf: &Wavefunction,
    mo_idx: usize,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Result<Option<ScalarGrid>, String> {
    let Some(mo) = wf.orbitals.get(mo_idx) else {
        return Err("Invalid MO index".into());
    };
    if mo.coefs.len() != wf.nbf {
        return Err("MO coefficient length mismatch".into());
    }
    let (gpu_shells, gpu_prims) = pack_wavefunction_shells(wf)?;
    let n_shells = wf.shells.len() as u32;
    let coefs_f32: Vec<f32> = mo.coefs.iter().map(|&v| v as f32).collect();

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("CMDView Orbital Compute BGL"),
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
            storage_entry(4, false),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("CMDView Orbital Compute Layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("CMDView Orbital Compute Shader"),
        source: wgpu::ShaderSource::Wgsl(ORBITAL_WGSL.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("CMDView Orbital Compute Pipeline"),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("cs_orbital"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let shells_buf = create_storage_init(device, queue, slice_as_bytes(&gpu_shells), "Orbital Shells")?;
    let prims_buf = create_storage_init(device, queue, slice_as_bytes(&gpu_prims), "Orbital Prims")?;
    let coefs_buf = create_storage_init(
        device,
        queue,
        if coefs_f32.is_empty() { slice_as_bytes(&[0.0f32]) } else { slice_as_bytes(&coefs_f32) },
        "Orbital Coefs",
    )?;

    let [nx, ny, nz] = spec.dims;
    let slab_vox = (ny * nz).max(1);
    let max_bind_vox = (device.limits().max_storage_buffer_binding_size as usize / 4).max(slab_vox);
    // Keep each dispatch <= 262,144 voxels for < 50 ms watchdog budget and smooth progress
    let target_vox = 262_144usize.min(max_bind_vox);
    let max_slab_nx = (target_vox / slab_vox).clamp(1, nx);
    let max_slab_bytes = (max_slab_nx * slab_vox * 4) as u64;

    let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CMDView Orbital Uniform"),
        size: std::mem::size_of::<GridUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CMDView Orbital Slab Out"),
        size: max_slab_bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CMDView Orbital Slab Staging"),
        size: max_slab_bytes.max(16),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("CMDView Orbital Compute BG"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: shells_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: prims_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: coefs_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
        ],
    });

    if let Some(err) = block_on(scope.pop()) {
        return Err(format!("Orbital GPU compute validation error: {err}"));
    }

    let mut data = vec![0.0f32; nx * ny * nz];
    let mut i0 = 0usize;
    while i0 < nx {
        if ctrl.is_some_and(EvalControl::is_cancelled) {
            return Ok(None);
        }
        let slab_nx = max_slab_nx.min(nx - i0);
        let u = GridUniform {
            origin_slab: [spec.origin[0] as f32, spec.origin[1] as f32, spec.origin[2] as f32, i0 as f32],
            ax0: [spec.axes[0][0] as f32, spec.axes[0][1] as f32, spec.axes[0][2] as f32, 0.0],
            ax1: [spec.axes[1][0] as f32, spec.axes[1][1] as f32, spec.axes[1][2] as f32, 0.0],
            ax2: [spec.axes[2][0] as f32, spec.axes[2][1] as f32, spec.axes[2][2] as f32, 0.0],
            dims: [slab_nx as u32, ny as u32, nz as u32, n_shells],
            meta: [wf.nbf as u32, 0, 0, 0],
        };
        queue.write_buffer(&uniform_buf, 0, as_bytes(&u));

        let count = slab_nx * slab_vox;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("CMDView Orbital Slab Encoder"),
        });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("CMDView Orbital Slab Pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&pipeline);
            cp.set_bind_group(0, &bind_group, &[]);
            cp.dispatch_workgroups(
                (slab_nx as u32).div_ceil(4),
                (ny as u32).div_ceil(4),
                (nz as u32).div_ceil(4),
            );
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, (count * 4) as u64);
        queue.submit(std::iter::once(enc.finish()));

        let slab = readback_f32_buffer(device, &staging_buf, count)?;
        let dst_start = i0 * slab_vox;
        data[dst_start..dst_start + count].copy_from_slice(&slab);

        i0 += slab_nx;
        if let Some(c) = ctrl {
            c.set_progress(i0, nx);
        }
    }

    // Precision cross-check against CPU f64 reference on 16 strided interior probe voxels
    let max_abs = data.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-3);
    let tol = (1e-4_f64 * max_abs as f64).max(1e-5);
    let total = data.len();
    let step = (total / 17).max(1);
    for p_idx in 0..16 {
        let idx = ((p_idx + 1) * step).min(total - 1);
        let i = idx / (ny * nz);
        let rem = idx % (ny * nz);
        let j = rem / nz;
        let k = rem % nz;
        let cpu_v = eval_orbital_at_point(wf, mo_idx, voxel_bohr(&spec, i, j, k));
        let gpu_v = data[idx] as f64;
        if !gpu_v.is_finite() || (gpu_v - cpu_v).abs() > tol {
            return Err(format!(
                "GPU orbital precision mismatch at ({i},{j},{k}): gpu={gpu_v:.6e}, cpu={cpu_v:.6e} (tol={tol:.2e})"
            ));
        }
    }

    Ok(Some(ScalarGrid::new(
        spec.origin,
        spec.axes,
        spec.dims,
        data,
        FieldKind::Orbital,
        label,
        false,
    )))
}
