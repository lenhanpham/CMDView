//! Screened GPU compute evaluation of electron/spin densities (orbital sum and lower-triangular density matrix),
//! cross-checked against CPU f64 reference with automatic fallback.

use crate::chem::basis::{OrbitalOccupationKind, Spin, Wavefunction};
use crate::chem::grid::{FieldKind, ScalarGrid};
use crate::chem::orbital_eval::{eval_density_matrix_at_point, eval_orbital_at_point, EvalControl, GridSpec};
use crate::gpu::block_on::block_on;
use crate::gpu::bytes::{as_bytes, slice_as_bytes};
use crate::gpu::compute::{
    create_storage_init, pack_wavefunction_shells, readback_f32_buffer, storage_entry, voxel_bohr,
    GridUniform,
};

pub(crate) const DENSITY_WGSL: &str = include_str!("shaders/density.wgsl");

/// Evaluate electron (`spin_diff = false`) or spin (`spin_diff = true`) density from occupied orbitals on GPU.
pub(crate) fn eval_density_from_orbitals_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    wf: &Wavefunction,
    spin_diff: bool,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Result<Option<ScalarGrid>, String> {
    if !spin_diff && wf.occ_kind == OrbitalOccupationKind::SpinDensity {
        return Ok(None);
    }
    let mut occ_weights = Vec::new();
    let mut occ_coefs = Vec::new();
    let mut occ_indices = Vec::new();
    for (idx, o) in wf.orbitals.iter().enumerate() {
        if o.occ.abs() <= 1e-10 || o.coefs.len() != wf.nbf {
            continue;
        }
        let w = if wf.occ_kind == OrbitalOccupationKind::SpinDensity {
            o.occ
        } else if spin_diff {
            match o.spin {
                Spin::Alpha => o.occ,
                Spin::Beta => -o.occ,
            }
        } else {
            o.occ
        };
        occ_weights.push(w as f32);
        occ_indices.push((idx, w));
        occ_coefs.extend(o.coefs.iter().map(|&c| c as f32));
    }
    let n_occ = occ_weights.len() as u32;
    if n_occ == 0 {
        let [nx, ny, nz] = spec.dims;
        let kind = if spin_diff { FieldKind::SpinDensity } else { FieldKind::Density };
        return Ok(Some(ScalarGrid::new(
            spec.origin,
            spec.axes,
            spec.dims,
            vec![0.0; nx * ny * nz],
            kind,
            label,
            false,
        )));
    }

    let Some(data) = run_density_shader(
        device,
        queue,
        wf,
        spec,
        "cs_density_orbitals",
        &occ_coefs,
        &occ_weights,
        n_occ,
        ctrl,
    )?
    else {
        return Ok(None);
    };

    // Validate 16 strided probes against CPU f64 orbital sum
    let [_, ny, nz] = spec.dims;
    let max_abs = data.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-3);
    let tol = (2e-4_f64 * max_abs as f64).max(1e-5);
    let total = data.len();
    let step = (total / 17).max(1);
    for p_idx in 0..16 {
        let idx = ((p_idx + 1) * step).min(total - 1);
        let i = idx / (ny * nz);
        let rem = idx % (ny * nz);
        let j = rem / nz;
        let k = rem % nz;
        let pt = voxel_bohr(&spec, i, j, k);
        let mut cpu_rho = 0.0;
        for &(mo_idx, w) in &occ_indices {
            let psi = eval_orbital_at_point(wf, mo_idx, pt);
            cpu_rho += w * psi * psi;
        }
        let gpu_v = data[idx] as f64;
        if !gpu_v.is_finite() || (gpu_v - cpu_rho).abs() > tol {
            return Err(format!(
                "GPU orbital-density mismatch at ({i},{j},{k}): gpu={gpu_v:.6e}, cpu={cpu_rho:.6e}"
            ));
        }
    }

    let kind = if spin_diff { FieldKind::SpinDensity } else { FieldKind::Density };
    Ok(Some(ScalarGrid::new(spec.origin, spec.axes, spec.dims, data, kind, label, false)))
}

/// Evaluate a packed lower-triangular density matrix `phi^T P phi` on GPU.
pub(crate) fn eval_density_matrix_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    wf: &Wavefunction,
    lower_tri: &[f64],
    kind: FieldKind,
    spec: GridSpec,
    label: String,
    ctrl: Option<&EvalControl>,
) -> Result<Option<ScalarGrid>, String> {
    if lower_tri.len() != wf.nbf * (wf.nbf + 1) / 2 {
        return Err("Density matrix length mismatch".into());
    }
    let tri_f32: Vec<f32> = lower_tri.iter().map(|&v| v as f32).collect();
    let dummy_b = [0.0f32];
    let Some(data) = run_density_shader(
        device,
        queue,
        wf,
        spec,
        "cs_density_matrix",
        &tri_f32,
        &dummy_b,
        0,
        ctrl,
    )?
    else {
        return Ok(None);
    };

    // Validate 16 strided probes against CPU f64 density-matrix reference
    let [_, ny, nz] = spec.dims;
    let max_abs = data.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-3);
    let tol = (2e-4_f64 * max_abs as f64).max(1e-5);
    let total = data.len();
    let step = (total / 17).max(1);
    for p_idx in 0..16 {
        let idx = ((p_idx + 1) * step).min(total - 1);
        let i = idx / (ny * nz);
        let rem = idx % (ny * nz);
        let j = rem / nz;
        let k = rem % nz;
        let cpu_rho = eval_density_matrix_at_point(wf, lower_tri, voxel_bohr(&spec, i, j, k));
        let gpu_v = data[idx] as f64;
        if !gpu_v.is_finite() || (gpu_v - cpu_rho).abs() > tol {
            return Err(format!(
                "GPU density-matrix mismatch at ({i},{j},{k}): gpu={gpu_v:.6e}, cpu={cpu_rho:.6e}"
            ));
        }
    }

    Ok(Some(ScalarGrid::new(spec.origin, spec.axes, spec.dims, data, kind, label, false)))
}

#[allow(clippy::too_many_arguments)]
fn run_density_shader(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    wf: &Wavefunction,
    spec: GridSpec,
    entry_point: &str,
    data_a: &[f32],
    data_b: &[f32],
    meta_y: u32,
    ctrl: Option<&EvalControl>,
) -> Result<Option<Vec<f32>>, String> {
    let (gpu_shells, gpu_prims) = pack_wavefunction_shells(wf)?;
    let n_shells = wf.shells.len() as u32;

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("CMDView Density Compute BGL"),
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
        label: Some("CMDView Density Compute Layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("CMDView Density Compute Shader"),
        source: wgpu::ShaderSource::Wgsl(DENSITY_WGSL.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("CMDView Density Compute Pipeline"),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let shells_buf = create_storage_init(device, queue, slice_as_bytes(&gpu_shells), "Density Shells")?;
    let prims_buf = create_storage_init(device, queue, slice_as_bytes(&gpu_prims), "Density Prims")?;
    let buf_a = create_storage_init(
        device,
        queue,
        if data_a.is_empty() { slice_as_bytes(&[0.0f32]) } else { slice_as_bytes(data_a) },
        "Density Data A",
    )?;
    let buf_b = create_storage_init(
        device,
        queue,
        if data_b.is_empty() { slice_as_bytes(&[0.0f32]) } else { slice_as_bytes(data_b) },
        "Density Data B",
    )?;

    let [nx, ny, nz] = spec.dims;
    let slab_vox = (ny * nz).max(1);
    let max_bind_vox = (device.limits().max_storage_buffer_binding_size as usize / 4).max(slab_vox);
    // Smaller slabs for quadratic density work (<= 65k voxels per dispatch for < 50 ms TDR safety)
    let target_vox = 65_536usize.min(max_bind_vox);
    let max_slab_nx = (target_vox / slab_vox).clamp(1, nx);
    let max_slab_bytes = (max_slab_nx * slab_vox * 4) as u64;

    let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CMDView Density Uniform"),
        size: std::mem::size_of::<GridUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CMDView Density Slab Out"),
        size: max_slab_bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("CMDView Density Slab Staging"),
        size: max_slab_bytes.max(16),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("CMDView Density Compute BG"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: shells_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: prims_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: buf_b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: out_buf.as_entire_binding() },
        ],
    });

    if let Some(err) = block_on(scope.pop()) {
        return Err(format!("Density GPU compute validation error: {err}"));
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
            meta: [wf.nbf as u32, meta_y, 0, 0],
        };
        queue.write_buffer(&uniform_buf, 0, as_bytes(&u));

        let count = slab_nx * slab_vox;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("CMDView Density Slab Encoder"),
        });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("CMDView Density Slab Pass"),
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

    Ok(Some(data))
}
