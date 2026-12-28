//! GPU compute offload for volumetric orbitals, electron/spin densities, and electrostatic potential (ESP).
//! Each kernel honors `max_storage_buffer_binding_size`, chunks work for watchdog safety, reports progress
//! via `EvalControl`, and cross-checks a probe set against the CPU `f64` reference before returning.

pub(crate) mod density;
pub(crate) mod esp;
pub(crate) mod orbitals;

use crate::chem::basis::{ShellConvention, Wavefunction};
use crate::chem::orbital_eval::GridSpec;
use crate::gpu::bytes::PodBytes;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GridUniform {
    pub(crate) origin_slab: [f32; 4],
    pub(crate) ax0: [f32; 4],
    pub(crate) ax1: [f32; 4],
    pub(crate) ax2: [f32; 4],
    pub(crate) dims: [u32; 4],
    pub(crate) meta: [u32; 4],
}

unsafe impl PodBytes for GridUniform {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GpuShell {
    pub(crate) center_cutoff: [f32; 4],
    pub(crate) meta: [u32; 4],
}

unsafe impl PodBytes for GpuShell {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GpuPrim {
    pub(crate) alpha: f32,
    pub(crate) coef: f32,
}

unsafe impl PodBytes for GpuPrim {}

/// Pack all wavefunction shells & Gaussian primitives into GPU storage arrays.
/// Supports pure spherical shells up to `i` (`l <= 6`) and Cartesian shells up to `g` (`l <= 4`).
pub(crate) fn pack_wavefunction_shells(wf: &Wavefunction) -> Result<(Vec<GpuShell>, Vec<GpuPrim>), String> {
    let mut gpu_shells = Vec::with_capacity(wf.shells.len());
    let mut gpu_prims = Vec::new();
    let mut bf_off = 0u32;

    for sh in &wf.shells {
        if sh.l > 6 || (sh.l >= 5 && !sh.pure) {
            return Err(format!(
                "Unsupported shell (l={}, pure={}) for GPU compute",
                sh.l, sh.pure
            ));
        }
        let prim_start = gpu_prims.len() as u32;
        for (&a, &c) in sh.exps.iter().zip(&sh.norm_coefs) {
            gpu_prims.push(GpuPrim {
                alpha: a as f32,
                coef: c as f32,
            });
        }
        let prim_count = sh.exps.len() as u32;
        let conv_code = match sh.convention {
            ShellConvention::Fchk => 0u32,
            ShellConvention::MoldenStandard => 1u32,
            ShellConvention::MoldenFlipFg => 2u32,
        };
        let packed_flags = (sh.l as u32 & 7) | (u32::from(sh.pure) << 3) | ((conv_code & 3) << 4);
        gpu_shells.push(GpuShell {
            center_cutoff: [
                sh.center[0] as f32,
                sh.center[1] as f32,
                sh.center[2] as f32,
                sh.cutoff_r2 as f32,
            ],
            meta: [prim_start, prim_count, bf_off, packed_flags],
        });
        bf_off += sh.nbf() as u32;
    }

    if gpu_shells.is_empty() {
        gpu_shells.push(GpuShell {
            center_cutoff: [0.0; 4],
            meta: [0; 4],
        });
    }
    if gpu_prims.is_empty() {
        gpu_prims.push(GpuPrim { alpha: 1.0, coef: 0.0 });
    }
    Ok((gpu_shells, gpu_prims))
}

pub(crate) fn voxel_bohr(spec: &GridSpec, i: usize, j: usize, k: usize) -> [f64; 3] {
    let fi = i as f64;
    let fj = j as f64;
    let fk = k as f64;
    [
        spec.origin[0] + fi * spec.axes[0][0] + fj * spec.axes[1][0] + fk * spec.axes[2][0],
        spec.origin[1] + fi * spec.axes[0][1] + fj * spec.axes[1][1] + fk * spec.axes[2][1],
        spec.origin[2] + fi * spec.axes[0][2] + fj * spec.axes[1][2] + fk * spec.axes[2][2],
    ]
}

pub(crate) fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn create_storage_init(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bytes: &[u8],
    label: &str,
) -> Result<wgpu::Buffer, String> {
    let max_bind = device.limits().max_storage_buffer_binding_size as u64;
    let size = (bytes.len() as u64).max(16);
    if size > max_bind {
        return Err(format!("{label} size {size} exceeds max_storage_buffer_binding_size ({max_bind})"));
    }
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buf, 0, bytes);
    }
    Ok(buf)
}

pub(crate) fn readback_f32_buffer(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<f32>, String> {
    let byte_len = (count * 4) as u64;
    let slice = staging.slice(..byte_len);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| format!("GPU compute readback channel failed: {e}"))?
        .map_err(|e| format!("GPU compute buffer map failed: {e}"))?;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format!("GPU compute get_mapped_range failed: {e}"))?;
    let mut out = Vec::with_capacity(count);
    for chunk in mapped.chunks_exact(4) {
        out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    drop(mapped);
    staging.unmap();
    Ok(out)
}
