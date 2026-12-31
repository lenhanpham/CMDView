//! Watchdog-safe tiled WGSL compute path tracer (small < 50 ms batches across `about_to_wait` ticks).

use crate::gpu::block_on::block_on;
use crate::gpu::bytes::{as_bytes, slice_as_bytes, PodBytes};
use crate::render::camera::Projection;
use crate::render::gpu::buffers::{unpack_rgb, MaterialGpu};
use crate::render::material::{LightPreset, MaterialPreset};
use crate::render::raytrace::bvh::{
    BvhNode, PrimRef, RtCylinder, RtScene, RtSphere, RtSurfaceMat, RtTriangle, MAX_RT_SURFACE_MATS,
};
use crate::render::raytrace::cpu_tracer::resolve_pathtrace_pixel;
use crate::render::raytrace::PathTraceConfig;

pub(crate) const TRACE_WGSL: &str = include_str!("shaders/trace.wgsl");

const TILE_DIM: u32 = 256;
const SAMPLES_PER_BATCH: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy)]
struct PathTraceUniform {
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_fwd: [f32; 4],
    dims_tile: [u32; 4],
    tile_samp: [u32; 4],
    flags_bounces: [u32; 4],
    dof_exp: [f32; 4],
    bg0: [f32; 4],
    bg1: [f32; 4],
    light_dir: [[f32; 4]; 4],
    light_col: [[f32; 4]; 4],
    ambient_sky: [f32; 4],
    ambient_ground: [f32; 4],
    mats: [MaterialGpu; 20],
    surf_mats: [RtSurfaceMat; MAX_RT_SURFACE_MATS],
}

unsafe impl PodBytes for PathTraceUniform {}

/// Stateful GPU compute path-tracing job stepped incrementally so the UI stays responsive and TDR never triggers.
pub(crate) struct GpuPathTraceJob {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    uniform_buf: wgpu::Buffer,
    accum_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    base_uniform: PathTraceUniform,
    cfg: PathTraceConfig,
    tiles: Vec<(u32, u32, u32, u32)>,
    tile_idx: usize,
    sample_cur: u32,
    batches_done: usize,
    batches_total: usize,
    output: Vec<[f32; 4]>,
}

impl GpuPathTraceJob {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &RtScene,
        cfg: PathTraceConfig,
    ) -> Result<Self, String> {
        let scope_val = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let scope_int = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let scope_oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CMDView PathTrace BGL"),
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
                storage_ro(1),
                storage_ro(2),
                storage_ro(3),
                storage_ro(4),
                storage_ro(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CMDView PathTrace Layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = crate::gpu::with_shader_compile_lock(|| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("CMDView PathTrace Shader"),
                source: wgpu::ShaderSource::Wgsl(TRACE_WGSL.into()),
            });

            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("CMDView PathTrace Pipeline"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("cs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        });

        // Ensure every storage buffer is non-empty (WGSL requires >= 1 element binding)
        let dummy_node = [BvhNode { bmin: [0.0; 3], left_or_first: 0, bmax: [0.0; 3], count: 0 }];
        let dummy_prim = [PrimRef { kind: 0, index: 0 }];
        let dummy_sph = [RtSphere { pos: [0.0; 3], radius: 0.1, color: [1.0; 3], mat_id: 0 }];
        let dummy_cyl = [RtCylinder { a: [0.0; 3], radius: 0.1, b: [0.0, 0.0, 0.1], mat_id: 0, color_a: [1.0; 3], flags: 0, color_b: [1.0; 3], _pad: 0.0 }];
        let dummy_tri = [RtTriangle { v0_op: [0.0; 4], v1_mat: [0.0; 4], v2_pad: [0.0; 4], n0_r: [0.0; 4], n1_g: [0.0; 4], n2_b: [0.0; 4] }];

        let bvh_buf = make_storage(device, if scene.nodes.is_empty() { slice_as_bytes(&dummy_node) } else { slice_as_bytes(&scene.nodes) }, "PT BVH")?;
        let prim_buf = make_storage(device, if scene.prims.is_empty() { slice_as_bytes(&dummy_prim) } else { slice_as_bytes(&scene.prims) }, "PT Prims")?;
        let sph_buf = make_storage(device, if scene.spheres.is_empty() { slice_as_bytes(&dummy_sph) } else { slice_as_bytes(&scene.spheres) }, "PT Spheres")?;
        let cyl_buf = make_storage(device, if scene.cylinders.is_empty() { slice_as_bytes(&dummy_cyl) } else { slice_as_bytes(&scene.cylinders) }, "PT Cylinders")?;
        let tri_buf = make_storage(device, if scene.triangles.is_empty() { slice_as_bytes(&dummy_tri) } else { slice_as_bytes(&scene.triangles) }, "PT Triangles")?;

        let max_tile_px = (TILE_DIM * TILE_DIM) as u64;
        let accum_size = max_tile_px * 32; // 2 x vec4<f32> per pixel: (pbr_hdr, pbr_w) + (surf_srgb, bg_w)
        let accum_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView PT Tile Accum"),
            size: accum_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView PT Tile Staging"),
            size: accum_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let uniform_size = (std::mem::size_of::<PathTraceUniform>() as u64).next_multiple_of(256);
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView PT Uniform"),
            size: uniform_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CMDView PathTrace BG"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bvh_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: prim_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: sph_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: cyl_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: tri_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: accum_buf.as_entire_binding() },
            ],
        });

        let err_oom = block_on(scope_oom.pop());
        let err_int = block_on(scope_int.pop());
        let err_val = block_on(scope_val.pop());
        if let Some(err) = err_val.or(err_int).or(err_oom) {
            return Err(format!("GPU path tracer pipeline error: {err}"));
        }
        let _ = queue;

        let mut tiles = Vec::new();
        let mut ty = 0u32;
        while ty < cfg.height {
            let th = TILE_DIM.min(cfg.height - ty);
            let mut tx = 0u32;
            while tx < cfg.width {
                let tw = TILE_DIM.min(cfg.width - tx);
                tiles.push((tx, ty, tw, th));
                tx += TILE_DIM;
            }
            ty += TILE_DIM;
        }
        let batches_per_tile = cfg.samples.max(1).div_ceil(SAMPLES_PER_BATCH) as usize;
        let batches_total = (tiles.len() * batches_per_tile).max(1);
        let base_uniform = build_pt_uniform(&cfg, scene.prims.len() as u32, &scene.surface_mats);

        Ok(Self {
            pipeline,
            bind_group,
            uniform_buf,
            accum_buf,
            staging_buf,
            base_uniform,
            cfg,
            tiles,
            tile_idx: 0,
            sample_cur: 0,
            batches_done: 0,
            batches_total,
            output: vec![[0.0; 4]; (cfg.width * cfg.height) as usize],
        })
    }

    pub(crate) fn progress(&self) -> (usize, usize) {
        (self.batches_done, self.batches_total)
    }

    pub(crate) fn is_done(&self) -> bool {
        self.tile_idx >= self.tiles.len()
    }

    /// Dispatch one watchdog-safe batch (4 samples of the current 256x256 tile).
    pub(crate) fn step(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), String> {
        if self.is_done() {
            return Ok(());
        }
        let scope_val = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let scope_int = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let scope_oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

        let (tx, ty, tw, th) = self.tiles[self.tile_idx];
        let total_spp = self.cfg.samples.max(1);
        let batch_n = SAMPLES_PER_BATCH.min(total_spp - self.sample_cur);

        let mut u = self.base_uniform;
        u.dims_tile = [self.cfg.width, self.cfg.height, tx, ty];
        u.tile_samp = [tw, th, self.sample_cur, batch_n];
        queue.write_buffer(&self.uniform_buf, 0, as_bytes(&u));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("CMDView PT Batch Encoder"),
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("CMDView PT Compute Pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &self.bind_group, &[]);
            cpass.dispatch_workgroups(tw.div_ceil(8), th.div_ceil(8), 1);
        }

        self.sample_cur += batch_n;
        self.batches_done += 1;
        let finished_tile = self.sample_cur >= total_spp;
        let copy_bytes = (tw as u64) * (th as u64) * 32;
        if finished_tile {
            encoder.copy_buffer_to_buffer(&self.accum_buf, 0, &self.staging_buf, 0, copy_bytes);
        }
        queue.submit(std::iter::once(encoder.finish()));

        let err_oom = block_on(scope_oom.pop());
        let err_int = block_on(scope_int.pop());
        let err_val = block_on(scope_val.pop());
        if let Some(err) = err_val.or(err_int).or(err_oom) {
            return Err(format!("GPU path tracer step error: {err}"));
        }

        if finished_tile {
            let slice = self.staging_buf.slice(..copy_bytes);
            let (s_tx, s_rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = s_tx.send(res);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            s_rx.recv()
                .map_err(|e| format!("PT readback channel failed: {e}"))?
                .map_err(|e| format!("PT map failed: {e}"))?;

            let mapped = slice
                .get_mapped_range()
                .map_err(|e| format!("PT get_mapped_range failed: {e}"))?;
            let inv_spp = 1.0 / total_spp as f32;
            let exposure = self.cfg.look.exposure.max(0.05);
            let full_w = self.cfg.width as usize;
            let wf = self.cfg.width.max(1) as f32;
            let hf = self.cfg.height.max(1) as f32;
            let rd_f32 = |o: usize| -> f32 {
                let v = f32::from_le_bytes(mapped[o..o + 4].try_into().unwrap());
                if v.is_finite() { v.max(0.0) } else { 0.0 }
            };

            for ly in 0..th {
                for lx in 0..tw {
                    let off = ((ly * tw + lx) * 32) as usize;
                    let avg_pbr_hdr = [
                        rd_f32(off) * inv_spp,
                        rd_f32(off + 4) * inv_spp,
                        rd_f32(off + 8) * inv_spp,
                    ];
                    let avg_pbr_w = (rd_f32(off + 12) * inv_spp).clamp(0.0, 1.0);
                    let avg_surf_srgb = [
                        rd_f32(off + 16) * inv_spp,
                        rd_f32(off + 20) * inv_spp,
                        rd_f32(off + 24) * inv_spp,
                    ];
                    let avg_bg_w = (rd_f32(off + 28) * inv_spp).clamp(0.0, 1.0);
                    let gx = tx + lx;
                    let gy = ty + ly;
                    let center_uv = [(gx as f32 + 0.5) / wf, (gy as f32 + 0.5) / hf];
                    let dst = gy as usize * full_w + gx as usize;
                    self.output[dst] = resolve_pathtrace_pixel(
                        avg_pbr_hdr,
                        avg_pbr_w,
                        avg_surf_srgb,
                        avg_bg_w,
                        exposure,
                        self.cfg.look.background,
                        center_uv,
                        self.cfg.transparent_bg,
                    );
                }
            }
            drop(mapped);
            self.staging_buf.unmap();
            self.tile_idx += 1;
            self.sample_cur = 0;
        } else {
            // Retire each batch cleanly before the next `uniform_buf` write so software DX12 (WARP)
            // never races `write_buffer` or UAV accumulation across consecutive submits.
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }

        Ok(())
    }

    pub(crate) fn take_output(self) -> Vec<[f32; 4]> {
        self.output
    }
}

fn build_pt_uniform(
    cfg: &PathTraceConfig,
    num_prims: u32,
    scene_surf_mats: &[RtSurfaceMat],
) -> PathTraceUniform {
    let r = cfg.camera.rot;
    let (k_ortho, pan_x, pan_y) = cfg.camera.ortho_params();
    let (is_persp, cam_dist) = match cfg.camera.projection {
        Projection::Orthographic => (0u32, (cfg.camera.size * 3.5).max(30.0)),
        Projection::Perspective { fov_y_deg } => {
            let half_fov = (fov_y_deg.clamp(5.0, 120.0) * 0.5).to_radians();
            let dist = (cfg.camera.size / cfg.camera.zoom.max(1e-4)) / half_fov.tan().max(1e-4);
            (1u32, dist)
        }
    };

    let rig = cfg.look.build_light_rig();
    let mut light_dir = [[0.0f32; 4]; 4];
    let mut light_col = [[0.0f32; 4]; 4];
    for (i, l) in rig.lights.iter().enumerate() {
        let d = if cfg.look.camera_fixed_lights {
            let v = l.dir;
            let w = [
                r[0][0] * v[0] + r[1][0] * v[1] + r[2][0] * v[2],
                r[0][1] * v[0] + r[1][1] * v[1] + r[2][1] * v[2],
                r[0][2] * v[0] + r[1][2] * v[1] + r[2][2] * v[2],
            ];
            let wl = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt().max(1e-6);
            [w[0] / wl, w[1] / wl, w[2] / wl]
        } else {
            l.dir
        };
        light_dir[i] = [d[0], d[1], d[2], 0.0];
        light_col[i] = [l.color[0], l.color[1], l.color[2], l.intensity];
    }

    let bg0 = unpack_rgb(cfg.look.background.primary_rgb());
    let bg1 = unpack_rgb(cfg.look.background.secondary_rgb());

    let mut mats = [MaterialGpu {
        p0: [0.0; 4],
        p1: [0.0; 4],
        p2: [0.0; 4],
        p3: [0.0; 4],
        p4: [0.0; 4],
    }; 20];
    for (i, &preset) in MaterialPreset::ALL.iter().enumerate() {
        let p = preset.params();
        mats[i] = MaterialGpu {
            p0: [p.metallic, p.roughness, p.clearcoat, p.sheen],
            p1: [p.transmission, p.ior, p.anisotropy, p.iridescence],
            p2: [p.wrap_diffuse, p.pattern_scale, p.pattern as f32, p.cel_bands as f32],
            p3: [p.tint_rgb[0], p.tint_rgb[1], p.tint_rgb[2], p.use_tint as f32],
            p4: [p.unlit as f32, 0.0, 0.0, 0.0],
        };
    }

    let mut surf_mats = [RtSurfaceMat::default(); MAX_RT_SURFACE_MATS];
    for (i, &sm) in scene_surf_mats.iter().take(MAX_RT_SURFACE_MATS).enumerate() {
        surf_mats[i] = sm;
    }
    let use_pbr = cfg.look.uses_pbr();
    let surface_use_rig = use_pbr && cfg.look.surface_uses_pbr_lighting();
    let cam_fixed = cfg.look.camera_fixed_lights;
    let cast_shadows = cfg.look.shadows || cfg.look.light_preset != LightPreset::Headlight;
    let mode_flags = (cfg.look.background.mode_code() & 0xff)
        | (u32::from(surface_use_rig) << 8)
        | (u32::from(use_pbr) << 9)
        | (u32::from(cam_fixed) << 10)
        | (u32::from(cast_shadows) << 11)
        | (u32::from(cfg.look.ambient_occlusion) << 12);

    PathTraceUniform {
        cam_right: [r[0][0], r[0][1], r[0][2], k_ortho],
        cam_up: [r[1][0], r[1][1], r[1][2], pan_x],
        cam_fwd: [r[2][0], r[2][1], r[2][2], pan_y],
        dims_tile: [cfg.width, cfg.height, 0, 0],
        tile_samp: [0, 0, 0, 0],
        flags_bounces: [
            cfg.max_bounces.clamp(1, 6),
            is_persp,
            u32::from(cfg.transparent_bg),
            mode_flags,
        ],
        dof_exp: [cam_dist, cfg.dof_aperture, cfg.dof_focus_dist, cfg.look.exposure],
        bg0: [bg0[0], bg0[1], bg0[2], cfg.look.shadow_softness],
        bg1: [bg1[0], bg1[1], bg1[2], num_prims as f32],
        light_dir,
        light_col,
        ambient_sky: [rig.ambient_sky[0], rig.ambient_sky[1], rig.ambient_sky[2], rig.ambient_strength],
        ambient_ground: [rig.ambient_ground[0], rig.ambient_ground[1], rig.ambient_ground[2], rig.env_strength],
        mats,
        surf_mats,
    }
}

fn storage_ro(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_storage(device: &wgpu::Device, bytes: &[u8], label: &str) -> Result<wgpu::Buffer, String> {
    let size = (bytes.len() as u64).max(16).next_multiple_of(4);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: true,
    });
    if !bytes.is_empty() {
        let mut view = buf
            .slice(..bytes.len() as u64)
            .get_mapped_range_mut()
            .map_err(|e| format!("{label} initial map failed: {e}"))?;
        view.copy_from_slice(bytes);
    }
    buf.unmap();
    Ok(buf)
}
