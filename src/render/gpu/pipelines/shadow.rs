//! Depth-only orthographic shadow-map pipeline for ray-cast sphere and cylinder impostors.

use crate::gpu::block_on::block_on;
use crate::gpu::bytes::{as_bytes, PodBytes};
use crate::render::gpu::buffers::{AtomGpu, CylinderGpu, GpuSurfaceMesh, SurfaceVertexGpu};

pub(crate) const SHADOW_WGSL: &str = include_str!("../shaders/shadow.wgsl");

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ShadowCameraUniform {
    pub(crate) light_row0: [f32; 4],
    pub(crate) light_row1: [f32; 4],
    pub(crate) light_row2: [f32; 4],
    pub(crate) params: [f32; 4],
}

unsafe impl PodBytes for ShadowCameraUniform {}

pub(crate) struct ShadowPass {
    sphere_pipe: wgpu::RenderPipeline,
    cyl_pipe: wgpu::RenderPipeline,
    mesh_pipe: wgpu::RenderPipeline,
    cam_buf: wgpu::Buffer,
    cam_bg: wgpu::BindGroup,
    pub(crate) shadow_tex: wgpu::Texture,
    pub(crate) shadow_view: wgpu::TextureView,
    pub(crate) shadow_sampler: wgpu::Sampler,
    pub(crate) map_size: u32,
}

impl ShadowPass {
    pub(crate) fn new(device: &wgpu::Device, initial_size: u32) -> Result<Self, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let map_size = initial_size.clamp(1, 4096);

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CMDView Shadow Cam BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView Shadow Cam Uniform"),
            size: std::mem::size_of::<ShadowCameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CMDView Shadow Cam BG"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cam_buf.as_entire_binding(),
            }],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CMDView Shadow Pipeline Layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CMDView Shadow Shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_WGSL.into()),
        });

        let depth_state = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 1.5,
                clamp: 0.0,
            },
        });

        let sphere_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView Shadow Sphere Pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sphere"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(AtomGpu::LAYOUT)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sphere"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_state.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let cyl_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView Shadow Cylinder Pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_cylinder"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(CylinderGpu::LAYOUT)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_cylinder"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_state.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let mesh_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView Shadow Surface Pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_surface"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(SurfaceVertexGpu::LAYOUT)],
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth_state,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let (shadow_tex, shadow_view) = create_shadow_tex(device, map_size);
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("CMDView Shadow Compare Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        if let Some(err) = block_on(scope.pop()) {
            return Err(format!("Shadow pipeline validation failed: {err}"));
        }

        Ok(Self {
            sphere_pipe,
            cyl_pipe,
            mesh_pipe,
            cam_buf,
            cam_bg,
            shadow_tex,
            shadow_view,
            shadow_sampler,
            map_size,
        })
    }

    /// Resize the shadow map if quality changed. Returns `true` if the texture view changed (caller should rebind).
    pub(crate) fn ensure_size(&mut self, device: &wgpu::Device, target_size: u32) -> bool {
        let sz = target_size.clamp(1, 4096);
        if self.map_size == sz {
            return false;
        }
        let (tex, view) = create_shadow_tex(device, sz);
        self.shadow_tex = tex;
        self.shadow_view = view;
        self.map_size = sz;
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        uniform: &ShadowCameraUniform,
        atom_buf: Option<&wgpu::Buffer>,
        atom_count: u32,
        cyl_buf: Option<&wgpu::Buffer>,
        cyl_count: u32,
        surfaces: &[GpuSurfaceMesh],
    ) {
        queue.write_buffer(&self.cam_buf, 0, as_bytes(uniform));
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("CMDView Shadow Map Pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.shadow_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if atom_count > 0 {
            if let Some(ab) = atom_buf {
                rpass.set_pipeline(&self.sphere_pipe);
                rpass.set_bind_group(0, &self.cam_bg, &[]);
                rpass.set_vertex_buffer(0, ab.slice(..));
                rpass.draw(0..6, 0..atom_count);
            }
        }
        if cyl_count > 0 {
            if let Some(cb) = cyl_buf {
                rpass.set_pipeline(&self.cyl_pipe);
                rpass.set_bind_group(0, &self.cam_bg, &[]);
                rpass.set_vertex_buffer(0, cb.slice(..));
                rpass.draw(0..6, 0..cyl_count);
            }
        }
        // Opaque volumetric surfaces also cast soft shadows onto atoms, bonds, and other lobes
        let mut bound_mesh = false;
        for m in surfaces {
            if !m.wireframe && !m.dots && m.material.opacity >= 0.995 && m.tri_index_count > 0 {
                if !bound_mesh {
                    rpass.set_pipeline(&self.mesh_pipe);
                    rpass.set_bind_group(0, &self.cam_bg, &[]);
                    bound_mesh = true;
                }
                rpass.set_vertex_buffer(0, m.vbuf.slice(..));
                rpass.set_index_buffer(m.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..m.tri_index_count, 0, 0..1);
            }
        }
    }
}

fn create_shadow_tex(device: &wgpu::Device, size: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("CMDView Shadow Depth32Float"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}
