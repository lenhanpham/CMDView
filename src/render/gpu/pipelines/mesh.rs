//! Volumetric surface pipelines (opaque, FrontLayer depth-peel, WBOIT AllLayers, wireframe, and outlines).

use crate::gpu::block_on::block_on;
use crate::gpu::bytes::{as_bytes, PodBytes};
use crate::gpu::probe::GpuTier;
use crate::render::gpu::buffers::{SurfaceMatUniform, SurfaceVertexGpu};

pub(crate) const MESH_WGSL: &str = include_str!("../shaders/mesh.wgsl");
pub(crate) const OIT_RESOLVE_WGSL: &str = include_str!("../shaders/oit_resolve.wgsl");
pub(crate) const OUTLINE_WGSL: &str = include_str!("../shaders/outline.wgsl");

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OutlineUniform {
    pub(crate) params: [f32; 4],
    pub(crate) specs: [[f32; 4]; 16],
}

unsafe impl PodBytes for OutlineUniform {}

pub(crate) struct SurfacePipelines {
    pub(crate) opaque: wgpu::RenderPipeline,
    pub(crate) front_depth_prepass: wgpu::RenderPipeline,
    pub(crate) front_color: wgpu::RenderPipeline,
    pub(crate) oit_accum: wgpu::RenderPipeline,
    pub(crate) oit_resolve: wgpu::RenderPipeline,
    pub(crate) wireframe: wgpu::RenderPipeline,
    pub(crate) outline: wgpu::RenderPipeline,
    pub(crate) mat_bgl: wgpu::BindGroupLayout,
    pub(crate) oit_resolve_bgl: wgpu::BindGroupLayout,
    pub(crate) outline_bgl: wgpu::BindGroupLayout,
    pub(crate) nearest_sampler: wgpu::Sampler,
    pub(crate) oit_accum_format: wgpu::TextureFormat,
    /// Dynamic material uniform buffer slot pool (reused each frame, up to 32 active surface lobes).
    pub(crate) mat_bufs: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
    pub(crate) outline_buf: wgpu::Buffer,
}

impl SurfacePipelines {
    pub(crate) fn new(
        device: &wgpu::Device,
        camera_bgl: &wgpu::BindGroupLayout,
        target_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        tier: GpuTier,
    ) -> Result<Self, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let oit_accum_format = match tier {
            GpuTier::TierA => wgpu::TextureFormat::Rgba16Float,
            GpuTier::TierB => wgpu::TextureFormat::Rgba8Unorm,
        };

        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CMDView Surface Mat BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CMDView Surface Pipeline Layout"),
            bind_group_layouts: &[Some(camera_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });

        let mesh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CMDView Surface Shader"),
            source: wgpu::ShaderSource::Wgsl(MESH_WGSL.into()),
        });

        let vstate = |module| wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(SurfaceVertexGpu::LAYOUT)],
        };

        // 1. Opaque surface pass -> color target + Rgba8Unorm id/depth target
        let opaque = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView Surface Opaque Pipeline"),
            layout: Some(&mesh_layout),
            vertex: vstate(&mesh_shader),
            fragment: Some(wgpu::FragmentState {
                module: &mesh_shader,
                entry_point: Some("fs_opaque"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 2a. FrontLayer depth prepass (writes nearest transparent depth behind/in-front of opaque)
        let front_depth_prepass = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView FrontLayer Depth Prepass"),
            layout: Some(&mesh_layout),
            vertex: vstate(&mesh_shader),
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 2b. FrontLayer color pass (only nearest fragment matching prepass depth writes premultiplied alpha + id/depth)
        let front_color = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView FrontLayer Color Pipeline"),
            layout: Some(&mesh_layout),
            vertex: vstate(&mesh_shader),
            fragment: Some(wgpu::FragmentState {
                module: &mesh_shader,
                entry_point: Some("fs_front_layer"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Equal),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 3a. AllLayers WBOIT accumulation pass (no depth writes, tested against opaque depth)
        let oit_accum = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView WBOIT Accum Pipeline"),
            layout: Some(&mesh_layout),
            vertex: vstate(&mesh_shader),
            fragment: Some(wgpu::FragmentState {
                module: &mesh_shader,
                entry_point: Some("fs_oit_all"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: oit_accum_format,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R8Unorm,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::Zero,
                                dst_factor: wgpu::BlendFactor::OneMinusSrc,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent::REPLACE,
                        }),
                        write_mask: wgpu::ColorWrites::RED,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 3b. WBOIT fullscreen resolve pass
        let oit_resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CMDView OIT Resolve BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });
        let oit_resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CMDView OIT Resolve Layout"),
            bind_group_layouts: &[Some(&oit_resolve_bgl)],
            immediate_size: 0,
        });
        let oit_resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CMDView OIT Resolve Shader"),
            source: wgpu::ShaderSource::Wgsl(OIT_RESOLVE_WGSL.into()),
        });
        let oit_resolve = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView OIT Resolve Pipeline"),
            layout: Some(&oit_resolve_layout),
            vertex: wgpu::VertexState {
                module: &oit_resolve_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &oit_resolve_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 4. Wireframe pass (quad-perimeter edges, depth-tested)
        let wireframe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView Surface Wireframe Pipeline"),
            layout: Some(&mesh_layout),
            vertex: vstate(&mesh_shader),
            fragment: Some(wgpu::FragmentState {
                module: &mesh_shader,
                entry_point: Some("fs_wireframe"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 5. Screen-space outline pass
        let outline_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CMDView Outline BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let outline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CMDView Outline Pipeline Layout"),
            bind_group_layouts: &[Some(&outline_bgl)],
            immediate_size: 0,
        });
        let outline_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CMDView Outline Shader"),
            source: wgpu::ShaderSource::Wgsl(OUTLINE_WGSL.into()),
        });
        let outline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView Outline Pipeline"),
            layout: Some(&outline_layout),
            vertex: wgpu::VertexState {
                module: &outline_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &outline_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("CMDView NonFiltering Nearest Sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let outline_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView Outline Uniform"),
            size: std::mem::size_of::<OutlineUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        if let Some(err) = block_on(scope.pop()) {
            return Err(format!("Surface pipeline validation failed: {err}"));
        }

        Ok(Self {
            opaque,
            front_depth_prepass,
            front_color,
            oit_accum,
            oit_resolve,
            wireframe,
            outline,
            mat_bgl,
            oit_resolve_bgl,
            outline_bgl,
            nearest_sampler,
            oit_accum_format,
            mat_bufs: Vec::new(),
            outline_buf,
        })
    }

    pub(crate) fn ensure_mat_slots(&mut self, device: &wgpu::Device, count: usize) {
        while self.mat_bufs.len() < count {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("CMDView Surface Mat Uniform"),
                size: std::mem::size_of::<SurfaceMatUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("CMDView Surface Mat BG"),
                layout: &self.mat_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            self.mat_bufs.push((buf, bg));
        }
    }

    pub(crate) fn write_mat_slot(
        &self,
        queue: &wgpu::Queue,
        slot: usize,
        uniform: &SurfaceMatUniform,
    ) {
        queue.write_buffer(&self.mat_bufs[slot].0, 0, as_bytes(uniform));
    }
}
