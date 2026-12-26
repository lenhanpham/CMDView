//! Render pipelines for ray-cast sphere impostors, cylinder/cone impostors, and GPU axes triad.

use crate::gpu::block_on::block_on;
use crate::render::gpu::buffers::{AtomGpu, CylinderGpu};

pub(crate) const SPHERE_WGSL: &str = include_str!("../shaders/sphere.wgsl");
pub(crate) const CYLINDER_WGSL: &str = include_str!("../shaders/cylinder.wgsl");
pub(crate) const AXES_WGSL: &str = include_str!("../shaders/axes.wgsl");

pub(crate) struct ImpostorPipelines {
    pub(crate) sphere: wgpu::RenderPipeline,
    pub(crate) cylinder: wgpu::RenderPipeline,
    pub(crate) axes: wgpu::RenderPipeline,
}

impl ImpostorPipelines {
    pub(crate) fn new(
        device: &wgpu::Device,
        camera_bgl: &wgpu::BindGroupLayout,
        scene_format: wgpu::TextureFormat,
        axes_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CMDView Impostor Pipeline Layout"),
            bind_group_layouts: &[Some(camera_bgl)],
            immediate_size: 0,
        });

        let sphere_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CMDView Sphere Shader"),
            source: wgpu::ShaderSource::Wgsl(SPHERE_WGSL.into()),
        });
        let cylinder_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CMDView Cylinder Shader"),
            source: wgpu::ShaderSource::Wgsl(CYLINDER_WGSL.into()),
        });
        let axes_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CMDView Axes Shader"),
            source: wgpu::ShaderSource::Wgsl(AXES_WGSL.into()),
        });

        let depth_state = Some(wgpu::DepthStencilState {
            format: depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        let sphere = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView Sphere Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &sphere_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(AtomGpu::LAYOUT)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sphere_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: scene_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: depth_state.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let cylinder = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView Cylinder Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &cylinder_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(CylinderGpu::LAYOUT)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &cylinder_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: scene_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: depth_state.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let axes = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView Axes Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &axes_shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &axes_shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: axes_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        if let Some(err) = block_on(scope.pop()) {
            return Err(format!("Impostor pipeline validation failed: {err}"));
        }

        Ok(Self {
            sphere,
            cylinder,
            axes,
        })
    }
}
