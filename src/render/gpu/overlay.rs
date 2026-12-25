//! GPU UI overlay compositor using exact black/white alpha recovery over existing CPU 2D widgets.

use crate::gpu::block_on::block_on;
use crate::gpu::bytes::{as_bytes, PodBytes};
use crate::render::{Buffers, Canvas};

/// WGSL source for the overlay composite shader (exposed for offline `naga` validation tests).
pub(crate) const OVERLAY_WGSL: &str = include_str!("shaders/overlay.wgsl");

#[repr(C)]
#[derive(Clone, Copy)]
struct OverlayUniform {
    srgb_output: u32,
    _pad: [u32; 3],
}

unsafe impl PodBytes for OverlayUniform {}

/// Recover exact premultiplied RGBA8 bytes from two CPU 2D renders onto black (`0x000000`) and white (`0xffffff`).
pub(crate) fn recover_premultiplied_rgba(black: &[u32], white: &[u32], out_rgba: &mut [u8]) {
    debug_assert_eq!(black.len(), white.len());
    debug_assert_eq!(out_rgba.len(), black.len() * 4);
    for (i, (&b, &w)) in black.iter().zip(white).enumerate() {
        let base = i * 4;
        if b == 0 && w == 0x00ff_ffff {
            out_rgba[base] = 0;
            out_rgba[base + 1] = 0;
            out_rgba[base + 2] = 0;
            out_rgba[base + 3] = 0;
            continue;
        }
        let br = (b >> 16) & 255;
        let bg = (b >> 8) & 255;
        let bb = b & 255;
        let wr = (w >> 16) & 255;
        let wg = (w >> 8) & 255;
        let wb = w & 255;
        let ar = 255u32.saturating_sub(wr.saturating_sub(br));
        let ag = 255u32.saturating_sub(wg.saturating_sub(bg));
        let ab = 255u32.saturating_sub(wb.saturating_sub(bb));
        let a = ((ar + ag + ab + 1) / 3).min(255);
        out_rgba[base] = br.min(a) as u8;
        out_rgba[base + 1] = bg.min(a) as u8;
        out_rgba[base + 2] = bb.min(a) as u8;
        out_rgba[base + 3] = a as u8;
    }
}

/// Manages the cached RGBA8 overlay texture and fullscreen compositing pipeline.
pub(crate) struct OverlayCompositor {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
    texture: Option<wgpu::Texture>,
    bind_group: Option<wgpu::BindGroup>,
    tex_size: (u32, u32),
    black_px: Vec<u32>,
    white_px: Vec<u32>,
    rgba_buf: Vec<u8>,
    dummy_buf: Buffers,
}

impl OverlayCompositor {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CMDView Overlay Shader"),
            source: wgpu::ShaderSource::Wgsl(OVERLAY_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CMDView Overlay BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CMDView Overlay Pipeline Layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView Overlay Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("CMDView Overlay Sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let uniform = OverlayUniform {
            srgb_output: u32::from(target_format.has_srgb_suffix()),
            _pad: [0; 3],
        };
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView Overlay Uniform"),
            size: std::mem::size_of::<OverlayUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buf, 0, as_bytes(&uniform));

        if let Some(err) = block_on(scope.pop()) {
            return Err(format!("Overlay pipeline validation failed: {err}"));
        }

        Ok(Self {
            pipeline,
            bind_group_layout,
            sampler,
            uniform_buf,
            texture: None,
            bind_group: None,
            tex_size: (0, 0),
            black_px: Vec::new(),
            white_px: Vec::new(),
            rgba_buf: Vec::new(),
            dummy_buf: Buffers::default(),
        })
    }

    /// Re-rasterize and upload the UI overlay texture only when dirty or resized.
    pub(crate) fn update_if_needed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        dirty: bool,
        mut paint_overlay: impl FnMut(&mut Canvas<'_>),
    ) {
        if width == 0 || height == 0 {
            return;
        }
        let resized = self.tex_size != (width, height) || self.texture.is_none();
        if !resized && !dirty {
            return;
        }
        if resized {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("CMDView Overlay Texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("CMDView Overlay BG"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                ],
            });
            self.texture = Some(tex);
            self.bind_group = Some(bg);
            self.tex_size = (width, height);
        }

        let len = (width as usize) * (height as usize);
        if self.black_px.len() != len {
            self.black_px.resize(len, 0);
            self.white_px.resize(len, 0x00ff_ffff);
            self.rgba_buf.resize(len * 4, 0);
        }
        self.black_px.fill(0x0000_0000);
        self.white_px.fill(0x00ff_ffff);

        let (wi, hi) = (width as i32, height as i32);
        {
            let mut c_black = Canvas {
                px: &mut self.black_px,
                buf: &mut self.dummy_buf,
                w: wi,
                h: hi,
            };
            paint_overlay(&mut c_black);
        }
        {
            let mut c_white = Canvas {
                px: &mut self.white_px,
                buf: &mut self.dummy_buf,
                w: wi,
                h: hi,
            };
            paint_overlay(&mut c_white);
        }

        recover_premultiplied_rgba(&self.black_px, &self.white_px, &mut self.rgba_buf);

        if let Some(tex) = &self.texture {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &self.rgba_buf,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    pub(crate) fn draw<'a>(&'a self, rpass: &mut wgpu::RenderPass<'a>) {
        if let Some(bg) = &self.bind_group {
            rpass.set_pipeline(&self.pipeline);
            rpass.set_bind_group(0, bg, &[]);
            rpass.draw(0..3, 0..1);
        }
    }
}
