//! Live GPU 3D-texture isosurface ray-march preview pipeline (interactive iso slider drag).

use crate::chem::grid::BOHR_TO_ANG;
use crate::gpu::block_on::block_on;
use crate::gpu::bytes::{as_bytes, slice_as_bytes, PodBytes};
use crate::render::gpu::buffers::unpack_rgb;
use crate::render::scene::IsoPreviewSpec;

pub(crate) const ISO_PREVIEW_WGSL: &str = include_str!("../shaders/iso_preview.wgsl");

#[repr(C)]
#[derive(Clone, Copy)]
struct IsoPreviewUniform {
    origin_iso: [f32; 4],
    inv_row0: [f32; 4],
    inv_row1: [f32; 4],
    inv_row2: [f32; 4],
    dims_lobe: [f32; 4],
    pos_col_op: [f32; 4],
    neg_col_rim: [f32; 4],
    shading: [f32; 4],
}

unsafe impl PodBytes for IsoPreviewUniform {}

pub(crate) struct IsoPreviewPipeline {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    cached_sig: Option<(usize, [usize; 3], usize)>,
    vol_view: Option<wgpu::TextureView>,
    bg: Option<(u64, wgpu::BindGroup)>,
}

impl IsoPreviewPipeline {
    pub(crate) fn new(
        device: &wgpu::Device,
        camera_bgl: &wgpu::BindGroupLayout,
        scene_format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CMDView IsoPreview BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CMDView IsoPreview Layout"),
            bind_group_layouts: &[Some(camera_bgl), Some(&bgl)],
            immediate_size: 0,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CMDView IsoPreview Shader"),
            source: wgpu::ShaderSource::Wgsl(ISO_PREVIEW_WGSL.into()),
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CMDView IsoPreview Pipeline"),
            layout: Some(&layout),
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
                    format: scene_format,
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

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView IsoPreview Uniform"),
            size: std::mem::size_of::<IsoPreviewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        if let Some(err) = block_on(scope.pop()) {
            return Err(format!("IsoPreview pipeline validation failed: {err}"));
        }

        Ok(Self {
            pipeline,
            bgl,
            uniform_buf,
            cached_sig: None,
            vol_view: None,
            bg: None,
        })
    }

    /// Upload the 3D `R32Float` scalar grid once per grid change and encode the live ray-march preview pass.
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera_bg: &wgpu::BindGroup,
        scene_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        depth_gen: u64,
        spec: &IsoPreviewSpec<'_>,
    ) {
        let [nx, ny, nz] = spec.grid.dims;
        let max_3d = device.limits().max_texture_dimension_3d as usize;
        if nx == 0 || ny == 0 || nz == 0 || nx > max_3d || ny > max_3d || nz > max_3d {
            return;
        }
        let sig = (spec.grid.data.as_ptr() as usize, spec.grid.dims, spec.grid.data.len());
        if self.cached_sig != Some(sig) {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("CMDView IsoPreview Volume 3D"),
                size: wgpu::Extent3d {
                    width: nz as u32,
                    height: ny as u32,
                    depth_or_array_layers: nx as u32,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                slice_as_bytes(&spec.grid.data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some((nz * 4) as u32),
                    rows_per_image: Some(ny as u32),
                },
                wgpu::Extent3d {
                    width: nz as u32,
                    height: ny as u32,
                    depth_or_array_layers: nx as u32,
                },
            );
            self.vol_view = Some(tex.create_view(&wgpu::TextureViewDescriptor::default()));
            self.cached_sig = Some(sig);
            self.bg = None;
        }

        let Some(vol_view) = &self.vol_view else {
            return;
        };
        if self.bg.as_ref().is_none_or(|(g, _)| *g != depth_gen) {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("CMDView IsoPreview BG"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(vol_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                ],
            });
            self.bg = Some((depth_gen, bind_group));
        }

        // Convert grid Bohr origin & axes to centered world Angstroms and invert 3x3 matrix
        let o_w = [
            (spec.grid.origin[0] * BOHR_TO_ANG) as f32 - spec.mol_origin_ang[0],
            (spec.grid.origin[1] * BOHR_TO_ANG) as f32 - spec.mol_origin_ang[1],
            (spec.grid.origin[2] * BOHR_TO_ANG) as f32 - spec.mol_origin_ang[2],
        ];
        // Columns of M are axis0, axis1, axis2 in Angstroms
        let m = [
            [
                spec.grid.axes[0][0] * BOHR_TO_ANG,
                spec.grid.axes[1][0] * BOHR_TO_ANG,
                spec.grid.axes[2][0] * BOHR_TO_ANG,
            ],
            [
                spec.grid.axes[0][1] * BOHR_TO_ANG,
                spec.grid.axes[1][1] * BOHR_TO_ANG,
                spec.grid.axes[2][1] * BOHR_TO_ANG,
            ],
            [
                spec.grid.axes[0][2] * BOHR_TO_ANG,
                spec.grid.axes[1][2] * BOHR_TO_ANG,
                spec.grid.axes[2][2] * BOHR_TO_ANG,
            ],
        ];
        let Some(inv) = invert_3x3(m) else {
            return;
        };

        let pc = unpack_rgb(spec.pos_color);
        let nc = unpack_rgb(spec.neg_color);
        let u = IsoPreviewUniform {
            origin_iso: [o_w[0], o_w[1], o_w[2], spec.iso],
            inv_row0: [inv[0][0] as f32, inv[0][1] as f32, inv[0][2] as f32, 0.0],
            inv_row1: [inv[1][0] as f32, inv[1][1] as f32, inv[1][2] as f32, 0.0],
            inv_row2: [inv[2][0] as f32, inv[2][1] as f32, inv[2][2] as f32, 0.0],
            dims_lobe: [nx as f32, ny as f32, nz as f32, spec.lobe_mode as f32],
            pos_col_op: [pc[0], pc[1], pc[2], spec.opacity],
            neg_col_rim: [nc[0], nc[1], nc[2], spec.rim_strength],
            shading: [spec.ambient, spec.diffuse, spec.specular, spec.shininess],
        };
        queue.write_buffer(&self.uniform_buf, 0, as_bytes(&u));

        if let Some((_, bg)) = &self.bg {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("CMDView Live IsoPreview Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.pipeline);
            rpass.set_bind_group(0, camera_bg, &[]);
            rpass.set_bind_group(1, bg, &[]);
            rpass.draw(0..3, 0..1);
        }
    }
}

fn invert_3x3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-18 {
        return None;
    }
    let inv_d = 1.0 / det;
    Some([
        [c00 * inv_d, (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_d, (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_d],
        [c01 * inv_d, (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_d, (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_d],
        [c02 * inv_d, (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_d, (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_d],
    ])
}
