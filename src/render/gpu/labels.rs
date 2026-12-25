//! GPU glyph atlas and instanced label renderer (atom labels + live X/Y/Z axes triad letters).

use crate::gpu::block_on::block_on;
use crate::gpu::bytes::{slice_as_bytes, PodBytes};
use crate::render::font;
use crate::render::scene::{AtomRadiusStyle, SceneFrame};
use font8x8::UnicodeFonts;
use std::collections::HashMap;

pub(crate) const LABELS_WGSL: &str = include_str!("shaders/labels.wgsl");

const ATLAS_W: u32 = 512;
const ATLAS_H: u32 = 256;
const GLYPH_PX: f32 = 40.0;

#[derive(Clone, Copy)]
struct AtlasEntry {
    u0: f32,
    v0: f32,
    u1: f32,
    v1: f32,
    /// Glyph dimensions and bearing normalized by cap height (`1.0`).
    w_em: f32,
    h_em: f32,
    xmin_em: f32,
    ymin_em: f32,
    adv_em: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LabelGlyphGpu {
    atom_pos: [f32; 3],
    atom_r: f32,
    label_r: f32,
    offset_em: [f32; 2],
    size_em: [f32; 2],
    uv_rect: [f32; 4],
    color_rgb: u32,
    flags: u32,
}

unsafe impl PodBytes for LabelGlyphGpu {}

impl LabelGlyphGpu {
    const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32,
            2 => Float32,
            3 => Float32x2,
            4 => Float32x2,
            5 => Float32x4,
            6 => Uint32,
            7 => Uint32,
        ],
    };
}

/// Manages the static ASCII glyph atlas, pipeline, and revision-gated label instance buffer.
pub(crate) struct GpuLabels {
    pipeline: wgpu::RenderPipeline,
    axes_pipeline: wgpu::RenderPipeline,
    atlas_bg: wgpu::BindGroup,
    entries: HashMap<char, AtlasEntry>,
    atom_buf: Option<wgpu::Buffer>,
    atom_glyph_count: u32,
    atom_sig: (u64, u64, u64, AtomRadiusStyle, bool, usize),
    axes_buf: Option<wgpu::Buffer>,
    axes_glyph_count: u32,
}

impl GpuLabels {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera_bgl: &wgpu::BindGroupLayout,
        scene_format: wgpu::TextureFormat,
        axes_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let (pixels, entries) = build_ascii_atlas();

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("CMDView Glyph Atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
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
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ATLAS_W),
                rows_per_image: Some(ATLAS_H),
            },
            wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("CMDView Glyph Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let atlas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CMDView Glyph Atlas BGL"),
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
            ],
        });

        let atlas_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CMDView Glyph Atlas BG"),
            layout: &atlas_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CMDView Labels Shader"),
            source: wgpu::ShaderSource::Wgsl(LABELS_WGSL.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CMDView Labels Pipeline Layout"),
            bind_group_layouts: &[Some(camera_bgl), Some(&atlas_bgl)],
            immediate_size: 0,
        });

        let make_pipeline = |label: &str, fmt: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(LabelGlyphGpu::LAYOUT)],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: fmt,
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
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = make_pipeline("CMDView Labels Pipeline", scene_format);
        let axes_pipeline = make_pipeline("CMDView Axes Letters Pipeline", axes_format);

        if let Some(err) = block_on(scope.pop()) {
            return Err(format!("Labels pipeline validation failed: {err}"));
        }

        // Pre-build static 3-glyph instance buffer for live rotating X/Y/Z axis triad letters
        let mut axes_glyphs = Vec::with_capacity(3);
        for (axis_flag, ch, color) in [
            (1u32, 'X', 0xd62728u32),
            (2u32, 'Y', 0x2ca02cu32),
            (3u32, 'Z', 0x1f4fd6u32),
        ] {
            if let Some(e) = entries.get(&ch) {
                axes_glyphs.push(LabelGlyphGpu {
                    atom_pos: [0.0; 3],
                    atom_r: 1.0,
                    label_r: 1.0,
                    offset_em: [-0.5 * e.w_em, -0.5 * e.h_em],
                    size_em: [e.w_em, e.h_em],
                    uv_rect: [e.u0, e.v0, e.u1, e.v1],
                    color_rgb: color,
                    flags: axis_flag,
                });
            }
        }
        let axes_glyph_count = axes_glyphs.len() as u32;
        let axes_buf = upload_glyphs(device, queue, None, &axes_glyphs, "CMDView Axis Letters");

        Ok(Self {
            pipeline,
            axes_pipeline,
            atlas_bg,
            entries,
            atom_buf: None,
            atom_glyph_count: 0,
            atom_sig: (0, 0, 0, AtomRadiusStyle::BallAndStick, false, usize::MAX),
            axes_buf,
            axes_glyph_count,
        })
    }

    /// Rebuild atom label glyph instances only when geometry, labels, or style changes.
    pub(crate) fn sync_atom_labels(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &SceneFrame<'_>,
    ) {
        let has_labels = frame.labels.is_some();
        let text_count = frame.labels.map_or(0, |l| l.texts.len());
        let sig = (
            frame.revs.geometry,
            frame.revs.labels,
            frame.revs.style,
            frame.atom_style,
            has_labels,
            text_count,
        );
        if self.atom_sig == sig {
            return;
        }
        self.atom_sig = sig;
        let Some(labels) = frame.labels else {
            self.atom_glyph_count = 0;
            return;
        };

        let stick_flag = if frame.atom_style == AtomRadiusStyle::Stick { 4u32 } else { 0u32 };
        let mut glyphs = Vec::with_capacity(frame.atoms.len() * 2);
        for (i, a) in frame.atoms.iter().enumerate() {
            if !a.visible || a.is_h {
                continue;
            }
            let Some(text) = labels.texts.get(i) else {
                continue;
            };
            if text.is_empty() {
                continue;
            }
            let (atom_r, label_r) = match frame.atom_style {
                AtomRadiusStyle::BallAndStick => (a.cov * 0.4, a.cov * 0.4),
                AtomRadiusStyle::Sphere => (a.vdw, a.vdw),
                AtomRadiusStyle::Stick => (0.08, a.cov * 0.4),
            };
            // Measure normalized bounding box so label fits inside 0.80 * label_r diagonal (matching CPU)
            let mut cursor = 0.0f32;
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut placed: Vec<(f32, AtlasEntry)> = Vec::with_capacity(text.len());
            for ch in text.chars() {
                if let Some(&e) = self.entries.get(&ch) {
                    min_x = min_x.min(cursor + e.xmin_em);
                    max_x = max_x.max(cursor + e.xmin_em + e.w_em);
                    min_y = min_y.min(e.ymin_em);
                    max_y = max_y.max(e.ymin_em + e.h_em);
                    placed.push((cursor, e));
                    cursor += e.adv_em;
                }
            }
            if placed.is_empty() || min_x >= max_x || min_y >= max_y {
                continue;
            }
            let bw = (max_x - min_x).max(0.1);
            let bh = (max_y - min_y).max(0.1);
            let half_diag = (0.5 * bw).hypot(0.5 * bh);
            let fit = (0.80 / half_diag).min(0.95 / bh);
            let mid_x = 0.5 * (min_x + max_x);
            let mid_y = 0.5 * (min_y + max_y);

            for (gx, e) in placed {
                glyphs.push(LabelGlyphGpu {
                    atom_pos: a.pos,
                    atom_r,
                    label_r,
                    offset_em: [(gx + e.xmin_em - mid_x) * fit, (e.ymin_em - mid_y) * fit],
                    size_em: [e.w_em * fit, e.h_em * fit],
                    uv_rect: [e.u0, e.v0, e.u1, e.v1],
                    color_rgb: a.text_color,
                    flags: stick_flag,
                });
            }
        }
        self.atom_glyph_count = glyphs.len() as u32;
        self.atom_buf = upload_glyphs(device, queue, self.atom_buf.take(), &glyphs, "CMDView Atom Labels");
    }

    pub(crate) fn draw_atom_labels<'a>(
        &'a self,
        rpass: &mut wgpu::RenderPass<'a>,
        camera_bg: &'a wgpu::BindGroup,
    ) {
        if self.atom_glyph_count == 0 {
            return;
        }
        let Some(buf) = &self.atom_buf else {
            return;
        };
        rpass.set_pipeline(&self.pipeline);
        rpass.set_bind_group(0, camera_bg, &[]);
        rpass.set_bind_group(1, &self.atlas_bg, &[]);
        rpass.set_vertex_buffer(0, buf.slice(..));
        rpass.draw(0..6, 0..self.atom_glyph_count);
    }

    pub(crate) fn draw_axes_letters<'a>(
        &'a self,
        rpass: &mut wgpu::RenderPass<'a>,
        camera_bg: &'a wgpu::BindGroup,
    ) {
        if self.axes_glyph_count == 0 {
            return;
        }
        let Some(buf) = &self.axes_buf else {
            return;
        };
        rpass.set_pipeline(&self.axes_pipeline);
        rpass.set_bind_group(0, camera_bg, &[]);
        rpass.set_bind_group(1, &self.atlas_bg, &[]);
        rpass.set_vertex_buffer(0, buf.slice(..));
        rpass.draw(0..6, 0..self.axes_glyph_count);
    }
}

fn upload_glyphs(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    existing: Option<wgpu::Buffer>,
    data: &[LabelGlyphGpu],
    label: &str,
) -> Option<wgpu::Buffer> {
    if data.is_empty() {
        return None;
    }
    let bytes = slice_as_bytes(data);
    let size = (bytes.len() as u64).max(16);
    if let Some(buf) = existing {
        if buf.size() >= size {
            queue.write_buffer(&buf, 0, bytes);
            return Some(buf);
        }
    }
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.next_power_of_two().max(256),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buf, 0, bytes);
    Some(buf)
}

/// Rasterize printable ASCII glyphs into a compact `512x256` `R8Unorm` texture atlas once at init.
fn build_ascii_atlas() -> (Vec<u8>, HashMap<char, AtlasEntry>) {
    let mut pixels = vec![0u8; (ATLAS_W * ATLAS_H) as usize];
    let mut entries = HashMap::new();
    let cap_h = font::cap_height(GLYPH_PX, true).max(1.0);
    let mut cur_x = 2u32;
    let mut cur_y = 2u32;
    let mut row_h = 0u32;

    let chars: Vec<char> = ('0'..='9')
        .chain('A'..='Z')
        .chain('a'..='z')
        .chain(['-', '+', '.', '(', ')'])
        .collect();

    for ch in chars {
        let s = ch.to_string();
        let (gw, gh, xmin, ymin, adv, alpha): (i32, i32, f32, f32, f32, Vec<u8>) =
            if let Some(laid) = font::layout_glyphs(&s, GLYPH_PX, true) {
                if let Some((_, g)) = laid.into_iter().next() {
                    (g.w, g.h, g.xmin as f32, g.ymin as f32, g.advance, g.alpha)
                } else {
                    continue;
                }
            } else if let Some(bits) = font8x8::BASIC_FONTS.get(ch) {
                let mut a = vec![0u8; 64];
                for (r, row_bits) in bits.iter().enumerate() {
                    for c in 0..8 {
                        if (row_bits >> c) & 1 != 0 {
                            a[r * 8 + c] = 255;
                        }
                    }
                }
                (8, 8, 0.0, -7.0, 8.0, a)
            } else {
                continue;
            };
        if gw <= 0 || gh <= 0 {
            continue;
        }
        let (uw, uh) = (gw as u32, gh as u32);
        if cur_x + uw + 2 > ATLAS_W {
            cur_x = 2;
            cur_y += row_h + 2;
            row_h = 0;
        }
        if cur_y + uh + 2 > ATLAS_H {
            break;
        }
        for r in 0..uh {
            let dst = ((cur_y + r) * ATLAS_W + cur_x) as usize;
            let src = (r * uw) as usize;
            pixels[dst..dst + uw as usize].copy_from_slice(&alpha[src..src + uw as usize]);
        }
        let inv_cap = if font::layout_glyphs(&s, GLYPH_PX, true).is_some() {
            1.0 / cap_h
        } else {
            1.0 / 7.0
        };
        entries.insert(
            ch,
            AtlasEntry {
                u0: cur_x as f32 / ATLAS_W as f32,
                v0: cur_y as f32 / ATLAS_H as f32,
                u1: (cur_x + uw) as f32 / ATLAS_W as f32,
                v1: (cur_y + uh) as f32 / ATLAS_H as f32,
                w_em: gw as f32 * inv_cap,
                h_em: gh as f32 * inv_cap,
                xmin_em: xmin * inv_cap,
                ymin_em: ymin * inv_cap,
                adv_em: adv * inv_cap,
            },
        );
        cur_x += uw + 2;
        row_h = row_h.max(uh);
    }

    (pixels, entries)
}
