//! `wgpu`-backed 3D molecular renderer (impostors, surfaces, WBOIT, outlines, labels, axes, UI overlay).

pub(crate) mod buffers;
pub(crate) mod labels;
pub(crate) mod overlay;
pub(crate) mod pathtrace;
pub(crate) mod pipelines;
pub(crate) mod tiled;

#[cfg(test)]
use crate::gpu::block_on::block_on;
use crate::gpu::bytes::as_bytes;
use crate::gpu::context::{FrameAcquire, GpuContext};
use crate::gpu::probe::{AdapterSummary, GpuTier};
use crate::render::gpu::buffers::{unpack_rgb, GpuSceneBuffers, SurfaceMatUniform};
use crate::render::gpu::labels::GpuLabels;
use crate::render::gpu::overlay::OverlayCompositor;
use crate::render::gpu::pipelines::impostor::ImpostorPipelines;
use crate::render::gpu::pipelines::iso_preview::IsoPreviewPipeline;
use crate::render::gpu::pipelines::mesh::{OutlineUniform, SurfacePipelines};
use crate::render::gpu::pipelines::post::{PostPipelines, PostUniform};
use crate::render::gpu::pipelines::shadow::ShadowPass;
use crate::render::material::BackgroundStyle;
use crate::render::scene::{IsoPreviewSpec, SceneFrame};
use crate::render::Canvas;
use std::sync::Arc;
use std::time::Instant;
use winit::window::Window;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Outcome of a GPU frame draw attempt.
pub(crate) enum GpuDrawOutcome {
    Presented(f32),
    Skipped,
    Fallback(String),
}

struct FrameTargets {
    size: (u32, u32),
    depth_gen: u64,
    depth_view: wgpu::TextureView,
    hdr_scene_view: Option<wgpu::TextureView>,
    hdr_accum_view: Option<wgpu::TextureView>,
    post_scene_bg: Option<wgpu::BindGroup>,
    post_present_bg: Option<wgpu::BindGroup>,
    hdr_post_scratch_view: Option<wgpu::TextureView>,
    post_scratch_bg: Option<wgpu::BindGroup>,
    id_depth_view: Option<wgpu::TextureView>,
    outline_bg: Option<wgpu::BindGroup>,
    oit_accum_view: Option<wgpu::TextureView>,
    oit_reveal_view: Option<wgpu::TextureView>,
    oit_resolve_bg: Option<wgpu::BindGroup>,
}

/// Core 3D GPU pipelines & resources (shared by live swapchain `GpuBackend` and offscreen testing).
pub(crate) struct GpuRenderer {
    camera_bgl: wgpu::BindGroupLayout,
    camera_bg: wgpu::BindGroup,
    buffers: GpuSceneBuffers,
    shadow: ShadowPass,
    impostors: ImpostorPipelines,
    surfaces: SurfacePipelines,
    iso_preview: IsoPreviewPipeline,
    labels: GpuLabels,
    post: Option<PostPipelines>,
    targets: Option<FrameTargets>,
    accum_frame_sig: Option<u64>,
    accum_samples: u32,
    next_depth_gen: u64,
    target_format: wgpu::TextureFormat,
    tier: GpuTier,
}

impl GpuRenderer {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        tier: GpuTier,
    ) -> Result<Self, String> {
        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CMDView Camera+Light BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let use_hdr = tier == GpuTier::TierA;
        let scene_format = if use_hdr { HDR_FORMAT } else { target_format };

        let (buffers, shadow, camera_bg, impostors, surfaces, iso_preview, labels, post) =
            crate::gpu::with_shader_compile_lock(|| -> Result<_, String> {
                let buffers = GpuSceneBuffers::new(device);
                let shadow = ShadowPass::new(device, 1)?;
                let camera_bg = build_camera_bg(device, &camera_bgl, &buffers, &shadow);
                let impostors = ImpostorPipelines::new(
                    device,
                    &camera_bgl,
                    scene_format,
                    target_format,
                    DEPTH_FORMAT,
                )?;
                let surfaces =
                    SurfacePipelines::new(device, &camera_bgl, scene_format, DEPTH_FORMAT, tier)?;
                let iso_preview = IsoPreviewPipeline::new(device, &camera_bgl, scene_format)?;
                let labels = GpuLabels::new(
                    device,
                    queue,
                    &camera_bgl,
                    scene_format,
                    target_format,
                    DEPTH_FORMAT,
                )?;
                let post = if use_hdr {
                    Some(PostPipelines::new(device, HDR_FORMAT, target_format)?)
                } else {
                    None
                };
                Ok((
                    buffers,
                    shadow,
                    camera_bg,
                    impostors,
                    surfaces,
                    iso_preview,
                    labels,
                    post,
                ))
            })?;

        Ok(Self {
            camera_bgl,
            camera_bg,
            buffers,
            shadow,
            impostors,
            surfaces,
            iso_preview,
            labels,
            post,
            targets: None,
            accum_frame_sig: None,
            accum_samples: 0,
            next_depth_gen: 1,
            target_format,
            tier,
        })
    }

    fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        w: u32,
        h: u32,
        need_id: bool,
        need_oit: bool,
        need_post_scratch: bool,
    ) {
        let recreate_base = self.targets.as_ref().is_none_or(|t| t.size != (w, h));
        if recreate_base {
            self.accum_frame_sig = None;
            self.accum_samples = 0;
            let depth_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
            let depth_gen = self.next_depth_gen;
            self.next_depth_gen = self.next_depth_gen.wrapping_add(1).max(1);
            let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("CMDView Depth32Float"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: depth_usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let (hdr_scene_view, hdr_accum_view, post_scene_bg, post_present_bg) =
                if let Some(post) = &self.post {
                    let make_hdr = |label: &str| {
                        device.create_texture(&wgpu::TextureDescriptor {
                            label: Some(label),
                            size: wgpu::Extent3d {
                                width: w,
                                height: h,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: HDR_FORMAT,
                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                                | wgpu::TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                            texture_binding_view_dimension: None,
                        })
                        .create_view(&wgpu::TextureViewDescriptor::default())
                    };
                    let sv = make_hdr("CMDView HDR Scene");
                    let av = make_hdr("CMDView HDR Accum");
                    let sbg = post.create_bind_group(device, &sv, &depth_view, "CMDView Post Scene BG");
                    let pbg = post.create_bind_group(device, &av, &depth_view, "CMDView Post Present BG");
                    (Some(sv), Some(av), Some(sbg), Some(pbg))
                } else {
                    (None, None, None, None)
                };

            self.targets = Some(FrameTargets {
                size: (w, h),
                depth_gen,
                depth_view,
                hdr_scene_view,
                hdr_accum_view,
                post_scene_bg,
                post_present_bg,
                hdr_post_scratch_view: None,
                post_scratch_bg: None,
                id_depth_view: None,
                outline_bg: None,
                oit_accum_view: None,
                oit_reveal_view: None,
                oit_resolve_bg: None,
            });
        }

        let t = self.targets.as_mut().expect("targets initialized");
        if need_post_scratch
            && t.hdr_post_scratch_view.is_none()
            && let Some(post) = &self.post
        {
            let scratch_view = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("CMDView HDR Post Scratch"),
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&wgpu::TextureViewDescriptor::default());
            let scratch_bg = post.create_bind_group(
                device,
                &scratch_view,
                &t.depth_view,
                "CMDView Post Scratch BG",
            );
            t.hdr_post_scratch_view = Some(scratch_view);
            t.post_scratch_bg = Some(scratch_bg);
        }
        if need_id && t.id_depth_view.is_none() {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("CMDView Surface ID+Depth"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("CMDView Outline BG"),
                layout: &self.surfaces.outline_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.surfaces.outline_buf.as_entire_binding(),
                    },
                ],
            });
            t.id_depth_view = Some(view);
            t.outline_bg = Some(bg);
        }

        if need_oit && t.oit_accum_view.is_none() {
            let accum_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("CMDView OIT Accum"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.surfaces.oit_accum_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let reveal_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("CMDView OIT Reveal"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let accum_view = accum_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let reveal_view = reveal_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("CMDView OIT Resolve BG"),
                layout: &self.surfaces.oit_resolve_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&accum_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&reveal_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.surfaces.nearest_sampler),
                    },
                ],
            });
            t.oit_accum_view = Some(accum_view);
            t.oit_reveal_view = Some(reveal_view);
            t.oit_resolve_bg = Some(bg);
        }
    }

    /// Encode one 3D scene sample, optionally skipping the shadow map or final presentation pass for multi-sample batches.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_scene_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        w: u32,
        h: u32,
        frame: &SceneFrame<'_>,
        sample_index: u32,
        run_shadows: bool,
        do_present: bool,
    ) {
        let swapchain_is_srgb = self.target_format.has_srgb_suffix();
        let use_hdr = self.post.is_some();
        let use_pbr = frame.look.uses_pbr();
        let surface_use_rig = use_pbr && frame.look.surface_uses_pbr_lighting();
        let scene_is_linear = if use_hdr { use_pbr } else { swapchain_is_srgb };
        if self.targets.as_ref().is_none_or(|t| t.size != (w, h)) {
            self.accum_frame_sig = None;
            self.accum_samples = 0;
        }
        let frame_sig = buffers::accum_frame_signature(w, h, swapchain_is_srgb, frame);
        let (eff_sample, accum_reset) = if use_hdr {
            if sample_index == 0
                || self.accum_frame_sig != Some(frame_sig)
                || self.accum_samples == 0
            {
                self.accum_frame_sig = Some(frame_sig);
                self.accum_samples = 1;
                (0, true)
            } else {
                let s = sample_index.min(self.accum_samples);
                self.accum_samples = s + 1;
                (s, false)
            }
        } else {
            self.accum_frame_sig = Some(frame_sig);
            self.accum_samples = 1;
            (0, true)
        };

        let (shadow_u, use_shadows) = self.buffers.update_camera_and_lights(
            queue,
            frame,
            scene_is_linear,
            swapchain_is_srgb,
            use_hdr,
            eff_sample,
        );
        self.buffers.sync_from_frame(device, queue, frame);
        self.labels.sync_atom_labels(device, queue, frame);

        // Pass 0: Key-light depth shadow map (resized lazily to quality tier)
        if use_shadows && (run_shadows || accum_reset) {
            let desired_sz = frame.look.quality.shadow_map_size().max(512);
            let clamped_sz = if self.tier == GpuTier::TierB {
                desired_sz.min(1024)
            } else {
                desired_sz
            };
            if self.shadow.ensure_size(device, clamped_sz) {
                self.camera_bg = build_camera_bg(device, &self.camera_bgl, &self.buffers, &self.shadow);
            }
            self.shadow.encode(
                queue,
                encoder,
                &shadow_u,
                self.buffers.atom_buf.as_ref(),
                self.buffers.atom_count,
                self.buffers.cyl_buf.as_ref(),
                self.buffers.cyl_count,
                &self.buffers.surfaces,
            );
        }

        // Classify active surface meshes
        let mut opaque_indices = Vec::new();
        let mut front_indices = Vec::new();
        let mut oit_indices = Vec::new();
        let mut wire_indices = Vec::new();
        let mut dot_indices = Vec::new();
        for (i, m) in self.buffers.surfaces.iter().enumerate() {
            if m.wireframe {
                wire_indices.push(i);
            } else if m.dots {
                dot_indices.push(i);
            } else if m.material.opacity >= 0.995 {
                opaque_indices.push(i);
            } else if m.material.all_layers {
                oit_indices.push(i);
            } else {
                front_indices.push(i);
            }
        }

        let need_id = !opaque_indices.is_empty() || !front_indices.is_empty();
        let need_oit = !oit_indices.is_empty();
        let has_any_surfaces = !self.buffers.surfaces.is_empty() || frame.iso_preview.is_some();
        // When Lighting stays on default Headlight (`!surface_use_rig`) on Tier A, 3D surfaces render
        // in post-tonemap sRGB space so changing atom/bond materials never alters surface appearance.
        let post_tonemap_surfaces = use_hdr && !surface_use_rig && has_any_surfaces;
        let need_post_scratch = post_tonemap_surfaces && eff_sample > 0;
        self.ensure_targets(device, w, h, need_id, need_oit, need_post_scratch);

        // Upload per-surface material uniforms
        let total_surf = self.buffers.surfaces.len();
        self.surfaces.ensure_mat_slots(device, total_surf.max(1));
        let mut opaque_outline_specs = [[0.0f32; 4]; 16];
        let mut has_opaque_outline = false;
        let mut front_outline_specs = [[0.0f32; 4]; 16];
        let mut has_front_outline = false;
        let ratio = frame.camera.ratio;

        let mut opaque_sid_counter = 0u32;
        let mut front_sid_counter = 0u32;
        for (idx, m) in self.buffers.surfaces.iter().enumerate() {
            let sid_norm = if !m.wireframe && !m.dots && m.material.opacity >= 0.995 {
                opaque_sid_counter = (opaque_sid_counter + 1).min(16);
                if m.outline.enabled {
                    let c = unpack_rgb(m.outline.color);
                    opaque_outline_specs[(opaque_sid_counter - 1) as usize] =
                        [c[0], c[1], c[2], m.outline.width_px * ratio];
                    has_opaque_outline = true;
                }
                opaque_sid_counter as f32 / 255.0
            } else if !m.wireframe && !m.dots && m.material.opacity < 0.995 && !m.material.all_layers {
                front_sid_counter = (front_sid_counter + 1).min(16);
                if m.outline.enabled {
                    let c = unpack_rgb(m.outline.color);
                    front_outline_specs[(front_sid_counter - 1) as usize] =
                        [c[0], c[1], c[2], m.outline.width_px * ratio];
                    has_front_outline = true;
                }
                front_sid_counter as f32 / 255.0
            } else {
                0.0
            };
            let mat = m.material;
            let oc = unpack_rgb(m.outline.color);
            let u = SurfaceMatUniform {
                light_a: [mat.opacity, mat.ambient, mat.diffuse, mat.specular],
                light_b: [
                    mat.shininess,
                    mat.rim_strength,
                    mat.cel_bands as f32,
                    if mat.flat_shading { 1.0 } else { 0.0 },
                ],
                flags: [
                    sid_norm,
                    if mat.opacity < 0.995 { 1.0 } else { 0.0 },
                    if mat.all_layers { 1.0 } else { 0.0 },
                    if mat.mesh_overlay { 1.0 } else { 0.0 },
                ],
                outline_rgba: [oc[0], oc[1], oc[2], if m.outline.enabled { m.outline.width_px * ratio } else { 0.0 }],
            };
            self.surfaces.write_mat_slot(queue, idx, &u);
        }

        let targets = self.targets.as_ref().expect("targets initialized");
        let scene_view = targets.hdr_scene_view.as_ref().unwrap_or(color_view);
        let clear_color = if use_hdr {
            wgpu::Color::TRANSPARENT
        } else {
            bg_clear_color(frame.look.background, swapchain_is_srgb)
        };
        let (k, _, _) = frame.camera.ortho_params();
        let z_range = (frame.camera.size * 4.0).max(20.0);
        let z_thresh_ang = (0.28_f32).max(6.0 / k.max(1e-4));
        let z_thresh_norm = (z_thresh_ang / z_range).clamp(0.002, 0.25);

        // Pass 1: Opaque atom/bond geometry & labels
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("CMDView Pass 1 Opaque"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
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

            if self.buffers.atom_count > 0 {
                if let Some(abuf) = &self.buffers.atom_buf {
                    rpass.set_pipeline(&self.impostors.sphere);
                    rpass.set_bind_group(0, &self.camera_bg, &[]);
                    rpass.set_vertex_buffer(0, abuf.slice(..));
                    rpass.draw(0..6, 0..self.buffers.atom_count);
                }
            }
            if self.buffers.cyl_count > 0 {
                if let Some(cbuf) = &self.buffers.cyl_buf {
                    rpass.set_pipeline(&self.impostors.cylinder);
                    rpass.set_bind_group(0, &self.camera_bg, &[]);
                    rpass.set_vertex_buffer(0, cbuf.slice(..));
                    rpass.draw(0..6, 0..self.buffers.cyl_count);
                }
            }
            self.labels.draw_atom_labels(&mut rpass, &self.camera_bg);
        }

        // Pre-tonemap surface passes when surfaces participate in the 4-light HDR rig (or on Tier B without HDR post)
        if has_any_surfaces && !post_tonemap_surfaces {
            encode_surface_passes(
                device,
                queue,
                encoder,
                &self.camera_bg,
                &self.buffers,
                &self.impostors,
                &self.surfaces,
                &mut self.iso_preview,
                targets,
                scene_view,
                w,
                h,
                z_thresh_norm,
                scene_is_linear,
                &dot_indices,
                &wire_indices,
                &opaque_indices,
                &oit_indices,
                &front_indices,
                has_opaque_outline,
                &opaque_outline_specs,
                has_front_outline,
                &front_outline_specs,
                frame.iso_preview.as_ref(),
            );
        }

        // Pass 3.5: Tier-A HDR post-processing (Background, SSAO, Depth Cue, Outlines, Temporal Accum -> Tone-Map + FXAA)
        if let (Some(post), Some(accum_view), Some(scene_bg), Some(present_bg)) = (
            &self.post,
            &targets.hdr_accum_view,
            &targets.post_scene_bg,
            &targets.post_present_bg,
        ) {
            let bg0 = unpack_rgb(frame.look.background.primary_rgb());
            let bg1 = unpack_rgb(frame.look.background.secondary_rgb());
            let oc = unpack_rgb(frame.look.outline_color);
            let mut pflags = 0u32;
            if use_pbr {
                pflags |= 1;
            }
            if use_pbr && frame.look.ambient_occlusion {
                pflags |= 2;
            }
            if use_pbr && frame.look.outlines {
                pflags |= 4;
            }
            if use_pbr && frame.look.depth_cue {
                pflags |= 8;
            }
            if swapchain_is_srgb {
                pflags |= 16;
            }
            if eff_sample == 0 {
                pflags |= 32; // FXAA 3.11 on single-sample frames (both Headlight and PBR)
            }
            let pu = PostUniform {
                view: [w as f32, h as f32, z_range, k],
                bg0: [bg0[0], bg0[1], bg0[2], frame.look.background.mode_code() as f32],
                bg1: [bg1[0], bg1[1], bg1[2], frame.look.exposure],
                outline: [oc[0], oc[1], oc[2], (frame.look.outline_width * ratio).max(1.0)],
                misc: [
                    frame.look.depth_cue_strength,
                    eff_sample as f32,
                    pflags as f32,
                    ratio,
                ],
            };
            post.write_uniform(queue, &pu);

            let is_accum = eff_sample > 0;
            if post_tonemap_surfaces && is_accum {
                // Multi-sample frame with Headlight surfaces:
                // 1) Resolve this sample's atom/bond HDR scene -> `hdr_post_scratch_view` (sRGB [0..1])
                // 2) Composite Headlight 3D surfaces onto `hdr_post_scratch_view` in sRGB space
                // 3) Running-average blend `hdr_post_scratch_view` -> `hdr_accum_view`
                let scratch_view = targets
                    .hdr_post_scratch_view
                    .as_ref()
                    .expect("post scratch view allocated");
                let scratch_bg = targets
                    .post_scratch_bg
                    .as_ref()
                    .expect("post scratch bg allocated");
                {
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("CMDView Pass 3.5a Post Sample"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: scratch_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    rpass.set_pipeline(&post.post_replace);
                    rpass.set_bind_group(0, scene_bg, &[]);
                    rpass.draw(0..3, 0..1);
                }
                encode_surface_passes(
                    device,
                    queue,
                    encoder,
                    &self.camera_bg,
                    &self.buffers,
                    &self.impostors,
                    &self.surfaces,
                    &mut self.iso_preview,
                    targets,
                    scratch_view,
                    w,
                    h,
                    z_thresh_norm,
                    false,
                    &dot_indices,
                    &wire_indices,
                    &opaque_indices,
                    &oit_indices,
                    &front_indices,
                    has_opaque_outline,
                    &opaque_outline_specs,
                    has_front_outline,
                    &front_outline_specs,
                    frame.iso_preview.as_ref(),
                );
                {
                    let w_blend = 1.0 / (eff_sample as f64 + 1.0);
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("CMDView Pass 3.5b Accum Sample"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: accum_view,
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
                    rpass.set_pipeline(&post.blit_accum);
                    rpass.set_blend_constant(wgpu::Color {
                        r: w_blend,
                        g: w_blend,
                        b: w_blend,
                        a: w_blend,
                    });
                    rpass.set_bind_group(0, scratch_bg, &[]);
                    rpass.draw(0..3, 0..1);
                }
            } else {
                // Step A: Post FX (+ direct temporal accumulation when no post-tonemap surfaces)
                {
                    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("CMDView Pass 3.5 Post + Accum"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: accum_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: if is_accum {
                                    wgpu::LoadOp::Load
                                } else {
                                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                                },
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    if is_accum {
                        let w_blend = 1.0 / (eff_sample as f64 + 1.0);
                        rpass.set_pipeline(&post.post_accum);
                        rpass.set_blend_constant(wgpu::Color {
                            r: w_blend,
                            g: w_blend,
                            b: w_blend,
                            a: w_blend,
                        });
                    } else {
                        rpass.set_pipeline(&post.post_replace);
                    }
                    rpass.set_bind_group(0, scene_bg, &[]);
                    rpass.draw(0..3, 0..1);
                }
                if post_tonemap_surfaces {
                    // Single-sample frame (`eff_sample == 0`): composite Headlight 3D surfaces
                    // directly onto `hdr_accum_view` in sRGB [0..1] with zero extra render targets.
                    encode_surface_passes(
                        device,
                        queue,
                        encoder,
                        &self.camera_bg,
                        &self.buffers,
                        &self.impostors,
                        &self.surfaces,
                        &mut self.iso_preview,
                        targets,
                        accum_view,
                        w,
                        h,
                        z_thresh_norm,
                        false,
                        &dot_indices,
                        &wire_indices,
                        &opaque_indices,
                        &oit_indices,
                        &front_indices,
                        has_opaque_outline,
                        &opaque_outline_specs,
                        has_front_outline,
                        &front_outline_specs,
                        frame.iso_preview.as_ref(),
                    );
                }
            }

            // Step B: Present HDR accum -> swapchain color_view (FXAA + gamma)
            if do_present {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("CMDView Pass 3.6 Present"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(&post.present);
                rpass.set_bind_group(0, present_bg, &[]);
                rpass.draw(0..3, 0..1);
            }
        }

        // Pass 4: Live GPU axes triad + X/Y/Z letters (crisp, un-jittered, directly on swapchain)
        if do_present && frame.show_axes {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("CMDView Pass 4 Axes Triad"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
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
            rpass.set_pipeline(&self.impostors.axes);
            rpass.set_bind_group(0, &self.camera_bg, &[]);
            rpass.draw(0..24, 0..1);
            self.labels.draw_axes_letters(&mut rpass, &self.camera_bg);
        }
    }

    /// Render a `SceneFrame` offscreen to a `0x00RRGGBB` pixel buffer with `samples` accumulated AA passes.
    pub(crate) fn render_offscreen_rgb_samples(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        w: u32,
        h: u32,
        frame: &SceneFrame<'_>,
        samples: u32,
    ) -> Result<Vec<u32>, String> {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("CMDView Offscreen Color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded_bpr = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView Offscreen Staging"),
            size: (padded_bpr as u64) * (h as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let spp = samples.max(1);
        for s in 0..spp {
            let is_last = s + 1 == spp;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("CMDView Offscreen Encoder"),
            });
            self.encode_scene_pass(device, queue, &mut encoder, &view, w, h, frame, s, s == 0, is_last);
            if is_last {
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(padded_bpr),
                            rows_per_image: Some(h),
                        },
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
            }
            queue.submit(std::iter::once(encoder.finish()));
        }

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| format!("GPU readback channel failed: {e}"))?
            .map_err(|e| format!("GPU buffer map failed: {e}"))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| format!("GPU buffer get_mapped_range failed: {e}"))?;
        let mut out = Vec::with_capacity((w * h) as usize);
        for row in 0..h {
            let start = (row * padded_bpr) as usize;
            let row_bytes = &mapped[start..start + (w * 4) as usize];
            for px in row_bytes.chunks_exact(4) {
                let rgb = ((px[0] as u32) << 16) | ((px[1] as u32) << 8) | (px[2] as u32);
                out.push(rgb);
            }
        }
        drop(mapped);
        staging.unmap();
        Ok(out)
    }
}

/// Persistent GPU backend state owned by `RenderBackend::Gpu`.
pub(crate) struct GpuBackend {
    pub(crate) ctx: GpuContext,
    renderer: GpuRenderer,
    overlay: OverlayCompositor,
}

impl GpuBackend {
    pub(crate) fn new(
        window: Arc<Window>,
        adapter: &AdapterSummary,
        tier: GpuTier,
    ) -> Result<Self, String> {
        let ctx = GpuContext::new(window, adapter, tier)?;
        let renderer = GpuRenderer::new(&ctx.device, &ctx.queue, ctx.config.format, tier)?;
        let overlay = OverlayCompositor::new(&ctx.device, &ctx.queue, ctx.config.format)?;
        Ok(Self {
            ctx,
            renderer,
            overlay,
        })
    }

    pub(crate) fn status_line(&self) -> String {
        format!(
            "GPU — {} — {} ({})",
            self.ctx.adapter.backend.label(),
            self.ctx.adapter.name,
            self.ctx.tier.label()
        )
    }

    /// Capture the current live GPU viewport as a `0x00RRGGBB` buffer (without running the publication render engine).
    pub(crate) fn capture_live_rgb(
        &mut self,
        w: u32,
        h: u32,
        frame: &SceneFrame<'_>,
    ) -> Result<Vec<u32>, String> {
        // Render into a dedicated Rgba8Unorm offscreen target using live settings and axes
        let mut offscreen = GpuRenderer::new(
            &self.ctx.device,
            &self.ctx.queue,
            wgpu::TextureFormat::Rgba8Unorm,
            self.ctx.tier,
        )?;
        let spp = if self.ctx.tier == GpuTier::TierA && frame.look.quality.refinement_samples() >= 5 {
            5
        } else {
            1
        };
        offscreen.render_offscreen_rgb_samples(&self.ctx.device, &self.ctx.queue, w, h, frame, spp)
    }

    pub(crate) fn draw_window(
        &mut self,
        window: &Arc<Window>,
        frame: &SceneFrame<'_>,
        sample_index: u32,
        sample_count: u32,
        overlay_dirty: bool,
        paint_overlay: impl FnMut(&mut Canvas<'_>),
    ) -> GpuDrawOutcome {
        let t0 = Instant::now();
        let surface_tex = match self.ctx.acquire_frame(window) {
            FrameAcquire::Ready(t) => t,
            FrameAcquire::Skip => return GpuDrawOutcome::Skipped,
            FrameAcquire::Fallback(reason) => return GpuDrawOutcome::Fallback(reason),
        };

        let w = self.ctx.config.width;
        let h = self.ctx.config.height;
        self.overlay.update_if_needed(
            &self.ctx.device,
            &self.ctx.queue,
            w,
            h,
            overlay_dirty,
            paint_overlay,
        );

        let view = surface_tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let count = sample_count.max(1);
        for offset in 0..count {
            let s = sample_index + offset;
            let is_last = offset + 1 == count;
            let mut encoder = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("CMDView Main Encoder"),
                });

            self.renderer.encode_scene_pass(
                &self.ctx.device,
                &self.ctx.queue,
                &mut encoder,
                &view,
                w,
                h,
                frame,
                s,
                offset == 0,
                is_last,
            );

            // Pass 5: Gamma-space UI overlay composite on top of 3D scene & axes (final sample only)
            if is_last {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("CMDView Pass 5 UI Overlay"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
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
                self.overlay.draw(&mut rpass);
            }

            self.ctx.queue.submit(std::iter::once(encoder.finish()));
        }
        self.ctx.queue.present(surface_tex);
        self.ctx.mark_present_succeeded();

        if self.ctx.is_device_lost() || self.ctx.has_uncaptured_error() {
            let reason = self
                .ctx
                .last_error()
                .unwrap_or_else(|| "GPU runtime error".into());
            return GpuDrawOutcome::Fallback(reason);
        }

        GpuDrawOutcome::Presented(t0.elapsed().as_secs_f32() * 1000.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_surface_passes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    camera_bg: &wgpu::BindGroup,
    buffers: &GpuSceneBuffers,
    impostors: &ImpostorPipelines,
    surfaces: &SurfacePipelines,
    iso_preview: &mut IsoPreviewPipeline,
    targets: &FrameTargets,
    target_view: &wgpu::TextureView,
    w: u32,
    h: u32,
    z_thresh_norm: f32,
    target_is_linear: bool,
    dot_indices: &[usize],
    wire_indices: &[usize],
    opaque_indices: &[usize],
    oit_indices: &[usize],
    front_indices: &[usize],
    has_opaque_outline: bool,
    opaque_outline_specs: &[[f32; 4]; 16],
    has_front_outline: bool,
    front_outline_specs: &[[f32; 4]; 16],
    iso_spec: Option<&IsoPreviewSpec<'_>>,
) {
    // 1. Dots & Wireframe surface modes (depth-tested against opaque scene)
    if !dot_indices.is_empty() || !wire_indices.is_empty() {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("CMDView Surface Dots + Wireframe"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        for &si in dot_indices {
            let m = &buffers.surfaces[si];
            if let Some(dbuf) = &m.dot_buf {
                rpass.set_pipeline(&impostors.sphere);
                rpass.set_bind_group(0, camera_bg, &[]);
                rpass.set_vertex_buffer(0, dbuf.slice(..));
                rpass.draw(0..6, 0..m.vert_count);
            }
        }
        for &si in wire_indices {
            let m = &buffers.surfaces[si];
            if m.wire_index_count > 0 {
                rpass.set_pipeline(&surfaces.wireframe);
                rpass.set_bind_group(0, camera_bg, &[]);
                rpass.set_bind_group(1, &surfaces.mat_bufs[si].1, &[]);
                rpass.set_vertex_buffer(0, m.vbuf.slice(..));
                rpass.set_index_buffer(m.wire_ibuf.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..m.wire_index_count, 0, 0..1);
            }
        }
    }

    // 2. Opaque volumetric surfaces + screen-space outlines
    if !opaque_indices.is_empty() {
        if let Some(id_view) = &targets.id_depth_view {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("CMDView Pass 2 Opaque Surfaces"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: id_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&surfaces.opaque);
            rpass.set_bind_group(0, camera_bg, &[]);
            for &si in opaque_indices {
                let m = &buffers.surfaces[si];
                if m.tri_index_count > 0 {
                    rpass.set_bind_group(1, &surfaces.mat_bufs[si].1, &[]);
                    rpass.set_vertex_buffer(0, m.vbuf.slice(..));
                    rpass.set_index_buffer(m.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..m.tri_index_count, 0, 0..1);
                }
            }
        }
        if has_opaque_outline {
            let u = OutlineUniform {
                params: [
                    w as f32,
                    h as f32,
                    z_thresh_norm,
                    if target_is_linear { 1.0 } else { 0.0 },
                ],
                specs: *opaque_outline_specs,
            };
            queue.write_buffer(&surfaces.outline_buf, 0, as_bytes(&u));
            if let Some(obg) = &targets.outline_bg {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("CMDView Opaque Outlines"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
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
                rpass.set_pipeline(&surfaces.outline);
                rpass.set_bind_group(0, obg, &[]);
                rpass.draw(0..3, 0..1);
            }
        }
    }

    // 3a. AllLayers WBOIT transparent surfaces (no depth write, depth-tested against opaque)
    if !oit_indices.is_empty()
        && let (Some(accum_view), Some(reveal_view), Some(resolve_bg)) = (
            &targets.oit_accum_view,
            &targets.oit_reveal_view,
            &targets.oit_resolve_bg,
        )
    {
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("CMDView Pass 3a WBOIT Accum"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: accum_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: reveal_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&surfaces.oit_accum);
            rpass.set_bind_group(0, camera_bg, &[]);
            for &si in oit_indices {
                let m = &buffers.surfaces[si];
                if m.tri_index_count > 0 {
                    rpass.set_bind_group(1, &surfaces.mat_bufs[si].1, &[]);
                    rpass.set_vertex_buffer(0, m.vbuf.slice(..));
                    rpass.set_index_buffer(m.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..m.tri_index_count, 0, 0..1);
                }
            }
        }
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("CMDView Pass 3a WBOIT Resolve"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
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
            rpass.set_pipeline(&surfaces.oit_resolve);
            rpass.set_bind_group(0, resolve_bg, &[]);
            rpass.draw(0..3, 0..1);
        }
    }

    // 3b. FrontLayer transparent surfaces (depth prepass -> nearest-only color + outlines)
    if !front_indices.is_empty() {
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("CMDView Pass 3b FrontLayer Depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&surfaces.front_depth_prepass);
            rpass.set_bind_group(0, camera_bg, &[]);
            for &si in front_indices {
                let m = &buffers.surfaces[si];
                if m.tri_index_count > 0 {
                    rpass.set_bind_group(1, &surfaces.mat_bufs[si].1, &[]);
                    rpass.set_vertex_buffer(0, m.vbuf.slice(..));
                    rpass.set_index_buffer(m.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..m.tri_index_count, 0, 0..1);
                }
            }
        }
        if let Some(id_view) = &targets.id_depth_view {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("CMDView Pass 3b FrontLayer Color"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: id_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&surfaces.front_color);
            rpass.set_bind_group(0, camera_bg, &[]);
            for &si in front_indices {
                let m = &buffers.surfaces[si];
                if m.tri_index_count > 0 {
                    rpass.set_bind_group(1, &surfaces.mat_bufs[si].1, &[]);
                    rpass.set_vertex_buffer(0, m.vbuf.slice(..));
                    rpass.set_index_buffer(m.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..m.tri_index_count, 0, 0..1);
                }
            }
        }
        if has_front_outline {
            let u = OutlineUniform {
                params: [
                    w as f32,
                    h as f32,
                    z_thresh_norm,
                    if target_is_linear { 1.0 } else { 0.0 },
                ],
                specs: *front_outline_specs,
            };
            queue.write_buffer(&surfaces.outline_buf, 0, as_bytes(&u));
            if let Some(obg) = &targets.outline_bg {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("CMDView FrontLayer Outlines"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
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
                rpass.set_pipeline(&surfaces.outline);
                rpass.set_bind_group(0, obg, &[]);
                rpass.draw(0..3, 0..1);
            }
        }
    }

    // 3.2. Live GPU 3D-texture ray-marched isosurface preview while dragging the Iso slider
    if let Some(spec) = iso_spec {
        iso_preview.encode(
            device,
            queue,
            encoder,
            camera_bg,
            target_view,
            &targets.depth_view,
            targets.depth_gen,
            spec,
        );
    }
}

fn build_camera_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &GpuSceneBuffers,
    shadow: &ShadowPass,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("CMDView Camera+Light BG"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffers.camera_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buffers.light_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&shadow.shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(&shadow.shadow_sampler),
            },
        ],
    })
}

fn srgb_to_linear_f64(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn bg_clear_color(bg: BackgroundStyle, is_srgb: bool) -> wgpu::Color {
    let rgb = match bg {
        BackgroundStyle::Solid(c) => c,
        BackgroundStyle::VerticalGradient { top, .. } => top,
        BackgroundStyle::RadialVignette { center, .. } => center,
        BackgroundStyle::Transparent => {
            return wgpu::Color {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 0.0,
            }
        }
    };
    let r = ((rgb >> 16) & 255) as f64 / 255.0;
    let g = ((rgb >> 8) & 255) as f64 / 255.0;
    let b = (rgb & 255) as f64 / 255.0;
    if is_srgb {
        wgpu::Color {
            r: srgb_to_linear_f64(r),
            g: srgb_to_linear_f64(g),
            b: srgb_to_linear_f64(b),
            a: 1.0,
        }
    } else {
        wgpu::Color { r, g, b, a: 1.0 }
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn create_headless_device() -> Option<(wgpu::Device, wgpu::Queue, GpuTier)> {
    use std::sync::OnceLock;

    struct CachedRenderTestDevice {
        _instance: wgpu::Instance,
        dev: Option<(wgpu::Device, wgpu::Queue, GpuTier)>,
    }

    static CACHED: OnceLock<CachedRenderTestDevice> = OnceLock::new();
    let cached = CACHED.get_or_init(|| {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::all();
        desc.flags = crate::gpu::safe_instance_flags();
        let instance = wgpu::Instance::new(desc);
        let dev = (|| {
            let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .ok()?;
            let limits = adapter.limits();
            let downlevel = adapter.get_downlevel_capabilities();
            let tier = if downlevel
                .flags
                .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
                && limits.max_texture_dimension_2d >= 8192
            {
                GpuTier::TierA
            } else {
                GpuTier::TierB
            };
            let required_limits = match tier {
                GpuTier::TierA => wgpu::Limits::default().using_resolution(limits),
                GpuTier::TierB => wgpu::Limits::downlevel_webgl2_defaults().using_resolution(limits),
            };
            let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("CMDView Headless Test Device"),
                required_features: wgpu::Features::empty(),
                required_limits,
                ..Default::default()
            }))
            .ok()?;
            Some((device, queue, tier))
        })();
        CachedRenderTestDevice {
            _instance: instance,
            dev,
        }
    });
    cached.dev.clone()
}
