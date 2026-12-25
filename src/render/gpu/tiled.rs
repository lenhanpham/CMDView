//! Tiled offscreen GPU Raster HQ renderer (arbitrary high-res images up to 10k px with accumulated AA).

use crate::gpu::probe::GpuTier;
use crate::render::gpu::GpuRenderer;
use crate::render::material::{BackgroundStyle, QualityPreset};
use crate::render::scene::SceneFrame;

/// Render a publication image in GPU tiles `<= min(max_tex, 2048)` with `samples` accumulated AA passes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_tiled_hq(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tier: GpuTier,
    max_tex_dim: u32,
    frame: &SceneFrame<'_>,
    full_w: u32,
    full_h: u32,
    samples: u32,
    transparent_bg: bool,
    force_ultra: bool,
) -> Result<Vec<[f32; 4]>, String> {
    let fmt = wgpu::TextureFormat::Rgba8Unorm;
    let mut offscreen = GpuRenderer::new(device, queue, fmt, tier)?;
    let tile_max = max_tex_dim.clamp(256, 2048);
    let spp = if tier == GpuTier::TierA { samples.clamp(1, 256) } else { 1 };
    let (k_full, pan_x_full, pan_y_full) = frame.camera.ortho_params();

    let mut look = *frame.look;
    if force_ultra {
        look.quality = QualityPreset::Ultra;
    }
    if transparent_bg {
        look.background = BackgroundStyle::Transparent;
    }

    let mut out = vec![[0.0f32; 4]; (full_w as usize) * (full_h as usize)];

    let mut ty = 0u32;
    while ty < full_h {
        let th = tile_max.min(full_h - ty);
        let mut tx = 0u32;
        while tx < full_w {
            let tw = tile_max.min(full_w - tx);

            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("CMDView Tiled HQ Color"),
                size: wgpu::Extent3d {
                    width: tw,
                    height: th,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: fmt,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());

            // Exact sub-frustum pan offset so tile center maps to the exact pixel region of the full image
            let tile_pan_x = pan_x_full + (full_w as f32 * 0.5) - (tx as f32 + tw as f32 * 0.5);
            let tile_pan_y = pan_y_full + (full_h as f32 * 0.5) - (ty as f32 + th as f32 * 0.5);
            let mut tile_cam = frame.camera;
            tile_cam.viewport = (tw as i32, th as i32);
            tile_cam.export_override = Some((k_full, tile_pan_x, tile_pan_y));

            let tile_frame = SceneFrame {
                camera: tile_cam,
                atoms: frame.atoms,
                atom_style: frame.atom_style,
                bonds: frame.bonds,
                arrows: frame.arrows,
                cell_corners: frame.cell_corners,
                labels: frame.labels,
                surfaces: frame.surfaces,
                iso_preview: None,
                show_axes: false,
                ui_scale: frame.ui_scale,
                look: &look,
                revs: frame.revs,
                bands_override: None,
            };

            // Submit each sample separately so every pass sees its own Halton/RGSS subpixel jitter uniform
            // (wgpu flushes queue.write_buffer before submit, so multiple writes in one submit would alias).
            for sample_idx in 0..spp {
                let is_last = sample_idx + 1 == spp;
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("CMDView Tiled Sample"),
                });
                offscreen.encode_scene_pass(
                    device,
                    queue,
                    &mut encoder,
                    &view,
                    tw,
                    th,
                    &tile_frame,
                    sample_idx,
                    sample_idx == 0,
                    is_last,
                );
                queue.submit(std::iter::once(encoder.finish()));
                if (sample_idx + 1) % 8 == 0 && !is_last {
                    let _ = device.poll(wgpu::PollType::Poll);
                }
            }

            // Read back RGBA8 tile via aligned staging buffer
            let unpadded_bpr = tw * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = unpadded_bpr.div_ceil(align) * align;
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("CMDView Tiled HQ Staging"),
                size: (padded_bpr as u64) * (th as u64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut copy_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("CMDView Tiled HQ Copy"),
            });
            copy_enc.copy_texture_to_buffer(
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
                        rows_per_image: Some(th),
                    },
                },
                wgpu::Extent3d {
                    width: tw,
                    height: th,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit(std::iter::once(copy_enc.finish()));

            let slice = staging.slice(..);
            let (s_tx, s_rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = s_tx.send(res);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            s_rx.recv()
                .map_err(|e| format!("Tiled HQ channel failed: {e}"))?
                .map_err(|e| format!("Tiled HQ map failed: {e}"))?;
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| format!("Tiled HQ get_mapped_range failed: {e}"))?;

            for row in 0..th {
                let src_start = (row * padded_bpr) as usize;
                let row_bytes = &mapped[src_start..src_start + (tw * 4) as usize];
                let dst_row = (ty + row) as usize * (full_w as usize) + (tx as usize);
                for (col, px) in row_bytes.chunks_exact(4).enumerate() {
                    let a = if transparent_bg { px[3] as f32 / 255.0 } else { 1.0 };
                    out[dst_row + col] = [
                        px[0] as f32 / 255.0,
                        px[1] as f32 / 255.0,
                        px[2] as f32 / 255.0,
                        a,
                    ];
                }
            }
            drop(mapped);
            staging.unmap();

            tx += tile_max;
        }
        ty += tile_max;
    }

    Ok(out)
}
