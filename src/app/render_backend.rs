//! Backend facade isolating `App` from concrete 3D rendering implementations (CPU / `wgpu` GPU).

use crate::render::cpu::{draw_frame, upscale_nearest, CpuScratch};
use crate::render::scene::SceneFrame;
use crate::render::{Buffers, Canvas};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Instant;
use winit::window::Window;

/// Outcome of presenting a frame to the main window.
pub(crate) enum DrawOutcome {
    Presented(f32),
    Skipped,
    #[cfg(feature = "gpu")]
    Fallback(String),
}

/// Pure-CPU `softbuffer` backend owning the window surface, depth/AA buffers, and dynamic-res scratch.
#[derive(Default)]
pub(crate) struct CpuBackend {
    surface: Option<softbuffer::Surface<Arc<Window>, Arc<Window>>>,
    buf: Buffers,
    low_px: Vec<u32>,
    low_buf: Buffers,
    scratch: CpuScratch,
}

impl CpuBackend {
    pub(crate) fn attach_window(&mut self, window: &Arc<Window>) {
        let context =
            softbuffer::Context::new(window.clone()).expect("failed to create graphics context");
        self.surface = Some(
            softbuffer::Surface::new(&context, window.clone())
                .expect("failed to create drawing surface"),
        );
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn detach_window(&mut self) {
        self.surface = None;
    }

    pub(crate) fn draw_window(
        &mut self,
        window: &Arc<Window>,
        frame: &SceneFrame<'_>,
        dynamic_div: i32,
        paint_overlay: impl FnMut(&mut Canvas<'_>),
    ) -> DrawOutcome {
        let Some(surface) = self.surface.as_mut() else {
            return DrawOutcome::Skipped;
        };
        let size = window.inner_size();
        let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) else {
            return DrawOutcome::Skipped;
        };
        let t0 = Instant::now();
        surface.resize(w, h).expect("failed to resize surface");
        let mut buffer = surface.buffer_mut().expect("failed to acquire buffer");
        let (wi, hi) = (w.get() as i32, h.get() as i32);
        let mut canvas = Canvas {
            px: &mut buffer,
            buf: &mut self.buf,
            w: wi,
            h: hi,
        };
        draw_into_canvas_inner(
            &mut canvas,
            frame,
            dynamic_div,
            &mut self.low_px,
            &mut self.low_buf,
            &mut self.scratch,
            paint_overlay,
        );
        buffer.present().expect("failed to present buffer");
        DrawOutcome::Presented(t0.elapsed().as_secs_f32() * 1000.0)
    }

    #[cfg(test)]
    pub(crate) fn draw_into_canvas(
        &mut self,
        canvas: &mut Canvas<'_>,
        frame: &SceneFrame<'_>,
        dynamic_div: i32,
        paint_overlay: impl FnMut(&mut Canvas<'_>),
    ) {
        draw_into_canvas_inner(
            canvas,
            frame,
            dynamic_div,
            &mut self.low_px,
            &mut self.low_buf,
            &mut self.scratch,
            paint_overlay,
        );
    }

    pub(crate) fn render_offscreen(
        &mut self,
        w: i32,
        h: i32,
        frame: &SceneFrame<'_>,
        mut paint_overlay: impl FnMut(&mut Canvas<'_>),
    ) -> Vec<u32> {
        let bg = frame.look.background.primary_rgb();
        let mut px = vec![bg; (w.max(1) * h.max(1)) as usize];
        let mut buf = Buffers::default();
        buf.reset(px.len());
        let mut canvas = Canvas {
            px: &mut px,
            buf: &mut buf,
            w,
            h,
        };
        draw_frame(&mut canvas, frame, &mut self.scratch);
        paint_overlay(&mut canvas);
        px
    }
}

fn draw_into_canvas_inner(
    canvas: &mut Canvas<'_>,
    frame: &SceneFrame<'_>,
    dynamic_div: i32,
    low_px: &mut Vec<u32>,
    low_buf: &mut Buffers,
    scratch: &mut CpuScratch,
    mut paint_overlay: impl FnMut(&mut Canvas<'_>),
) {
    if dynamic_div > 1 && canvas.w >= 128 && canvas.h >= 128 {
        let lw = (canvas.w / dynamic_div).max(1);
        let lh = (canvas.h / dynamic_div).max(1);
        let low_len = (lw * lh) as usize;
        if low_px.len() != low_len {
            low_px.resize(low_len, 0xffffff);
        }
        low_px.fill(0xffffff);
        low_buf.reset(low_len);

        let mut low_cam = frame.camera;
        low_cam.viewport = (lw, lh);
        low_cam.ratio = 1.0 / dynamic_div as f32;
        let low_frame = SceneFrame {
            camera: low_cam,
            atoms: frame.atoms,
            atom_style: frame.atom_style,
            bonds: frame.bonds,
            arrows: frame.arrows,
            cell_corners: frame.cell_corners,
            labels: frame.labels,
            surfaces: frame.surfaces,
            iso_preview: None,
            show_axes: frame.show_axes,
            ui_scale: frame.ui_scale,
            look: frame.look,
            revs: frame.revs,
            bands_override: frame.bands_override,
        };
        {
            let mut low_canvas = Canvas {
                px: low_px,
                buf: low_buf,
                w: lw,
                h: lh,
            };
            draw_frame(&mut low_canvas, &low_frame, scratch);
        }
        upscale_nearest(low_px, lw, lh, canvas.px, canvas.w, canvas.h);
        paint_overlay(canvas);
    } else {
        canvas.px.fill(0xffffff);
        canvas.buf.reset(canvas.px.len());
        draw_frame(canvas, frame, scratch);
        paint_overlay(canvas);
    }
}

/// Active 3D rendering backend (hot-switchable between CPU and GPU).
pub(crate) enum RenderBackend {
    Cpu(CpuBackend),
    #[cfg(feature = "gpu")]
    Gpu(Box<crate::render::gpu::GpuBackend>),
}

impl Default for RenderBackend {
    fn default() -> Self {
        RenderBackend::Cpu(CpuBackend::default())
    }
}

impl RenderBackend {
    pub(crate) fn is_gpu(&self) -> bool {
        #[cfg(feature = "gpu")]
        if matches!(self, RenderBackend::Gpu(_)) {
            return true;
        }
        false
    }

    pub(crate) fn is_tier_a(&self) -> bool {
        #[cfg(feature = "gpu")]
        if let RenderBackend::Gpu(gpu) = self {
            return gpu.ctx.tier == crate::gpu::probe::GpuTier::TierA;
        }
        false
    }

    pub(crate) fn status_line(&self, cpu_reason: &str) -> String {
        match self {
            RenderBackend::Cpu(_) => {
                if cpu_reason.is_empty() {
                    "CPU (Software)".to_string()
                } else {
                    format!("CPU — {cpu_reason}")
                }
            }
            #[cfg(feature = "gpu")]
            RenderBackend::Gpu(gpu) => gpu.status_line(),
        }
    }

    pub(crate) fn attach_window(&mut self, window: &Arc<Window>) {
        match self {
            RenderBackend::Cpu(cpu) => cpu.attach_window(window),
            #[cfg(feature = "gpu")]
            RenderBackend::Gpu(gpu) => {
                let sz = window.inner_size();
                gpu.ctx.resize(sz.width, sz.height);
            }
        }
    }

    /// Drop any existing `softbuffer` surface cleanly before creating a `wgpu` swapchain on the same window.
    #[cfg(feature = "gpu")]
    pub(crate) fn detach_window(&mut self) {
        if let RenderBackend::Cpu(cpu) = self {
            cpu.detach_window();
        }
    }

    #[allow(unused_variables)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_window(
        &mut self,
        window: &Arc<Window>,
        frame: &SceneFrame<'_>,
        dynamic_div: i32,
        sample_index: u32,
        sample_count: u32,
        overlay_dirty: bool,
        paint_overlay: impl FnMut(&mut Canvas<'_>),
    ) -> DrawOutcome {
        match self {
            RenderBackend::Cpu(cpu) => cpu.draw_window(window, frame, dynamic_div, paint_overlay),
            #[cfg(feature = "gpu")]
            RenderBackend::Gpu(gpu) => {
                match gpu.draw_window(window, frame, sample_index, sample_count, overlay_dirty, paint_overlay) {
                    crate::render::gpu::GpuDrawOutcome::Presented(ms) => DrawOutcome::Presented(ms),
                    crate::render::gpu::GpuDrawOutcome::Skipped => DrawOutcome::Skipped,
                    crate::render::gpu::GpuDrawOutcome::Fallback(r) => DrawOutcome::Fallback(r),
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn draw_into_canvas(
        &mut self,
        canvas: &mut Canvas<'_>,
        frame: &SceneFrame<'_>,
        dynamic_div: i32,
        paint_overlay: impl FnMut(&mut Canvas<'_>),
    ) {
        match self {
            RenderBackend::Cpu(cpu) => {
                cpu.draw_into_canvas(canvas, frame, dynamic_div, paint_overlay)
            }
            #[cfg(feature = "gpu")]
            RenderBackend::Gpu(_) => {
                let mut cpu = CpuBackend::default();
                cpu.draw_into_canvas(canvas, frame, dynamic_div, paint_overlay);
            }
        }
    }

    /// Capture the exact live viewport (GPU or CPU) as `0x00RRGGBB` pixels for direct live PNG export.
    pub(crate) fn capture_live_rgb(
        &mut self,
        w: i32,
        h: i32,
        frame: &SceneFrame<'_>,
        paint_overlay: impl FnMut(&mut Canvas<'_>),
    ) -> Vec<u32> {
        match self {
            RenderBackend::Cpu(cpu) => cpu.render_offscreen(w, h, frame, paint_overlay),
            #[cfg(feature = "gpu")]
            RenderBackend::Gpu(gpu) => match gpu.capture_live_rgb(w.max(1) as u32, h.max(1) as u32, frame) {
                Ok(px) => px,
                Err(err) => {
                    crate::platform::log_error(&format!("GPU live capture failed ({err}); falling back to CPU"));
                    let mut cpu = CpuBackend::default();
                    cpu.render_offscreen(w, h, frame, paint_overlay)
                }
            },
        }
    }

    pub(crate) fn render_offscreen(
        &mut self,
        w: i32,
        h: i32,
        frame: &SceneFrame<'_>,
        paint_overlay: impl FnMut(&mut Canvas<'_>),
    ) -> Vec<u32> {
        match self {
            RenderBackend::Cpu(cpu) => cpu.render_offscreen(w, h, frame, paint_overlay),
            #[cfg(feature = "gpu")]
            RenderBackend::Gpu(_) => {
                // Phase 2 uses CPU offscreen path until GPU 3D/tiled export lands in Phases 3 & 5.
                let mut cpu = CpuBackend::default();
                cpu.render_offscreen(w, h, frame, paint_overlay)
            }
        }
    }
}
