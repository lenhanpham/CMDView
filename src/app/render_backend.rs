//! Backend facade isolating `App` from concrete 3D rendering implementations (CPU / `wgpu` GPU).

use crate::render::cpu::{draw_frame, draw_frame_ex, CpuScratch};
use crate::render::cpu_shading::{
    cpu_frame_signature, downsample_2x2_par, fill_background, upscale_bilinear_par,
};
use crate::render::scene::SceneFrame;
use crate::render::{recommended_bands, Buffers, Canvas};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Instant;
use winit::window::Window;

/// Maximum viewport pixel count (`2560 x 1600`) eligible for one-shot `2x2` idle CPU supersampling.
pub(crate) const CPU_IDLE_SSAA_MAX_PIXELS: usize = 2560 * 1600;

/// Outcome of presenting a frame to the main window.
pub(crate) enum DrawOutcome {
    Presented(f32),
    Skipped,
    #[cfg(feature = "gpu")]
    Fallback(String),
}

/// Pure-CPU `softbuffer` backend owning the window surface, depth/AA buffers, dynamic-res scratch,
/// and cached one-shot `2x2` idle supersampled 3D scene buffer.
#[derive(Default)]
pub(crate) struct CpuBackend {
    surface: Option<softbuffer::Surface<Arc<Window>, Arc<Window>>>,
    buf: Buffers,
    low_px: Vec<u32>,
    low_buf: Buffers,
    scratch: CpuScratch,
    ssaa_cache_sig: Option<u64>,
    ssaa_size: (i32, i32),
    ssaa_resolved_px: Vec<u32>,
    ssaa_hi_px: Vec<u32>,
    ssaa_hi_buf: Buffers,
    #[cfg(test)]
    ssaa_renders: u64,
    #[cfg(test)]
    ssaa_hits: u64,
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

    pub(crate) fn invalidate_ssaa_cache(&mut self) {
        self.ssaa_cache_sig = None;
    }

    pub(crate) fn has_valid_ssaa_cache(&self) -> bool {
        self.ssaa_cache_sig.is_some()
    }

    #[cfg(test)]
    pub(crate) fn ssaa_stats(&self) -> (u64, u64) {
        (self.ssaa_renders, self.ssaa_hits)
    }

    #[cfg(test)]
    pub(crate) fn ssaa_scratch_bytes(&self) -> usize {
        self.ssaa_hi_px.capacity() * std::mem::size_of::<u32>()
            + self.ssaa_hi_buf.z.capacity() * std::mem::size_of::<f32>()
            + self.ssaa_hi_buf.oit_px.capacity() * std::mem::size_of::<[u32; 4]>()
    }

    pub(crate) fn draw_window(
        &mut self,
        window: &Arc<Window>,
        frame: &SceneFrame<'_>,
        dynamic_div: i32,
        sample_count: u32,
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
        let state = CpuDrawBuffers {
            low_px: &mut self.low_px,
            low_buf: &mut self.low_buf,
            scratch: &mut self.scratch,
            ssaa_cache_sig: &mut self.ssaa_cache_sig,
            ssaa_size: &mut self.ssaa_size,
            ssaa_resolved_px: &mut self.ssaa_resolved_px,
            ssaa_hi_px: &mut self.ssaa_hi_px,
            ssaa_hi_buf: &mut self.ssaa_hi_buf,
            #[cfg(test)]
            ssaa_renders: &mut self.ssaa_renders,
            #[cfg(test)]
            ssaa_hits: &mut self.ssaa_hits,
        };
        draw_into_canvas_inner(&mut canvas, frame, dynamic_div, sample_count, state, paint_overlay);
        buffer.present().expect("failed to present buffer");
        DrawOutcome::Presented(t0.elapsed().as_secs_f32() * 1000.0)
    }

    #[cfg(test)]
    pub(crate) fn draw_into_canvas_samples(
        &mut self,
        canvas: &mut Canvas<'_>,
        frame: &SceneFrame<'_>,
        dynamic_div: i32,
        sample_count: u32,
        paint_overlay: impl FnMut(&mut Canvas<'_>),
    ) {
        let state = CpuDrawBuffers {
            low_px: &mut self.low_px,
            low_buf: &mut self.low_buf,
            scratch: &mut self.scratch,
            ssaa_cache_sig: &mut self.ssaa_cache_sig,
            ssaa_size: &mut self.ssaa_size,
            ssaa_resolved_px: &mut self.ssaa_resolved_px,
            ssaa_hi_px: &mut self.ssaa_hi_px,
            ssaa_hi_buf: &mut self.ssaa_hi_buf,
            #[cfg(test)]
            ssaa_renders: &mut self.ssaa_renders,
            #[cfg(test)]
            ssaa_hits: &mut self.ssaa_hits,
        };
        draw_into_canvas_inner(canvas, frame, dynamic_div, sample_count, state, paint_overlay);
    }

    pub(crate) fn render_offscreen(
        &mut self,
        w: i32,
        h: i32,
        frame: &SceneFrame<'_>,
        mut paint_overlay: impl FnMut(&mut Canvas<'_>),
    ) -> Vec<u32> {
        let mut px = vec![0u32; (w.max(1) * h.max(1)) as usize];
        let bands = frame
            .bands_override
            .unwrap_or_else(|| recommended_bands(h, (w.max(1) * h.max(1)) as usize / 256));
        fill_background(&mut px, w, h, frame.look.background, bands);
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

struct CpuDrawBuffers<'a> {
    low_px: &'a mut Vec<u32>,
    low_buf: &'a mut Buffers,
    scratch: &'a mut CpuScratch,
    ssaa_cache_sig: &'a mut Option<u64>,
    ssaa_size: &'a mut (i32, i32),
    ssaa_resolved_px: &'a mut Vec<u32>,
    ssaa_hi_px: &'a mut Vec<u32>,
    ssaa_hi_buf: &'a mut Buffers,
    #[cfg(test)]
    ssaa_renders: &'a mut u64,
    #[cfg(test)]
    ssaa_hits: &'a mut u64,
}

fn draw_into_canvas_inner(
    canvas: &mut Canvas<'_>,
    frame: &SceneFrame<'_>,
    dynamic_div: i32,
    sample_count: u32,
    st: CpuDrawBuffers<'_>,
    mut paint_overlay: impl FnMut(&mut Canvas<'_>),
) {
    let bands = frame
        .bands_override
        .unwrap_or_else(|| recommended_bands(canvas.h, canvas.px.len() / 256));

    if dynamic_div > 1 && canvas.w >= 128 && canvas.h >= 128 {
        *st.ssaa_cache_sig = None;
        let lw = (canvas.w / dynamic_div).max(1);
        let lh = (canvas.h / dynamic_div).max(1);
        let low_len = (lw * lh) as usize;
        if st.low_px.len() != low_len {
            st.low_px.resize(low_len, 0xffffff);
        }
        let low_bands = frame
            .bands_override
            .unwrap_or_else(|| recommended_bands(lh, low_len / 256));
        fill_background(st.low_px, lw, lh, frame.look.background, low_bands);
        st.low_buf.reset(low_len);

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
                px: st.low_px,
                buf: st.low_buf,
                w: lw,
                h: lh,
            };
            draw_frame_ex(&mut low_canvas, &low_frame, st.scratch, false);
        }
        upscale_bilinear_par(st.low_px, lw, lh, canvas.px, canvas.w, canvas.h, bands);
        paint_overlay(canvas);
        return;
    }

    let total_px = (canvas.w.max(0) as usize) * (canvas.h.max(0) as usize);
    let sig = cpu_frame_signature(canvas.w, canvas.h, frame);

    // 1. Stationary 3D scene cache hit (e.g. menu hover / tooltip fade after idle 2x2 refinement).
    if *st.ssaa_cache_sig == Some(sig)
        && *st.ssaa_size == (canvas.w, canvas.h)
        && st.ssaa_resolved_px.len() == total_px
        && canvas.px.len() >= total_px
    {
        canvas.px[..total_px].copy_from_slice(st.ssaa_resolved_px);
        #[cfg(test)]
        {
            *st.ssaa_hits += 1;
        }
        paint_overlay(canvas);
        return;
    }

    // 2. One-shot idle `2x2` supersampled AA refinement pass (`4x` area average, 0% idle CPU thereafter).
    if sample_count >= 4 && canvas.w > 0 && canvas.h > 0 && total_px <= CPU_IDLE_SSAA_MAX_PIXELS {
        let hw = canvas.w * 2;
        let hh = canvas.h * 2;
        let hi_len = (hw as usize) * (hh as usize);
        if st.ssaa_hi_px.len() != hi_len {
            st.ssaa_hi_px.resize(hi_len, 0xffffff);
        }
        let hi_bands = frame
            .bands_override
            .unwrap_or_else(|| recommended_bands(hh, hi_len / 256));
        fill_background(st.ssaa_hi_px, hw, hh, frame.look.background, hi_bands);
        st.ssaa_hi_buf.reset(hi_len);

        let mut hi_cam = frame.camera;
        hi_cam.viewport = (hw, hh);
        hi_cam.ratio = frame.camera.ratio * 2.0;
        hi_cam.export_override = frame
            .camera
            .export_override
            .map(|(k, px, py)| (k * 2.0, px * 2.0, py * 2.0));
        let hi_frame = SceneFrame {
            camera: hi_cam,
            atoms: frame.atoms,
            atom_style: frame.atom_style,
            bonds: frame.bonds,
            arrows: frame.arrows,
            cell_corners: frame.cell_corners,
            labels: frame.labels,
            surfaces: frame.surfaces,
            iso_preview: None,
            show_axes: frame.show_axes,
            ui_scale: frame.ui_scale * 2.0,
            look: frame.look,
            revs: frame.revs,
            bands_override: frame.bands_override,
        };
        {
            let mut hi_canvas = Canvas {
                px: st.ssaa_hi_px,
                buf: st.ssaa_hi_buf,
                w: hw,
                h: hh,
            };
            draw_frame_ex(&mut hi_canvas, &hi_frame, st.scratch, false);
        }
        if st.ssaa_resolved_px.len() != total_px {
            st.ssaa_resolved_px.resize(total_px, 0xffffff);
        }
        downsample_2x2_par(
            st.ssaa_hi_px,
            hw,
            hh,
            st.ssaa_resolved_px,
            canvas.w,
            canvas.h,
            bands,
        );
        // Release transient `2x2` high-res scratch buffers immediately after resolve so idle memory stays tiny.
        *st.ssaa_hi_px = Vec::new();
        *st.ssaa_hi_buf = Buffers::default();
        canvas.px[..total_px].copy_from_slice(st.ssaa_resolved_px);
        *st.ssaa_cache_sig = Some(sig);
        *st.ssaa_size = (canvas.w, canvas.h);
        #[cfg(test)]
        {
            *st.ssaa_renders += 1;
        }
        paint_overlay(canvas);
        return;
    }

    // 3. Live 1x render (invalidates stale 2x2 cache whenever 3D scene/camera/settings mutated).
    *st.ssaa_cache_sig = None;
    fill_background(canvas.px, canvas.w, canvas.h, frame.look.background, bands);
    canvas.buf.reset(canvas.px.len());
    draw_frame(canvas, frame, st.scratch);
    paint_overlay(canvas);
}

/// Active 3D rendering backend (hot-switchable between CPU and GPU).
pub(crate) enum RenderBackend {
    Cpu(Box<CpuBackend>),
    #[cfg(feature = "gpu")]
    Gpu(Box<crate::render::gpu::GpuBackend>),
}

impl Default for RenderBackend {
    fn default() -> Self {
        RenderBackend::Cpu(Box::default())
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
            RenderBackend::Cpu(cpu) => {
                cpu.draw_window(window, frame, dynamic_div, sample_count, paint_overlay)
            }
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

    pub(crate) fn invalidate_cpu_ssaa_cache(&mut self) {
        match self {
            RenderBackend::Cpu(cpu) => cpu.invalidate_ssaa_cache(),
            #[cfg(feature = "gpu")]
            RenderBackend::Gpu(_) => {}
        }
    }

    pub(crate) fn has_valid_cpu_ssaa_cache(&self) -> bool {
        match self {
            RenderBackend::Cpu(cpu) => cpu.has_valid_ssaa_cache(),
            #[cfg(feature = "gpu")]
            RenderBackend::Gpu(_) => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn cpu_ssaa_stats(&self) -> (u64, u64) {
        match self {
            RenderBackend::Cpu(cpu) => cpu.ssaa_stats(),
            #[cfg(feature = "gpu")]
            RenderBackend::Gpu(_) => (0, 0),
        }
    }

    #[cfg(test)]
    pub(crate) fn cpu_ssaa_scratch_bytes(&self) -> usize {
        match self {
            RenderBackend::Cpu(cpu) => cpu.ssaa_scratch_bytes(),
            #[cfg(feature = "gpu")]
            RenderBackend::Gpu(_) => 0,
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
        self.draw_into_canvas_samples(canvas, frame, dynamic_div, 1, paint_overlay);
    }

    #[cfg(test)]
    pub(crate) fn draw_into_canvas_samples(
        &mut self,
        canvas: &mut Canvas<'_>,
        frame: &SceneFrame<'_>,
        dynamic_div: i32,
        sample_count: u32,
        paint_overlay: impl FnMut(&mut Canvas<'_>),
    ) {
        match self {
            RenderBackend::Cpu(cpu) => {
                cpu.draw_into_canvas_samples(canvas, frame, dynamic_div, sample_count, paint_overlay)
            }
            #[cfg(feature = "gpu")]
            RenderBackend::Gpu(_) => {
                let mut cpu = CpuBackend::default();
                cpu.draw_into_canvas_samples(canvas, frame, dynamic_div, sample_count, paint_overlay);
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
