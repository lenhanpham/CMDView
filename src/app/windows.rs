//! Quản lý cửa sổ phụ (`SubWindow`), vẽ cửa sổ chính và đồng bộ vòng đời các cửa sổ.

use super::App;
use crate::io::trajectory::Program;
use crate::render::{Buffers, Canvas};
use crate::ui::{
    rect,
    widgets::{draw_button_state, draw_tooltip_box, layout_toolbar_tooltip, ToolbarButton},
    TooltipState,
};
use std::num::NonZeroU32;
use std::rc::Rc;
use std::time::Instant;
use winit::dpi::LogicalSize;
use winit::event_loop::ActiveEventLoop;
use winit::window::{Icon, Window, WindowId};

/// Trạng thái và bề mặt vẽ dùng chung cho mọi cửa sổ phụ (Trajectory, Vibrations, Spectra).
pub(crate) struct SubWindow {
    pub(crate) window: Option<Rc<Window>>,
    pub(crate) surface: Option<softbuffer::Surface<Rc<Window>, Rc<Window>>>,
    pub(crate) mouse: (f32, f32),
    pub(crate) size: (i32, i32),
    pub(crate) btn_hover: Option<usize>,
    pub(crate) btn_focus: Option<usize>,
    pub(crate) tooltip: TooltipState,
}

impl SubWindow {
    pub(crate) fn new(default_size: (i32, i32)) -> Self {
        Self {
            window: None,
            surface: None,
            mouse: (0.0, 0.0),
            size: default_size,
            btn_hover: None,
            btn_focus: None,
            tooltip: TooltipState::default(),
        }
    }

    /// Cập nhật trạng thái hover và tooltip (kèm vùng cầu nối tránh nhấp nháy) cho thanh công cụ cửa sổ phụ.
    pub(crate) fn update_toolbar_hover_at(&mut self, btns: &[ToolbarButton<'_>], now: Instant) -> bool {
        let pt = self.mouse;
        let direct = btns.iter().position(|b| rect::contains(b.rect, pt));
        let mut changed = false;
        if direct.is_some() && self.btn_focus.take().is_some() {
            changed = true;
        }
        let scale = self.scale();
        let (cw, ch) = self.size;
        let effective = direct.or_else(|| {
            let idx = self.tooltip.active_row()?;
            let btn = btns.get(idx)?;
            if cw <= 0 || ch <= 0 {
                return None;
            }
            let (tip_r, _) = layout_toolbar_tooltip(btn.rect, &btn.tooltip, cw, ch, scale);
            if rect::contains(tip_r, pt) {
                return Some(idx);
            }
            let x0 = btn.rect.0.min(tip_r.0);
            let x1 = (btn.rect.0 + btn.rect.2).max(tip_r.0 + tip_r.2);
            let y0 = btn.rect.1.min(tip_r.1);
            let y1 = (btn.rect.1 + btn.rect.3).max(tip_r.1 + tip_r.3);
            rect::contains((x0, y0, x1 - x0, y1 - y0), pt).then_some(idx)
        });
        if effective != self.btn_hover {
            self.btn_hover = effective;
            changed = true;
        }
        let target = self.btn_hover.or(self.btn_focus);
        if self.tooltip.set_target_at(target, now, false) {
            changed = true;
        }
        changed
    }

    pub(crate) fn clear_toolbar_hover_at(&mut self, now: Instant) -> bool {
        let mut changed = self.btn_hover.take().is_some();
        let target = self.btn_focus;
        if self.tooltip.set_target_at(target, now, false) {
            changed = true;
        }
        changed
    }

    pub(crate) fn step_toolbar_focus(&mut self, count: usize, delta: isize) -> bool {
        if count == 0 {
            return false;
        }
        let n = count as isize;
        let next = match self.btn_focus {
            None => if delta >= 0 { 0 } else { (n - 1) as usize },
            Some(cur) => ((cur as isize + delta).rem_euclid(n)) as usize,
        };
        self.btn_focus = Some(next);
        self.btn_hover = None;
        self.tooltip.set_target_at(Some(next), Instant::now(), true);
        true
    }

    pub(crate) fn step_toolbar_focus_enabled(&mut self, enabled: &[bool], delta: isize) -> bool {
        let count = enabled.len();
        if count == 0 || !enabled.iter().any(|&e| e) {
            return false;
        }
        let n = count as isize;
        let step = if delta >= 0 { 1isize } else { -1isize };
        let mut cur = match self.btn_focus {
            None => if step > 0 { -1isize } else { n },
            Some(i) => i as isize,
        };
        for _ in 0..count {
            cur = (cur + step).rem_euclid(n);
            let idx = cur as usize;
            if enabled[idx] {
                self.btn_focus = Some(idx);
                self.btn_hover = None;
                self.tooltip.set_target_at(Some(idx), Instant::now(), true);
                return true;
            }
        }
        false
    }

    pub(crate) fn paint_toolbar(&self, canvas: &mut Canvas, btns: &[ToolbarButton<'_>], scale: f32) {
        for (i, b) in btns.iter().enumerate() {
            let hovered = b.enabled && (self.btn_hover == Some(i) || self.btn_focus == Some(i));
            draw_button_state(canvas, b.rect, b.label, b.active, hovered, b.enabled, scale);
        }
    }

    pub(crate) fn paint_toolbar_tooltip(&self, canvas: &mut Canvas, btns: &[ToolbarButton<'_>], scale: f32) {
        if let Some((idx, opacity)) = self.tooltip.render_state_at(Instant::now()) {
            if let Some(b) = btns.get(idx) {
                let (tip_r, lines) = layout_toolbar_tooltip(b.rect, &b.tooltip, canvas.w, canvas.h, scale);
                draw_tooltip_box(canvas, tip_r, &b.tooltip, &lines, opacity, scale);
            }
        }
    }

    pub(crate) fn is(&self, wid: WindowId) -> bool {
        self.window.as_ref().is_some_and(|w| w.id() == wid)
    }

    pub(crate) fn scale(&self) -> f32 {
        self.window
            .as_ref()
            .map_or(1.0, |w| w.scale_factor())
            .max(1.0) as f32
    }

    pub(crate) fn request_redraw(&self) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }

    pub(crate) fn set_title(&self, title: &str) {
        if let Some(w) = &self.window {
            w.set_title(title);
        }
    }

    pub(crate) fn ensure_open(&mut self, el: &ActiveEventLoop, title: &str, size: (u32, u32)) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(title)
            .with_inner_size(LogicalSize::new(size.0, size.1))
            .with_window_icon(
                Icon::from_rgba(include_bytes!("../../assets/icon.rgba").to_vec(), 64, 64).ok(),
            );
        if let Ok(win) = el.create_window(attrs) {
            let win = Rc::new(win);
            if let Ok(ctx) = softbuffer::Context::new(win.clone()) {
                if let Ok(surf) = softbuffer::Surface::new(&ctx, win.clone()) {
                    self.surface = Some(surf);
                    win.request_redraw();
                    self.window = Some(win);
                }
            }
        }
    }

    pub(crate) fn close(&mut self) -> bool {
        let was_open = self.window.is_some();
        self.surface = None;
        self.window = None;
        self.btn_hover = None;
        self.btn_focus = None;
        self.tooltip.clear();
        was_open
    }

    pub(crate) fn render_into(
        window: Option<&Rc<Window>>,
        surface: &mut softbuffer::Surface<Rc<Window>, Rc<Window>>,
        paint: impl FnOnce(&mut Canvas, f32),
    ) -> Option<(i32, i32)> {
        let win = window?;
        let size = win.inner_size();
        let (w, h) = (NonZeroU32::new(size.width)?, NonZeroU32::new(size.height)?);
        surface.resize(w, h).expect("failed to resize subwindow surface");
        let mut buffer = surface.buffer_mut().expect("failed to acquire subwindow buffer");
        buffer.fill(0xffffff);
        let mut buf = Buffers::default();
        let scale = win.scale_factor().max(1.0) as f32;
        let mut canvas = Canvas {
            px: &mut buffer,
            buf: &mut buf,
            w: w.get() as i32,
            h: h.get() as i32,
        };
        paint(&mut canvas, scale);
        buffer.present().expect("failed to present subwindow buffer");
        Some((w.get() as i32, h.get() as i32))
    }
}

impl App {
    pub(crate) fn draw(&mut self) {
        let (Some(window), Some(mut surface)) = (self.window.clone(), self.surface.take()) else {
            return;
        };
        let size = window.inner_size();
        if let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) {
            surface.resize(w, h).expect("failed to resize surface");
            let mut buffer = surface.buffer_mut().expect("failed to acquire buffer");
            buffer.fill(0xffffff);
            let mut buf = std::mem::take(&mut self.buf);
            buf.reset(buffer.len());
            let mut canvas = Canvas {
                px: &mut buffer,
                buf: &mut buf,
                w: w.get() as i32,
                h: h.get() as i32,
            };
            self.paint(&mut canvas);
            self.buf = buf;
            buffer.present().expect("failed to present buffer");
        }
        self.surface = Some(surface);
        // Ensure playback always yields after rendering so OS input/window events are never starved
        if self.traj.playing {
            let min_next = Instant::now() + std::time::Duration::from_millis(16);
            if self.traj.next_frame.is_none_or(|t| t < min_next) {
                self.traj.next_frame = Some(min_next);
            }
        }
        let info = if self.input.pick.is_empty() { self.message.clone() } else { self.measure() };
        window.set_title(&format!("CMDView | {info}"));
    }

    pub(crate) fn scale(&self) -> f32 {
        self.window.as_ref().map_or(1.0, |x| x.scale_factor()).max(1.0) as f32
    }

    pub(crate) fn sync_subwindows(&mut self, el: &ActiveEventLoop) {
        if self.plot.want && self.traj.trajectory.is_some() {
            let title = match &self.traj.trajectory {
                Some(t) if matches!(t.program, Program::Dcd | Program::Xtc | Program::Xyz | Program::Pdb | Program::Gro | Program::Xdatcar) => {
                    let kind = match t.program {
                        Program::Dcd => "DCD",
                        Program::Xtc => "XTC",
                        Program::Xyz => "XYZ",
                        Program::Pdb => "PDB",
                        Program::Gro => "GRO",
                        Program::Xdatcar => "XDATCAR",
                        _ => "Trajectory",
                    };
                    let rtag = t.range.filter(|r| r.is_sliced()).map_or_else(String::new, |r| {
                        format!(" [{}..={}, step {}]", r.start_frame, r.stop_frame, r.interval)
                    });
                    format!("CMDView — {kind} Trajectory ({} atoms, {} frames{rtag})", t.natom, t.len())
                }
                _ => "CMDView — Energy Evolution".to_string(),
            };
            self.plot.win.ensure_open(el, &title, (720, 420));
        } else if self.plot.win.close() {
            self.traj.playing = false;
        }

        if self.vib_win.want && self.vib.vibrations.is_some() {
            self.vib_win.win
                .ensure_open(el, "CMDView — Vibrational Frequencies", (540, 520));
        } else if self.vib_win.win.close() {
            self.stop_vibration_and_restore();
            self.spectra.want = false;
        }

        if self.spectra.want && self.vib.vibrations.is_some() {
            let title = self.spectra_window_title();
            self.spectra.win.ensure_open(el, title, (700, 420));
        } else {
            self.spectra.win.close();
        }

        if self.uvvis.want && self.uvvis.spectrum.is_some() {
            let title = self.uvvis_window_title();
            self.uvvis.win.ensure_open(el, &title, (780, 560));
        } else {
            self.uvvis.win.close();
        }

        if self.surf_win.want && self.fields.has_any() {
            let title = self.surface_window_title();
            self.surf_win.win.ensure_open(el, &title, (840, 620));
        } else {
            self.surf_win.win.close();
        }
    }

    pub(crate) fn request_redraw_all(&self) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
        self.plot.win.request_redraw();
        self.vib_win.win.request_redraw();
        self.spectra.win.request_redraw();
        self.uvvis.win.request_redraw();
        self.surf_win.win.request_redraw();
    }
}
