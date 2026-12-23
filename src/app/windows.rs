//! Quản lý cửa sổ phụ (`SubWindow`), vẽ cửa sổ chính và đồng bộ vòng đời các cửa sổ.

use super::App;
use crate::io::trajectory::Program;
use crate::render::{Buffers, Canvas};
use std::num::NonZeroU32;
use std::rc::Rc;
use winit::dpi::LogicalSize;
use winit::event_loop::ActiveEventLoop;
use winit::window::{Icon, Window, WindowId};

/// Trạng thái và bề mặt vẽ dùng chung cho mọi cửa sổ phụ (Trajectory, Vibrations, IR).
pub(crate) struct SubWindow {
    pub(crate) window: Option<Rc<Window>>,
    pub(crate) surface: Option<softbuffer::Surface<Rc<Window>, Rc<Window>>>,
    pub(crate) mouse: (f32, f32),
    pub(crate) size: (i32, i32),
}

impl SubWindow {
    pub(crate) fn new(default_size: (i32, i32)) -> Self {
        Self {
            window: None,
            surface: None,
            mouse: (0.0, 0.0),
            size: default_size,
        }
    }

    pub(crate) fn is(&self, wid: WindowId) -> bool {
        self.window.as_ref().is_some_and(|w| w.id() == wid)
    }

    pub(crate) fn scale(&self) -> i32 {
        self.window
            .as_ref()
            .map_or(1.0, |w| w.scale_factor())
            .round()
            .max(1.0) as i32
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
        was_open
    }

    pub(crate) fn render_into(
        window: Option<&Rc<Window>>,
        surface: &mut softbuffer::Surface<Rc<Window>, Rc<Window>>,
        paint: impl FnOnce(&mut Canvas, i32),
    ) -> Option<(i32, i32)> {
        let win = window?;
        let size = win.inner_size();
        let (w, h) = (NonZeroU32::new(size.width)?, NonZeroU32::new(size.height)?);
        surface.resize(w, h).expect("failed to resize subwindow surface");
        let mut buffer = surface.buffer_mut().expect("failed to acquire subwindow buffer");
        buffer.fill(0xffffff);
        let mut buf = Buffers::default();
        let scale = win.scale_factor().round().max(1.0) as i32;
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
        let info = if self.input.pick.is_empty() { self.message.clone() } else { self.measure() };
        window.set_title(&format!("CMDView | {info}"));
    }

    pub(crate) fn scale(&self) -> i32 {
        self.window.as_ref().map_or(1.0, |x| x.scale_factor()).round().max(1.0) as i32
    }

    pub(crate) fn sync_subwindows(&mut self, el: &ActiveEventLoop) {
        if self.plot.want && self.traj.trajectory.is_some() {
            let title = match &self.traj.trajectory {
                Some(t) if matches!(t.program, Program::Dcd | Program::Xyz | Program::Pdb) => {
                    let kind = match t.program {
                        Program::Dcd => "DCD",
                        Program::Xyz => "XYZ",
                        Program::Pdb => "PDB",
                        _ => "Trajectory",
                    };
                    let rtag = t.range.filter(|r| r.is_sliced()).map_or_else(String::new, |r| {
                        format!(" [{}..={}, step {}]", r.start_frame, r.stop_frame, r.interval)
                    });
                    format!("CMDView — {kind} Trajectory ({} atoms, {} frames{rtag})", t.natom, t.len())
                }
                _ => "CMDView — Energy Evolution".to_string(),
            };
            self.plot.win.ensure_open(el, &title, (680, 420));
        } else if self.plot.win.close() {
            self.traj.playing = false;
        }

        if self.vib_win.want && self.vib.vibrations.is_some() {
            self.vib_win.win
                .ensure_open(el, "CMDView — Vibrational Frequencies", (540, 520));
        } else if self.vib_win.win.close() {
            self.stop_vibration_and_restore();
            self.ir.want = false;
        }

        if self.ir.want && self.vib.vibrations.is_some() {
            self.ir.win
                .ensure_open(el, "CMDView — IR Spectrum", (680, 400));
        } else {
            self.ir.win.close();
        }
    }

    pub(crate) fn request_redraw_all(&self) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
        self.plot.win.request_redraw();
        self.vib_win.win.request_redraw();
        self.ir.win.request_redraw();
    }
}
