#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
// Vẽ hoàn toàn bằng CPU (softbuffer): không cần OpenGL, DirectX hay driver GPU
mod app;
mod chem;
mod io;
mod platform;
mod render;
mod surface;
mod ui;

use app::App;
use std::path::Path;
use winit::event_loop::EventLoop;

fn main() {
    std::panic::set_hook(Box::new(|info| platform::report(&info.to_string())));
    let mut app = App::new();
    if let Some(path) = std::env::args_os().nth(1) {
        app.open(Path::new(&path));
    }
    if let Err(e) = EventLoop::new().and_then(|el| el.run_app(&mut app)) {
        platform::report(&e.to_string());
    }
}
