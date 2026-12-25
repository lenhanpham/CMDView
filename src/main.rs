#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod app;
mod chem;
#[cfg(feature = "gpu")]
mod gpu;
mod io;
mod platform;
mod render;
mod surface;
mod ui;

use app::settings::CliOptions;
use app::App;
use winit::event_loop::EventLoop;

fn main() {
    std::panic::set_hook(Box::new(|info| platform::report(&info.to_string())));
    let cli = CliOptions::parse_args(std::env::args_os());
    let mut app = App::new_with_cli(cli.renderer);
    if let Some(path) = &cli.file {
        app.open(path);
    }
    if let Err(e) = EventLoop::new().and_then(|el| el.run_app(&mut app)) {
        platform::report(&e.to_string());
    }
}
