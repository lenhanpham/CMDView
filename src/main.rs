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
    if cli.reset_gpu_compute {
        let _ = app::settings::reset_gpu_compute();
    }
    let mut app = App::new_with_cli(cli.renderer, cli.compute);
    let el = match EventLoop::<app::UserEvent>::with_user_event().build() {
        Ok(el) => el,
        Err(e) => {
            platform::report(&e.to_string());
            return;
        }
    };
    app.set_waker(app::Waker::new(el.create_proxy()));
    if let Some(path) = &cli.file {
        app.open(path);
    }
    if let Err(e) = el.run_app(&mut app) {
        platform::report(&e.to_string());
    }
}
