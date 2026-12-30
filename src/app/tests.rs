//! Bộ kiểm thử cấp ứng dụng cho `App`.

#[cfg(feature = "gpu")]
mod compute_parity_tests;
mod gpu_fallback_tests;
mod interaction_tests;
mod perf_golden_tests;
mod render_tests;
mod surface_tests;
mod trajectory_tests;
mod uvvis_tests;
mod vibration_tests;

use super::App;
use crate::chem::bonds::Method;
use crate::chem::{element, len, sub};
use crate::io::formats;
use crate::render::{Buffers, Canvas};

pub(super) fn render(app: &mut App, w: i32, h: i32) -> Vec<u32> {
    let mut px = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();
    buf.reset(px.len());
    let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
    app.paint(&mut canvas);
    px
}

pub(super) fn load_xyz(text: &str) -> App {
    let mut app = App::new();
    let formats::Structure { mut atoms, bonds: file_bonds, cell } = formats::parse("xyz", text).unwrap();
    let n = atoms.len() as f32;
    let center = atoms.iter().fold([0.0; 3], |c, a| [c[0] + a.p[0] / n, c[1] + a.p[1] / n, c[2] + a.p[2] / n]);
    for a in &mut atoms { a.p = sub(a.p, center); }
    app.mol.origin = center;
    app.mol.cell = cell;
    app.view.size = atoms.iter().map(|a| len(a.p)).fold(1.0, f32::max) + 1.0;
    for i in 0..atoms.len() {
        for j in i + 1..atoms.len() {
            let (a, b) = (&atoms[i], &atoms[j]);
            if a.s == "H" && b.s == "H" { continue; }
            let max = element(&a.s).1 + element(&b.s).1 + 0.4;
            let d = len(sub(a.p, b.p));
            if d > 0.4 && d < max { app.mol.pairs.push((i, j)); }
        }
    }
    app.mol.atoms = atoms;
    app.mol.file_bonds = file_bonds;
    app.mol.method = Method::Valence;
    app.perceive();
    app.view.axes = false;
    app
}
