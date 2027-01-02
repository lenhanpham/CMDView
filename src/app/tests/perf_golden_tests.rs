//! Synthetic structure benchmarks and golden-image regression tests (Phase 0 baseline).

use super::{load_xyz, render};
use crate::app::{App, Style};
use crate::chem::bonds::{Bond, Method};
use crate::chem::grid::{FieldKind, ScalarGrid};
use crate::chem::Atom;
use crate::io::trajectory::Program;
use crate::io::vibrations::{VibMode, Vibrations};
use crate::render::{Buffers, Canvas};
use crate::surface::{SurfacePreset, TransparencyMode};
use std::time::Instant;

const GOLDEN_W: i32 = 320;
const GOLDEN_H: i32 = 240;

/// Exact rational orthogonal rotation matrix (no libm sin/cos drift across platforms).
/// Product of Ry(3/5, 4/5) and Rx(7/25, 24/25): exact IEEE-754 f32 entries.
const FIXED_ROT: [[f32; 3]; 3] = [
    [0.8, 0.168, 0.576],
    [0.0, 0.96, -0.28],
    [-0.6, 0.224, 0.768],
];

/// Generate a deterministic synthetic 3D molecular lattice with `target_atoms` atoms and bonds.
pub(super) fn synthetic_lattice_app(target_atoms: usize) -> App {
    let side = ((target_atoms as f64).cbrt().ceil() as usize).max(2);
    let spacing = 1.54_f32;
    let elems = ["C", "N", "O", "C", "H", "Fe", "C", "S"];

    let mut atoms = Vec::with_capacity(target_atoms);
    let mut grid_idx = vec![usize::MAX; side * side * side];
    'outer: for ix in 0..side {
        for iy in 0..side {
            for iz in 0..side {
                let id = atoms.len();
                if id >= target_atoms {
                    break 'outer;
                }
                let s = elems[(ix * 7 + iy * 3 + iz * 5) % elems.len()];
                atoms.push(Atom {
                    s: s.to_string(),
                    p: [ix as f32 * spacing, iy as f32 * spacing, iz as f32 * spacing],
                });
                grid_idx[(ix * side + iy) * side + iz] = id;
            }
        }
    }

    // Build nearest-neighbor bonds directly (O(N)) so 100k-atom setup finishes in milliseconds.
    let mut bonds = Vec::with_capacity(atoms.len() * 3);
    for ix in 0..side {
        for iy in 0..side {
            for iz in 0..side {
                let a = grid_idx[(ix * side + iy) * side + iz];
                if a == usize::MAX {
                    continue;
                }
                let neighbors = [
                    (ix + 1 < side).then(|| grid_idx[((ix + 1) * side + iy) * side + iz]),
                    (iy + 1 < side).then(|| grid_idx[(ix * side + iy + 1) * side + iz]),
                    (iz + 1 < side).then(|| grid_idx[(ix * side + iy) * side + iz + 1]),
                ];
                for nb in neighbors.into_iter().flatten() {
                    if nb != usize::MAX {
                        let order = if (a + nb) % 11 == 0 { 2 } else { 1 };
                        bonds.push(Bond {
                            a,
                            b: nb,
                            order,
                            aromatic: false,
                            dative: false,
                            side: [0.0, 1.0, 0.0],
                        });
                    }
                }
            }
        }
    }

    let mut app = App::new();
    let cell_len = (side as f64) * (spacing as f64);
    app.mol.atoms = atoms;
    app.mol.bonds = bonds;
    app.mol.cell = Some([cell_len, cell_len, cell_len, 90.0, 90.0, 90.0]);
    app.mol.method = Method::Single;
    app.view.show_menu = false;
    app.view.axes = false;
    app.view.show_cell = true;
    app.reset();
    app.view.rot = FIXED_ROT;
    app
}

/// Small multi-bond organic + metal complex used across golden rendering scenes.
fn reference_molecule_xyz() -> &'static str {
    "12\n\n\
     C  0.000  1.395  0.000\n\
     C  1.208  0.698  0.000\n\
     C  1.208 -0.698  0.000\n\
     C  0.000 -1.395  0.000\n\
     C -1.208 -0.698  0.000\n\
     C -1.208  0.698  0.000\n\
     N  0.000  2.780  0.250\n\
     O  2.420  1.380 -0.350\n\
     H  2.140 -1.240  0.000\n\
     H  0.000 -2.480  0.000\n\
     H -2.140 -1.240  0.000\n\
     Fe -2.500 1.600  0.650\n"
}

fn golden_scene_ball_stick() -> App {
    let mut app = load_xyz(reference_molecule_xyz());
    // Add one dative bond to Fe and one double bond to O so all bond styles are exercised.
    if let Some(b) = app.mol.bonds.iter_mut().find(|b| {
        app.mol.atoms[b.a].s == "Fe" || app.mol.atoms[b.b].s == "Fe"
    }) {
        b.dative = true;
        b.order = 1;
    }
    if let Some(b) = app.mol.bonds.iter_mut().find(|b| {
        app.mol.atoms[b.a].s == "O" || app.mol.atoms[b.b].s == "O"
    }) {
        b.order = 2;
    }
    app.view.show_menu = false;
    app.view.axes = false;
    app.view.style = Style::BallAndStick;
    app.view.rot = FIXED_ROT;
    app
}

fn golden_scene_sphere() -> App {
    let mut app = golden_scene_ball_stick();
    app.view.style = Style::Sphere;
    app
}

fn golden_scene_stick_picked() -> App {
    let mut app = golden_scene_ball_stick();
    app.view.style = Style::Stick;
    app.input.pick = vec![0, 7, 11];
    app
}

fn golden_scene_labels() -> App {
    let mut app = golden_scene_ball_stick();
    app.view.symbols = true;
    app.view.numbers = true;
    app
}

fn golden_scene_cell_vectors() -> App {
    let mut app = golden_scene_ball_stick();
    app.mol.cell = Some([7.0, 6.5, 5.0, 90.0, 95.0, 90.0]);
    app.view.show_cell = true;
    let disp: Vec<[f32; 3]> = (0..app.mol.atoms.len())
        .map(|i| {
            let s = if i % 2 == 0 { 0.85 } else { -0.75 };
            [s * 0.6, s * 0.4, -s * 0.5]
        })
        .collect();
    app.vib.vibrations = Some(Vibrations {
        program: Program::Gaussian,
        base_atoms: app.mol.atoms.clone(),
        modes: vec![VibMode {
            index: 1,
            freq_cm1: 1520.0,
            symmetry: "A1".into(),
            ir_intensity: Some(80.0),
            raman_activity: None,
            disp,
        }],
    });
    app.vib.mode = Some(0);
    app.vib.vectors = true;
    app.vib.amp = 0.5;
    app.reset();
    app.view.rot = FIXED_ROT;
    app
}

fn make_dipole_grid(n: usize, half_bohr: f64) -> ScalarGrid {
    let step = (2.0 * half_bohr) / (n as f64 - 1.0);
    let mut data = Vec::with_capacity(n * n * n);
    for i in 0..n {
        let x = -half_bohr + i as f64 * step;
        for j in 0..n {
            let y = -half_bohr + j as f64 * step;
            for k in 0..n {
                let z = -half_bohr + k as f64 * step;
                let r2 = x * x + y * y + z * z;
                // Two-lobe orbital-like dipolar function
                data.push((x * (-0.28 * r2).exp()) as f32);
            }
        }
    }
    ScalarGrid::new(
        [-half_bohr, -half_bohr, -half_bohr],
        [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        [n, n, n],
        data,
        FieldKind::Orbital,
        "synthetic_dipole".into(),
        false,
    )
}

fn golden_scene_surfaces() -> App {
    let mut app = load_xyz("3\n\nO 0.0 0.0 0.0\nH 0.76 0.59 0.0\nH -0.76 0.59 0.0\n");
    app.view.show_menu = false;
    app.view.axes = false;
    app.view.rot = FIXED_ROT;
    app.view.size = 4.2;

    // Surface 0: opaque outlined positive/negative inner lobes
    let g0 = make_dipole_grid(24, 5.5);
    // Surface 1: transparent outer glass lobes
    let g1 = make_dipole_grid(24, 5.5);
    app.fields.add_grids(vec![g0, g1]);

    let s0 = app.fields.create_surface_for_field(0, app.mol.origin).unwrap();
    app.fields.surfaces[s0].iso = 0.25;
    app.fields.surfaces[s0].appearance.apply_preset(SurfacePreset::SoftOutline);
    app.fields.surfaces[s0].appearance.opacity = 1.0;
    app.fields.surfaces[s0].appearance.outline = true;
    app.fields.rebuild_surface_blocking(s0, app.mol.origin);

    let s1 = app.fields.create_surface_for_field(1, app.mol.origin).unwrap();
    app.fields.surfaces[s1].iso = 0.08;
    app.fields.surfaces[s1].appearance.apply_preset(SurfacePreset::Glass);
    app.fields.surfaces[s1].appearance.opacity = 0.42;
    app.fields.surfaces[s1].appearance.layer_mode = TransparencyMode::AllLayers;
    app.fields.surfaces[s1].appearance.outline = true;
    app.fields.rebuild_surface_blocking(s1, app.mol.origin);
    app
}

fn fnv1a64(px: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &c in px {
        h ^= c as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Compact 8x6 block-averaged RGB thumbnail for cross-platform regression checks.
fn thumbnail_8x6(px: &[u32], w: i32, h: i32) -> [[u8; 3]; 48] {
    let bw = (w / 8).max(1);
    let bh = (h / 6).max(1);
    let mut out = [[0u8; 3]; 48];
    for by in 0..6 {
        for bx in 0..8 {
            let mut sr = 0u64;
            let mut sg = 0u64;
            let mut sb = 0u64;
            let mut n = 0u64;
            for y in (by * bh)..((by + 1) * bh).min(h) {
                let row = (y * w) as usize;
                for x in (bx * bw)..((bx + 1) * bw).min(w) {
                    let c = px[row + x as usize];
                    sr += ((c >> 16) & 255) as u64;
                    sg += ((c >> 8) & 255) as u64;
                    sb += (c & 255) as u64;
                    n += 1;
                }
            }
            out[(by * 8 + bx) as usize] = [
                (sr / n.max(1)) as u8,
                (sg / n.max(1)) as u8,
                (sb / n.max(1)) as u8,
            ];
        }
    }
    out
}

fn non_white_count(px: &[u32]) -> usize {
    px.iter().filter(|&&c| c != 0xffffff).count()
}

#[test]
#[ignore]
fn print_golden_baselines() {
    let scenes: [(&str, App); 6] = [
        ("ball_stick", golden_scene_ball_stick()),
        ("sphere", golden_scene_sphere()),
        ("stick_picked", golden_scene_stick_picked()),
        ("labels", golden_scene_labels()),
        ("cell_vectors", golden_scene_cell_vectors()),
        ("surfaces", golden_scene_surfaces()),
    ];
    for (name, mut app) in scenes {
        let px = render(&mut app, GOLDEN_W, GOLDEN_H);
        let hash = fnv1a64(&px);
        let non_w = non_white_count(&px);
        let thumb = thumbnail_8x6(&px, GOLDEN_W, GOLDEN_H);
        println!("GOLDEN {name}: hash={hash:#018x} non_white={non_w}");
        println!("  thumb={thumb:?}");
    }
}

#[test]
#[ignore]
fn bench_cpu_paint_scene() {
    let (w, h) = (1280i32, 720i32);
    let mut px = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();

    for &(n_atoms, iters) in &[(1_000usize, 15usize), (10_000, 7), (100_000, 3)] {
        let mut app = synthetic_lattice_app(n_atoms);
        // Warmup 1 frame
        px.fill(0xffffff);
        buf.reset(px.len());
        {
            let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
            app.paint(&mut canvas);
        }
        let mut times_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            app.rotate(0.03, 0.05);
            let t0 = Instant::now();
            px.fill(0xffffff);
            buf.reset(px.len());
            {
                let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
                app.paint(&mut canvas);
            }
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(|a, b| a.total_cmp(b));
        let median = times_ms[times_ms.len() / 2];
        let mean = times_ms.iter().sum::<f64>() / times_ms.len() as f64;
        println!(
            "BENCH lattice {n_atoms:>6} atoms ({:>6} bonds) @ {w}x{h}: median={median:7.2} ms, mean={mean:7.2} ms",
            app.mol.bonds.len()
        );
    }

    // Surface benchmark (dense 48^3 dipole grid with opaque + transparent outlined surfaces)
    let mut app = load_xyz("3\n\nO 0.0 0.0 0.0\nH 0.76 0.59 0.0\nH -0.76 0.59 0.0\n");
    app.view.show_menu = false;
    app.view.axes = false;
    app.view.size = 4.2;
    let g0 = make_dipole_grid(48, 5.5);
    let g1 = make_dipole_grid(48, 5.5);
    app.fields.add_grids(vec![g0, g1]);
    let s0 = app.fields.create_surface_for_field(0, app.mol.origin).unwrap();
    app.fields.surfaces[s0].iso = 0.25;
    app.fields.surfaces[s0].appearance.apply_preset(SurfacePreset::SoftOutline);
    app.fields.surfaces[s0].appearance.opacity = 1.0;
    app.fields.surfaces[s0].appearance.outline = true;
    app.fields.rebuild_surface_blocking(s0, app.mol.origin);
    let s1 = app.fields.create_surface_for_field(1, app.mol.origin).unwrap();
    app.fields.surfaces[s1].iso = 0.08;
    app.fields.surfaces[s1].appearance.apply_preset(SurfacePreset::Glass);
    app.fields.surfaces[s1].appearance.opacity = 0.42;
    app.fields.surfaces[s1].appearance.layer_mode = TransparencyMode::AllLayers;
    app.fields.surfaces[s1].appearance.outline = true;
    app.fields.rebuild_surface_blocking(s1, app.mol.origin);
    let tris: usize = app.fields.surfaces.iter().map(|s| s.total_triangles()).sum();

    let mut times_ms = Vec::with_capacity(9);
    for _ in 0..9 {
        app.rotate(0.04, 0.06);
        let t0 = Instant::now();
        px.fill(0xffffff);
        buf.reset(px.len());
        {
            let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
            app.paint(&mut canvas);
        }
        times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let median = times_ms[times_ms.len() / 2];
    let mean = times_ms.iter().sum::<f64>() / times_ms.len() as f64;
    println!("BENCH surfaces ({tris} tris, opaque+all-layers+outlines) @ {w}x{h}: median={median:7.2} ms, mean={mean:7.2} ms");
}

struct GoldenSpec {
    name: &'static str,
    build: fn() -> App,
    has_scene_text: bool,
    thumb: [[u8; 3]; 48],
}

const GOLDEN_SPECS: [GoldenSpec; 6] = [
    GoldenSpec {
        name: "ball_stick",
        build: golden_scene_ball_stick,
        has_scene_text: false,
        thumb: [
            [243, 243, 244], [225, 226, 228], [240, 241, 242], [255, 255, 255], [247, 248, 252], [255, 255, 255], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [252, 237, 229], [248, 237, 233], [213, 217, 237], [251, 236, 236], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [247, 230, 223], [209, 200, 196], [213, 213, 213], [248, 232, 232], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [248, 248, 248], [219, 219, 219], [220, 220, 220], [253, 253, 253], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [254, 254, 254], [236, 236, 236], [254, 254, 254], [254, 254, 254], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255],
        ],
    },
    GoldenSpec {
        name: "sphere",
        build: golden_scene_sphere,
        has_scene_text: false,
        thumb: [
            [243, 243, 244], [224, 215, 212], [238, 191, 170], [201, 121, 108], [70, 90, 225], [147, 154, 218], [254, 254, 254], [255, 255, 255],
            [255, 255, 255], [249, 150, 103], [255, 148, 73], [236, 107, 53], [126, 73, 94], [106, 50, 111], [229, 150, 150], [255, 255, 255],
            [255, 255, 255], [231, 134, 93], [238, 109, 54], [204, 92, 46], [127, 74, 52], [109, 108, 108], [209, 162, 162], [255, 255, 255],
            [255, 255, 255], [236, 216, 208], [182, 112, 83], [137, 80, 56], [120, 110, 106], [110, 110, 110], [254, 254, 254], [255, 255, 255],
            [255, 255, 255], [250, 250, 250], [206, 206, 206], [109, 109, 109], [108, 108, 108], [152, 152, 152], [254, 254, 254], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [252, 252, 252], [200, 200, 200], [216, 216, 216], [255, 255, 255], [255, 255, 255], [255, 255, 255],
        ],
    },
    GoldenSpec {
        name: "stick_picked",
        build: golden_scene_stick_picked,
        has_scene_text: false,
        thumb: [
            [243, 243, 244], [225, 226, 228], [240, 241, 242], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [254, 254, 254], [254, 254, 254], [232, 234, 245], [254, 251, 250], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [254, 253, 252], [232, 230, 229], [230, 230, 230], [251, 241, 240], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [251, 251, 251], [232, 232, 232], [231, 231, 231], [254, 254, 254], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [255, 255, 255], [245, 245, 245], [254, 254, 254], [255, 255, 255], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255],
        ],
    },
    GoldenSpec {
        name: "labels",
        build: golden_scene_labels,
        has_scene_text: true,
        thumb: [
            [243, 243, 244], [225, 226, 228], [240, 241, 242], [255, 255, 255], [247, 248, 252], [255, 255, 255], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [250, 236, 228], [246, 236, 232], [216, 220, 236], [251, 240, 240], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [242, 228, 222], [203, 195, 192], [208, 208, 208], [248, 234, 234], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [248, 248, 248], [215, 215, 215], [217, 217, 217], [253, 253, 253], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [254, 254, 254], [233, 233, 233], [254, 254, 254], [254, 254, 254], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255],
        ],
    },
    GoldenSpec {
        name: "cell_vectors",
        build: golden_scene_cell_vectors,
        has_scene_text: false,
        thumb: [
            [243, 243, 244], [225, 226, 228], [240, 241, 242], [255, 255, 255], [234, 238, 247], [255, 255, 255], [249, 249, 250], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [251, 234, 225], [248, 240, 237], [209, 214, 236], [251, 237, 237], [249, 249, 250], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [241, 223, 218], [202, 196, 197], [204, 206, 210], [241, 228, 232], [249, 249, 250], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [238, 241, 245], [216, 217, 219], [204, 207, 211], [233, 236, 243], [246, 247, 248], [249, 249, 250],
            [255, 255, 255], [255, 255, 255], [253, 253, 253], [226, 228, 232], [254, 254, 254], [250, 250, 251], [249, 249, 250], [249, 249, 250],
            [255, 255, 255], [255, 255, 255], [255, 255, 255], [247, 249, 253], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255],
        ],
    },
    GoldenSpec {
        name: "surfaces",
        build: golden_scene_surfaces,
        has_scene_text: false,
        thumb: [
            [243, 243, 244], [225, 226, 228], [240, 241, 242], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [239, 232, 232], [175, 134, 150], [150, 152, 164], [239, 241, 244], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [216, 198, 200], [134, 85, 120], [116, 103, 104], [213, 218, 226], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [253, 253, 253], [218, 205, 206], [208, 213, 222], [254, 254, 254], [255, 255, 255], [255, 255, 255],
            [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255], [255, 255, 255],
        ],
    },
];

#[test]
fn golden_reference_scenes_match_baseline_thumbnails() {
    for spec in &GOLDEN_SPECS {
        let mut app = (spec.build)();
        let px = render(&mut app, GOLDEN_W, GOLDEN_H);
        let got = thumbnail_8x6(&px, GOLDEN_W, GOLDEN_H);
        for idx in 0..48 {
            // Blocks 0..3 contain the collapsed menu header pill (OS font dependent).
            let tol: i32 = if idx < 3 {
                10
            } else if spec.has_scene_text {
                6
            } else {
                1
            };
            for ch in 0..3 {
                let diff = (got[idx][ch] as i32 - spec.thumb[idx][ch] as i32).abs();
                assert!(
                    diff <= tol,
                    "golden scene '{}' block {} ch {} drifted: got {}, expected {} (tol {})",
                    spec.name,
                    idx,
                    ch,
                    got[idx][ch],
                    spec.thumb[idx][ch],
                    tol
                );
            }
        }
    }
}

#[test]
fn band_parallel_matches_single_threaded_pixel_for_pixel() {
    for spec in &GOLDEN_SPECS {
        let mut app1 = (spec.build)();
        let mut px1 = vec![0xffffffu32; (GOLDEN_W * GOLDEN_H) as usize];
        let mut buf1 = Buffers::default();
        buf1.reset(px1.len());
        {
            let mut canvas = Canvas { px: &mut px1, buf: &mut buf1, w: GOLDEN_W, h: GOLDEN_H };
            app1.paint_with_bands(&mut canvas, 1);
        }

        let mut app8 = (spec.build)();
        let mut px8 = vec![0xffffffu32; (GOLDEN_W * GOLDEN_H) as usize];
        let mut buf8 = Buffers::default();
        buf8.reset(px8.len());
        {
            let mut canvas = Canvas { px: &mut px8, buf: &mut buf8, w: GOLDEN_W, h: GOLDEN_H };
            app8.paint_with_bands(&mut canvas, 8);
        }

        let diffs = px1.iter().zip(&px8).filter(|(a, b)| a != b).count();
        assert_eq!(
            diffs, 0,
            "scene '{}' differed on {diffs} pixels between 1-band and 8-band rasterization",
            spec.name
        );
    }
}

#[test]
fn frame_pacer_coalesces_rapid_events_and_wakes_on_interval() {
    let mut app = App::new();
    let t0 = Instant::now();
    // First interactive event is allowed immediately (no previous draw yet).
    assert!(app.request_main_redraw_paced(t0));
    assert!(!app.view.pending_main_redraw);

    // Simulate draw starting at t0; another event 2 ms later must coalesce.
    app.view.last_draw_start = Some(t0);
    let t1 = t0 + std::time::Duration::from_millis(2);
    assert!(!app.request_main_redraw_paced(t1));
    assert!(app.view.pending_main_redraw);

    // Before the interval elapses, tick returns a WaitUntil deadline and keeps pending.
    let (fired, wake) = app.tick_main_redraw_pacer(t1);
    assert!(!fired);
    assert!(wake.is_some());
    assert!(app.view.pending_main_redraw);

    // After the interval elapses, tick fires the coalesced redraw and clears pending.
    let t2 = t0 + app.main_frame_interval() + std::time::Duration::from_millis(1);
    let (fired2, wake2) = app.tick_main_redraw_pacer(t2);
    assert!(fired2);
    assert!(wake2.is_none());
    assert!(!app.view.pending_main_redraw);
}

#[test]
fn dynamic_resolution_scales_for_slow_frames_and_restores_after_120ms() {
    let mut app = golden_scene_ball_stick();
    let t0 = Instant::now();

    // Fast scenes (<= 16 ms) never drop resolution.
    app.view.full_res_frame_ms = 8.0;
    app.begin_interactive_camera_motion(t0);
    assert_eq!(app.view.interactive_div, 1);
    assert!(app.view.full_res_due.is_none());

    // Moderately slow scenes (> 16 ms) drop to 1/2 resolution and schedule restore in 120 ms.
    app.view.full_res_frame_ms = 28.0;
    app.begin_interactive_camera_motion(t0);
    assert_eq!(app.view.interactive_div, 2);
    assert!(app.view.full_res_due.is_some());

    // Very slow scenes (> 60 ms) drop to 1/3 resolution.
    app.view.full_res_frame_ms = 85.0;
    app.begin_interactive_camera_motion(t0);
    assert_eq!(app.view.interactive_div, 3);

    // Before 120 ms elapses, full-res restore waits and returns a deadline.
    let (restored_early, wake) = app.tick_full_res_restore(t0 + std::time::Duration::from_millis(60));
    assert!(!restored_early);
    assert!(wake.is_some());
    assert_eq!(app.view.interactive_div, 3);

    // Exercise paint_dynamic at div=2 and div=3 and ensure it produces valid output & full-res UI.
    let mut px = vec![0xffffffu32; (GOLDEN_W * GOLDEN_H) as usize];
    let mut buf = Buffers::default();
    buf.reset(px.len());
    {
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w: GOLDEN_W, h: GOLDEN_H };
        app.paint_dynamic(&mut canvas, 2);
    }
    assert!(non_white_count(&px) > 1000, "dynamic half-res render should draw the scene");

    // At >= 120 ms, restore triggers and resets divisor to 1.
    let (restored, wake2) = app.tick_full_res_restore(t0 + std::time::Duration::from_millis(125));
    assert!(restored);
    assert!(wake2.is_none());
    assert_eq!(app.view.interactive_div, 1);
    assert!(app.view.full_res_due.is_none());
}

#[test]
fn camera_directions_matrices_and_slerp_are_orthonormal() {
    use crate::render::camera::{
        rotation_along_bond, rotation_looking_along, rotation_normal_to_plane, slerp_rotation,
        Camera, CameraDirection, Projection,
    };

    let check_ortho = |m: [[f32; 3]; 3], tag: &str| {
        for i in 0..3 {
            let n = (m[i][0] * m[i][0] + m[i][1] * m[i][1] + m[i][2] * m[i][2]).sqrt();
            assert!((n - 1.0).abs() < 1e-4, "{tag} row {i} not unit: {n}");
            for j in (i + 1)..3 {
                let d = m[i][0] * m[j][0] + m[i][1] * m[j][1] + m[i][2] * m[j][2];
                assert!(d.abs() < 1e-4, "{tag} rows {i},{j} not orthogonal: {d}");
            }
        }
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        assert!((det - 1.0).abs() < 1e-4, "{tag} det != +1: {det}");
    };

    for dir in [
        CameraDirection::PosX,
        CameraDirection::NegX,
        CameraDirection::PosY,
        CameraDirection::NegY,
        CameraDirection::PosZ,
        CameraDirection::NegZ,
    ] {
        check_ortho(dir.rotation_matrix(), "CameraDirection");
    }
    check_ortho(rotation_looking_along([1.0, 2.0, -3.0], [0.0, 1.0, 0.0]), "looking_along");
    check_ortho(rotation_along_bond([0.0, 0.0, 0.0], [1.2, 0.5, -0.7]), "along_bond");
    check_ortho(
        rotation_normal_to_plane([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.5]),
        "normal_to_plane",
    );

    let a = CameraDirection::PosZ.rotation_matrix();
    let b = CameraDirection::PosX.rotation_matrix();
    let mid = slerp_rotation(a, b, 0.5);
    check_ortho(mid, "slerp_mid");

    let cam_ortho = Camera {
        rot: a,
        zoom: 1.5,
        pan: (10.0, -5.0),
        size: 6.0,
        projection: Projection::Orthographic,
        viewport: (800, 600),
        ratio: 1.0,
        export_override: None,
    };
    let cam_persp = Camera {
        projection: Projection::Perspective { fov_y_deg: 40.0 },
        ..cam_ortho
    };
    for m in [
        cam_ortho.view_matrix(),
        cam_ortho.proj_matrix(0.1, 100.0),
        cam_persp.view_matrix(),
        cam_persp.proj_matrix(0.1, 100.0),
    ] {
        assert!(m.iter().flatten().all(|v| v.is_finite()));
    }
}

#[test]
fn material_presets_and_scene_revisions_behave_consistently() {
    use crate::render::material::MaterialPreset;

    for preset in MaterialPreset::ALL {
        assert!(!preset.label().is_empty());
        let p = preset.params();
        assert!((0.0..=1.0).contains(&p.metallic));
        assert!((0.0..=1.0).contains(&p.roughness));
        assert!(p.ior >= 1.0);
    }

    let mut app = golden_scene_ball_stick();
    app.sync_scene_cache(false);
    let g0 = app.scene_cache.revs.geometry;
    let t0 = app.scene_cache.revs.topology;
    let s0 = app.scene_cache.revs.style;

    // Camera rotation must not bump geometry/topology/style revisions.
    app.rotate(0.2, 0.3);
    app.sync_scene_cache(false);
    assert_eq!(app.scene_cache.revs.geometry, g0);
    assert_eq!(app.scene_cache.revs.topology, t0);
    assert_eq!(app.scene_cache.revs.style, s0);

    // Style, topology, and reset mutations bump their respective revisions.
    app.cycle_style();
    assert!(app.scene_cache.revs.style > s0);
    app.perceive();
    assert!(app.scene_cache.revs.topology > t0);
    app.reset();
    assert!(app.scene_cache.revs.geometry > g0);

    // On-demand projection populates `view.projected` accurately for picking.
    app.view.last_size = (GOLDEN_W, GOLDEN_H);
    app.view.projected.clear();
    app.ensure_projected();
    assert_eq!(app.view.projected.len(), app.mol.atoms.len());
}
