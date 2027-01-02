use super::{load_xyz, render};
use crate::app::{App, Style};
use crate::chem::{element, is_metal, len, sub, Atom};
use crate::render::{Buffers, Canvas};
use std::path::Path;

#[test]
fn bond_starts_at_sphere_surface_not_center_across_rotations() {
    // Hai nguyên tử O (đỏ) và N (xanh dương) nối đơn, xoay nhiều góc 3D
    let mut app = load_xyz("2\n\nO -0.7 0.0 0.0\nN 0.7 0.0 0.0\n");
    let (w, h) = (400, 400);
    for deg in [0.0f32, 20.0, 45.0, 65.0, -35.0, -70.0] {
        app.reset();
        app.view.axes = false;
        app.rotate(0.25, deg.to_radians());
        let mut px = vec![0xffffffu32; (w * h) as usize];
        let mut buf = Buffers::default();
        buf.reset(px.len());
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
        app.paint(&mut canvas);

        // Tại tâm hình chiếu của từng quả cầu, độ sâu phải thuộc mặt cầu (không bị que đè lên)
        for &(vx, vy, vz, vr) in &app.view.projected {
            let (ix, iy) = (vx as i32, vy as i32);
            let z_center = buf.z[(iy * w + ix) as usize];
            let expected_sphere_z = vz + vr;
            // Nếu liên kết hướng gần thẳng về phía mắt, một phần ống có thể trồi ra ở tâm;
            // ở các góc <= 70° tâm hình chiếu phải luôn là mặt cầu (hoặc che bởi quả cầu phía trước).
            assert!(
                z_center >= expected_sphere_z - 1.0,
                "deg={deg}: center depth {z_center} < sphere front {expected_sphere_z}"
            );
        }
    }
}

#[test]
fn sphere_occludes_interior_of_tilted_cylinder() {
    // Thử trực tiếp 1 quả cầu tại (200, 200, 0) bán kính 40 và 1 trụ đi từ tâm ra phía trước góc 45°
    let (w, h) = (400, 400);
    let mut px = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();
    buf.reset(px.len());
    let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };

    let r = 40.0f32;
    let half = 10.0f32;
    canvas.ball(200.0, 200.0, 0.0, r, 0xff0000, false, true, 1.0);
    canvas.cylinder([200.0, 200.0, 0.0], [300.0, 200.0, 100.0], half * 2.0, 0x0000ff, 0x0000ff);
    canvas.resolve();

    // Điểm giao chính xác dọc trục y=200: x + sqrt(2)*half = sqrt(r^2 - x^2)
    // Với r=40, half=10: x ≈ 20.11
    let is_red_dominant = |c: u32| (c >> 16 & 255) > (c & 255) + 40;
    let is_blue_dominant = |c: u32| (c & 255) > (c >> 16 & 255) + 40;

    // Tâm quả cầu và phần bên trong quả cầu (dx = 0..16) phải là màu đỏ của quả cầu
    for dx in 0..=16 {
        let c = px[(200 * w + 200 + dx) as usize];
        assert!(is_red_dominant(c), "dx={dx}: expected red sphere, got #{c:06x}");
    }
    // Phần nhô ra ngoài mặt cầu (dx = 24..70) phải là màu xanh của que liên kết
    for dx in 24..=70 {
        let c = px[(200 * w + 200 + dx) as usize];
        assert!(is_blue_dominant(c), "dx={dx}: expected blue cylinder, got #{c:06x}");
    }
}

#[test]
fn cylinder_aligned_with_z_axis_hidden_behind_front_sphere() {
    let (w, h) = (200, 200);
    let mut px = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();
    buf.reset(px.len());
    let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };

    canvas.ball(100.0, 100.0, 0.0, 30.0, 0x00ff00, false, true, 1.0);
    canvas.ball(100.0, 100.0, 80.0, 30.0, 0xff0000, false, true, 1.0);
    canvas.cylinder([100.0, 100.0, 0.0], [100.0, 100.0, 80.0], 16.0, 0x0000ff, 0x0000ff);
    canvas.resolve();

    // Quả cầu đỏ phía trước che hoàn toàn liên kết xanh dọc trục Z
    let c = px[(100 * w + 100) as usize];
    assert!((c >> 16 & 255) > 150 && (c & 255) < 50, "expected red front sphere, got #{c:06x}");
}

#[test]
fn multi_bonds_and_space_fill_render_cleanly() {
    for path in ["tests/xyz/C2H2.xyz", "tests/xyz/C2H4.xyz"] {
        let text = std::fs::read_to_string(path).unwrap();
        let mut app = load_xyz(&text);
        app.view.axes = true;
        for &(ax, ay) in &[(0.0f32, 0.0f32), (0.5, 0.8), (0.2, 1.35)] {
            app.reset();
            app.rotate(ax, ay);
            let px = render(&mut app, 300, 240);
            assert!(px.iter().any(|&c| c != 0xffffff));
        }
        for style in [Style::Sphere, Style::Stick] {
            app.view.style = style;
            let px = render(&mut app, 300, 240);
            assert!(px.iter().any(|&c| c != 0xffffff));
        }
    }
}

#[test]
fn labels_and_numbers_are_centered_on_atoms() {
    let mut app = load_xyz("1\n\nC 0.0 0.0 0.0\n");
    app.view.show_menu = false;
    let (w, h) = (200, 200);
    for (symbols, numbers) in [(true, false), (false, true), (true, true)] {
        app.view.symbols = symbols;
        app.view.numbers = numbers;
        let px = render(&mut app, w, h);
        let (cx, cy) = (app.view.projected[0].0, app.view.projected[0].1);
        // Tìm hộp bao các điểm ảnh chữ (màu #101418 trên nguyên tử C sáng) trong vùng quả cầu
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (w, 0, h, 0);
        for y in 60..140 {
            for x in 60..140 {
                if px[(y * w + x) as usize] == 0x101418 {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
            }
        }
        assert!(min_x <= max_x && min_y <= max_y, "label pixels not found");
        let mid_x = (min_x + max_x) as f32 * 0.5;
        let mid_y = (min_y + max_y) as f32 * 0.5;
        assert!((mid_x - cx).abs() <= 2.0, "symbols={symbols} numbers={numbers}: mid_x={mid_x}, cx={cx}");
        assert!((mid_y - cy).abs() <= 2.0, "symbols={symbols} numbers={numbers}: mid_y={mid_y}, cy={cy}");
    }
}

#[test]
fn labels_scale_proportionally_with_atom_sphere_in_ball_stick_and_sphere_modes() {
    let mut app = load_xyz("1\n\nC 0.0 0.0 0.0\n");
    app.view.show_menu = false;
    app.view.axes = false;
    app.view.symbols = true;
    app.view.numbers = true;
    let (w, h) = (400, 400);

    let measure_label = |app: &mut App, style: Style, zoom: f32| -> (f32, f32, f32) {
        app.view.style = style;
        app.view.zoom = zoom;
        let px = render(app, w, h);
        let (cx, cy, _, vr) = app.view.projected[0];
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (w, 0, h, 0);
        for y in 0..h {
            for x in 0..w {
                if px[(y * w + x) as usize] == 0x101418 {
                    let dist = (x as f32 + 0.5 - cx).hypot(y as f32 + 0.5 - cy);
                    assert!(
                        dist <= vr + 0.75,
                        "style={style:?} zoom={zoom}: label pixel at ({x},{y}) dist={dist:.2} exceeds sphere r={vr:.2}"
                    );
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
            }
        }
        assert!(min_x <= max_x && min_y <= max_y, "label pixels not found for {style:?} zoom={zoom}");
        ((max_x - min_x + 1) as f32, (max_y - min_y + 1) as f32, vr)
    };

    for (style, zooms) in [
        (Style::BallAndStick, [0.50f32, 1.00, 2.00]),
        (Style::Sphere, [0.15f32, 0.30, 0.60]),
    ] {
        let (w_small, h_small, r_small) = measure_label(&mut app, style, zooms[0]);
        let (w_mid, h_mid, r_mid) = measure_label(&mut app, style, zooms[1]);
        let (w_big, h_big, r_big) = measure_label(&mut app, style, zooms[2]);

        let ratio_r1 = r_mid / r_small;
        let ratio_w1 = w_mid / w_small;
        let ratio_h1 = h_mid / h_small;
        assert!(
            (ratio_w1 - ratio_r1).abs() < 0.25 && (ratio_h1 - ratio_r1).abs() < 0.25,
            "style={style:?}: expected ~{ratio_r1:.2}x scaling, got w={ratio_w1:.2}x h={ratio_h1:.2}x"
        );

        let ratio_r2 = r_big / r_mid;
        let ratio_w2 = w_big / w_mid;
        let ratio_h2 = h_big / h_mid;
        assert!(
            (ratio_w2 - ratio_r2).abs() < 0.2 && (ratio_h2 - ratio_r2).abs() < 0.2,
            "style={style:?}: expected ~{ratio_r2:.2}x scaling, got w={ratio_w2:.2}x h={ratio_h2:.2}x"
        );
    }
}

#[test]
fn label_hidden_behind_front_atom_and_front_bond() {
    // Trường hợp 1: Nguyên tử C (nhãn tối #101418) nằm ngay phía sau nguyên tử O (đỏ, nhãn trắng #ffffff)
    let mut app = load_xyz("2\n\nC 0.0 0.0 -2.0\nO 0.0 0.0 2.0\n");
    app.view.symbols = true;
    app.view.numbers = true;
    let (w, h) = (200, 200);
    let px = render(&mut app, w, h);
    // Nhãn tối (#101418) của C phía sau không được phép xuất hiện đè lên O phía trước
    let mut dark_label_pixels = 0;
    let mut white_label_pixels = 0;
    for y in 70..130 {
        for x in 70..130 {
            let c = px[(y * w + x) as usize];
            if c == 0x101418 { dark_label_pixels += 1; }
            if c == 0xffffff { white_label_pixels += 1; }
        }
    }
    assert_eq!(dark_label_pixels, 0, "back atom's label leaked through front atom");
    assert!(white_label_pixels > 10, "front atom's label should be visible");

    // Trường hợp 2: Một liên kết nằm phía trước che ngang tâm nguyên tử C phía sau
    let mut app = load_xyz("3\n\nC 0.0 0.0 -2.0\nN -0.7 0.0 2.0\nN 0.7 0.0 2.0\n");
    app.view.symbols = true;
    let px = render(&mut app, w, h);
    // Đường ngang y=100 (giữa liên kết N-N ở z=+2.0) không được bị nhãn đen của C đè lên
    let mut dark_on_bond = 0;
    for x in 90..110 {
        if px[(100 * w + x) as usize] == 0x101418 { dark_on_bond += 1; }
    }
    assert_eq!(dark_on_bond, 0, "back atom's label leaked through front bond");

    // Trường hợp 3: Liên kết mọc ra từ mặt trước của chính nguyên tử C hướng về phía mắt phải che phần nhãn phía sau nó
    let mut app = load_xyz("2\n\nC 0.0 0.0 -1.0\nN 0.0 0.0 0.5\n");
    app.view.symbols = true;
    app.rotate(0.0, 0.15);
    let px = render(&mut app, w, h);
    // N phía trước che phần lớn hoặc toàn bộ nhãn C phía sau khi nhìn gần dọc trục
    let mut white_n = 0;
    for y in 70..130 {
        for x in 70..130 {
            if px[(y * w + x) as usize] == 0xffffff { white_n += 1; }
        }
    }
    assert!(white_n > 5, "front N label should remain visible");
}

#[test]
fn spatial_grid_rebuild_pairs_matches_bruteforce() {
    fn brute_pairs(atoms: &[Atom]) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        for i in 0..atoms.len() {
            for j in i + 1..atoms.len() {
                let (a, b) = (&atoms[i], &atoms[j]);
                if a.s == "H" && b.s == "H" { continue; }
                let h = a.s == "H" || b.s == "H";
                let metal = is_metal(&a.s) || is_metal(&b.s);
                let tolerance = if !metal { 0.4 } else if h { 0.2 } else { 0.45 };
                let max = element(&a.s).1 + element(&b.s).1 + tolerance;
                let d = len(sub(a.p, b.p));
                if d > 0.4 && d < max { pairs.push((i, j)); }
            }
        }
        pairs
    }

    let mut app = App::new();
    for path in ["tests/CP2K/Uracil.cif", "tests/CP2K/cp2k-traj.pdb", "tests/CP2K/Uracil.cif"] {
        app.open(Path::new(path));
        let expected = brute_pairs(&app.mol.atoms);
        assert_eq!(app.mol.pairs, expected, "grid pairs mismatch after switching to {path}");
    }

    let syms = ["C", "H", "O", "N", "Fe"];
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32) / (u32::MAX as f32 / 2.0)
    };
    let mut app = App::new();
    for i in 0..1999 {
        let s = syms[i % syms.len()].to_string();
        let p = [next_f() * 25.0, next_f() * 25.0, next_f() * 25.0];
        app.mol.atoms.push(Atom { s, p });
    }
    app.mol.atoms.push(Atom { s: "C".into(), p: [500.0, -500.0, 500.0] });
    app.rebuild_pairs();
    let expected = brute_pairs(&app.mol.atoms);
    assert_eq!(app.mol.pairs, expected);
}

#[test]
fn cpu_surface_buffer_resize_across_resolutions_leaves_zero_stripes() {
    use crate::chem::grid::{FieldKind, ScalarGrid};
    use crate::surface::TransparencyMode;

    let n = 22usize;
    let half_bohr = 5.0f64;
    let step = (2.0 * half_bohr) / (n as f64 - 1.0);
    let mut data = Vec::with_capacity(n * n * n);
    for ix in 0..n {
        let x = -half_bohr + ix as f64 * step;
        for iy in 0..n {
            let y = -half_bohr + iy as f64 * step;
            for iz in 0..n {
                let z = -half_bohr + iz as f64 * step;
                let r2 = x * x + y * y + z * z;
                data.push((x * (-0.30 * r2).exp()) as f32);
            }
        }
    }
    let grid = ScalarGrid::new(
        [-half_bohr, -half_bohr, -half_bohr],
        [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        [n, n, n],
        data,
        FieldKind::Orbital,
        "resize_test_mo".into(),
        false,
    );

    let mut app = load_xyz("2\n\nC -0.6 0.0 0.0\nC 0.6 0.0 0.0\n");
    app.view.show_menu = false;
    app.view.axes = false;
    app.view.size = 9.0;
    app.fields.add_grids(vec![grid]);
    let sidx = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .unwrap();
    app.fields.surfaces[sidx].iso = 0.06;
    app.fields.surfaces[sidx].appearance.opacity = 0.45;
    // Reuse a single `Buffers` across shrink-then-grow non-divisible monitor sizes
    // (1350x1050 -> 900x700 -> 1128x912 -> 740x580) across both FrontLayer and AllLayers OIT.
    let mut shared_buf = Buffers::default();
    for mode in [TransparencyMode::FrontLayer, TransparencyMode::AllLayers] {
        app.fields.surfaces[sidx].appearance.layer_mode = mode;
        app.fields.rebuild_surface_blocking(sidx, app.mol.origin);
        for &(w, h) in &[(1350i32, 1050i32), (900, 700), (1128, 912), (740, 580)] {
            let mut px = vec![0xffffffu32; (w * h) as usize];
            let mut canvas = Canvas {
                px: &mut px,
                buf: &mut shared_buf,
                w,
                h,
            };
            app.paint_dynamic(&mut canvas, 1);

            let margin = (w / 7).max(80);
            let mut stripe_pixels = 0usize;
            for y in 64..h {
                let row = (y * w) as usize;
                for x in (0..margin).chain((w - margin)..w) {
                    if px[row + x as usize] != 0xffffff {
                        stripe_pixels += 1;
                    }
                }
            }
            assert_eq!(
                stripe_pixels, 0,
                "resizing shared CPU surface buffer ({mode:?}) to {w}x{h} left {stripe_pixels} stale stripe pixels"
            );
        }
    }
}

#[test]
fn main_window_scale_factor_change_rescales_pan_and_dirties_overlay() {
    let mut app = App::new();
    app.view.last_scale_factor = Some(1.0);
    app.view.pan = (40.0, -24.0);
    app.view.overlay_dirty = false;
    app.view.interactive_div = 2;
    app.open_export_prompt();

    app.on_main_scale_factor_changed(1.5);
    assert!((app.view.pan.0 - 60.0).abs() < 1e-4);
    assert!((app.view.pan.1 - -36.0).abs() < 1e-4);
    assert!(app.view.overlay_dirty);
    assert_eq!(app.view.interactive_div, 1);
    assert_eq!(app.view.last_scale_factor, Some(1.5));

    app.view.overlay_dirty = false;
    app.on_main_scale_factor_changed(1.0);
    assert!((app.view.pan.0 - 40.0).abs() < 1e-4);
    assert!((app.view.pan.1 - -24.0).abs() < 1e-4);
    assert!(app.view.overlay_dirty);
    assert_eq!(app.view.last_scale_factor, Some(1.0));
}

#[test]
fn cpu_all_layers_oit_is_triangle_order_independent_and_band_deterministic() {
    use crate::render::mesh_raster::MeshMaterial;

    // Two translucent quads crossing in an X in (x, z) with IDENTICAL centroid z = 0.0:
    // Quad A (red) is in front on the left (x = 20 -> z = +20) and behind on the right (x = 100 -> z = -20).
    // Quad B (blue) is behind on the left (x = 20 -> z = -20) and in front on the right (x = 100 -> z = +20).
    let pos = [
        [20.0f32, 20.0, 20.0],
        [100.0, 20.0, -20.0],
        [100.0, 100.0, -20.0],
        [20.0, 100.0, 20.0],
        [20.0, 20.0, -20.0],
        [100.0, 20.0, 20.0],
        [100.0, 100.0, 20.0],
        [20.0, 100.0, -20.0],
    ];
    let nrm = [[0.0f32, 0.0, 1.0]; 8];
    let colors = [
        0xdc2626u32, 0xdc2626, 0xdc2626, 0xdc2626,
        0x2563eb, 0x2563eb, 0x2563eb, 0x2563eb,
    ];
    let tris_fwd = [[0u32, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
    let tris_rev = [[4u32, 6, 7], [4, 5, 6], [0, 2, 3], [0, 1, 2]];
    let mat = MeshMaterial {
        opacity: 0.50,
        ambient: 0.35,
        diffuse: 0.65,
        specular: 0.0,
        shininess: 16.0,
        rim_strength: 0.0,
        cel_bands: 0,
        mesh_overlay: false,
        flat_shading: false,
        all_layers: true,
        surface_id: 1,
    };

    let render_order = |tris: &[[u32; 3]], bands: usize| -> Vec<u32> {
        let (w, h) = (120i32, 120i32);
        let mut px = vec![0xffffffu32; (w * h) as usize];
        let mut buf = Buffers::default();
        buf.reset(px.len());
        buf.reset_surface();
        let mut canvas = Canvas {
            px: &mut px,
            buf: &mut buf,
            w,
            h,
        };
        canvas.par_bands(bands, |band| {
            band.draw_surface_mesh_ordered(&pos, &nrm, &colors, tris, None, &mat);
            band.composite_surface_layer();
        });
        px
    };

    let px_fwd_1 = render_order(&tris_fwd, 1);
    let px_rev_1 = render_order(&tris_rev, 1);
    let px_fwd_8 = render_order(&tris_fwd, 8);
    assert_eq!(
        px_fwd_1, px_rev_1,
        "AllLayers transparency must be per-pixel order-independent even for intersecting co-centroid surfaces"
    );
    assert_eq!(
        px_fwd_1, px_fwd_8,
        "AllLayers OIT must match between 1-band and 8-band parallel execution"
    );
    // Left overlap pixel (x=35, y=60) has red in front -> R > B; right overlap pixel (x=85, y=60) has blue in front -> B > R.
    let c_left = px_fwd_1[60 * 120 + 35];
    let c_right = px_fwd_1[60 * 120 + 85];
    assert!(((c_left >> 16) & 255) > (c_left & 255), "red lobe in front on left must dominate: {c_left:#08x}");
    assert!((c_right & 255) > ((c_right >> 16) & 255), "blue lobe in front on right must dominate: {c_right:#08x}");
}

#[test]
fn cpu_surface_atom_bond_intersection_and_euclidean_outlines_are_smooth() {
    use crate::render::mesh_raster::{MeshMaterial, OutlineSpec};
    use std::collections::HashSet;

    // 1. Angled opaque surface quad with 2.4-px Euclidean outline must produce >= 4 smooth feathered border shades.
    let (w, h) = (100i32, 100i32);
    let mut px = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();
    buf.reset(px.len());
    buf.reset_surface();
    let pos = [
        [50.0f32, 16.0, 10.0],
        [84.0, 50.0, 10.0],
        [50.0, 84.0, 10.0],
        [16.0, 50.0, 10.0],
    ];
    let nrm = [[0.0f32, 0.0, 1.0]; 4];
    let cols = [0x3b82f6u32];
    let tris = [[0u32, 1, 2], [0, 2, 3]];
    let opaque_mat = MeshMaterial {
        opacity: 1.0,
        ambient: 1.0,
        diffuse: 0.0,
        specular: 0.0,
        shininess: 8.0,
        rim_strength: 0.0,
        cel_bands: 0,
        mesh_overlay: false,
        flat_shading: false,
        all_layers: false,
        surface_id: 1,
    };
    {
        let mut canvas = Canvas {
            px: &mut px,
            buf: &mut buf,
            w,
            h,
        };
        canvas.draw_surface_mesh(&pos, &nrm, &cols, &tris, &opaque_mat);
        canvas.apply_surface_outlines(
            &[OutlineSpec {
                enabled: true,
                width_px: 2.4,
                color: 0x0f172a,
            }],
            4.0,
            false,
        );
    }
    let shades: HashSet<u32> = px.iter().copied().filter(|&c| c != 0xffffff).collect();
    assert!(
        shades.len() >= 4,
        "Euclidean smoothstep surface outline should produce feathered border shades, got {} distinct colors",
        shades.len()
    );

    // 2. Tilted cylinder piercing a translucent z=0 surface plane must feather alpha across the soft_z transition band.
    let mut px2 = vec![0xffffffu32; (w * h) as usize];
    let mut buf2 = Buffers::default();
    buf2.reset(px2.len());
    {
        let mut canvas = Canvas {
            px: &mut px2,
            buf: &mut buf2,
            w,
            h,
        };
        // Gentle z-slope along x from z = -2.0 at x = 20 to z = +2.0 at x = 80 (slope 0.067/px -> ~19 px inside |dz| < 0.65)
        canvas.cylinder([20.0, 50.0, -6.0], [80.0, 50.0, -2.0], 8.0, 0x64748b, 0x64748b);
        canvas.resolve();
        canvas.buf.reset_surface();
        let surf_pos = [
            [15.0f32, 30.0, 0.0],
            [85.0, 30.0, 0.0],
            [85.0, 70.0, 0.0],
            [15.0, 70.0, 0.0],
        ];
        let trans_mat = MeshMaterial {
            opacity: 0.60,
            ..opaque_mat
        };
        canvas.draw_surface_mesh(&surf_pos, &nrm, &[0xef4444], &tris, &trans_mat);
        canvas.composite_surface_layer();
    }
    // Note cylinder center at x=20..80 has radius=4 -> front surface z = center_z + 4: goes from -2.0 (at x=20) to +2.0 (at x=80)!
    let axis_reds: HashSet<u32> = (25..75)
        .map(|x| (px2[(50 * w + x) as usize] >> 16) & 255)
        .collect();
    assert!(
        axis_reds.len() >= 4,
        "cylinder piercing translucent surface should smoothly feather across soft_z, got {} distinct red levels",
        axis_reds.len()
    );
}

fn make_test_orbital_grid(center_bohr: [f64; 3], axis: [f64; 3]) -> crate::chem::grid::ScalarGrid {
    use crate::chem::grid::{FieldKind, ScalarGrid};
    let n = 22usize;
    let half = 5.5f64;
    let step = (2.0 * half) / (n as f64 - 1.0);
    let mut data = Vec::with_capacity(n * n * n);
    for ix in 0..n {
        let x = -half + ix as f64 * step - center_bohr[0];
        for iy in 0..n {
            let y = -half + iy as f64 * step - center_bohr[1];
            for iz in 0..n {
                let z = -half + iz as f64 * step - center_bohr[2];
                let r2 = x * x + y * y + z * z;
                let proj = x * axis[0] + y * axis[1] + z * axis[2];
                data.push((proj * (-0.34 * r2).exp()) as f32);
            }
        }
    }
    ScalarGrid::new(
        [-half, -half, -half],
        [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        [n, n, n],
        data,
        FieldKind::Orbital,
        "test_mo".into(),
        false,
    )
}

#[test]
fn cpu_backgrounds_preserve_exact_solid_gradient_and_vignette_colors() {
    use crate::render::material::{BackgroundStyle, LightPreset};

    let (w, h) = (160i32, 120i32);
    let mut app = load_xyz("1\n\nH 0.0 0.0 0.0\n");
    app.view.show_menu = false;
    app.view.axes = false;
    app.view.show_h = false;
    app.render_settings.light_preset = LightPreset::StudioThreePoint;
    app.render_settings.exposure = 1.45;

    // 1. Exact Solid background must never be altered by exposure or ACES tonemapping.
    app.render_settings.background = BackgroundStyle::Solid(0x0f172a);
    let px_solid = render(&mut app, w, h);
    assert_eq!(
        px_solid[(100 * w + 140) as usize],
        0x0f172a,
        "Solid background color must remain exact even when PBR + exposure=1.45 are active"
    );

    // 2. VerticalGradient interpolates cleanly from top to bottom.
    app.render_settings.background = BackgroundStyle::VerticalGradient {
        top: 0x1e293b,
        bottom: 0xe2e8f0,
    };
    let px_grad = render(&mut app, w, h);
    let top_r = (px_grad[(2 * w + 140) as usize] >> 16) & 255;
    let mid_r = (px_grad[(60 * w + 140) as usize] >> 16) & 255;
    let bot_r = (px_grad[(117 * w + 140) as usize] >> 16) & 255;
    assert!(
        top_r < 50 && mid_r > 100 && mid_r < 170 && bot_r > 210,
        "VerticalGradient should interpolate smoothly top..bottom, got R=({top_r}, {mid_r}, {bot_r})"
    );

    // 3. RadialVignette preserves bright center and darker outer corners.
    app.render_settings.background = BackgroundStyle::RadialVignette {
        center: 0xf8fafc,
        edge: 0x0f172a,
    };
    let px_vig = render(&mut app, w, h);
    let center_r = (px_vig[(60 * w + 80) as usize] >> 16) & 255;
    let corner_r = (px_vig[(118 * w + 158) as usize] >> 16) & 255;
    assert!(
        center_r > 235 && corner_r < 80,
        "RadialVignette should keep center bright and corners dark, got center_r={center_r}, corner_r={corner_r}"
    );
}

#[test]
fn cpu_perspective_projection_scales_near_vs_far_atoms_and_surfaces() {
    use crate::render::camera::Projection;

    // Two identical carbon atoms at equal |x| and opposite depth z = +2.4 (near) vs z = -2.4 (far).
    // Note `load_xyz` centers `mol.origin` at `(0, 0, 0)` since the two atoms are symmetric.
    let (w, h) = (220i32, 160i32);
    let mut app = load_xyz("2\n\nC -1.3 0.0 2.4\nC 1.3 0.0 -2.4\n");
    app.view.show_menu = false;
    app.view.axes = false;
    app.view.rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    app.view.size = 4.6;

    let count_half = |px: &[u32], left: bool| -> usize {
        let mut n = 0usize;
        let x_range = if left { 0..(w / 2) } else { (w / 2)..w };
        for y in 54..h {
            for x in x_range.clone() {
                if px[(y * w + x) as usize] != 0xffffff {
                    n += 1;
                }
            }
        }
        n
    };

    app.view.projection = Projection::Orthographic;
    let px_ortho = render(&mut app, w, h);
    let ortho_near = count_half(&px_ortho, true);
    let ortho_far = count_half(&px_ortho, false);
    assert!(
        (ortho_near as i32 - ortho_far as i32).abs() <= 16,
        "Orthographic near ({ortho_near}) and far ({ortho_far}) atoms should have matching screen size"
    );

    app.view.projection = Projection::Perspective { fov_y_deg: 55.0 };
    let px_persp = render(&mut app, w, h);
    let persp_near = count_half(&px_persp, true);
    let persp_far = count_half(&px_persp, false);
    assert!(
        persp_near > (persp_far * 13) / 10,
        "Perspective near atom ({persp_near} px) must project larger than far atom ({persp_far} px)"
    );

    // Verify 3D orbital lobes also foreshorten under Perspective (near positive lobe vs far negative lobe).
    app.mol.atoms.clear();
    app.mol.bonds.clear();
    app.scene_cache.revs.geometry = app.scene_cache.revs.geometry.wrapping_add(1);
    app.scene_cache.revs.topology = app.scene_cache.revs.topology.wrapping_add(1);
    let grid = make_test_orbital_grid([0.0, 0.0, 0.0], [-0.55, 0.0, 0.835]);
    app.fields.add_grids(vec![grid]);
    let sidx = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .unwrap();
    app.fields.surfaces[sidx].iso = 0.09;
    app.fields.surfaces[sidx].appearance.opacity = 1.0;
    app.fields.rebuild_surface_blocking(sidx, app.mol.origin);

    app.view.projection = Projection::Orthographic;
    let px_surf_ortho = render(&mut app, w, h);
    let ortho_s_near = count_half(&px_surf_ortho, true);
    let ortho_s_far = count_half(&px_surf_ortho, false);
    assert!(
        (ortho_s_near as i32 - ortho_s_far as i32).abs() <= 20,
        "Orthographic near ({ortho_s_near}) and far ({ortho_s_far}) surface lobes should match"
    );

    app.view.projection = Projection::Perspective { fov_y_deg: 65.0 };
    let px_surf = render(&mut app, w, h);
    let surf_near = count_half(&px_surf, true);
    let surf_far = count_half(&px_surf, false);
    assert!(
        surf_near > (surf_far * 12) / 10,
        "Perspective near surface lobe ({surf_near} px) must project larger than far lobe ({surf_far} px)"
    );
}

#[test]
fn cpu_pbr_materials_and_light_rigs_respond_while_headlight_isolates_surfaces() {
    use crate::render::material::{LightPreset, MaterialPreset, QualityPreset};
    use crate::surface::LobeMode;

    let (w, h) = (240i32, 160i32);
    // Single atom on the left (-2.0 A) and single positive orbital lobe on the right (+2.4 Bohr) with disjoint x-bounds.
    let mut app = load_xyz("2\n\nFe -2.0 0.0 0.0\nH 2.0 0.0 0.0\n");
    app.view.show_menu = false;
    app.view.axes = false;
    app.view.show_h = false;
    app.view.style = Style::Sphere;
    app.view.rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    app.view.size = 4.8;

    let grid = make_test_orbital_grid([2.4, 0.0, 0.0], [1.0, 0.0, 0.0]);
    app.fields.add_grids(vec![grid]);
    let sidx = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .unwrap();
    app.fields.surfaces[sidx].iso = 0.08;
    app.fields.surfaces[sidx].appearance.lobe_mode = LobeMode::PositiveOnly;
    app.fields.surfaces[sidx].appearance.opacity = 1.0;
    app.fields.surfaces[sidx].appearance.outline = false;
    app.fields.rebuild_surface_blocking(sidx, app.mol.origin);

    // Disable FXAA during isolation check so pixel comparison isolates pure shading.
    app.render_settings.quality = QualityPreset::Performance;
    app.render_settings.light_preset = LightPreset::Headlight;
    app.render_settings.atom_material = MaterialPreset::Plastic;
    let px_head_plastic = render(&mut app, w, h);

    app.render_settings.atom_material = MaterialPreset::Gold;
    let px_head_gold = render(&mut app, w, h);

    let mut atom_diff = 0usize;
    let mut surf_diff = 0usize;
    for y in 54..h {
        for x in 0..(w / 2 - 10) {
            let i = (y * w + x) as usize;
            if px_head_plastic[i] != px_head_gold[i] {
                atom_diff += 1;
            }
        }
        for x in (w / 2 + 15)..w {
            let i = (y * w + x) as usize;
            if px_head_plastic[i] != px_head_gold[i] {
                surf_diff += 1;
            }
        }
    }
    assert!(
        atom_diff > 100,
        "Switching atom_material from Plastic to Gold must alter CPU atom shading (got {atom_diff} diff px)"
    );
    assert_eq!(
        surf_diff, 0,
        "Switching atom_material while LightPreset remains Headlight must not alter 3D surface shading"
    );

    // Procedural 3D Wood material must differ from Gold.
    app.render_settings.atom_material = MaterialPreset::Wood;
    let px_head_wood = render(&mut app, w, h);
    assert_ne!(px_head_gold, px_head_wood, "Procedural 3D Wood material must shade distinctly");

    // Switching LightPreset to StudioThreePoint and RimBacklit must re-light 3D surfaces,
    // and toggling camera_fixed_lights under a rotated camera must change lighting direction.
    app.view.rot = [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ];
    app.render_settings.light_preset = LightPreset::StudioThreePoint;
    app.render_settings.camera_fixed_lights = true;
    let px_studio_cam = render(&mut app, w, h);

    app.render_settings.camera_fixed_lights = false;
    let px_studio_world = render(&mut app, w, h);
    assert_ne!(
        px_studio_cam, px_studio_world,
        "Toggling camera_fixed_lights under rotated camera must change world vs view light directions"
    );

    app.render_settings.light_preset = LightPreset::RimBacklit;
    let px_rim = render(&mut app, w, h);
    assert_ne!(px_studio_world, px_rim, "RimBacklit rig must differ from StudioThreePoint");

    // Post-FX (AO, depth_cue, global outlines) must modify the frame and match 1-band == 8-band.
    let mut fx_app = load_xyz("3\n\nO 0.0 0.0 1.2\nC 0.3 0.2 -0.2\nN -0.4 -0.2 -1.6\n");
    fx_app.view.show_menu = false;
    fx_app.view.axes = false;
    fx_app.view.style = Style::Sphere;
    fx_app.render_settings.quality = QualityPreset::High;
    fx_app.render_settings.light_preset = LightPreset::StudioThreePoint;
    let px_no_fx = render(&mut fx_app, 180, 140);

    fx_app.render_settings.ambient_occlusion = true;
    let px_ao = render(&mut fx_app, 180, 140);
    assert_ne!(px_no_fx, px_ao, "CPU depth AO must shade contact crevices");

    fx_app.render_settings.depth_cue = true;
    fx_app.render_settings.depth_cue_strength = 0.85;
    let px_fog = render(&mut fx_app, 180, 140);
    assert_ne!(px_ao, px_fog, "CPU depth_cue must fade distant geometry toward background");

    fx_app.render_settings.outlines = true;
    fx_app.render_settings.outline_width = 2.0;
    let mut px_b1 = vec![0xffffffu32; (180 * 140) as usize];
    let mut buf1 = Buffers::default();
    buf1.reset(px_b1.len());
    {
        let mut c1 = Canvas { px: &mut px_b1, buf: &mut buf1, w: 180, h: 140 };
        fx_app.paint_with_bands(&mut c1, 1);
    }
    let mut px_b8 = vec![0xffffffu32; (180 * 140) as usize];
    let mut buf8 = Buffers::default();
    buf8.reset(px_b8.len());
    {
        let mut c8 = Canvas { px: &mut px_b8, buf: &mut buf8, w: 180, h: 140 };
        fx_app.paint_with_bands(&mut c8, 8);
    }
    assert_ne!(px_fog, px_b1, "CPU global scene outlines must draw silhouette borders");
    assert_eq!(px_b1, px_b8, "CPU PBR + AO + depth_cue + outlines must be 1-band vs 8-band deterministic");
}

#[test]
fn cpu_contour_fxaa_smooths_diagonal_surface_silhouette_edges() {
    use crate::render::material::QualityPreset;
    use crate::surface::LobeMode;
    use std::collections::HashSet;

    let (w, h) = (200i32, 160i32);
    let mut app = load_xyz("1\n\nH 0.0 0.0 0.0\n");
    app.view.show_menu = false;
    app.view.axes = false;
    app.view.show_h = false;
    app.view.size = 4.2;

    let grid = make_test_orbital_grid([0.0, 0.0, 0.0], [0.707, 0.707, 0.0]);
    app.fields.add_grids(vec![grid]);
    let sidx = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .unwrap();
    app.fields.surfaces[sidx].iso = 0.09;
    app.fields.surfaces[sidx].appearance.lobe_mode = LobeMode::PositiveOnly;
    app.fields.surfaces[sidx].appearance.pos_color = 0x2563eb;
    app.fields.surfaces[sidx].appearance.opacity = 1.0;
    app.fields.surfaces[sidx].appearance.ambient = 1.0;
    app.fields.surfaces[sidx].appearance.diffuse = 0.0;
    app.fields.surfaces[sidx].appearance.specular = 0.0;
    app.fields.surfaces[sidx].appearance.rim_strength = 0.0;
    app.fields.surfaces[sidx].appearance.outline = false;
    app.fields.rebuild_surface_blocking(sidx, app.mol.origin);

    app.render_settings.quality = QualityPreset::Balanced;
    let mut px1 = vec![0xffffffu32; (w * h) as usize];
    let mut buf1 = Buffers::default();
    buf1.reset(px1.len());
    {
        let mut c1 = Canvas { px: &mut px1, buf: &mut buf1, w, h };
        app.paint_with_bands(&mut c1, 1);
    }
    let mut px8 = vec![0xffffffu32; (w * h) as usize];
    let mut buf8 = Buffers::default();
    buf8.reset(px8.len());
    {
        let mut c8 = Canvas { px: &mut px8, buf: &mut buf8, w, h };
        app.paint_with_bands(&mut c8, 8);
    }
    assert_eq!(px1, px8, "CPU contour FXAA must match pixel-for-pixel across 1 and 8 bands");

    // Without FXAA, an unlit/ambient=1 opaque surface without outline has only 2 colors (0xffffff and 0x2563eb).
    let mut intermediate = 0usize;
    let mut shades = HashSet::new();
    for y in 56..h {
        for x in 0..w {
            let c = px1[(y * w + x) as usize];
            if c != 0xffffff && c != 0x2563eb {
                intermediate += 1;
                shades.insert(c);
            }
        }
    }
    assert!(
        intermediate >= 25 && shades.len() >= 6,
        "Contour FXAA 3.11 must smooth diagonal surface silhouettes (got {intermediate} blended px, {} shades)",
        shades.len()
    );
    assert_eq!(px1[((h - 4) * w + (w - 4)) as usize], 0xffffff);
}


#[test]
fn cpu_surface_rotation_keeps_native_resolution_up_to_42ms_and_bilinear_upscales_smoothly() {
    use std::collections::HashSet;
    use std::time::Instant;

    let mut app = load_xyz("2\n\nC -0.6 0.0 0.0\nC 0.6 0.0 0.0\n");
    let grid = make_test_orbital_grid([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    app.fields.add_grids(vec![grid]);
    let sidx = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .unwrap();
    app.fields.surfaces[sidx].iso = 0.08;
    app.fields.rebuild_surface_blocking(sidx, app.mol.origin);

    let now = Instant::now();
    // With visible 3D surfaces, rotation stays at crisp native 1x up to 42 ms.
    app.view.full_res_frame_ms = 32.0;
    app.begin_interactive_camera_motion(now);
    assert_eq!(
        app.view.interactive_div, 1,
        "Visible 3D surfaces at 32 ms/frame must remain at native 1x resolution during rotation"
    );
    assert!(app.view.full_res_due.is_none());

    app.view.full_res_frame_ms = 55.0;
    app.begin_interactive_camera_motion(now);
    assert_eq!(app.view.interactive_div, 2);
    assert!(app.view.full_res_due.is_some());

    app.view.full_res_frame_ms = 110.0;
    app.begin_interactive_camera_motion(now);
    assert_eq!(app.view.interactive_div, 3);

    // When surfaces are hidden, non-surface 16 ms / 60 ms thresholds remain intact.
    app.fields.surfaces[sidx].visible = false;
    app.view.full_res_frame_ms = 28.0;
    app.begin_interactive_camera_motion(now);
    assert_eq!(app.view.interactive_div, 2);

    // Parallel bilinear upscaling produces smooth interpolated texels and matches 1 vs 4 bands.
    let src = [0x000000u32, 0xffffff, 0x000000, 0xffffff];
    let mut dst1 = [0u32; 8 * 8];
    let mut dst4 = [0u32; 8 * 8];
    crate::render::cpu_shading::upscale_bilinear_par(&src, 2, 2, &mut dst1, 8, 8, 1);
    crate::render::cpu_shading::upscale_bilinear_par(&src, 2, 2, &mut dst4, 8, 8, 4);
    assert_eq!(dst1, dst4, "Bilinear upscale must be band-deterministic");
    let grays: HashSet<u32> = dst1
        .iter()
        .copied()
        .filter(|&c| c != 0x000000 && c != 0xffffff)
        .collect();
    assert!(
        grays.len() >= 3,
        "Bilinear upscale must produce smooth intermediate interpolated values, got {} intermediate shades",
        grays.len()
    );
}

#[test]
fn cpu_idle_2x2_refinement_fires_once_caches_3d_scene_and_invalidates_on_change() {
    use crate::render::material::{LightPreset, QualityPreset};
    use crate::surface::LobeMode;
    use std::time::{Duration, Instant};

    let (w, h) = (180i32, 140i32);
    let mut app = load_xyz("1\n\nH 0.0 0.0 0.0\n");
    app.view.show_menu = false;
    app.view.axes = false;
    app.view.show_h = false;
    app.view.size = 4.2;
    app.view.full_res_frame_ms = 18.0;
    app.render_settings.quality = QualityPreset::Balanced;

    let grid = make_test_orbital_grid([0.0, 0.0, 0.0], [0.6, 0.8, 0.0]);
    app.fields.add_grids(vec![grid]);
    let sidx = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .unwrap();
    app.fields.surfaces[sidx].iso = 0.09;
    app.fields.surfaces[sidx].appearance.lobe_mode = LobeMode::PositiveOnly;
    app.fields.surfaces[sidx].appearance.opacity = 1.0;
    app.fields.surfaces[sidx].appearance.outline = false;
    app.fields.rebuild_surface_blocking(sidx, app.mol.origin);

    let t0 = Instant::now();
    let mut px_1x = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();
    buf.reset(px_1x.len());
    {
        let mut c = Canvas { px: &mut px_1x, buf: &mut buf, w, h };
        app.paint_live_frame(&mut c, t0);
    }
    // After a live 1x frame while idle, CPU schedules ONE 90 ms 2x2 refinement timer.
    assert!(
        app.view.refine_due.is_some(),
        "Idle 1x CPU frame under Balanced quality must arm one-shot 2x2 refinement wakeup"
    );
    assert_eq!(app.backend.cpu_ssaa_stats(), (0, 0));

    let (fired_early, wake_early) = app.tick_gpu_refinement(t0 + Duration::from_millis(40));
    assert!(!fired_early && wake_early.is_some());

    let (fired, wake_after) = app.tick_gpu_refinement(t0 + Duration::from_millis(95));
    assert!(fired && wake_after.is_none());
    assert!(app.view.refine_step_pending);

    // Execute the one-shot 2x2 refinement step: populates cache and immediately returns refine_due to None (0% idle CPU).
    let mut px_2x = vec![0xffffffu32; (w * h) as usize];
    {
        let mut c = Canvas { px: &mut px_2x, buf: &mut buf, w, h };
        app.paint_live_frame(&mut c, t0 + Duration::from_millis(96));
    }
    assert!(
        app.view.refine_due.is_none(),
        "CPU idle 2x2 refinement must fire once and clear refine_due to None for 0% idle CPU"
    );
    assert_eq!(app.backend.cpu_ssaa_stats(), (1, 0));
    assert_ne!(px_1x, px_2x, "2x2 supersampled idle pass must refine 1x scene pixels");

    // Subsequent overlay-only repaint (e.g. menu hover / tooltip fade) must reuse cached 2x2 3D buffer without re-rendering 3D or arming timers.
    app.view.menu_hover = Some(0);
    app.view.overlay_dirty = true;
    let mut px_hover = vec![0xffffffu32; (w * h) as usize];
    {
        let mut c = Canvas { px: &mut px_hover, buf: &mut buf, w, h };
        app.paint_live_frame(&mut c, t0 + Duration::from_millis(140));
    }
    assert_eq!(
        app.backend.cpu_ssaa_stats(),
        (1, 1),
        "Overlay-only draw while stationary must hit the cached 2x2 3D scene buffer"
    );
    assert!(
        app.view.refine_due.is_none(),
        "Overlay-only cache hit must remain at 0% idle CPU with refine_due == None"
    );

    // Camera rotation or RenderSettings change must immediately invalidate the cache and render fresh 1x pose.
    app.view.rot = [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ];
    let mut px_rot = vec![0xffffffu32; (w * h) as usize];
    {
        let mut c = Canvas { px: &mut px_rot, buf: &mut buf, w, h };
        app.paint_live_frame(&mut c, t0 + Duration::from_millis(200));
    }
    assert_ne!(px_2x, px_rot, "Rotating camera must immediately invalidate cached 3D frame");
    assert!(!app.backend.has_valid_cpu_ssaa_cache());

    // Populate cache again, then verify RenderSettings change also invalidates it.
    let _ = app.tick_gpu_refinement(t0 + Duration::from_millis(300));
    {
        let mut c = Canvas { px: &mut px_rot, buf: &mut buf, w, h };
        app.paint_live_frame(&mut c, t0 + Duration::from_millis(301));
    }
    assert!(app.backend.has_valid_cpu_ssaa_cache());
    app.render_settings.light_preset = LightPreset::StudioThreePoint;
    let mut px_relight = vec![0xffffffu32; (w * h) as usize];
    {
        let mut c = Canvas { px: &mut px_relight, buf: &mut buf, w, h };
        app.paint_live_frame(&mut c, t0 + Duration::from_millis(350));
    }
    assert_ne!(px_rot, px_relight, "Changing RenderSettings must immediately invalidate cached 3D frame");
    assert!(!app.backend.has_valid_cpu_ssaa_cache());
}


#[test]
fn cpu_idle_ssaa_skips_above_2560x1600_without_infinite_90ms_loop() {
    use crate::render::material::QualityPreset;
    use std::time::Instant;

    let mut app = App::new();
    app.render_settings.quality = QualityPreset::Balanced;
    app.view.full_res_frame_ms = 20.0;
    app.view.last_size = (2880, 1800); // 5.18M px > 2560*1600 (4.096M px)

    let now = Instant::now();
    app.schedule_gpu_refinement_idle(now);
    assert!(
        app.view.refine_due.is_none(),
        "Viewports above 2560x1600 must not arm CPU 2x2 SSAA wakeup"
    );
    app.finish_frame_refinement(1, false, 0, 1, now);
    assert!(
        app.view.refine_due.is_none(),
        "Large viewport 1x draw must not enter a 90 ms re-render loop"
    );
    app.finish_frame_refinement(1, true, 0, 4, now);
    assert!(
        app.view.refine_due.is_none(),
        "Skipped refine step must never re-arm refine_due"
    );
}

#[test]
fn cpu_ssaa_cache_invalidates_on_view_toggles_vib_modes_and_releases_scratch_ram() {
    use crate::chem::bonds::Bond;
    use crate::io::vibrations::{VibMode, Vibrations};
    use crate::render::material::QualityPreset;
    use std::time::{Duration, Instant};

    let (w, h) = (180i32, 140i32);
    let mut app = load_xyz("3\n\nC -0.7 0.0 0.0\nC 0.7 0.0 0.0\nH -1.5 0.9 0.0\n");
    app.mol.bonds = vec![Bond {
        a: 0,
        b: 1,
        order: 2,
        aromatic: true,
        dative: false,
        side: [0.0, 1.0, 0.0],
    }];
    app.bump_topology_rev();
    app.view.show_menu = false;
    app.view.axes = false;
    app.view.size = 3.6;
    app.view.full_res_frame_ms = 14.0;
    app.render_settings.quality = QualityPreset::Balanced;

    let mut buf = Buffers::default();
    let mut px = vec![0xffffffu32; (w * h) as usize];
    buf.reset(px.len());

    let populate_cache = |app: &mut App, buf: &mut Buffers, t: Instant| -> Vec<u32> {
        let mut out = vec![0xffffffu32; (w * h) as usize];
        {
            let mut c = Canvas { px: &mut out, buf, w, h };
            app.paint_live_frame(&mut c, t);
        }
        let _ = app.tick_gpu_refinement(t + Duration::from_millis(95));
        {
            let mut c = Canvas { px: &mut out, buf, w, h };
            app.paint_live_frame(&mut c, t + Duration::from_millis(96));
        }
        assert!(app.backend.has_valid_cpu_ssaa_cache());
        out
    };

    let t0 = Instant::now();
    let px_with_h = populate_cache(&mut app, &mut buf, t0);
    // Issue #6: high-res 2x2 scratch buffers must be released immediately after resolve.
    assert_eq!(
        app.backend.cpu_ssaa_scratch_bytes(),
        0,
        "CpuBackend must release 2x2 hi-res scratch memory after resolving ssaa_resolved_px"
    );

    // 1. Toggling `show_h` (H key) without manual rev bump must invalidate cache.
    app.view.show_h = false;
    {
        let mut c = Canvas { px: &mut px, buf: &mut buf, w, h };
        app.paint_live_frame(&mut c, t0 + Duration::from_millis(120));
    }
    assert!(!app.backend.has_valid_cpu_ssaa_cache(), "show_h toggle must invalidate SSAA cache");
    assert_ne!(px_with_h, px);

    // 2. Toggling `numbers` while `symbols` is already active (L + N both true) must invalidate cache.
    app.view.symbols = true;
    let px_sym = populate_cache(&mut app, &mut buf, t0 + Duration::from_millis(200));
    app.view.numbers = true;
    {
        let mut c = Canvas { px: &mut px, buf: &mut buf, w, h };
        app.paint_live_frame(&mut c, t0 + Duration::from_millis(320));
    }
    assert!(!app.backend.has_valid_cpu_ssaa_cache(), "adding numbers to symbols must invalidate SSAA cache");
    assert_ne!(px_sym, px);

    // 3. Toggling `kekule` (K key) on an aromatic bond must invalidate cache.
    app.view.symbols = false;
    app.view.numbers = false;
    let px_arom = populate_cache(&mut app, &mut buf, t0 + Duration::from_millis(400));
    app.view.kekule = !app.view.kekule;
    {
        let mut c = Canvas { px: &mut px, buf: &mut buf, w, h };
        app.paint_live_frame(&mut c, t0 + Duration::from_millis(520));
    }
    assert!(!app.backend.has_valid_cpu_ssaa_cache(), "kekule toggle must invalidate SSAA cache");
    assert_ne!(px_arom, px);

    // 4. Clearing `input.pick` (Esc key) must invalidate cache.
    app.input.pick = vec![0];
    let px_picked = populate_cache(&mut app, &mut buf, t0 + Duration::from_millis(600));
    app.input.pick.clear();
    {
        let mut c = Canvas { px: &mut px, buf: &mut buf, w, h };
        app.paint_live_frame(&mut c, t0 + Duration::from_millis(720));
    }
    assert!(!app.backend.has_valid_cpu_ssaa_cache(), "clearing pick must invalidate SSAA cache");
    assert_ne!(px_picked, px);

    // 5. Switching paused vibration modes with identical `disp[0]` and differing `disp[1]` must invalidate cache.
    app.vib.vibrations = Some(Vibrations {
        program: crate::io::trajectory::Program::Xyz,
        base_atoms: app.mol.atoms.clone(),
        modes: vec![
            VibMode {
                index: 1,
                freq_cm1: 1200.0,
                symmetry: String::new(),
                ir_intensity: Some(10.0),
                raman_activity: None,
                disp: vec![[0.25, 0.0, 0.0], [0.0, 0.65, 0.0], [0.0, 0.0, 0.0]],
            },
            VibMode {
                index: 2,
                freq_cm1: 1350.0,
                symmetry: String::new(),
                ir_intensity: Some(12.0),
                raman_activity: None,
                disp: vec![[0.25, 0.0, 0.0], [0.0, -0.65, 0.0], [0.0, 0.0, 0.0]],
            },
        ],
    });
    app.vib.vectors = true;
    app.vib.mode = Some(0);
    let px_m0 = populate_cache(&mut app, &mut buf, t0 + Duration::from_millis(800));
    app.vib.mode = Some(1);
    {
        let mut c = Canvas { px: &mut px, buf: &mut buf, w, h };
        app.paint_live_frame(&mut c, t0 + Duration::from_millis(920));
    }
    assert!(!app.backend.has_valid_cpu_ssaa_cache(), "switching vib mode must invalidate SSAA cache");
    assert_ne!(px_m0, px);

    // 6. Toggling `render_settings.shadows` must invalidate cache.
    let _ = populate_cache(&mut app, &mut buf, t0 + Duration::from_millis(1000));
    app.render_settings.shadows = !app.render_settings.shadows;
    {
        let mut c = Canvas { px: &mut px, buf: &mut buf, w, h };
        app.paint_live_frame(&mut c, t0 + Duration::from_millis(1120));
    }
    assert!(!app.backend.has_valid_cpu_ssaa_cache(), "shadows toggle must invalidate SSAA cache");
}

#[test]
fn cpu_settings_window_enables_lighting_sliders_post_fx_and_backgrounds() {
    use crate::app::render_view::RenderAction;
    use crate::app::RenderTab;
    use crate::render::material::QualityPreset;

    let mut app = App::new();
    assert!(!app.backend.is_gpu());
    app.render_settings.quality = QualityPreset::Balanced;
    app.render_settings.outlines = true;
    app.render_settings.depth_cue = true;

    app.render_win.tab = RenderTab::Lighting;
    let lay_light = app.render_layout(520, 560, 1.0);
    assert_eq!(lay_light.sliders.len(), 4);
    for sl in &lay_light.sliders {
        assert!(sl.enabled, "Lighting slider '{}' must be enabled on CPU", sl.label);
    }
    for action in [RenderAction::ApplySuggestedLighting, RenderAction::ResetLightingSliders] {
        let c = lay_light.controls.iter().find(|c| c.action == action).unwrap();
        assert!(c.enabled, "Lighting button '{}' must be enabled on CPU", c.label);
    }

    app.render_win.tab = RenderTab::Effects;
    let lay_fx = app.render_layout(520, 560, 1.0);
    let sh_btn = lay_fx.controls.iter().find(|c| c.action == RenderAction::ToggleShadows).unwrap();
    assert!(!sh_btn.enabled, "Soft Shadows should remain disabled on CPU");
    for action in [
        RenderAction::ToggleAo,
        RenderAction::ToggleOutlines,
        RenderAction::ToggleDepthCue,
    ] {
        let c = lay_fx.controls.iter().find(|c| c.action == action).unwrap();
        assert!(c.enabled, "Effects control '{}' must be enabled on CPU", c.label);
    }
    let outline_sl = lay_fx.sliders.iter().find(|s| s.label == "Outline Width").unwrap();
    let fog_sl = lay_fx.sliders.iter().find(|s| s.label == "Depth Cue Strength").unwrap();
    assert!(outline_sl.enabled && fog_sl.enabled, "Outline/DepthCue sliders must be enabled on CPU");
    for c in lay_fx.controls.iter().filter(|c| matches!(c.action, RenderAction::SetBackground(_))) {
        assert!(c.enabled, "Background preset '{}' must be enabled on CPU", c.label);
    }
}

#[test]
fn cpu_mixed_front_and_all_layers_surfaces_and_opaque_overlap_are_order_independent() {
    use crate::render::mesh_raster::MeshMaterial;

    let (w, h) = (80i32, 80i32);
    let nrm = [[0.0f32, 0.0, 1.0]; 4];
    let tris = [[0u32, 1, 2], [0, 2, 3]];
    let quad = |z: f32| -> [[f32; 3]; 4] {
        [
            [15.0, 15.0, z],
            [65.0, 15.0, z],
            [65.0, 65.0, z],
            [15.0, 65.0, z],
        ]
    };
    let base_mat = MeshMaterial {
        opacity: 0.50,
        ambient: 1.0,
        diffuse: 0.0,
        specular: 0.0,
        shininess: 8.0,
        rim_strength: 0.0,
        cel_bands: 0,
        mesh_overlay: false,
        flat_shading: false,
        all_layers: true,
        surface_id: 1,
    };
    let all_mat = MeshMaterial { all_layers: true, surface_id: 1, ..base_mat };
    let front_mat = MeshMaterial { all_layers: false, surface_id: 2, ..base_mat };

    let q_hi = quad(20.0);
    let q_mid = quad(0.0);
    let q_lo = quad(-20.0);

    let render_mixed = |all_first: bool, bands: usize| -> Vec<u32> {
        let mut px = vec![0xffffffu32; (w * h) as usize];
        let mut buf = Buffers::default();
        buf.reset(px.len());
        buf.reset_surface_with_oit(true);
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
        canvas.par_bands(bands, |band| {
            if all_first {
                band.draw_surface_mesh_ordered(&q_hi, &nrm, &[0xff0000], &tris, None, &all_mat);
                band.draw_surface_mesh_ordered(&q_lo, &nrm, &[0xff0000], &tris, None, &all_mat);
                band.draw_surface_mesh_ordered(&q_mid, &nrm, &[0x00ff00], &tris, None, &front_mat);
            } else {
                band.draw_surface_mesh_ordered(&q_mid, &nrm, &[0x00ff00], &tris, None, &front_mat);
                band.draw_surface_mesh_ordered(&q_hi, &nrm, &[0xff0000], &tris, None, &all_mat);
                band.draw_surface_mesh_ordered(&q_lo, &nrm, &[0xff0000], &tris, None, &all_mat);
            }
            band.composite_surface_layer();
        });
        px
    };

    let px_af_1 = render_mixed(true, 1);
    let px_fa_1 = render_mixed(false, 1);
    let px_af_8 = render_mixed(true, 8);
    assert_eq!(
        px_af_1, px_fa_1,
        "Mixed FrontLayer + AllLayers compositing must not depend on surface draw order"
    );
    assert_eq!(px_af_1, px_af_8);
    let mid_px = px_af_1[(40 * w + 40) as usize];
    let g = (mid_px >> 8) & 255;
    // Pure white (255) under two 50% red sheets without green would give G = 255 * 0.5 * 0.5 = 64.
    // With 50% green FrontLayer at z=0 between z=+20 and z=-20:
    // z=-20 red over white => G=128; z=0 green (G=255, a=0.5) over G=128 => G=191; z=+20 red (G=0, a=0.5) over G=191 => G ~ 96!
    assert!(
        (85..=110).contains(&g),
        "FrontLayer green sheet at z=0 must composite strictly between z=+20 and z=-20 (got G={g})"
    );

    // Opaque overlapping surface triangles within SURFACE_SOFT_Z (dz = 0.25 < 0.65) must NOT soft-blend into each other.
    let op_mat = MeshMaterial { opacity: 1.0, all_layers: false, ..base_mat };
    let q_op_back = quad(10.0);
    let q_op_front = quad(10.25);
    let render_opaque_pair = |front_first: bool| -> u32 {
        let mut px = vec![0xffffffu32; (w * h) as usize];
        let mut buf = Buffers::default();
        buf.reset(px.len());
        buf.reset_surface_with_oit(false);
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
        if front_first {
            canvas.draw_surface_mesh(&q_op_front, &nrm, &[0xdc2626], &tris, &op_mat);
            canvas.draw_surface_mesh(&q_op_back, &nrm, &[0x2563eb], &tris, &op_mat);
        } else {
            canvas.draw_surface_mesh(&q_op_back, &nrm, &[0x2563eb], &tris, &op_mat);
            canvas.draw_surface_mesh(&q_op_front, &nrm, &[0xdc2626], &tris, &op_mat);
        }
        px[(40 * w + 40) as usize]
    };
    assert_eq!(render_opaque_pair(true), 0xdc2626);
    assert_eq!(
        render_opaque_pair(false),
        0xdc2626,
        "Closer opaque surface triangle must cleanly overwrite farther opaque surface triangle without soft_z seam blending"
    );
}

#[test]
fn cpu_perspective_sphere_front_depth_matches_linear_view_depth_against_surface() {
    use crate::chem::grid::{FieldKind, ScalarGrid};
    use crate::render::camera::Projection;
    use crate::surface::LobeMode;

    // Single C atom centered at (0, 0, +2.0 A) (`mol.origin` pinned to (0,0,0) via symmetric dummy H hidden).
    // C vdW radius = 1.70 A -> true sphere front apex is at z_world = +3.70 A.
    let (w, h) = (160i32, 160i32);
    let mut app = load_xyz("2\n\nC 0.0 0.0 2.0\nH 0.0 0.0 -2.0\n");
    app.view.show_menu = false;
    app.view.axes = false;
    app.view.show_h = false;
    app.view.style = Style::Sphere;
    app.view.rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    app.view.size = 4.0;
    app.view.projection = Projection::Perspective { fov_y_deg: 65.0 };

    // Build a Bohr-unit slab (`ScalarGrid` axes are in Bohr) whose positive isosurface sits around z ~ +3.90..+4.20 A,
    // strictly IN FRONT of the C sphere's true front apex (+3.70 A), but behind the buggy k_eff-inflated apex (~+4.55 A).
    use crate::chem::grid::{ANG_TO_BOHR, BOHR_TO_ANG};
    let n = 25usize;
    let half_bohr = 4.6 * ANG_TO_BOHR;
    let step_bohr = (2.0 * half_bohr) / (n as f64 - 1.0);
    let mut data = Vec::with_capacity(n * n * n);
    for ix in 0..n {
        let x_ang = (-half_bohr + ix as f64 * step_bohr) * BOHR_TO_ANG;
        for iy in 0..n {
            let y_ang = (-half_bohr + iy as f64 * step_bohr) * BOHR_TO_ANG;
            for iz in 0..n {
                let z_ang = (-half_bohr + iz as f64 * step_bohr) * BOHR_TO_ANG;
                let dz = z_ang - 4.05;
                let r2 = (x_ang * x_ang + y_ang * y_ang) * 0.35 + dz * dz * 14.0;
                data.push((-r2).exp() as f32);
            }
        }
    }
    let grid = ScalarGrid::new(
        [-half_bohr, -half_bohr, -half_bohr],
        [
            [step_bohr, 0.0, 0.0],
            [0.0, step_bohr, 0.0],
            [0.0, 0.0, step_bohr],
        ],
        [n, n, n],
        data,
        FieldKind::Density,
        "front_cap".into(),
        false,
    );
    app.fields.add_grids(vec![grid]);
    let sidx = app.fields.create_surface_for_field(0, app.mol.origin).unwrap();
    app.fields.surfaces[sidx].iso = 0.65; // half-thickness dz = sqrt(-ln(0.65)/18) = 0.154 A -> back face at z = 3.896 A > 3.70 A!
    app.fields.surfaces[sidx].appearance.lobe_mode = LobeMode::PositiveOnly;
    app.fields.surfaces[sidx].appearance.pos_color = 0x2563eb;
    app.fields.surfaces[sidx].appearance.opacity = 1.0;
    app.fields.rebuild_surface_blocking(sidx, app.mol.origin);

    let px = render(&mut app, w, h);
    let center = px[((h / 2) * w + (w / 2)) as usize];
    let r = (center >> 16) & 255;
    let b = center & 255;
    assert!(
        b > r + 40,
        "Opaque blue surface at z>=3.90 A must occlude C sphere (front apex z=3.70 A) under Perspective, got {center:#08x}"
    );
}
