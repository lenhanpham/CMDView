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
