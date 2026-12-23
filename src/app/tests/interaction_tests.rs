use super::{load_xyz, render};
use crate::app::{App, Style};
use crate::chem::bonds::Method;
use crate::chem::{len, sub};
use crate::io::{export, formats};
use winit::keyboard::{Key, NamedKey};

#[test]
fn left_click_on_menu_options_toggles_state() {
    let c2h4 = std::fs::read_to_string("tests/C2H4.xyz").unwrap();
    let mut app = load_xyz(&c2h4);
    app.view.axes = true;
    app.view.zoom = 2.0;

    let click_row = |app: &mut App, row: i32| {
        let top = app.menu_top();
        app.input.mouse = (20.0, (top + row * 12 + 4) as f32);
        app.click();
    };

    // Nhấp biểu tượng 3 gạch ở góc trên trái để ẩn/hiện toàn bộ menu
    assert!(app.view.show_menu);
    app.input.mouse = (14.0, 12.0);
    app.click();
    assert!(!app.view.show_menu);
    // Khi menu đang ẩn, nhấp vào vị trí dòng cũ không kích hoạt tùy chọn
    let prev_h = app.view.show_h;
    click_row(&mut app, 0);
    assert_eq!(app.view.show_h, prev_h);
    // Nhấp lại biểu tượng 3 gạch để hiện menu
    app.input.mouse = (14.0, 12.0);
    app.click();
    assert!(app.view.show_menu);

    assert!(app.view.show_h);
    click_row(&mut app, 0);
    assert!(!app.view.show_h);

    assert!(!app.view.symbols);
    click_row(&mut app, 1);
    assert!(app.view.symbols);

    assert!(!app.view.numbers);
    click_row(&mut app, 2);
    assert!(app.view.numbers);

    assert_eq!(app.view.style, Style::BallAndStick);
    click_row(&mut app, 3);
    assert_eq!(app.view.style, Style::Sphere);
    click_row(&mut app, 3);
    assert_eq!(app.view.style, Style::Stick);
    click_row(&mut app, 3);
    assert_eq!(app.view.style, Style::BallAndStick);

    assert!(app.view.axes);
    click_row(&mut app, 4);
    assert!(!app.view.axes);

    assert_eq!(app.view.zoom, 2.0);
    click_row(&mut app, 5); // R: Reset
    assert_eq!(app.view.zoom, 1.0);

    assert!(app.mol.method == Method::Valence);
    click_row(&mut app, 6); // B: Bond order
    assert!(app.mol.method == Method::Length);

    assert!(!app.view.kekule);
    click_row(&mut app, 7); // K: Kekule
    assert!(app.view.kekule);

    assert!(app.view.show_cell);
    click_row(&mut app, 12); // U: Unit Cell
    assert!(!app.view.show_cell);

    assert!(!app.view.show_info);
    click_row(&mut app, 13); // I: Info
    assert!(app.view.show_info);
    let px = render(&mut app, 500, 300);
    assert!(px.iter().any(|&c| c == 0x94a3b8), "info panel border should be rendered");
    // Nhấp bên trong hộp thông tin: giữ nguyên hộp mở
    app.input.mouse = (250.0, 150.0);
    app.click();
    assert!(app.view.show_info);
    // Nhấp bên ngoài hộp thông tin: tự động đóng hộp
    app.input.mouse = (10.0, 290.0);
    app.click();
    assert!(!app.view.show_info);
}

#[test]
fn bond_click_cycles_order_sets_dative_and_deletes() {
    // Hai nguyên tử O-N cách nhau 1.4 Å theo trục X, nằm tại z=0
    let mut app = load_xyz("2\n\nO -0.7 0.0 0.0\nN 0.7 0.0 0.0\n");
    app.mol.method = Method::Single;
    app.perceive();
    let _ = render(&mut app, 400, 400);
    assert_eq!(app.mol.bonds.len(), 1);
    assert_eq!(app.mol.bonds[0].order, 1);
    assert!(!app.mol.bonds[0].dative);

    // Đặt con trỏ vào đúng trung điểm liên kết (giữa hai quả cầu)
    let mid_x = (app.view.projected[0].0 + app.view.projected[1].0) * 0.5;
    let mid_y = (app.view.projected[0].1 + app.view.projected[1].1) * 0.5;
    app.input.mouse = (mid_x, mid_y);

    // Nhấp chuột trái (cách nhau > 400ms): 1 -> 2 -> 3 -> 1
    app.click();
    assert_eq!(app.mol.bonds[0].order, 2);
    assert!(!app.mol.bonds[0].dative);

    app.input.last_bond_click = None;
    app.click();
    assert_eq!(app.mol.bonds[0].order, 3);
    assert!(!app.mol.bonds[0].dative);

    app.input.last_bond_click = None;
    app.click();
    assert_eq!(app.mol.bonds[0].order, 1);
    assert!(!app.mol.bonds[0].dative);

    // Nhấp đúp chuột trái (hai lần liên tiếp trong <= 400ms): chuyển thành dative / TS bond
    app.input.last_bond_click = None;
    app.click();
    app.click();
    assert!(app.mol.bonds[0].dative);
    let px = render(&mut app, 400, 400);
    assert!(px.iter().any(|&c| c != 0xffffff));

    // Nhấp chuột trái 1 lần vào dative bond quay lại liên kết đơn
    app.click();
    assert!(!app.mol.bonds[0].dative);
    assert_eq!(app.mol.bonds[0].order, 1);

    // Nhấp chuột trái vào quả cầu nguyên tử chọn nguyên tử (không đổi bậc liên kết)
    app.input.mouse = (app.view.projected[0].0, app.view.projected[0].1);
    app.click();
    assert_eq!(app.mol.bonds.len(), 1);
    assert_eq!(app.mol.bonds[0].order, 1);
    assert_eq!(app.input.pick, vec![0]);

    // Nhấp chuột phải vào giữa liên kết sẽ xóa liên kết đó
    app.input.mouse = (mid_x, mid_y);
    app.right_click();
    assert!(app.mol.bonds.is_empty());

    // Chọn hai nguyên tử rồi tạo lại liên kết bằng Ctrl+B (add_bond)
    app.input.pick = vec![0, 1];
    app.add_bond();
    assert_eq!(app.mol.bonds.len(), 1);
    assert_eq!(app.mol.bonds[0].order, 1);
    assert!(app.input.pick.is_empty());

    // Gọi lại trên cùng cặp nguyên tử không tạo liên kết trùng
    app.input.pick = vec![1, 0];
    app.add_bond();
    assert_eq!(app.mol.bonds.len(), 1);
}

#[test]
fn dihedral_measurement_for_four_selected_atoms() {
    // Bố trí 4 nguyên tử có góc nhị diện +90°, -90°, 0° và 180°
    let mut app = load_xyz(
        "4\n\nC 0.0 1.0 0.0\nC 0.0 0.0 0.0\nC 0.0 0.0 -1.0\nC 1.0 0.0 -1.0\n",
    );
    app.input.pick = vec![0, 1, 2, 3];
    assert_eq!(app.measure(), "Dihedral C1–C2–C3–C4: 90.00°");

    // Đảo chiều D sang x = -1 -> -90°
    app.mol.atoms[3].p = sub([-1.0, 0.0, -1.0], [0.25, 0.25, -0.5]);
    app.mol.atoms[3].p[0] = app.mol.atoms[2].p[0] - 1.0;
    app.mol.atoms[3].p[1] = app.mol.atoms[2].p[1];
    app.mol.atoms[3].p[2] = app.mol.atoms[2].p[2];
    assert_eq!(app.measure(), "Dihedral C1–C2–C3–C4: -90.00°");

    // Cis (0°): D cùng hướng +Y với A
    app.mol.atoms[3].p = [app.mol.atoms[2].p[0], app.mol.atoms[2].p[1] + 1.0, app.mol.atoms[2].p[2]];
    assert_eq!(app.measure(), "Dihedral C1–C2–C3–C4: 0.00°");

    // Trans (180°): D ngược hướng -Y với A
    app.mol.atoms[3].p = [app.mol.atoms[2].p[0], app.mol.atoms[2].p[1] - 1.0, app.mol.atoms[2].p[2]];
    assert_eq!(app.measure(), "Dihedral C1–C2–C3–C4: 180.00°");
}

#[test]
fn export_publication_png_has_high_resolution_and_valid_chunks() {
    let c2h4 = std::fs::read_to_string("tests/C2H4.xyz").unwrap();
    let mut app = load_xyz(&c2h4);
    app.view.last_size = (900, 700);
    app.rotate(0.5, 0.7);
    app.view.axes = false;
    let (w, h, px) = app.render_publication(300);
    assert!(w >= 2400 && h >= 1800, "expected high-res publication image, got {w}x{h}");
    // Góc trên trái không có thanh menu (phải là nền trắng tinh)
    assert_eq!(px[(20 * w + 20) as usize], 0xffffff);

    let png = export::encode_png(w, h, &px, 300);
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert!(png.windows(4).any(|c| c == b"IHDR"));
    assert!(png.windows(4).any(|c| c == b"pHYs"));
    assert!(png.windows(4).any(|c| c == b"IDAT"));
    assert!(png.ends_with(b"IEND\xaeB`\x82"));
    // Đảm bảo nén thực sự hiệu quả (< 2 MB cho ảnh ~2800x2178)
    assert!(png.len() < 2_000_000, "PNG unexpectedly large: {} bytes", png.len());

    // Kiểm tra tùy chọn DPI khác (150 DPI và 600 DPI) và hộp thoại nhập DPI mặc định 300
    let (w150, h150, _) = app.export_dims(150);
    let (w600, h600, _) = app.export_dims(600);
    assert!(w150 < w as i32 && w600 > w as i32 && h150 < h as i32 && h600 > h as i32);

    app.open_export_prompt();
    assert_eq!(app.dialogs.export_prompt.as_ref().map(|i| i.text.as_str()), Some("300"));
    assert_eq!(app.dialogs.export_prompt.as_ref().map(|i| i.sel_range()), Some((0, 3)));
    assert_eq!(app.parsed_prompt_dpi(), 300);
    let modal_px = render(&mut app, 900, 700);
    assert!(modal_px.iter().any(|&c| c == 0x2563eb), "Export button should be rendered");

    // Bấm Delete xóa toàn bộ giá trị đang bôi đen, nhập 600, rồi dùng phím mũi tên sửa chữ số ở giữa -> 650
    assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::Delete)));
    assert_eq!(app.dialogs.export_prompt.as_ref().map(|i| i.text.as_str()), Some(""));
    for ch in ["6", "0", "0"] {
        assert!(app.handle_export_prompt_key(&Key::Character(ch.into())));
    }
    assert_eq!(app.parsed_prompt_dpi(), 600);
    // Di chuyển con trỏ sang trái 2 ký tự (giữa '6' và '0'), bấm Delete rồi gõ '5' -> "650"
    assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::ArrowLeft)));
    assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::ArrowLeft)));
    assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::Delete)));
    assert!(app.handle_export_prompt_key(&Key::Character("5".into())));
    assert_eq!(app.dialogs.export_prompt.as_ref().map(|i| i.text.as_str()), Some("650"));

    // Kéo chuột chọn toàn bộ văn bản trong ô DPI rồi bấm Delete -> trống
    let ex_lay = app.export_box();
    app.input.mouse = ((ex_lay.field_r.0 + 4) as f32, (ex_lay.field_r.1 + 8) as f32);
    assert!(app.export_mouse_down());
    app.input.mouse = ((ex_lay.field_r.0 + 60) as f32, (ex_lay.field_r.1 + 8) as f32);
    assert!(app.export_mouse_move());
    assert!(app.export_mouse_up());
    assert_eq!(app.dialogs.export_prompt.as_ref().map(|i| i.sel_range()), Some((0, 3)));
    assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::Delete)));
    assert_eq!(app.dialogs.export_prompt.as_ref().map(|i| i.text.as_str()), Some(""));

    // Nhấp ngoài hộp thoại sẽ đóng hộp thoại
    app.input.mouse = (10.0, 690.0);
    app.click();
    assert!(app.dialogs.export_prompt.is_none());

    if let Ok(path) = std::env::var("CMDVIEW_TEST_PNG") {
        std::fs::write(path, &png).unwrap();
    }
}

#[test]
fn export_coordinates_roundtrip_xyz_mol_mol2_cif_pdb() {
    let c2h4 = std::fs::read_to_string("tests/C2H4.xyz").unwrap();
    let mut app = load_xyz(&c2h4);
    app.mol.origin = [-2.0, -0.4, 0.4];
    let ref_cc = len(sub(app.mol.atoms[0].p, app.mol.atoms[1].p));

    let outputs = [
        ("xyz", export::format_xyz(&app.mol.atoms, app.mol.origin)),
        ("mol", export::format_mol(&app.mol.atoms, &app.mol.bonds, app.mol.origin)),
        ("mol2", export::format_mol2(&app.mol.atoms, &app.mol.bonds, app.mol.origin)),
        ("cif", export::format_cif(&app.mol.atoms, app.mol.origin)),
        ("pdb", export::format_pdb(&app.mol.atoms, &app.mol.bonds, app.mol.origin)),
    ];

    for (ext, text) in outputs {
        let formats::Structure { atoms, bonds, .. } = formats::parse(ext, &text)
            .unwrap_or_else(|| panic!("failed to re-parse exported {ext}:\n{text}"));
        assert_eq!(atoms.len(), app.mol.atoms.len(), "{ext}: atom count mismatch");
        for (orig, parsed) in app.mol.atoms.iter().zip(&atoms) {
            assert_eq!(orig.s, parsed.s, "{ext}: symbol mismatch");
        }
        let cc = len(sub(atoms[0].p, atoms[1].p));
        assert!((cc - ref_cc).abs() < 1e-2, "{ext}: C-C distance {cc} vs {ref_cc}");
        if matches!(ext, "mol" | "mol2") {
            assert_eq!(bonds.len(), app.mol.bonds.len(), "{ext}: bond count mismatch");
            assert!(bonds.iter().any(|b| b.2 == 2), "{ext}: C=C double bond should be preserved");
        }
    }
}
