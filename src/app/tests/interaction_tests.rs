use super::{load_xyz, render};
use crate::app::{App, Style};
use crate::chem::bonds::Method;
use crate::chem::{len, sub};
use crate::io::{export, formats};
use winit::keyboard::{Key, NamedKey};

#[test]
fn left_click_on_menu_options_toggles_state() {
    use crate::app::menu::{OpenSubmenu, VIEW_MENU_ROW};

    let c2h4 = std::fs::read_to_string("tests/C2H4.xyz").unwrap();
    let mut app = load_xyz(&c2h4);
    app.view.last_size = (900, 700);
    app.view.axes = true;
    app.view.zoom = 2.0;

    let click_row = |app: &mut App, row: usize| {
        let r = app.menu_item_rect(row);
        app.input.mouse = ((r.0 + r.2 / 2) as f32, (r.1 + r.3 / 2) as f32);
        app.click();
    };
    let click_view_item = |app: &mut App, idx: usize| {
        click_row(app, VIEW_MENU_ROW);
        assert_eq!(app.view.open_submenu, Some(OpenSubmenu::View));
        let sub = app.submenu_layout_at(OpenSubmenu::View, 900, 700, 1.0);
        let r = sub.items[idx];
        app.input.mouse = ((r.0 + r.2 / 2) as f32, (r.1 + r.3 / 2) as f32);
        app.click();
        assert_eq!(app.view.open_submenu, None);
    };

    // Nhấp biểu tượng 3 gạch ở góc trên trái để ẩn/hiện toàn bộ menu
    assert!(app.view.show_menu);
    app.input.mouse = (14.0, 12.0);
    app.click();
    assert!(!app.view.show_menu);
    // Khi menu đang ẩn, nhấp vào vị trí dòng cũ không mở View submenu
    click_row(&mut app, VIEW_MENU_ROW);
    assert_eq!(app.view.open_submenu, None);
    // Nhấp lại biểu tượng 3 gạch để hiện menu
    app.input.mouse = (14.0, 12.0);
    app.click();
    assert!(app.view.show_menu);

    assert!(app.view.show_h);
    click_view_item(&mut app, 0); // Show H
    assert!(!app.view.show_h);

    assert!(!app.view.symbols);
    click_view_item(&mut app, 1); // Element
    assert!(app.view.symbols);

    assert!(!app.view.numbers);
    click_view_item(&mut app, 2); // Number
    assert!(app.view.numbers);

    assert_eq!(app.view.style, Style::BallAndStick);
    click_view_item(&mut app, 3); // Display style
    assert_eq!(app.view.style, Style::Sphere);
    click_view_item(&mut app, 3);
    assert_eq!(app.view.style, Style::Stick);
    click_view_item(&mut app, 3);
    assert_eq!(app.view.style, Style::BallAndStick);

    assert!(app.view.axes);
    click_view_item(&mut app, 4); // Axes
    assert!(!app.view.axes);

    assert_eq!(app.view.zoom, 2.0);
    click_view_item(&mut app, 5); // Reset
    assert_eq!(app.view.zoom, 1.0);

    assert!(app.mol.method == Method::Valence);
    click_view_item(&mut app, 6); // Bond perception
    assert!(app.mol.method == Method::Length);

    assert!(!app.view.kekule);
    click_view_item(&mut app, 7); // Kekule
    assert!(app.view.kekule);

    assert!(app.view.show_cell);
    click_view_item(&mut app, 8); // Unit Cell
    assert!(!app.view.show_cell);

    assert!(!app.view.show_info);
    click_row(&mut app, 4); // I: Info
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
    // Xuất PNG tự động cắt gọn theo vùng chứa phân tử (nhỏ hơn kích thước toàn cửa sổ 900x700 phóng theo 300 DPI)
    let full_w = (900.0 * 300.0 / 96.0) as u32;
    let full_h = (700.0 * 300.0 / 96.0) as u32;
    assert!(w >= 800 && h >= 800, "expected high-res cropped image, got {w}x{h}");
    assert!(w < full_w && h < full_h, "expected cropped dimensions < full window {full_w}x{full_h}, got {w}x{h}");
    // Góc trên trái không có thanh menu (phải là nền trắng tinh)
    assert_eq!(px[(20 * w + 20) as usize], 0xffffff);
    // Phân tử nằm sát vùng đệm xuất ảnh (không bị khoảng trắng lớn ở bốn cạnh)
    let (mut min_y, mut max_y) = (h, 0u32);
    for y in 0..h {
        if px[(y * w) as usize..((y + 1) * w) as usize].iter().any(|&c| c != 0xffffff) {
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }
    assert!(min_y <= 60 && h - 1 - max_y <= 60, "expected tight vertical crop, margins top={min_y}, bottom={}", h - 1 - max_y);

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
    assert!(app.export_win.cached_bounds.is_some(), "export bounds should be cached on open");

    // Paint the dedicated Render Publication Image subwindow
    {
        use crate::render::{Buffers, Canvas};
        let (ew, eh) = app.export_win.win.size;
        let mut epx = vec![0xffffffu32; (ew * eh) as usize];
        let mut ebuf = Buffers::default();
        let mut ecan = Canvas { px: &mut epx, buf: &mut ebuf, w: ew, h: eh };
        app.paint_export_window(&mut ecan, 1.0);
        assert!(epx.iter().any(|&c| c == 0x2563eb), "Render button should be rendered in subwindow");
    }

    // Delete selected text, type 600, edit middle digit -> 650
    assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::Delete)));
    assert_eq!(app.dialogs.export_prompt.as_ref().map(|i| i.text.as_str()), Some(""));
    for ch in ["6", "0", "0"] {
        assert!(app.handle_export_prompt_key(&Key::Character(ch.into())));
    }
    assert_eq!(app.parsed_prompt_dpi(), 600);
    // Pressing Enter in the DPI box commits DPI without closing the window or triggering a render
    assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::Enter)));
    assert!(app.dialogs.export_prompt.is_some(), "Enter in DPI input must not start rendering");
    assert_eq!(app.dialogs.export_dpi, 600);

    // Move cursor left 2 chars (between '6' and '0'), Delete, type '5' -> "650"
    assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::ArrowLeft)));
    assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::ArrowLeft)));
    assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::Delete)));
    assert!(app.handle_export_prompt_key(&Key::Character("5".into())));
    assert_eq!(app.dialogs.export_prompt.as_ref().map(|i| i.text.as_str()), Some("650"));

    // Drag-select text in the subwindow DPI box and Delete -> empty
    let ex_lay = app.export_box();
    app.export_win.win.mouse = ((ex_lay.field_r.0 + 4) as f32, (ex_lay.field_r.1 + 8) as f32);
    assert!(app.export_mouse_down());
    app.export_win.win.mouse = ((ex_lay.field_r.0 + 60) as f32, (ex_lay.field_r.1 + 8) as f32);
    assert!(app.export_mouse_move());
    assert!(app.export_mouse_up());
    assert_eq!(app.dialogs.export_prompt.as_ref().map(|i| i.sel_range()), Some((0, 3)));
    assert!(app.handle_export_prompt_key(&Key::Named(NamedKey::Delete)));
    assert_eq!(app.dialogs.export_prompt.as_ref().map(|i| i.text.as_str()), Some(""));

    // Clicking Cancel or pressing Esc closes the Render Publication Image subwindow
    app.export_win.win.mouse = ((ex_lay.cancel_r.0 + 6) as f32, (ex_lay.cancel_r.1 + 6) as f32);
    assert!(app.export_mouse_down());
    assert!(app.dialogs.export_prompt.is_none());

    if let Ok(path) = std::env::var("CMDVIEW_TEST_PNG") {
        std::fs::write(path, &png).unwrap();
    }
}

#[test]
fn export_coordinates_roundtrip_xyz_mol_mol2_cif_pdb_gro() {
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
        ("gro", export::format_gro(&app.mol.atoms, app.mol.origin, None)),
        ("vasp", export::format_poscar(&app.mol.atoms, app.mol.origin, None)),
    ];

    for (ext, text) in outputs {
        let formats::Structure { atoms, bonds, cell } = formats::parse(ext, &text)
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
        if ext == "gro" {
            assert!(cell.is_none(), "non-periodic GRO export should preserve cell=None");
        }
        if ext == "vasp" {
            assert!(cell.is_some(), "VASP POSCAR export must provide a periodic cell");
        }
    }

    // Periodic GRO and VASP POSCAR export preserve triclinic unit cell on round-trip
    let tri_cell = [12.0, 14.0, 16.0, 85.0, 80.0, 75.0];
    let gro_cell_text = export::format_gro(&app.mol.atoms, app.mol.origin, Some(tri_cell));
    let parsed_cell = formats::parse("gro", &gro_cell_text)
        .expect("triclinic GRO export must re-parse")
        .cell
        .expect("triclinic GRO export must preserve unit cell");
    for k in 0..6 {
        assert!((parsed_cell[k] - tri_cell[k]).abs() < 1e-2, "gro cell[{k}] mismatch");
    }
    let vasp_cell_text = export::format_poscar(&app.mol.atoms, app.mol.origin, Some(tri_cell));
    let vasp_cell = formats::parse("vasp", &vasp_cell_text)
        .expect("triclinic POSCAR export must re-parse")
        .cell
        .expect("triclinic POSCAR export must preserve unit cell");
    for k in 0..6 {
        assert!((vasp_cell[k] - tri_cell[k]).abs() < 1e-2, "vasp cell[{k}] mismatch");
    }
}

#[test]
fn box_menu_uniform_size_hover_and_active_rendering() {
    use crate::app::menu::{FILE_MENU_ROW, MENU_COUNT, OpenSubmenu, PROPS_MENU_ROW, VIEW_MENU_ROW};

    // Khi chưa nạp cấu trúc: File -> Open bật, còn Save/Render/Export bị vô hiệu hóa
    let empty_app = App::new();
    let fitems_empty = empty_app.file_menu_items();
    assert_eq!(fitems_empty.len(), 5);
    assert!(fitems_empty[0].enabled, "File -> Open must always be enabled");
    assert!(!fitems_empty[1].enabled, "File -> Save should be disabled when no atoms loaded");
    assert!(!fitems_empty[2].enabled, "File -> Save As should be disabled when no atoms loaded");
    assert!(!fitems_empty[3].enabled, "File -> Render should be disabled when no atoms loaded");
    assert!(!fitems_empty[4].enabled, "File -> Export should be disabled when no atoms loaded");
    assert_eq!(fitems_empty[1].label, "Save");
    assert_eq!(fitems_empty[2].label, "Save As");
    assert_eq!(fitems_empty[3].label, "Render");
    assert_eq!(fitems_empty[4].label, "Export");
    assert_eq!(empty_app.view_menu_items()[9].label, "Settings");

    let c2h4 = std::fs::read_to_string("tests/C2H4.xyz").unwrap();
    let mut app = load_xyz(&c2h4);
    app.plot.want = true; // Trajectory row (2) active (#2563EB) while File row (0) inactive (#F3F4F6)

    // Tất cả các ô menu chính đều có cùng chiều rộng và chiều cao
    let first = app.menu_item_rect(0);
    for row in 1..MENU_COUNT {
        let r = app.menu_item_rect(row);
        assert_eq!(r.0, first.0, "row {row} x mismatch");
        assert_eq!(r.2, first.2, "row {row} width mismatch");
        assert_eq!(r.3, first.3, "row {row} height mismatch");
    }

    // Mục đang bật (Trajectory, row 2) dùng nền xanh dương đặc (#2563EB), mục tắt (File, row 0) dùng nền xám nhạt (#F3F4F6)
    let r0 = app.menu_item_rect(0);
    let r2 = app.menu_item_rect(2);
    let panel = app.menu_panel_rect();
    let w = 500;
    let px = render(&mut app, w, 460);
    assert_eq!(px[((r2.1 + 4) * w + r2.0 + 4) as usize], 0x2563eb);
    assert_eq!(px[((r0.1 + 4) * w + r0.0 + 4) as usize], 0xf3f4f6);

    // Di chuột qua mục chưa kích hoạt (#DBEAFE) và mục đang kích hoạt (#1D4ED8) đều đổi màu hover
    let t0 = std::time::Instant::now();
    app.input.mouse = ((r0.0 + 4) as f32, (r0.1 + 4) as f32);
    assert!(app.update_menu_hover_at(t0));
    assert_eq!(app.view.menu_hover, Some(0));
    // Trước 450 ms: tooltip chưa xuất hiện
    assert!(app.view.tooltip.render_state_at(t0 + std::time::Duration::from_millis(200)).is_none());
    // Sau 450 ms: bắt đầu fade-in (120 ms), sau 570 ms đạt opacity 1.0 và giữ nguyên vô hạn khi vẫn hover
    let t_show = t0 + std::time::Duration::from_millis(450);
    assert!(app.view.tooltip.tick_at(t_show));
    let (_, a_mid) = app.view.tooltip.render_state_at(t_show + std::time::Duration::from_millis(60)).unwrap();
    assert!(a_mid > 0.3 && a_mid < 0.7, "expected mid fade-in alpha, got {a_mid}");
    assert!(app.view.tooltip.tick_at(t_show + std::time::Duration::from_millis(120)));
    assert_eq!(app.view.tooltip.render_state_at(t_show + std::time::Duration::from_secs(10)), Some((0, 1.0)));

    let px_hover_inactive = render(&mut app, w, 460);
    assert_eq!(px_hover_inactive[((r0.1 + 4) * w + r0.0 + 4) as usize], 0xdbeafe);
    let (tip_r, _) = app.menu_tooltip_layout(0, w, 460);
    assert!(tip_r.2 >= 80 && tip_r.2 <= 260, "tooltip width out of [80, 260]: {}", tip_r.2);
    assert_eq!(px_hover_inactive[((tip_r.1 + 4) * w + tip_r.0 + 4) as usize], 0x1f2937);

    // Di chuyển chuột từ nút sang vùng tooltip không làm ẩn tooltip
    app.input.mouse = ((tip_r.0 + 6) as f32, (tip_r.1 + 6) as f32);
    app.update_menu_hover_at(t_show + std::time::Duration::from_millis(200));
    assert_eq!(app.view.menu_hover, Some(0));

    // Khi rời khỏi vùng menu + tooltip: chờ 150 ms hide delay rồi fade-out 100 ms
    let t_leave = t_show + std::time::Duration::from_millis(300);
    app.input.mouse = (480.0, 440.0);
    app.update_menu_hover_at(t_leave);
    assert_eq!(app.view.menu_hover, None);
    assert_eq!(app.view.tooltip.render_state_at(t_leave + std::time::Duration::from_millis(100)), Some((0, 1.0)));
    assert!(app.view.tooltip.tick_at(t_leave + std::time::Duration::from_millis(150)));
    let (_, a_out) = app.view.tooltip.render_state_at(t_leave + std::time::Duration::from_millis(200)).unwrap();
    assert!(a_out > 0.3 && a_out < 0.7, "expected mid fade-out alpha, got {a_out}");
    assert!(app.view.tooltip.tick_at(t_leave + std::time::Duration::from_millis(250)));
    assert!(app.view.tooltip.render_state_at(t_leave + std::time::Duration::from_millis(260)).is_none());

    // Thiếu chỗ bên phải: tooltip tự động chuyển xuống dưới và căn trái, luôn nằm trong cửa sổ
    let (narrow_r, _) = app.menu_tooltip_layout(0, 220, 460);
    assert!(narrow_r.1 >= r0.1 + r0.3, "expected fallback below button on narrow window: {narrow_r:?}");
    assert!(narrow_r.0 >= 4 && narrow_r.0 + narrow_r.2 <= 216, "tooltip must stay inside window: {narrow_r:?}");

    // Hỗ trợ bàn phím Tab + Enter & hover trên mục đang bật (#1D4ED8)
    assert!(app.step_menu_focus(1));
    assert_eq!(app.view.menu_focus, Some(0));
    assert!(app.view.tooltip.active_row() == Some(0));
    app.input.mouse = ((r2.0 + 4) as f32, (r2.1 + 4) as f32);
    app.update_menu_hover_at(t_leave + std::time::Duration::from_millis(300));
    let px_hover_active = render(&mut app, w, 460);
    assert_eq!(px_hover_active[((r2.1 + 4) * w + r2.0 + 4) as usize], 0x1d4ed8);

    // File submenu: 5 items Open / Save / Save As / Render / Export
    // With in-memory load_xyz (source_path = None), Save is disabled while Save As/Render/Export are enabled;
    // once source_path points to a writable coordinate file, all 5 items are enabled.
    let fitems_mem = app.file_menu_items();
    assert!(!fitems_mem[1].enabled, "Save must be disabled when source_path is None");
    assert!(fitems_mem[2].enabled, "Save As must be enabled whenever atoms are loaded");
    app.mol.source_path = Some(std::path::PathBuf::from("tests/C2H4.xyz"));

    let file_r = app.menu_item_rect(FILE_MENU_ROW);
    app.input.mouse = ((file_r.0 + 12) as f32, (file_r.1 + 12) as f32);
    assert!(app.click_menu());
    assert_eq!(app.view.open_submenu, Some(OpenSubmenu::File));
    let fsub = app.submenu_layout_at(OpenSubmenu::File, w, 460, 1.0);
    assert_eq!(fsub.items.len(), 5);
    assert!(fsub.panel_r.0 > panel.0 + panel.2);
    let fitems = app.file_menu_items();
    assert_eq!(fitems[0].shortcut, "Ctrl+O");
    assert_eq!(fitems[1].shortcut, "Ctrl+S");
    assert_eq!(fitems[2].shortcut, "Ctrl+Shift+S");
    assert_eq!(fitems[3].shortcut, "Ctrl+R");
    assert_eq!(fitems[4].shortcut, "Ctrl+E");
    for item in fitems {
        assert!(item.enabled);
        assert!(!item.label.contains(": "));
        assert!(!item.title.is_empty() && !item.shortcut.is_empty() && !item.desc.is_empty());
    }
    // Click File -> Render (index 3) opens Render Publication Image and closes submenu
    app.input.mouse = ((fsub.items[3].0 + 8) as f32, (fsub.items[3].1 + 8) as f32);
    assert!(app.click_menu());
    assert_eq!(app.view.open_submenu, None);
    assert!(app.dialogs.export_prompt.is_some());
    app.dialogs.export_prompt = None;

    // View submenu: mở bằng nhấp chuột, kiểm tra active/inactive, chuyển sang Properties và điều hướng bàn phím
    let view_r = app.menu_item_rect(VIEW_MENU_ROW);
    app.input.mouse = ((view_r.0 + 12) as f32, (view_r.1 + 12) as f32);
    assert!(app.click_menu());
    assert_eq!(app.view.open_submenu, Some(OpenSubmenu::View));
    let vsub = app.submenu_layout_at(OpenSubmenu::View, w, 460, 1.0);
    assert_eq!(vsub.items.len(), 10);
    assert!(vsub.panel_r.0 > panel.0 + panel.2);
    let px_view = render(&mut app, w, 460);
    // Show H (idx 0) bật (#2563EB), Element (idx 1) tắt (#F3F4F6)
    assert_eq!(px_view[((vsub.items[0].1 + 4) * w + vsub.items[0].0 + 4) as usize], 0x2563eb);
    assert_eq!(px_view[((vsub.items[1].1 + 4) * w + vsub.items[1].0 + 4) as usize], 0xf3f4f6);
    // Chuyển trực tiếp từ View submenu sang Properties submenu
    let prop_r = app.menu_item_rect(PROPS_MENU_ROW);
    app.input.mouse = ((prop_r.0 + 12) as f32, (prop_r.1 + 12) as f32);
    assert!(app.click_menu());
    assert_eq!(app.view.open_submenu, Some(OpenSubmenu::Properties));
    // Đóng submenu khi nhấn ArrowLeft và mở lại View bằng ArrowRight
    assert!(app.handle_main_key(&Key::Named(NamedKey::ArrowLeft)));
    assert_eq!(app.view.open_submenu, None);
    assert_eq!(app.view.menu_focus, Some(PROPS_MENU_ROW));
    app.view.menu_focus = Some(VIEW_MENU_ROW);
    assert!(app.handle_main_key(&Key::Named(NamedKey::ArrowRight)));
    assert_eq!(app.view.open_submenu, Some(OpenSubmenu::View));
    assert_eq!(app.view.sub_focus, Some(0));
    assert!(app.handle_main_key(&Key::Named(NamedKey::ArrowDown)));
    assert_eq!(app.view.sub_focus, Some(1));
    assert!(app.handle_main_key(&Key::Named(NamedKey::Enter)));
    assert_eq!(app.view.open_submenu, None);
    assert!(app.view.symbols, "Enter on View -> Element should toggle symbols");

    // Nhãn menu chính và menu con không chứa tiền tố phím tắt, còn tooltip có đủ tiêu đề, phím tắt và mô tả
    for item in app.menu_items() {
        assert!(!item.label.contains(": "), "hotkey prefix should be hidden in {}", item.label);
        assert!(!item.title.is_empty() && !item.shortcut.is_empty() && !item.desc.is_empty());
    }
    for item in app.view_menu_items() {
        assert!(!item.label.contains(": "), "hotkey prefix should be hidden in {}", item.label);
        assert!(!item.title.is_empty() && !item.shortcut.is_empty() && !item.desc.is_empty());
    }

    // Rời khỏi menu xóa trạng thái hover
    app.input.mouse = (480.0, 440.0);
    app.update_menu_hover_at(t_leave + std::time::Duration::from_millis(400));
    assert_eq!(app.view.menu_hover, None);
}

#[test]
fn subwindow_toolbar_buttons_share_menu_palette_hover_and_tooltips() {
    use crate::io::trajectory::Trajectory;
    use crate::render::{Buffers, Canvas};
    use std::time::{Duration, Instant};

    // Dùng tệp đa khung hình XYZ để kiểm tra cửa sổ Trajectory và IR/Vibrations
    let multi = "2\nstep 1\nC 0.0 0.0 0.0\nO 1.2 0.0 0.0\n2\nstep 2\nC 0.0 0.0 0.0\nO 1.3 0.0 0.0\n";
    let tmp = std::env::temp_dir().join("cmdview_subwin_btn_test.xyz");
    std::fs::write(&tmp, multi).unwrap();
    let mut app = load_xyz("2\n\nC 0.0 0.0 0.0\nO 1.2 0.0 0.0\n");
    app.traj.trajectory = Trajectory::from_file(&tmp);
    let _ = std::fs::remove_file(&tmp);

    // 1. Cửa sổ Trajectory: kiểm tra màu nút chuẩn, hover #DBEAFE và tooltip sau 450 ms
    let (w, h) = (680, 420);
    app.plot.win.size = (w, h);
    let lay = app.plot_layout(w, h, 1.0);
    let t0 = Instant::now();
    app.plot.win.mouse = ((lay.csv_r.0 + 6) as f32, (lay.csv_r.1 + 6) as f32);
    assert!(app.update_plot_toolbar_hover_at(t0));
    assert_eq!(app.plot.win.btn_hover, Some(6));
    assert!(app.plot.win.tooltip.render_state_at(t0 + Duration::from_millis(300)).is_none());
    let t_show = t0 + Duration::from_millis(450);
    assert!(app.plot.win.tooltip.tick_at(t_show));
    assert!(app.plot.win.tooltip.tick_at(t_show + Duration::from_millis(120)));
    assert_eq!(app.plot.win.tooltip.render_state_at(t_show + Duration::from_secs(5)), Some((6, 1.0)));

    let mut px = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();
    buf.reset(px.len());
    let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
    app.paint_plot(&mut canvas, 1.0);
    // Nút Play (không active, không hover) có nền #F3F4F6, nút CSV (đang hover) có nền #DBEAFE
    assert_eq!(px[((lay.play_r.1 + 4) * w + lay.play_r.0 + 4) as usize], 0xf3f4f6);
    assert_eq!(px[((lay.csv_r.1 + 4) * w + lay.csv_r.0 + 4) as usize], 0xdbeafe);
    // Tooltip nền than đậm #1F2937 hiện ngay phía dưới nút CSV và nằm gọn trong cửa sổ
    let btns = app.plot_toolbar_buttons(&lay);
    assert_eq!(btns.len(), 8);
    assert_eq!(btns[7].label, "Coords");
    let (tip_r, _) = crate::ui::widgets::layout_toolbar_tooltip(lay.csv_r, &btns[6].tooltip, w, h, 1.0);
    assert!(tip_r.0 >= 4 && tip_r.0 + tip_r.2 <= w - 4);
    assert_eq!(px[((tip_r.1 + 4) * w + tip_r.0 + 4) as usize], 0x1f2937);

    // Di chuột lên nút Coords (index 7) kích hoạt hover #DBEAFE và Tab focus duyệt đủ 8 nút
    app.plot.win.mouse = ((lay.coords_r.0 + 6) as f32, (lay.coords_r.1 + 6) as f32);
    assert!(app.update_plot_toolbar_hover_at(t0));
    assert_eq!(app.plot.win.btn_hover, Some(7));
    app.plot.win.btn_focus = Some(6);
    assert!(app.plot.win.step_toolbar_focus(8, 1));
    assert_eq!(app.plot.win.btn_focus, Some(7));

    // 2. Cửa sổ Spectra: kiểm tra màu nút Active (#2563EB cho IR & Grid), Disabled (#F8FAFC cho Raman khi thiếu dữ liệu), Hover (#DBEAFE cho PNG) và tooltip trên nút disabled
    let (iw, ih) = (700, 420);
    app.spectra.win.size = (iw, ih);
    app.spectra.show_grid = true;
    app.vib.vibrations = Some(crate::io::vibrations::Vibrations {
        program: crate::io::trajectory::Program::Gaussian,
        base_atoms: app.mol.atoms.clone(),
        modes: vec![crate::io::vibrations::VibMode {
            index: 1,
            freq_cm1: 1700.0,
            symmetry: "A1".into(),
            ir_intensity: Some(80.0),
            raman_activity: None,
            disp: vec![[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]],
        }],
    });
    let sp_lay = app.spectra_layout(iw, ih, 1.0);
    app.spectra.win.mouse = ((sp_lay.png_r.0 + 6) as f32, (sp_lay.png_r.1 + 6) as f32);
    assert!(app.update_spectra_toolbar_hover_at(t0));
    assert_eq!(app.spectra.win.btn_hover, Some(5));
    let mut ipx = vec![0xffffffu32; (iw * ih) as usize];
    let mut ibuf = Buffers::default();
    ibuf.reset(ipx.len());
    let mut icanvas = Canvas { px: &mut ipx, buf: &mut ibuf, w: iw, h: ih };
    app.paint_spectra(&mut icanvas, 1.0);
    assert_eq!(ipx[((sp_lay.ir_r.1 + 4) * iw + sp_lay.ir_r.0 + 4) as usize], 0x2563eb);
    assert_eq!(ipx[((sp_lay.raman_r.1 + 4) * iw + sp_lay.raman_r.0 + 4) as usize], 0xf8fafc);
    assert_eq!(ipx[((sp_lay.grid_r.1 + 4) * iw + sp_lay.grid_r.0 + 4) as usize], 0x2563eb);
    assert_eq!(ipx[((sp_lay.png_r.1 + 4) * iw + sp_lay.png_r.0 + 4) as usize], 0xdbeafe);

    // Di chuột lên nút Raman bị vô hiệu hóa vẫn giữ nền disabled (#F8FAFC) nhưng vẫn kích hoạt tooltip giải thích
    app.spectra.win.mouse = ((sp_lay.raman_r.0 + 6) as f32, (sp_lay.raman_r.1 + 6) as f32);
    assert!(app.update_spectra_toolbar_hover_at(t0));
    assert_eq!(app.spectra.win.btn_hover, Some(1));
    assert!(app.spectra.win.tooltip.tick_at(t0 + Duration::from_millis(450)));
    assert!(app.spectra.win.tooltip.tick_at(t0 + Duration::from_millis(570)));
    assert_eq!(app.spectra.win.tooltip.render_state_at(t0 + Duration::from_secs(2)), Some((1, 1.0)));
    let mask = app.spectra_enabled_mask();
    app.spectra.win.btn_focus = Some(0); // IR
    assert!(app.spectra.win.step_toolbar_focus_enabled(&mask, 1));
    assert_eq!(app.spectra.win.btn_focus, Some(2)); // Bỏ qua Raman (disabled) sang Grid

    // 3. Cửa sổ Vibrations: kiểm tra Tab focus & tooltip tức thì + màu active cho Vec
    let (vw, vh) = (540, 520);
    app.vib_win.win.size = (vw, vh);
    app.vib.vectors = true;
    assert!(app.vib_win.win.step_toolbar_focus(7, 1));
    assert_eq!(app.vib_win.win.btn_focus, Some(0));
    assert_eq!(app.vib_win.win.tooltip.active_row(), Some(0));
    let vlay = app.vib_layout(vw, vh, 1.0);
    let mut vpx = vec![0xffffffu32; (vw * vh) as usize];
    let mut vbuf = Buffers::default();
    vbuf.reset(vpx.len());
    let mut vcanvas = Canvas { px: &mut vpx, buf: &mut vbuf, w: vw, h: vh };
    app.paint_vib(&mut vcanvas, 1.0);
    assert_eq!(vpx[((vlay.vec_r.1 + 4) * vw + vlay.vec_r.0 + 4) as usize], 0x2563eb);
    assert_eq!(vpx[((vlay.play_r.1 + 4) * vw + vlay.play_r.0 + 4) as usize], 0xdbeafe);
}

#[test]
fn reset_centers_quantum_dot_in_main_window() {
    let mut app = App::new();
    app.open(std::path::Path::new("tests/QD.mol2"));
    assert_eq!(app.mol.atoms.len(), 1960);

    // Di chuyển, thu phóng và xoay lệch khỏi tâm rồi bấm Reset
    app.view.pan = (180.0, -140.0);
    app.view.zoom = 2.5;
    app.rotate(0.6, 0.9);
    let orig_first = [
        app.mol.atoms[0].p[0] + app.mol.origin[0],
        app.mol.atoms[0].p[1] + app.mol.origin[1],
        app.mol.atoms[0].p[2] + app.mol.origin[2],
    ];

    app.reset();
    let (w, h) = (900, 700);
    let _ = render(&mut app, w, h);

    // Hộp bao hình chiếu của hệ chấm lượng tử phải nằm đúng chính giữa cửa sổ (w/2, h/2)
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    for &(vx, vy, _, _) in &app.view.projected {
        min_x = min_x.min(vx);
        max_x = max_x.max(vx);
        min_y = min_y.min(vy);
        max_y = max_y.max(vy);
    }
    let cx = (min_x + max_x) * 0.5;
    let cy = (min_y + max_y) * 0.5;
    assert!((cx - w as f32 * 0.5).abs() < 1.0, "expected centered x ~ {}, got {cx}", w as f32 * 0.5);
    assert!((cy - h as f32 * 0.5).abs() < 1.0, "expected centered y ~ {}, got {cy}", h as f32 * 0.5);

    // Tọa độ gốc thực (atoms[i].p + origin) vẫn được bảo toàn
    for k in 0..3 {
        let now = app.mol.atoms[0].p[k] + app.mol.origin[k];
        assert!((now - orig_first[k]).abs() < 1e-4);
    }
}

#[test]
fn reset_centers_atoms_even_when_unit_cell_is_present() {
    let mut app = load_xyz("2\n\nC 1.0 1.0 1.0\nO 2.2 1.0 1.0\n");
    // Ô mạng 20 x 10 x 10 Å với các nguyên tử chỉ nằm ở một góc gần (1, 1, 1)
    let cell = [20.0f64, 10.0, 10.0, 90.0, 90.0, 90.0];
    app.mol.cell = Some(cell);
    app.view.pan = (120.0, -80.0);
    app.rotate(0.5, 0.7);

    app.reset();
    // Tâm khung nhìn phải đặt đúng tại trung điểm hệ nguyên tử (1.6, 1.0, 1.0), không lệch theo ô mạng
    assert!((app.mol.origin[0] - 1.6).abs() < 1e-4);
    assert!((app.mol.origin[1] - 1.0).abs() < 1e-4);
    assert!((app.mol.origin[2] - 1.0).abs() < 1e-4);
    assert_eq!(app.mol.cell, Some(cell));

    let (w, h) = (900, 700);
    let _ = render(&mut app, w, h);
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    for &(sx, sy, _, _) in &app.view.projected {
        min_x = min_x.min(sx);
        max_x = max_x.max(sx);
        min_y = min_y.min(sy);
        max_y = max_y.max(sy);
    }
    assert!(((min_x + max_x) * 0.5 - w as f32 * 0.5).abs() < 1.0);
    assert!(((min_y + max_y) * 0.5 - h as f32 * 0.5).abs() < 1.0);
}

#[test]
fn reset_frames_large_protein_mmcif_objects_centered_in_viewport() {
    for path in ["tests/proteins/7b3y.cif", "tests/proteins/9d8j.cif"] {
        let p = std::path::Path::new(path);
        if !p.exists() {
            continue;
        }
        let mut app = App::new();
        app.open(p);
        assert!(app.mol.atoms.len() > 1000, "{path} should load protein atoms");
        assert!(app.mol.cell.is_none(), "{path} placeholder 1x1x1 cell should be discarded");

        let (w, h) = (900, 700);
        app.view.last_size = (w, h);
        app.ensure_projected();

        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
        for &(sx, sy, _, _) in &app.view.projected {
            min_x = min_x.min(sx);
            max_x = max_x.max(sx);
            min_y = min_y.min(sy);
            max_y = max_y.max(sy);
        }
        let cx = (min_x + max_x) * 0.5;
        let cy = (min_y + max_y) * 0.5;
        assert!(
            (cx - w as f32 * 0.5).abs() < 1.0 && (cy - h as f32 * 0.5).abs() < 1.0,
            "{path}: protein should be centered at ({}, {}), got ({cx}, {cy})",
            w as f32 * 0.5,
            h as f32 * 0.5
        );
        assert!(
            min_x >= 0.0 && max_x <= w as f32 && min_y >= 0.0 && max_y <= h as f32,
            "{path}: protein shifted out of viewport: x=[{min_x}, {max_x}], y=[{min_y}, {max_y}]"
        );
    }
}

#[test]
fn smooth_truetype_font_renders_cleanly_at_150_percent_dpi() {
    use crate::render::{Buffers, Canvas};
    assert!(crate::render::font::has_ttf(), "system TrueType font should be discovered");

    let c2h4 = std::fs::read_to_string("tests/C2H4.xyz").unwrap();
    let mut app = load_xyz(&c2h4);
    app.view.axes = true;
    app.view.symbols = true;
    app.view.menu_hover = Some(1);
    app.view.tooltip.phase = Some(crate::ui::tooltip::TooltipPhase::Visible { row: 1 });

    // Mô phỏng màn hình Windows 150% DPI (scale = 1.5, cửa sổ 900x700 logic -> 1350x1050 vật lý)
    let (w, h) = (1350, 1050);
    let mut px = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();
    buf.reset(px.len());
    {
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
        app.paint_scene(&mut canvas, 1.5, 1.0, false, None);
    }
    // Kiểm tra có điểm ảnh khử răng cưa trung gian (không phải chỉ đen/trắng nhị phân như font8x8)
    let has_aa = px.iter().any(|&c| {
        let (r, g, b) = ((c >> 16) & 255, (c >> 8) & 255, c & 255);
        r > 40 && r < 220 && r == g && g == b
    });
    assert!(has_aa, "expected smooth anti-aliased grayscale glyph pixels");
}

#[test]
fn export_visualization_writes_valid_svg_eps_glb_and_live_png() {
    let c2h4 = std::fs::read_to_string("tests/C2H4.xyz").unwrap();
    let mut app = load_xyz(&c2h4);
    app.view.last_size = (640, 480);
    app.view.symbols = true;
    app.view.axes = true;
    app.render_settings.metal_elements_auto = true;
    app.render_settings.atom_material = crate::render::material::MaterialPreset::Metal;

    let tmp = std::env::temp_dir().join(format!("cmdview_vis_export_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);

    let (_, _, exp_w, exp_h) = app.live_crop_rect(640, 480, 1.0);
    assert!(exp_w < 640 && exp_h < 480, "live crop should trim blank margins: {exp_w}x{exp_h}");

    // 1. SVG vector export (tightly cropped, keeping axes in their exact main-window position)
    let svg_path = tmp.join("c2h4.svg");
    let msg_svg = app.export_visualization_to_path(&svg_path).expect("SVG export failed");
    assert!(msg_svg.contains("SVG"));
    let svg = std::fs::read_to_string(&svg_path).unwrap();
    assert!(svg.starts_with("<?xml") && svg.contains(&format!("viewBox=\"0 0 {exp_w} {exp_h}\"")) && svg.contains("</svg>"));
    assert!(
        svg.contains("<radialGradient")
            && svg.contains("<circle")
            && svg.contains("<path d=\"M ")
            && svg.contains("<linearGradient")
    );
    assert!(svg.contains(">C</text>"));

    // 2. EPS vector export (tightly cropped, keeping axes in their exact main-window position)
    let eps_path = tmp.join("c2h4.eps");
    let msg_eps = app.export_visualization_to_path(&eps_path).expect("EPS export failed");
    assert!(msg_eps.contains("EPS"));
    let eps = std::fs::read_to_string(&eps_path).unwrap();
    assert!(eps.starts_with("%!PS-Adobe-3.0 EPSF-3.0"));
    assert!(eps.contains(&format!("%%BoundingBox: 0 0 {exp_w} {exp_h}")));
    assert!(
        eps.contains("islevel3")
            && eps.contains(" atom\n")
            && eps.contains(" cyl\n")
            && eps.contains("showpage")
            && eps.contains("%%EOF")
    );

    // 3. Binary glTF 2.0 (.glb) 3D export (with per-vertex colored surface too)
    let mut scene = app.build_export_scene();
    scene.surfaces.push(crate::io::export::ExportSurface {
        group_id: 0,
        pos: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        nrm: vec![[0.0, 0.0, 1.0]; 3],
        tri: vec![[0, 1, 2]],
        colors: vec![0xff0000, 0x00ff00, 0x0000ff],
        opacity: 0.65,
        wireframe: false,
        mesh_overlay: false,
        dots: false,
        flat_shading: false,
        all_layers: false,
        ambient: 0.28,
        diffuse: 0.72,
        specular: 0.45,
        shininess: 36.0,
        rim_strength: 0.0,
        cel_bands: 0,
        outline: false,
        outline_width: 1.5,
        outline_color: 0x1e293b,
    });
    let glb = crate::io::export::encode_glb(&scene);
    assert!(glb.len() > 100);
    assert_eq!(&glb[0..4], b"glTF");
    assert_eq!(u32::from_le_bytes(glb[4..8].try_into().unwrap()), 2);
    assert_eq!(u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize, glb.len());
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    assert_eq!(&glb[16..20], b"JSON");
    let json = std::str::from_utf8(&glb[20..20 + json_len]).unwrap();
    assert!(json.contains("\"version\":\"2.0\""));
    assert!(json.contains("\"POSITION\"") && json.contains("\"NORMAL\"") && json.contains("\"COLOR_0\""));
    assert!(json.contains("\"pbrMetallicRoughness\"") && json.contains("\"alphaMode\":\"BLEND\""));
    let bin_hdr = 20 + json_len;
    assert_eq!(&glb[bin_hdr + 4..bin_hdr + 8], b"BIN\0");

    let glb_path = tmp.join("c2h4.glb");
    let msg_glb = app.export_visualization_to_path(&glb_path).expect("GLB export failed");
    assert!(msg_glb.contains(".glb"));
    let glb_disk = std::fs::read(&glb_path).unwrap();
    assert_eq!(&glb_disk[0..4], b"glTF");

    // 4. Live screen PNG export:
    //    - With axes ON: includes both molecule & axes in their exact main-window positions, trimming outer blank margins
    let png_axes_path = tmp.join("c2h4_axes.png");
    let msg_png_axes = app.export_visualization_to_path(&png_axes_path).expect("Live PNG (axes on) failed");
    assert!(msg_png_axes.contains("Exported live PNG"));
    let png_axes = std::fs::read(&png_axes_path).unwrap();
    assert_eq!(&png_axes[0..8], b"\x89PNG\r\n\x1a\n");
    let w_axes = u32::from_be_bytes(png_axes[16..20].try_into().unwrap());
    let h_axes = u32::from_be_bytes(png_axes[20..24].try_into().unwrap());
    assert!(w_axes < 640 && h_axes < 480, "PNG with axes should still crop outer blank margins: {w_axes}x{h_axes}");

    //    - With axes OFF: crops tightly around the molecule alone (strictly smaller than when axes are included)
    app.view.axes = false;
    let png_no_axes_path = tmp.join("c2h4_no_axes.png");
    app.export_visualization_to_path(&png_no_axes_path).expect("Live PNG (axes off) failed");
    let png_no_axes = std::fs::read(&png_no_axes_path).unwrap();
    let w_no_axes = u32::from_be_bytes(png_no_axes[16..20].try_into().unwrap());
    let h_no_axes = u32::from_be_bytes(png_no_axes[20..24].try_into().unwrap());
    assert!(
        w_no_axes < w_axes && h_no_axes < h_axes,
        "PNG without axes ({w_no_axes}x{h_no_axes}) should crop tighter than PNG with axes ({w_axes}x{h_axes})"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn build_export_scene_populates_radii_lighting_and_respects_outlines_flag() {
    let mut app = App::new();
    app.open(std::path::Path::new("tests/C2H4.xyz"));
    app.view.last_size = (640, 480);
    app.render_settings.outlines = false;
    app.render_settings.depth_cue = true;
    app.render_settings.depth_cue_strength = 0.6;
    let scene = app.build_export_scene();
    assert!(!scene.atoms.is_empty() && !scene.bonds.is_empty());
    assert!(
        scene.atoms.iter().all(|a| !a.outlined),
        "atoms must not be outlined when outlines=false"
    );
    assert!(scene.bonds.iter().all(|b| b.radius_a > 0.0 && b.radius_b > 0.0));
    assert!(scene.depth_cue && (scene.depth_cue_strength - 0.6).abs() < 1e-4);
    let kl_len =
        (scene.key_light[0].powi(2) + scene.key_light[1].powi(2) + scene.key_light[2].powi(2))
            .sqrt();
    assert!((kl_len - 1.0).abs() < 1e-3);

    app.render_settings.outlines = true;
    let scene_out = app.build_export_scene();
    assert!(scene_out.atoms.iter().all(|a| a.outlined));
}

#[test]
fn export_orbital_surface_emits_gouraud_svg_and_eps() {
    let mut app = App::new();
    app.open(std::path::Path::new("tests/C2H4.xyz"));
    app.view.last_size = (640, 480);
    app.render_settings.outlines = false;
    let mut scene = app.build_export_scene();
    scene.surfaces.push(crate::io::export::ExportSurface {
        group_id: 0,
        pos: vec![[0.0, 0.0, 0.2], [1.2, 0.0, 0.2], [0.0, 1.2, 0.4]],
        nrm: vec![[0.0, 0.0, 1.0], [0.65, 0.0, 0.76], [-0.5, 0.6, 0.62]],
        tri: vec![[0, 1, 2]],
        colors: vec![0x2563eb],
        opacity: 0.85,
        wireframe: false,
        mesh_overlay: false,
        dots: false,
        flat_shading: false,
        all_layers: false,
        ambient: 0.28,
        diffuse: 0.72,
        specular: 0.45,
        shininess: 36.0,
        rim_strength: 0.15,
        cel_bands: 0,
        outline: false,
        outline_width: 1.5,
        outline_color: 0x1e293b,
    });
    let tmp = std::env::temp_dir().join(format!("cmdview_orb_vec_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let svg_path = tmp.join("orb.svg");
    let eps_path = tmp.join("orb.eps");
    crate::io::export::save_svg(&svg_path, &scene).expect("save_svg");
    crate::io::export::save_eps(&eps_path, &scene).expect("save_eps");
    let svg = std::fs::read_to_string(&svg_path).unwrap();
    let eps = std::fs::read_to_string(&eps_path).unwrap();
    assert!(svg.contains("<g opacity=\"0.850\">") && svg.contains("<linearGradient id=\"t"));
    assert!(!svg.contains("stroke-width=\"0.35\""));
    assert!(eps.contains("/ShadingType 4") && eps.contains("] gmesh\n"));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn spectrum_export_icon_buttons_and_all_formats_png_svg_eps_glb() {
    use crate::io::trajectory::Program;
    use crate::io::uvvis::{ExcitedState, SpinKind, UvVisData, UvVisSpectrum};
    use crate::io::vibrations::{VibMode, Vibrations};
    use crate::render::{Buffers, Canvas};

    let mut app = load_xyz("2\n\nH 0 0 0\nH 0.74 0 0\n");
    app.vib.vibrations = Some(Vibrations {
        program: Program::Gaussian,
        base_atoms: app.mol.atoms.clone(),
        modes: vec![
            VibMode {
                index: 1,
                freq_cm1: 1650.0,
                symmetry: "A1".into(),
                ir_intensity: Some(85.0),
                raman_activity: Some(42.0),
                disp: vec![[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]],
            },
            VibMode {
                index: 2,
                freq_cm1: 3100.0,
                symmetry: "B1".into(),
                ir_intensity: Some(120.0),
                raman_activity: Some(90.0),
                disp: vec![[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]],
            },
        ],
    });
    app.uvvis.spectrum = Some(UvVisSpectrum {
        program: Program::Orca,
        data: UvVisData::Discrete {
            states: vec![
                ExcitedState {
                    index: 1,
                    energy_ev: 3.1,
                    wavelength_nm: 400.0,
                    f_osc: 0.45,
                    multiplicity: SpinKind::Singlet,
                    symmetry: "A".into(),
                    s2: None,
                    rotatory: Some(18.5),
                    transitions: Vec::new(),
                },
                ExcitedState {
                    index: 2,
                    energy_ev: 4.5,
                    wavelength_nm: 275.5,
                    f_osc: 0.80,
                    multiplicity: SpinKind::Singlet,
                    symmetry: "B".into(),
                    s2: None,
                    rotatory: Some(-12.0),
                    transitions: Vec::new(),
                },
            ],
            has_rotatory: true,
        },
    });

    // 1. IR/Raman and UV-Vis export buttons are icon-only buttons with multi-format tooltips
    let sp_lay = app.spectra_layout(700, 420, 1.0);
    let sp_btns = app.spectra_toolbar_buttons(&sp_lay);
    assert_eq!(sp_btns[5].label, "");
    assert!(sp_btns[5].tooltip.desc.contains("SVG") && sp_btns[5].tooltip.desc.contains("EPS"));
    let uv_lay = app.uvvis_layout(780, 560, 1.0);
    let uv_btns = app.uvvis_toolbar_buttons(&uv_lay);
    assert_eq!(uv_btns[9].label, "");
    assert!(uv_btns[9].tooltip.desc.contains("SVG") && uv_btns[9].tooltip.desc.contains("EPS"));

    // Verify icon strokes are actually painted inside the button center for both windows
    {
        let (w, h) = (700i32, 420i32);
        let mut px = vec![0xffffffu32; (w * h) as usize];
        let mut buf = Buffers::default();
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
        app.paint_spectra(&mut canvas, 1.0);
        let cx = (sp_lay.png_r.0 + sp_lay.png_r.2 / 2) as usize;
        let cy = (sp_lay.png_r.1 + sp_lay.png_r.3 / 2) as usize;
        assert_ne!(px[cy * w as usize + cx], 0xf3f4f6, "export icon should be painted in Spectra button");
    }
    {
        let (w, h) = (780i32, 560i32);
        let mut px = vec![0xffffffu32; (w * h) as usize];
        let mut buf = Buffers::default();
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
        app.paint_uvvis(&mut canvas, 1.0);
        let cx = (uv_lay.png_r.0 + uv_lay.png_r.2 / 2) as usize;
        let cy = (uv_lay.png_r.1 + uv_lay.png_r.3 / 2) as usize;
        assert_ne!(px[cy * w as usize + cx], 0xf3f4f6, "export icon should be painted in UV-Vis button");
    }

    // 2. Export IR spectrum and UV-Vis spectrum to all 4 formats: PNG, SVG, EPS, GLB
    let tmp = std::env::temp_dir().join("cmdview_spectrum_export_test");
    let _ = std::fs::create_dir_all(&tmp);

    for (prefix, is_uv) in [("ir", false), ("uvvis", true)] {
        let p_png = tmp.join(format!("{prefix}.png"));
        let p_svg = tmp.join(format!("{prefix}.svg"));
        let p_eps = tmp.join(format!("{prefix}.eps"));
        let p_glb = tmp.join(format!("{prefix}.glb"));

        if is_uv {
            app.export_uvvis_to_path(&p_png).expect("UV-Vis PNG export");
            app.export_uvvis_to_path(&p_svg).expect("UV-Vis SVG export");
            app.export_uvvis_to_path(&p_eps).expect("UV-Vis EPS export");
            app.export_uvvis_to_path(&p_glb).expect("UV-Vis GLB export");
        } else {
            app.export_spectrum_to_path(&p_png).expect("IR PNG export");
            app.export_spectrum_to_path(&p_svg).expect("IR SVG export");
            app.export_spectrum_to_path(&p_eps).expect("IR EPS export");
            app.export_spectrum_to_path(&p_glb).expect("IR GLB export");
        }

        let png = std::fs::read(&p_png).unwrap();
        assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");

        let svg = std::fs::read_to_string(&p_svg).unwrap();
        assert!(svg.contains("<svg ") && svg.contains("<polyline ") && svg.contains("</svg>"));

        let eps = std::fs::read_to_string(&p_eps).unwrap();
        assert!(eps.starts_with("%!PS-Adobe-3.0 EPSF-3.0") && eps.contains("%%BoundingBox:") && eps.contains("%%EOF"));

        let glb = std::fs::read(&p_glb).unwrap();
        assert_eq!(&glb[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes(glb[4..8].try_into().unwrap()), 2);
    }

    let _ = std::fs::remove_dir_all(&tmp);
}


#[test]
fn build_export_scene_preserves_surface_group_outlines_and_lighting_rig_parity() {
    use crate::render::material::LightPreset;
    use crate::surface::{Appearance, Surface, SurfaceMesh, SurfacePreset};

    let mut app = App::new();
    app.open(std::path::Path::new("tests/C2H4.xyz"));
    app.view.last_size = (640, 480);

    let mut appearance = Appearance::from_preset(SurfacePreset::SoftOutline);
    appearance.mesh_overlay = true;
    app.fields.surfaces.push(Surface {
        id: 1,
        field_idx: 0,
        iso: 0.05,
        meshes: vec![
            SurfaceMesh {
                pos: vec![[0.0, 0.0, 0.3], [0.8, 0.0, 0.3], [0.0, 0.8, 0.4]],
                nrm: vec![[0.0, 0.0, 1.0]; 3],
                val: Vec::new(),
                tri: vec![[0, 1, 2]],
                sign: 1,
            },
            SurfaceMesh {
                pos: vec![[0.0, 0.0, -0.3], [-0.8, 0.0, -0.3], [0.0, -0.8, -0.4]],
                nrm: vec![[0.0, 0.0, -1.0]; 3],
                val: Vec::new(),
                tri: vec![[0, 1, 2]],
                sign: -1,
            },
        ],
        mapped_field: None,
        mapped_computed_esp: false,
        appearance,
        visible: true,
    });

    assert!(!app.render_settings.surface_uses_pbr_lighting());
    let scene_headlight = app.build_export_scene();
    assert!(
        scene_headlight.surface_rig.is_none(),
        "default Headlight must leave surface_rig as None"
    );
    assert_eq!(scene_headlight.surfaces.len(), 2);
    assert_eq!(
        scene_headlight.surfaces[0].group_id,
        scene_headlight.surfaces[1].group_id,
        "positive and negative lobes of one Surface must share group_id"
    );
    for lobe in &scene_headlight.surfaces {
        assert!(lobe.outline);
        assert!((lobe.outline_width - 1.5).abs() < 1e-5);
        assert_eq!(lobe.outline_color, 0x27272a);
        assert!(lobe.mesh_overlay);
    }

    app.render_settings.light_preset = LightPreset::StudioThreePoint;
    app.render_settings.exposure = 1.25;
    assert!(app.render_settings.surface_uses_pbr_lighting());
    let scene_pbr = app.build_export_scene();
    let rig = scene_pbr
        .surface_rig
        .expect("StudioThreePoint must populate surface_rig");
    assert_eq!(rig.lights.len(), 4);
    assert!(rig.lights.iter().all(|l| l.intensity > 0.0));
    for l in &rig.lights {
        let n = (l.dir[0] * l.dir[0] + l.dir[1] * l.dir[1] + l.dir[2] * l.dir[2]).sqrt();
        assert!((n - 1.0).abs() < 1e-3, "resolved light dir must be unit length");
    }
    assert!((rig.exposure - 1.25).abs() < 1e-5);
}


#[test]
fn export_all_eight_surface_presets_to_svg_and_eps_preserves_translucency_outlines_and_seams() {
    use crate::surface::{Appearance, Surface, SurfaceMesh, SurfacePreset};

    let mut app = App::new();
    app.open(std::path::Path::new("tests/C2H4.xyz"));
    app.view.last_size = (640, 480);

    let tmp = std::env::temp_dir().join(format!("cmdview_all8_surf_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);

    let mut glass_eps = String::new();
    let mut classic_eps = String::new();

    for preset in SurfacePreset::ALL {
        app.fields.surfaces.clear();
        app.fields.surfaces.push(Surface {
            id: 1,
            field_idx: 0,
            iso: 0.05,
            meshes: vec![
                SurfaceMesh {
                    pos: vec![
                        [-0.9, -0.7, 0.7],
                        [0.9, -0.7, 0.7],
                        [0.9, 0.7, 0.7],
                        [-0.9, 0.7, 0.7],
                    ],
                    nrm: vec![
                        [-0.4, -0.4, 0.82],
                        [0.4, -0.4, 0.82],
                        [0.4, 0.4, 0.82],
                        [-0.4, 0.4, 0.82],
                    ],
                    val: Vec::new(),
                    tri: vec![[0, 1, 2], [0, 2, 3]],
                    sign: 1,
                },
                SurfaceMesh {
                    pos: vec![
                        [1.2, -0.6, -0.4],
                        [2.2, -0.6, -0.4],
                        [2.2, 0.6, -0.4],
                        [1.2, 0.6, -0.4],
                    ],
                    nrm: vec![[0.0, 0.0, 1.0]; 4],
                    val: Vec::new(),
                    tri: vec![[0, 1, 2], [0, 2, 3]],
                    sign: -1,
                },
            ],
            mapped_field: None,
            mapped_computed_esp: false,
            appearance: Appearance::from_preset(preset),
            visible: true,
        });

        let scene = app.build_export_scene();
        let tag = preset.label().replace(' ', "_").to_lowercase();
        let svg_p = tmp.join(format!("{tag}.svg"));
        let eps_p = tmp.join(format!("{tag}.eps"));
        crate::io::export::save_svg(&svg_p, &scene).expect("SVG export");
        crate::io::export::save_eps(&eps_p, &scene).expect("EPS export");

        let svg = std::fs::read_to_string(&svg_p).unwrap();
        let eps = std::fs::read_to_string(&eps_p).unwrap();
        assert!(!svg.contains("NaN") && !svg.contains("inf"));
        assert!(!eps.contains("NaN") && !eps.contains("inf"));

        if matches!(
            preset,
            SurfacePreset::SoftOutline | SurfacePreset::Toon | SurfacePreset::Publication
        ) {
            assert!(
                svg.contains("fill=\"none\" stroke=\"#") && eps.contains("setlinewidth newpath"),
                "{preset:?} must emit vector silhouette outlines in SVG and EPS"
            );
        }
        if preset == SurfacePreset::Glass {
            assert_eq!(svg.matches("<g ").count(), 1, "Glass two-lobe SVG must use 1 unbroken <g>");
            glass_eps = eps;
        } else if preset == SurfacePreset::Classic {
            classic_eps = eps;
        }
    }

    assert_ne!(glass_eps, classic_eps, "Glass and Classic EPS outputs must differ");

    // Also verify end-to-end Glass export under 4-light StudioThreePoint + RadialVignette background
    app.render_settings.light_preset = crate::render::material::LightPreset::StudioThreePoint;
    app.render_settings.background = crate::render::material::BackgroundStyle::RadialVignette {
        center: 0xffffff,
        edge: 0xcbd5e1,
    };
    app.fields.surfaces[0].appearance = Appearance::from_preset(SurfacePreset::Glass);
    app.fields.surfaces[0].appearance.mesh_overlay = true;
    let pbr_scene = app.build_export_scene();
    assert!(pbr_scene.surface_rig.is_some());
    let pbr_svg = tmp.join("pbr_glass.svg");
    let pbr_eps = tmp.join("pbr_glass.eps");
    crate::io::export::save_svg(&pbr_svg, &pbr_scene).expect("PBR SVG");
    crate::io::export::save_eps(&pbr_eps, &pbr_scene).expect("PBR EPS");
    let pbr_svg_s = std::fs::read_to_string(&pbr_svg).unwrap();
    let pbr_eps_s = std::fs::read_to_string(&pbr_eps).unwrap();
    assert!(pbr_svg_s.contains("stroke-opacity=\"0.380\"") && !pbr_svg_s.contains("NaN"));
    assert!(pbr_eps_s.contains("0.55 setlinewidth newpath") && !pbr_eps_s.contains("NaN"));

    let _ = std::fs::remove_dir_all(&tmp);
}


#[test]
fn typed_extensions_under_all_files_dispatch_supported_formats_and_reject_unknown_extensions() {
    use crate::chem::grid::{FieldKind, ScalarGrid};
    use crate::io::trajectory::Trajectory;

    let c2h4 = std::fs::read_to_string("tests/C2H4.xyz").unwrap();
    let mut app = load_xyz(&c2h4);
    app.view.last_size = (320, 240);

    let tmp = std::env::temp_dir().join(format!("cmdview_all_files_save_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Coordinate save supports all documented extensions, aliases, and extensionless POSCAR/CONTCAR
    let valid_coord_names = [
        "mol.xyz",
        "mol.mol",
        "mol.sdf",
        "mol.mol2",
        "mol.cif",
        "mol.mmcif",
        "mol.pdb",
        "mol.ent",
        "mol.PDB",
        "mol.gro",
        "mol.vasp",
        "POSCAR",
        "CONTCAR",
        "POSCAR_relaxed",
    ];
    for name in valid_coord_names {
        let p = tmp.join(name);
        export::save_structure(
            &p,
            &app.mol.atoms,
            &app.mol.bonds,
            app.mol.origin,
            app.mol.cell,
        )
        .unwrap_or_else(|e| panic!("expected {name} to save cleanly, got: {e}"));
        let loaded = formats::open(&p).unwrap_or_else(|| panic!("failed to reload saved {name}"));
        assert_eq!(loaded.atoms.len(), app.mol.atoms.len(), "{name}: atom count mismatch");
    }

    // Unknown coordinate extension is rejected without creating a bogus XYZ file
    let bad_coord = tmp.join("mol.doc");
    let coord_err = export::save_structure(
        &bad_coord,
        &app.mol.atoms,
        &app.mol.bonds,
        app.mol.origin,
        app.mol.cell,
    )
    .expect_err("mol.doc must be rejected");
    assert!(coord_err.contains("Unsupported coordinate format"), "unexpected error: {coord_err}");
    assert!(!bad_coord.exists(), "rejected coordinate path must not be written");

    // 2. Visualization export supports case-insensitive .PNG/.SVG/.EPS/.GLB and rejects unknown extensions
    let ok_png = tmp.join("live.PNG");
    app.export_visualization_to_path(&ok_png).expect("uppercase .PNG should succeed");
    assert!(ok_png.exists());

    let bad_vis = tmp.join("live.jpg");
    let vis_err = app
        .export_visualization_to_path(&bad_vis)
        .expect_err("live.jpg must be rejected");
    assert!(vis_err.contains("Unsupported visualization format"), "unexpected error: {vis_err}");
    assert!(!bad_vis.exists(), "rejected visualization path must not be written");

    // 3. Publication PNG export validates extension before rendering
    let bad_pub = tmp.join("pub.jpg");
    app.start_publication_export(bad_pub.clone(), 150);
    assert!(
        app.message.contains("Unsupported publication render format"),
        "unexpected message: {}",
        app.message
    );
    assert!(!bad_pub.exists(), "rejected publication path must not be written");

    // 4. Spectrum & UV-Vis plot exports reject unsupported extensions cleanly
    let bad_spec = tmp.join("ir.pdf");
    let spec_err = app
        .export_spectrum_to_path(&bad_spec)
        .expect_err("ir.pdf must be rejected");
    assert!(spec_err.contains("Unsupported spectrum export format"), "unexpected error: {spec_err}");
    assert!(!bad_spec.exists());

    let bad_uv = tmp.join("uv.jpg");
    let uv_err = app
        .export_uvvis_to_path(&bad_uv)
        .expect_err("uv.jpg must be rejected");
    assert!(uv_err.contains("Unsupported spectrum export format"), "unexpected error: {uv_err}");
    assert!(!bad_uv.exists());

    // 5. Volumetric Cube (.cube/.cub) and CSV (.csv) reject unsupported typed extensions
    let grid = ScalarGrid::new(
        [0.0; 3],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [2, 2, 2],
        vec![0.1; 8],
        FieldKind::Density,
        "test".into(),
        false,
    );
    let ok_cub = tmp.join("rho.CUB");
    export::save_cube(&ok_cub, &app.mol.atoms, app.mol.origin, &grid)
        .expect("uppercase .CUB should succeed");
    assert!(ok_cub.exists());

    let bad_cub = tmp.join("rho.txt");
    let cub_err = export::save_cube(&bad_cub, &app.mol.atoms, app.mol.origin, &grid)
        .expect_err("rho.txt must be rejected");
    assert!(cub_err.contains("Unsupported volumetric export format"), "unexpected error: {cub_err}");
    assert!(!bad_cub.exists());

    let traj = Trajectory::synthetic_uniform(2);
    let ok_csv = tmp.join("energy.CSV");
    export::save_trajectory_csv(&ok_csv, &traj).expect("uppercase .CSV should succeed");
    assert!(ok_csv.exists());

    let bad_csv = tmp.join("energy.xlsx");
    let csv_err = export::save_trajectory_csv(&bad_csv, &traj)
        .expect_err("energy.xlsx must be rejected");
    assert!(csv_err.contains("Unsupported table export format"), "unexpected error: {csv_err}");
    assert!(!bad_csv.exists());

    let _ = std::fs::remove_dir_all(&tmp);
}


#[test]
fn gaussian_input_loads_fixtures_ignores_trailing_keywords_and_roundtrips_export() {
    use crate::chem::Atom;
    use std::path::Path;

    // 1. Real fixtures in tests/gaussian-inputs (.com, .gau, .gjf) with ModRedundant ("B 102 108 F") & --link1--
    for (fixture, expected_atoms) in [
        ("tests/gaussian-inputs/gau-1.com", 131usize),
        ("tests/gaussian-inputs/gau-2.gau", 131usize),
        ("tests/gaussian-inputs/gau-3.gjf", 101usize),
        ("tests/gaussian-inputs/gau-4.gjf", 131usize),
    ] {
        let s = formats::open(Path::new(fixture))
            .unwrap_or_else(|| panic!("failed to load fixture {fixture}"));
        assert_eq!(s.atoms.len(), expected_atoms, "{fixture}: wrong atom count");
        assert!(
            s.atoms.iter().any(|a| a.s == "Cu"),
            "{fixture}: expected Cu center"
        );
        assert!(
            !s.atoms.iter().any(|a| a.s == "B"),
            "{fixture}: trailing ModRedundant 'B 102 108 F' must not be read as a Boron atom"
        );
    }

    // 2. Edge cases: multi-line route, ! comments, atomic numbers, freeze flags (-1/0),
    //    (Fragment=..., pdbName=...) with spaces, ONIOM layers, D exponents, X/Bq dummy skip,
    //    3 Tv lattice vectors, trailing Gen basis block, and --Link1-- Geom=Check before real job
    let complex_inp = "\
! Leading comment
%mem=8GB
%nprocshared=8
#p opt=(calcfc,ts)
   wb97xd/gen

First step reads checkpoint only

0 1

--Link1--
%chk=step2.chk
#p opt(modredundant) wb97xd/gen

Second step with actual coordinates

0, 1
6(Fragment=1, Iso=13)   -1    0.000000D+00   0.000000   0.000000   H
O-OW--0.834( pdbName=O, ResName=WAT )  0   1.210000   0.000000   0.000000   L
X    0.5   0.5   0.5
Bq   0.6   0.6   0.6
1    -0.540000   0.935000   0.000000
H     0.540000  -0.935000   0.000000
Tv   10.0   0.0   0.0
Tv    0.0  11.0   0.0
Tv    0.0   0.0  12.0

B 1 2 F
C H O 0
6-31G(d)
****

";
    for ext in ["com", "gjf", "inp", "gau"] {
        let s = formats::parse(ext, complex_inp)
            .unwrap_or_else(|| panic!("failed to parse complex input as .{ext}"));
        let syms: Vec<&str> = s.atoms.iter().map(|a| a.s.as_str()).collect();
        assert_eq!(syms, vec!["C", "O", "H", "H"], ".{ext}: unexpected atoms");
        let cell = s.cell.expect("3 Tv vectors should populate unit cell");
        assert!((cell[0] - 10.0).abs() < 1e-4 && (cell[1] - 11.0).abs() < 1e-4 && (cell[2] - 12.0).abs() < 1e-4);
    }

    // 3. Export coordinates to .com, .gjf, .inp, .gau with wB97XD/6-31G(d) opt + freq template
    let c2h4 = std::fs::read_to_string("tests/C2H4.xyz").unwrap();
    let mut app = load_xyz(&c2h4);
    app.mol.origin = [1.25, -0.5, 0.75];

    let tmp = std::env::temp_dir().join(format!("cmdview_gau_inp_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    for ext in ["com", "gjf", "inp", "gau"] {
        let path = tmp.join(format!("ethene_job.{ext}"));
        export::save_structure(
            &path,
            &app.mol.atoms,
            &app.mol.bonds,
            app.mol.origin,
            app.mol.cell,
        )
        .unwrap_or_else(|e| panic!("failed to save .{ext}: {e}"));

        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("%chk=ethene_job.chk\n"), ".{ext}: missing %chk header");
        assert!(
            text.contains("# opt freq wb97xd/6-31G(d)\n"),
            ".{ext}: missing opt freq wb97xd/6-31G(d) route"
        );
        assert!(text.contains("\n0 1\n"), ".{ext}: C2H4 (16 e-) should write 0 1");
        assert!(text.ends_with("\n\n"), ".{ext}: must end with trailing blank line");

        let reloaded = formats::open(&path)
            .unwrap_or_else(|| panic!("failed to reload saved .{ext}"));
        assert_eq!(reloaded.atoms.len(), app.mol.atoms.len());
        for (orig, got) in app.mol.atoms.iter().zip(&reloaded.atoms) {
            assert_eq!(orig.s, got.s);
            let wp = [
                orig.p[0] + app.mol.origin[0],
                orig.p[1] + app.mol.origin[1],
                orig.p[2] + app.mol.origin[2],
            ];
            assert!(len(sub(wp, got.p)) < 1e-4, ".{ext}: coordinate mismatch");
        }
    }

    // Odd-electron neutral radical (CH3, 9 e-) defaults to doublet "0 2"
    let ch3 = [
        Atom { s: "C".into(), p: [0.0, 0.0, 0.0] },
        Atom { s: "H".into(), p: [1.08, 0.0, 0.0] },
        Atom { s: "H".into(), p: [-0.54, 0.935, 0.0] },
        Atom { s: "H".into(), p: [-0.54, -0.935, 0.0] },
    ];
    let ch3_path = tmp.join("methyl.gjf");
    export::save_structure(&ch3_path, &ch3, &[], [0.0; 3], None).expect("save methyl.gjf");
    let ch3_text = std::fs::read_to_string(&ch3_path).unwrap();
    assert!(ch3_text.contains("\n0 2\n"), "9-electron neutral CH3 should write 0 2:\n{ch3_text}");

    let _ = std::fs::remove_dir_all(&tmp);
}


#[test]
fn save_overwrites_current_file_save_as_switches_target_and_hotkeys_match_spec() {
    use std::path::Path;
    use winit::keyboard::ModifiersState;

    let tmp = std::env::temp_dir().join(format!("cmdview_save_inplace_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Open a writable coordinate file (.mol), mutate coordinates, and press Ctrl+S -> overwrites in place
    let work_mol = tmp.join("editable.mol");
    std::fs::copy("tests/mol.mol", &work_mol).unwrap();

    let mut app = App::new();
    app.open(&work_mol);
    assert!(app.can_save_current_file());
    assert!(app.file_menu_items()[1].enabled);
    assert_eq!(app.file_menu_items()[1].shortcut, "Ctrl+S");
    assert_eq!(app.file_menu_items()[2].shortcut, "Ctrl+Shift+S");
    assert_eq!(app.file_menu_items()[3].shortcut, "Ctrl+R");

    // Bare 'E' / 'e', bare 'P' / 'p', and Ctrl+P ('\u{0010}') are NOT active hotkeys
    let orig_bytes = std::fs::read(&work_mol).unwrap();
    app.mol.atoms[0].p[0] += 0.75;
    assert!(!app.handle_main_key(&Key::Character("e".into())));
    assert!(!app.handle_main_key(&Key::Character("E".into())));
    assert_eq!(std::fs::read(&work_mol).unwrap(), orig_bytes, "bare E must not save");

    assert!(!app.handle_main_key(&Key::Character("p".into())));
    assert!(!app.handle_main_key(&Key::Character("P".into())));
    assert!(!app.handle_main_key(&Key::Character("\u{0010}".into())));
    app.input.mods = ModifiersState::CONTROL;
    assert!(!app.handle_main_key(&Key::Character("p".into())));
    app.input.mods = ModifiersState::empty();
    assert!(app.dialogs.export_prompt.is_none(), "P and Ctrl+P must not open Render");

    // Ctrl+R opens Render Publication Image; bare R resets view without opening Render
    app.input.mods = ModifiersState::CONTROL;
    assert!(app.handle_main_key(&Key::Character("r".into())));
    app.input.mods = ModifiersState::empty();
    assert!(app.dialogs.export_prompt.is_some(), "Ctrl+R must open Render");
    app.close_export_prompt();
    assert!(app.handle_main_key(&Key::Character("\u{0012}".into())));
    assert!(app.dialogs.export_prompt.is_some(), "ASCII DC2 (Ctrl+R) must open Render");
    app.close_export_prompt();

    app.view.zoom = 2.5;
    assert!(app.handle_main_key(&Key::Character("r".into())));
    assert!(app.dialogs.export_prompt.is_none(), "bare R must only reset view, not open Render");
    assert!((app.view.zoom - 1.0).abs() < 1e-5);

    // Ctrl+S overwrites work_mol directly in place with the shifted atom coordinate
    let expected_x = app.mol.atoms[0].p[0] + app.mol.origin[0];
    app.input.mods = ModifiersState::CONTROL;
    assert!(app.handle_main_key(&Key::Character("s".into())));
    app.input.mods = ModifiersState::empty();
    assert!(app.message.contains("Saved coordinates"), "unexpected message: {}", app.message);

    let reloaded = formats::open(&work_mol).expect("reloaded overwritten .mol");
    assert!(
        (reloaded.atoms[0].p[0] - expected_x).abs() < 1e-3,
        "Ctrl+S must overwrite current file in place: got {} vs {expected_x}",
        reloaded.atoms[0].p[0]
    );

    // 2. Read-only QM output (.out): Save is disabled and Ctrl+S refuses to overwrite the .out file
    let work_out = tmp.join("raman.out");
    std::fs::copy("tests/2-methyloxirane_Raman.out", &work_out).unwrap();
    let out_bytes_before = std::fs::read(&work_out).unwrap();

    app.open(&work_out);
    assert!(!app.can_save_current_file());
    assert!(!app.file_menu_items()[1].enabled, "Save must be disabled for .out files");
    assert!(app.file_menu_items()[2].enabled, "Save As must remain enabled for .out files");

    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    assert!(
        app.message.contains("Save As (Ctrl+Shift+S)"),
        "Ctrl+S on .out must advise Save As, got: {}",
        app.message
    );
    assert_eq!(std::fs::read(&work_out).unwrap(), out_bytes_before, ".out must not be modified");

    // 3. Save As to a new coordinate file (.xyz) updates source_path and re-enables in-place Ctrl+S
    let saved_as_xyz = tmp.join("converted.xyz");
    app.save_coordinates_to_new_path(saved_as_xyz.clone(), true);
    assert_eq!(app.mol.source_path.as_deref(), Some(saved_as_xyz.as_path()));
    assert!(app.can_save_current_file());
    assert!(app.file_menu_items()[1].enabled);

    app.mol.atoms[0].p[1] += 0.5;
    let expected_y = app.mol.atoms[0].p[1] + app.mol.origin[1];
    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    let reloaded_xyz = formats::open(Path::new(&saved_as_xyz)).expect("reload converted.xyz");
    assert!((reloaded_xyz.atoms[0].p[1] - expected_y).abs() < 1e-4);

    let _ = std::fs::remove_dir_all(&tmp);
}
