use super::{load_xyz, render};
use crate::app::{App, Style};
use crate::chem::bonds::Method;
use crate::chem::{len, sub};
use crate::io::{export, formats};
use winit::keyboard::{Key, NamedKey};

#[test]
fn left_click_on_menu_options_toggles_state() {
    use crate::app::menu::{
        ABOUT_MENU_ROW, OpenFlyout, OpenSubmenu, VIEW_BONDS_ROW, VIEW_MENU_ROW, VIEW_STYLE_ROW,
    };

    let c2h4 = std::fs::read_to_string("tests/xyz/C2H4.xyz").unwrap();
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
    let click_view_flyout_item =
        |app: &mut App, parent_row: usize, expected: OpenFlyout, fly_idx: usize| {
            click_row(app, VIEW_MENU_ROW);
            assert_eq!(app.view.open_submenu, Some(OpenSubmenu::View));
            let sub = app.submenu_layout_at(OpenSubmenu::View, 900, 700, 1.0);
            let pr = sub.items[parent_row];
            app.input.mouse = ((pr.0 + pr.2 / 2) as f32, (pr.1 + pr.3 / 2) as f32);
            app.click();
            assert_eq!(app.view.open_flyout, Some(expected));
            let fly = app.flyout_layout_at(expected, 900, 700, 1.0);
            let fr = fly.items[fly_idx];
            app.input.mouse = ((fr.0 + fr.2 / 2) as f32, (fr.1 + fr.3 / 2) as f32);
            app.click();
            assert_eq!(app.view.open_flyout, None);
            assert_eq!(app.view.open_submenu, None);
        };

    // Toggle entire menu via top-left header
    assert!(app.view.show_menu);
    app.input.mouse = (14.0, 12.0);
    app.click();
    assert!(!app.view.show_menu);
    click_row(&mut app, VIEW_MENU_ROW);
    assert_eq!(app.view.open_submenu, None);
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

    assert!(app.view.axes);
    click_view_item(&mut app, 3); // Axes
    assert!(!app.view.axes);

    assert!(app.view.show_cell);
    click_view_item(&mut app, 4); // Unit Cell
    assert!(!app.view.show_cell);

    assert_eq!(app.view.style, Style::BallAndStick);
    click_view_flyout_item(&mut app, VIEW_STYLE_ROW, OpenFlyout::Style, 1); // Sphere
    assert_eq!(app.view.style, Style::Sphere);
    click_view_flyout_item(&mut app, VIEW_STYLE_ROW, OpenFlyout::Style, 2); // Stick
    assert_eq!(app.view.style, Style::Stick);
    click_view_flyout_item(&mut app, VIEW_STYLE_ROW, OpenFlyout::Style, 0); // Ball & Stick
    assert_eq!(app.view.style, Style::BallAndStick);

    assert!(app.mol.method == Method::Valence);
    click_view_flyout_item(&mut app, VIEW_BONDS_ROW, OpenFlyout::Bonds, 1); // Bond Length
    assert!(app.mol.method == Method::Length);

    assert!(!app.view.kekule);
    click_view_flyout_item(&mut app, VIEW_BONDS_ROW, OpenFlyout::Bonds, 4); // Kekule Rings
    assert!(app.view.kekule);

    assert_eq!(app.view.zoom, 2.0);
    click_view_item(&mut app, 7); // Reset View
    assert_eq!(app.view.zoom, 1.0);

    assert!(!app.view.show_info);
    click_row(&mut app, ABOUT_MENU_ROW); // About
    assert!(app.view.show_info);
    let px = render(&mut app, 500, 300);
    assert!(px.iter().any(|&c| c == 0x94a3b8), "info panel border should be rendered");
    app.input.mouse = (250.0, 150.0);
    app.click();
    assert!(app.view.show_info);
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
    let c2h4 = std::fs::read_to_string("tests/xyz/C2H4.xyz").unwrap();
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
    let c2h4 = std::fs::read_to_string("tests/xyz/C2H4.xyz").unwrap();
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
    use crate::app::menu::{
        ABOUT_MENU_ROW, ANALYSE_MENU_ROW, FILE_MENU_ROW, MENU_COUNT, OpenSubmenu,
        SETTINGS_MENU_ROW, VIEW_MENU_ROW,
    };

    // Khi chưa nạp cấu trúc: File -> Open... bật, còn Save/Save As.../Render Image.../Export Scene... bị vô hiệu hóa
    let empty_app = App::new();
    let top_items = empty_app.menu_items();
    assert_eq!(top_items[ANALYSE_MENU_ROW].label, "Analyse");
    assert_eq!(top_items[SETTINGS_MENU_ROW].label, "Settings...");
    assert_eq!(top_items[ABOUT_MENU_ROW].label, "About");
    let fitems_empty = empty_app.file_menu_items();
    assert_eq!(fitems_empty.len(), 5);
    assert!(fitems_empty[0].enabled, "File -> Open... must always be enabled");
    assert!(!fitems_empty[1].enabled, "File -> Save should be disabled when no atoms loaded");
    assert!(!fitems_empty[2].enabled, "File -> Save As... should be disabled when no atoms loaded");
    assert!(!fitems_empty[3].enabled, "File -> Render Image... should be disabled when no atoms loaded");
    assert!(!fitems_empty[4].enabled, "File -> Export Scene... should be disabled when no atoms loaded");
    assert_eq!(fitems_empty[0].label, "Open...");
    assert_eq!(fitems_empty[1].label, "Save");
    assert_eq!(fitems_empty[2].label, "Save As...");
    assert_eq!(fitems_empty[3].label, "Render Image...");
    assert_eq!(fitems_empty[4].label, "Export Scene...");
    assert_eq!(empty_app.view_menu_items()[8].label, "Appearance...");

    let c2h4 = std::fs::read_to_string("tests/xyz/C2H4.xyz").unwrap();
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

    // File submenu: 5 items Open / Save / Save As / Render / Export (all enabled once atoms are loaded)
    let fitems_mem = app.file_menu_items();
    assert!(fitems_mem[1].enabled, "Save must be enabled when atoms are loaded (activates Save As when unsaved)");
    assert!(fitems_mem[2].enabled, "Save As must be enabled whenever atoms are loaded");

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
    assert_eq!(vsub.items.len(), 9);
    assert!(vsub.panel_r.0 > panel.0 + panel.2);
    let px_view = render(&mut app, w, 460);
    // Show H (idx 0) bật (#2563EB), Element (idx 1) tắt (#F3F4F6)
    assert_eq!(px_view[((vsub.items[0].1 + 4) * w + vsub.items[0].0 + 4) as usize], 0x2563eb);
    assert_eq!(px_view[((vsub.items[1].1 + 4) * w + vsub.items[1].0 + 4) as usize], 0xf3f4f6);
    // Chuyển trực tiếp từ View submenu sang Analyse submenu
    let prop_r = app.menu_item_rect(ANALYSE_MENU_ROW);
    app.input.mouse = ((prop_r.0 + 12) as f32, (prop_r.1 + 12) as f32);
    assert!(app.click_menu());
    assert_eq!(app.view.open_submenu, Some(OpenSubmenu::Analyse));
    // Đóng submenu khi nhấn ArrowLeft và mở lại View bằng ArrowRight
    assert!(app.handle_main_key(&Key::Named(NamedKey::ArrowLeft)));
    assert_eq!(app.view.open_submenu, None);
    assert_eq!(app.view.menu_focus, Some(ANALYSE_MENU_ROW));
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
    app.open(std::path::Path::new("tests/mol/QD.mol2"));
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

    let c2h4 = std::fs::read_to_string("tests/xyz/C2H4.xyz").unwrap();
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
    let c2h4 = std::fs::read_to_string("tests/xyz/C2H4.xyz").unwrap();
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
    app.open(std::path::Path::new("tests/xyz/C2H4.xyz"));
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
    app.open(std::path::Path::new("tests/xyz/C2H4.xyz"));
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
    app.open(std::path::Path::new("tests/xyz/C2H4.xyz"));
    app.view.last_size = (640, 480);

    let mut appearance = Appearance::from_preset(SurfacePreset::SoftOutline);
    appearance.mesh_overlay = true;
    app.fields.surfaces.push(Surface {
        id: 1,
        build_gen: 0,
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
        esp_stale: false,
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
    app.open(std::path::Path::new("tests/xyz/C2H4.xyz"));
    app.view.last_size = (640, 480);

    let tmp = std::env::temp_dir().join(format!("cmdview_all8_surf_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);

    let mut glass_eps = String::new();
    let mut classic_eps = String::new();

    for preset in SurfacePreset::ALL {
        app.fields.surfaces.clear();
        app.fields.surfaces.push(Surface {
            id: 1,
            build_gen: 0,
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
            esp_stale: false,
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

    let c2h4 = std::fs::read_to_string("tests/xyz/C2H4.xyz").unwrap();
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

    // 1. Real fixtures in tests/gaussian_inputs (.com, .gau, .gjf) with ModRedundant ("B 102 108 F") & --link1--
    for (fixture, expected_atoms) in [
        ("tests/gaussian_inputs/gau-1.com", 131usize),
        ("tests/gaussian_inputs/gau-2.gau", 131usize),
        ("tests/gaussian_inputs/gau-3.gjf", 101usize),
        ("tests/gaussian_inputs/gau-4.gjf", 131usize),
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
    let c2h4 = std::fs::read_to_string("tests/xyz/C2H4.xyz").unwrap();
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
    std::fs::copy("tests/mol/mol.mol", &work_mol).unwrap();

    let mut app = App::new();
    app.open(&work_mol);
    assert!(app.can_save_current_file());
    assert!(app.file_menu_items()[1].enabled);
    assert_eq!(app.file_menu_items()[1].shortcut, "Ctrl+S");
    assert_eq!(app.file_menu_items()[2].shortcut, "Ctrl+Shift+S");
    assert_eq!(app.file_menu_items()[3].shortcut, "Ctrl+R");

    // Bare 'E' / 'e' and Ctrl+P ('\u{0010}') are NOT active hotkeys; bare 'P' / 'p' is now Analyse -> Properties (never Render)
    let orig_bytes = std::fs::read(&work_mol).unwrap();
    app.mol.atoms[0].p[0] += 0.75;
    assert!(!app.handle_main_key(&Key::Character("e".into())));
    assert!(!app.handle_main_key(&Key::Character("E".into())));
    assert_eq!(std::fs::read(&work_mol).unwrap(), orig_bytes, "bare E must not save");

    assert!(app.handle_main_key(&Key::Character("p".into())));
    assert!(!app.props_win.want, "editable.mol has no QM metadata so Properties stays closed");
    assert!(app.handle_main_key(&Key::Character("P".into())));
    assert!(!app.props_win.want);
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

    // 2. Read-only QM output (.out): Save activates Save As directly without modifying the .out file
    let work_out = tmp.join("raman.out");
    std::fs::copy("tests/gaussian_outputs/2-methyloxirane_Raman.out", &work_out).unwrap();
    let out_bytes_before = std::fs::read(&work_out).unwrap();

    app.open(&work_out);
    assert!(!app.can_save_current_file());
    assert!(app.file_menu_items()[1].enabled, "Save remains enabled on .out to activate Save As");
    assert!(app.file_menu_items()[2].enabled, "Save As remains enabled on .out");

    let exported_from_out = tmp.join("from_out_ctrl_s.xyz");
    app.dialogs.test_next_save_path = Some(exported_from_out.clone());
    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    assert_eq!(std::fs::read(&work_out).unwrap(), out_bytes_before, ".out must not be modified");
    assert!(exported_from_out.exists(), "Ctrl+S on .out must activate Save As and write the chosen new file");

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


#[test]
fn gaussian_save_replaces_only_coordinates_and_preserves_all_job_sections() {
    use winit::keyboard::ModifiersState;

    let tmp = std::env::temp_dir().join(format!("cmdview_gau_preserve_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Untouched geometry: Ctrl+S on charged ModRedundant/--link1-- fixture & CRLF fixture preserves exact bytes
    for fixture_rel in [
        "tests/gaussian_inputs/gau-1.com",
        "tests/gaussian_inputs/gau-3.gjf",
    ] {
        let fname = std::path::Path::new(fixture_rel).file_name().unwrap();
        let work = tmp.join(fname);
        std::fs::copy(fixture_rel, &work).unwrap();
        let orig_bytes = std::fs::read(&work).unwrap();

        let mut app = App::new();
        app.open(&work);
        app.input.mods = ModifiersState::CONTROL;
        assert!(app.handle_main_key(&Key::Character("s".into())));
        app.input.mods = ModifiersState::empty();

        let after_bytes = std::fs::read(&work).unwrap();
        assert_eq!(
            after_bytes, orig_bytes,
            "Ctrl+S with untouched geometry on {fixture_rel} must preserve the entire file verbatim"
        );
    }

    // 2. Moved atom on gau-1.com: updates moved atom's coordinates while preserving %chk, route,
    //    title, "1 1" charge/multiplicity, untouched atoms' 12-decimal coordinates, "B 102 108 F", and "--link1--"
    let work_com = tmp.join("charged_modred.com");
    std::fs::copy("tests/gaussian_inputs/gau-1.com", &work_com).unwrap();
    let orig_had_crlf = std::fs::read_to_string(&work_com).unwrap().contains("\r\n");
    let mut app = App::new();
    app.open(&work_com);
    app.mol.atoms[0].p[0] += 1.25;
    let expected_x0 = app.mol.atoms[0].p[0] + app.mol.origin[0];

    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    let saved_com_raw = std::fs::read_to_string(&work_com).unwrap();
    assert_eq!(
        saved_com_raw.contains("\r\n"),
        orig_had_crlf,
        "original line-ending style of gau-1.com must be preserved"
    );

    // Explicitly test both CRLF and LF preservation regardless of git core.autocrlf checkout OS
    let lf_fixture = std::fs::read_to_string("tests/gaussian_inputs/gau-1.com")
        .unwrap()
        .replace("\r\n", "\n");
    let crlf_fixture = lf_fixture.replace('\n', "\r\n");
    for (fname, content, want_crlf) in [
        ("explicit_lf.com", lf_fixture.as_str(), false),
        ("explicit_crlf.com", crlf_fixture.as_str(), true),
    ] {
        let p = tmp.join(fname);
        std::fs::write(&p, content).unwrap();
        let mut a = App::new();
        a.open(&p);
        a.mol.atoms[0].p[0] += 1.25;
        assert!(a.handle_main_key(&Key::Character("\u{0013}".into())));
        let out = std::fs::read_to_string(&p).unwrap();
        assert_eq!(
            out.contains("\r\n"),
            want_crlf,
            "{fname}: expected CRLF={want_crlf} after in-place Save"
        );
    }
    let saved_com = saved_com_raw.replace("\r\n", "\n");
    assert!(saved_com.starts_with(
        "%chk=1t-CF3-attack-Cudap2SO2Cl-singlet-frozenOpt.chk\n\
         # opt(maxcycles=500,Modredundant) scf(maxcycle=500,xqc) uwb97xd/6-31G(d) scrf=(pcm,solvent=acetonitrile)        \n\n\
         OPT + Freq  \n\n\
         1 1    \n"
    ));
    assert!(
        saved_com.contains("F     2.753364690224      2.598347578003      4.057743584797\n\nB 102 108 F\n\n--link1--\n%OldChk=1t-CF3-attack-Cudap2SO2Cl-singlet-frozenOpt.chk"),
        "trailing untouched coordinates, ModRedundant, and --link1-- job must be preserved verbatim:\n{saved_com}"
    );
    assert!(
        saved_com.contains("Guess(read) Geom(AllCheck)"),
        "second --link1-- route must be preserved"
    );
    let reloaded_com = formats::open(&work_com).expect("reload spliced charged_modred.com");
    assert_eq!(reloaded_com.atoms.len(), 131);
    assert!((reloaded_com.atoms[0].p[0] - expected_x0).abs() < 1e-4);

    // Save As from an opened Gaussian input to a new .gjf file also preserves all non-coordinate job tasks
    let save_as_gjf = tmp.join("charged_modred_copy.gjf");
    app.save_coordinates_to_new_path(save_as_gjf.clone(), true);
    let copy_text = std::fs::read_to_string(&save_as_gjf).unwrap().replace("\r\n", "\n");
    assert!(copy_text.contains("%chk=1t-CF3-attack-Cudap2SO2Cl-singlet-frozenOpt.chk\n"));
    assert!(copy_text.contains("\n1 1    \n"));
    assert!(copy_text.contains("\nB 102 108 F\n\n--link1--\n"));

    // Deleting an atom and pressing Ctrl+S updates the coordinate block while keeping header, "1 1", and tail
    app.mol.atoms.pop();
    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    let popped_text = std::fs::read_to_string(&save_as_gjf).unwrap().replace("\r\n", "\n");
    assert!(popped_text.contains("\n1 1    \n"));
    assert!(popped_text.contains("\nB 102 108 F\n\n--link1--\n"));
    let reloaded_popped = formats::open(&save_as_gjf).expect("reload 130-atom spliced .gjf");
    assert_eq!(reloaded_popped.atoms.len(), 130);

    // 3. Per-atom modifiers, freeze flags (-1/0), ONIOM layers, dummies, Tv vectors, and earlier --Link1-- steps
    let complex_path = tmp.join("oniom_pbc.inp");
    let complex_src = "\
! Leading comment
%mem=8GB
#p opt=(calcfc,ts) wb97xd/gen

Step 1 checkpoint only

0 1

--Link1--
%chk=step2.chk
#p opt(modredundant) wb97xd/gen

Step 2 ONIOM + PBC

-1, 2
6(Fragment=1, Iso=13)   -1    0.000000D+00   0.000000   0.000000   H ! frozen carbon
O-OW--0.834( pdbName=O, ResName=WAT )  0   1.210000   0.000000   0.000000   L
X    0.5   0.5   0.5
Tv   10.0   0.0   0.0
Tv    0.0  11.0   0.0
Tv    0.0   0.0  12.0

C O 0
6-31G(d)
****

";
    std::fs::write(&complex_path, complex_src).unwrap();
    app.open(&complex_path);
    app.mol.atoms[0].p[2] += 0.5;
    let expected_z0 = app.mol.atoms[0].p[2] + app.mol.origin[2];
    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    let saved_complex = std::fs::read_to_string(&complex_path).unwrap();
    assert!(saved_complex.contains("--Link1--\n%chk=step2.chk\n#p opt(modredundant) wb97xd/gen\n"));
    assert!(saved_complex.contains("\n-1, 2\n"));
    assert!(saved_complex.contains("6(Fragment=1, Iso=13)   -1    "));
    assert!(saved_complex.contains("   H ! frozen carbon\n"));
    assert!(saved_complex.contains("O-OW--0.834( pdbName=O, ResName=WAT )  0   1.210000   0.000000   0.000000   L\n"));
    assert!(saved_complex.contains("X    0.5   0.5   0.5\n"));
    assert!(saved_complex.contains("Tv   10.0   0.0   0.0\n"));
    assert!(saved_complex.contains("\n\nC O 0\n6-31G(d)\n****\n\n"));
    let reloaded_complex = formats::open(&complex_path).expect("reload spliced oniom_pbc.inp");
    assert!((reloaded_complex.atoms[0].p[2] - expected_z0).abs() < 1e-4);

    // 4. Non-Cartesian / Z-matrix existing .com file on disk is never silently clobbered by save_structure
    let zmat_path = tmp.join("zmat_only.com");
    let zmat_src = "%chk=zmat.chk\n# hf/3-21g\n\nzmat\n\n0 1\nO\nH 1 0.96\nH 1 0.96 2 104.5\n\n";
    std::fs::write(&zmat_path, zmat_src).unwrap();
    let err = export::save_structure(&zmat_path, &app.mol.atoms, &[], [0.0; 3], None)
        .expect_err("existing non-Cartesian Gaussian input must not be overwritten with default template");
    assert!(err.contains("Gaussian input"), "unexpected error: {err}");
    assert_eq!(std::fs::read_to_string(&zmat_path).unwrap(), zmat_src);

    let _ = std::fs::remove_dir_all(&tmp);
}


#[test]
fn multi_frame_save_warns_and_routes_to_save_as_without_data_loss() {
    use winit::keyboard::ModifiersState;

    let tmp = std::env::temp_dir().join(format!("cmdview_traj_save_warn_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Active multi-frame GRO trajectory: File -> Save is enabled, Ctrl+S opens warning modal instead of overwriting
    let work_gro = tmp.join("traj.gro");
    std::fs::copy("tests/gromacs/traj.gro", &work_gro).unwrap();
    let orig_gro_bytes = std::fs::read(&work_gro).unwrap();

    let mut app = App::new();
    app.view.last_size = (640, 480);
    app.open(&work_gro);
    assert!(app.dialogs.traj_prompt.is_some());
    app.confirm_traj_prompt();
    assert!(app.traj.trajectory.is_some());
    app.select_step(1);

    assert!(app.is_multi_frame_source());
    assert!(
        app.file_menu_items()[1].enabled,
        "File -> Save must stay clickable on multi-frame trajectories so it can show the warning"
    );

    // Pressing Ctrl+S opens SaveWarnPrompt without modifying work_gro
    app.input.mods = ModifiersState::CONTROL;
    assert!(app.handle_main_key(&Key::Character("s".into())));
    app.input.mods = ModifiersState::empty();
    assert!(app.dialogs.save_warn_prompt.is_some(), "Ctrl+S must open multi-frame warning modal");
    assert_eq!(std::fs::read(&work_gro).unwrap(), orig_gro_bytes);

    // Render modal: primary "Save As..." button uses active blue (#2563EB)
    let lay = app.save_warn_box();
    let px = render(&mut app, 640, 480);
    assert_eq!(
        px[((lay.save_as_r.1 + 4) * 640 + lay.save_as_r.0 + 4) as usize],
        0x2563eb,
        "Save As... primary button should render in active #2563EB"
    );

    // Tab cycles focus to Cancel (index 1), and Enter on Cancel dismisses without saving
    assert!(app.handle_save_warn_key(&Key::Named(NamedKey::Tab)));
    assert_eq!(app.dialogs.save_warn_prompt.as_ref().unwrap().btn_focus, Some(1));
    assert!(app.handle_save_warn_key(&Key::Named(NamedKey::Enter)));
    assert!(app.dialogs.save_warn_prompt.is_none());

    // Re-open warning via Ctrl+S, test Escape dismissal, then re-open and confirm to a new path
    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    assert!(app.dialogs.save_warn_prompt.is_some());
    assert!(app.handle_save_warn_key(&Key::Named(NamedKey::Escape)));
    assert!(app.dialogs.save_warn_prompt.is_none());

    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    let frame_info = app.dialogs.save_warn_prompt.as_ref().unwrap();
    assert_eq!(frame_info.frame_1based, Some(2));

    // Choosing the exact same multi-frame trajectory path is refused non-destructively
    app.complete_multi_frame_save_as(work_gro.clone());
    assert!(app.message.contains("Refused to overwrite multi-frame"));
    assert_eq!(std::fs::read(&work_gro).unwrap(), orig_gro_bytes);

    // Choosing a new filename saves frame 2 cleanly while keeping work_gro untouched
    let frame2_xyz = tmp.join("traj_frame2.xyz");
    app.complete_multi_frame_save_as(frame2_xyz.clone());
    assert_eq!(std::fs::read(&work_gro).unwrap(), orig_gro_bytes);
    let saved_f2 = formats::open(&frame2_xyz).expect("reload saved frame 2");
    assert_eq!(saved_f2.atoms.len(), app.mol.atoms.len());
    assert_eq!(app.mol.source_path.as_deref(), Some(work_gro.as_path()));

    // 2. Canceled Start/Stop/Interval range prompt: trajectory is None, yet multi-frame file stays protected!
    let mut app_canceled = App::new();
    app_canceled.view.last_size = (640, 480);
    app_canceled.open(&work_gro);
    assert!(app_canceled.dialogs.traj_prompt.is_some());
    assert!(app_canceled.handle_traj_prompt_key(&Key::Named(NamedKey::Escape)));
    assert!(app_canceled.dialogs.traj_prompt.is_none());
    assert!(app_canceled.traj.trajectory.is_none());
    assert!(
        app_canceled.is_multi_frame_source(),
        "canceling the range prompt must still remember the file has multiple frames"
    );

    assert!(app_canceled.handle_main_key(&Key::Character("\u{0013}".into())));
    assert!(
        app_canceled.dialogs.save_warn_prompt.is_some(),
        "Ctrl+S after canceling range prompt must still warn instead of clobbering traj.gro"
    );
    assert_eq!(std::fs::read(&work_gro).unwrap(), orig_gro_bytes);

    // Clicking Cancel button on the modal dismisses it
    let cancel_r = app_canceled.save_warn_box().cancel_r;
    app_canceled.input.mouse = ((cancel_r.0 + 6) as f32, (cancel_r.1 + 6) as f32);
    app_canceled.click();
    assert!(app_canceled.dialogs.save_warn_prompt.is_none());

    // Once saved via Save As to a brand-new single-frame file, subsequent Ctrl+S saves directly to that new file
    let single_xyz = tmp.join("frame1_single.xyz");
    app_canceled.save_coordinates_to_new_path(single_xyz.clone(), true);
    assert!(!app_canceled.is_multi_frame_source());
    app_canceled.mol.atoms[0].p[0] += 0.5;
    assert!(app_canceled.handle_main_key(&Key::Character("\u{0013}".into())));
    assert!(app_canceled.dialogs.save_warn_prompt.is_none());
    assert_eq!(std::fs::read(&work_gro).unwrap(), orig_gro_bytes);

    // 3. Multi-record .sdf library (multiple $$$$ records) is also protected from single-record overwrite
    let one_mol = std::fs::read_to_string("tests/mol/mol.mol").unwrap();
    let multi_sdf_text = format!("{one_mol}\n$$$$\n{one_mol}\n$$$$\n");
    let multi_sdf_path = tmp.join("library.sdf");
    std::fs::write(&multi_sdf_path, &multi_sdf_text).unwrap();

    let mut app_sdf = App::new();
    app_sdf.open(&multi_sdf_path);
    assert!(app_sdf.is_multi_frame_source(), "multi-record .sdf must be flagged multi-record");
    assert!(app_sdf.handle_main_key(&Key::Character("\u{0013}".into())));
    assert!(app_sdf.dialogs.save_warn_prompt.is_some());
    assert_eq!(std::fs::read_to_string(&multi_sdf_path).unwrap(), multi_sdf_text);

    let _ = std::fs::remove_dir_all(&tmp);
}


#[test]
fn single_frame_inplace_save_updates_only_coordinates_and_preserves_all_text_across_formats() {
    let tmp = std::env::temp_dir().join(format!("cmdview_inplace_all_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Helper: open file, assert untouched Ctrl+S is byte-for-byte identical, then shift atom 0 x by +0.5 Å,
    // press Ctrl+S, assert all non-coordinate substrings remain intact, and verify reloaded x0 shifted by +0.5 Å.
    let check_format = |filename: &str, content: &str, must_keep: &[&str]| {
        let path = tmp.join(filename);
        std::fs::write(&path, content).unwrap();
        let orig_bytes = std::fs::read(&path).unwrap();

        let mut app = App::new();
        app.open(&path);
        assert!(
            app.can_save_current_file(),
            "{filename}: expected single-frame in-place save policy, got {:?}",
            app.save_target_policy()
        );

        // Untouched Ctrl+S preserves exact bytes
        assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
        assert_eq!(
            std::fs::read(&path).unwrap(),
            orig_bytes,
            "{filename}: untouched Ctrl+S must keep exact bytes"
        );

        // Shift atom 0 x by +0.5 Å and press Ctrl+S
        app.mol.atoms[0].p[0] += 0.5;
        let expected_x0 = app.mol.atoms[0].p[0] + app.mol.origin[0];
        assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));

        let updated = std::fs::read_to_string(&path).unwrap();
        for needle in must_keep {
            assert!(
                updated.contains(needle),
                "{filename}: in-place Save lost non-coordinate text {needle:?} in:\n{updated}"
            );
        }
        let reloaded = formats::open(&path).unwrap_or_else(|| panic!("{filename}: failed to reload after Save"));
        assert!(
            (reloaded.atoms[0].p[0] - expected_x0).abs() < 1e-2,
            "{filename}: reloaded atom 0 x={} != expected {}",
            reloaded.atoms[0].p[0],
            expected_x0
        );
    };

    // 1. Extended XYZ with Lattice, energy metadata, and per-atom extra force columns
    check_format(
        "ext.xyz",
        "2\n\
         Lattice=\"10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0\" Properties=species:S:1:pos:R:3:forces:R:3 energy=-76.42\n\
         O     0.00000000     0.00000000     0.11730000    0.010   -0.020    0.030\n\
         H     0.00000000     0.75720000    -0.46920000   -0.005    0.015   -0.010\n",
        &[
            "Lattice=\"10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0\" Properties=species:S:1:pos:R:3:forces:R:3 energy=-76.42",
            "   0.010   -0.020    0.030\n",
            "H     0.00000000     0.75720000    -0.46920000   -0.005    0.015   -0.010\n",
        ],
    );

    // 2. PDB with HEADER, TITLE, CRYST1, residue/chain/occupancy/B-factor, TER, CONECT, END
    check_format(
        "complex.pdb",
        "HEADER    HYDROLASE                               01-JAN-26   9XYZ\n\
         TITLE     ACTIVE SITE WATER\n\
         CRYST1   12.000   13.000   14.000  90.00  90.00  90.00 P 1           1\n\
         ATOM      1  O   HOH B  42       1.200   2.300   3.400  0.85 23.45           O\n\
         HETATM    2  H1  HOH B  42       2.160   2.300   3.400  1.00 18.10           H\n\
         TER       3      HOH B  42\n\
         CONECT    1    2\n\
         END\n",
        &[
            "HEADER    HYDROLASE                               01-JAN-26   9XYZ\n",
            "TITLE     ACTIVE SITE WATER\n",
            "CRYST1   12.000   13.000   14.000  90.00  90.00  90.00 P 1           1\n",
            "ATOM      1  O   HOH B  42    ",
            "  0.85 23.45           O\n",
            "HETATM    2  H1  HOH B  42       2.160   2.300   3.400  1.00 18.10           H\n",
            "TER       3      HOH B  42\nCONECT    1    2\nEND\n",
        ],
    );

    // 3. GRO with custom title, residue/atom names, trailing velocities, and box vectors (CRLF too!)
    check_format(
        "solvated.gro",
        concat!(
            "MD of water in box, t= 100.0 ps\r\n",
            "    2\r\n",
            "   12SOL     OW    1   0.120   0.230   0.340  0.1234 -0.2345  0.3456\r\n",
            "   12SOL    HW1    2   0.216   0.230   0.340 -0.0111  0.0222 -0.0333\r\n",
            "   2.50000   2.60000   2.70000\r\n",
        ),
        &[
            "MD of water in box, t= 100.0 ps\r\n",
            "   12SOL     OW    1",
            "  0.1234 -0.2345  0.3456\r\n",
            "   12SOL    HW1    2   0.216   0.230   0.340 -0.0111  0.0222 -0.0333\r\n",
            "   2.50000   2.60000   2.70000\r\n",
        ],
    );

    // 4a. Single-record V2000 SDF with custom header, M  CHG, and SDF property data tags
    check_format(
        "ligand_v2000.sdf",
        concat!(
            "CMPD-9001\n",
            "  MedChemLab01012612003D\n",
            "Selective inhibitor lead\n",
            "  2  1  0  0  0  0  0  0  0  0999 V2000\n",
            "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n",
            "    1.2100    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n",
            "  1  2  2  0  0  0  0\n",
            "M  CHG  1   2  -1\n",
            "M  END\n",
            ">  <IC50_nM>\n",
            "14.2\n",
            "\n",
            "$$$$\n",
        ),
        &[
            "CMPD-9001\n  MedChemLab01012612003D\nSelective inhibitor lead\n",
            " C   0  0  0  0  0  0  0  0  0  0  0  0\n",
            "    1.2100    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n",
            "M  CHG  1   2  -1\nM  END\n>  <IC50_nM>\n14.2\n\n$$$$\n",
        ],
    );

    // 4b. Single-record V3000 SDF with collection & property tags
    check_format(
        "ligand_v3000.sdf",
        concat!(
            "V3000-Lead\n",
            "  ChemEngine          3D\n",
            "V3000 test\n",
            "  0  0  0  0  0  0            999 V3000\n",
            "M  V30 BEGIN CTAB\n",
            "M  V30 COUNTS 2 1 0 0 0\n",
            "M  V30 BEGIN ATOM\n",
            "M  V30 1 C 0.0000 0.0000 0.0000 0 CFG=2\n",
            "M  V30 2 O 1.2100 0.0000 0.0000 0\n",
            "M  V30 END ATOM\n",
            "M  V30 BEGIN BOND\n",
            "M  V30 1 2 1 2\n",
            "M  V30 END BOND\n",
            "M  V30 END CTAB\n",
            "M  END\n",
            "> <Source>\n",
            "InternalScreen\n",
            "\n",
            "$$$$\n",
        ),
        &[
            "V3000-Lead\n",
            "M  V30 1 C ",
            " 0 CFG=2\n",
            "M  V30 2 O 1.2100 0.0000 0.0000 0\n",
            "> <Source>\nInternalScreen\n\n$$$$\n",
        ],
    );

    // 5. Tripos MOL2 with SYBYL atom types, partial charges, and @<TRIPOS>SUBSTRUCTURE
    check_format(
        "pocket.mol2",
        concat!(
            "# Custom comment header\n",
            "@<TRIPOS>MOLECULE\n",
            "Formaldehyde_AM1BCC\n",
            " 2 1 1 0 0\n",
            "SMALL\n",
            "AM1_BCC_CHARGES\n",
            "\n",
            "@<TRIPOS>ATOM\n",
            "      1 C1          0.0000    0.0000    0.0000 C.2       1 LIG1       0.4215\n",
            "      2 O1          1.2100    0.0000    0.0000 O.2       1 LIG1      -0.4215\n",
            "@<TRIPOS>BOND\n",
            "     1     1     2 2\n",
            "@<TRIPOS>SUBSTRUCTURE\n",
            "     1 LIG1        1 TEMP              0 ****  ****    0 ROOT\n",
        ),
        &[
            "# Custom comment header\n@<TRIPOS>MOLECULE\nFormaldehyde_AM1BCC\n",
            "AM1_BCC_CHARGES\n",
            " C.2       1 LIG1       0.4215\n",
            "      2 O1          1.2100    0.0000    0.0000 O.2       1 LIG1      -0.4215\n",
            "@<TRIPOS>SUBSTRUCTURE\n     1 LIG1        1 TEMP              0 ****  ****    0 ROOT\n",
        ],
    );

    // 6. P1 CIF with fractional coordinates, ESD uncertainties on untouched atoms, comments, and extra tags
    check_format(
        "crystal_p1.cif",
        concat!(
            "# Crystallographic archive entry\n",
            "data_custom_crystal\n",
            "_citation_title 'High-pressure polymorph study'\n",
            "_cell_length_a    10.0000\n",
            "_cell_length_b    10.0000\n",
            "_cell_length_c    10.0000\n",
            "_cell_angle_alpha 90.0000\n",
            "_cell_angle_beta  90.0000\n",
            "_cell_angle_gamma 90.0000\n",
            "loop_\n",
            "_symmetry_equiv_pos_as_xyz\n",
            "  'x, y, z'\n",
            "loop_\n",
            "_atom_site_label\n",
            "_atom_site_type_symbol\n",
            "_atom_site_fract_x\n",
            "_atom_site_fract_y\n",
            "_atom_site_fract_z\n",
            "_atom_site_B_iso_or_equiv\n",
            "  C1 C 0.10000 0.20000 0.30000 1.25\n",
            "  O1 O 0.22100(4) 0.20000(4) 0.30000(4) 1.60\n",
        ),
        &[
            "# Crystallographic archive entry\ndata_custom_crystal\n",
            "_citation_title 'High-pressure polymorph study'\n",
            " 1.25\n",
            "  O1 O 0.22100(4) 0.20000(4) 0.30000(4) 1.60\n",
        ],
    );

    // 7. VASP POSCAR with Selective dynamics (T T F) and trailing MD atomic velocities
    check_format(
        "POSCAR",
        concat!(
            "Pt(111) slab + CO adsorbate\n",
            "   1.00000000000000\n",
            "    10.0000000000000000    0.0000000000000000    0.0000000000000000\n",
            "     0.0000000000000000   10.0000000000000000    0.0000000000000000\n",
            "     0.0000000000000000    0.0000000000000000   15.0000000000000000\n",
            "   C   O\n",
            "   1   1\n",
            "Selective dynamics\n",
            "Direct\n",
            "  0.5000000000000000  0.5000000000000000  0.5000000000000000   T   T   F\n",
            "  0.5000000000000000  0.5000000000000000  0.5800000000000000   T   T   T\n",
            "\n",
            "  0.00012000 -0.00034000  0.00000000\n",
            " -0.00009000  0.00021000  0.00015000\n",
        ),
        &[
            "Pt(111) slab + CO adsorbate\n",
            "Selective dynamics\nDirect\n",
            "   T   T   F\n",
            "  0.5000000000000000  0.5000000000000000  0.5800000000000000   T   T   T\n",
            "  0.00012000 -0.00034000  0.00000000\n -0.00009000  0.00021000  0.00015000\n",
        ],
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn non_coord_and_multi_set_files_route_save_to_save_as_without_modifying_original() {
    use crate::io::export::SaveTargetPolicy;

    let tmp = std::env::temp_dir().join(format!("cmdview_save_policy_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Non-coordinate / non-input formats (.fchk, .cub, .out) -> DirectSaveAs (never overwritten)
    for src_rel in [
        "tests/cube_fchk/ethene.fchk",
        "tests/cube_fchk/homo-.cub",
        "tests/gaussian_outputs/2-methyloxirane_Raman.out",
    ] {
        let fname = std::path::Path::new(src_rel).file_name().unwrap();
        let copy_path = tmp.join(fname);
        std::fs::copy(src_rel, &copy_path).unwrap();
        let before = std::fs::read(&copy_path).unwrap();

        let mut app = App::new();
        app.open(&copy_path);
        assert_eq!(
            app.save_target_policy(),
            SaveTargetPolicy::DirectSaveAs,
            "{src_rel}: expected DirectSaveAs"
        );
        assert!(app.file_menu_items()[1].enabled);

        let target_out = tmp.join(format!("{}_saved.xyz", fname.to_string_lossy()));
        app.dialogs.test_next_save_path = Some(target_out.clone());
        assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
        assert_eq!(std::fs::read(&copy_path).unwrap(), before, "{src_rel} must not be modified");
        assert!(target_out.exists(), "{src_rel}: Ctrl+S must write to the Save As target path");
    }

    // 2. Multi-MODEL PDB -> MultiSetWarnSaveAs
    let multi_pdb = tmp.join("nmr_ensemble.pdb");
    let multi_pdb_src = "\
MODEL        1
ATOM      1  C   MOL A   1       0.000   0.000   0.000  1.00  0.00           C
ENDMDL
MODEL        2
ATOM      1  C   MOL A   1       0.500   0.000   0.000  1.00  0.00           C
ENDMDL
END
";
    std::fs::write(&multi_pdb, multi_pdb_src).unwrap();
    let mut app = App::new();
    app.open(&multi_pdb);
    let _ = app.handle_traj_prompt_key(&Key::Named(NamedKey::Escape));
    assert_eq!(app.save_target_policy(), SaveTargetPolicy::MultiSetWarnSaveAs);
    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    assert!(app.dialogs.save_warn_prompt.is_some());
    assert_eq!(std::fs::read_to_string(&multi_pdb).unwrap(), multi_pdb_src);

    // 3. Multi-molecule MOL2 -> MultiSetWarnSaveAs
    let multi_mol2 = tmp.join("two_mols.mol2");
    let multi_mol2_src = "\
@<TRIPOS>MOLECULE
MolA
 1 0 0 0 0
SMALL
NO_CHARGES

@<TRIPOS>ATOM
      1 C1  0.0000  0.0000  0.0000 C.3  1 M1  0.0000
@<TRIPOS>MOLECULE
MolB
 1 0 0 0 0
SMALL
NO_CHARGES

@<TRIPOS>ATOM
      1 O1  1.0000  0.0000  0.0000 O.2  1 M2  0.0000
";
    std::fs::write(&multi_mol2, multi_mol2_src).unwrap();
    app.open(&multi_mol2);
    assert_eq!(app.save_target_policy(), SaveTargetPolicy::MultiSetWarnSaveAs);
    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    assert!(app.dialogs.save_warn_prompt.is_some());
    assert_eq!(std::fs::read_to_string(&multi_mol2).unwrap(), multi_mol2_src);

    // 4. Symmetry-expanded non-P1 CIF -> MultiSetWarnSaveAs (protects asymmetric unit & symmetry ops)
    let sym_cif = tmp.join("symm.cif");
    let sym_cif_src = "\
data_sym
_cell_length_a 10.0
_cell_length_b 10.0
_cell_length_c 10.0
_cell_angle_alpha 90.0
_cell_angle_beta 90.0
_cell_angle_gamma 90.0
loop_
_symmetry_equiv_pos_as_xyz
 'x, y, z'
 '-x, -y, -z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
 C1 C 0.067 0.00 0.00
";
    std::fs::write(&sym_cif, sym_cif_src).unwrap();
    app.open(&sym_cif);
    assert_eq!(app.mol.atoms.len(), 2, "inversion symmetry should generate 2 atoms from 1 site");
    assert_eq!(app.save_target_policy(), SaveTargetPolicy::MultiSetWarnSaveAs);
    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    assert!(app.dialogs.save_warn_prompt.is_some());
    assert_eq!(std::fs::read_to_string(&sym_cif).unwrap(), sym_cif_src);

    // 5. Multi-coordinate-set Gaussian input (two --Link1-- jobs BOTH having coordinate blocks) -> MultiSetWarnSaveAs
    let multi_com = tmp.join("two_geoms.com");
    let multi_com_src = "\
%chk=a.chk
# sp hf/3-21g

job 1

0 1
H 0.0 0.0 0.0
H 0.0 0.0 0.74

--Link1--
%chk=b.chk
# sp hf/3-21g

job 2 with its own coordinates

0 1
H 0.0 0.0 0.0
H 0.0 0.0 0.80

";
    std::fs::write(&multi_com, multi_com_src).unwrap();
    app.open(&multi_com);
    assert_eq!(app.save_target_policy(), SaveTargetPolicy::MultiSetWarnSaveAs);
    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    assert!(app.dialogs.save_warn_prompt.is_some());
    assert_eq!(std::fs::read_to_string(&multi_com).unwrap(), multi_com_src);

    // 6. Multi-frame XYZ with cancelled trajectory range prompt still blocks destructive in-place Save
    let multi_xyz = tmp.join("two_frames.xyz");
    let multi_xyz_src = "1\nframe1\nH 0.0 0.0 0.0\n1\nframe2\nH 0.5 0.0 0.0\n";
    std::fs::write(&multi_xyz, multi_xyz_src).unwrap();
    let mut app_xyz = App::new();
    app_xyz.open(&multi_xyz);
    assert!(app_xyz.dialogs.traj_prompt.is_some());
    assert!(app_xyz.handle_traj_prompt_key(&Key::Named(NamedKey::Escape)));
    assert!(app_xyz.traj.trajectory.is_none());
    assert!(!app_xyz.can_save_current_file());
    assert!(app_xyz.handle_main_key(&Key::Character("\u{0013}".into())));
    assert!(app_xyz.dialogs.save_warn_prompt.is_some());
    assert_eq!(std::fs::read_to_string(&multi_xyz).unwrap(), multi_xyz_src);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn gaussian_input_handles_multibyte_utf8_at_byte_9_and_roundtrips_periodic_tv_cell() {
    let tmp = std::env::temp_dir().join(format!("cmdview_gau_utf8_tv_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Multi-byte UTF-8 character ('é' = 2 bytes at index 8..10) straddles byte 9 in title and comment
    let utf8_src = "\
! 12345678é comment straddling byte 9
%chk=utf8.chk
# opt wb97xd/6-31G(d)

12345678é

0 1
C   0.00000000   0.00000000   0.00000000
O   1.21000000   0.00000000   0.00000000
Tv 10.00000000   0.00000000   0.00000000
Tv  0.00000000  11.00000000   0.00000000
Tv  0.00000000   0.00000000  12.00000000

";
    let in_path = tmp.join("utf8_periodic.com");
    std::fs::write(&in_path, utf8_src).unwrap();

    let loaded = formats::open(&in_path).expect("UTF-8 title straddling byte 9 must not panic or fail");
    assert_eq!(loaded.atoms.len(), 2);
    let cell = loaded.cell.expect("3 Tv vectors must populate cell");
    assert!((cell[0] - 10.0).abs() < 1e-4 && (cell[1] - 11.0).abs() < 1e-4 && (cell[2] - 12.0).abs() < 1e-4);

    // Exporting a periodic structure to a brand-new .gjf must serialize Tv vectors and roundtrip cell
    let out_gjf = tmp.join("exported_periodic.gjf");
    export::save_structure(&out_gjf, &loaded.atoms, &[], [0.0; 3], loaded.cell)
        .expect("save periodic .gjf");
    let reopened = formats::open(&out_gjf).expect("reopen exported periodic .gjf");
    let cell2 = reopened.cell.expect("exported periodic .gjf must preserve Tv unit cell");
    assert!(
        (cell2[0] - 10.0).abs() < 1e-4
            && (cell2[1] - 11.0).abs() < 1e-4
            && (cell2[2] - 12.0).abs() < 1e-4
            && (cell2[3] - 90.0).abs() < 1e-4
            && (cell2[4] - 90.0).abs() < 1e-4
            && (cell2[5] - 90.0).abs() < 1e-4,
        "unexpected cell after .gjf roundtrip: {cell2:?}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn save_as_from_qm_output_retains_deferred_vibrations_optical_and_trajectory_loaders() {
    let tmp = std::env::temp_dir().join(format!("cmdview_analysis_path_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Open QM output with deferred vibrational data, Save As to converted.xyz BEFORE pressing V,
    //    then press V and verify Vibrations still load from the original output while Ctrl+S updates converted.xyz.
    let mut app = App::new();
    app.open(std::path::Path::new("tests/gaussian_outputs/2-methyloxirane_Raman.out"));
    assert!(app.vib.vibrations.is_none(), "vibrations are deferred until requested");

    let converted_xyz = tmp.join("converted.xyz");
    app.save_coordinates_to_new_path(converted_xyz.clone(), true);
    assert!(converted_xyz.exists());

    // Analyse menu availability and V hotkey must still discover the original QM output's metadata & vibrations
    let (has_props, has_vib, _, _) = app.ensure_analyse_availability();
    assert!(
        has_props && has_vib,
        "Analyse -> Properties & Vibrations must remain available after Save As to .xyz"
    );
    assert!(app.handle_main_key(&Key::Character("v".into())));
    assert!(
        app.vib.vibrations.is_some(),
        "pressing V after Save As to converted.xyz must still load vibrations from original .out"
    );

    // Close vibrations so normal mode displacement doesn't interfere, mutate atom 0, and press Ctrl+S -> updates converted.xyz
    assert!(app.handle_main_key(&Key::Character("v".into())));
    app.mol.atoms[0].p[0] += 0.5;
    let expected_x0 = app.mol.atoms[0].p[0] + app.mol.origin[0];
    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    let reloaded = formats::open(&converted_xyz).unwrap();
    assert!((reloaded.atoms[0].p[0] - expected_x0).abs() < 1e-3);

    // 2. Also verify deferred optical / trajectory loaders on an ORCA output after Save As
    let mut app_orca = App::new();
    app_orca.open(std::path::Path::new("tests/Orca_gbw/raman-orca_rhf.out"));
    let orca_xyz = tmp.join("orca_geom.xyz");
    app_orca.save_coordinates_to_new_path(orca_xyz, true);
    assert!(app_orca.handle_main_key(&Key::Character("v".into())));
    assert!(app_orca.vib.vibrations.is_some(), "ORCA vibrations must still load after Save As");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn inplace_save_detects_external_file_modification_and_protects_external_edits() {
    let tmp = std::env::temp_dir().join(format!("cmdview_ext_conflict_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let work_xyz = tmp.join("shared.xyz");
    std::fs::write(
        &work_xyz,
        "2\ninitial version\nC 0.00000000 0.00000000 0.00000000\nO 1.21000000 0.00000000 0.00000000\n",
    )
    .unwrap();

    let mut app = App::new();
    app.open(&work_xyz);
    app.mol.atoms[0].p[0] += 0.25;

    // Another editor modifies shared.xyz on disk after CMDView opened it
    let external_edit =
        "2\nedited externally by another tool\nC -0.50000000 0.00000000 0.00000000\nO 1.35000000 0.00000000 0.00000000\n";
    std::fs::write(&work_xyz, external_edit).unwrap();

    // Pressing Ctrl+S must NOT overwrite the external edit; it must warn and route to Save As
    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    assert_eq!(
        std::fs::read_to_string(&work_xyz).unwrap(),
        external_edit,
        "Ctrl+S must not overwrite externally modified file on disk"
    );
    assert!(
        app.dialogs.save_warn_prompt.is_some(),
        "Ctrl+S on externally modified file should open conflict warning modal"
    );

    // Confirming Save As in the conflict modal writes cleanly to a new file without touching shared.xyz
    let forked_xyz = tmp.join("shared_cmdview.xyz");
    app.dialogs.test_next_save_path = Some(forked_xyz.clone());
    assert!(app.handle_save_warn_key(&Key::Named(NamedKey::Enter)));
    assert_eq!(std::fs::read_to_string(&work_xyz).unwrap(), external_edit);
    assert!(forked_xyz.exists(), "confirming conflict modal must save to new path");

    // Subsequent Ctrl+S on the newly saved file (with no further external changes) saves directly in place
    app.mol.atoms[0].p[0] += 0.25;
    let expected_x0 = app.mol.atoms[0].p[0] + app.mol.origin[0];
    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    assert!(app.dialogs.save_warn_prompt.is_none());
    let reloaded = formats::open(&forked_xyz).unwrap();
    assert!((reloaded.atoms[0].p[0] - expected_x0).abs() < 1e-3);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn file_menu_tooltip_advertises_updated_ctrl_r_and_save_as_shortcuts() {
    let app = App::new();
    let file_item = &app.menu_items()[0];
    assert!(
        !file_item.shortcut.contains('P'),
        "File menu tooltip must not advertise obsolete P shortcut: {}",
        file_item.shortcut
    );
    assert!(
        file_item.shortcut.contains('R') && file_item.shortcut.contains("Shift+S"),
        "File menu tooltip should advertise Ctrl+R and Shift+S: {}",
        file_item.shortcut
    );
}

#[test]
fn opening_multi_frame_trajectory_skips_fingerprinting_before_range_selection() {
    let tmp = std::env::temp_dir().join(format!("cmdview_stream_open_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // Multi-frame trajectories and non-coordinate outputs must NOT fingerprint the whole file on open
    let multi_xyz = tmp.join("big_traj.xyz");
    std::fs::write(&multi_xyz, "1\nf1\nH 0.0 0.0 0.0\n1\nf2\nH 0.5 0.0 0.0\n").unwrap();

    let mut app = App::new();
    app.open(&multi_xyz);
    assert!(
        app.dialogs.traj_prompt.is_some(),
        "range prompt should open before loading trajectory frames"
    );
    assert_eq!(
        app.mol.source_fingerprint, None,
        "multi-frame XYZ trajectory must not compute whole-file source_fingerprint on open"
    );
    assert_eq!(
        app.save_target_policy(),
        crate::io::export::SaveTargetPolicy::MultiSetWarnSaveAs
    );

    app.open(std::path::Path::new("tests/gromacs/traj.gro"));
    assert_eq!(
        app.mol.source_fingerprint, None,
        "multi-frame GRO trajectory must not compute whole-file source_fingerprint on open"
    );

    app.open(std::path::Path::new("tests/gaussian_outputs/2-methyloxirane_Raman.out"));
    assert_eq!(
        app.mol.source_fingerprint, None,
        "non-coordinate QM output must not compute source_fingerprint on open"
    );

    // Single-frame coordinate file still computes exact streaming fingerprint matching fingerprint_bytes
    let single_xyz = tmp.join("single.xyz");
    let single_bytes = b"1\nsingle\nH 0.0 0.0 0.0\n";
    std::fs::write(&single_xyz, single_bytes).unwrap();
    app.open(&single_xyz);
    assert_eq!(
        app.mol.source_fingerprint,
        Some(crate::io::export::fingerprint_bytes(single_bytes))
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn analyse_properties_subwindow_tabs_tooltips_picking_dpi_and_csv() {
    use crate::app::{PropsTab, menu::{ANALYSE_MENU_ROW, OpenSubmenu}};
    use crate::render::{Buffers, Canvas};
    use std::path::Path;
    use std::time::{Duration, Instant};

    let tmp = std::env::temp_dir().join(format!("cmdview_props_ui_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Plain XYZ disables Analyse -> Properties (#F8FAFC) with explanatory tooltip
    let mut app = App::new();
    app.open(Path::new("tests/xyz/C2H4.xyz"));
    app.view.last_size = (900, 700);
    let an_r = app.menu_item_rect(ANALYSE_MENU_ROW);
    app.input.mouse = ((an_r.0 + 10) as f32, (an_r.1 + 10) as f32);
    assert!(app.click_menu());
    assert_eq!(app.view.open_submenu, Some(OpenSubmenu::Analyse));
    let aitems = app.analyse_menu_items();
    assert_eq!(aitems[0].label, "Properties...");
    assert!(!aitems[0].enabled);
    assert!(!app.handle_main_key(&Key::Character("p".into())) || !app.props_win.want);

    // 2. Gaussian Raman output enables Analyse -> Properties (P), tabs, scheme cycle, picking & CSV
    app.open(Path::new("tests/gaussian_outputs/2-methyloxirane_Raman.out"));
    assert!(app.ensure_analyse_availability().0);
    assert!(app.handle_main_key(&Key::Character("p".into())));
    assert!(app.props_win.want);
    assert_eq!(app.props_win.tab, PropsTab::Summary);

    for &scale in &[1.0_f32, 2.0_f32] {
        let (w, h) = ((660.0 * scale) as i32, (520.0 * scale) as i32);
        app.props_win.win.size = (w, h);
        let lay = app.props_layout(w, h, scale);
        let tab_rects = [
            (PropsTab::Summary, lay.summary_r),
            (PropsTab::Charges, lay.charges_r),
            (PropsTab::Forces, lay.forces_r),
        ];
        for (tab, _) in tab_rects {
            app.props_win.tab = tab;
            let mut px = vec![0xffffff_u32; (w * h) as usize];
            let mut buf = Buffers::default();
            let mut can = Canvas { px: &mut px, buf: &mut buf, w, h };
            app.paint_properties(&mut can, scale);
            for (cand_tab, r) in tab_rects {
                let sample_x = r.0 + crate::ui::px(5, scale);
                let sample_y = r.1 + crate::ui::px(4, scale);
                let bg_col = px[(sample_y * w + sample_x) as usize];
                if cand_tab == tab {
                    assert_eq!(
                        bg_col, 0x2563eb,
                        "selected tab {tab:?} at scale {scale} must use #2563EB background (got #{bg_col:06x})"
                    );
                } else {
                    assert_ne!(
                        bg_col, 0x2563eb,
                        "inactive tab {cand_tab:?} while {tab:?} is selected must not use #2563EB"
                    );
                    for yy in r.1..(r.1 + r.3) {
                        for xx in r.0..(r.0 + r.2) {
                            assert_ne!(
                                px[(yy * w + xx) as usize], 0x2563eb,
                                "inactive tab {cand_tab:?} rect must not contain active #2563EB pixels"
                            );
                        }
                    }
                }
            }
        }
    }

    // Cycle charge scheme (Mulliken -> APT) and pick atom row 2 -> highlights atom 2 in 3D scene
    app.props_win.win.size = (660, 520);
    app.props_win.tab = PropsTab::Charges;
    assert_eq!(app.props_win.charge_scheme, 0);
    assert!(app.trigger_props_button(3));
    assert_eq!(app.props_win.charge_scheme, 1);
    let lay = app.props_layout(660, 520, 1.0);
    app.props_win.win.mouse = (120.0, (lay.table_top + lay.row_h * 2 + 6) as f32);
    assert!(app.props_mouse_down());
    assert_eq!(app.props_win.selected_atom, Some(2));
    assert_eq!(app.input.pick, vec![2]);

    // Export CSV via button 4
    let csv_out = tmp.join("oxirane_charges.csv");
    app.dialogs.test_next_save_path = Some(csv_out.clone());
    assert!(app.trigger_props_button(4));
    assert!(csv_out.exists());

    // 3. Uppercase ORCA .LOG file opens Properties cleanly, skips disabled Forces on Tab, and Esc clears focus before closing
    let orca_log = tmp.join("WATER_RAMAN.LOG");
    std::fs::copy("tests/Orca_gbw/raman-orca_rhf.out", &orca_log).unwrap();
    app.open(&orca_log);
    app.toggle_properties_window();
    assert!(app.props_win.want);
    let mask = app.props_enabled_mask();
    assert_eq!(mask, [true, true, false, false, true], "Forces & Scheme disabled on Summary tab of single-point Freq ORCA log");
    assert!(app.props_win.win.step_toolbar_focus_enabled(&mask, 1));
    assert_eq!(app.props_win.win.btn_focus, Some(0));
    assert!(app.props_win.win.step_toolbar_focus_enabled(&mask, 1));
    assert_eq!(app.props_win.win.btn_focus, Some(1));
    assert!(app.props_win.win.step_toolbar_focus_enabled(&mask, 1));
    assert_eq!(app.props_win.win.btn_focus, Some(4), "Tab must skip disabled Forces (2) and Scheme (3)");

    app.props_win.win.btn_focus = None;
    app.props_win.win.tooltip.clear();
    let t0 = Instant::now();
    app.props_win.win.mouse = ((lay.forces_r.0 + 6) as f32, (lay.forces_r.1 + 6) as f32);
    let btns = app.props_toolbar_buttons(&lay);
    assert!(app.props_win.win.update_toolbar_hover_at(&btns, t0));
    assert!(app.props_win.win.tooltip.tick_at(t0 + Duration::from_millis(450)));
    assert!(app.props_win.win.tooltip.tick_at(t0 + Duration::from_millis(570)));
    assert_eq!(app.props_win.win.tooltip.render_state_at(t0 + Duration::from_secs(1)), Some((2, 1.0)));

    // Esc clears toolbar focus first, then closes on second Esc
    app.props_win.win.btn_focus = Some(0);
    assert!(app.handle_props_key_action(&Key::Named(NamedKey::Escape)));
    assert!(app.props_win.win.btn_focus.is_none());
    assert!(app.props_win.want, "first Esc must only clear focus/tooltip");
    assert!(app.handle_props_key_action(&Key::Named(NamedKey::Escape)));
    assert!(!app.props_win.want, "second Esc closes Properties subwindow");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn npa_charge_scheme_renders_exact_scheme_npa_toolbar_label() {
    use crate::app::PropsTab;
    use crate::io::properties::{ChargeScheme, MolecularProperties};

    let mut app = App::new();
    app.open(std::path::Path::new("tests/xyz/C2H4.xyz"));
    let n = app.mol.atoms.len();
    app.props_win.data = Some(MolecularProperties {
        program: Some("Gaussian 16".into()),
        charge_sets: vec![
            ChargeScheme {
                name: "Mulliken".into(),
                charges: vec![0.0; n],
                aux_label: None,
                aux_values: Vec::new(),
            },
            ChargeScheme {
                name: "NPA".into(),
                charges: vec![0.0; n],
                aux_label: None,
                aux_values: Vec::new(),
            },
        ],
        ..Default::default()
    });
    app.props_win.tab = PropsTab::Charges;
    app.props_win.charge_scheme = 1;
    let lay = app.props_layout(660, 520, 1.0);
    let btns = app.props_toolbar_buttons(&lay);
    assert_eq!(btns[3].label, "Scheme: NPA");
}

#[test]
fn comment4_properties_attached_fallback_orbital_override_and_close_clears_scrollbar_drag() {
    use crate::io::export::{PropsCsvTab, format_properties_csv};
    use std::path::Path;

    let tmp = std::env::temp_dir().join(format!("cmdview_c4_props_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Primary GBW fails properties::from_file -> falls back to attached Molden metadata
    let mut app = App::new();
    app.open(Path::new("tests/Orca_gbw/raman-orca_rhf.gbw"));
    assert_eq!(app.mol.atoms.len(), 3);
    let mut molden_txt = String::from(
        "[Molden Format]\n\
         [Molpro variables]\n\
         _PROGRAM=RHF-SCF\n\
         _LASTNELEC=  10.00000000000000\n\
         _LASTSPIN=  0.00000000000000\n\
         _ENERGY= -76.02680000000000\n\
         _DMX=  0.00000000000000\n\
         _DMY=  0.00000000000000\n\
         _DMZ= -0.72900000000000\n\
         _PGROUP=C2v\n\
         [Atoms] Angs\n",
    );
    let z_of = |s: &str| if s == "O" { 8 } else { 1 };
    for (i, a) in app.mol.atoms.iter().enumerate() {
        let p = [
            a.p[0] + app.mol.origin[0],
            a.p[1] + app.mol.origin[1],
            a.p[2] + app.mol.origin[2],
        ];
        molden_txt.push_str(&format!(
            "{} {} {} {:.8} {:.8} {:.8}\n",
            a.s,
            i + 1,
            z_of(&a.s),
            p[0],
            p[1],
            p[2]
        ));
    }
    molden_txt.push_str(
        "[GTO]\n\
         1 0\n s 1 1.00\n  1.00000000 1.00000000\n\n\
         2 0\n s 1 1.00\n  1.00000000 1.00000000\n\n\
         3 0\n s 1 1.00\n  1.00000000 1.00000000\n\n\
         [MO]\n\
         Sym= A1\n Ene= -0.5000\n Spin= Alpha\n Occup= 2.0\n  1  1.000000\n  2  0.000000\n  3  0.000000\n\
         [CHARGE] (Mulliken)\n\
         -0.660000\n\
          0.330000\n\
          0.330000\n",
    );
    let att_molden = tmp.join("attached_h2o.molden");
    std::fs::write(&att_molden, &molden_txt).unwrap();
    app.open(&att_molden);
    assert_eq!(
        app.props_win.attached_wf_path.as_deref(),
        Some(att_molden.as_path()),
        "same-geometry Molden must attach onto open GBW"
    );
    app.toggle_properties_window();
    assert!(app.props_win.want);
    let d1 = app.props_win.data.as_ref().expect("Properties data must load");
    assert!(
        (d1.final_energy_eh.expect("attached Molden energy must be parsed") - (-76.0268)).abs()
            < 1e-6
    );
    assert!(d1.dipole_total_debye.is_some(), "attached Molden dipole must be parsed");
    assert_eq!(d1.point_group.as_deref(), Some("C2v"));
    assert_eq!(d1.charge_sets.len(), 1);
    assert_eq!(d1.charge_sets[0].name, "Mulliken");
    let chg_csv = format_properties_csv(d1, PropsCsvTab::Charges, 0);
    assert!(chg_csv.contains("-0.660000"));

    // 2. Primary ORCA .out (43 BF) + attached cc-pV6Z .gbw (322 BF): replace orbital metadata & attribute B
    app.open(Path::new("tests/Orca_gbw/raman-orca_rhf.out"));
    app.open(Path::new("tests/Orca_gbw/raman-orca_rhf-v6z.gbw"));
    assert!(app.props_win.attached_wf_path.is_some(), "v6z GBW must attach onto raman-orca_rhf.out");
    app.toggle_properties_window();
    let d2 = app.props_win.data.as_ref().unwrap();
    assert_eq!(d2.n_basis, Some(322), "attached wavefunction basis count must replace primary log's 43 BF");
    assert_eq!(d2.n_mos, Some(322), "attached wavefunction MO count must replace primary log's 43 MOs");
    assert!(d2.n_primitives.is_none(), "primary log primitive count must not mix with attached basis count");
    let wf_homo = app.fields.wavefunction.as_ref().unwrap().orbitals[4].energy_eh;
    assert!((d2.homo_eh.unwrap() - wf_homo).abs() < 1e-6, "frontier HOMO must match active attached wavefunction");
    let sum_csv = format_properties_csv(d2, PropsCsvTab::Summary, 0);
    assert!(
        sum_csv.contains("raman-orca_rhf-v6z.gbw"),
        "Summary CSV must attribute active attached wavefunction source: {sum_csv}"
    );
    assert!(sum_csv.contains("322 BF, 322 MOs"));

    // Attaching non-canonical .unso onto canonical .log must clear canonical HOMO/LUMO from primary .log
    app.open(Path::new("tests/Orca_gbw/orca_uno.log"));
    app.open(Path::new("tests/Orca_gbw/orca_uno.unso"));
    assert!(app.props_win.attached_wf_path.is_some());
    app.toggle_properties_window();
    let d_unso = app.props_win.data.as_ref().unwrap();
    assert!(d_unso.non_canonical_orbitals);
    assert!(d_unso.homo_eh.is_none() && d_unso.lumo_eh.is_none());

    // 3. Closing Properties while dragging the scrollbar must clear scrollbar.dragging
    app.open(Path::new("tests/gaussian_outputs/2-methyloxirane_Raman.out"));
    app.toggle_properties_window();
    app.props_win.win.size = (660, 180);
    assert!(app.props_scrollbar(660, 180, 1.0).is_some());
    app.props_win.scrollbar.dragging = true;
    assert!(app.handle_props_key_action(&Key::Character("p".into())));
    assert!(!app.props_win.want);
    assert!(
        !app.props_win.scrollbar.dragging,
        "closing Properties via P must reset scrollbar.dragging"
    );
    app.toggle_properties_window();
    assert!(app.props_win.want);
    app.props_win.scroll = 0;
    app.props_win.win.mouse = (655.0, 160.0);
    let _ = app.props_mouse_move();
    assert_eq!(
        app.props_win.scroll, 0,
        "pointer movement after reopening Properties must not drag scrollbar without button press"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn comment6_properties_restores_file_origin_coordinates_in_charges_and_csv() {
    use crate::io::export::{PropsCsvTab, format_properties_csv};
    use crate::io::properties::ChargeScheme;
    use std::path::Path;

    // raman-orca_rhf.gbw has non-zero center (`origin != [0, 0, 0]`) with O at (-2.093385, 0.796824, -0.264697) A
    let mut app = App::new();
    app.open(Path::new("tests/Orca_gbw/raman-orca_rhf.gbw"));
    assert!(
        app.mol.origin[0].abs() > 1.0,
        "fixture must have non-zero centering origin: {:?}",
        app.mol.origin
    );
    app.toggle_properties_window();
    let expected_o = [
        app.mol.atoms[0].p[0] + app.mol.origin[0],
        app.mol.atoms[0].p[1] + app.mol.origin[1],
        app.mol.atoms[0].p[2] + app.mol.origin[2],
    ];
    let d = app.props_win.data.as_mut().expect("GBW enriched properties");
    assert!(
        (d.atom_coords_ang[0][0] - expected_o[0]).abs() < 1e-5
            && (d.atom_coords_ang[0][1] - expected_o[1]).abs() < 1e-5
            && (d.atom_coords_ang[0][2] - expected_o[2]).abs() < 1e-5,
        "enriched atom_coords_ang must use file-origin coordinates {:?}, got {:?}",
        expected_o,
        d.atom_coords_ang[0]
    );
    d.charge_sets.push(ChargeScheme {
        name: "Mulliken".into(),
        charges: vec![-0.66, 0.33, 0.33],
        aux_label: None,
        aux_values: Vec::new(),
    });
    let csv = format_properties_csv(d, PropsCsvTab::Charges, 0);
    assert!(
        csv.contains(&format!("{:.6}", expected_o[0])),
        "Charges CSV must export file-origin X coordinate {:.6}, got:\n{csv}",
        expected_o[0]
    );
}

fn synthetic_iso_drag_grid() -> crate::chem::grid::ScalarGrid {
    let n = 16usize;
    let step = 0.4_f64;
    let half = (n as f64 - 1.0) * 0.5 * step;
    let mut data = Vec::with_capacity(n * n * n);
    for i in 0..n {
        let x = -half + i as f64 * step;
        for j in 0..n {
            let y = -half + j as f64 * step;
            for k in 0..n {
                let z = -half + k as f64 * step;
                let r2 = x * x + y * y + z * z;
                data.push((-0.25 * r2).exp() as f32);
            }
        }
    }
    crate::chem::grid::ScalarGrid::new(
        [-half, -half, -half],
        [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        [n, n, n],
        data,
        crate::chem::grid::FieldKind::Density,
        "synthetic-density".into(),
        false,
    )
}

#[test]
fn iso_drag_with_gpu_preview_rebuilds_once_on_release() {
    use crate::app::SurfaceDrag;

    let mut app = load_xyz("2\n\nH -0.37 0.0 0.0\nH 0.37 0.0 0.0\n");
    app.fields.add_grids(vec![synthetic_iso_drag_grid()]);
    let si = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .expect("create surface");
    app.fields.flush_surface_builds();

    app.test_force_gpu_preview = true;
    app.surf_win.win.size = (840, 620);
    let lay = app.surface_layout(840, 620, 1.0);
    let r = lay.iso_slider_r;
    let cy = (r.1 + r.3 / 2) as f32;
    let x_start = r.0 as f32 + 8.0;
    let x_end = (r.0 + r.2) as f32 - 8.0;

    let req_before = app.fields.surface_build_request_count();
    let gen_before = app.fields.surfaces[si].build_gen;
    let rev_before = app.fields.surface_rev;
    let iso_before = app.fields.surfaces[si].iso;

    app.surf_win.win.mouse = (x_start, cy);
    assert!(app.surface_mouse_down());
    assert_eq!(app.surf_win.drag, Some(SurfaceDrag::Iso));

    let mut last_iso = app.fields.surfaces[si].iso;
    for step in 1..=20 {
        let t = step as f32 / 20.0;
        let x = x_start + (x_end - x_start) * t;
        app.surf_win.win.mouse = (x, cy);
        assert!(app.surface_mouse_move());
        last_iso = app.fields.surfaces[si].iso;
    }

    assert_ne!(
        last_iso, iso_before,
        "dragging iso slider should update Surface::iso immediately"
    );
    assert_eq!(
        app.fields.surface_build_request_count(),
        req_before,
        "GPU-previewed iso drag must not enqueue CPU rebuilds while dragging"
    );
    assert_eq!(
        app.fields.surfaces[si].build_gen, gen_before,
        "GPU-previewed iso drag must not bump build_gen while dragging"
    );
    assert_eq!(
        app.fields.surface_rev, rev_before,
        "GPU-previewed iso drag must not bump surface_rev while dragging"
    );
    assert!(!app.fields.has_pending_surface_builds());

    assert!(app.surface_mouse_up());
    assert!(app.surf_win.drag.is_none());
    assert_eq!(
        app.fields.surface_build_request_count() - req_before,
        1,
        "releasing GPU-previewed iso drag must enqueue exactly one rebuild"
    );
    assert_eq!(
        app.fields.surfaces[si].build_gen - gen_before,
        1,
        "releasing GPU-previewed iso drag must bump build_gen once"
    );

    app.fields.flush_surface_builds();
    assert!((app.fields.surfaces[si].iso - last_iso).abs() < 1e-6);
    assert!(!app.fields.surfaces[si].meshes.is_empty());
}

#[test]
fn iso_drag_on_cpu_enqueues_latest_wins_without_duplicate_release_rebuild() {
    use crate::app::SurfaceDrag;

    let mut app = load_xyz("2\n\nH -0.37 0.0 0.0\nH 0.37 0.0 0.0\n");
    app.fields.add_grids(vec![synthetic_iso_drag_grid()]);
    let _si = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .expect("create surface");
    app.fields.flush_surface_builds();

    app.test_force_gpu_preview = false;
    app.surf_win.win.size = (840, 620);
    let lay = app.surface_layout(840, 620, 1.0);
    let r = lay.iso_slider_r;
    let cy = (r.1 + r.3 / 2) as f32;
    let x_start = r.0 as f32 + 8.0;
    let x_end = (r.0 + r.2) as f32 - 8.0;

    let req_before = app.fields.surface_build_request_count();
    app.surf_win.win.mouse = (x_start, cy);
    assert!(app.surface_mouse_down());
    assert_eq!(app.surf_win.drag, Some(SurfaceDrag::Iso));

    for step in 1..=20 {
        let t = step as f32 / 20.0;
        let x = x_start + (x_end - x_start) * t;
        app.surf_win.win.mouse = (x, cy);
        assert!(app.surface_mouse_move());
    }

    let req_after_moves = app.fields.surface_build_request_count();
    assert_eq!(
        req_after_moves - req_before,
        21,
        "CPU iso drag should enqueue latest-wins requests on press and each move"
    );

    assert!(app.surface_mouse_up());
    assert_eq!(
        app.fields.surface_build_request_count(),
        req_after_moves,
        "CPU iso drag release must not enqueue a duplicate rebuild"
    );
    app.fields.flush_surface_builds();
}

#[test]
fn iso_drag_pending_rebuild_flushes_on_lock_and_remaps_on_remove() {
    use crate::app::SurfaceDrag;

    let mut app = load_xyz("2\n\nH -0.37 0.0 0.0\nH 0.37 0.0 0.0\n");
    app.fields
        .add_grids(vec![synthetic_iso_drag_grid(), synthetic_iso_drag_grid()]);
    let _s0 = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .expect("surface 0");
    let s1 = app
        .fields
        .create_surface_for_field(1, app.mol.origin)
        .expect("surface 1");
    app.fields.flush_surface_builds();

    app.test_force_gpu_preview = true;
    app.surf_win.win.size = (840, 620);
    let lay = app.surface_layout(840, 620, 1.0);
    let r = lay.iso_slider_r;
    let cy = (r.1 + r.3 / 2) as f32;
    let x = r.0 as f32 + (r.2 as f32 * 0.6);

    // Locking mid-drag must flush pending_iso_rebuild exactly once.
    app.fields.selected_surface = Some(s1);
    let req_before = app.fields.surface_build_request_count();
    app.surf_win.win.mouse = (x, cy);
    assert!(app.surface_mouse_down());
    assert_eq!(app.surf_win.drag, Some(SurfaceDrag::Iso));
    assert_eq!(app.fields.pending_iso_rebuild, Some(s1));
    assert!(app.trigger_surface_toolbar(6));
    assert!(app.surf_win.drag.is_none());
    assert_eq!(app.fields.pending_iso_rebuild, None);
    assert_eq!(app.fields.surface_build_request_count() - req_before, 1);
    app.fields.flush_surface_builds();

    // Remap/clear on remove_surface, remove_field, and clear.
    app.fields.stage_iso_drag(1, 0.2);
    app.fields.remove_surface(0);
    assert_eq!(app.fields.pending_iso_rebuild, Some(0));
    app.fields.remove_surface(0);
    assert_eq!(app.fields.pending_iso_rebuild, None);

    let s0 = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .expect("surface for field 0");
    let s1 = app
        .fields
        .create_surface_for_field(1, app.mol.origin)
        .expect("surface for field 1");
    app.fields.flush_surface_builds();
    app.fields.stage_iso_drag(s1, 0.25);
    assert!(app.fields.remove_field(0).is_some());
    assert_eq!(app.fields.pending_iso_rebuild, Some(s0));
    assert!(app.fields.remove_field(0).is_some());
    assert_eq!(app.fields.pending_iso_rebuild, None);

    app.fields.add_grids(vec![synthetic_iso_drag_grid()]);
    let sc = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .expect("surface to clear");
    app.fields.flush_surface_builds();
    app.fields.stage_iso_drag(sc, 0.3);
    app.fields.clear();
    assert_eq!(app.fields.pending_iso_rebuild, None);
}

fn synthetic_h2_wavefunction() -> crate::chem::basis::Wavefunction {
    use crate::chem::basis::{Orbital, OrbitalOccupationKind, Shell, ShellConvention, Spin, Wavefunction};
    use crate::chem::grid::ANG_TO_BOHR;
    use crate::chem::Atom;

    let coords_ang = [[-0.37_f64, 0.0, 0.0], [0.37_f64, 0.0, 0.0]];
    let coords_bohr: Vec<[f64; 3]> = coords_ang
        .iter()
        .map(|p| [p[0] * ANG_TO_BOHR, p[1] * ANG_TO_BOHR, p[2] * ANG_TO_BOHR])
        .collect();
    let atoms: Vec<Atom> = coords_ang
        .iter()
        .map(|p| Atom {
            s: "H".to_string(),
            p: [p[0] as f32, p[1] as f32, p[2] as f32],
        })
        .collect();
    let shells: Vec<Shell> = coords_bohr
        .iter()
        .map(|&c| {
            Shell::new(
                c,
                0,
                true,
                ShellConvention::Fchk,
                vec![3.42525091, 0.62391373, 0.16885540],
                &[0.15432897, 0.53532814, 0.44463454],
                true,
                true,
            )
        })
        .collect();
    Wavefunction {
        atoms,
        coords_bohr,
        nuclear_charges: vec![1.0, 1.0],
        shells,
        nbf: 2,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vec![Orbital {
            index_1based: 1,
            energy_eh: -0.58,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: "sg".to_string(),
            coefs: vec![0.5489, 0.5489],
        }],
        densities: Vec::new(),
    }
}

#[test]
fn job_completion_does_not_require_periodic_wakeups() {
    use crate::app::fields::DensityOption;
    use crate::chem::orbital_eval::GridQuality;
    use std::time::{Duration, Instant};

    let mut app = load_xyz("2\n\nH -0.37 0.0 0.0\nH 0.37 0.0 0.0\n");
    assert!(
        app.job_wake_deadline().is_none(),
        "idle app must not schedule periodic job wakeups"
    );

    app.fields.set_wavefunction(synthetic_h2_wavefunction());
    app.fields.grid_quality = GridQuality::Medium;
    assert!(app
        .fields
        .request_density(DensityOption::TotalOrbital, true, app.mol.origin));
    assert!(app.fields.active_job.is_some());
    assert!(
        app.job_wake_deadline().is_none(),
        "active compute job must rely on EventLoopProxy wakeups, not periodic timers"
    );

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut done_msg = None;
    while Instant::now() < deadline {
        if let Some(msg) = app.fields.poll_job(app.mol.origin) {
            done_msg = Some(msg);
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(done_msg.is_some(), "compute job should complete");
    assert!(app.fields.active_job.is_none());
    assert!(!app.fields.grids.is_empty());

    // Verify a pending surface build also requires no periodic timer wakeup.
    let grid = synthetic_iso_drag_grid();
    app.fields.add_grids(vec![grid]);
    let surf_idx = app
        .fields
        .create_surface_for_field(app.fields.grids.len() - 1, app.mol.origin)
        .expect("create surface");
    app.fields.rebuild_surface(surf_idx, app.mol.origin);
    assert!(
        app.job_wake_deadline().is_none(),
        "pending surface build must rely on EventLoopProxy wakeups, not periodic timers"
    );

    let surf_deadline = Instant::now() + Duration::from_secs(10);
    while app.fields.has_pending_surface_builds() && Instant::now() < surf_deadline {
        let _ = app.fields.poll_surface_builds();
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(
        !app.fields.has_pending_surface_builds(),
        "surface build should complete and drain"
    );
    assert!(
        !app.fields.surfaces[surf_idx].meshes.is_empty(),
        "surface build should install extracted meshes"
    );
}

#[test]
fn waker_progress_throttle_allows_first_and_enforces_100ms_interval() {
    use crate::app::events::try_claim_progress_slot;
    use crate::chem::orbital_eval::EvalControl;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};

    let last = AtomicU64::new(0);
    // Very first progress update at elapsed 0 ms must not be suppressed.
    assert!(try_claim_progress_slot(&last, 0));
    assert!(!try_claim_progress_slot(&last, 0));
    assert!(!try_claim_progress_slot(&last, 1));
    assert!(!try_claim_progress_slot(&last, 50));
    assert!(!try_claim_progress_slot(&last, 99));
    assert!(try_claim_progress_slot(&last, 100));
    assert!(!try_claim_progress_slot(&last, 150));
    assert!(!try_claim_progress_slot(&last, 199));
    assert!(try_claim_progress_slot(&last, 200));
    assert!(try_claim_progress_slot(&last, 500));
    assert!(!try_claim_progress_slot(&last, 599));
    assert!(try_claim_progress_slot(&last, 600));

    // Concurrent claimants at the same boundary: exactly one wins.
    let shared = Arc::new(AtomicU64::new(0));
    assert!(try_claim_progress_slot(&shared, 0));
    let barrier = Arc::new(Barrier::new(8));
    let wins = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let shared = Arc::clone(&shared);
        let barrier = Arc::clone(&barrier);
        let wins = Arc::clone(&wins);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            if try_claim_progress_slot(&shared, 100) {
                wins.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(wins.load(Ordering::Relaxed), 1);

    // EvalControl::on_progress fires only when progress actually changes/advances.
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let ctrl = EvalControl {
        on_progress: Some(Arc::new(move || {
            calls_cb.fetch_add(1, Ordering::Relaxed);
        })),
        ..EvalControl::default()
    };
    ctrl.advance_progress(100);
    ctrl.advance_progress(100);
    ctrl.advance_progress(50);
    ctrl.advance_progress(250);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    ctrl.set_progress(25, 100);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    ctrl.set_progress(50, 100);
    assert_eq!(calls.load(Ordering::Relaxed), 3);
}

#[test]
fn surface_build_installed_inside_poll_job_still_requests_redraw() {
    use crate::app::fields::ActiveJob;
    use crate::chem::orbital_eval::EvalControl;
    use std::sync::mpsc;

    let mut app = load_xyz("2\n\nH -0.37 0.0 0.0\nH 0.37 0.0 0.0\n");
    app.fields.add_grids(vec![synthetic_iso_drag_grid()]);
    let surf_idx = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .expect("create surface");
    app.fields.wait_surface_builder_idle();

    // Keep sender alive so active_job.rx.try_recv() returns Empty, reproducing the race where a
    // surface build completes after the caller's initial poll_surface_builds() and is drained
    // inside poll_job() while the active compute job is still running.
    let (_tx, rx) = mpsc::channel();
    app.fields.active_job = Some(ActiveJob {
        wf_gen: app.fields.wf_gen,
        label: "pending".into(),
        ctrl: EvalControl::default(),
        rx,
        auto: false,
        auto_surface_id: None,
        esp_surface_id: None,
        handle: None,
    });

    assert!(app.fields.poll_job(app.mol.origin).is_none());
    assert!(
        !app.fields.has_pending_surface_builds(),
        "poll_job drained the completed surface build"
    );
    assert!(
        !app.fields.surfaces[surf_idx].meshes.is_empty(),
        "poll_job installed the extracted mesh"
    );
    assert!(
        app.poll_compute_and_surfaces(),
        "event loop poll must still request a full redraw after poll_job installed a surface"
    );
    assert!(
        !app.poll_compute_and_surfaces(),
        "redraw-needed flag must clear after being consumed"
    );

    // Same race when a queued SurfaceBuilt event runs after poll_job drained the completed queue.
    app.fields.rebuild_surface(surf_idx, app.mol.origin);
    app.fields.wait_surface_builder_idle();
    assert!(app.fields.poll_job(app.mol.origin).is_none());
    assert!(
        app.fields.poll_surface_builds() || app.fields.take_surface_redraw(),
        "SurfaceBuilt handler must still observe the surface installed inside poll_job"
    );
    assert!(
        !(app.fields.poll_surface_builds() || app.fields.take_surface_redraw()),
        "SurfaceBuilt redraw flag must clear after being consumed"
    );
}

#[test]
fn esp_stale_when_no_compute_device() {
    use crate::app::compute_slot::ComputeSlot;
    use crate::render::{Buffers, Canvas};
    use std::time::{Duration, Instant};

    let mut app = load_xyz("2\n\nH -0.37 0.0 0.0\nH 0.37 0.0 0.0\n");
    app.fields.compute = ComputeSlot::new_unavailable("no GPU device");
    assert!(!app.fields.compute.is_ready());
    app.fields.set_wavefunction(synthetic_h2_wavefunction());
    assert!(app.fields.can_compute_wavefunction_esp());

    app.fields.add_grids(vec![synthetic_iso_drag_grid()]);
    let si = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .expect("create surface");
    app.fields.flush_surface_builds();

    // Simulate computed ESP already applied with a saved range.
    let saved_min = -0.055_f32;
    let saved_max = 0.055_f32;
    app.fields.surfaces[si].mapped_computed_esp = true;
    app.fields.surfaces[si].appearance.map_min = saved_min;
    app.fields.surfaces[si].appearance.map_max = saved_max;
    app.fields.surfaces[si].esp_stale = false;
    assert!(!app.show_recompute_esp_button());

    // Change iso with slot Unavailable -> esp_stale = true, no job started, old range kept.
    app.fields.surfaces[si].iso = 0.45;
    app.fields.rebuild_surface(si, app.mol.origin);
    app.fields.flush_surface_builds();
    assert!(app.fields.surfaces[si].esp_stale);
    assert!(!app.fields.surfaces[si].mapped_computed_esp);
    assert!(app.fields.surfaces[si].meshes.iter().all(|m| m.val.is_empty()));
    assert_eq!(app.fields.surfaces[si].appearance.map_min, saved_min);
    assert_eq!(app.fields.surfaces[si].appearance.map_max, saved_max);
    assert!(app.fields.active_job.is_none());
    assert!(app.fields.background_job.is_none());
    assert!(app.show_recompute_esp_button());

    // Inspect toolbar button, exact tooltip copy, geometry, and rendered pixels.
    app.surf_win.win.size = (840, 620);
    let lay = app.surface_layout(840, 620, 1.0);
    let btns = app.surface_toolbar_buttons(&lay);
    let idx = btns
        .iter()
        .position(|b| b.label == "Recompute ESP")
        .expect("Recompute ESP button should be present when esp_stale is true");
    assert!(btns[idx].enabled);
    assert_eq!(btns[idx].tooltip.title, "Recompute ESP");
    assert_eq!(btns[idx].tooltip.shortcut, "");
    assert_eq!(
        btns[idx].tooltip.desc,
        "ESP colouring needs recomputing after the isovalue change."
    );
    assert_eq!(btns[idx].rect.3, 22);
    assert!(btns[idx].rect.1 >= lay.unit_r[0].1 + lay.unit_r[0].3);
    assert!(btns[idx].rect.1 + btns[idx].rect.3 <= lay.right_r.1 + lay.right_r.3);

    // Paint surfaces window and ensure button draws non-white pixels in its rect.
    let (w, h) = app.surf_win.win.size;
    let mut px = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();
    let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
    app.paint_surfaces(&mut canvas, 1.0);
    let r = btns[idx].rect;
    let mut non_white = 0usize;
    for y in r.1..(r.1 + r.3) {
        for x in r.0..(r.0 + r.2) {
            if px[(y * w + x) as usize] != 0xffffff {
                non_white += 1;
            }
        }
    }
    assert!(non_white > 50, "expected Recompute ESP button to render visibly");

    // Tab focus cycling reaches Recompute ESP and shows its tooltip immediately.
    let mask = app.surface_toolbar_enabled_mask();
    assert!(mask.get(idx).copied().unwrap_or(false));
    app.surf_win.win.btn_focus = None;
    let mut reached = false;
    for _ in 0..mask.len() {
        assert!(app.surf_win.win.step_toolbar_focus_enabled(&mask, 1));
        if app.surf_win.win.btn_focus == Some(idx) {
            reached = true;
            break;
        }
    }
    assert!(reached, "Tab focus must cycle onto Recompute ESP button");
    let now = Instant::now();
    assert_eq!(
        app.surf_win.win.tooltip.render_state_at(now).map(|(row, _)| row),
        Some(idx),
        "Tab focus must bypass the 450 ms delay and start fading in Recompute ESP tooltip immediately"
    );
    assert_eq!(
        app.surf_win
            .win
            .tooltip
            .render_state_at(now + crate::ui::tooltip::TOOLTIP_FADE_IN)
            .map(|(row, op)| (row, op > 0.99)),
        Some((idx, true)),
        "Recompute ESP tooltip must reach full opacity after the 120 ms fade-in"
    );

    // Shift+Tab cycles away and back cleanly.
    assert!(app.surf_win.win.step_toolbar_focus_enabled(&mask, -1));
    assert_ne!(app.surf_win.win.btn_focus, Some(idx));
    assert!(app.surf_win.win.step_toolbar_focus_enabled(&mask, 1));
    assert_eq!(app.surf_win.win.btn_focus, Some(idx));

    // Enter activation starts a user ESP job, clears esp_stale, focus, and tooltip.
    assert!(app.trigger_surface_toolbar(idx));
    assert!(!app.fields.surfaces[si].esp_stale);
    assert!(!app.show_recompute_esp_button());
    assert!(app.surf_win.win.btn_focus.is_none());
    assert!(app.surf_win.win.tooltip.render_state_at(Instant::now()).is_none());
    assert!(app.fields.active_job.as_ref().is_some_and(|j| !j.auto));
    let deadline = Instant::now() + Duration::from_secs(180);
    let mut done = None;
    while Instant::now() < deadline {
        if let Some(m) = app.fields.poll_job(app.mol.origin) {
            done = Some(m);
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(done.as_deref(), Some("Mapped computed ESP onto surface"));
    assert!(app.fields.surfaces[si].mapped_computed_esp);
    assert!(!app.fields.surfaces[si].esp_stale);
    assert!(
        !app.fields.surfaces[si].meshes.is_empty()
            && app.fields.surfaces[si]
                .meshes
                .iter()
                .all(|m| !m.pos.is_empty() && m.val.len() == m.pos.len())
    );

    // Mouse click on Recompute ESP also starts a user ESP job after another iso change.
    app.fields.surfaces[si].iso = 0.55;
    app.fields.rebuild_surface(si, app.mol.origin);
    app.fields.flush_surface_builds();
    assert!(app.fields.surfaces[si].esp_stale);
    let btns2 = app.surface_toolbar_buttons(&lay);
    let br = btns2[idx].rect;
    app.surf_win.win.mouse = ((br.0 + br.2 / 2) as f32, (br.1 + br.3 / 2) as f32);
    assert!(app.surface_mouse_down());
    assert!(!app.fields.surfaces[si].esp_stale);
    assert!(app.fields.active_job.as_ref().is_some_and(|j| !j.auto));

    // Iso rebuild installing while that user (!auto) vertex-ESP job is in flight on an Unavailable
    // slot must NOT cancel the user job and must restore esp_stale = true so Recompute ESP stays
    // available after the stale job result is discarded.
    let user_esp_ctrl = app.fields.active_job.as_ref().unwrap().ctrl.clone();
    let surf_id = app.fields.surfaces[si].id;
    assert_eq!(
        app.fields.active_job.as_ref().unwrap().esp_surface_id,
        Some(surf_id)
    );
    app.fields.surfaces[si].iso = 0.65;
    app.fields.rebuild_surface(si, app.mol.origin);
    app.fields.flush_surface_builds();
    assert!(
        !user_esp_ctrl.is_cancelled(),
        "iso rebuild must never cancel an in-flight user vertex-ESP job"
    );
    assert!(
        app.fields.surfaces[si].esp_stale,
        "iso rebuild during user vertex-ESP job on Unavailable slot must restore esp_stale = true"
    );
    assert!(app.show_recompute_esp_button());
    let deadline2 = Instant::now() + Duration::from_secs(180);
    while Instant::now() < deadline2 {
        if app.fields.poll_job(app.mol.origin).is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(
        !app.fields.surfaces[si].mapped_computed_esp,
        "stale user vertex-ESP result must be discarded after iso rebuild"
    );
    assert!(
        app.fields.surfaces[si].esp_stale,
        "esp_stale must remain true after discarded user vertex-ESP job finishes"
    );
    assert!(app.show_recompute_esp_button());
}

#[test]
fn render_window_compute_section_controls() {
    use crate::app::render_view::RenderAction;
    use crate::app::settings::{write_compute_marker_at, ComputePreference, Settings};
    use crate::app::RenderTab;
    use crate::chem::screening::ScreeningAccuracy;
    use crate::render::{Buffers, Canvas};
    use crate::ui::px;
    use std::time::Instant;

    let tmp = std::env::temp_dir().join(format!(
        "cmdview-render-compute-ui-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let lock_path = tmp.join("compute-init.lock");
    let settings_path = tmp.join("settings.ini");

    let mut app = App::new();
    app.test_compute_marker_path = Some(lock_path.clone());
    app.test_settings_path = Some(settings_path.clone());
    app.render_win.want = true;
    app.render_win.tab = RenderTab::Compute;
    app.render_win.win.size = (520, 560);

    // Check layout geometry at 1x and 2x DPI: zero overlap, in bounds, uniform 22*scale height.
    for &(w, h, scale) in &[(520i32, 560i32, 1.0f32), (1040, 1120, 2.0)] {
        let lay = app.render_layout(w, h, scale);
        let pad = px(12, scale);
        let expected_h = px(22, scale);
        for (i, a) in lay.controls.iter().enumerate() {
            assert!(a.rect.0 >= pad, "control {} left out of bounds: {:?}", a.label, a.rect);
            assert!(a.rect.1 >= pad, "control {} top out of bounds: {:?}", a.label, a.rect);
            assert!(
                a.rect.0 + a.rect.2 <= w - pad,
                "control {} right out of bounds: {:?} (w={w})",
                a.label,
                a.rect
            );
            assert!(
                a.rect.1 + a.rect.3 <= h - pad,
                "control {} bottom out of bounds: {:?} (h={h})",
                a.label,
                a.rect
            );
            assert_eq!(a.rect.3, expected_h, "control {} height mismatch", a.label);
            for b in &lay.controls[i + 1..] {
                let overlap_x = a.rect.0 < b.rect.0 + b.rect.2 && b.rect.0 < a.rect.0 + a.rect.2;
                let overlap_y = a.rect.1 < b.rect.1 + b.rect.3 && b.rect.1 < a.rect.1 + a.rect.3;
                assert!(
                    !(overlap_x && overlap_y),
                    "controls {:?} ({:?}) and {:?} ({:?}) overlap at scale={scale}",
                    a.label,
                    a.rect,
                    b.label,
                    b.rect
                );
            }
        }
        let mut px_buf = vec![0xffffffu32; (w * h) as usize];
        let mut buf = Buffers::default();
        let mut canvas = Canvas { px: &mut px_buf, buf: &mut buf, w, h };
        app.paint_render_window(&mut canvas, scale);
    }

    let click_action = |app: &mut App, action: RenderAction| {
        let lay = app.render_layout(520, 560, 1.0);
        let ctrl = lay
            .controls
            .iter()
            .find(|c| c.action == action)
            .unwrap_or_else(|| panic!("missing control for action {action:?}"));
        assert!(ctrl.enabled, "control for {action:?} should be enabled");
        app.render_win.win.mouse = (
            (ctrl.rect.0 + ctrl.rect.2 / 2) as f32,
            (ctrl.rect.1 + ctrl.rect.3 / 2) as f32,
        );
        assert!(app.render_mouse_down());
    };

    // Exact tooltip specs for all Compute controls.
    {
        let lay = app.render_layout(520, 560, 1.0);
        let find = |action: RenderAction| {
            lay.controls
                .iter()
                .find(|c| c.action == action)
                .unwrap_or_else(|| panic!("missing control {action:?}"))
        };
        assert_eq!(
            find(RenderAction::SetCompute(ComputePreference::Auto)).label,
            "Auto (CPU + GPU)"
        );
        for pref in [ComputePreference::Auto, ComputePreference::Gpu, ComputePreference::Cpu] {
            let c = find(RenderAction::SetCompute(pref));
            assert_eq!(c.tooltip.title, "Compute device");
            assert_eq!(
                c.tooltip.desc,
                "Where surface fields (ESP, densities, orbitals) are calculated. Auto uses a hardware GPU when available."
            );
        }
        for action in [
            RenderAction::StepCpuThreads(-1),
            RenderAction::StepCpuThreads(1),
            RenderAction::SetCpuThreadsAuto,
        ] {
            let c = find(action);
            assert_eq!(c.tooltip.title, "CPU threads");
            assert_eq!(
                c.tooltip.desc,
                "Maximum CPU threads used when calculating on the CPU. Auto uses half of available CPUs so other tasks stay responsive."
            );
        }
        for acc in [
            ScreeningAccuracy::Exact,
            ScreeningAccuracy::Standard,
            ScreeningAccuracy::Fast,
        ] {
            let c = find(RenderAction::SetScreening(acc));
            assert_eq!(c.tooltip.title, "Screening accuracy");
            assert_eq!(
                c.tooltip.desc,
                "Controls how aggressively negligible contributions are skipped. Exact skips only exact zeros; Fast is quickest within the validation tolerance."
            );
        }
        let reset = find(RenderAction::ResetGpuCompute);
        assert!(!reset.enabled, "Reset GPU compute must be disabled without lock");
        assert_eq!(reset.tooltip.title, "Reset GPU compute");
        assert_eq!(
            reset.tooltip.desc,
            "Clears the record of a previous GPU compute crash so the GPU is tried again."
        );

        // Hovering the disabled Reset GPU compute button still displays its tooltip.
        app.render_win.win.mouse = (
            (reset.rect.0 + reset.rect.2 / 2) as f32,
            (reset.rect.1 + reset.rect.3 / 2) as f32,
        );
        let btns = App::render_toolbar_buttons(&lay);
        let reset_idx = lay
            .controls
            .iter()
            .position(|c| c.action == RenderAction::ResetGpuCompute)
            .unwrap();
        let t0 = Instant::now();
        app.render_win.win.update_toolbar_hover_at(&btns, t0);
        assert_eq!(app.render_win.win.btn_hover, Some(reset_idx));
        app.render_win
            .win
            .tooltip
            .tick_at(t0 + std::time::Duration::from_millis(500));
        assert_eq!(app.render_win.win.tooltip.active_row(), Some(reset_idx));
    }

    // All enabled controls are Tab-focusable and disabled Reset is skipped.
    {
        let lay = app.render_layout(520, 560, 1.0);
        let mask: Vec<bool> = lay.controls.iter().map(|c| c.enabled).collect();
        let enabled_indices: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &e)| e.then_some(i))
            .collect();
        let reset_idx = lay
            .controls
            .iter()
            .position(|c| c.action == RenderAction::ResetGpuCompute)
            .unwrap();
        app.render_win.win.btn_focus = None;
        let mut visited = Vec::new();
        for _ in 0..enabled_indices.len() {
            assert!(app.render_win.win.step_toolbar_focus_enabled(&mask, 1));
            let f = app.render_win.win.btn_focus.unwrap();
            assert_ne!(f, reset_idx, "disabled Reset must be skipped by Tab");
            visited.push(f);
        }
        assert_eq!(visited, enabled_indices);
    }

    // Clicking CPU sets settings.compute (and compute_pref) and persists to settings_path.
    click_action(&mut app, RenderAction::SetCompute(ComputePreference::Cpu));
    assert_eq!(app.settings.compute, ComputePreference::Cpu);
    assert_eq!(app.compute_pref, ComputePreference::Cpu);
    if cfg!(feature = "gpu") {
        assert!(app.fields.compute.status_text().contains("user selected CPU"));
    } else {
        assert!(app.fields.compute.status_text().contains("built without GPU support"));
    }
    let saved = Settings::load_from(&settings_path);
    assert_eq!(saved.compute, ComputePreference::Cpu);

    // CPU-threads stepper increments from Auto (0) -> 1, decrements back to 0 (or Auto resets).
    assert_eq!(app.settings.cpu_threads, 0);
    click_action(&mut app, RenderAction::StepCpuThreads(1));
    assert_eq!(app.settings.cpu_threads, 1);
    assert_eq!(Settings::load_from(&settings_path).cpu_threads, 1);
    click_action(&mut app, RenderAction::StepCpuThreads(-1));
    assert_eq!(app.settings.cpu_threads, 0);
    assert_eq!(Settings::load_from(&settings_path).cpu_threads, 0);
    click_action(&mut app, RenderAction::StepCpuThreads(1));
    assert_eq!(app.settings.cpu_threads, 1);
    click_action(&mut app, RenderAction::SetCpuThreadsAuto);
    assert_eq!(app.settings.cpu_threads, 0);

    // Screening buttons update and save settings.screening.
    click_action(&mut app, RenderAction::SetScreening(ScreeningAccuracy::Fast));
    assert_eq!(app.settings.screening, ScreeningAccuracy::Fast);
    assert_eq!(Settings::load_from(&settings_path).screening, ScreeningAccuracy::Fast);
    click_action(&mut app, RenderAction::SetScreening(ScreeningAccuracy::Exact));
    assert_eq!(app.settings.screening, ScreeningAccuracy::Exact);
    assert_eq!(Settings::load_from(&settings_path).screening, ScreeningAccuracy::Exact);

    // SaveDefaults / ResetDefaults preserve compute, cpu_threads, and screening.
    click_action(&mut app, RenderAction::StepCpuThreads(1));
    click_action(&mut app, RenderAction::SaveDefaults);
    let saved_after_defaults = Settings::load_from(&settings_path);
    assert_eq!(saved_after_defaults.compute, ComputePreference::Cpu);
    assert_eq!(saved_after_defaults.cpu_threads, 1);
    assert_eq!(saved_after_defaults.screening, ScreeningAccuracy::Exact);
    click_action(&mut app, RenderAction::ResetDefaults);
    assert_eq!(app.settings.compute, ComputePreference::Cpu);
    assert_eq!(app.settings.cpu_threads, 1);
    assert_eq!(app.settings.screening, ScreeningAccuracy::Exact);

    // With a test lock file present, Reset GPU compute becomes enabled, is Tab-focusable,
    // removes the lock file, clears compute_crash_locked, and refreshes compute source.
    write_compute_marker_at(&lock_path);
    app.compute_pref = ComputePreference::Auto;
    app.settings.compute = ComputePreference::Auto;
    app.compute_crash_locked = true;
    app.refresh_compute_source();
    if cfg!(feature = "gpu") {
        assert!(app
            .fields
            .compute
            .status_text()
            .contains("previous GPU compute crash"));
    } else {
        assert!(app
            .fields
            .compute
            .status_text()
            .contains("built without GPU support"));
    }

    {
        let lay = app.render_layout(520, 560, 1.0);
        let mask: Vec<bool> = lay.controls.iter().map(|c| c.enabled).collect();
        let reset_idx = lay
            .controls
            .iter()
            .position(|c| c.action == RenderAction::ResetGpuCompute)
            .unwrap();
        assert!(mask[reset_idx], "Reset GPU compute must be enabled with lock present");
        app.render_win.win.btn_focus = None;
        let mut saw_reset = false;
        for _ in 0..lay.controls.len() {
            if app.render_win.win.step_toolbar_focus_enabled(&mask, 1)
                && app.render_win.win.btn_focus == Some(reset_idx)
            {
                saw_reset = true;
                break;
            }
        }
        assert!(saw_reset, "enabled Reset GPU compute must be Tab-focusable");
    }

    click_action(&mut app, RenderAction::ResetGpuCompute);
    assert!(!lock_path.exists(), "clicking Reset must delete the lock file");
    assert!(!app.compute_crash_locked);
    assert!(!app
        .fields
        .compute
        .status_text()
        .contains("previous GPU compute crash"));
    {
        let lay = app.render_layout(520, 560, 1.0);
        let reset = lay
            .controls
            .iter()
            .find(|c| c.action == RenderAction::ResetGpuCompute)
            .unwrap();
        assert!(!reset.enabled, "Reset GPU compute must be disabled after clearing lock");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn reset_gpu_compute_failure_preserves_crash_lock() {
    use crate::app::render_view::RenderAction;
    use crate::app::settings::{reset_gpu_compute_at, try_clear_compute_marker_at, ComputePreference};
    use crate::app::RenderTab;

    let tmp = std::env::temp_dir().join(format!(
        "cmdview-reset-lock-fail-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    // Place a directory at the lock path so std::fs::remove_file deterministically fails.
    let lock_path = tmp.join("compute-init.lock");
    std::fs::create_dir_all(&lock_path).unwrap();
    let settings_path = tmp.join("settings.ini");

    assert!(reset_gpu_compute_at(None).is_ok());
    assert!(try_clear_compute_marker_at(&tmp.join("missing.lock")).is_ok());

    let mut app = App::new();
    app.test_compute_marker_path = Some(lock_path.clone());
    app.test_settings_path = Some(settings_path);
    app.compute_pref = ComputePreference::Auto;
    app.settings.compute = ComputePreference::Auto;
    app.compute_crash_locked = true;
    app.refresh_compute_source();
    assert!(!app.fields.compute.is_ready(), "crash-locked app must stay on CPU");
    app.render_win.want = true;
    app.render_win.tab = RenderTab::Compute;
    app.render_win.win.size = (520, 560);

    let lay = app.render_layout(520, 560, 1.0);
    let ctrl = lay
        .controls
        .iter()
        .find(|c| c.action == RenderAction::ResetGpuCompute)
        .expect("missing Reset GPU compute button");
    assert!(ctrl.enabled);
    app.render_win.win.mouse = (
        (ctrl.rect.0 + ctrl.rect.2 / 2) as f32,
        (ctrl.rect.1 + ctrl.rect.3 / 2) as f32,
    );
    assert!(app.render_mouse_down());

    assert!(lock_path.exists(), "failed remove_file must leave lock path intact");
    assert!(app.compute_crash_locked, "failed reset must keep compute_crash_locked true");
    assert!(
        app.message.contains("Failed to remove GPU compute crash lock"),
        "expected failure message, got {:?}",
        app.message
    );
    assert!(!app.fields.compute.is_ready(), "compute must remain on CPU after failed reset");
    if cfg!(feature = "gpu") {
        assert!(app
            .fields
            .compute
            .status_text()
            .contains("previous GPU compute crash"));
    }
    let lay_after = app.render_layout(520, 560, 1.0);
    let reset_after = lay_after
        .controls
        .iter()
        .find(|c| c.action == RenderAction::ResetGpuCompute)
        .expect("missing Reset GPU compute button after failed reset");
    assert!(
        reset_after.enabled,
        "Reset GPU compute must remain enabled after failed deletion"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn compute_settings_propagate_into_eval_control_and_jobs() {
    use crate::app::render_view::RenderAction;
    use crate::app::settings::ComputePreference;
    use crate::app::RenderTab;
    use crate::chem::basis::{Orbital, OrbitalOccupationKind, Shell, ShellConvention, Spin, Wavefunction};
    use crate::chem::screening::ScreeningAccuracy;
    use crate::chem::Atom;

    let tmp = std::env::temp_dir().join(format!(
        "cmdview-eval-ctrl-settings-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let settings_path = tmp.join("settings.ini");
    let lock_path = tmp.join("compute-init.lock");

    let mut app = App::new();
    app.test_settings_path = Some(settings_path);
    app.test_compute_marker_path = Some(lock_path);
    app.compute_pref = ComputePreference::Cpu;
    app.settings.compute = ComputePreference::Cpu;
    app.settings.cpu_threads = 2;
    app.settings.screening = ScreeningAccuracy::Fast;
    app.refresh_compute_source();
    app.render_win.want = true;
    app.render_win.tab = RenderTab::Compute;
    app.render_win.win.size = (520, 560);

    let click_action = |app: &mut App, action: RenderAction| {
        let lay = app.render_layout(520, 560, 1.0);
        let ctrl = lay
            .controls
            .iter()
            .find(|c| c.action == action)
            .unwrap_or_else(|| panic!("missing control for action {action:?}"));
        assert!(ctrl.enabled, "control for {action:?} should be enabled");
        app.render_win.win.mouse = (
            (ctrl.rect.0 + ctrl.rect.2 / 2) as f32,
            (ctrl.rect.1 + ctrl.rect.3 / 2) as f32,
        );
        assert!(app.render_mouse_down());
    };

    assert_eq!(app.fields.cpu_threads, 2);
    assert_eq!(app.fields.screening, ScreeningAccuracy::Fast);
    let ctrl0 = app.fields.make_eval_control();
    assert_eq!(ctrl0.threads, 2);
    assert_eq!(ctrl0.screening, ScreeningAccuracy::Fast);

    // UI actions propagate immediately to FieldState and EvalControl.
    click_action(&mut app, RenderAction::SetScreening(ScreeningAccuracy::Exact));
    click_action(&mut app, RenderAction::SetCpuThreadsAuto);
    assert_eq!(app.fields.cpu_threads, 0);
    assert_eq!(app.fields.screening, ScreeningAccuracy::Exact);
    let ctrl1 = app.fields.make_eval_control();
    assert_eq!(ctrl1.threads, 0);
    assert_eq!(ctrl1.screening, ScreeningAccuracy::Exact);

    click_action(&mut app, RenderAction::StepCpuThreads(1));
    assert_eq!(app.fields.cpu_threads, 1);

    // Preserved across set_wavefunction and reflected on launched job EvalControl.
    let wf = Wavefunction {
        atoms: vec![Atom { s: "H".into(), p: [0.0; 3] }],
        coords_bohr: vec![[0.0, 0.0, 0.0]],
        nuclear_charges: vec![1.0],
        shells: vec![Shell::new(
            [0.0, 0.0, 0.0],
            0,
            true,
            ShellConvention::Fchk,
            vec![1.0],
            &[1.0],
            true,
            true,
        )],
        nbf: 1,
        n_alpha: 1,
        n_beta: 0,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vec![Orbital {
            index_1based: 1,
            energy_eh: -0.5,
            occ: 1.0,
            spin: Spin::Alpha,
            sym: String::new(),
            coefs: vec![1.0],
        }],
        densities: Vec::new(),
    };
    app.fields.set_wavefunction(wf);
    assert_eq!(app.fields.cpu_threads, 1);
    assert_eq!(app.fields.screening, ScreeningAccuracy::Exact);
    assert!(app.fields.request_orbital(0, true, [0.0; 3]));
    let job = app.fields.active_job.as_ref().expect("orbital job should launch");
    assert_eq!(job.ctrl.threads, 1);
    assert_eq!(job.ctrl.screening, ScreeningAccuracy::Exact);
    app.fields.cancel_job();
    for h in app.fields.retiring.drain(..) {
        let _ = h.join();
    }

    // Preserved across clear().
    app.fields.clear();
    assert_eq!(app.fields.cpu_threads, 1);
    assert_eq!(app.fields.screening, ScreeningAccuracy::Exact);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn settings_window_six_tabs_global_footer_and_contextual_entry_points() {
    use crate::app::render_view::{RenderAction, SETTINGS_MIN_HEIGHT};
    use crate::app::settings::ComputePreference;
    use crate::app::RenderTab;
    use crate::render::{Buffers, Canvas};
    use crate::ui::px;
    use winit::keyboard::{Key, ModifiersState};

    assert_eq!(
        RenderTab::ALL,
        [
            RenderTab::Renderer,
            RenderTab::Materials,
            RenderTab::Lighting,
            RenderTab::Effects,
            RenderTab::Camera,
            RenderTab::Compute,
        ]
    );
    for tab in RenderTab::ALL {
        assert_eq!(tab.is_visual(), tab != RenderTab::Compute);
    }

    let mut app = App::new();
    app.render_win.want = true;

    for scale in [1.0, 1.25, 1.5, 2.0] {
        let (w, h) = (px(520, scale), px(SETTINGS_MIN_HEIGHT as i32, scale));
        let pad = px(12, scale);
        let expected_h = px(22, scale);
        for tab in RenderTab::ALL {
            app.render_win.tab = tab;
            let lay = app.render_layout(w, h, scale);

            // Top 6 tabs always visible with shortcuts "1".."6".
            let expected_tabs = [
                (RenderTab::Renderer, "Renderer", "1"),
                (RenderTab::Materials, "Materials", "2"),
                (RenderTab::Lighting, "Lighting", "3"),
                (RenderTab::Effects, "Effects", "4"),
                (RenderTab::Camera, "Camera", "5"),
                (RenderTab::Compute, "Compute", "6"),
            ];
            for (idx, &(t, lbl, sc)) in expected_tabs.iter().enumerate() {
                assert_eq!(lay.controls[idx].action, RenderAction::Tab(t));
                assert_eq!(lay.controls[idx].label, lbl);
                assert_eq!(lay.controls[idx].tooltip.shortcut, sc);
                assert_eq!(lay.controls[idx].active, t == tab);
            }

            // Global footer buttons present on every tab.
            let save_btn = lay
                .controls
                .iter()
                .find(|c| c.action == RenderAction::SaveDefaults)
                .unwrap_or_else(|| panic!("missing SaveDefaults on {tab:?}"));
            let reset_btn = lay
                .controls
                .iter()
                .find(|c| c.action == RenderAction::ResetDefaults)
                .unwrap_or_else(|| panic!("missing ResetDefaults on {tab:?}"));
            assert_eq!(save_btn.label, "Save as Defaults");
            assert_eq!(reset_btn.label, "Reset Defaults");
            assert_eq!(save_btn.rect.1, h - pad - expected_h);
            assert_eq!(reset_btn.rect.1, h - pad - expected_h);

            // Bounds, uniform button height, and zero control/slider overlaps.
            for (i, a) in lay.controls.iter().enumerate() {
                assert!(a.rect.0 >= pad && a.rect.1 >= pad, "out of bounds: {:?}", a.rect);
                assert!(
                    a.rect.0 + a.rect.2 <= w - pad && a.rect.1 + a.rect.3 <= h - pad,
                    "out of bounds: {:?} in {w}x{h}",
                    a.rect
                );
                assert_eq!(a.rect.3, expected_h);
                for b in &lay.controls[i + 1..] {
                    let ox = a.rect.0 < b.rect.0 + b.rect.2 && b.rect.0 < a.rect.0 + a.rect.2;
                    let oy = a.rect.1 < b.rect.1 + b.rect.3 && b.rect.1 < a.rect.1 + a.rect.3;
                    assert!(!(ox && oy), "overlap on {tab:?}: {:?} vs {:?}", a.label, b.label);
                }
                for sl in &lay.sliders {
                    let ox =
                        a.rect.0 < sl.track.0 + sl.track.2 && sl.track.0 < a.rect.0 + a.rect.2;
                    let oy =
                        a.rect.1 < sl.track.1 + sl.track.3 && sl.track.1 < a.rect.1 + a.rect.3;
                    assert!(!(ox && oy), "control/slider overlap on {tab:?}: {:?}", a.label);
                }
            }

            let mut px_buf = vec![0xffffffu32; (w * h) as usize];
            let mut buf = Buffers::default();
            let mut canvas = Canvas { px: &mut px_buf, buf: &mut buf, w, h };
            app.paint_render_window(&mut canvas, scale);
            // Global footer divider (#E2E8F0) sits 10*scale px above footer buttons.
            let footer_div_y = (h - pad - expected_h) - px(10, scale);
            assert_eq!(px_buf[(footer_div_y * w + w / 2) as usize], 0xe2e8f0);
            for control in &lay.controls {
                if !matches!(control.action, RenderAction::SaveDefaults | RenderAction::ResetDefaults) {
                    assert!(control.rect.1 + control.rect.3 <= footer_div_y, "{tab:?}: {}", control.label);
                }
            }
            for slider in &lay.sliders {
                assert!(slider.track.1 + slider.track.3 <= footer_div_y, "{tab:?}: {}", slider.label);
            }
        }
    }

    // Compute controls moved exclusively from Renderer tab to Compute tab.
    app.render_win.tab = RenderTab::Renderer;
    let renderer_lay = app.render_layout(520, 560, 1.0);
    assert!(
        !renderer_lay
            .controls
            .iter()
            .any(|c| matches!(c.action, RenderAction::SetCompute(_))),
        "Renderer tab must not contain Compute device controls"
    );
    app.render_win.tab = RenderTab::Compute;
    let compute_lay = app.render_layout(520, 560, 1.0);
    assert!(
        compute_lay
            .controls
            .iter()
            .any(|c| c.action == RenderAction::SetCompute(ComputePreference::Auto))
    );
    assert!(
        compute_lay
            .controls
            .iter()
            .any(|c| c.action == RenderAction::ResetGpuCompute)
    );

    // Contextual entry-point transitions and last_visual_tab memory.
    let mut app2 = App::new();
    assert!(!app2.render_win.want);
    app2.open_appearance_settings();
    assert!(app2.render_win.want);
    assert_eq!(app2.render_win.tab, RenderTab::Renderer);

    assert!(app2.trigger_render_action(RenderAction::Tab(RenderTab::Lighting)));
    assert_eq!(app2.render_win.last_visual_tab, RenderTab::Lighting);

    // Compute Settings while open on Lighting switches to Compute without closing.
    app2.open_compute_settings();
    assert!(app2.render_win.want);
    assert_eq!(app2.render_win.tab, RenderTab::Compute);
    assert_eq!(app2.render_win.last_visual_tab, RenderTab::Lighting);

    // Pressing G while open on Compute switches back to last_visual_tab (Lighting) without closing.
    assert!(app2.handle_main_key(&Key::Character("g".into())));
    assert!(app2.render_win.want);
    assert_eq!(app2.render_win.tab, RenderTab::Lighting);

    // Pressing G again while on a visual tab closes Settings.
    assert!(app2.handle_main_key(&Key::Character("g".into())));
    assert!(!app2.render_win.want);

    // Ctrl+, toggles Settings on the last active tab overall (Lighting, then Compute).
    app2.input.mods = ModifiersState::CONTROL;
    assert!(app2.handle_main_key(&Key::Character(",".into())));
    assert!(app2.render_win.want);
    assert_eq!(app2.render_win.tab, RenderTab::Lighting);

    assert!(app2.trigger_render_action(RenderAction::Tab(RenderTab::Compute)));
    assert!(app2.handle_main_key(&Key::Character(",".into())));
    assert!(!app2.render_win.want);
    assert!(app2.handle_main_key(&Key::Character(",".into())));
    assert!(app2.render_win.want);
    assert_eq!(app2.render_win.tab, RenderTab::Compute);

    // Calling open_compute_settings while already viewing Compute toggles it closed.
    app2.open_compute_settings();
    assert!(!app2.render_win.want);
}

#[test]
fn three_level_menu_flyouts_dividers_hover_bridge_and_keyboard() {
    use crate::app::menu::{
        ABOUT_MENU_ROW, ANALYSE_MENU_ROW, FILE_MENU_ROW, MENU_COUNT, OpenFlyout, OpenSubmenu,
        SETTINGS_MENU_ROW, TRAJECTORY_MENU_ROW, VIEW_BONDS_ROW, VIEW_MENU_ROW, VIEW_STYLE_ROW,
    };
    use crate::app::RenderTab;
    use crate::render::Canvas;
    use std::time::{Duration, Instant};

    let c2h4 = std::fs::read_to_string("tests/xyz/C2H4.xyz").unwrap();
    let mut app = load_xyz(&c2h4);
    app.view.last_size = (900, 700);

    // 1. Exact Level 1, Level 2, and Level 3 labels, counts, and divider positions.
    assert_eq!(MENU_COUNT, 6);
    assert_eq!(TRAJECTORY_MENU_ROW, 2);
    assert_eq!(SETTINGS_MENU_ROW, 4);
    assert_eq!(ABOUT_MENU_ROW, 5);
    let top_labels: Vec<String> = app.menu_items().into_iter().map(|m| m.label).collect();
    assert_eq!(
        top_labels,
        ["File", "View", "Trajectory", "Analyse", "Settings...", "About"]
    );
    let row3 = app.menu_item_rect(ANALYSE_MENU_ROW);
    let row4 = app.menu_item_rect(SETTINGS_MENU_ROW);
    let div_y = app.menu_divider_y_at(1.0);
    assert!(
        div_y > row3.1 + row3.3 && div_y < row4.1,
        "Level 1 divider ({div_y}) must sit strictly between Analyse ({:?}) and Settings... ({:?})",
        row3,
        row4
    );

    let file_labels: Vec<String> = app.file_menu_items().into_iter().map(|m| m.label).collect();
    assert_eq!(
        file_labels,
        ["Open...", "Save", "Save As...", "Render Image...", "Export Scene..."]
    );
    let flay = app.submenu_layout_at(OpenSubmenu::File, 900, 700, 1.0);
    assert_eq!(flay.dividers.len(), 1);
    assert!(flay.dividers[0] > flay.items[2].1 + flay.items[2].3 && flay.dividers[0] < flay.items[3].1);

    let view_items = app.view_menu_items();
    let view_labels: Vec<&str> = view_items.iter().map(|m| m.label.as_str()).collect();
    assert_eq!(
        view_labels,
        [
            "Show H",
            "Element",
            "Number",
            "Axes",
            "Unit Cell",
            "Style",
            "Bonds",
            "Reset View",
            "Appearance...",
        ]
    );
    assert_eq!(view_items[VIEW_STYLE_ROW].flyout, Some(OpenFlyout::Style));
    assert_eq!(view_items[VIEW_BONDS_ROW].flyout, Some(OpenFlyout::Bonds));
    let vlay = app.submenu_layout_at(OpenSubmenu::View, 900, 700, 1.0);
    assert_eq!(vlay.dividers.len(), 2);
    assert!(vlay.dividers[0] > vlay.items[4].1 + vlay.items[4].3 && vlay.dividers[0] < vlay.items[5].1);
    assert!(vlay.dividers[1] > vlay.items[6].1 + vlay.items[6].3 && vlay.dividers[1] < vlay.items[7].1);

    let style_items = app.flyout_items(OpenFlyout::Style);
    let style_labels: Vec<&str> = style_items.iter().map(|m| m.label.as_str()).collect();
    assert_eq!(style_labels, ["Ball & Stick", "Sphere", "Stick"]);
    assert_eq!(app.flyout_layout_at(OpenFlyout::Style, 900, 700, 1.0).dividers.len(), 0);

    let bond_items = app.flyout_items(OpenFlyout::Bonds);
    let bond_labels: Vec<&str> = bond_items.iter().map(|m| m.label.as_str()).collect();
    assert_eq!(
        bond_labels,
        ["Valence", "Bond Length", "Single Only", "From File", "Kekule Rings"]
    );
    let blay = app.flyout_layout_at(OpenFlyout::Bonds, 900, 700, 1.0);
    assert_eq!(blay.dividers.len(), 1);
    assert!(blay.dividers[0] > blay.items[3].1 + blay.items[3].3 && blay.dividers[0] < blay.items[4].1);

    let empty = App::new();
    let analyse_empty = empty.analyse_menu_items();
    let analyse_labels: Vec<&str> = analyse_empty.iter().map(|m| m.label.as_str()).collect();
    assert_eq!(
        analyse_labels,
        [
            "Properties...",
            "Vibrations...",
            "UV-Vis / ECD...",
            "Surfaces & Orbitals...",
            "Compute Settings...",
        ]
    );
    assert!(
        analyse_empty[4].enabled,
        "Compute Settings... must always be enabled even when no molecule is loaded"
    );
    let alay = app.submenu_layout_at(OpenSubmenu::Analyse, 900, 700, 1.0);
    assert_eq!(alay.dividers.len(), 2);
    let min_surf_w = Canvas::measure_text_ui("Surfaces & Orbitals...", 13.0, true) + 20;
    assert!(
        alay.items[3].2 > 124 && alay.items[3].2 >= min_surf_w,
        "Analyse flyout must auto-widen to fit 'Surfaces & Orbitals...': got {}",
        alay.items[3].2
    );

    // 2. Hover-open Level 3 flyout, 6 px gap bridge retention, Level 2 parent tooltip suppression,
    // Level 3 tooltip next_wake + render, and sibling close.
    let view_btn = app.menu_item_rect(VIEW_MENU_ROW);
    app.input.mouse = ((view_btn.0 + 10) as f32, (view_btn.1 + 10) as f32);
    assert!(app.click_menu());
    assert_eq!(app.view.open_submenu, Some(OpenSubmenu::View));

    let t0 = Instant::now();
    let style_row_r = vlay.items[VIEW_STYLE_ROW];
    app.input.mouse = ((style_row_r.0 + 10) as f32, (style_row_r.1 + 10) as f32);
    assert!(app.update_menu_hover_at(t0));
    assert_eq!(app.view.open_flyout, Some(OpenFlyout::Style));
    assert_eq!(
        app.view.sub_tooltip.active_row(),
        None,
        "Level 2 parent row tooltip must be suppressed while its Level 3 flyout is open"
    );

    // Crossing the 6 px horizontal gap between View and Style flyout keeps Style flyout open.
    let slay = app.flyout_layout_at(OpenFlyout::Style, 900, 700, 1.0);
    assert!(slay.panel_r.0 > vlay.panel_r.0 + vlay.panel_r.2);
    let gap_x = (vlay.panel_r.0 + vlay.panel_r.2 + slay.panel_r.0) as f32 * 0.5;
    app.input.mouse = (gap_x, (style_row_r.1 + 10) as f32);
    app.update_menu_hover_at(t0 + Duration::from_millis(30));
    assert_eq!(app.view.open_flyout, Some(OpenFlyout::Style));

    // Hover Sphere (row 1) inside Style flyout -> fly_tooltip schedules wakeup and renders after 450 ms.
    let sphere_r = slay.items[1];
    app.input.mouse = ((sphere_r.0 + 12) as f32, (sphere_r.1 + 10) as f32);
    let t1 = t0 + Duration::from_millis(60);
    assert!(app.update_menu_hover_at(t1));
    assert_eq!(app.view.fly_hover, Some(1));
    assert!(
        app.view.fly_tooltip.next_wake(t1).is_some(),
        "fly_tooltip must schedule next_wake for 0% idle CPU wakeup"
    );
    assert!(app.view.fly_tooltip.tick_at(t1 + Duration::from_millis(450)));
    assert!(app.view.fly_tooltip.tick_at(t1 + Duration::from_millis(570)));
    assert_eq!(
        app.view.fly_tooltip.render_state_at(t1 + Duration::from_secs(1)),
        Some((1, 1.0))
    );
    // Render full scene overlay with Level 3 flyout + tooltip open without panic, and verify divider pixel.
    let px_fly = render(&mut app, 900, 700);
    assert_eq!(px_fly[(div_y * 900 + row3.0 + 10) as usize], 0xe2e8f0);

    // Click Sphere -> updates style and closes both Level 3 and Level 2.
    assert!(app.click_menu());
    assert_eq!(app.view.style, Style::Sphere);
    assert_eq!(app.view.open_flyout, None);
    assert_eq!(app.view.open_submenu, None);

    // Reopen View, hover Style -> Bonds -> non-flyout Reset View closes open_flyout.
    app.input.mouse = ((view_btn.0 + 10) as f32, (view_btn.1 + 10) as f32);
    assert!(app.click_menu());
    app.input.mouse = ((style_row_r.0 + 10) as f32, (style_row_r.1 + 10) as f32);
    app.update_menu_hover_at(t1 + Duration::from_secs(2));
    assert_eq!(app.view.open_flyout, Some(OpenFlyout::Style));

    let bonds_row_r = vlay.items[VIEW_BONDS_ROW];
    app.input.mouse = ((bonds_row_r.0 + 10) as f32, (bonds_row_r.1 + 10) as f32);
    app.update_menu_hover_at(t1 + Duration::from_secs(3));
    assert_eq!(app.view.open_flyout, Some(OpenFlyout::Bonds));

    let reset_row_r = vlay.items[7];
    app.input.mouse = ((reset_row_r.0 + 10) as f32, (reset_row_r.1 + 10) as f32);
    app.update_menu_hover_at(t1 + Duration::from_secs(4));
    assert_eq!(app.view.open_flyout, None);
    app.close_submenu();

    // 3. Narrow-window left-flip: Level 3 flips left of View rather than overlapping View.
    let vlay_narrow = app.submenu_layout_at(OpenSubmenu::View, 340, 460, 1.0);
    let blay_narrow = app.flyout_layout_at(OpenFlyout::Bonds, 340, 460, 1.0);
    assert!(
        blay_narrow.panel_r.0 + blay_narrow.panel_r.2 <= vlay_narrow.panel_r.0,
        "Level 3 flyout ({:?}) should flip left of View ({:?}) on 340 px window",
        blay_narrow.panel_r,
        vlay_narrow.panel_r
    );

    // 4. 3-level keyboard navigation (ArrowRight -> Level 2 -> ArrowRight -> Level 3 -> ArrowLeft -> Enter).
    app.view.menu_focus = Some(VIEW_MENU_ROW);
    assert!(app.handle_main_key(&Key::Named(NamedKey::ArrowRight)));
    assert_eq!(app.view.open_submenu, Some(OpenSubmenu::View));
    assert_eq!(app.view.sub_focus, Some(0));
    for _ in 0..VIEW_BONDS_ROW {
        assert!(app.handle_main_key(&Key::Named(NamedKey::ArrowDown)));
    }
    assert_eq!(app.view.sub_focus, Some(VIEW_BONDS_ROW));
    assert!(app.handle_main_key(&Key::Named(NamedKey::ArrowRight)));
    assert_eq!(app.view.open_flyout, Some(OpenFlyout::Bonds));
    assert_eq!(app.view.fly_focus, Some(0));

    // ArrowLeft closes only Level 3 and restores sub_focus to Bonds row.
    assert!(app.handle_main_key(&Key::Named(NamedKey::ArrowLeft)));
    assert_eq!(app.view.open_flyout, None);
    assert_eq!(app.view.open_submenu, Some(OpenSubmenu::View));
    assert_eq!(app.view.sub_focus, Some(VIEW_BONDS_ROW));

    // Reopen Bonds flyout with ArrowRight, wrap ArrowUp to Kekule Rings (4), Enter toggles kekule.
    assert!(app.handle_main_key(&Key::Named(NamedKey::ArrowRight)));
    assert!(app.handle_main_key(&Key::Named(NamedKey::ArrowUp)));
    assert_eq!(app.view.fly_focus, Some(4));
    assert!(!app.view.kekule);
    assert!(app.handle_main_key(&Key::Named(NamedKey::Enter)));
    assert!(app.view.kekule);
    assert_eq!(app.view.open_flyout, None);
    assert_eq!(app.view.open_submenu, None);

    // 5. Menu entry-point wiring to unified 6-tab Settings window.
    // View -> Appearance... (idx 8) opens last_visual_tab (Renderer).
    app.input.mouse = ((view_btn.0 + 10) as f32, (view_btn.1 + 10) as f32);
    assert!(app.click_menu());
    let app_row_r = vlay.items[8];
    app.input.mouse = ((app_row_r.0 + 10) as f32, (app_row_r.1 + 10) as f32);
    assert!(app.click_menu());
    assert!(app.render_win.want);
    assert_eq!(app.render_win.tab, RenderTab::Renderer);

    // Analyse -> Compute Settings... (idx 4) switches open Settings window directly to Compute.
    let an_btn = app.menu_item_rect(ANALYSE_MENU_ROW);
    app.input.mouse = ((an_btn.0 + 10) as f32, (an_btn.1 + 10) as f32);
    assert!(app.click_menu());
    let comp_row_r = alay.items[4];
    app.input.mouse = ((comp_row_r.0 + 10) as f32, (comp_row_r.1 + 10) as f32);
    assert!(app.click_menu());
    assert!(app.render_win.want);
    assert_eq!(app.render_win.tab, RenderTab::Compute);
    assert_eq!(app.menu_items()[ANALYSE_MENU_ROW].active, Some(true));
    assert_eq!(app.menu_items()[SETTINGS_MENU_ROW].active, Some(true));
    assert_eq!(app.menu_items()[VIEW_MENU_ROW].active, Some(false));

    // Top-level Settings... (SETTINGS_MENU_ROW) toggles Settings closed, then reopens on Compute.
    let set_btn = app.menu_item_rect(SETTINGS_MENU_ROW);
    app.input.mouse = ((set_btn.0 + 10) as f32, (set_btn.1 + 10) as f32);
    assert!(app.click_menu());
    assert!(!app.render_win.want);
    assert!(app.click_menu());
    assert!(app.render_win.want);
    assert_eq!(app.render_win.tab, RenderTab::Compute);
    let _ = FILE_MENU_ROW;
}

#[test]
fn clearing_keyboard_focus_retargets_submenu_and_flyout_tooltips() {
    use crate::app::menu::{OpenFlyout, OpenSubmenu};
    use std::time::{Duration, Instant};

    let mut app = App::new();
    let start = Instant::now();
    app.toggle_submenu(OpenSubmenu::File);
    app.view.sub_focus = Some(0);
    app.view.sub_tooltip.set_target_at(Some(0), start, true);
    let press = start + Duration::from_secs(1);
    assert!(app.clear_menu_focus_at(press));
    assert_eq!(app.view.sub_focus, None);

    // Tooltips use their normal hide delay and fade even if dragging never updates hover.
    let after_delay = press + Duration::from_secs(1);
    app.view.sub_tooltip.tick_at(after_delay);
    assert!(app.view.sub_tooltip.render_state_at(after_delay + Duration::from_secs(1)).is_none());

    app.toggle_submenu(OpenSubmenu::View);
    app.open_flyout_panel(OpenFlyout::Style);
    app.view.fly_focus = Some(1);
    app.view.fly_hover = Some(1);
    app.view.fly_tooltip.set_target_at(Some(1), start, true);
    assert!(app.clear_menu_focus_at(press));
    assert_eq!(app.view.fly_focus, None);
    app.view.fly_tooltip.tick_at(after_delay);
    assert_eq!(app.view.fly_tooltip.render_state_at(after_delay), Some((1, 1.0)));
}

#[test]
fn overlapping_flyout_takes_precedence_over_view_rows_and_menu_header() {
    use crate::app::menu::{OpenFlyout, OpenSubmenu};

    let mut app = App::new();
    app.view.last_size = (200, 700);
    app.toggle_submenu(OpenSubmenu::View);
    app.open_flyout_panel(OpenFlyout::Style);
    app.input.mouse = (100.0, 247.0);
    app.update_menu_hover();
    assert_eq!(app.view.open_flyout, Some(OpenFlyout::Style));
    assert_eq!(app.view.sub_hover, None);
    assert_eq!(app.view.fly_hover, Some(1));
    assert!(app.click_menu());
    assert_eq!(app.view.style, Style::Sphere);

    app.view.last_size = (340, 160);
    app.toggle_submenu(OpenSubmenu::View);
    app.open_flyout_panel(OpenFlyout::Bonds);
    app.mol.method = Method::Length;
    app.input.mouse = (20.0, 20.0);
    assert!(app.click_menu());
    assert!(app.view.show_menu);
    assert!(app.mol.method == Method::Valence);
}

#[test]
fn review_fixes_flipped_flyout_bleed_tooltip_bridge_focus_shortcuts_and_hybrid_arrow() {
    use crate::app::menu::{
        OpenFlyout, OpenSubmenu, SETTINGS_MENU_ROW, VIEW_MENU_ROW, VIEW_STYLE_ROW,
    };
    use crate::app::RenderTab;
    use std::time::Instant;
    use winit::keyboard::{Key, ModifiersState, NamedKey};

    let c2h4 = std::fs::read_to_string("tests/xyz/C2H4.xyz").unwrap();
    let mut app = load_xyz(&c2h4);

    // 1. Left-flipped Level 3 flyout over Level 1 on a narrow/short window (340x300) must not
    // bleed hover or tooltip target onto covered Level 1 buttons underneath.
    app.view.last_size = (340, 300);
    app.toggle_submenu(OpenSubmenu::View);
    app.open_flyout_panel(OpenFlyout::Bonds);
    let blay = app.flyout_layout_at(OpenFlyout::Bonds, 340, 300, 1.0);
    let set_r = app.menu_item_rect(SETTINGS_MENU_ROW);
    let overlap_pt = blay
        .items
        .iter()
        .find_map(|&fr| {
            let x0 = fr.0.max(set_r.0);
            let x1 = (fr.0 + fr.2).min(set_r.0 + set_r.2);
            let y0 = fr.1.max(set_r.1);
            let y1 = (fr.1 + fr.3).min(set_r.1 + set_r.3);
            (x0 < x1 && y0 < y1).then_some(((x0 + x1) as f32 * 0.5, (y0 + y1) as f32 * 0.5))
        })
        .expect("flipped Bonds flyout on 340x300 should overlap Settings... row");
    app.input.mouse = overlap_pt;
    app.update_menu_hover_at(Instant::now());
    assert!(app.view.fly_hover.is_some());
    assert_eq!(
        app.view.menu_hover, None,
        "hovering flipped Level 3 flyout must not highlight covered Level 1 button"
    );
    assert_eq!(app.view.tooltip.active_row(), None);

    // 2. Left-flipped Level 3 tooltip on 390x460 (where ~109 px exists to the right of View)
    // must place below/above the Level 3 row rather than bridging across View ▸.
    app.view.last_size = (390, 460);
    app.open_flyout_panel(OpenFlyout::Bonds);
    let vlay_390 = app.submenu_layout_at(OpenSubmenu::View, 390, 460, 1.0);
    let blay_390 = app.flyout_layout_at(OpenFlyout::Bonds, 390, 460, 1.0);
    assert!(blay_390.panel_r.0 < vlay_390.panel_r.0, "Bonds should flip left on 390 px width");
    let (tip_r, _) = app.flyout_tooltip_layout_at(OpenFlyout::Bonds, 2, 390, 460, 1.0);
    let anchor = blay_390.items[2];
    assert!(
        tip_r.1 >= anchor.1 + anchor.3 || tip_r.1 + tip_r.3 <= anchor.1,
        "left-flipped flyout tooltip ({tip_r:?}) must sit below/above anchor ({anchor:?}), never bridging across View ({:?})",
        vlay_390.panel_r
    );

    // 3. Hybrid mouse hover-open + ArrowRight enters the already-open Level 3 flyout.
    app.close_submenu();
    app.view.last_size = (900, 700);
    let view_btn = app.menu_item_rect(VIEW_MENU_ROW);
    app.input.mouse = ((view_btn.0 + 10) as f32, (view_btn.1 + 10) as f32);
    assert!(app.click_menu());
    let vlay_900 = app.submenu_layout_at(OpenSubmenu::View, 900, 700, 1.0);
    let style_r = vlay_900.items[VIEW_STYLE_ROW];
    app.input.mouse = ((style_r.0 + 10) as f32, (style_r.1 + 10) as f32);
    app.update_menu_hover_at(Instant::now());
    assert_eq!(app.view.open_flyout, Some(OpenFlyout::Style));
    assert_eq!(app.view.fly_focus, None);
    assert!(app.handle_main_key(&Key::Named(NamedKey::ArrowRight)));
    assert_eq!(
        app.view.fly_focus,
        Some(0),
        "ArrowRight after mouse-hovering Style ▸ should focus item 0 of Style flyout"
    );
    app.close_submenu();

    // 4. Inside Settings window, G and Ctrl+, act immediately even when btn_focus is active,
    // while Escape clears btn_focus first before closing on second press.
    app.render_win.want = true;
    app.render_win.tab = RenderTab::Compute;
    app.render_win.last_visual_tab = RenderTab::Materials;
    app.render_win.win.btn_focus = Some(0);
    assert!(app.handle_render_key(&Key::Character("g".into())));
    assert!(app.render_win.want);
    assert_eq!(app.render_win.tab, RenderTab::Materials);

    app.render_win.win.btn_focus = Some(0);
    assert!(!app.handle_render_key(&Key::Named(NamedKey::Escape)));
    assert_eq!(app.render_win.win.btn_focus, None);
    assert!(app.render_win.want, "first Escape clears focus without closing");
    assert!(app.handle_render_key(&Key::Named(NamedKey::Escape)));
    assert!(!app.render_win.want, "second Escape closes Settings");

    app.render_win.want = true;
    app.render_win.win.btn_focus = Some(0);
    app.input.mods = ModifiersState::CONTROL;
    assert!(app.handle_render_key(&Key::Character(",".into())));
    assert!(!app.render_win.want, "Ctrl+, closes Settings immediately even when focused");
}

#[test]
fn external_review_tooltip_retarget_flyout_precedence_header_z_order_and_settings_footer_scroll() {
    use crate::app::menu::{OpenFlyout, OpenSubmenu};
    use crate::app::render_view::RenderAction;
    use crate::app::RenderTab;
    use crate::render::material::LightPreset;
    use crate::render::{Buffers, Canvas};
    use crate::ui::rect;
    use std::time::{Duration, Instant};

    let c2h4 = std::fs::read_to_string("tests/xyz/C2H4.xyz").unwrap();

    // 1. Clearing keyboard focus on mouse press retargets tooltip / sub_tooltip / fly_tooltip to
    // remaining hover targets (dismissing unhovered tooltips while preserving hovered ones).
    {
        let mut app = load_xyz(&c2h4);
        app.view.last_size = (900, 700);
        app.toggle_submenu(OpenSubmenu::View);
        app.input.mouse = (500.0, 400.0); // Not hovering any menu item
        assert!(app.step_submenu_focus(1));
        assert_eq!(app.view.sub_focus, Some(0));
        let t0 = Instant::now() + Duration::from_millis(130);
        let _ = app.view.sub_tooltip.tick_at(t0);
        assert_eq!(app.view.sub_tooltip.render_state_at(t0), Some((0, 1.0)));

        assert!(app.clear_menu_focus_at(t0));
        assert_eq!(app.view.sub_focus, None);
        // After 150 ms hide delay + 100 ms fade-out, unhovered submenu tooltip is dismissed.
        let _ = app.view.sub_tooltip.tick_at(t0 + Duration::from_millis(150));
        let _ = app.view.sub_tooltip.tick_at(t0 + Duration::from_millis(260));
        assert_eq!(
            app.view.sub_tooltip.render_state_at(t0 + Duration::from_millis(260)),
            None,
            "unhovered sub_tooltip must dismiss after focus is cleared"
        );

        // When pointer still hovers the focused submenu item, clearing focus preserves its tooltip.
        let vlay = app.submenu_layout_at(OpenSubmenu::View, 900, 700, 1.0);
        let elem_r = vlay.items[1];
        app.input.mouse = ((elem_r.0 + 10) as f32, (elem_r.1 + 10) as f32);
        let t1 = t0 + Duration::from_secs(1);
        app.update_menu_hover_at(t1);
        assert_eq!(app.view.sub_hover, Some(1));
        app.view.sub_focus = Some(1);
        app.view.sub_tooltip.set_target_at(Some(1), t1, true);
        let t1_vis = t1 + Duration::from_millis(130);
        let _ = app.view.sub_tooltip.tick_at(t1_vis);
        assert!(app.clear_menu_focus_at(t1_vis));
        assert_eq!(app.view.sub_focus, None);
        assert_eq!(
            app.view.sub_tooltip.render_state_at(t1 + Duration::from_secs(1)),
            Some((1, 1.0)),
            "hovered sub_tooltip must remain visible when keyboard focus is cleared"
        );

        // Same retargeting for Level 3 fly_tooltip (dismisses when unhovered, preserves when hovered).
        app.open_flyout_panel(OpenFlyout::Style);
        app.input.mouse = (500.0, 400.0);
        assert!(app.step_flyout_focus(1));
        let t2 = Instant::now() + Duration::from_secs(3);
        let _ = app.view.fly_tooltip.tick_at(t2);
        assert_eq!(app.view.fly_tooltip.render_state_at(t2), Some((0, 1.0)));
        assert!(app.clear_menu_focus_at(t2));
        let _ = app.view.fly_tooltip.tick_at(t2 + Duration::from_millis(150));
        let _ = app.view.fly_tooltip.tick_at(t2 + Duration::from_millis(260));
        assert_eq!(
            app.view.fly_tooltip.render_state_at(t2 + Duration::from_millis(260)),
            None,
            "unhovered fly_tooltip must dismiss after focus is cleared"
        );
    }

    // 2. Open Level 3 flyout takes hover precedence over covered View rows at 200x700 (1x scale).
    {
        let mut app = load_xyz(&c2h4);
        app.view.last_size = (200, 700);
        app.toggle_submenu(OpenSubmenu::View);
        app.open_flyout_panel(OpenFlyout::Style);
        let vlay = app.submenu_layout_at(OpenSubmenu::View, 200, 700, 1.0);
        let slay = app.flyout_layout_at(OpenFlyout::Style, 200, 700, 1.0);
        assert!(rect::contains(slay.items[1], (100.0, 247.0)), "Sphere must cover (100, 247)");
        assert!(rect::contains(vlay.items[6], (100.0, 247.0)), "Bonds row sits beneath (100, 247)");

        app.input.mouse = (100.0, 247.0);
        app.update_menu_hover_at(Instant::now());
        assert_eq!(
            app.view.open_flyout,
            Some(OpenFlyout::Style),
            "covered View -> Bonds row must not replace open Style flyout"
        );
        assert_eq!(app.view.fly_hover, Some(1));
        assert!(app.click_menu());
        assert_eq!(app.view.style, Style::Sphere);
    }

    // 3. Left-flipped Level 3 flyout click takes precedence over covered menu header at 340x160.
    {
        let mut app = load_xyz(&c2h4);
        app.view.last_size = (340, 160);
        app.mol.method = Method::Length;
        app.perceive();
        app.toggle_submenu(OpenSubmenu::View);
        app.open_flyout_panel(OpenFlyout::Bonds);
        let hdr = app.menu_toggle_rect_at(1.0);
        let blay = app.flyout_layout_at(OpenFlyout::Bonds, 340, 160, 1.0);
        assert!(rect::contains(hdr, (20.0, 20.0)), "menu header covers (20, 20)");
        assert!(rect::contains(blay.items[0], (20.0, 20.0)), "Valence covers (20, 20)");

        app.input.mouse = (20.0, 20.0);
        app.update_menu_hover_at(Instant::now());
        assert!(app.click_menu());
        assert!(app.view.show_menu, "clicking Valence over header must not hide menu");
        assert!(app.mol.method == Method::Valence, "clicking Valence must select Valence");
        assert_eq!(app.view.open_submenu, None);
    }

    // 4. Settings at 520x406 (1x scale) on Lighting keeps content outside the footer without
    // overlap, routes Save as Defaults clicks to saving, and scrolls to reveal lower controls.
    {
        let tmp = std::env::temp_dir().join(format!(
            "cmdview-settings-scroll-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let settings_path = tmp.join("settings.ini");

        let mut app = App::new();
        app.test_settings_path = Some(settings_path.clone());
        app.render_win.want = true;
        app.render_win.tab = RenderTab::Lighting;
        app.render_win.win.size = (520, 406);
        app.render_settings.light_preset = LightPreset::StudioThreePoint;
        let orig_az = app.render_settings.key_azimuth_deg;

        let lay0 = app.render_layout(520, 406, 1.0);
        for (i, a) in lay0.controls.iter().enumerate() {
            for b in &lay0.controls[i + 1..] {
                let ox = a.rect.0 < b.rect.0 + b.rect.2 && b.rect.0 < a.rect.0 + a.rect.2;
                let oy = a.rect.1 < b.rect.1 + b.rect.3 && b.rect.1 < a.rect.1 + a.rect.3;
                assert!(
                    !(ox && oy),
                    "520x406 controls overlap at scroll=0: {:?} ({:?}) vs {:?} ({:?})",
                    a.label,
                    a.rect,
                    b.label,
                    b.rect
                );
            }
            for sl in &lay0.sliders {
                let ox = a.rect.0 < sl.track.0 + sl.track.2 && sl.track.0 < a.rect.0 + a.rect.2;
                let oy = a.rect.1 < sl.track.1 + sl.track.3 && sl.track.1 < a.rect.1 + a.rect.3;
                assert!(!(ox && oy), "520x406 control/slider overlap: {:?}", a.label);
            }
        }

        let save_btn = lay0
            .controls
            .iter()
            .find(|c| c.action == RenderAction::SaveDefaults)
            .expect("Save as Defaults must be present in footer at 520x406");
        app.render_win.win.mouse = (
            (save_btn.rect.0 + save_btn.rect.2 / 2) as f32,
            (save_btn.rect.1 + save_btn.rect.3 / 2) as f32,
        );
        assert!(app.render_mouse_down());
        assert!(settings_path.exists(), "clicking Save as Defaults at 520x406 must save settings.ini");
        assert_eq!(
            app.render_settings.key_azimuth_deg, orig_az,
            "clicking Save as Defaults must not trigger Best Suggestion underneath"
        );

        // Scrolling down reveals Best Suggestion cleanly above the footer without overlap.
        assert!(app.render_mouse_wheel(-3.0));
        let lay1 = app.render_layout(520, 406, 1.0);
        let save1 = lay1
            .controls
            .iter()
            .find(|c| c.action == RenderAction::SaveDefaults)
            .unwrap();
        let best1 = lay1
            .controls
            .iter()
            .find(|c| c.action == RenderAction::ApplySuggestedLighting)
            .expect("scrolling down at 520x406 must reveal Best Suggestion");
        assert!(
            best1.rect.1 + best1.rect.3 < save1.rect.1,
            "scrolled Best Suggestion ({:?}) must sit above Save as Defaults ({:?})",
            best1.rect,
            save1.rect
        );

        let mut px_buf = vec![0xffffffu32; 520 * 406];
        let mut buf = Buffers::default();
        let mut canvas = Canvas { px: &mut px_buf, buf: &mut buf, w: 520, h: 406 };
        app.paint_render_window(&mut canvas, 1.0);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[test]
fn ctrl_s_single_frame_inplace_save_opens_coordinates_overwritten_modal() {
    use winit::event::{ElementState, MouseButton};

    let tmp = std::env::temp_dir().join(format!(
        "cmdview_inplace_notice_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Single-frame coordinate file (.xyz) via Ctrl+S
    let work_xyz = tmp.join("single.xyz");
    std::fs::copy("tests/xyz/water.xyz", &work_xyz).unwrap();
    let mut app = App::new();
    app.view.last_size = (640, 480);
    app.view.show_menu = false;
    app.view.axes = false;
    app.open(&work_xyz);
    app.mol.atoms[0].p[0] += 0.25;

    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    assert!(app.message.contains("Saved coordinates"));
    let prompt = app
        .dialogs
        .error_prompt
        .as_ref()
        .expect("Coordinates Overwritten modal must open after in-place Ctrl+S");
    assert_eq!(prompt.title, "Coordinates Overwritten");
    let joined = prompt.lines.join(" ");
    assert!(
        joined.contains("Original coordinates in single.xyz have been overwritten."),
        "unexpected modal text: {joined}"
    );

    let (_, _, _, _, ok_r) = app.error_box(prompt);
    let px = render(&mut app, 640, 480);
    assert!(
        px.contains(&0x2563eb) && !px.contains(&0xdc2626),
        "in-place save notice must render with blue accent without red error border"
    );

    // Clicking OK dismisses the modal
    app.input.mouse = ((ok_r.0 + ok_r.2 / 2) as f32, (ok_r.1 + ok_r.3 / 2) as f32);
    app.on_main_mouse_button(ElementState::Pressed, MouseButton::Left);
    app.on_main_mouse_button(ElementState::Released, MouseButton::Left);
    assert!(app.dialogs.error_prompt.is_none());

    // 2. Single-frame Gaussian input (.com) via File -> Save (`save_coordinates`)
    let work_com = tmp.join("job.com");
    std::fs::copy("tests/gaussian_inputs/gau-1.com", &work_com).unwrap();
    app.open(&work_com);
    app.mol.atoms[0].p[1] += 0.15;
    app.save_coordinates();
    let prompt_com = app
        .dialogs
        .error_prompt
        .as_ref()
        .expect("Coordinates Overwritten modal must open after File -> Save on single-set .com");
    assert_eq!(prompt_com.title, "Coordinates Overwritten");
    assert!(
        prompt_com
            .lines
            .join(" ")
            .contains("Original coordinates in job.com have been overwritten.")
    );
    assert!(app.on_main_key_press_for_error(&Key::Named(NamedKey::Enter), false));
    assert!(app.dialogs.error_prompt.is_none());

    // 3. Save As to a new path does NOT open the in-place overwrite modal
    let copy_xyz = tmp.join("copy.xyz");
    app.save_coordinates_to_new_path(copy_xyz.clone(), true);
    assert!(copy_xyz.exists());
    assert!(app.dialogs.error_prompt.is_none());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn inplace_save_notice_preserves_open_publication_export_dialog_and_input() {
    let tmp = std::env::temp_dir().join(format!(
        "cmdview_save_keeps_pub_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let work_xyz = tmp.join("pub_edit.xyz");
    std::fs::copy("tests/xyz/water.xyz", &work_xyz).unwrap();
    let mut app = App::new();
    app.open(&work_xyz);
    app.open_export_prompt();
    app.dialogs.export_prompt.as_mut().unwrap().text = "600".into();

    assert!(app.handle_main_key(&Key::Character("\u{0013}".into())));
    assert_eq!(
        app.dialogs.error_prompt.as_ref().map(|p| p.title.as_str()),
        Some("Coordinates Overwritten")
    );
    assert_eq!(
        app.dialogs.export_prompt.as_ref().map(|t| t.text.as_str()),
        Some("600"),
        "informational in-place save notice must not close Render Publication Image or discard edited DPI"
    );

    // Actual save errors still close export_prompt
    app.show_save_error("Disk full");
    assert!(app.dialogs.export_prompt.is_none());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn modal_drag_across_ok_button_accumulates_distance_and_does_not_dismiss() {
    use winit::event::{ElementState, MouseButton};

    let mut app = App::new();
    app.view.last_size = (640, 480);
    app.open(std::path::Path::new("tests/xyz/water.xyz"));
    let rot_before = app.view.rot;

    app.show_save_error("Cannot export .fchk: no wavefunction loaded");
    let prompt = app.dialogs.error_prompt.as_ref().unwrap();
    let (bx, by, _bw, _bh, ok_r) = app.error_box(prompt);

    app.input.mouse = ((bx + 16) as f32, (by + 18) as f32);
    app.on_main_mouse_button(ElementState::Pressed, MouseButton::Left);
    app.on_main_cursor_moved(
        (ok_r.0 + ok_r.2 / 2) as f32,
        (ok_r.1 + ok_r.3 / 2) as f32,
    );
    app.on_main_mouse_button(ElementState::Released, MouseButton::Left);

    assert_eq!(app.view.rot, rot_before, "camera must not rotate while modal is open");
    assert!(
        app.dialogs.error_prompt.is_some(),
        "dragging from modal text onto OK must exceed click threshold and not dismiss modal"
    );
}

#[test]
fn long_unbroken_filename_in_save_notice_wraps_within_window_width() {
    let mut app = App::new();
    app.view.last_size = (360, 280);
    let long_name = format!("{}.xyz", "very_long_molecular_dynamics_structure_name_".repeat(4));
    app.show_inplace_save_notice(std::path::Path::new(&long_name));

    let prompt = app.dialogs.error_prompt.as_ref().unwrap();
    let (bx, _by, box_w, _box_h, _ok_r) = app.error_box(prompt);
    assert!(
        prompt.lines.len() >= 3,
        "long unbroken filename must split across multiple lines, got {:?}",
        prompt.lines
    );
    assert!(
        box_w <= app.view.last_size.0 - 8 && bx >= 4,
        "modal width ({box_w}) must fit within narrow window width ({})",
        app.view.last_size.0
    );
}

#[test]
fn unpresented_error_modal_schedules_retry_redraw_after_skipped_frame() {
    use std::time::{Duration, Instant};

    let mut app = App::new();
    app.show_save_error("Transient GPU surface skip");
    let t0 = Instant::now();
    app.note_error_modal_draw_skipped(t0);

    let (fired_early, wake) = app.tick_unpresented_error_modal(t0);
    assert!(!fired_early);
    let due = wake.expect("skipped draw on unpresented modal must schedule a retry wake deadline");
    assert!(due > t0);

    let (fired_due, wake_after) = app.tick_unpresented_error_modal(t0 + Duration::from_millis(50));
    assert!(fired_due, "elapsed retry timer must request another draw");
    assert!(wake_after.is_none());

    app.note_error_modal_presented();
    app.note_error_modal_draw_skipped(t0 + Duration::from_millis(60));
    assert_eq!(
        app.tick_unpresented_error_modal(t0 + Duration::from_millis(120)),
        (false, None),
        "already-presented modal must not schedule redundant retry wakes"
    );
}

#[test]
fn render_image_button_keeps_export_window_alive_during_save_dialog_and_exports_on_confirm() {
    let dir = std::env::temp_dir().join(format!(
        "cmdview_render_btn_lifecycle_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // Pre-populate `<stem>.png` so even a direct `pick_save_path` fallback on headless Unix returns `None`.
    let existing_default = dir.join("mol.png");
    std::fs::write(&existing_default, b"placeholder").unwrap();

    let mut app = load_xyz("2\n\nC 0 0 0\nO 1.2 0 0\n");
    app.mol.source_path = Some(dir.join("mol.xyz"));
    app.open_export_prompt();
    app.dialogs.export_prompt.as_mut().unwrap().text = "200".into();

    // 1. User clicks Render, then cancels the native Save dialog (`test_next_save_path = None`).
    //    The Render Publication Image subwindow must NOT close before the native Save dialog runs,
    //    and closing the native dialog must clear pressed/drag state via `note_native_dialog_closed`.
    app.input.pressed_button = Some(winit::event::MouseButton::Left);
    app.input.drag = Some(winit::event::MouseButton::Left);
    app.dialogs.test_next_save_path = None;
    app.dialogs.test_simulate_native_dialog_close = true;

    let lay = app.export_box();
    app.export_win.win.mouse = ((lay.ok_r.0 + 6) as f32, (lay.ok_r.1 + 6) as f32);
    assert!(app.export_mouse_down());

    assert!(
        app.dialogs.export_prompt.is_some(),
        "Export window must stay alive while the native Save dialog runs and remain open on cancel"
    );
    assert_eq!(
        app.dialogs.export_prompt.as_ref().map(|i| i.text.as_str()),
        Some("200")
    );
    assert!(
        app.dialogs.native_dialog_closed_at.is_some(),
        "Render Image save dialog must route through pick_save_dialog_path and record dialog close"
    );
    assert!(app.input.pressed_button.is_none());
    assert!(app.input.drag.is_none());

    // 2. User clicks Render again and confirms a destination PNG path.
    let out_png = dir.join("rendered_output.png");
    app.dialogs.test_next_save_path = Some(out_png.clone());
    app.dialogs.test_simulate_native_dialog_close = true;
    assert!(app.export_mouse_down());

    assert!(
        app.dialogs.export_prompt.is_none(),
        "Export window must close once the Save dialog confirms a path"
    );
    assert!(app.export_win.cached_bounds.is_none());
    let bytes = std::fs::read(&out_png).expect("confirmed Render must write output PNG");
    assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn orphaned_subwindow_events_do_not_route_to_main_window() {
    let app = App::new();
    // Trailing WindowEvents (e.g. Destroyed / Focused(false) / CloseRequested / MouseInput) for a
    // subwindow that has already closed (`subwin.window == None`) must classify as `Orphan` rather
    // than falling through to `Main` (where `CloseRequested` exits the entire application).
    assert_eq!(
        app.route_window(winit::window::WindowId::dummy()),
        crate::app::events::RoutedWindow::Orphan
    );
}
