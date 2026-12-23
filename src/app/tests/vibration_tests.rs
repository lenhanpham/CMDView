use super::render;
use crate::app::App;
use crate::chem::{len, sub};
use crate::io::export;
use crate::render::{Buffers, Canvas};
use crate::io::trajectory::Program;
use crate::io::vibrations::Vibrations;
use std::path::Path;
use winit::keyboard::{Key, NamedKey};

#[test]
fn vibrations_gaussian_and_orca_parse_animate_vectors_ir_and_csv() {
    // 1. Gaussian Freq (có 1 tần số ảo -350.25 và 2 tần số thực kèm đối xứng & cường độ IR)
    let g_freq = "\
 Entering Gaussian System
                     Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
  1          8           0        0.000000    0.000000    0.117000
  2          1           0        0.000000    0.757000   -0.468000
  3          1           0        0.000000   -0.757000   -0.468000
 ---------------------------------------------------------------------
 Harmonic frequencies (cm**-1), IR intensities (KM/Mole), Raman scattering
                  1                      2                      3
                 B2                     A1                     A1
 Frequencies --  -350.2500              1638.4500              3802.1200
 Red. masses --     1.0800                 1.0823                 1.0452
 Frc consts  --     0.0800                 1.7114                 8.9023
 IR Inten    --    45.1000                72.3400                12.5600
  Atom  AN      X      Y      Z        X      Y      Z        X      Y      Z
 1   8     0.00   0.00   0.07     0.00   0.00   0.07     0.00   0.00   0.05
 2   1     0.00   0.43  -0.56     0.00   0.43  -0.56     0.00   0.58  -0.40
 3   1     0.00  -0.43  -0.56     0.00  -0.43  -0.56     0.00  -0.58  -0.40
 - Thermochemistry -
";
    let g_vib = Vibrations::from_bytes(g_freq.as_bytes()).unwrap();
    assert_eq!(g_vib.program, Program::Gaussian);
    assert_eq!(g_vib.base_atoms.len(), 3);
    assert_eq!(g_vib.modes.len(), 3);
    assert_eq!(g_vib.imaginary_count(), 1);
    assert_eq!(g_vib.modes[0].symmetry, "B2");
    assert!((g_vib.modes[0].freq_cm1 - (-350.25)).abs() < 1e-2);
    assert!((g_vib.modes[1].ir_intensity.unwrap() - 72.34).abs() < 1e-2);

    // 2. ORCA Freq (6 mode tịnh tiến/quay = 0 bị lọc bỏ, giữ 3 mode thật + IR SPECTRUM)
    let o_freq = "\
 * O   R   C   A *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O     0.000000    0.000000    0.117000
  H     0.000000    0.757000   -0.468000
  H     0.000000   -0.757000   -0.468000

-----------------------
VIBRATIONAL FREQUENCIES
-----------------------
   0:       0.00 cm**-1
   1:       0.00 cm**-1
   2:       0.00 cm**-1
   3:       0.00 cm**-1
   4:       0.00 cm**-1
   5:       0.00 cm**-1
   6:    -410.50 cm**-1 ***imaginary mode***
   7:    1620.00 cm**-1
   8:    3780.00 cm**-1

------------
NORMAL MODES
------------
              6          7          8
  0       0.000000   0.000000   0.000000
  1       0.000000   0.000000   0.000000
  2       0.070000   0.070000   0.050000
  3       0.000000   0.000000   0.000000
  4       0.430000   0.430000   0.580000
  5      -0.560000  -0.560000  -0.400000
  6       0.000000   0.000000   0.000000
  7      -0.430000  -0.430000  -0.580000
  8      -0.560000  -0.560000  -0.400000

-----------
IR SPECTRUM
-----------
 Mode   freq       eps      Int      T**2         TX        TY        TZ
   cm**-1   L/(mol*cm) km/mol    a.u.
----------------------------------------------------------------------------
  6:   -410.50   0.010000   30.00  0.001000  ( 0.000000  0.000000  0.030000)
  7:   1620.00   0.020000   85.50  0.003000  ( 0.000000  0.000000  0.050000)
  8:   3780.00   0.005000   18.25  0.000500  ( 0.000000  0.010000  0.000000)
";
    let o_vib = Vibrations::from_bytes(o_freq.as_bytes()).unwrap();
    assert_eq!(o_vib.program, Program::Orca);
    assert_eq!(o_vib.modes.len(), 3);
    assert_eq!(o_vib.imaginary_count(), 1);
    assert!((o_vib.modes[1].freq_cm1 - 1620.0).abs() < 1e-2);
    assert!((o_vib.modes[1].ir_intensity.unwrap() - 85.50).abs() < 1e-2);

    // 3. Kiểm tra animation, khôi phục cân bằng, vector 3D, bảng Vibrations, phổ IR và CSV
    let mut app = App::new();
    app.vib.vibrations = Some(g_vib);
    app.vib_win.win.size = (540, 520);
    app.ir.win.size = (680, 400);
    app.view.size = 2.0;

    // Nhấp vào dòng thứ 2 (mode #2: 1638.45 cm-1) trong bảng tần số
    let lay = app.vib_layout(540, 520, 1);
    assert!(lay.scale_r.0 + lay.scale_r.2 < 540);
    app.vib_win.win.mouse = (120.0, (lay.table_top + lay.row_h + lay.row_h / 2) as f32);
    assert!(app.click_vib());
    assert_eq!(app.vib.mode, Some(1));
    assert!(app.vib.playing);

    // Tại pha pi/2, nguyên tử H phải dịch chuyển đúng biên độ `vib_amp`
    let eq_h = app.mol.atoms[1].p;
    app.vib.phase = std::f32::consts::FRAC_PI_2;
    app.apply_vib_frame();
    let distorted_h = app.mol.atoms[1].p;
    assert!(len(sub(distorted_h, eq_h)) > 0.35);

    // Nhấn Pause phải giữ nguyên pha và hình học biến dạng để xuất tọa độ
    app.vib_win.win.mouse = ((lay.play_r.0 + lay.play_r.2 / 2) as f32, (lay.play_r.1 + lay.play_r.3 / 2) as f32);
    assert!(app.click_vib());
    assert!(!app.vib.playing);
    assert!((app.vib.phase - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
    assert!(len(sub(app.mol.atoms[1].p, distorted_h)) < 1e-6);
    let paused_xyz = export::format_xyz(&app.mol.atoms, app.mol.origin);
    assert!(paused_xyz.contains(&format!("{:.6}", distorted_h[0] + app.mol.origin[0])));

    // Bật mũi tên vector 3D và kiểm tra dựng ảnh không lỗi
    app.vib_win.win.mouse = ((lay.vec_r.0 + lay.vec_r.2 / 2) as f32, (lay.vec_r.1 + lay.vec_r.3 / 2) as f32);
    assert!(app.click_vib());
    assert!(app.vib.vectors);
    let main_px = render(&mut app, 400, 400);
    assert!(main_px.iter().any(|&c| c != 0xffffff));

    // Nhấp ô Scale -> tự chọn toàn bộ "1.0000", bấm Delete rồi nhập 0.9614
    app.vib_win.win.mouse = ((lay.scale_r.0 + lay.scale_r.2 / 2) as f32, (lay.scale_r.1 + lay.scale_r.3 / 2) as f32);
    assert!(app.vib_mouse_down());
    assert!(app.vib_mouse_up());
    assert_eq!(app.vib.scale_input.as_ref().map(|i| i.text.as_str()), Some("1.0000"));
    assert_eq!(app.vib.scale_input.as_ref().map(|i| i.sel_range()), Some((0, 6)));
    assert!(app.handle_vib_scale_key(&Key::Named(NamedKey::Delete)));
    assert_eq!(app.vib.scale_input.as_ref().map(|i| i.text.as_str()), Some(""));
    for ch in ["0", ".", "9", "6", "1", "9"] {
        assert!(app.handle_vib_scale_key(&Key::Character(ch.into())));
    }
    // Dùng phím mũi tên trái + Delete để sửa chữ số cuối '9' thành '4' -> "0.9614"
    assert!(app.handle_vib_scale_key(&Key::Named(NamedKey::ArrowLeft)));
    assert!(app.handle_vib_scale_key(&Key::Named(NamedKey::Delete)));
    assert!(app.handle_vib_scale_key(&Key::Character("4".into())));
    assert_eq!(app.vib.scale_input.as_ref().map(|i| i.text.as_str()), Some("0.9614"));

    // Kiểm tra kéo chuột bôi đen toàn bộ văn bản trong ô Scale (từ phải sang trái)
    app.vib_win.win.mouse = ((lay.scale_r.0 + 70) as f32, (lay.scale_r.1 + 10) as f32);
    assert!(app.vib_mouse_down());
    app.vib_win.win.mouse = ((lay.scale_r.0 + 4) as f32, (lay.scale_r.1 + 10) as f32);
    assert!(app.vib_mouse_move());
    assert!(app.vib_mouse_up());
    assert_eq!(app.vib.scale_input.as_ref().map(|i| i.sel_range()), Some((0, 6)));

    assert!(app.handle_vib_scale_key(&Key::Named(NamedKey::Enter)));
    assert!(app.vib.scale_input.is_none());
    assert!((app.vib.scale_factor - 0.9614).abs() < 1e-4);
    assert!(app.message.contains("1575.21") && app.message.contains("x0.9614"));

    // Kiểm tra đường phổ IR dịch chuyển đúng về đỉnh đã hiệu chỉnh (1638.45 * 0.9614 = 1575.21 cm-1)
    let vib_ref = app.vib.vibrations.as_ref().unwrap();
    assert!(vib_ref.ir_intensity_at(1638.45 * 0.9614, 24.0, 0.9614) > 70.0);
    assert!(vib_ref.ir_intensity_at(1638.45, 24.0, 0.9614) < 5.0);

    // Bật cửa sổ phổ IR bằng nút [IR], nhấp gần đỉnh 3802.12 * 0.9614 = 3655.36 cm-1 để nhảy sang mode #3
    app.vib_win.win.mouse = ((lay.ir_r.0 + lay.ir_r.2 / 2) as f32, (lay.ir_r.1 + lay.ir_r.3 / 2) as f32);
    assert!(app.click_vib());
    assert!(app.ir.want);

    let ir_lay = app.ir_layout(680, 400, 1);
    let (nu_min, nu_max) = app.ir_wavenumber_range();
    let x_3802_scaled = ir_lay.plot_r.0 as f32 + ((nu_max - 3802.12 * 0.9614) / (nu_max - nu_min)) * ir_lay.plot_r.2 as f32;
    app.ir.win.mouse = (x_3802_scaled, (ir_lay.plot_r.1 + ir_lay.plot_r.3 / 2) as f32);
    assert!(app.click_ir());
    assert_eq!(app.vib.mode, Some(2));

    // Chuyển đổi Absorb <-> Trans %, bật/tắt vạch phổ dọc (Sticks) và lưới nền (Grid)
    assert!(!app.ir.transmittance);
    app.ir.win.mouse = ((ir_lay.mode_r.0 + ir_lay.mode_r.2 / 2) as f32, (ir_lay.mode_r.1 + ir_lay.mode_r.3 / 2) as f32);
    assert!(app.click_ir());
    assert!(app.ir.transmittance);

    assert!(app.ir.show_sticks && app.ir.show_grid);
    app.ir.win.mouse = ((ir_lay.sticks_r.0 + ir_lay.sticks_r.2 / 2) as f32, (ir_lay.sticks_r.1 + ir_lay.sticks_r.3 / 2) as f32);
    assert!(app.click_ir());
    assert!(!app.ir.show_sticks);
    app.ir.win.mouse = ((ir_lay.grid_r.0 + ir_lay.grid_r.2 / 2) as f32, (ir_lay.grid_r.1 + ir_lay.grid_r.3 / 2) as f32);
    assert!(app.click_ir());
    assert!(!app.ir.show_grid);

    // Khi tắt Sticks & Grid, giữa đỉnh chọn không còn đường thẳng đứng màu cam kéo xuống đáy
    app.ir.transmittance = false;
    let mut clean_px = vec![0xffffffu32; 680 * 400];
    let mut clean_buf = Buffers::default();
    let mut clean_can = Canvas { px: &mut clean_px, buf: &mut clean_buf, w: 680, h: 400 };
    app.paint_ir(&mut clean_can, 1);
    let mid_y = (ir_lay.plot_r.1 + ir_lay.plot_r.3 * 3 / 4) as usize;
    let peak_x = x_3802_scaled.round() as usize;
    assert_eq!(clean_px[mid_y * 680 + peak_x], 0xffffff, "vertical stick line should be hidden");

    // Kiểm tra xuất CSV tần số (cả gốc và đã scale) & IR
    let csv = export::format_vibrations_csv(app.vib.vibrations.as_ref().unwrap(), app.vib.scale_factor);
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0], "Mode,Frequency_cm-1,Scaled_Freq_cm-1,Symmetry,IR_Intensity_km_mol");
    let cols: Vec<&str> = lines[2].split(',').collect();
    assert_eq!(cols[1], "1638.4500");
    assert!((cols[2].parse::<f32>().unwrap() - 1638.45 * 0.9614).abs() < 1e-3, "got: {}", lines[2]);
    assert_eq!(cols[3], "A1");
    assert_eq!(cols[4], "72.3400");

    // Kiểm tra bấm Esc hủy chỉnh sửa Scale không đóng cửa sổ và giữ nguyên giá trị cũ
    app.vib_win.win.mouse = ((lay.scale_r.0 + lay.scale_r.2 / 2) as f32, (lay.scale_r.1 + lay.scale_r.3 / 2) as f32);
    assert!(app.click_vib());
    assert!(app.handle_vib_scale_key(&Key::Character("0".into())));
    assert!(app.handle_vib_scale_key(&Key::Named(NamedKey::Escape)));
    assert!(app.vib.scale_input.is_none());
    assert!((app.vib.scale_factor - 0.9614).abs() < 1e-4);

    // Kiểm tra dừng dao động khôi phục đúng vị trí cân bằng
    app.stop_vibration_and_restore();
    assert!(len(sub(app.mol.atoms[1].p, eq_h)) < 1e-4);

    // Vẽ thử cửa sổ Vibrations và cửa sổ IR Spectrum nếu có yêu cầu kiểm tra trực quan
    if let Ok(dir) = std::env::var("CMDVIEW_TEST_VIB_DIR") {
        app.select_vib_mode(1);
        app.vib.vectors = true;
        let mut vpx = vec![0xffffffu32; 480 * 520];
        let mut vbuf = Buffers::default();
        let mut vcan = Canvas { px: &mut vpx, buf: &mut vbuf, w: 480, h: 520 };
        app.paint_vib(&mut vcan, 1);
        export::save_png(Path::new(&format!("{dir}/vib_table.png")), 480, 520, &vpx, 96).unwrap();

        app.ir.transmittance = false;
        app.ir.show_sticks = false;
        app.ir.show_grid = false;
        let mut ipx = vec![0xffffffu32; 680 * 400];
        let mut ibuf = Buffers::default();
        let mut ican = Canvas { px: &mut ipx, buf: &mut ibuf, w: 680, h: 400 };
        app.paint_ir(&mut ican, 1);
        export::save_png(Path::new(&format!("{dir}/ir_spectrum_clean.png")), 680, 400, &ipx, 96).unwrap();

        app.ir.show_sticks = true;
        app.ir.show_grid = true;
        ipx.fill(0xffffff);
        let mut ican2 = Canvas { px: &mut ipx, buf: &mut ibuf, w: 680, h: 400 };
        app.paint_ir(&mut ican2, 1);
        export::save_png(Path::new(&format!("{dir}/ir_spectrum.png")), 680, 400, &ipx, 96).unwrap();

        let mpx = render(&mut app, 600, 480);
        export::save_png(Path::new(&format!("{dir}/vib_3d_vectors.png")), 600, 480, &mpx, 96).unwrap();
    }
}
