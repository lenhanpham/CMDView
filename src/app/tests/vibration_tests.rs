use super::render;
use crate::app::App;
use crate::chem::{len, sub};
use crate::io::export;
use crate::render::{Buffers, Canvas};
use crate::io::trajectory::Program;
use crate::io::vibrations::{SpectrumKind, Vibrations};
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
    app.spectra.win.size = (700, 420);
    app.view.size = 2.0;

    // Nhấp vào dòng thứ 2 (mode #2: 1638.45 cm-1) trong bảng tần số
    let lay = app.vib_layout(540, 520, 1.0);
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

    // Bật cửa sổ phổ Spectra bằng nút [Spectra], mặc định IR; nút Raman phải vô hiệu hóa vì không có dữ liệu Raman
    app.vib_win.win.mouse = ((lay.spectra_r.0 + lay.spectra_r.2 / 2) as f32, (lay.spectra_r.1 + lay.spectra_r.3 / 2) as f32);
    assert!(app.click_vib());
    assert!(app.spectra.want);
    assert_eq!(app.spectra.kind, SpectrumKind::Ir);
    assert!(!app.has_raman());

    let sp_lay = app.spectra_layout(700, 420, 1.0);
    // Nhấp vào nút Raman khi bị vô hiệu hóa không đổi sang Raman
    app.spectra.win.mouse = ((sp_lay.raman_r.0 + sp_lay.raman_r.2 / 2) as f32, (sp_lay.raman_r.1 + sp_lay.raman_r.3 / 2) as f32);
    assert!(!app.click_spectra());
    assert_eq!(app.spectra.kind, SpectrumKind::Ir);

    // Trục số sóng đồng nhất 0 -> 4000 cm⁻¹ (tăng dần từ trái sang phải, giống GaussView)
    let (nu_min, nu_max) = app.spectra_wavenumber_range();
    let x_3802_scaled = sp_lay.plot_r.0 as f32 + ((3802.12 * 0.9614 - nu_min) / (nu_max - nu_min)) * sp_lay.plot_r.2 as f32;
    app.spectra.win.mouse = (x_3802_scaled, (sp_lay.plot_r.1 + sp_lay.plot_r.3 / 2) as f32);
    assert!(app.click_spectra());
    assert_eq!(app.vib.mode, Some(2));

    // Chuyển đổi Absorb <-> Trans %, bật/tắt vạch phổ dọc (Sticks) và lưới nền (Grid)
    assert!(!app.spectra.transmittance);
    app.spectra.win.mouse = ((sp_lay.mode_r.0 + sp_lay.mode_r.2 / 2) as f32, (sp_lay.mode_r.1 + sp_lay.mode_r.3 / 2) as f32);
    assert!(app.click_spectra());
    assert!(app.spectra.transmittance);

    assert!(app.spectra.show_sticks && app.spectra.show_grid);
    app.spectra.win.mouse = ((sp_lay.sticks_r.0 + sp_lay.sticks_r.2 / 2) as f32, (sp_lay.sticks_r.1 + sp_lay.sticks_r.3 / 2) as f32);
    assert!(app.click_spectra());
    assert!(!app.spectra.show_sticks);
    app.spectra.win.mouse = ((sp_lay.grid_r.0 + sp_lay.grid_r.2 / 2) as f32, (sp_lay.grid_r.1 + sp_lay.grid_r.3 / 2) as f32);
    assert!(app.click_spectra());
    assert!(!app.spectra.show_grid);

    // Khi tắt Sticks & Grid, giữa đỉnh chọn không còn đường thẳng đứng màu cam kéo xuống đáy
    app.spectra.transmittance = false;
    let mut clean_px = vec![0xffffffu32; 700 * 420];
    let mut clean_buf = Buffers::default();
    let mut clean_can = Canvas { px: &mut clean_px, buf: &mut clean_buf, w: 700, h: 420 };
    app.paint_spectra(&mut clean_can, 1.0);
    let mid_y = (sp_lay.plot_r.1 + sp_lay.plot_r.3 * 3 / 4) as usize;
    let peak_x = x_3802_scaled.round() as usize;
    assert_eq!(clean_px[mid_y * 700 + peak_x], 0xffffff, "vertical stick line should be hidden");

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

    // Kiểm tra chỉnh sửa trực tiếp biên độ (Amp) giống như ô Scale, rồi khôi phục bằng nút +/-
    app.vib_win.win.mouse = ((lay.amp_r.0 + lay.amp_r.2 / 2) as f32, (lay.amp_r.1 + lay.amp_r.3 / 2) as f32);
    assert!(app.vib_mouse_down());
    assert!(app.vib_mouse_up());
    assert_eq!(app.vib.amp_input.as_ref().map(|i| i.text.as_str()), Some("0.45"));
    assert_eq!(app.vib.amp_input.as_ref().map(|i| i.sel_range()), Some((0, 4)));
    assert!(app.handle_vib_amp_key(&Key::Named(NamedKey::Delete)));
    for ch in ["0", ".", "8", "5"] {
        assert!(app.handle_vib_amp_key(&Key::Character(ch.into())));
    }
    assert!(app.handle_vib_amp_key(&Key::Named(NamedKey::Enter)));
    assert!(app.vib.amp_input.is_none());
    assert!((app.vib.amp - 0.85).abs() < 1e-4);

    // Bấm Esc hủy chỉnh sửa Amp giữ nguyên 0.85; bấm nút '-' giảm xuống 0.75
    assert!(app.vib_mouse_down());
    assert!(app.vib_mouse_up());
    assert!(app.handle_vib_amp_key(&Key::Character("1".into())));
    assert!(app.handle_vib_amp_key(&Key::Named(NamedKey::Escape)));
    assert!(app.vib.amp_input.is_none());
    assert!((app.vib.amp - 0.85).abs() < 1e-4);

    app.vib_win.win.mouse = ((lay.minus_r.0 + lay.minus_r.2 / 2) as f32, (lay.minus_r.1 + lay.minus_r.3 / 2) as f32);
    assert!(app.click_vib());
    assert!((app.vib.amp - 0.75).abs() < 1e-4);

    // Kiểm tra dừng dao động khôi phục đúng vị trí cân bằng
    app.stop_vibration_and_restore();
    assert!(len(sub(app.mol.atoms[1].p, eq_h)) < 1e-4);

    // Vẽ thử cửa sổ Vibrations và cửa sổ Spectra nếu có yêu cầu kiểm tra trực quan
    if let Ok(dir) = std::env::var("CMDVIEW_TEST_VIB_DIR") {
        app.select_vib_mode(1);
        app.vib.vectors = true;
        let mut vpx = vec![0xffffffu32; 540 * 520];
        let mut vbuf = Buffers::default();
        let mut vcan = Canvas { px: &mut vpx, buf: &mut vbuf, w: 540, h: 520 };
        app.paint_vib(&mut vcan, 1.0);
        export::save_png(Path::new(&format!("{dir}/vib_table.png")), 540, 520, &vpx, 96).unwrap();

        app.spectra.transmittance = false;
        app.spectra.show_sticks = false;
        app.spectra.show_grid = false;
        let mut ipx = vec![0xffffffu32; 700 * 420];
        let mut ibuf = Buffers::default();
        let mut ican = Canvas { px: &mut ipx, buf: &mut ibuf, w: 700, h: 420 };
        app.paint_spectra(&mut ican, 1.0);
        export::save_png(Path::new(&format!("{dir}/ir_spectrum_clean.png")), 700, 420, &ipx, 96).unwrap();

        app.spectra.show_sticks = true;
        app.spectra.show_grid = true;
        ipx.fill(0xffffff);
        let mut ican2 = Canvas { px: &mut ipx, buf: &mut ibuf, w: 700, h: 420 };
        app.paint_spectra(&mut ican2, 1.0);
        export::save_png(Path::new(&format!("{dir}/ir_spectrum.png")), 700, 420, &ipx, 96).unwrap();

        let mpx = render(&mut app, 600, 480);
        export::save_png(Path::new(&format!("{dir}/vib_3d_vectors.png")), 600, 480, &mpx, 96).unwrap();
    }
}

#[test]
fn raman_spectra_gaussian_orca_parsing_switching_ui_and_csv() {
    // 1. Gaussian 16 water-raman.log (3 modes với cả IR và Raman Activity)
    let water = Vibrations::from_file(Path::new("tests/gaussian_outputs/water-raman.log")).unwrap();
    assert_eq!(water.program, Program::Gaussian);
    assert_eq!(water.modes.len(), 3);
    assert!(water.has_ir_intensities());
    assert!(water.has_raman_activities());
    assert!((water.modes[0].freq_cm1 - 1725.1382).abs() < 1e-2);
    assert!((water.modes[0].raman_activity.unwrap() - 7.1713).abs() < 1e-2);
    assert!((water.modes[1].raman_activity.unwrap() - 74.5615).abs() < 1e-2);
    assert!((water.modes[2].raman_activity.unwrap() - 37.2721).abs() < 1e-2);

    // 2. Gaussian 09 2-methyloxirane_Raman.out (.out extension) và Gaussian 16 raman.log (nhiều block)
    let oxirane = Vibrations::from_file(Path::new("tests/gaussian_outputs/2-methyloxirane_Raman.out")).unwrap();
    assert_eq!(oxirane.program, Program::Gaussian);
    assert!(oxirane.has_raman_activities());
    assert_eq!(oxirane.modes.len(), 24);
    assert!((oxirane.modes[0].raman_activity.unwrap() - 0.1552).abs() < 1e-2);

    let cluster = Vibrations::from_file(Path::new("tests/gaussian_outputs/raman.log")).unwrap();
    assert_eq!(cluster.program, Program::Gaussian);
    assert!(cluster.has_raman_activities());
    assert!(cluster.modes.len() >= 48);
    assert!((cluster.modes[0].raman_activity.unwrap() - 6.8374).abs() < 1e-2);

    // 3. ORCA raman-orca.out (RAMAN SPECTRUM section)
    let orca = Vibrations::from_file(Path::new("tests/Orca_outputs/raman-orca.out")).unwrap();
    assert_eq!(orca.program, Program::Orca);
    assert_eq!(orca.modes.len(), 3);
    assert!(orca.has_ir_intensities());
    assert!(orca.has_raman_activities());
    assert!((orca.modes[0].ir_intensity.unwrap() - 170.81).abs() < 1e-2);
    assert!((orca.modes[1].ir_intensity.unwrap() - 33.55).abs() < 1e-2);
    assert!((orca.modes[2].ir_intensity.unwrap() - 270.58).abs() < 1e-2);
    assert!((orca.modes[0].raman_activity.unwrap() - 13.311743).abs() < 1e-2);
    assert!((orca.modes[1].raman_activity.unwrap() - 270.981350).abs() < 1e-2);
    assert!((orca.modes[2].raman_activity.unwrap() - 78.449395).abs() < 1e-2);

    // 4. Kiểm tra CSV tự động thêm cột Raman_Activity_A4_amu khi có dữ liệu Raman
    let csv = export::format_vibrations_csv(&water, 1.0);
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(
        lines[0],
        "Mode,Frequency_cm-1,Scaled_Freq_cm-1,Symmetry,IR_Intensity_km_mol,Raman_Activity_A4_amu"
    );
    let row2: Vec<&str> = lines[2].split(',').collect();
    assert_eq!(row2.len(), 6);
    assert!((row2[5].parse::<f32>().unwrap() - 74.5615).abs() < 1e-3);

    // 5. Mở cửa sổ Spectra từ Vibrations: mặc định IR, nhấp nút Raman để chuyển sang Raman
    let mut app = App::new();
    app.vib.vibrations = Some(water);
    app.vib_win.win.size = (540, 520);
    app.spectra.win.size = (700, 420);

    let vlay = app.vib_layout(540, 520, 1.0);
    app.vib_win.win.mouse = ((vlay.spectra_r.0 + vlay.spectra_r.2 / 2) as f32, (vlay.spectra_r.1 + vlay.spectra_r.3 / 2) as f32);
    assert!(app.click_vib());
    assert!(app.spectra.want);
    assert_eq!(app.spectra.kind, SpectrumKind::Ir);

    // Nhấp nút Raman trong cửa sổ Spectra -> chuyển sang Raman, nút Absorb/Trans % bị vô hiệu hóa
    let slay = app.spectra_layout(700, 420, 1.0);
    app.spectra.win.mouse = ((slay.raman_r.0 + slay.raman_r.2 / 2) as f32, (slay.raman_r.1 + slay.raman_r.3 / 2) as f32);
    assert!(app.click_spectra());
    assert_eq!(app.spectra.kind, SpectrumKind::Raman);
    assert_eq!(app.spectra_window_title(), "CMDView — Spectra (Raman)");
    assert!(!app.spectra_enabled_mask()[4]);

    // Nhấp nút Absorb/Trans % khi đang ở chế độ Raman không thay đổi transmittance
    app.spectra.win.mouse = ((slay.mode_r.0 + slay.mode_r.2 / 2) as f32, (slay.mode_r.1 + slay.mode_r.3 / 2) as f32);
    assert!(!app.click_spectra());
    assert!(!app.spectra.transmittance);

    // Kiểm tra cường độ Raman Lorentzian tại đỉnh 3826.03 cm-1 (> 70) và nhấp đỉnh chọn mode #2 (index 1)
    let vib_ref = app.vib.vibrations.as_ref().unwrap();
    assert!(vib_ref.spectrum_intensity_at(SpectrumKind::Raman, 3826.0263, 24.0, 1.0) > 70.0);
    let (nu_min, nu_max) = app.spectra_wavenumber_range();
    let x_peak = slay.plot_r.0 as f32 + ((3826.0263 - nu_min) / (nu_max - nu_min)) * slay.plot_r.2 as f32;
    app.spectra.win.mouse = (x_peak, (slay.plot_r.1 + slay.plot_r.3 / 2) as f32);
    assert!(app.click_spectra());
    assert_eq!(app.vib.mode, Some(1));
    assert!(app.message.contains("Raman: 74.6 A^4/amu"));

    // Vẽ cửa sổ Spectra ở chế độ Raman: nút Raman màu Active (#2563EB), nút Absorb màu Disabled (#F8FAFC), đường phổ màu xanh dương (#2563EB)
    let mut spx = vec![0xffffffu32; 700 * 420];
    let mut sbuf = Buffers::default();
    let mut scan = Canvas { px: &mut spx, buf: &mut sbuf, w: 700, h: 420 };
    app.paint_spectra(&mut scan, 1.0);
    assert_eq!(spx[((slay.raman_r.1 + 4) * 700 + slay.raman_r.0 + 4) as usize], 0x2563eb);
    assert_eq!(spx[((slay.ir_r.1 + 4) * 700 + slay.ir_r.0 + 4) as usize], 0xf3f4f6);
    assert_eq!(spx[((slay.mode_r.1 + 4) * 700 + slay.mode_r.0 + 4) as usize], 0xf8fafc);

    // Vẽ bảng Vibrations có cột Raman không lỗi
    let mut vpx = vec![0xffffffu32; 540 * 520];
    let mut vbuf = Buffers::default();
    let mut vcan = Canvas { px: &mut vpx, buf: &mut vbuf, w: 540, h: 520 };
    app.paint_vib(&mut vcan, 1.0);
    assert!(vpx.iter().any(|&c| c != 0xffffff));

    // Kiểm tra điều hướng Tab trong cửa sổ Spectra bỏ qua nút Absorb khi đang xem Raman
    let mask = app.spectra_enabled_mask();
    app.spectra.win.btn_focus = Some(3); // Sticks
    assert!(app.spectra.win.step_toolbar_focus_enabled(&mask, 1));
    assert_eq!(app.spectra.win.btn_focus, Some(5)); // Nhảy qua 4 (mode_r disabled) sang 5 (PNG)

    // 6. Gaussian HPModes + standard merge giữ nguyên Raman activity
    let hp_merged = "\
 Entering Gaussian System
                     Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
  1          8           0        0.000000    0.000000    0.000000
  2          1           0        0.000000    0.000000    1.000000
 ---------------------------------------------------------------------
 Harmonic frequencies (cm**-1), IR intensities (KM/Mole), Raman scattering
                           1
                          SG
 Frequencies ---   3500.0000
 Reduced masses ---   1.0000
 Force constants ---  7.0000
 IR Intensities ---  25.0000
 Coord Atom Element:
   3     1     8       0.10000
   3     2     1      -0.90000
                  1
                 SG
 Frequencies --  3500.0000
 Red. masses --     1.0000
 Frc consts  --     7.0000
 IR Inten    --    25.0000
 Raman Activ --    42.5000
  Atom  AN      X      Y      Z
 1   8     0.00   0.00   0.10
 2   1     0.00   0.00  -0.90
 - Thermochemistry -
";
    let hp_vib = Vibrations::from_bytes(hp_merged.as_bytes()).unwrap();
    assert_eq!(hp_vib.modes.len(), 1);
    assert!((hp_vib.modes[0].ir_intensity.unwrap() - 25.0).abs() < 1e-2);
    assert!((hp_vib.modes[0].raman_activity.unwrap() - 42.5).abs() < 1e-2);

    // 7. Đọc ngược theo khối 64 KB qua nhiều chunk (> 256 KB dữ liệu tối ưu hóa giả lập phía trước)
    let mut big_g = String::from(" Entering Gaussian System\n");
    // Chèn một khối tần số cũ ở đầu file để xác nhận trình đọc chọn khối cuối cùng
    big_g.push_str(
        " Standard orientation:\n ---------------------------------------------------------------------\n \
         Center Atomic Atomic Coordinates (Angstroms)\n Number Number Type X Y Z\n \
         ---------------------------------------------------------------------\n \
         1 8 0 0.0 0.0 0.0\n 2 1 0 0.0 0.0 1.0\n \
         ---------------------------------------------------------------------\n \
         Harmonic frequencies (cm**-1)\n 1\n A\n Frequencies -- 1111.0\n IR Inten -- 1.0\n \
         Atom AN X Y Z\n 1 8 0.0 0.0 0.1\n 2 1 0.0 0.0 -0.9\n - Thermochemistry -\n",
    );
    // Đệm > 256 KB (> 4 khối 64 KB)
    for step in 0..4500 {
        big_g.push_str(&format!(" SCF Done:  E(RB3LYP) =  -76.4{:05}     A.U. after 10 cycles\n", step));
    }
    big_g.push_str(
        " Standard orientation:\n ---------------------------------------------------------------------\n \
         Center Atomic Atomic Coordinates (Angstroms)\n Number Number Type X Y Z\n \
         ---------------------------------------------------------------------\n \
         1 8 0 0.0 0.0 0.0\n 2 1 0 0.0 0.0 0.96\n \
         ---------------------------------------------------------------------\n \
         Harmonic frequencies (cm**-1), IR intensities (KM/Mole), Raman scattering\n \
         1\n SG\n Frequencies -- 3650.0000\n IR Inten -- 55.0000\n Raman Activ -- 88.0000\n \
         Atom AN X Y Z\n 1 8 0.00 0.00 0.10\n 2 1 0.00 0.00 -0.90\n - Thermochemistry -\n",
    );
    assert!(big_g.len() > 256 * 1024);
    let big_gv = Vibrations::from_bytes(big_g.as_bytes()).unwrap();
    assert_eq!(big_gv.modes.len(), 1);
    assert!((big_gv.modes[0].freq_cm1 - 3650.0).abs() < 1e-2);
    assert!((big_gv.modes[0].raman_activity.unwrap() - 88.0).abs() < 1e-2);

    // Tương tự cho ORCA (> 256 KB đệm phía trước)
    let mut big_o = String::from(" * O   R   C   A *\n");
    for step in 0..7000 {
        big_o.push_str(&format!(" FINAL SINGLE POINT ENERGY     -76.4{:05}\n", step));
    }
    big_o.push_str(
        "CARTESIAN COORDINATES (ANGSTROEM)\n---------------------------------\n\
         O 0.0 0.0 0.0\n H 0.0 0.0 0.96\n\n\
         VIBRATIONAL FREQUENCIES\n-----------------------\n\
         0: 0.00 cm**-1\n 1: 3650.00 cm**-1\n\n\
         NORMAL MODES\n------------\n 1\n \
         0 0.0\n 1 0.0\n 2 0.1\n 3 0.0\n 4 0.0\n 5 -0.9\n\n\
         IR SPECTRUM\n-----------\n Mode freq eps Int T**2\n ---------------\n 1: 3650.00 0.01 55.00 0.001\n\n\
         RAMAN SPECTRUM\n--------------\n Mode freq (cm**-1) Activity Depolarization\n ---------------\n 1: 3650.00 88.00 0.25\n",
    );
    assert!(big_o.len() > 256 * 1024);
    let big_ov = Vibrations::from_bytes(big_o.as_bytes()).unwrap();
    assert_eq!(big_ov.modes.len(), 1);
    assert!((big_ov.modes[0].freq_cm1 - 3650.0).abs() < 1e-2);
    assert!((big_ov.modes[0].ir_intensity.unwrap() - 55.0).abs() < 1e-2);
    assert!((big_ov.modes[0].raman_activity.unwrap() - 88.0).abs() < 1e-2);
}

#[test]
fn vasp_dynmat_vibrations_parse_and_animate() {
    let vib = Vibrations::from_file(Path::new("tests/vasp_6_imine/vasprun.xml"))
        .expect("vasprun.xml with <dynmat> must parse vibrations");
    assert_eq!(vib.program, Program::Vasp);
    assert_eq!(vib.base_atoms.len(), 5);
    assert_eq!(vib.modes.len(), 15);
    // Sorted ascending: 3 imaginary modes first (-48.12, -38.58, -27.47 cm-1), N-H stretch 3344.20 cm-1 last
    assert_eq!(vib.imaginary_count(), 3);
    assert!((vib.modes[0].freq_cm1 - (-48.1245)).abs() < 0.05, "mode 0 = {}", vib.modes[0].freq_cm1);
    assert!((vib.modes[14].freq_cm1 - 3344.1985).abs() < 0.05, "mode 14 = {}", vib.modes[14].freq_cm1);
    // Highest stretch (3344 cm-1) is localized on N-H (atom 4 = H has max normalized displacement = 1.0)
    let h_disp = vib.modes[14].disp[4];
    let h_mag = (h_disp[0] * h_disp[0] + h_disp[1] * h_disp[1] + h_disp[2] * h_disp[2]).sqrt();
    assert!((h_mag - 1.0).abs() < 1e-3, "expected H atom 4 to dominate N-H stretch, mag={h_mag}");

    // End-to-end App workflow: open vasprun.xml -> toggle_vibrations -> select mode -> animate & paint
    let mut app = App::new();
    app.open(Path::new("tests/vasp_6_imine/vasprun.xml"));
    app.toggle_vibrations();
    assert!(app.vib_win.want);
    assert!(app.vib.vibrations.is_some());
    app.select_vib_mode(14);
    assert!(app.message.contains("3344.20 cm-1"));
    app.vib.phase = std::f32::consts::FRAC_PI_2;
    app.apply_vib_frame();

    let mut vpx = vec![0xffffffu32; 540 * 520];
    let mut vbuf = Buffers::default();
    let mut vcan = Canvas { px: &mut vpx, buf: &mut vbuf, w: 540, h: 520 };
    app.paint_vib(&mut vcan, 1.0);
    assert!(vpx.iter().any(|&c| c != 0xffffff));
}

#[test]
fn molden_vibrations_parse_openmolcas_and_molpro_with_bohr_fr_coord_and_zero_mode_filtering() {
    // 1. OpenMolcas 2b1.freq.molden: 3 modes, IR intensities [3.2711, 4.1168, 3.0378], [FR-COORD] in Bohr
    let v_om = Vibrations::from_file(Path::new("tests/molcas-molpro/2b1.freq.molden")).unwrap();
    assert_eq!(v_om.program, Program::Molden);
    assert_eq!(v_om.base_atoms.len(), 4);
    assert!(
        (v_om.base_atoms[0].p[2] - (-4.142621859350546e-2 * crate::chem::grid::BOHR_TO_ANG) as f32).abs() < 1e-6
    );
    assert_eq!(v_om.modes.len(), 3);
    assert!((v_om.modes[0].freq_cm1 - 215.69862).abs() < 1e-2);
    assert!((v_om.modes[0].ir_intensity.unwrap() - 3.271135).abs() < 1e-4);
    assert!(v_om.has_ir_intensities());
    assert!(!v_om.has_raman_activities());

    // 2. Molpro h2co_freq.molden: 12 raw modes (6 leading 0.00 trans/rot modes filtered -> 6 real modes 1..=6),
    // and [FR-COORD] (Bohr) matches [Atoms] Angs within 1e-5 A!
    let v_mp = Vibrations::from_file(Path::new("tests/molcas-molpro/h2co_freq.molden")).unwrap();
    assert_eq!(v_mp.program, Program::Molden);
    assert_eq!(v_mp.base_atoms.len(), 4);
    assert!((v_mp.base_atoms[0].p[2] - (-0.608_350_2)).abs() < 1e-5);
    assert_eq!(v_mp.modes.len(), 6);
    assert_eq!(v_mp.modes[0].index, 1);
    assert!((v_mp.modes[0].freq_cm1 - 1325.11).abs() < 1e-2);
    assert!((v_mp.modes[5].freq_cm1 - 3183.20).abs() < 1e-2);

    // 3. Imaginary mode + 2-column [INT] (IR + Raman) + standalone [RAMAN] override
    let syn = b"[Molden Format]\n[FREQ]\n-412.5\n0.00\n1520.0\n[INT]\n12.0 5.5\n0.0 0.0\n45.0 18.2\n[FR-COORD]\nC 0 0 0\nO 0 0 2.2\n[FR-NORM-COORD]\nvibration 1\n0 0 -0.5\n0 0 0.5\nvibration 2\n0 0 0\n0 0 0\nvibration 3\n0 0 0.4\n0 0 -0.4\n";
    let v_syn = Vibrations::from_bytes(syn).unwrap();
    assert_eq!(v_syn.modes.len(), 2);
    assert_eq!(v_syn.imaginary_count(), 1);
    assert!(v_syn.has_raman_activities());
    assert!((v_syn.modes[1].raman_activity.unwrap() - 18.2).abs() < 1e-4);

    // End-to-end App workflow on h2co_freq.molden: open -> toggle_vibrations -> paint_vib & paint_spectra
    let mut app = App::new();
    app.open(Path::new("tests/molcas-molpro/h2co_freq.molden"));
    app.toggle_vibrations();
    assert!(app.vib_win.want);
    app.select_vib_mode(3);
    assert!(app.message.contains("2012.94 cm-1"));
}

#[test]
fn comment4_vibrations_reject_f32_overflow_filter_dummy_displacements_and_bound_spectra_ticks() {
    use crate::chem::Atom;
    use crate::io::vibrations::VibMode;

    // 1. Frequency overflowing f32 (1e39 -> inf) must be rejected by the Molden vibration parser
    let overflow_molden = b"\
[Molden Format]
[FREQ]
1e39
[FR-COORD]
H 0.0 0.0 0.0
H 0.0 0.0 1.4
[FR-NORM-COORD]
vibration 1
0.0 0.0 -0.5
0.0 0.0  0.5
";
    assert!(
        Vibrations::from_bytes(overflow_molden).is_none(),
        "frequencies overflowing f32 must be rejected"
    );

    // 2. Dummy centers (Bq) in [FR-COORD] must filter the corresponding [FR-NORM-COORD] row
    let dummy_molden = b"\
[Molden Format]
[FREQ]
1500.0
[FR-COORD]
C  0.0 0.0 0.0
Bq 0.0 0.0 1.0
H  0.0 0.0 2.0
[FR-NORM-COORD]
vibration 1
1.0 0.0 0.0
0.0 0.0 0.0
0.0 0.0 1.0
";
    let v_dummy = Vibrations::from_bytes(dummy_molden).expect("parse Molden vibrations with Bq dummy");
    assert_eq!(v_dummy.base_atoms.len(), 2);
    assert_eq!(v_dummy.base_atoms[0].s, "C");
    assert_eq!(v_dummy.base_atoms[1].s, "H");
    assert_eq!(v_dummy.modes.len(), 1);
    assert!(
        (v_dummy.modes[0].disp[0][0] - 1.0).abs() < 1e-5,
        "C must keep row 0 displacement [1, 0, 0]"
    );
    assert!(
        (v_dummy.modes[0].disp[1][2] - 1.0).abs() < 1e-5,
        "H must keep row 2 displacement [0, 0, 1], not dummy row 1 [0, 0, 0]: got {:?}",
        v_dummy.modes[0].disp[1]
    );

    // 3. Large accepted finite f32 frequencies (e.g. 1e20 where nu + 500.0 == nu in f32) must terminate tick loops
    let mut app = App::new();
    app.vib.vibrations = Some(Vibrations {
        program: Program::Molden,
        base_atoms: vec![
            Atom { s: "H".into(), p: [0.0, 0.0, 0.0] },
            Atom { s: "H".into(), p: [0.0, 0.0, 0.74] },
        ],
        modes: vec![VibMode {
            index: 1,
            freq_cm1: 1.0e20_f32,
            symmetry: "A".into(),
            ir_intensity: Some(10.0),
            raman_activity: Some(5.0),
            disp: vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
        }],
    });
    app.spectra.win.size = (700, 420);
    let mut px = vec![0xffffff_u32; 700 * 420];
    let mut buf = Buffers::default();
    let mut can = Canvas { px: &mut px, buf: &mut buf, w: 700, h: 420 };
    app.paint_spectra(&mut can, 1.0);
    let doc = app.build_spectra_plot_doc().expect("spectra PlotDoc for large finite range");
    assert!(doc.texts.iter().all(|t| t.x.is_finite() && t.y.is_finite()));
}

#[test]
fn comment5_molden_vibrations_preserve_nan_and_overflow_intensity_slots() {
    // 1. [INT] row `NaN 5.5` followed by `20.0 18.2`: mode 1 must get None / Some(5.5), mode 2 must get Some(20.0) / Some(18.2)
    let int_nan_probe = b"\
[Molden Format]
[FREQ]
100.0
200.0
[INT]
NaN 5.5
20.0 18.2
[FR-COORD]
H 0.0 0.0 0.0
H 0.0 0.0 1.4
[FR-NORM-COORD]
vibration 1
0.0 0.0 -0.5
0.0 0.0  0.5
vibration 2
0.5 0.0  0.0
-0.5 0.0 0.0
";
    let v1 = Vibrations::from_bytes(int_nan_probe).expect("parse Molden vibrations with NaN IR slot");
    assert_eq!(v1.modes.len(), 2);
    assert_eq!(v1.modes[0].ir_intensity, None, "mode 1 NaN IR must preserve None slot");
    assert_eq!(v1.modes[0].raman_activity, Some(5.5), "mode 1 Raman column must parse independently of NaN IR");
    assert_eq!(v1.modes[1].ir_intensity, Some(20.0), "mode 2 IR must not shift into mode 1");
    assert_eq!(v1.modes[1].raman_activity, Some(18.2), "mode 2 Raman must not shift into mode 1");

    // 2. Standalone [RAMAN] with NaN / 1e39 must preserve slot alignment too
    let raman_nan_probe = b"\
[Molden Format]
[FREQ]
100.0
200.0
[RAMAN]
NaN
9.25
[FR-COORD]
H 0.0 0.0 0.0
H 0.0 0.0 1.4
[FR-NORM-COORD]
vibration 1
0.0 0.0 -0.5
0.0 0.0  0.5
vibration 2
0.5 0.0  0.0
-0.5 0.0 0.0
";
    let v2 = Vibrations::from_bytes(raman_nan_probe).expect("parse Molden vibrations with NaN Raman slot");
    assert_eq!(v2.modes.len(), 2);
    assert_eq!(v2.modes[0].raman_activity, None);
    assert_eq!(v2.modes[1].raman_activity, Some(9.25));
}

#[test]
fn comment6_molden_vibrations_reject_invalid_freq_and_use_unknown_symmetry_placeholder() {
    // 1. Invalid or NaN [FREQ] row must fail parsing instead of compacting and shifting mode 2 onto vibration 1
    for bad_freq in ["NaN", "bad_token"] {
        let probe = format!(
            "[Molden Format]\n\
             [FREQ]\n\
             {bad_freq}\n\
             200.0\n\
             [FR-COORD]\n\
             H 0.0 0.0 0.0\n\
             H 0.0 0.0 1.4\n\
             [FR-NORM-COORD]\n\
             vibration 1\n\
             0.0 0.0 -0.5\n\
             0.0 0.0  0.5\n\
             vibration 2\n\
             0.5 0.0  0.0\n\
             -0.5 0.0 0.0\n"
        );
        assert!(
            Vibrations::from_bytes(probe.as_bytes()).is_none(),
            "invalid [FREQ] token '{bad_freq}' must fail parsing instead of shifting mode alignment"
        );
    }

    // 2. Molden modes without symmetry labels must report "-" rather than fabricated "A"
    let v_om = Vibrations::from_file(Path::new("tests/molcas-molpro/2b1.freq.molden")).unwrap();
    assert!(
        v_om.modes.iter().all(|m| m.symmetry == "-"),
        "Molden vibrations without symmetry labels must use '-' placeholder, got {:?}",
        v_om.modes[0].symmetry
    );
}
