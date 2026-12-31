use super::{load_xyz, render};
use crate::app::{App, Style};
use crate::chem::{len, sub};
use crate::io::dcd::{self, tests::build_synthetic_dcd};
use crate::render::{Buffers, Canvas};
use crate::io::trajectory::{CalcKind, EnergyUnit, Program, Trajectory};
use crate::io::{export, formats};
use std::path::Path;
use winit::keyboard::{Key, NamedKey};

#[test]
fn clicking_plot_point_updates_3d_geometry_bonds_and_live_measurement() {
    // Quét kéo giãn liên kết C-H từ 1.10 Å (có liên kết) tới 2.50 Å (đứt liên kết)
    let o_scan = "\
 * O   R   C   A *
     *                RELAXED SURFACE SCAN STEP   1                *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     1.100000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -40.05000000
                *** THE OPTIMIZATION HAS CONVERGED ***
     *                RELAXED SURFACE SCAN STEP   2                *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     1.600000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -40.00000000
                *** THE OPTIMIZATION HAS CONVERGED ***
     *                RELAXED SURFACE SCAN STEP   3                *
---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  C     0.000000    0.000000    0.000000
  H     2.500000    0.000000    0.000000

FINAL SINGLE POINT ENERGY       -39.95000000
                *** THE OPTIMIZATION HAS CONVERGED ***
";
    let traj = Trajectory::from_bytes(o_scan.as_bytes()).unwrap();
    let mut app = App::new();
    app.traj.trajectory = Some(traj);
    app.plot.win.size = (680, 420);
    app.select_step(2);
    // Ở bước 3 (2.50 Å): liên kết C-H đã đứt
    assert_eq!(app.mol.bonds.len(), 0);
    app.input.pick = vec![0, 1];
    assert!(app.measure().contains("2.500"));

    // Nhấp vào điểm đầu tiên (bước 1: 1.10 Å) trên biểu đồ năng lượng
    let lay = app.plot_layout(680, 420, 1.0);
    let (plot_r, unit_r, csv_r) = (lay.plot_r, lay.unit_r, lay.csv_r);
    assert!(csv_r.0 > unit_r.0 && csv_r.2 > 0);
    let coords = app.plot_point_coords(plot_r);
    app.plot.win.mouse = coords[0];
    assert!(app.click_plot());
    assert_eq!(app.traj.current_step, 0);
    // Ở bước 1 (1.10 Å): liên kết C-H hình thành lại và phép đo cập nhật trực tiếp
    assert_eq!(app.mol.bonds.len(), 1);
    assert!(app.measure().contains("1.100"));

    // Đổi đơn vị năng lượng qua nút trên thanh công cụ biểu đồ
    assert_eq!(app.traj.energy_unit, EnergyUnit::KcalMol);
    app.plot.win.mouse = ((unit_r.0 + unit_r.2 / 2) as f32, (unit_r.1 + unit_r.3 / 2) as f32);
    assert!(app.click_plot());
    assert_eq!(app.traj.energy_unit, EnergyUnit::KjMol);

    // Kiểm tra xuất CSV dữ liệu năng lượng
    let csv = export::format_trajectory_csv(app.traj.trajectory.as_ref().unwrap());
    let csv_lines: Vec<&str> = csv.lines().collect();
    assert_eq!(csv_lines.len(), 4); // 1 dòng tiêu đề + 3 điểm
    assert_eq!(csv_lines[0], "Point,Step,X_Value,Energy_Hartree,Rel_Energy_kcal_mol,Rel_Energy_kJ_mol,Label");
    assert!(csv_lines[1].contains("-40.05000000,0.000000,0.000000"));
    assert!(csv_lines[3].contains("-39.95000000,62.750947,262.549964"));

    // Vẽ thử cửa sổ biểu đồ năng lượng và kiểm tra có đủ nét vẽ + chấm cam đang chọn
    let mut px = vec![0xffffffu32; 680 * 420];
    let mut buf = Buffers::default();
    let mut canvas = Canvas { px: &mut px, buf: &mut buf, w: 680, h: 420 };
    app.paint_plot(&mut canvas, 1.0);
    assert!(px.iter().any(|&c| (c & 255) > (c >> 16 & 255) + 80), "blue trajectory line should be rendered");
    assert!(px.iter().any(|&c| c == 0xf59e0b));

    if let Ok(path) = std::env::var("CMDVIEW_TEST_PLOT_PNG") {
        export::save_png(Path::new(&path), 680, 420, &px, 96).unwrap();
    }
}

#[test]
fn xyz_and_pdb_trajectory_files_load_all_frames_with_straight_line() {
    // 1. File quỹ đạo XYZ thực tế (tests/xyz/traj.xyz: 24 khung hình, 10 nguyên tử mỗi khung)
    let mut xyz_traj = Trajectory::from_file(Path::new("tests/xyz/traj.xyz")).unwrap();
    assert_eq!(xyz_traj.program, Program::Xyz);
    assert_eq!(xyz_traj.kind, CalcKind::Trajectory);
    assert!(!xyz_traj.has_energy);
    assert_eq!(xyz_traj.len(), 24);
    assert_eq!(xyz_traj.natom, 10);
    assert_eq!(xyz_traj.index_bytes(), 24 * std::mem::size_of::<u64>());
    let mut fbuf = vec![[0.0f32; 3]; 10];
    let ex0 = xyz_traj.load_frame(0, &mut fbuf).unwrap();
    assert_eq!(ex0.label.as_deref(), Some("Step 0"));
    let ex23 = xyz_traj.load_frame(23, &mut fbuf).unwrap();
    assert_eq!(ex23.label.as_deref(), Some("Step 23"));
    // Đọc ngẫu nhiên lại khung 0 trả về kết quả giống hệt
    let mut fbuf2 = vec![[0.0f32; 3]; 10];
    let ex0_again = xyz_traj.load_frame(0, &mut fbuf2).unwrap();
    assert_eq!(ex0_again.label.as_deref(), Some("Step 0"));
    // Mọi điểm có năng lượng 0.0 -> đường thẳng ngang trong biểu đồ
    assert!((0..xyz_traj.len()).all(|i| xyz_traj.energy(i) == 0.0));

    // 2. File quỹ đạo PDB thực tế (tests/CP2K/cp2k-traj.pdb: CP2K PDB tách khung bằng END)
    let first_pdb = formats::open(Path::new("tests/CP2K/cp2k-traj.pdb")).unwrap();
    assert_eq!(first_pdb.atoms.len(), 83, "formats::open should load only the first PDB frame (83 atoms)");
    assert!(first_pdb.cell.is_some(), "PDB CRYST1 cell should be parsed");

    let mut pdb_traj = Trajectory::from_file(Path::new("tests/CP2K/cp2k-traj.pdb")).unwrap();
    assert_eq!(pdb_traj.program, Program::Pdb);
    assert_eq!(pdb_traj.kind, CalcKind::Trajectory);
    assert!(!pdb_traj.has_energy);
    assert!(pdb_traj.len() > 50, "expected multi-frame PDB trajectory, got {}", pdb_traj.len());
    assert_eq!(pdb_traj.natom, 83);
    assert_eq!(pdb_traj.index_bytes(), pdb_traj.len() * std::mem::size_of::<u64>());
    let mut pdb_buf = vec![[0.0f32; 3]; 83];
    let pdb_ex = pdb_traj.load_frame(1, &mut pdb_buf).unwrap();
    assert_eq!(pdb_ex.label.as_deref(), Some("Step 1"));
    assert!(pdb_ex.cell.is_some());

    // Kiểm tra tọa độ Y trên biểu đồ tạo thành một đường thẳng ngang chính xác
    let mut app = App::new();
    app.traj.trajectory = Some(xyz_traj);
    app.plot.win.size = (680, 420);
    app.select_step(0);
    let plot_r = app.plot_layout(680, 420, 1.0).plot_r;
    let coords = app.plot_point_coords(plot_r);
    let y0 = coords[0].1;
    assert!(coords.iter().all(|&(_, y)| (y - y0).abs() < 1e-3), "trajectory plot line should be flat");

    // Kiểm tra nhấp vào điểm cuối chuyển sang khung hình 24 (Step 23)
    app.plot.win.mouse = coords[23];
    assert!(app.click_plot());
    assert_eq!(app.traj.current_step, 23);
    assert!(app.message.contains("24/24"));
}

#[test]
fn uracil_cif_and_dcd_attach_step_cell_and_export() {
    let mut app = App::new();
    app.open(Path::new("tests/CP2K/Uracil.cif"));
    assert_eq!(app.mol.atoms.len(), 837);
    assert_eq!(app.mol.atoms[0].s, "O");
    assert_eq!(app.mol.atoms[836].s, "H");
    let cif_cell = app.mol.cell.expect("Uracil.cif must provide unit cell");
    assert!((cif_cell[0] - 19.532).abs() < 1e-3);
    assert!((cif_cell[2] - 30.229).abs() < 1e-3);
    let cif_atom0_world = [
        app.mol.atoms[0].p[0] + app.mol.origin[0],
        app.mol.atoms[0].p[1] + app.mol.origin[1],
        app.mol.atoms[0].p[2] + app.mol.origin[2],
    ];

    app.open(Path::new("tests/CP2K/Uracil.dcd"));
    assert!(app.dialogs.traj_prompt.is_some(), "dropping a valid DCD should open the frame-range prompt");
    assert_eq!(app.parsed_traj_range(), (1, 44, 1, 44));
    app.confirm_traj_prompt();
    assert!(app.dialogs.traj_prompt.is_none());
    let traj = app.traj.trajectory.as_ref().expect("Uracil.dcd should attach cleanly");
    assert_eq!(traj.program, Program::Dcd);
    assert_eq!(traj.natom, 837);
    assert_eq!(traj.len(), 44);
    assert_eq!(traj.index_bytes(), 0);
    assert!(app.plot.want);
    let dcd0_world = [
        app.mol.atoms[0].p[0] + app.mol.origin[0],
        app.mol.atoms[0].p[1] + app.mol.origin[1],
        app.mol.atoms[0].p[2] + app.mol.origin[2],
    ];
    assert!(len(sub(dcd0_world, cif_atom0_world)) < 1e-2);
    let dcd_cell = app.mol.cell.expect("Uracil.dcd must provide unit cell");
    assert!((dcd_cell[0] - 19.532).abs() < 1e-3);
    assert!((dcd_cell[2] - 30.229).abs() < 1e-3);

    let p0_frame0 = app.mol.atoms[0].p;
    app.select_step(43);
    assert_eq!(app.traj.current_step, 43);
    assert!(len(sub(app.mol.atoms[0].p, p0_frame0)) > 1e-4);
    let xyz_out = export::format_xyz(&app.mol.atoms, app.mol.origin);
    assert!(xyz_out.starts_with("837\n"));
    assert!(xyz_out.contains(&format!("{:.8}", app.mol.atoms[0].p[0] + app.mol.origin[0])));

    let (_, _, _, _, info_lines) = app.info_box();
    assert!(info_lines.iter().any(|l| l.contains("Uracil.cif")));
    assert!(info_lines.iter().any(|l| l.contains("Uracil.dcd")));
    assert!(info_lines.iter().any(|l| l.contains("Unit Cell:")));
}

#[test]
fn dcd_app_workflow_requires_preloaded_matching_topology() {
    let mut app = App::new();
    app.open(Path::new("tests/CP2K/Uracil.dcd"));
    assert!(app.mol.atoms.is_empty());
    assert!(app.traj.trajectory.is_none());
    assert!(app.message.contains("coordinate file"));
    assert!(app.dialogs.error_prompt.is_some(), "error modal should appear when no coordinate file is loaded");
    app.click();
    assert!(app.dialogs.error_prompt.is_none(), "clicking should dismiss error modal");

    app.open(Path::new("tests/xyz/C2H4.xyz"));
    assert_eq!(app.mol.atoms.len(), 6);
    let prev_p0 = app.mol.atoms[0].p;
    app.open(Path::new("tests/CP2K/Uracil.dcd"));
    assert!(app.traj.trajectory.is_none());
    assert_eq!(app.mol.atoms.len(), 6);
    assert_eq!(app.mol.atoms[0].p, prev_p0);
    assert!(app.message.contains("Atom count mismatch"));
    assert!(app.dialogs.error_prompt.is_some(), "error modal should appear on atom count mismatch");
    let err_px = render(&mut app, 600, 400);
    assert!(err_px.iter().any(|&c| c == 0xdc2626), "error modal red border should be rendered");
    app.click();
    assert!(app.dialogs.error_prompt.is_none());

    let f0: Vec<[f32; 3]> = app.mol.atoms.iter().map(|a| [a.p[0] + app.mol.origin[0], a.p[1] + app.mol.origin[1], a.p[2] + app.mol.origin[2]]).collect();
    let f1: Vec<[f32; 3]> = f0.iter().map(|p| [p[0] + 0.25, p[1], p[2]]).collect();
    let bytes = build_synthetic_dcd(&[f0, f1.clone()], None, false, false, false, None, &[]);
    let tmp_path = std::env::temp_dir().join("cmdview_test_c2h4_match.dcd");
    std::fs::write(&tmp_path, &bytes).unwrap();
    app.open(&tmp_path);
    assert!(app.dialogs.traj_prompt.is_some());
    app.confirm_traj_prompt();
    let _ = std::fs::remove_file(&tmp_path);
    assert_eq!(app.traj.trajectory.as_ref().map(Trajectory::len), Some(2));
    assert_eq!(app.mol.atoms[0].s, "C");
    app.select_step(1);
    let exported = export::format_xyz(&app.mol.atoms, app.mol.origin);
    assert!(exported.contains(&format!("{:.6}", f1[0][0])));
}

#[test]
fn plot_decimation_large_trajectory_and_unit_cell_occlusion() {
    let mut app = App::new();
    app.traj.trajectory = Some(Trajectory::synthetic_uniform(100_000));
    app.plot.win.size = (680, 420);
    app.traj.current_step = 50_000;
    let mut px = vec![0xffffffu32; 680 * 420];
    let mut buf = Buffers::default();
    let mut canvas = Canvas { px: &mut px, buf: &mut buf, w: 680, h: 420 };
    app.paint_plot(&mut canvas, 1.0);
    assert!(px.iter().any(|&c| (c & 255) > (c >> 16 & 255) + 80), "blue trajectory line should be rendered");
    assert!(px.iter().any(|&c| c == 0xf59e0b));

    let plot_r = app.plot_layout(680, 420, 1.0).plot_r;
    app.plot.win.mouse = ((plot_r.0 + plot_r.2 / 2) as f32, (plot_r.1 + plot_r.3 / 2) as f32);
    let picked = app.nearest_plot_point(18.0, true).unwrap();
    assert!((picked as i64 - 50_000).abs() <= 1, "expected ~50000, got {picked}");

    let lay = app.plot_layout(680, 420, 1.0);
    assert_eq!(app.stride(), 1);
    app.plot.win.mouse = ((lay.stride_plus_r.0 + 4) as f32, (lay.stride_plus_r.1 + 4) as f32);
    assert!(app.click_plot());
    assert_eq!(app.stride(), 2);

    // Chỉnh sửa trực tiếp giá trị bước nhảy khung hình (stride) bằng ô nhập số
    app.plot.win.mouse = ((lay.stride_r.0 + lay.stride_r.2 / 2) as f32, (lay.stride_r.1 + lay.stride_r.3 / 2) as f32);
    assert!(app.plot_mouse_down());
    assert!(app.plot_mouse_up());
    assert_eq!(app.traj.stride_input.as_ref().map(|i| i.text.as_str()), Some("2"));
    assert_eq!(app.traj.stride_input.as_ref().map(|i| i.sel_range()), Some((0, 1)));
    assert!(app.handle_plot_stride_key(&Key::Named(NamedKey::Delete)));
    for ch in ["2", "5"] {
        assert!(app.handle_plot_stride_key(&Key::Character(ch.into())));
    }
    assert!(app.handle_plot_stride_key(&Key::Named(NamedKey::Enter)));
    assert!(app.traj.stride_input.is_none());
    assert_eq!(app.stride(), 25);

    // Bấm Esc hủy chỉnh sửa giữ nguyên 25; bấm '+' nhảy lên mốc kế tiếp (50), bấm '-' lùi xuống 10
    assert!(app.plot_mouse_down());
    assert!(app.plot_mouse_up());
    assert!(app.handle_plot_stride_key(&Key::Character("9".into())));
    assert!(app.handle_plot_stride_key(&Key::Named(NamedKey::Escape)));
    assert!(app.traj.stride_input.is_none());
    assert_eq!(app.stride(), 25);
    app.plot.win.mouse = ((lay.stride_plus_r.0 + 4) as f32, (lay.stride_plus_r.1 + 4) as f32);
    assert!(app.click_plot());
    assert_eq!(app.stride(), 50);
    app.plot.win.mouse = ((lay.stride_minus_r.0 + 4) as f32, (lay.stride_minus_r.1 + 4) as f32);
    assert!(app.click_plot());
    assert_eq!(app.stride(), 10);

    let mut cell_app = load_xyz("1\nLattice=\"4.0 0.0 0.0 0.0 4.0 0.0 0.0 0.0 4.0\"\nO 2.0 2.0 4.0\n");
    assert!(cell_app.mol.cell.is_some());
    cell_app.view.size = 4.5;
    cell_app.rotate(0.25, 0.2);
    cell_app.view.axes = false;
    cell_app.view.show_menu = false;
    cell_app.view.show_cell = true;
    cell_app.view.style = Style::Sphere;
    let px_on = render(&mut cell_app, 300, 300);
    assert!(px_on.iter().any(|&c| c == 0x64748b), "unit cell edges should be visible");
    let center_px = px_on[(150 * 300 + 150) as usize];
    assert!((center_px >> 16 & 255) > (center_px & 255) + 40, "front atom must occlude rear unit cell edges");

    cell_app.view.show_cell = false;
    let px_off = render(&mut cell_app, 300, 300);
    assert!(!px_off.iter().any(|&c| c == 0x64748b), "unit cell edges should disappear when toggled off");
}

#[test]
fn dcd_range_prompt_start_stop_interval_and_cancel() {
    let mut app = App::new();
    app.open(Path::new("tests/CP2K/Uracil.cif"));
    assert_eq!(app.mol.atoms.len(), 837);

    // 1. Open DCD -> modal appears with defaults (1, 44, 1); Escape cancels without attaching
    app.open(Path::new("tests/CP2K/Uracil.dcd"));
    assert!(app.dialogs.traj_prompt.is_some());
    assert_eq!(app.parsed_traj_range(), (1, 44, 1, 44));
    let modal_px = render(&mut app, 600, 420);
    assert!(modal_px.iter().any(|&c| c == 0x2563eb), "Load button should be rendered");
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Escape)));
    assert!(app.dialogs.traj_prompt.is_none());
    assert!(app.traj.trajectory.is_none());

    // 2. Re-open DCD, enter Start=5, Tab, Stop=40, Tab, Interval=5, Enter -> loads 8 frames (5,10,...,40)
    app.open(Path::new("tests/CP2K/Uracil.dcd"));
    assert!(app.handle_traj_prompt_key(&Key::Character("5".into())));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
    assert!(app.handle_traj_prompt_key(&Key::Character("4".into())));
    assert!(app.handle_traj_prompt_key(&Key::Character("0".into())));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
    assert!(app.handle_traj_prompt_key(&Key::Character("5".into())));
    assert_eq!(app.parsed_traj_range(), (5, 40, 5, 8));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Enter)));
    assert!(app.dialogs.traj_prompt.is_none());

    let traj = app.traj.trajectory.as_ref().expect("sliced DCD should attach");
    assert_eq!(traj.len(), 8);
    assert_eq!(traj.step(0), 4);  // 0-based frame 4 (1-based #5) with istart=0, nsavc=1
    assert_eq!(traj.step(7), 39); // 0-based frame 39 (1-based #40)
    assert_eq!(app.traj.step_label.as_deref(), Some("DCD #5"));

    // Verify coordinates of sliced frame 0 and 7 match direct DcdReader reads of frames 4 and 39
    let f = std::fs::File::open("tests/CP2K/Uracil.dcd").unwrap();
    let flen = f.metadata().unwrap().len();
    let mut raw_reader = dcd::DcdReader::open(f, flen).unwrap();
    let mut ref_coords = vec![[0.0f32; 3]; 837];
    raw_reader.read_frame(4, &mut ref_coords).unwrap();
    let got0 = [app.mol.atoms[0].p[0] + app.mol.origin[0], app.mol.atoms[0].p[1] + app.mol.origin[1], app.mol.atoms[0].p[2] + app.mol.origin[2]];
    assert!(len(sub(got0, ref_coords[0])) < 1e-4);

    app.select_step(7);
    assert_eq!(app.traj.step_label.as_deref(), Some("DCD #40"));
    raw_reader.read_frame(39, &mut ref_coords).unwrap();
    let got7 = [app.mol.atoms[0].p[0] + app.mol.origin[0], app.mol.atoms[0].p[1] + app.mol.origin[1], app.mol.atoms[0].p[2] + app.mol.origin[2]];
    assert!(len(sub(got7, ref_coords[0])) < 1e-4);

    let (_, _, _, _, info_lines) = app.info_box();
    assert!(info_lines.iter().any(|l| l.contains("8/44 frames, 5..=40 step 5")));
}

#[test]
fn xyz_and_pdb_trajectories_prompt_for_range_while_single_frame_does_not() {
    // 1. Single-frame XYZ (C2H4.xyz) must NOT trigger the trajectory range modal
    let mut app = App::new();
    app.open(Path::new("tests/xyz/C2H4.xyz"));
    assert_eq!(app.mol.atoms.len(), 6);
    assert!(app.dialogs.traj_prompt.is_none());
    assert!(app.traj.trajectory.is_none());

    // 2. Multi-frame XYZ (tests/xyz/traj.xyz: 24 frames) opens range modal; slice 3..=23 step 4 -> 6 frames
    app.open(Path::new("tests/xyz/traj.xyz"));
    assert_eq!(app.mol.atoms.len(), 10);
    assert!(app.dialogs.traj_prompt.is_some());
    assert_eq!(app.parsed_traj_range(), (1, 24, 1, 24));
    assert!(app.handle_traj_prompt_key(&Key::Character("3".into())));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
    assert!(app.handle_traj_prompt_key(&Key::Character("2".into())));
    assert!(app.handle_traj_prompt_key(&Key::Character("3".into())));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
    assert!(app.handle_traj_prompt_key(&Key::Character("4".into())));
    assert_eq!(app.parsed_traj_range(), (3, 23, 4, 6));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Enter)));
    assert!(app.dialogs.traj_prompt.is_none());
    assert!(app.plot.want);
    let traj = app.traj.trajectory.as_ref().expect("sliced XYZ trajectory should attach");
    assert_eq!(traj.program, Program::Xyz);
    assert_eq!(traj.len(), 6);
    assert_eq!(traj.index_bytes(), 6 * std::mem::size_of::<u64>(), "index should shrink to selected frames");
    assert_eq!(app.traj.step_label.as_deref(), Some("Step 2"));
    app.select_step(5);
    assert_eq!(app.traj.step_label.as_deref(), Some("Step 22"));
    let (_, _, _, _, info_lines) = app.info_box();
    assert!(info_lines.iter().any(|l| l.contains("XYZ Trajectory: 6/24 frames, 3..=23 step 4")));

    // 3. Multi-frame PDB (tests/CP2K/cp2k-traj.pdb): cancel keeps frame 0, T reopens prompt
    let mut pdb_app = App::new();
    pdb_app.open(Path::new("tests/CP2K/cp2k-traj.pdb"));
    assert_eq!(pdb_app.mol.atoms.len(), 83);
    assert!(pdb_app.dialogs.traj_prompt.is_some());
    assert!(pdb_app.handle_traj_prompt_key(&Key::Named(NamedKey::Escape)));
    assert!(pdb_app.dialogs.traj_prompt.is_none());
    assert!(pdb_app.traj.trajectory.is_none());

    // Pressing T re-opens the PDB range prompt; load 2..=20 step 3 -> 7 frames (Step 1 .. Step 19)
    pdb_app.toggle_energy_plot();
    assert!(pdb_app.dialogs.traj_prompt.is_some());
    assert!(pdb_app.handle_traj_prompt_key(&Key::Character("2".into())));
    assert!(pdb_app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
    assert!(pdb_app.handle_traj_prompt_key(&Key::Character("2".into())));
    assert!(pdb_app.handle_traj_prompt_key(&Key::Character("0".into())));
    assert!(pdb_app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
    assert!(pdb_app.handle_traj_prompt_key(&Key::Character("3".into())));
    assert_eq!(pdb_app.parsed_traj_range(), (2, 20, 3, 7));
    assert!(pdb_app.handle_traj_prompt_key(&Key::Named(NamedKey::Enter)));
    assert!(pdb_app.dialogs.traj_prompt.is_none());
    let ptraj = pdb_app.traj.trajectory.as_ref().expect("sliced PDB trajectory should attach");
    assert_eq!(ptraj.program, Program::Pdb);
    assert_eq!(ptraj.len(), 7);
    assert_eq!(ptraj.index_bytes(), 7 * std::mem::size_of::<u64>());
    assert_eq!(pdb_app.traj.step_label.as_deref(), Some("Step 1"));
    pdb_app.select_step(6);
    assert_eq!(pdb_app.traj.step_label.as_deref(), Some("Step 19"));
}

#[test]
fn gro_single_and_multi_frame_trajectory_workflow() {
    // 1. Single-frame GRO opens directly without trajectory range modal
    let mut app = App::new();
    app.open(Path::new("tests/gromacs/AlphaHelixR.gro"));
    assert_eq!(app.mol.atoms.len(), 212);
    assert!(app.mol.cell.is_some());
    assert!(app.dialogs.traj_prompt.is_none());
    assert!(app.traj.trajectory.is_none());

    // 2. Multi-frame GRO with dynamic NPT box and a truncated trailing frame
    let mut text = String::new();
    for f in 0..6 {
        let z = 0.150 + f as f32 * 0.050;
        let box_l = 1.500 + f as f32 * 0.100;
        text.push_str(&format!(
            "Water t= {:.1}\n3\n\
             {:>5}{:<5}{:>5}{:>5}{:8.3}{:8.3}{:8.3}\n\
             {:>5}{:<5}{:>5}{:>5}{:8.3}{:8.3}{:8.3}\n\
             {:>5}{:<5}{:>5}{:>5}{:8.3}{:8.3}{:8.3}\n\
             {:10.5}{:10.5}{:10.5}\n",
            f as f32 * 2.0,
            1, "SOL", "OW", 1, 0.100, 0.200, z,
            1, "SOL", "HW1", 2, 0.196, 0.200, z,
            1, "SOL", "HW2", 3, 0.068, 0.290, z,
            box_l, box_l, box_l
        ));
    }
    text.push_str("Truncated tail\n3\n    1SOL     OW    1   0.100   0.200   0.500\n");

    let tmp_gro = std::env::temp_dir().join("cmdview_test_multiframe.gro");
    std::fs::write(&tmp_gro, &text).unwrap();

    app.open(&tmp_gro);
    assert_eq!(app.mol.atoms.len(), 3);
    assert!(app.dialogs.traj_prompt.is_some());
    assert_eq!(app.parsed_traj_range(), (1, 6, 1, 6));
    // Slice 2..=6 step 2 -> 3 frames (indices 1, 3, 5 -> t=2.0, 6.0, 10.0)
    assert!(app.handle_traj_prompt_key(&Key::Character("2".into())));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
    assert!(app.handle_traj_prompt_key(&Key::Character("6".into())));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
    assert!(app.handle_traj_prompt_key(&Key::Character("2".into())));
    assert_eq!(app.parsed_traj_range(), (2, 6, 2, 3));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Enter)));

    let traj = app.traj.trajectory.as_ref().expect("GRO trajectory should attach");
    assert_eq!(traj.program, Program::Gro);
    assert_eq!(traj.len(), 3);
    assert_eq!(traj.index_bytes(), 3 * std::mem::size_of::<u64>());
    assert_eq!(app.traj.step_label.as_deref(), Some("Water t= 2.0"));
    assert!((app.mol.cell.unwrap()[0] - 16.0).abs() < 1e-2);

    app.select_step(2);
    assert_eq!(app.traj.step_label.as_deref(), Some("Water t= 10.0"));
    assert!((app.mol.cell.unwrap()[0] - 20.0).abs() < 1e-2);

    let (_, _, _, _, info_lines) = app.info_box();
    assert!(info_lines.iter().any(|l| l.contains("GRO Trajectory: 3/6 frames, 2..=6 step 2")));
    let _ = std::fs::remove_file(&tmp_gro);
}

#[test]
fn xtc_workflow_matches_dcd_topology_mismatch_range_and_dynamic_cell() {
    // Build a 12-atom synthetic XTC trajectory (5 frames, compressed)
    let mut frames = Vec::new();
    let mut boxes = Vec::new();
    for f in 0..5 {
        let shift = f as f32 * 0.4;
        let mut coords = Vec::new();
        for m in 0..4 {
            let x = m as f32 * 3.0 + shift;
            coords.push([x, 0.0, 0.0]);
            coords.push([x + 0.3, 0.1, 0.0]);
            coords.push([x - 0.2, 0.25, 0.0]);
        }
        frames.push(coords);
        let l = 15.0 + f as f32;
        boxes.push([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]);
    }
    let xtc_bytes = crate::io::xtc::tests::build_synthetic_xtc(&frames, &boxes, 1000.0, false, true);
    let tmp_xtc = std::env::temp_dir().join("cmdview_test_traj.xtc");
    std::fs::write(&tmp_xtc, &xtc_bytes).unwrap();

    // Build a matching 12-atom GRO topology
    let mut gro_text = String::from("4 waters\n12\n");
    for m in 0..4 {
        let base = m * 3;
        gro_text.push_str(&format!(
            "{:>5}{:<5}{:>5}{:>5}{:8.3}{:8.3}{:8.3}\n",
            m + 1, "SOL", "OW", base + 1, m as f32 * 0.3, 0.0, 0.0
        ));
        gro_text.push_str(&format!(
            "{:>5}{:<5}{:>5}{:>5}{:8.3}{:8.3}{:8.3}\n",
            m + 1, "SOL", "HW1", base + 2, m as f32 * 0.3 + 0.03, 0.01, 0.0
        ));
        gro_text.push_str(&format!(
            "{:>5}{:<5}{:>5}{:>5}{:8.3}{:8.3}{:8.3}\n",
            m + 1, "SOL", "HW2", base + 3, m as f32 * 0.3 - 0.02, 0.025, 0.0
        ));
    }
    gro_text.push_str("   1.50000   1.50000   1.50000\n");
    let tmp_gro = std::env::temp_dir().join("cmdview_test_topol.gro");
    std::fs::write(&tmp_gro, &gro_text).unwrap();

    // 1. Dropping XTC with no structure loaded shows modal error mentioning supported formats (including gro)
    let mut app = App::new();
    app.open(&tmp_xtc);
    assert!(app.mol.atoms.is_empty());
    assert!(app.traj.trajectory.is_none());
    assert!(app.dialogs.error_prompt.is_some());
    assert!(app.message.contains("XTC files contain coordinates only"));
    assert!(app.message.contains("gro"));

    // 2. Dropping XTC with mismatched atom count shows modal error and preserves loaded scene
    app.open(Path::new("tests/xyz/C2H4.xyz"));
    assert_eq!(app.mol.atoms.len(), 6);
    app.open(&tmp_xtc);
    assert_eq!(app.mol.atoms.len(), 6);
    assert!(app.traj.trajectory.is_none());
    assert!(app.dialogs.error_prompt.is_some());
    assert!(app.message.contains("Atom count mismatch: XTC has 12 atoms, loaded structure has 6"));

    // 3. Load matching 12-atom GRO, then drop XTC -> range modal -> slice 2..=5 step 2 -> 2 frames
    app.open(&tmp_gro);
    assert_eq!(app.mol.atoms.len(), 12);
    app.open(&tmp_xtc);
    assert!(app.dialogs.error_prompt.is_none());
    assert!(app.dialogs.traj_prompt.is_some());
    assert_eq!(app.parsed_traj_range(), (1, 5, 1, 5));

    assert!(app.handle_traj_prompt_key(&Key::Character("2".into())));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
    assert!(app.handle_traj_prompt_key(&Key::Character("5".into())));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
    assert!(app.handle_traj_prompt_key(&Key::Character("2".into())));
    assert_eq!(app.parsed_traj_range(), (2, 5, 2, 2));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Enter)));

    assert!(app.dialogs.traj_prompt.is_none());
    assert!(app.plot.want);
    let traj = app.traj.trajectory.as_ref().expect("sliced XTC trajectory should attach");
    assert_eq!(traj.program, Program::Xtc);
    assert_eq!(traj.len(), 2);
    assert_eq!(traj.index_bytes(), 2 * std::mem::size_of::<u64>());
    assert!((app.mol.cell.unwrap()[0] - 16.0).abs() < 1e-2);
    assert!(app.traj.step_label.as_deref().unwrap_or("").contains("XTC #2"));

    // Scrub to frame 1 (original XTC frame #4 -> box 18.0 A)
    app.select_step(1);
    assert!((app.mol.cell.unwrap()[0] - 18.0).abs() < 1e-2);
    assert!(app.traj.step_label.as_deref().unwrap_or("").contains("XTC #4"));

    // Info dialog reports XTC metadata
    let (_, _, _, _, info_lines) = app.info_box();
    assert!(info_lines.iter().any(|l| l.contains("XTC: cmdview_test_traj.xtc (2/5 frames, 2..=5 step 2")));
    assert!(info_lines.iter().any(|l| l.contains("XTC time:")));

    let _ = std::fs::remove_file(&tmp_xtc);
    let _ = std::fs::remove_file(&tmp_gro);
}

#[test]
fn real_gro_and_xtc_fixtures_decode_accurately_and_step_cleanly() {
    // 1. tests/gromacs/antimicrobial-peptide-traj.gro (344 atoms) + tests/gromacs/antimicrobial-peptide-traj.xtc (2,001 frames)
    let gro_pep = formats::open(Path::new("tests/gromacs/antimicrobial-peptide-traj.gro"))
        .expect("tests/gromacs/antimicrobial-peptide-traj.gro must parse");
    assert_eq!(gro_pep.atoms.len(), 344);

    let mut app = App::new();
    app.open(Path::new("tests/gromacs/antimicrobial-peptide-traj.gro"));
    app.open(Path::new("tests/gromacs/antimicrobial-peptide-traj.xtc"));
    assert!(app.dialogs.traj_prompt.is_some());
    assert_eq!(app.parsed_traj_range(), (1, 2001, 1, 2001));
    app.confirm_traj_prompt();
    let traj = app
        .traj
        .trajectory
        .as_ref()
        .expect("tests/gromacs/antimicrobial-peptide-traj.xtc must attach");
    assert_eq!(traj.program, Program::Xtc);
    assert_eq!(traj.len(), 2001);
    let bonds_frame0 = app.mol.bonds.len();
    assert!(bonds_frame0 > 300);

    // Verify frame 0 and frame 2000 decode with intact covalent bond distances and fixed topology
    let cn0 = len(sub(app.mol.atoms[0].p, app.mol.atoms[1].p));
    assert!((1.15..=1.65).contains(&cn0), "XTC frame 0 NE1-C2 bond out of range: {cn0:.4} A");
    app.select_step(2000);
    assert_eq!(app.mol.bonds.len(), bonds_frame0, "fixed-topology XTC should keep bonds");
    let cn_last = len(sub(app.mol.atoms[0].p, app.mol.atoms[1].p));
    assert!((1.15..=1.65).contains(&cn_last), "XTC frame 2000 NE1-C2 bond out of range: {cn_last:.4} A");
    let c2n3_last = len(sub(app.mol.atoms[1].p, app.mol.atoms[2].p));
    assert!((1.15..=1.65).contains(&c2n3_last), "XTC frame 2000 C2-N3 bond out of range: {c2n3_last:.4} A");

    // 2. tests/gromacs/10ns-QD-ace.gro: mixed-case PbQD -> Pb, SQD -> S
    let qd = formats::open(Path::new("tests/gromacs/10ns-QD-ace.gro")).unwrap();
    assert_eq!(qd.atoms.len(), 1660);
    assert_eq!(qd.atoms[0].s, "Pb");
    assert_eq!(qd.atoms[1].s, "S");

    // 3. tests/gromacs/traj.gro: multi-frame GRO trajectory indexes cleanly
    app.open(Path::new("tests/gromacs/traj.gro"));
    assert_eq!(app.mol.atoms.len(), 1851);
    assert!(app.dialogs.traj_prompt.is_some());
    let (_, stop, _, _) = app.parsed_traj_range();
    assert!(stop >= 20, "expected >= 20 frames in tests/gromacs/traj.gro, got {stop}");
}

#[test]
fn vasp_xdatcar_and_vasprun_trajectories_energies_and_npt_cells() {
    // 1. Real XDATCAR (tests/vasp_6_imine/XDATCAR: 31 configurations, 5 atoms)
    let mut app = App::new();
    app.open(Path::new("tests/vasp_6_imine/XDATCAR"));
    assert_eq!(app.mol.atoms.len(), 5);
    assert!(app.dialogs.traj_prompt.is_some());
    assert_eq!(app.parsed_traj_range(), (1, 31, 1, 31));
    // Slice 2..=30 step 4 -> 8 frames
    assert!(app.handle_traj_prompt_key(&Key::Character("2".into())));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
    assert!(app.handle_traj_prompt_key(&Key::Character("3".into())));
    assert!(app.handle_traj_prompt_key(&Key::Character("0".into())));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Tab)));
    assert!(app.handle_traj_prompt_key(&Key::Character("4".into())));
    assert_eq!(app.parsed_traj_range(), (2, 30, 4, 8));
    assert!(app.handle_traj_prompt_key(&Key::Named(NamedKey::Enter)));

    let xtraj = app.traj.trajectory.as_ref().expect("XDATCAR trajectory should attach");
    assert_eq!(xtraj.program, Program::Xdatcar);
    assert_eq!(xtraj.len(), 8);
    assert_eq!(xtraj.index_bytes(), 8 * std::mem::size_of::<u64>());
    assert_eq!(app.traj.step_label.as_deref(), Some("Config 2"));
    app.select_step(7);
    assert_eq!(app.traj.step_label.as_deref(), Some("Config 30"));
    let (_, _, _, _, info_lines) = app.info_box();
    assert!(info_lines.iter().any(|l| l.contains("XDATCAR Trajectory: 8/31 frames, 2..=30 step 4")));

    // 2. Variable-cell NPT XDATCAR (repeated header per frame) + truncated tail
    let npt_xdatcar = "\
NPT run
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
C O
1 1
Direct configuration=     1
0.1 0.1 0.1
0.22 0.1 0.1
NPT run
1.0
12.0 0.0 0.0
0.0 12.0 0.0
0.0 0.0 12.0
C O
1 1
Direct configuration=     2
0.1 0.1 0.1
0.20 0.1 0.1
NPT run
1.0
14.0 0.0 0.0
0.0 14.0 0.0
0.0 0.0 14.0
C O
1 1
Direct configuration=     3
0.1 0.1 0.1
";
    let tmp_xdat = std::env::temp_dir().join("cmdview_test_XDATCAR_npt");
    std::fs::write(&tmp_xdat, npt_xdatcar).unwrap();
    let mut npt_traj = Trajectory::from_file(&tmp_xdat).unwrap();
    let _ = std::fs::remove_file(&tmp_xdat);
    assert_eq!(npt_traj.program, Program::Xdatcar);
    assert_eq!(npt_traj.len(), 2);
    assert!(npt_traj.truncated_note.is_some());
    let mut fbuf = vec![[0.0f32; 3]; 2];
    let ex0 = npt_traj.load_frame(0, &mut fbuf).unwrap();
    assert!((ex0.cell.unwrap()[0] - 10.0).abs() < 1e-4);
    let ex1 = npt_traj.load_frame(1, &mut fbuf).unwrap();
    assert!((ex1.cell.unwrap()[0] - 12.0).abs() < 1e-4);
    assert!((fbuf[1][0] - 2.4).abs() < 1e-4);

    // 3. Real vasprun.xml (tests/vasp_6_imine/vasprun.xml: 31 steps with energies)
    let mut vapp = App::new();
    vapp.open(Path::new("tests/vasp_6_imine/vasprun.xml"));
    assert_eq!(vapp.mol.atoms.len(), 5);
    assert!(vapp.dialogs.traj_prompt.is_none());
    vapp.toggle_energy_plot();
    assert!(vapp.plot.want);
    assert_eq!(vapp.traj.energy_unit, EnergyUnit::Ev);
    let vtraj = vapp.traj.trajectory.as_ref().expect("vasprun.xml trajectory should load");
    assert_eq!(vtraj.program, Program::Vasp);
    assert!(vtraj.has_energy);
    assert_eq!(vtraj.len(), 31);
    let e0_ev = vtraj.energy(0) * crate::io::trajectory::HARTREE_TO_EV;
    let e30_ev = vtraj.energy(30) * crate::io::trajectory::HARTREE_TO_EV;
    assert!((e0_ev - (-27.39901062)).abs() < 1e-5, "step 1 energy {e0_ev}");
    assert!((e30_ev - (-27.39346927)).abs() < 1e-5, "step 31 energy {e30_ev}");

    // Render Energy Evolution plot in eV without error
    let mut px = vec![0xffffffu32; 720 * 420];
    let mut buf = Buffers::default();
    let mut canvas = Canvas { px: &mut px, buf: &mut buf, w: 720, h: 420 };
    vapp.paint_plot(&mut canvas, 1.0);
    assert!(px.iter().any(|&c| c == 0xf59e0b));

    // 4. Synthetic AIMD vasprun.xml (IBRION=0, POTIM=1.5 fs, variable cell, truncated tail)
    let aimd_xml = "\
<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?>
<modeling>
 <incar>
  <i type=\"int\" name=\"IBRION\"> 0 </i>
  <i name=\"POTIM\"> 1.50 </i>
 </incar>
 <atominfo>
  <array name=\"atoms\">
   <set>
    <rc><c>C </c><c> 1</c></rc>
    <rc><c>O </c><c> 2</c></rc>
   </set>
  </array>
 </atominfo>
 <calculation>
  <scstep>
   <energy><i name=\"e_0_energy\"> -5.0 </i></energy>
  </scstep>
  <structure>
   <crystal>
    <varray name=\"basis\">
     <v> 10.0 0.0 0.0 </v>
     <v> 0.0 10.0 0.0 </v>
     <v> 0.0 0.0 10.0 </v>
    </varray>
   </crystal>
   <varray name=\"positions\">
    <v> 0.1 0.1 0.1 </v>
    <v> 0.22 0.1 0.1 </v>
   </varray>
  </structure>
  <energy>
   <i name=\"e_0_energy\"> -14.500 </i>
  </energy>
 </calculation>
 <calculation>
  <structure>
   <crystal>
    <varray name=\"basis\">
     <v> 11.0 0.0 0.0 </v>
     <v> 0.0 11.0 0.0 </v>
     <v> 0.0 0.0 11.0 </v>
    </varray>
   </crystal>
   <varray name=\"positions\">
    <v> 0.1 0.1 0.1 </v>
    <v> 0.21 0.1 0.1 </v>
   </varray>
  </structure>
  <energy>
   <i name=\"e_0_energy\"> -14.250 </i>
  </energy>
 </calculation>
 <calculation>
  <structure>
   <varray name=\"positions\">
    <v> 0.1 0.1 0.1 </v>
";
    let mut md_traj = Trajectory::from_bytes(aimd_xml.as_bytes()).unwrap();
    assert_eq!(md_traj.program, Program::Vasp);
    assert_eq!(md_traj.kind, CalcKind::Trajectory);
    assert_eq!(md_traj.x_label, "Time (fs)");
    assert_eq!(md_traj.len(), 2);
    assert!((md_traj.x_val(1) - 1.5).abs() < 1e-5);
    assert_eq!(md_traj.label(1), Some("t = 1.5 fs"));
    let mut md_buf = vec![[0.0f32; 3]; 2];
    let md_ex1 = md_traj.load_frame(1, &mut md_buf).unwrap();
    assert!((md_ex1.cell.unwrap()[0] - 11.0).abs() < 1e-4);
}

#[test]
fn molden_geoconv_and_geometries_load_energy_evolution_and_convergence() {
    use crate::io::trajectory::CalcKind;

    let mut app = App::new();
    app.open(Path::new("tests/molcas-molpro/7a2.geo.molden"));
    app.toggle_energy_plot();
    assert!(app.plot.want);
    let traj = app.traj.trajectory.as_ref().unwrap();
    assert_eq!(traj.program, Program::Molden);
    assert_eq!(traj.kind, CalcKind::Optimization);
    assert_eq!(traj.len(), 53);
    assert_eq!(app.traj.current_step, 52); // Opens at final optimization step
    assert!((traj.energy(0) - (-4106.8107358577454)).abs() < 1e-8);
    assert!((traj.energy(52) - (-4106.8149056414668)).abs() < 1e-8);
    let c0 = traj.opt_conv(0).unwrap();
    assert!((c0.max_force.unwrap() - 0.0351618).abs() < 1e-6);
    assert!((c0.rms_force.unwrap() - 0.0248632).abs() < 1e-6);

    // Selecting step 0 updates 3D Nb-Si distance to frame 1 (2.2780747 - 0.0 = 2.2780747 A)
    app.select_step(0);
    let dz = app.mol.atoms[1].p[2] - app.mol.atoms[0].p[2];
    assert!((dz - 2.2780747).abs() < 1e-4);
    assert!(app.message.contains("maxF="));

    // AU geometries + comment-line fallback energies + truncated 3rd frame
    let au_molden = b"[Molden Format]\n[GEOMETRIES] (AU)\n2\n-1.100\nH 0 0 0\nH 0 0 1.4\n2\n-1.150\nH 0 0 0\nH 0 0 1.5\n2\n-1.160\nH 0 0 0\n";
    let mut t2 = Trajectory::from_bytes(au_molden).unwrap();
    assert_eq!(t2.len(), 2);
    assert!(t2.has_energy);
    assert!((t2.energy(1) - (-1.150)).abs() < 1e-6);
    let mut buf = vec![[0.0; 3]; 2];
    t2.load_frame(1, &mut buf).unwrap();
    assert!((buf[1][2] - (1.5 * crate::chem::grid::BOHR_TO_ANG) as f32).abs() < 1e-5);
}

#[test]
fn comment4_molden_trajectory_preserves_metadata_alignment_and_bounds_huge_atom_count() {
    // 1. Frames with atom counts [1, 2, 1]: retained frames 1 and 3 must pair with energies [-1, -3] and forces [0.1, 0.3]
    let misaligned_probe = b"\
[Molden Format]
[GEOCONV]
energy
-1.0
-2.0
-3.0
max-force
0.1
0.2
0.3
[GEOMETRIES] (XYZ)
1
step 1
H 0.0 0.0 0.0
2
step 2 mismatched
H 0.0 0.0 0.0
H 0.0 0.0 0.7
1
step 3
H 0.0 0.0 0.1
";
    let traj = Trajectory::from_bytes(misaligned_probe).expect("valid 2-frame retained trajectory");
    assert_eq!(traj.len(), 2);
    assert_eq!(traj.step(0), 1);
    assert!((traj.energy(0) - (-1.0)).abs() < 1e-8);
    assert!((traj.opt_conv(0).unwrap().max_force.unwrap() - 0.1).abs() < 1e-8);
    assert_eq!(traj.step(1), 3, "second retained frame must preserve original step index 3");
    assert!(
        (traj.energy(1) - (-3.0)).abs() < 1e-8,
        "retained frame 3 must receive energy -3.0, not -2.0 (got {})",
        traj.energy(1)
    );
    assert!(
        (traj.opt_conv(1).unwrap().max_force.unwrap() - 0.3).abs() < 1e-8,
        "retained frame 3 must receive max-force 0.3, not 0.2"
    );

    // 2. Huge declared atom count in [GEOMETRIES] XYZ must fail cleanly without capacity-overflow panic
    let huge_geo = b"[Molden Format]\n[GEOMETRIES] XYZ\n18446744073709551615\ncomment\n";
    let tmp = std::env::temp_dir().join(format!("cmdview_c4_huge_geo_{}.molden", std::process::id()));
    std::fs::write(&tmp, huge_geo).unwrap();
    assert!(
        crate::io::volumetric::molden::load_molden_snapshot(&tmp).is_err(),
        "geometry-only Molden loader must reject huge atom count without panicking"
    );
    assert!(
        Trajectory::from_file(&tmp).is_none(),
        "Molden trajectory loader must reject huge atom count without panicking"
    );
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn comment5_molden_trajectory_counts_discarded_incomplete_blocks_in_step_indices() {
    // 1. Incomplete block 2 followed by a new [GEOMETRIES] header: block 3 must consume index 2 (step 3, energy -3.0, force 0.3)
    let incomplete_mid = b"\
[Molden Format]
[GEOCONV]
energy
-1.0
-2.0
-3.0
max-force
0.1
0.2
0.3
[GEOMETRIES] (XYZ)
1
step 1
H 0.0 0.0 0.0
2
step 2 truncated before next section
H 0.0 0.0 0.0
[GEOMETRIES] (XYZ)
1
step 3
H 0.0 0.0 0.2
";
    let t1 = Trajectory::from_bytes(incomplete_mid).expect("retained frames 1 and 3");
    assert_eq!(t1.len(), 2);
    assert_eq!(t1.step(0), 1);
    assert!((t1.energy(0) - (-1.0)).abs() < 1e-8);
    assert_eq!(t1.step(1), 3, "discarded incomplete block 2 must still advance frame index");
    assert!((t1.energy(1) - (-3.0)).abs() < 1e-8);
    assert!((t1.opt_conv(1).unwrap().max_force.unwrap() - 0.3).abs() < 1e-8);

    // 2. Block 2 discarded by `natom > remaining` check followed by [GEOMETRIES] and block 3
    let over_rem_mid = b"\
[Molden Format]
[GEOCONV]
energy
-1.0
-2.0
-3.0
max-force
0.1
0.2
0.3
[GEOMETRIES] (XYZ)
1
step 1
H 0.0 0.0 0.0
99
step 2 exceeds remaining lines
[GEOMETRIES] (XYZ)
1
step 3
H 0.0 0.0 0.2
";
    let t2 = Trajectory::from_bytes(over_rem_mid).expect("retained frames 1 and 3 after natom > remaining");
    assert_eq!(t2.len(), 2);
    assert_eq!(t2.step(1), 3);
    assert!((t2.energy(1) - (-3.0)).abs() < 1e-8);
    assert!((t2.opt_conv(1).unwrap().max_force.unwrap() - 0.3).abs() < 1e-8);
}

#[test]
fn comment6_molden_trajectory_rejects_symbol_swaps_and_skips_dummy_centers() {
    // 1. Frame 2 swaps [O, H] -> [H, O]: must be rejected so O/H coordinates are never cross-assigned
    let swapped_syms = b"\
[Molden Format]
[GEOCONV]
energy
-1.0
-2.0
-3.0
[GEOMETRIES] (XYZ)
2
step 1
O 0.0 0.0 0.0
H 0.0 0.0 0.96
2
step 2 swapped element order
H 0.0 0.0 0.0
O 0.0 0.0 0.97
2
step 3
O 0.0 0.0 0.0
H 0.0 0.0 0.98
";
    let t_swap = Trajectory::from_bytes(swapped_syms).expect("retain matching-symbol frames 1 and 3");
    assert_eq!(t_swap.len(), 2, "frame with swapped element symbols must be rejected");
    assert_eq!(t_swap.step(0), 1);
    assert_eq!(t_swap.step(1), 3);
    assert!((t_swap.energy(1) - (-3.0)).abs() < 1e-8);

    // 2. [GEOMETRIES] frames containing dummy centers (Bq) must skip dummy rows without discarding frames
    let geo_with_bq = b"\
[Molden Format]
[GEOCONV]
energy
-75.90
-75.95
[GEOMETRIES] (XYZ)
3
step 1
O  0.0 0.0 0.00
Bq 0.0 0.0 0.50
H  0.0 0.0 0.96
3
step 2
O  0.0 0.0 0.00
Bq 0.0 0.0 0.50
H  0.0 0.0 0.98
";
    let tmp = std::env::temp_dir().join(format!("cmdview_c6_geobq_{}.molden", std::process::id()));
    std::fs::write(&tmp, geo_with_bq).unwrap();
    let (snap, field) = crate::io::volumetric::molden::load_molden_snapshot(&tmp)
        .expect("geometry-only Molden with Bq in [GEOMETRIES] must open");
    assert!(field.is_none());
    assert_eq!(snap.atoms.len(), 2);
    assert_eq!(snap.atoms[0].s, "O");
    assert_eq!(snap.atoms[1].s, "H");
    assert!((snap.atoms[1].p[2] - 0.98).abs() < 1e-5);

    let mut t_bq = Trajectory::from_file(&tmp).expect("trajectory with Bq in [GEOMETRIES] must load");
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(t_bq.len(), 2);
    let mut coords = vec![[0.0_f32; 3]; 2];
    t_bq.load_frame(0, &mut coords).unwrap();
    assert!((coords[1][2] - 0.96).abs() < 1e-5);
    t_bq.load_frame(1, &mut coords).unwrap();
    assert!((coords[1][2] - 0.98).abs() < 1e-5);
}
