//! Unit and integration tests for Milestone A: cube parsing, Surface Nets geometry,
//! trilinear scalar mapping (including skewed grids), grid arithmetic, cube export,
//! CPU triangle rasterizer, ESP workflow, attach rule, and Surfaces subwindow UI.

use super::{load_xyz, render};
use crate::app::App;
use crate::chem::grid::{FieldKind, ScalarGrid, BOHR_TO_ANG};
use crate::io::export::format_cube;
use crate::io::volumetric::cube::parse_cube_bytes;
use crate::render::{Buffers, Canvas};
use crate::surface::{
    extract_surface_meshes, sample_mapped_field, ColormapKind, LobeMode, SurfacePreset,
    TransparencyMode,
};
use std::collections::HashMap;
use std::path::Path;

#[test]
fn parse_all_sample_cubes_in_tests_orbitals() {
    let cases: &[(&str, usize, [usize; 3], FieldKind)] = &[
        ("tests/cube_fchk/test_homo.cube", 3, [40, 40, 40], FieldKind::Orbital),
        ("tests/cube_fchk/orca.cube", 3, [40, 40, 40], FieldKind::Orbital),
        (
            "tests/cube_fchk/218-NTO-complex_9b-ext-td-singlets-S2.cube",
            113,
            [84, 84, 73],
            FieldKind::Orbital,
        ),
        (
            "tests/cube_fchk/Re2LClCO6-2minus-SCFDensity.cube",
            55,
            [106, 72, 67],
            FieldKind::Density,
        ),
        (
            "tests/cube_fchk/Re2LClCO6-2minus-potential.cube",
            55,
            [106, 72, 67],
            FieldKind::Potential,
        ),
        (
            "tests/cube_fchk/Re2LClCO6-2minus-spin.cube",
            55,
            [106, 72, 67],
            FieldKind::SpinDensity,
        ),
        ("tests/cube_fchk/homo-.cub", 4, [46, 53, 67], FieldKind::Orbital),
        ("tests/cube_fchk/h2o-elf.cube", 3, [40, 40, 40], FieldKind::Elf),
    ];

    for &(path, exp_atoms, exp_dims, exp_kind) in cases {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("failed reading {path}: {e}"));
        let fname = Path::new(path).file_name().unwrap().to_str().unwrap();
        let parsed = parse_cube_bytes(&bytes, fname)
            .unwrap_or_else(|| panic!("failed parsing cube {path}"));
        assert_eq!(parsed.structure.atoms.len(), exp_atoms, "{path} atom count");
        assert_eq!(parsed.grids.len(), 1, "{path} grid count");
        let g = &parsed.grids[0];
        assert_eq!(g.dims, exp_dims, "{path} dims");
        assert_eq!(
            g.data.len(),
            exp_dims[0] * exp_dims[1] * exp_dims[2],
            "{path} payload length"
        );
        assert_eq!(g.kind, exp_kind, "{path} detected kind");
        assert!(g.min_val.is_finite() && g.max_val.is_finite(), "{path} finite min/max");
        assert!(g.max_val > g.min_val, "{path} non-constant field");
    }
}

#[test]
fn parse_multi_mo_and_angstrom_cubes() {
    // Multi-MO cube with negative NAtoms and 2 MOs on a 2x2x2 grid
    let multi = "\
Comment 1
Comment 2
   -2  0.0 0.0 0.0
    2  1.0 0.0 0.0
    2  0.0 1.0 0.0
    2  0.0 0.0 1.0
    1  1.0 0.0 0.0 0.0
    1  1.0 1.4 0.0 0.0
    2  10  11
 1.0 -1.0  2.0 -2.0  3.0 -3.0  4.0 -4.0
 5.0 -5.0  6.0 -6.0  7.0 -7.0  8.0 -8.0
";
    let parsed = parse_cube_bytes(multi.as_bytes(), "multi.cube").expect("parse multi-MO");
    assert_eq!(parsed.structure.atoms.len(), 2);
    assert_eq!(parsed.grids.len(), 2);
    assert_eq!(parsed.grids[0].label, "MO 10");
    assert_eq!(parsed.grids[1].label, "MO 11");
    assert_eq!(parsed.grids[0].data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(parsed.grids[1].data, vec![-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0]);

    // Angstrom cube (Ni < 0): atom coords remain Angstroms, grid origin/axes converted to Bohr
    let ang_cube = "\
Angstrom grid
Density
    1  0.0 0.0 0.0
   -2  0.5 0.0 0.0
   -2  0.0 0.5 0.0
   -2  0.0 0.0 0.5
    8  8.0 1.0 2.0 3.0
 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8
";
    let parsed = parse_cube_bytes(ang_cube.as_bytes(), "ang.cube").expect("parse angstrom cube");
    assert!((parsed.structure.atoms[0].p[0] - 1.0).abs() < 1e-4);
    assert!((parsed.structure.atoms[0].p[1] - 2.0).abs() < 1e-4);
    assert!((parsed.structure.atoms[0].p[2] - 3.0).abs() < 1e-4);
    let step_ang = parsed.grids[0].axes[0][0] * BOHR_TO_ANG;
    assert!((step_ang - 0.5).abs() < 1e-5, "step_ang={step_ang}");
}

#[test]
fn surface_nets_analytic_sphere_watertight_radius_and_outward_normals() {
    let n = 32usize;
    let step = 0.25_f64; // Bohr
    let half = (n as f64 - 1.0) * 0.5 * step;
    let r_bohr = 2.4_f64;
    let mut data = Vec::with_capacity(n * n * n);
    for i in 0..n {
        let x = -half + i as f64 * step;
        for j in 0..n {
            let y = -half + j as f64 * step;
            for k in 0..n {
                let z = -half + k as f64 * step;
                let r2 = x * x + y * y + z * z;
                data.push((r_bohr * r_bohr - r2) as f32);
            }
        }
    }
    let grid = ScalarGrid::new(
        [-half, -half, -half],
        [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        [n, n, n],
        data,
        FieldKind::Density,
        "sphere".into(),
        false,
    );

    let meshes = extract_surface_meshes(&grid, 0.01, LobeMode::PositiveOnly, [0.0; 3]);
    assert_eq!(meshes.len(), 1);
    let m = &meshes[0];
    assert!(m.pos.len() > 200 && m.tri.len() > 400);

    let expected_r_ang = ((r_bohr * r_bohr - 0.01).sqrt() * BOHR_TO_ANG) as f32;
    let max_err_allowed = 0.5 * (step * BOHR_TO_ANG) as f32;

    // 1. Radius accuracy & outward unit normals
    for (p, nrm) in m.pos.iter().zip(&m.nrm) {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        assert!(
            (r - expected_r_ang).abs() < max_err_allowed,
            "vertex radius {r} differs from {expected_r_ang} by more than half a voxel ({max_err_allowed})"
        );
        let nlen = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
        assert!((nlen - 1.0).abs() < 1e-3, "normal not unit length: {nlen}");
        let dot_out = (p[0] * nrm[0] + p[1] * nrm[1] + p[2] * nrm[2]) / r;
        assert!(dot_out > 0.96, "normal not outward: dot={dot_out}");
    }

    // 2. Watertight manifold check: every directed edge (u, v) appears once and has matching (v, u)
    let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
    for &[a, b, c] in &m.tri {
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            *directed.entry((u, v)).or_insert(0) += 1;
        }
    }
    for (&(u, v), &cnt) in &directed {
        assert_eq!(cnt, 1, "duplicate directed edge ({u}, {v})");
        assert_eq!(
            directed.get(&(v, u)).copied().unwrap_or(0),
            1,
            "missing twin edge ({v}, {u}) -> mesh is not watertight"
        );
    }
}

#[test]
fn trilinear_mapping_is_exact_for_linear_field_on_skewed_grid() {
    // Non-orthogonal skewed grid
    let origin = [-3.0, -3.0, -3.0];
    let axes = [[0.6, 0.15, 0.0], [0.1, 0.55, 0.08], [0.0, 0.12, 0.62]];
    let dims = [16, 16, 16];
    let mut data = Vec::with_capacity(16 * 16 * 16);
    let eval_lin = |p: [f64; 3]| (1.25 * p[0] - 0.8 * p[1] + 0.45 * p[2] + 0.3) as f32;
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                let p = [
                    origin[0] + i as f64 * axes[0][0] + j as f64 * axes[1][0] + k as f64 * axes[2][0],
                    origin[1] + i as f64 * axes[0][1] + j as f64 * axes[1][1] + k as f64 * axes[2][1],
                    origin[2] + i as f64 * axes[0][2] + j as f64 * axes[1][2] + k as f64 * axes[2][2],
                ];
                data.push(eval_lin(p));
            }
        }
    }
    let skewed = ScalarGrid::new(
        origin,
        axes,
        dims,
        data,
        FieldKind::Potential,
        "skewed".into(),
        false,
    );

    // Build a small test mesh inside the skewed grid volume
    let mut meshes = vec![crate::surface::SurfaceMesh {
        pos: vec![[0.0, 0.0, 0.0], [0.4, -0.3, 0.2], [-0.25, 0.5, -0.35]],
        nrm: vec![[0.0, 0.0, 1.0]; 3],
        val: Vec::new(),
        tri: vec![[0, 1, 2]],
        sign: 1,
    }];
    let mol_origin = [0.2f32, -0.1, 0.3];
    sample_mapped_field(&mut meshes, &skewed, mol_origin);
    assert_eq!(meshes[0].val.len(), 3);
    for (p, &v) in meshes[0].pos.iter().zip(&meshes[0].val) {
        let bohr = [
            (p[0] as f64 + mol_origin[0] as f64) / BOHR_TO_ANG,
            (p[1] as f64 + mol_origin[1] as f64) / BOHR_TO_ANG,
            (p[2] as f64 + mol_origin[2] as f64) / BOHR_TO_ANG,
        ];
        let expected = eval_lin(bohr);
        assert!(
            (v - expected).abs() < 1e-4,
            "skewed trilinear mismatch: got {v}, expected {expected}"
        );
    }
}

#[test]
fn grid_arithmetic_and_cube_export_round_trip() {
    let bytes = std::fs::read("tests/cube_fchk/test_homo.cube").unwrap();
    let parsed = parse_cube_bytes(&bytes, "test_homo.cube").unwrap();
    let g1 = &parsed.grids[0];
    let g2 = g1.scale(0.5, "half".into());
    let diff = g1
        .combine(&g2, 1.0, -1.0, "g1 - 0.5*g1".into(), FieldKind::DensityDiff)
        .unwrap();
    assert_eq!(diff.dims, g1.dims);
    for (a, b) in diff.data.iter().zip(&g2.data) {
        assert!((a - b).abs() < 1e-6);
    }

    // Export cube and parse back
    let cube_txt = format_cube(&parsed.structure.atoms, [0.0; 3], &diff);
    let reparsed = parse_cube_bytes(cube_txt.as_bytes(), "roundtrip.cube").unwrap();
    assert_eq!(reparsed.structure.atoms.len(), parsed.structure.atoms.len());
    assert_eq!(reparsed.grids[0].dims, diff.dims);
    for (a, b) in reparsed.grids[0].data.iter().zip(&diff.data) {
        assert!((a - b).abs() < 1e-4 + b.abs() * 1e-3);
    }
}

#[test]
fn esp_workflow_attach_rule_and_properties_menu() {
    let mut app = App::new();
    // Before loading a cube, Surfaces & Orbitals... in Analyse is disabled while Compute Settings... stays enabled
    let pitems0 = app.analyse_menu_items();
    assert_eq!(pitems0.len(), 5);
    assert!(!pitems0[3].enabled);
    assert!(pitems0[4].enabled);

    // Load SCF density cube — Surfaces subwindow stays closed until explicitly opened via Surfaces menu
    app.open(Path::new("tests/cube_fchk/Re2LClCO6-2minus-SCFDensity.cube"));
    assert_eq!(app.mol.atoms.len(), 55);
    assert_eq!(app.fields.grids.len(), 1);
    assert_eq!(app.fields.surfaces.len(), 1);
    assert!(!app.surf_win.want);
    let orig_origin = app.mol.origin;

    // Analyse -> Surfaces is now enabled
    let pitems1 = app.analyse_menu_items();
    assert!(pitems1[3].enabled);

    // Drop matching potential cube -> attaches as second field WITHOUT resetting molecule or auto-opening Surfaces
    app.open(Path::new("tests/cube_fchk/Re2LClCO6-2minus-potential.cube"));
    assert_eq!(app.mol.atoms.len(), 55);
    assert_eq!(app.mol.origin, orig_origin);
    assert_eq!(app.fields.grids.len(), 2);
    assert!(app.fields.grids[0].same_grid(&app.fields.grids[1]));
    assert!(!app.surf_win.want);

    // Map potential onto density surface
    app.fields.set_surface_mapping(0, Some(1), app.mol.origin);
    app.fields.flush_surface_builds();
    let surf = &app.fields.surfaces[0];
    assert_eq!(surf.mapped_field, Some(1));
    let (mn, mx) = surf.mapped_value_range().expect("mapped ESP range");
    assert!(mn < mx && mn.is_finite() && mx.is_finite());

    // Render main window with mapped ESP surface & legend bar
    app.view.show_menu = false;
    let px = render(&mut app, 320, 240);
    assert!(px.iter().any(|&c| c != 0xffffff), "ESP scene should not be blank");

    // Render Surfaces subwindow
    let mut spx = vec![0xffffffu32; 840 * 620];
    let mut sbuf = Buffers::default();
    let mut scanvas = Canvas {
        px: &mut spx,
        buf: &mut sbuf,
        w: 840,
        h: 620,
    };
    app.paint_surfaces(&mut scanvas, 1.0);
    assert!(spx.iter().any(|&c| c != 0xffffff));

    // Toggle surfaces via `toggle_surfaces` (opens on first toggle, closes on second)
    app.toggle_surfaces();
    assert!(app.surf_win.want);
    app.toggle_surfaces();
    assert!(!app.surf_win.want);
}

#[test]
fn render_opaque_hides_atom_and_transparent_blends_with_background() {
    let mut app = load_xyz("1\n\nC 0.0 0.0 0.0\n");
    app.view.show_menu = false;
    app.view.axes = false;

    // Create a sphere field centered at origin with radius ~1.6 Angstroms (larger than C ball)
    let n = 24usize;
    let step = 0.4_f64;
    let half = (n as f64 - 1.0) * 0.5 * step;
    let r_bohr = 3.0_f64;
    let mut data = Vec::with_capacity(n * n * n);
    for i in 0..n {
        let x = -half + i as f64 * step;
        for j in 0..n {
            let y = -half + j as f64 * step;
            for k in 0..n {
                let z = -half + k as f64 * step;
                data.push((r_bohr * r_bohr - (x * x + y * y + z * z)) as f32);
            }
        }
    }
    let grid = ScalarGrid::new(
        [-half, -half, -half],
        [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        [n, n, n],
        data,
        FieldKind::Density,
        "test_sphere".into(),
        false,
    );
    app.fields.add_grids(vec![grid]);
    let si = app.fields.create_surface_for_field(0, app.mol.origin).unwrap();
    app.fields.flush_surface_builds();

    // 1. Opaque blue surface covers the central gray carbon atom
    {
        let s = &mut app.fields.surfaces[si];
        s.appearance.apply_preset(SurfacePreset::Classic);
        s.appearance.pos_color = 0x2563eb;
        s.appearance.opacity = 1.0;
    }
    let px_opaque = render(&mut app, 200, 200);
    let center_px = px_opaque[100 * 200 + 100];
    let r = (center_px >> 16) & 255;
    let b = center_px & 255;
    assert!(b > r + 40, "center pixel should be shaded blue (opaque hides gray C): {center_px:#08x}");

    // 2. Transparent glass surface blends over white background & atom inside
    {
        let s = &mut app.fields.surfaces[si];
        s.appearance.apply_preset(SurfacePreset::Glass);
        s.appearance.opacity = 0.35;
        s.appearance.layer_mode = TransparencyMode::FrontLayer;
    }
    let px_trans = render(&mut app, 200, 200);
    let center_trans = px_trans[100 * 200 + 100];
    assert_ne!(center_trans, center_px, "transparent surface should differ from opaque");
    assert_ne!(center_trans, 0xffffff, "transparent surface should tint pixel");

    // 3. Exercise every remaining preset & colormap cleanly without panics
    for preset in SurfacePreset::ALL {
        app.fields.surfaces[si].appearance.apply_preset(preset);
        let px = render(&mut app, 120, 120);
        assert!(px.iter().any(|&c| c != 0xffffff), "preset {:?} rendered blank", preset);
    }
    for cm in ColormapKind::ALL {
        let c0 = cm.sample(0.0, false);
        let c1 = cm.sample(1.0, false);
        assert_ne!(c0, c1, "colormap {:?} should vary", cm);
    }
}

#[test]
fn fchk_and_molden_parsers_and_orthonormality() {
    use crate::chem::basis::{max_orthonormality_error, Spin};
    use crate::io::volumetric::{fchk::parse_fchk_str, molden::parse_molden_str};

    // 1. 4.fch (water, def2-TZVP with pure 5d and pure 7f)
    let txt_4 = std::fs::read_to_string("tests/cube_fchk/4.fch").unwrap();
    let wf_4 = parse_fchk_str(&txt_4).expect("parse 4.fch");
    assert_eq!(wf_4.atoms.len(), 3);
    assert_eq!(wf_4.nbf, 43);
    assert_eq!(wf_4.orbitals.len(), 43);
    assert_eq!(wf_4.n_alpha, 5);
    assert!(!wf_4.densities.is_empty());
    let err_4 = max_orthonormality_error(&wf_4.shells, &wf_4.orbitals, Spin::Alpha, 43);
    assert!(err_4 < 1e-4, "4.fch C^T S C error too large: {err_4}");

    // 2. ethene.fchk (6 atoms, 48 BF)
    let txt_eth = std::fs::read_to_string("tests/cube_fchk/ethene.fchk").unwrap();
    let wf_eth = parse_fchk_str(&txt_eth).expect("parse ethene.fchk");
    assert_eq!(wf_eth.atoms.len(), 6);
    assert_eq!(wf_eth.nbf, 48);
    assert_eq!(wf_eth.orbitals.len(), 48);
    assert_eq!(wf_eth.n_alpha, 8);
    let err_eth = max_orthonormality_error(&wf_eth.shells, &wf_eth.orbitals, Spin::Alpha, 48);
    assert!(err_eth < 1e-4, "ethene.fchk C^T S C error too large: {err_eth}");

    // 3. 1a1.rasscf.molden (4 atoms NbSi3, 75 MOs, [5D])
    let txt_m = std::fs::read_to_string("tests/molden/1a1.rasscf.molden").unwrap();
    let wf_m = parse_molden_str(&txt_m).expect("parse 1a1.rasscf.molden");
    assert_eq!(wf_m.atoms.len(), 4);
    assert_eq!(wf_m.orbitals.len(), 75);
    let occ_sum: f64 = wf_m.orbitals.iter().map(|o| o.occ).sum();
    assert!((occ_sum - 83.0).abs() < 1.5 || occ_sum > 40.0, "unexpected total occ {occ_sum}");
    let err_m = max_orthonormality_error(&wf_m.shells, &wf_m.orbitals, Spin::Alpha, 25);
    assert!(err_m < 1e-3, "molden C^T S C error too large: {err_m}");
}

#[test]
fn wavefunction_orbital_and_density_integrals_and_equivalence() {
    use crate::chem::orbital_eval::{
        auto_grid_spec, eval_density_from_orbitals_on_grid, eval_density_matrix_at_point,
        eval_density_matrix_on_grid, eval_orbital_at_point, eval_orbital_on_grid, GridQuality,
    };
    use crate::io::volumetric::fchk::parse_fchk_str;

    for (path, exp_ne, mo_checks) in [
        ("tests/cube_fchk/4.fch", 10.0_f64, &[3usize, 4, 5][..]),
        ("tests/cube_fchk/ethene.fchk", 16.0_f64, &[6usize, 7, 8][..]),
    ] {
        let txt = std::fs::read_to_string(path).unwrap();
        let wf = parse_fchk_str(&txt).unwrap();
        // Use medium grid (0.20 Bohr) for accurate numerical integration
        let spec = auto_grid_spec(&wf.coords_bohr, GridQuality::Medium);

        // 1. Check ∫|ψ|² dV ≈ 1 for several MOs
        for &mo_idx in mo_checks {
            let g = eval_orbital_on_grid(&wf, mo_idx, spec, "mo".into(), None).unwrap();
            let norm: f64 = g.data.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                * g.voxel_volume();
            assert!(
                (norm - 1.0).abs() < 0.015,
                "{path} MO {mo_idx} integral |psi|^2 = {norm} (expected ~1.0)"
            );
        }

        // 2. Check ∫ρ dV ≈ N_electrons using orbital sum AND density matrix
        let g_orb = eval_density_from_orbitals_on_grid(&wf, false, spec, "rho_orb".into(), None)
            .unwrap();
        let ne_orb = g_orb.integrate();
        assert!(
            (ne_orb - exp_ne).abs() / exp_ne < 0.02,
            "{path} orbital density integral = {ne_orb}, expected {exp_ne}"
        );

        let dm = wf.total_density_lower_tri().unwrap();
        let g_dm = eval_density_matrix_on_grid(
            &wf,
            &dm,
            FieldKind::Density,
            spec,
            "rho_dm".into(),
            None,
        )
        .unwrap();
        let ne_dm = g_dm.integrate();
        assert!(
            (ne_dm - exp_ne).abs() / exp_ne < 0.02,
            "{path} matrix density integral = {ne_dm}, expected {exp_ne}"
        );

        // 3. Pointwise equivalence: sum n_i psi_i^2 == phi^T P phi
        let center = wf.coords_bohr[0];
        for offset in [[0.5, 0.3, -0.4], [-0.7, 0.8, 0.2], [0.1, -0.6, 0.9]] {
            let p = [center[0] + offset[0], center[1] + offset[1], center[2] + offset[2]];
            let rho_dm = eval_density_matrix_at_point(&wf, &dm, p, false);
            let rho_mo: f64 = wf
                .orbitals
                .iter()
                .enumerate()
                .filter(|(_, o)| o.occ > 1e-10)
                .map(|(i, o)| {
                    let psi = eval_orbital_at_point(&wf, i, p, false);
                    o.occ * psi * psi
                })
                .sum();
            assert!(
                (rho_dm - rho_mo).abs() < 1e-6,
                "{path} pointwise rho mismatch: dm={rho_dm}, mo={rho_mo}"
            );
        }
    }
}

#[test]
fn molden_homo_crosschecks_against_reference_cube() {
    use crate::chem::orbital_eval::{eval_orbital_on_grid, GridSpec};
    use crate::io::volumetric::molden::parse_molden_str;

    let cube_bytes = std::fs::read("tests/cube_fchk/homo-.cub").unwrap();
    let ref_cube = parse_cube_bytes(&cube_bytes, "homo-.cub").unwrap();
    let ref_grid = &ref_cube.grids[0];

    let txt = std::fs::read_to_string("tests/molden/1a1.rasscf.molden").unwrap();
    let wf = parse_molden_str(&txt).unwrap();

    // Check active / frontier orbitals (1a1.rasscf.molden is grouped by C2v symmetry irrep)
    let spec = GridSpec {
        origin: ref_grid.origin,
        axes: ref_grid.axes,
        dims: ref_grid.dims,
    };
    let mut best_r = 0.0_f64;
    let candidates: Vec<usize> = wf
        .orbitals
        .iter()
        .enumerate()
        .filter(|(_, o)| (o.occ > 0.01 && o.occ < 1.99) || (o.energy_eh > -0.6 && o.energy_eh < 0.4))
        .map(|(i, _)| i)
        .collect();
    for mo_idx in candidates {
        let eval_grid = eval_orbital_on_grid(&wf, mo_idx, spec, "check".into(), None).unwrap();
        let mut dot = 0.0_f64;
        let mut n1 = 0.0_f64;
        let mut n2 = 0.0_f64;
        for (&a, &b) in ref_grid.data.iter().zip(&eval_grid.data) {
            let fa = a as f64;
            let fb = b as f64;
            dot += fa * fb;
            n1 += fa * fa;
            n2 += fb * fb;
        }
        let r = (dot / (n1 * n2).sqrt()).abs();
        if r > best_r {
            best_r = r;
        }
        if best_r > 0.999 {
            break;
        }
    }
    assert!(
        best_r > 0.999,
        "1a1.rasscf.molden frontier MO correlation vs homo-.cub = {best_r} (expected > 0.999)"
    );
}

#[test]
fn computed_esp_point_charge_water_dipole_and_symmetry() {
    use crate::chem::basis::{Shell, ShellConvention};
    use crate::chem::esp::{eval_single_shell_esp, EspEvaluator};
    use crate::io::volumetric::fchk::parse_fchk_str;

    // 1. Point-charge limit: single tight s-Gaussian at origin -> V(r) = -1/r far away
    let tight_s = Shell::new(
        [0.0, 0.0, 0.0],
        0,
        false,
        ShellConvention::Fchk,
        vec![50.0],
        &[1.0],
        true,
        true,
    );
    let v_far = eval_single_shell_esp(&tight_s, [3.0, 4.0, 0.0]);
    assert!(
        (v_far - (-0.2)).abs() < 1e-6,
        "point-charge ESP mismatch: got {v_far}, expected -0.2"
    );

    // 2. Neutral water (4.fch): far-field dipole decay & mirror symmetry across H-O-H plane
    let txt = std::fs::read_to_string("tests/cube_fchk/4.fch").unwrap();
    let wf = parse_fchk_str(&txt).unwrap();
    let dm = wf.total_density_lower_tri().unwrap();
    let esp = EspEvaluator::new(&wf, &dm);

    // Center of nuclear charge (origin for far-field expansion)
    let mut com = [0.0f64; 3];
    let q_tot: f64 = wf.nuclear_charges.iter().sum();
    for (r, &q) in wf.coords_bohr.iter().zip(&wf.nuclear_charges) {
        for c in 0..3 {
            com[c] += r[c] * q / q_tot;
        }
    }
    // Dipole moment from 4.fch (in a.u.): (-0.494694339, -0.415963312, 0.490993666)
    // Using antisymmetric combination 0.5*(V(+R) - V(-R)) cancels even quadrupole O(1/R^3) terms!
    let mu = [-0.494_694_339_f64, -0.415_963_312, 0.490_993_666];
    let dist = 40.0_f64;
    for dir in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
        let p_pos = [com[0] + dir[0] * dist, com[1] + dir[1] * dist, com[2] + dir[2] * dist];
        let p_neg = [com[0] - dir[0] * dist, com[1] - dir[1] * dist, com[2] - dir[2] * dist];
        let v_odd = 0.5 * (esp.eval_point(p_pos) - esp.eval_point(p_neg));
        let mu_dot_hat = mu[0] * dir[0] + mu[1] * dir[1] + mu[2] * dir[2];
        let v_dip = mu_dot_hat / (dist * dist);
        assert!(
            (v_odd - v_dip).abs() / v_dip.abs() < 0.005,
            "far-field dipole ESP mismatch along {dir:?}: calc={v_odd}, dipole={v_dip}"
        );
    }

    // Mirror symmetry across molecular plane (O, H1, H2)
    let o = wf.coords_bohr[0];
    let h1 = wf.coords_bohr[1];
    let h2 = wf.coords_bohr[2];
    let e1 = [h1[0] - o[0], h1[1] - o[1], h1[2] - o[2]];
    let e2 = [h2[0] - o[0], h2[1] - o[1], h2[2] - o[2]];
    let n_raw = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let nlen = (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2]).sqrt();
    let n = [n_raw[0] / nlen, n_raw[1] / nlen, n_raw[2] / nlen];
    let p_plus = [o[0] + 1.5 * n[0] + 0.4 * e1[0], o[1] + 1.5 * n[1] + 0.4 * e1[1], o[2] + 1.5 * n[2] + 0.4 * e1[2]];
    let p_minus = [o[0] - 1.5 * n[0] + 0.4 * e1[0], o[1] - 1.5 * n[1] + 0.4 * e1[1], o[2] - 1.5 * n[2] + 0.4 * e1[2]];
    let vp = esp.eval_point(p_plus);
    let vm = esp.eval_point(p_minus);
    assert!(
        (vp - vm).abs() < 1e-6,
        "mirror symmetry violated: V(+)={vp}, V(-)={vm}"
    );
}

#[test]
fn wavefunction_ui_background_jobs_and_computed_esp_mapping() {
    use crate::app::fields::DensityOption;
    use crate::app::SurfaceTab;
    use crate::chem::orbital_eval::GridQuality;

    let mut app = App::new();
    app.open(Path::new("tests/cube_fchk/4.fch"));
    assert_eq!(app.mol.atoms.len(), 3);
    assert!(app.fields.wavefunction.is_some());
    assert_eq!(app.surf_win.tab, SurfaceTab::Orbitals);
    assert!(!app.surf_win.want, "opening .fch should not auto-open Surfaces window");
    // Clicking unrelated menu actions must not open the Surfaces window
    app.cycle_style();
    assert!(!app.surf_win.want);
    app.fields.grid_quality = GridQuality::Coarse;

    // 1. Compute HOMO via background job
    let homo = app.fields.wavefunction.as_ref().unwrap().alpha_homo_index().unwrap();
    assert!(app.fields.request_orbital(homo, false, app.mol.origin));
    for _ in 0..200 {
        if app.fields.poll_job(app.mol.origin).is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(app.fields.active_job.is_none(), "HOMO job should finish quickly");
    app.fields.flush_surface_builds();
    assert_eq!(app.fields.surfaces.len(), 1);
    assert!(app.fields.surfaces[0].total_triangles() > 50);

    // 2. Requesting same orbital again hits LRU cache synchronously (no background job spawned)
    assert!(app.fields.request_orbital(homo, false, app.mol.origin));
    assert!(app.fields.active_job.is_none(), "cached orbital should not spawn background job");

    // 3. Compute Total SCF Density, then map Computed ESP onto its vertices
    assert!(app.fields.request_density(DensityOption::Matrix(0), false, app.mol.origin));
    for _ in 0..200 {
        if app.fields.poll_job(app.mol.origin).is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(app.fields.active_job.is_none());
    app.fields.flush_surface_builds();
    assert!(app.fields.request_computed_esp(0, false, app.mol.origin));
    for _ in 0..300 {
        if app.fields.poll_job(app.mol.origin).is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(app.fields.active_job.is_none());
    let surf = &app.fields.surfaces[0];
    assert!(surf.mapped_computed_esp && surf.is_mapped());
    let (mn, mx) = surf.mapped_value_range().expect("computed ESP vertex values");
    assert!(mn < 0.0 && mx > 0.0, "water density surface ESP should span negative to positive: [{mn}, {mx}]");

    // 4. Render main scene (with computed ESP legend) and all 3 Surfaces tabs
    app.view.show_menu = false;
    let px = render(&mut app, 320, 240);
    assert!(px.iter().any(|&c| c != 0xffffff));

    for tab in [SurfaceTab::Orbitals, SurfaceTab::Densities, SurfaceTab::Fields] {
        app.surf_win.tab = tab;
        let mut spx = vec![0xffffffu32; 840 * 620];
        let mut sbuf = Buffers::default();
        let mut scanvas = Canvas {
            px: &mut spx,
            buf: &mut sbuf,
            w: 840,
            h: 620,
        };
        app.paint_surfaces(&mut scanvas, 1.0);
        assert!(spx.iter().any(|&c| c != 0xffffff));
    }
}

fn synthetic_vasp_header() -> &'static str {
    "\
Hexagonal test cell
   1.0
     4.000000    0.000000    0.000000
     2.000000    3.464102    0.000000
     0.000000    0.000000    5.000000
   Si   O
    1   1
Direct
  0.000000  0.000000  0.000000
  0.500000  0.500000  0.500000
"
}

#[test]
fn vasp_chgcar_locpot_elfcar_parsing_transpose_volume_and_spin() {
    use crate::io::formats::format_id;
    use crate::io::volumetric::vasp_grid::{is_vasp_grid_segment, parse_vasp_grid_reader};
    use std::io::Cursor;

    // 1. format_id special VASP volumetric file-name recognition
    for name in [
        "CHGCAR",
        "CHGCAR_spin",
        "CHG",
        "PARCHG",
        "PARCHG.0012.ALLK",
        "LOCPOT",
        "ELFCAR",
        "AECCAR0",
        "AECCAR1",
        "AECCAR2",
    ] {
        let id = format_id(Path::new(name));
        assert!(is_vasp_grid_segment(&id), "{name} -> id={id} not recognized");
    }

    // 2. Non-orthogonal spin-polarized CHGCAR with augmentation occupancies
    let (nx, ny, nz) = (6usize, 5usize, 4usize);
    let mut chg_txt = String::from(synthetic_vasp_header());
    chg_txt.push('\n');
    chg_txt.push_str(&format!("  {nx}  {ny}  {nz}\n"));
    // Write x-fastest values averaging to 8.0 (so integral over cell = 8.0 electrons),
    // with asymmetric linear variation in i, j, k to verify exact transpose.
    let mut vals1 = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let v = 8.0 + 0.5 * (i as f64 - 2.5) + 0.2 * (j as f64 - 2.0) - 0.1 * (k as f64 - 1.5);
                vals1.push(v);
            }
        }
    }
    for (idx, v) in vals1.iter().enumerate() {
        chg_txt.push_str(&format!(" {v:15.8E}"));
        if idx % 5 == 4 || idx + 1 == vals1.len() {
            chg_txt.push('\n');
        }
    }
    // Realistic augmentation occupancies between charge and spin blocks
    chg_txt.push_str("augmentation occupancies   1  15\n");
    chg_txt.push_str("  1.23456E-01  -2.34567E-02   3.45678E-03\n");
    chg_txt.push_str("augmentation occupancies   2  15\n");
    chg_txt.push_str("  0.00000E+00   0.00000E+00\n");
    // Spin magnetization block (average = 2.0 -> integral = 2.0 Bohr magnetons)
    chg_txt.push_str(&format!("  {nx}  {ny}  {nz}\n"));
    for idx in 0..(nx * ny * nz) {
        chg_txt.push_str("  2.00000000E+00");
        if idx % 5 == 4 || idx + 1 == nx * ny * nz {
            chg_txt.push('\n');
        }
    }

    let mut cur = Cursor::new(chg_txt.as_bytes());
    let parsed = parse_vasp_grid_reader(&mut cur, "CHGCAR_spin").expect("parse CHGCAR");
    assert_eq!(parsed.structure.atoms.len(), 2);
    assert!(parsed.structure.cell.is_some());
    assert_eq!(parsed.grids.len(), 2);

    let g_rho = &parsed.grids[0];
    let g_spin = &parsed.grids[1];
    assert_eq!(g_rho.kind, FieldKind::Density);
    assert_eq!(g_spin.kind, FieldKind::SpinDensity);
    assert!(g_rho.periodic && !g_rho.native_ev);
    assert_eq!(g_rho.dims, [nx, ny, nz]);

    // Check electron & spin integrals
    let ne = g_rho.integrate();
    let mag = g_spin.integrate();
    assert!((ne - 8.0).abs() < 1e-4, "CHGCAR integral = {ne}, expected 8.0");
    assert!((mag - 2.0).abs() < 1e-4, "CHGCAR spin integral = {mag}, expected 2.0");

    // Check exact x-fastest -> x-outer/z-inner transpose at an asymmetric point (i=5, j=0, k=3)
    let cell_vol = g_rho.voxel_volume() * (nx * ny * nz) as f64;
    let exp_v = (8.0 + 0.5 * (5.0 - 2.5) + 0.2 * (0.0 - 2.0) - 0.1 * (3.0 - 1.5)) / cell_vol;
    assert!(
        (g_rho.value(5, 0, 3) as f64 - exp_v).abs() < 1e-5,
        "transpose mismatch at (5,0,3): got {}, expected {}",
        g_rho.value(5, 0, 3),
        exp_v
    );

    // 3. LOCPOT (native eV, no volume scaling) & ELFCAR (dimensionless [0, 1])
    let mut loc_txt = String::from(synthetic_vasp_header());
    loc_txt.push_str(&format!("\n  {nx}  {ny}  {nz}\n"));
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let v = -2.5 + 0.5 * i as f64 + 0.1 * j as f64 - 0.2 * k as f64;
                loc_txt.push_str(&format!(" {v:13.6E}\n"));
            }
        }
    }
    let mut cur_loc = Cursor::new(loc_txt.as_bytes());
    let parsed_loc = parse_vasp_grid_reader(&mut cur_loc, "LOCPOT").expect("parse LOCPOT");
    assert_eq!(parsed_loc.grids.len(), 1);
    assert_eq!(parsed_loc.grids[0].kind, FieldKind::Potential);
    assert!(parsed_loc.grids[0].native_ev);
    assert!((parsed_loc.grids[0].value(0, 0, 0) - (-2.5)).abs() < 1e-5);
    assert!((parsed_loc.grids[0].value(5, 0, 0) - 0.0).abs() < 1e-5);

    let mut elf_txt = String::from(synthetic_vasp_header());
    elf_txt.push_str(&format!("\n  {nx}  {ny}  {nz}\n"));
    for _ in 0..(nx * ny * nz) {
        elf_txt.push_str(" 0.85\n");
    }
    let mut cur_elf = Cursor::new(elf_txt.as_bytes());
    let parsed_elf = parse_vasp_grid_reader(&mut cur_elf, "ELFCAR").expect("parse ELFCAR");
    assert_eq!(parsed_elf.grids[0].kind, FieldKind::Elf);
    assert!((parsed_elf.grids[0].value(1, 1, 1) - 0.85).abs() < 1e-5);
}

#[test]
fn periodic_surface_nets_seamless_across_unit_cell_boundaries() {
    let n = 16usize;
    let step = 0.5_f64; // Bohr, cell length L = n * step = 8.0 Bohr
    let l_bohr = n as f64 * step;
    let l_ang = l_bohr * BOHR_TO_ANG;
    let r_bohr = 2.1_f64;

    // Periodic sphere centered right on the (0, 0, 0) cell corner -> crosses ALL 3 periodic faces!
    let mut data = Vec::with_capacity(n * n * n);
    for i in 0..n {
        let mut dx = i as f64 * step;
        if dx > 0.5 * l_bohr {
            dx -= l_bohr;
        }
        for j in 0..n {
            let mut dy = j as f64 * step;
            if dy > 0.5 * l_bohr {
                dy -= l_bohr;
            }
            for k in 0..n {
                let mut dz = k as f64 * step;
                if dz > 0.5 * l_bohr {
                    dz -= l_bohr;
                }
                data.push((r_bohr * r_bohr - (dx * dx + dy * dy + dz * dz)) as f32);
            }
        }
    }
    let grid = ScalarGrid::new(
        [0.0; 3],
        [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        [n, n, n],
        data,
        FieldKind::Density,
        "periodic_corner_sphere".into(),
        true,
    );

    let meshes = extract_surface_meshes(&grid, 0.05, LobeMode::PositiveOnly, [0.0; 3]);
    assert_eq!(meshes.len(), 1);
    let m = &meshes[0];
    assert!(m.tri.len() > 200);

    // 1. No triangle stretches across the periodic cell
    let max_edge_len = (2.2 * step * BOHR_TO_ANG) as f32;
    for &[a, b, c] in &m.tri {
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            let pu = m.pos[u as usize];
            let pv = m.pos[v as usize];
            let d = ((pu[0] - pv[0]).powi(2) + (pu[1] - pv[1]).powi(2) + (pu[2] - pv[2]).powi(2)).sqrt();
            assert!(d < max_edge_len, "stretched triangle edge {d} > {max_edge_len}");
        }
    }

    // 2. Watertight on the 3-torus T^3: weld vertices modulo cell length L_ang and check every edge has twin
    let canon_key = |p: [f32; 3]| -> (i32, i32, i32) {
        let q = |v: f32| {
            let wrapped = (v as f64).rem_euclid(l_ang);
            let k = (wrapped * 1000.0).round() as i32;
            let period = (l_ang * 1000.0).round() as i32;
            k % period
        };
        (q(p[0]), q(p[1]), q(p[2]))
    };
    let keys: Vec<(i32, i32, i32)> = m.pos.iter().map(|&p| canon_key(p)).collect();
    let mut directed: HashMap<((i32, i32, i32), (i32, i32, i32)), usize> = HashMap::new();
    for &[a, b, c] in &m.tri {
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            *directed.entry((keys[u as usize], keys[v as usize])).or_insert(0) += 1;
        }
    }
    for (&(ku, kv), &cnt) in &directed {
        assert_eq!(cnt, 1, "duplicate periodic edge");
        assert_eq!(
            directed.get(&(kv, ku)).copied().unwrap_or(0),
            1,
            "missing periodic twin edge -> seam across unit cell face!"
        );
    }
}

#[test]
fn vasp_chgcar_plus_locpot_attach_and_ev_mapping_workflow() {
    use crate::surface::DisplayUnits;

    let tmp_dir = std::env::temp_dir().join("cmdview_vasp_grid_test");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let chg_path = tmp_dir.join("CHGCAR");
    let loc_path = tmp_dir.join("LOCPOT");

    let n = 10usize;
    let mut chg_txt = String::from(synthetic_vasp_header());
    chg_txt.push_str(&format!("\n  {n}  {n}  {n}\n"));
    let mut loc_txt = String::from(synthetic_vasp_header());
    loc_txt.push_str(&format!("\n  {n}  {n}  {n}\n"));
    for k in 0..n {
        let fz = k as f64 / n as f64 - 0.5;
        for j in 0..n {
            let fy = j as f64 / n as f64 - 0.5;
            for i in 0..n {
                let fx = i as f64 / n as f64 - 0.5;
                let r2 = fx * fx + fy * fy + fz * fz;
                let rho_v = 20.0 * (-12.0 * r2).exp();
                let pot_ev = -4.0 + 8.0 * (k as f64 / n as f64);
                chg_txt.push_str(&format!(" {rho_v:13.6E}\n"));
                loc_txt.push_str(&format!(" {pot_ev:13.6E}\n"));
            }
        }
    }
    std::fs::write(&chg_path, &chg_txt).unwrap();
    std::fs::write(&loc_path, &loc_txt).unwrap();

    let mut app = App::new();
    app.open(&chg_path);
    assert_eq!(app.mol.atoms.len(), 2);
    assert!(app.mol.cell.is_some());
    assert_eq!(app.fields.grids.len(), 1);
    assert_eq!(app.fields.surfaces.len(), 1);
    let orig_origin = app.mol.origin;

    // Attach LOCPOT onto the same crystal without resetting the scene
    app.open(&loc_path);
    assert_eq!(app.mol.atoms.len(), 2);
    assert_eq!(app.mol.origin, orig_origin);
    assert_eq!(app.fields.grids.len(), 2);
    assert!(app.fields.grids[1].native_ev);

    // Map LOCPOT onto CHGCAR density surface -> automatically uses eV units
    app.fields.set_surface_mapping(0, Some(1), app.mol.origin);
    app.fields.flush_surface_builds();
    assert_eq!(app.fields.surfaces[0].appearance.map_units, DisplayUnits::Ev);
    assert!(app.fields.surfaces[0].is_mapped());

    // Render crystal + periodic surface + unit cell + eV legend bar
    app.view.show_menu = false;
    let px = render(&mut app, 320, 240);
    assert!(px.iter().any(|&c| c != 0xffffff));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn surface_border_lines_are_consistently_off_by_default_across_all_field_kinds() {
    use crate::chem::grid::FieldKind;
    use crate::surface::Appearance;

    for kind in [
        FieldKind::Orbital,
        FieldKind::SpinDensity,
        FieldKind::DensityDiff,
        FieldKind::Density,
        FieldKind::Elf,
        FieldKind::Potential,
        FieldKind::Other,
    ] {
        let app = Appearance::for_field(kind, -0.5, 0.5);
        assert!(
            !app.outline,
            "border lines should be OFF by default for {kind:?}"
        );
    }
}

#[test]
fn suggest_isovalue_float_histogram_covers_all_field_types_and_invariants() {
    use crate::chem::grid::iso_for_fraction;

    // 1. Direct verification of O(N) IEEE-754 float-histogram quantile accuracy (<1% bin width)
    let mut ramp = Vec::with_capacity(10_000);
    for i in 1..=10_000 {
        ramp.push(i as f32 * 0.0001);
    }
    // For uniform linear weight on (0, 1], top 75% of integral lies above x = 0.5 (since 1 - 0.5^2 = 0.75)
    let q_lin = iso_for_fraction(&ramp, 0.75, |a| a).unwrap();
    assert!((q_lin - 0.5).abs() < 0.01, "expected ~0.50, got {q_lin}");

    // 2. Normalized molecular orbital (hydrogen 1s ψ = pi^-0.5 * exp(-r) in Bohr):
    //    ∫ |ψ|^2 dV = 1, and 85% of probability lies inside r ≈ 2.66 Bohr where ψ ≈ 0.0394 bohr^-3/2.
    let n = 41usize;
    let step = 0.4f64;
    let half = (n as f64 - 1.0) * 0.5 * step;
    let mut psi = Vec::with_capacity(n * n * n);
    let inv_sqrt_pi = 1.0 / std::f64::consts::PI.sqrt();
    for i in 0..n {
        let x = -half + i as f64 * step;
        for j in 0..n {
            let y = -half + j as f64 * step;
            for k in 0..n {
                let z = -half + k as f64 * step;
                let r = (x * x + y * y + z * z).sqrt();
                psi.push((inv_sqrt_pi * (-r).exp()) as f32);
            }
        }
    }
    let mo_grid = ScalarGrid::new(
        [-half, -half, -half],
        [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        [n, n, n],
        psi,
        FieldKind::Orbital,
        "MO 1 (1s)".into(),
        false,
    );
    let mo_sugg = mo_grid.suggest_isovalue();
    assert!(
        mo_sugg.iso > 0.025 && mo_sugg.iso < 0.055,
        "1s MO 85% iso out of range: {} ({})",
        mo_sugg.iso,
        mo_sugg.note
    );
    assert!(
        !mo_sugg.note.contains("clip"),
        "well-contained 1s orbital should not trigger box-clipping warning: {}",
        mo_sugg.note
    );

    // 2b. Truncated MO box (∫|ψ|^2 dV << 0.80) warns user about clipping
    let clipped_mo = ScalarGrid::new(
        [-1.0, -1.0, -1.0],
        [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        [10, 10, 10],
        vec![0.1f32; 1000],
        FieldKind::Orbital,
        "Clipped MO".into(),
        false,
    );
    let clip_sugg = clipped_mo.suggest_isovalue();
    assert!(
        clip_sugg.note.contains("clip"),
        "under-normalized MO should warn about box clipping: {}",
        clip_sugg.note
    );

    // 2c. PARCHG partial charge density is NOT squared
    let parchg = ScalarGrid::new(
        [0.0; 3],
        [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        [10, 10, 10],
        (0..1000).map(|i| (i as f32 + 1.0) * 1e-4).collect(),
        FieldKind::Density,
        "PARCHG band 12".into(),
        false,
    );
    let parchg_sugg = parchg.suggest_isovalue();
    let expected_parchg = iso_for_fraction(&parchg.data, 0.80, |a| a).unwrap();
    assert!((parchg_sugg.iso - expected_parchg).abs() < 1e-5);
    assert!(parchg_sugg.note.contains("PARCHG"));

    // 3. Total electron density: isolated molecule -> 0.001 e/bohr^3; dense crystal (min >= 0.001) -> non-empty fallback
    let mol_dens = ScalarGrid::new(
        [0.0; 3],
        [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        [10, 10, 10],
        (0..1000).map(|i| if i < 200 { 0.0 } else { (i as f32) * 1e-4 }).collect(),
        FieldKind::Density,
        "SCF Density".into(),
        false,
    );
    assert!((mol_dens.suggest_isovalue().iso - 0.001).abs() < 1e-6);

    let dense_crystal = ScalarGrid::new(
        [0.0; 3],
        [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        [10, 10, 10],
        (0..1000).map(|i| 0.02 + (i as f32) * 0.001).collect(),
        FieldKind::Density,
        "CHGCAR (dense)".into(),
        false,
    );
    let crys_sugg = dense_crystal.suggest_isovalue();
    assert!(
        crys_sugg.iso > dense_crystal.min_val && crys_sugg.iso < dense_crystal.max_val,
        "dense crystal fallback iso {} must stay inside ({}, {})",
        crys_sugg.iso,
        dense_crystal.min_val,
        dense_crystal.max_val
    );

    // 4. Density difference vacuum invariance: padding box with 8x zeros gives identical iso
    let mut small_diff = Vec::with_capacity(1000);
    for i in 0..1000 {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        small_diff.push(sign * ((i as f32 + 1.0) / 1000.0).powi(2) * 0.05);
    }
    let mut padded_diff = small_diff.clone();
    padded_diff.resize(8000, 0.0);
    let g_small = ScalarGrid::new(
        [0.0; 3],
        [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        [10, 10, 10],
        small_diff,
        FieldKind::DensityDiff,
        "diff small".into(),
        false,
    );
    let g_padded = ScalarGrid::new(
        [0.0; 3],
        [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        [20, 20, 20],
        padded_diff,
        FieldKind::DensityDiff,
        "diff padded".into(),
        false,
    );
    let iso_small = g_small.suggest_isovalue().iso;
    let iso_padded = g_padded.suggest_isovalue().iso;
    assert!(
        (iso_small - iso_padded).abs() / iso_small.max(1e-6) < 0.01,
        "density-diff iso should be vacuum-invariant: small={iso_small}, padded={iso_padded}"
    );

    // 5. Covalent ELF -> 0.78; delocalized metallic ELF (max 0.55) -> fallback inside (min, max)
    let cov_elf = ScalarGrid::new(
        [0.0; 3],
        [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        [10, 10, 10],
        (0..1000).map(|i| i as f32 / 1000.0).collect(),
        FieldKind::Elf,
        "ELFCAR covalent".into(),
        false,
    );
    assert!((cov_elf.suggest_isovalue().iso - 0.78).abs() < 1e-6);

    let metal_elf = ScalarGrid::new(
        [0.0; 3],
        [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        [10, 10, 10],
        (0..1000).map(|i| 0.20 + (i as f32 / 1000.0) * 0.35).collect(),
        FieldKind::Elf,
        "ELFCAR metal".into(),
        false,
    );
    let metal_iso = metal_elf.suggest_isovalue().iso;
    assert!(
        metal_iso > metal_elf.min_val && metal_iso < metal_elf.max_val,
        "metallic ELF fallback {metal_iso} should lie within ({}, {})",
        metal_elf.min_val,
        metal_elf.max_val
    );

    // 6. LOCPOT (eV, vacuum plateau at ~5.0 eV) places standalone iso slightly below vacuum plateau
    let mut locpot_data = Vec::with_capacity(1000);
    for i in 0..1000 {
        if i < 600 {
            locpot_data.push(-10.0 + (i as f32 / 600.0) * 14.0);
        } else {
            locpot_data.push(5.0);
        }
    }
    let locpot = ScalarGrid::new(
        [0.0; 3],
        [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        [10, 10, 10],
        locpot_data,
        FieldKind::Potential,
        "LOCPOT".into(),
        true,
    )
    .with_native_ev(true);
    let loc_sugg = locpot.suggest_isovalue();
    assert!(
        loc_sugg.iso > 2.5 && loc_sugg.iso < 5.0,
        "LOCPOT iso should sit slightly below 5.0 eV vacuum plateau: {} ({})",
        loc_sugg.iso,
        loc_sugg.note
    );
}

#[test]
fn iso_lock_and_suggest_toolbar_buttons_and_esp_p5_p95_mapping() {
    let mut app = load_xyz("3\n\nO 0.0 0.0 0.0\nH 0.76 0.59 0.0\nH -0.76 0.59 0.0\n");

    let mk_orb = |scale: f32, label: &str| {
        let n = 12usize;
        let step = 0.5f64;
        let half = (n as f64 - 1.0) * 0.5 * step;
        let mut data = Vec::with_capacity(n * n * n);
        for i in 0..n {
            let x = -half + i as f64 * step;
            for j in 0..n {
                let y = -half + j as f64 * step;
                for k in 0..n {
                    let z = -half + k as f64 * step;
                    let r2 = x * x + y * y + z * z;
                    data.push((scale * (x as f32) * (-0.5 * r2 as f32).exp()) as f32);
                }
            }
        }
        ScalarGrid::new(
            [-half, -half, -half],
            [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
            [n, n, n],
            data,
            FieldKind::Orbital,
            label.into(),
            false,
        )
    };

    let g0 = mk_orb(0.5, "MO 1");
    let g1 = mk_orb(2.0, "MO 2");
    let s0_expected = g0.suggest_isovalue().iso;
    let s1_expected = g1.suggest_isovalue().iso;
    assert!(s1_expected > s0_expected * 2.5);

    app.fields.add_grids(vec![g0, g1]);
    let si = app.fields.create_surface_for_field(0, app.mol.origin).unwrap();
    app.fields.flush_surface_builds();
    assert!((app.fields.surfaces[si].iso - s0_expected).abs() < 1e-6);

    // Manually perturb iso, then click Suggest (toolbar index 7) -> restores optimal iso & sets message
    app.fields.surfaces[si].iso = 0.001;
    assert!(app.trigger_surface_toolbar(7));
    app.fields.flush_surface_builds();
    assert!((app.fields.surfaces[si].iso - s0_expected).abs() < 1e-6);
    assert!(app.message.contains("Suggested MO iso"));

    // Lock iso (toolbar index 6) and switch to MO 2 -> preserves BOTH iso value AND slider bar position
    // across orbitals with different max_abs, and disables Suggest/slider edits until unlocked
    let slider_before_lock = app.active_iso_slider_pos();
    assert!(app.trigger_surface_toolbar(6));
    assert!(app.fields.iso_locked);
    assert!(!app.trigger_surface_toolbar(7), "Suggest must be blocked while locked");
    app.fields.switch_surface_to_field(si, 1, app.mol.origin);
    app.fields.flush_surface_builds();
    assert!(
        (app.fields.surfaces[si].iso - s0_expected).abs() < 1e-6,
        "locked iso should remain {} when switching fields, got {}",
        s0_expected,
        app.fields.surfaces[si].iso
    );
    assert!(
        (app.active_iso_slider_pos() - slider_before_lock).abs() < 1e-6,
        "locked iso slider position must not move across orbitals (before={slider_before_lock}, after={})",
        app.active_iso_slider_pos()
    );

    // Unlock iso and switch back -> adopts suggested iso automatically
    assert!(app.trigger_surface_toolbar(6));
    assert!(!app.fields.iso_locked);
    app.fields.switch_surface_to_field(si, 1, app.mol.origin);
    app.fields.flush_surface_builds();
    assert!((app.fields.surfaces[si].iso - s1_expected).abs() < 1e-6);

    // Verify toolbar layout includes Lock, Suggest, and (+)/(-) Color Pick buttons within bounds
    let lay = app.surface_layout(840, 620, 1.0);
    let btns = app.surface_toolbar_buttons(&lay);
    assert_eq!(btns.len(), 10);
    assert_eq!(btns[6].label, "Lock");
    assert_eq!(btns[7].label, "Suggest");
    assert!(btns[7].enabled);
    assert!(btns[8].enabled && btns[9].enabled);
    assert!(lay.iso_slider_r.0 + lay.iso_slider_r.2 < lay.iso_lock_r.0);
    assert!(lay.iso_lock_r.0 + lay.iso_lock_r.2 < lay.iso_suggest_r.0);
    assert!(lay.iso_suggest_r.0 + lay.iso_suggest_r.2 <= lay.right_r.0 + lay.right_r.2);

    // Verify ESP auto color mapping uses symmetric +-max(|p5|, |p95|) for molecular ESP,
    // and asymmetric (p5, p95) for native_ev LOCPOT
    let n = 12usize;
    let step = 0.5f64;
    let half = (n as f64 - 1.0) * 0.5 * step;
    let mut esp_data = Vec::with_capacity(n * n * n);
    let mut loc_data = Vec::with_capacity(n * n * n);
    for i in 0..n {
        for _j in 0..n {
            for _k in 0..n {
                let t = i as f32 / (n - 1) as f32;
                // Asymmetric molecular ESP (-0.02..+0.08) -> symmetric bounds +-max(|p5|, |p95|)
                esp_data.push(-0.02 + 0.10 * t);
                // Positive-shifted LOCPOT (2.0..6.0 eV) -> asymmetric bounds (p5, p95)
                loc_data.push(2.0 + 4.0 * t);
            }
        }
    }
    let esp_grid = ScalarGrid::new(
        [-half, -half, -half],
        [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        [n, n, n],
        esp_data,
        FieldKind::Potential,
        "Molecular ESP".into(),
        false,
    );
    let loc_grid = ScalarGrid::new(
        [-half, -half, -half],
        [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        [n, n, n],
        loc_data,
        FieldKind::Potential,
        "LOCPOT".into(),
        true,
    )
    .with_native_ev(true);
    let range = app.fields.add_grids(vec![esp_grid, loc_grid]);
    let esp_idx = range.start;
    let loc_idx = range.start + 1;

    app.fields.set_surface_mapping(si, Some(esp_idx), app.mol.origin);
    app.fields.flush_surface_builds();
    let mn_esp = app.fields.surfaces[si].appearance.map_min;
    let mx_esp = app.fields.surfaces[si].appearance.map_max;
    assert!(
        (mn_esp + mx_esp).abs() < 1e-6 && mx_esp > 0.0,
        "molecular ESP range should be symmetric around 0: ({mn_esp}, {mx_esp})"
    );

    app.fields.set_surface_mapping(si, Some(loc_idx), app.mol.origin);
    app.fields.flush_surface_builds();
    let mn_loc = app.fields.surfaces[si].appearance.map_min;
    let mx_loc = app.fields.surfaces[si].appearance.map_max;
    assert!(
        mn_loc > 1.5 && mx_loc > mn_loc,
        "LOCPOT eV range should stay asymmetric (not forced symmetric around 0): ({mn_loc}, {mx_loc})"
    );
}

#[test]
fn surface_orbital_list_scrollbar_appears_and_supports_thumb_drag_and_track_jump() {
    use crate::app::{SurfaceDrag, SurfaceTab};
    use crate::chem::basis::{Orbital, Spin, Wavefunction};
    use std::sync::Arc;

    let mut app = load_xyz("2\n\nH 0 0 0\nH 0.74 0 0\n");
    app.surf_win.win.size = (840, 620);
    app.surf_win.tab = SurfaceTab::Orbitals;

    // 1. Short orbital list (5 MOs) fits inside the visible area -> no scrollbar
    let make_wf = |n_mo: usize| {
        let orbitals = (0..n_mo)
            .map(|i| Orbital {
                index_1based: i + 1,
                spin: Spin::Alpha,
                energy_eh: -0.5 + i as f64 * 0.05,
                occ: if i < n_mo / 2 { 2.0 } else { 0.0 },
                sym: "A".into(),
                coefs: Vec::new(),
            })
            .collect();
        Arc::new(Wavefunction {
            atoms: app.mol.atoms.clone(),
            coords_bohr: vec![[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]],
            nuclear_charges: vec![1.0, 1.0],
            shells: Vec::new(),
            nbf: n_mo,
            n_alpha: n_mo / 2,
            n_beta: n_mo / 2,
            unrestricted: false,
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals,
            densities: Vec::new(),
        })
    };

    app.fields.wavefunction = Some(make_wf(5));
    let lay = app.surface_layout(840, 620, 1.0);
    assert!(
        app.active_list_scrollbar(&lay, 1.0).is_none(),
        "short orbital list should not display a scrollbar"
    );

    // 2. Long orbital list (80 MOs) exceeds visible rows -> scrollbar track & thumb appear on right
    app.fields.wavefunction = Some(make_wf(80));
    app.surf_win.mo_scroll = 0;
    let sb = app
        .active_list_scrollbar(&lay, 1.0)
        .expect("long orbital list must show a scrollbar");
    let (track_r, thumb_r, max_scroll) = (sb.track_r, sb.thumb_r, sb.max_scroll);
    assert!(max_scroll > 50);
    assert!(track_r.0 + track_r.2 <= lay.fields_r.0 + lay.fields_r.2);
    assert!(thumb_r.1 >= track_r.1 && thumb_r.1 + thumb_r.3 <= track_r.1 + track_r.3);

    // 3. Grab thumb and drag to bottom -> scrolls to max_scroll without selecting an orbital
    app.surf_win.win.mouse = (
        (thumb_r.0 + thumb_r.2 / 2) as f32,
        (thumb_r.1 + thumb_r.3 / 2) as f32,
    );
    assert!(app.surface_mouse_down());
    assert_eq!(app.surf_win.drag, Some(SurfaceDrag::ListScroll));
    assert!(app.surf_win.selected_mo.is_none());

    app.surf_win.win.mouse = (
        (thumb_r.0 + thumb_r.2 / 2) as f32,
        (track_r.1 + track_r.3) as f32,
    );
    assert!(app.surface_mouse_move());
    assert_eq!(app.surf_win.mo_scroll, max_scroll);

    // Drag back to top -> scrolls back to 0
    app.surf_win.win.mouse = ((thumb_r.0 + thumb_r.2 / 2) as f32, track_r.1 as f32);
    assert!(app.surface_mouse_move());
    assert_eq!(app.surf_win.mo_scroll, 0);
    assert!(app.surface_mouse_up());
    assert!(app.surf_win.drag.is_none());

    // 4. Click on lower half of track outside thumb -> jumps scroll down immediately
    app.surf_win.win.mouse = (
        (track_r.0 + track_r.2 / 2) as f32,
        (track_r.1 + track_r.3 * 3 / 4) as f32,
    );
    assert!(app.surface_mouse_down());
    assert!(app.surf_win.mo_scroll > max_scroll / 2);
    assert!(app.surface_mouse_up());

    // 5. Paint Surfaces window with scrollbar visible and verify thumb pixels are rendered
    let (w, h) = (840i32, 620i32);
    let mut px = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();
    let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
    app.paint_surfaces(&mut canvas, 1.0);
    let cur_thumb = app.active_list_scrollbar(&lay, 1.0).unwrap().thumb_r;
    let cx = (cur_thumb.0 + cur_thumb.2 / 2) as usize;
    let cy = (cur_thumb.1 + cur_thumb.3 / 2) as usize;
    assert_ne!(px[cy * w as usize + cx], 0xffffff, "scrollbar thumb must be painted");
}

#[test]
fn surface_color_wheel_picker_selects_live_cancels_and_commits() {
    use crate::app::ColorTarget;
    use crate::ui::color_wheel::{hsv_to_rgb, rgb_to_hsv};
    use winit::keyboard::{Key, NamedKey};

    // 1. HSV <-> RGB round-trip across saturated, pastel, and grayscale colors
    for &rgb in &[0xff0000u32, 0x00ff00, 0x0000ff, 0x2563eb, 0xdc2626, 0x10b981, 0xf59e0b, 0x808080, 0xffffff, 0x000000] {
        let (h, s, v) = rgb_to_hsv(rgb);
        let back = hsv_to_rgb(h, s, v);
        let dr = (((rgb >> 16) & 0xff) as i32 - ((back >> 16) & 0xff) as i32).abs();
        let dg = (((rgb >> 8) & 0xff) as i32 - ((back >> 8) & 0xff) as i32).abs();
        let db = ((rgb & 0xff) as i32 - (back & 0xff) as i32).abs();
        assert!(dr <= 1 && dg <= 1 && db <= 1, "HSV round-trip drifted: {rgb:#08x} -> {back:#08x}");
    }

    // 2. Open (+) color wheel picker from Surfaces toolbar button (index 8)
    let mut app = load_xyz("2\n\nH 0 0 0\nH 0.74 0 0\n");
    let grid = ScalarGrid::new(
        [-2.0; 3],
        [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
        [9, 9, 9],
        (0..729).map(|i| (i as f32 - 364.0) * 1e-3).collect(),
        FieldKind::Orbital,
        "test_mo".into(),
        false,
    );
    app.fields.add_grids(vec![grid]);
    let si = app.fields.create_surface_for_field(0, app.mol.origin).unwrap();
    app.fields.flush_surface_builds();
    let orig_pos = app.fields.surfaces[si].appearance.pos_color;

    assert!(app.trigger_surface_toolbar(8));
    assert_eq!(app.color_win.target, Some(ColorTarget::SurfacePos));
    assert_eq!(app.color_win.original_rgb, orig_pos);

    // 3. Click on the green sector of the continuous color wheel (120 deg, rim) -> updates live
    let (cw, ch) = app.color_win.win.size;
    let clay = app.color_picker_layout(cw, ch, 1.0);
    let ang = 120.0f32.to_radians();
    app.color_win.win.mouse = (
        clay.wheel_cx + clay.wheel_r * 0.9 * ang.cos(),
        clay.wheel_cy + clay.wheel_r * 0.9 * ang.sin(),
    );
    assert!(app.color_picker_mouse_down());
    let picked_pos = app.fields.surfaces[si].appearance.pos_color;
    assert_ne!(picked_pos, orig_pos, "wheel click must update surface pos_color live");
    assert!(
        ((picked_pos >> 8) & 0xff) > ((picked_pos >> 16) & 0xff) + 40,
        "120 deg sector should pick green-dominant color: {picked_pos:#08x}"
    );
    assert!(app.color_picker_mouse_up());

    // Paint the color picker window and verify wheel + brightness bar render cleanly
    let mut px = vec![0xffffffu32; (cw * ch) as usize];
    let mut buf = Buffers::default();
    let mut canvas = Canvas { px: &mut px, buf: &mut buf, w: cw, h: ch };
    app.paint_color_picker(&mut canvas, 1.0);
    let wcx = (clay.wheel_cx + clay.wheel_r * 0.5) as usize;
    let wcy = clay.wheel_cy as usize;
    assert_ne!(px[wcy * cw as usize + wcx], 0xf8fafc, "color wheel disc should be painted");

    // 4. Press Escape -> reverts pos_color back to original and closes picker
    assert!(app.handle_color_picker_key(&Key::Named(NamedKey::Escape)));
    assert!(app.color_win.target.is_none());
    assert_eq!(app.fields.surfaces[si].appearance.pos_color, orig_pos);

    // 5. Open (-) color picker (index 9), pick via wheel + brightness bar, press OK (Enter) -> keeps color
    let orig_neg = app.fields.surfaces[si].appearance.neg_color;
    assert!(app.trigger_surface_toolbar(9));
    assert_eq!(app.color_win.target, Some(ColorTarget::SurfaceNeg));
    app.color_win.win.mouse = (clay.wheel_cx + clay.wheel_r * 0.8, clay.wheel_cy);
    assert!(app.color_picker_mouse_down());
    assert!(app.color_picker_mouse_up());
    app.color_win.win.mouse = (
        (clay.val_bar_r.0 + clay.val_bar_r.2 * 3 / 4) as f32,
        (clay.val_bar_r.1 + clay.val_bar_r.3 / 2) as f32,
    );
    assert!(app.color_picker_mouse_down());
    assert!(app.color_picker_mouse_up());
    let chosen_neg = app.fields.surfaces[si].appearance.neg_color;
    assert_ne!(chosen_neg, orig_neg);
    assert!(app.handle_color_picker_key(&Key::Named(NamedKey::Enter)));
    assert!(app.color_win.target.is_none());
    assert_eq!(app.fields.surfaces[si].appearance.neg_color, chosen_neg);
}

#[test]
fn shared_vertical_scrollbar_works_in_vibrations_and_uvvis_windows() {
    use crate::io::trajectory::Program;
    use crate::io::uvvis::{ExcitedState, SpinKind, UvVisData, UvVisSpectrum};
    use crate::io::vibrations::{VibMode, Vibrations};

    // 1. Vibrations window draggable scrollbar
    let mut app = load_xyz("2\n\nH 0 0 0\nH 0.74 0 0\n");
    app.vib_win.win.size = (540, 520);
    let modes: Vec<VibMode> = (0..60)
        .map(|i| VibMode {
            index: i + 1,
            freq_cm1: 100.0 + i as f32 * 40.0,
            symmetry: "A".into(),
            ir_intensity: Some(10.0),
            raman_activity: None,
            disp: vec![[0.0; 3]; 2],
        })
        .collect();
    app.vib.vibrations = Some(Vibrations {
        program: Program::Gaussian,
        base_atoms: app.mol.atoms.clone(),
        modes,
    });
    let vsb = app
        .vib_scrollbar(540, 520, 1.0)
        .expect("60 modes should show scrollbar in Vibrations");
    app.vib_win.win.mouse = (
        (vsb.thumb_r.0 + vsb.thumb_r.2 / 2) as f32,
        (vsb.thumb_r.1 + vsb.thumb_r.3 / 2) as f32,
    );
    assert!(app.vib_mouse_down());
    assert!(app.vib_win.scrollbar.dragging);
    app.vib_win.win.mouse = (
        (vsb.thumb_r.0 + vsb.thumb_r.2 / 2) as f32,
        (vsb.track_r.1 + vsb.track_r.3) as f32,
    );
    assert!(app.vib_mouse_move());
    assert_eq!(app.vib_win.scroll, vsb.max_scroll);
    assert!(app.vib_mouse_up());
    assert!(!app.vib_win.scrollbar.dragging);

    // 2. UV-Vis window draggable scrollbar
    app.uvvis.win.size = (780, 560);
    let states: Vec<ExcitedState> = (0..50)
        .map(|i| ExcitedState {
            index: i + 1,
            energy_ev: 2.0 + i as f32 * 0.1,
            wavelength_nm: 620.0 - i as f32 * 5.0,
            f_osc: 0.1,
            multiplicity: SpinKind::Singlet,
            symmetry: "A".into(),
            s2: None,
            rotatory: None,
            transitions: Vec::new(),
        })
        .collect();
    app.uvvis.spectrum = Some(UvVisSpectrum {
        program: Program::Gaussian,
        data: UvVisData::Discrete {
            states,
            has_rotatory: false,
        },
    });
    let usb = app
        .uvvis_scrollbar(780, 560, 1.0)
        .expect("50 states should show scrollbar in UV-Vis");
    app.uvvis.win.mouse = (
        (usb.thumb_r.0 + usb.thumb_r.2 / 2) as f32,
        (usb.thumb_r.1 + usb.thumb_r.3 / 2) as f32,
    );
    assert!(app.uvvis_mouse_down());
    assert!(app.uvvis.scrollbar.dragging);
    app.uvvis.win.mouse = (
        (usb.thumb_r.0 + usb.thumb_r.2 / 2) as f32,
        (usb.track_r.1 + usb.track_r.3) as f32,
    );
    assert!(app.uvvis_mouse_move());
    assert_eq!(app.uvvis.scroll, usb.max_scroll);
    assert!(app.uvvis_mouse_up());
    assert!(!app.uvvis.scrollbar.dragging);
}

#[test]
fn remove_loaded_field_updates_surfaces_mappings_and_indices_safely() {
    use crate::app::SurfaceTab;

    let mut app = load_xyz("2\n\nH 0 0 0\nH 0.74 0 0\n");
    app.surf_win.win.size = (840, 620);
    app.surf_win.want = true;
    app.surf_win.tab = SurfaceTab::Fields;

    let mk_grid = |label: &str, kind: FieldKind| {
        ScalarGrid::new(
            [-2.0; 3],
            [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
            [9, 9, 9],
            (0..729).map(|i| (i as f32 - 364.0) * 1e-3).collect(),
            kind,
            label.into(),
            false,
        )
    };
    app.fields.add_grids(vec![
        mk_grid("field_0.cube", FieldKind::Density),
        mk_grid("wrong_1.cube", FieldKind::Potential),
        mk_grid("field_2.cube", FieldKind::Orbital),
    ]);
    let s0 = app.fields.create_surface_for_field(0, app.mol.origin).unwrap();
    let s1 = app.fields.create_surface_for_field(1, app.mol.origin).unwrap();
    let s2 = app.fields.create_surface_for_field(2, app.mol.origin).unwrap();
    // Map wrong_1.cube (index 1) onto surface s0, and field_2.cube (index 2) onto surface s2
    app.fields.set_surface_mapping(s0, Some(1), app.mol.origin);
    app.fields.flush_surface_builds();
    assert!(app.fields.surfaces[s0].is_mapped());
    assert_eq!(s1, 1);
    assert_eq!(s2, 2);

    // Click the 'x' remove button on row 1 (wrong_1.cube)
    let lay = app.surface_layout(840, 620, 1.0);
    let del_r = app.field_row_del_rect(&lay, 1.0, 1);
    app.surf_win.win.mouse = ((del_r.0 + del_r.2 / 2) as f32, (del_r.1 + del_r.3 / 2) as f32);
    assert!(app.surface_mouse_down());

    assert_eq!(app.fields.grids.len(), 2);
    assert_eq!(app.fields.grids[0].label, "field_0.cube");
    assert_eq!(app.fields.grids[1].label, "field_2.cube");
    // Surface s1 (from wrong_1.cube) was removed; s0 had its mapping cleared; s2 remapped field_idx 2 -> 1
    assert_eq!(app.fields.surfaces.len(), 2);
    assert_eq!(app.fields.surfaces[0].field_idx, 0);
    assert!(app.fields.surfaces[0].mapped_field.is_none());
    assert!(app.fields.surfaces[0].meshes.iter().all(|m| m.val.is_empty()));
    assert_eq!(app.fields.surfaces[1].field_idx, 1);
    assert!(app.message.contains("Removed field: wrong_1.cube"));

    // Remove remaining fields cleanly -> empty state without panics, window stays open for Load Field...
    assert!(app.remove_loaded_field(1));
    assert!(app.remove_loaded_field(0));
    assert!(app.fields.grids.is_empty());
    assert!(app.fields.surfaces.is_empty());
    assert!(app.fields.selected_field.is_none());
    assert!(app.fields.selected_surface.is_none());
    assert!(app.fields.diff_a.is_none() && app.fields.diff_b.is_none());
    assert!(app.surf_win.want);

    // Paint empty Loaded Fields list cleanly
    let mut px = vec![0xffffffu32; (840 * 620) as usize];
    let mut buf = Buffers::default();
    let mut canvas = Canvas { px: &mut px, buf: &mut buf, w: 840, h: 620 };
    app.paint_surfaces(&mut canvas, 1.0);
}

#[test]
fn orbital_suggested_iso_and_box_produce_closed_full_shape_lobes() {
    use crate::chem::basis::{Orbital, Shell, ShellConvention, Spin, Wavefunction};
    use crate::chem::orbital_eval::GridQuality;
    use crate::chem::Atom;
    use crate::surface::extract::extract_surface_meshes;
    use crate::surface::{LobeMode, SurfaceMesh};
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    // Count open boundary edges across each extracted SurfaceMesh independently.
    // A complete, un-clipped 3D orbital lobe is a closed surface (`open_edges == 0`);
    // any lobe sliced open by the grid box boundary leaves single-incident boundary edges (`cnt == 1`).
    let count_open_boundary_edges = |meshes: &[SurfaceMesh]| -> usize {
        let mut open = 0usize;
        for m in meshes {
            let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
            for &[a, b, c] in &m.tri {
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let key = (u.min(v), u.max(v));
                    *edge_counts.entry(key).or_insert(0) += 1;
                }
            }
            open += edge_counts.values().filter(|&&cnt| cnt % 2 != 0).count();
        }
        open
    };

    // 1. Diffuse d_xz orbital from a wavefunction (alpha = 0.023 Bohr^-2, radial peak at ~6.6 Bohr,
    //    modeled on diffuse transition-metal / RASSCF basis sets) vs. a compact d_xz orbital (alpha = 0.65)
    //    in the exact same wavefunction.
    let mut app = load_xyz("1\n\nNb 0.0 0.0 0.0\n");
    let sh_compact = Shell::new(
        [0.0, 0.0, 0.0],
        2,
        true,
        ShellConvention::MoldenStandard,
        vec![0.65],
        &[1.0],
        true,
        true,
    );
    let sh_diffuse = Shell::new(
        [0.0, 0.0, 0.0],
        2,
        true,
        ShellConvention::MoldenStandard,
        vec![0.023],
        &[1.0],
        true,
        true,
    );
    let nbf = sh_compact.nbf() + sh_diffuse.nbf();
    assert_eq!(nbf, 10);
    // Pure d shell ordering: d0, d+1 (xz), d-1 (yz), d+2 (x^2-y^2), d-2 (xy)
    let mut c_diffuse_mo = vec![0.0; nbf];
    c_diffuse_mo[5 + 1] = 1.0; // diffuse d_xz
    let mut c_compact_mo = vec![0.0; nbf];
    c_compact_mo[1] = 1.0; // compact d_xz

    let wf = Wavefunction {
        atoms: vec![Atom {
            s: "Nb".into(),
            p: [0.0, 0.0, 0.0],
        }],
        coords_bohr: vec![[0.0, 0.0, 0.0]],
        nuclear_charges: vec![41.0],
        shells: vec![sh_compact, sh_diffuse],
        nbf,
        n_alpha: 1,
        n_beta: 0,
        unrestricted: false,
        occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
        orbitals: vec![
            Orbital {
                index_1based: 1,
                energy_eh: -0.12,
                occ: 1.0,
                spin: Spin::Alpha,
                sym: "a'".into(),
                coefs: c_diffuse_mo,
            },
            Orbital {
                index_1based: 2,
                energy_eh: -0.35,
                occ: 1.0,
                spin: Spin::Alpha,
                sym: "a'".into(),
                coefs: c_compact_mo,
            },
        ],
        densities: Vec::new(),
    };

    app.fields.wavefunction = Some(Arc::new(wf));
    app.fields.grid_quality = GridQuality::Coarse;

    // Request diffuse MO 0 end-to-end through FieldManager::request_orbital
    assert!(app.fields.request_orbital(0, true, app.mol.origin));
    let t0 = Instant::now();
    while app.fields.active_job.is_some() && t0.elapsed() < Duration::from_secs(10) {
        let _ = app.fields.poll_job(app.mol.origin);
        std::thread::sleep(Duration::from_millis(5));
    }
    app.fields.flush_surface_builds();
    assert_eq!(app.fields.grids.len(), 1);
    assert_eq!(app.fields.surfaces.len(), 1);
    let diff_grid = &app.fields.grids[0];
    let diff_surf = &app.fields.surfaces[0];
    let diff_span_x = (diff_grid.dims[0] - 1) as f64 * diff_grid.axes[0][0];
    let diff_norm: f64 = diff_grid
        .data
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        * diff_grid.voxel_volume();
    assert!(
        diff_span_x >= 24.0,
        "diffuse d-orbital grid span ({diff_span_x:.2} Bohr) must auto-expand beyond fixed 10 Bohr box"
    );
    assert!(
        diff_norm >= 0.94,
        "diffuse d-orbital box should capture >= 94% of |psi|^2 (got {diff_norm:.3})"
    );
    assert_eq!(
        diff_surf.meshes.len(),
        2,
        "both (+) and (-) lobes of diffuse d_xz orbital must be extracted"
    );
    let open_diff = count_open_boundary_edges(&diff_surf.meshes);
    assert_eq!(
        open_diff, 0,
        "diffuse d_xz orbital lobes must be closed full-shape 3D meshes (got {open_diff} open boundary edges at iso={})",
        diff_surf.iso
    );

    // Compact MO 1 in the same wavefunction must keep a tight evaluation box (not bloated by MO 0's diffuse shell)
    assert!(app.fields.request_orbital(1, false, app.mol.origin));
    let t1 = Instant::now();
    while app.fields.active_job.is_some() && t1.elapsed() < Duration::from_secs(10) {
        let _ = app.fields.poll_job(app.mol.origin);
        std::thread::sleep(Duration::from_millis(5));
    }
    app.fields.flush_surface_builds();
    let comp_grid = &app.fields.grids[1];
    let comp_span_x = (comp_grid.dims[0] - 1) as f64 * comp_grid.axes[0][0];
    assert!(
        comp_span_x <= 15.0,
        "compact d-orbital grid span ({comp_span_x:.2} Bohr) should stay tight for crisp resolution"
    );

    // 2. Fixed pre-computed Cube-style orbital grid whose outer p_z tail reaches the box walls:
    //    suggested isovalue must stay safely above the box-wall amplitude so lobes close in full shape.
    let n = 25usize;
    let step = 0.26f64;
    let half = (n as f64 - 1.0) * 0.5 * step; // [-3.12, +3.12] Bohr tight box
    let mut tight_pz = Vec::with_capacity(n * n * n);
    for i in 0..n {
        let x = -half + i as f64 * step;
        for j in 0..n {
            let y = -half + j as f64 * step;
            for k in 0..n {
                let z = -half + k as f64 * step;
                let r2 = x * x + y * y + z * z;
                tight_pz.push((0.32 * z * (-0.18 * r2).exp()) as f32);
            }
        }
    }
    let tight_grid = ScalarGrid::new(
        [-half, -half, -half],
        [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        [n, n, n],
        tight_pz,
        FieldKind::Orbital,
        "Tight Cube MO".into(),
        false,
    );
    let raw_iso85 = crate::chem::grid::iso_for_fraction(&tight_grid.data, 0.85, |a| a * a).unwrap();
    let raw_clipped_meshes = extract_surface_meshes(&tight_grid, raw_iso85, LobeMode::Both, [0.0; 3]);
    assert!(
        count_open_boundary_edges(&raw_clipped_meshes) > 0,
        "raw 85% quantile ({raw_iso85}) on tight box should slice lobes open"
    );
    let tight_sugg = tight_grid.suggest_isovalue();
    assert!(tight_sugg.note.contains("clip"));
    let tight_meshes = extract_surface_meshes(&tight_grid, tight_sugg.iso, LobeMode::Both, [0.0; 3]);
    assert_eq!(tight_meshes.len(), 2, "both (+) and (-) p_z lobes must appear");
    let open_tight = count_open_boundary_edges(&tight_meshes);
    assert_eq!(
        open_tight, 0,
        "tight-box orbital suggested iso ({}) must prevent sliced-open boundary holes (got {open_tight} open edges)",
        tight_sugg.iso
    );

    // 3. Valence p_x orbital surrounded by a large-volume low-amplitude diffuse Rydberg mist:
    //    4*pi*r^2 volume weight of the 0.004 mist must not drag suggested iso down into the mist
    //    (which would swallow the (-) lobe and bloat into a featureless sphere).
    let nm = 45usize;
    let step_m = 0.60f64;
    let half_m = (nm as f64 - 1.0) * 0.5 * step_m; // [-13.2, +13.2] Bohr
    let mut mist_px = Vec::with_capacity(nm * nm * nm);
    for i in 0..nm {
        let x = -half_m + i as f64 * step_m;
        for j in 0..nm {
            let y = -half_m + j as f64 * step_m;
            for k in 0..nm {
                let z = -half_m + k as f64 * step_m;
                let r2 = x * x + y * y + z * z;
                let val = 0.45 * x * (-0.45 * r2).exp() + 0.0045 * (-0.012 * r2).exp();
                mist_px.push(val as f32);
            }
        }
    }
    let mist_grid = ScalarGrid::new(
        [-half_m, -half_m, -half_m],
        [[step_m, 0.0, 0.0], [0.0, step_m, 0.0], [0.0, 0.0, step_m]],
        [nm, nm, nm],
        mist_px,
        FieldKind::Orbital,
        "Valence + Diffuse Mist MO".into(),
        false,
    );
    let mist_sugg = mist_grid.suggest_isovalue();
    assert!(
        mist_sugg.iso >= 0.010,
        "suggested iso ({}) must stay above the 0.0045 diffuse mist floor",
        mist_sugg.iso
    );
    let mist_meshes = extract_surface_meshes(&mist_grid, mist_sugg.iso, LobeMode::Both, [0.0; 3]);
    assert_eq!(mist_meshes.len(), 2, "both (+) and (-) p_x lobes must remain distinct above diffuse mist");
    assert_eq!(count_open_boundary_edges(&mist_meshes), 0);

    // 4. Real-world RASSCF Molden orbital (`tests/molden/22.rasscf.molden`, MO 56 / 56a' on NbSi3
    //    with diffuse ANO-RCC shells): previously sliced open with >200 boundary edges under fixed 5 Bohr
    //    box + 85% quantile; must now render as complete closed 3D lobes (`open_edges == 0`).
    let molden_txt = std::fs::read_to_string("tests/molden/22.rasscf.molden").unwrap();
    let rwf = crate::io::volumetric::molden::parse_molden_str(&molden_txt).unwrap();
    let mi = 55usize; // MO 56 (56a')
    let new_spec = crate::chem::orbital_eval::auto_orbital_grid_spec(&rwf, mi, GridQuality::Coarse);
    let new_g = crate::chem::orbital_eval::eval_orbital_on_grid(
        &rwf,
        mi,
        new_spec,
        "MO 56 56a'".into(),
        None,
    )
    .unwrap();
    let new_sugg = new_g.suggest_isovalue();
    let new_m = extract_surface_meshes(&new_g, new_sugg.iso, LobeMode::Both, [0.0; 3]);
    assert_eq!(new_m.len(), 2, "MO 56 should extract both (+) and (-) lobes");
    assert_eq!(
        count_open_boundary_edges(&new_m),
        0,
        "22.rasscf MO 56 should have zero sliced-open boundary edges at iso={}",
        new_sugg.iso
    );
}

#[test]
fn molden_near_end_homo_hover_and_click_align_with_painted_rows() {
    use crate::render::{Buffers, Canvas};
    use std::path::Path;

    // Load `1a1.rasscf.molden` (75 MOs, last occupied > 0.25 at index 71 near the end of the list)
    // and open the Surfaces window WITHOUT scrolling first.
    let mut app = App::new();
    app.open(Path::new("tests/molden/1a1.rasscf.molden"));
    app.surf_win.want = true;
    app.surf_win.win.size = (840, 620);

    let (w, h) = (840i32, 620i32);
    let lay = app.surface_layout(w, h, 1.0);
    let vis_rows = app.surface_visible_list_rows();
    let total_mos = app.fields.wavefunction.as_ref().unwrap().orbitals.len();
    assert_eq!(total_mos, 75);
    let max_scroll = total_mos.saturating_sub(vis_rows);
    // Initial load itself must already clamp `mo_scroll` to `max_scroll`
    assert_eq!(app.surf_win.mo_scroll, max_scroll);
    let start = app.surf_win.mo_scroll.min(max_scroll);
    let end = (start + vis_rows).min(total_mos);

    let mut px = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();

    // Every visible orbital row (from top visible row 0 down to bottom visible row MO 75)
    // must highlight directly under the cursor without requiring a prior wheel/scrollbar scroll.
    let mx = (lay.fields_r.0 + 48) as f32;
    for row_i in 0..(end - start) {
        let expected_mo = start + row_i;
        // Clear selection so hover highlight color `0xdbeafe` is drawn on the hovered row
        app.surf_win.selected_mo = None;
        let ry = lay.mo_list_top + row_i as i32 * lay.mo_row_h;
        let my = (ry + lay.mo_row_h / 2) as f32;
        app.surf_win.win.mouse = (mx, my);
        app.surface_mouse_move();
        assert_eq!(
            app.surf_win.hover_mo,
            Some(expected_mo),
            "row {row_i} under cursor must hover MO index {expected_mo}, got {:?}",
            app.surf_win.hover_mo
        );

        let mut canvas = Canvas {
            px: &mut px,
            buf: &mut buf,
            w,
            h,
        };
        app.paint_surfaces(&mut canvas, 1.0);
        // Confirm the hover fill `#DBEAFE` appears right at cursor pixel `(mx + 12, my)`
        let sample_x = (mx as i32 + 12) as usize;
        let sample_y = (ry + 3) as usize;
        assert_eq!(
            px[sample_y * (w as usize) + sample_x],
            0xdbeafe,
            "hovered row {row_i} (MO {expected_mo}) must paint hover highlight directly at cursor row"
        );
    }

    // Clicking the bottom-most visible row (MO 75, index 74) must select and request it immediately
    let last_row = (end - start) - 1;
    let last_y = (lay.mo_list_top + last_row as i32 * lay.mo_row_h + lay.mo_row_h / 2) as f32;
    app.surf_win.win.mouse = (mx, last_y);
    assert!(
        app.surface_mouse_down(),
        "clicking bottom visible orbital row must succeed without scrolling first"
    );
    assert_eq!(app.surf_win.selected_mo, Some(total_mos - 1));
    app.fields.cancel_job();

    // Enlarging the Surfaces window vertically shrinks `max_scroll` below `mo_scroll`:
    // hover & wheel must respond immediately without dead-zone lag or row offset.
    let mut stale_scroll = 67usize;
    assert!(crate::ui::VerticalScrollbar::apply_wheel(
        &mut stale_scroll,
        -1,
        total_mos,
        vis_rows,
    ));
    assert_eq!(
        stale_scroll,
        max_scroll - 1,
        "first upward wheel tick from an over-max scroll must move immediately without dead-zone lag"
    );

    app.surf_win.mo_scroll = 67;
    app.surf_win.win.size = (840, 900);
    let tall_lay = app.surface_layout(840, 900, 1.0);
    let tall_vis = app.surface_visible_list_rows();
    let tall_max = total_mos.saturating_sub(tall_vis);
    app.surf_win.win.mouse = (mx, (tall_lay.mo_list_top + tall_lay.mo_row_h / 2) as f32);
    app.surface_mouse_move();
    assert_eq!(app.surf_win.hover_mo, Some(tall_max));
}

#[test]
fn gbw_format_routing_save_policy_and_error_reporting() {
    use crate::io::{export, formats};
    use std::path::Path;

    // 1. Format identification & loader lookup for .gbw, companion orbital extensions, and .molden.input
    for (fname, expected_id) in [
        ("job.gbw", "gbw"),
        ("job.GBW", "gbw"),
        ("job.uno", "uno"),
        ("job.unso", "unso"),
        ("job.UNSO", "unso"),
        ("job.qro", "qro"),
        ("job.loc", "loc"),
        ("job.uco", "uco"),
        ("raman-orca.molden.input", "molden"),
        ("raman-orca.molden.inp", "molden"),
    ] {
        let p = Path::new(fname);
        assert_eq!(formats::format_id(p), expected_id, "format_id({fname})");
        let loader = formats::find_loader(p).unwrap_or_else(|| panic!("missing loader for {fname}"));
        assert!(loader.field_source.is_some(), "loader for {fname} must expose field_source");
    }

    // 2. Save policy: binary checkpoint & orbital files must always route Ctrl+S to Save As
    for fname in ["job.gbw", "job.uno", "job.unso", "job.qro", "job.loc", "job.uco"] {
        assert_eq!(
            export::classify_source_file(Path::new(fname), 3),
            export::SaveTargetPolicy::DirectSaveAs,
            "classify_source_file({fname}) must be DirectSaveAs"
        );
    }

    // 3. Opening an unsupported .gbw (pre-ORCA 6 version or l=5 h-shell) onto an active scene
    // must keep the currently loaded molecule intact and surface an actionable error dialog.
    let tmp_dir = std::env::temp_dir().join(format!("cmdview_gbw_err_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);

    // Build minimal unsupported v1 (0x1494f) and minimal l=5 h-shell (0x3494f) binary .gbw files
    let mut v1_bytes = vec![0u8; 0x80];
    v1_bytes[0x00..0x08].copy_from_slice(&0xFFFF_FFFF_FFFF_FFFF_u64.to_le_bytes());
    v1_bytes[0x08..0x10].copy_from_slice(&0x1494f_u64.to_le_bytes());
    let v1_path = tmp_dir.join("old_v1.gbw");
    std::fs::write(&v1_path, &v1_bytes).unwrap();

    let mut l5_bytes = vec![0u8; 0x80];
    l5_bytes[0x00..0x08].copy_from_slice(&0xFFFF_FFFF_FFFF_FFFF_u64.to_le_bytes());
    l5_bytes[0x08..0x10].copy_from_slice(&0x2494f_u64.to_le_bytes());
    let geom_off = l5_bytes.len() as u64;
    l5_bytes.extend_from_slice(&1_i32.to_le_bytes()); // n_atoms = 1
    let mut atom_rec = [0u8; 56];
    atom_rec[24..32].copy_from_slice(&1.0_f64.to_le_bytes()); // nuclear_charge = 1.0
    atom_rec[40..48].copy_from_slice(&1.008_f64.to_le_bytes()); // mass
    atom_rec[48..52].copy_from_slice(&1_i32.to_le_bytes()); // Z = 1
    l5_bytes.extend_from_slice(&atom_rec);
    let basis_off = l5_bytes.len() as u64;
    l5_bytes.extend_from_slice(&6_i32.to_le_bytes());
    l5_bytes.extend_from_slice(&1_i32.to_le_bytes()); // basis_n_atoms = 1
    l5_bytes.extend_from_slice(&0_i32.to_le_bytes()); // atom_idx = 0
    l5_bytes.extend_from_slice(&1_i32.to_le_bytes()); // n_shells = 1
    let mut sh_rec = vec![0u8; 608];
    sh_rec[0..4].copy_from_slice(&7_i32.to_le_bytes()); // l = 7 (k shell, beyond supported s..i)
    sh_rec[8..12].copy_from_slice(&1_i32.to_le_bytes()); // n_prim = 1
    sh_rec[16..24].copy_from_slice(&1.0_f64.to_le_bytes()); // exp = 1.0
    sh_rec[16 + 37 * 8..24 + 37 * 8].copy_from_slice(&1.0_f64.to_le_bytes()); // coef = 1.0
    l5_bytes.extend_from_slice(&sh_rec);
    let mo_off = l5_bytes.len() as u64;
    l5_bytes.extend_from_slice(&1_i32.to_le_bytes());
    l5_bytes.extend_from_slice(&15_i32.to_le_bytes());
    l5_bytes.extend_from_slice(&0_i32.to_le_bytes());
    l5_bytes[0x20..0x28].copy_from_slice(&geom_off.to_le_bytes());
    l5_bytes[0x28..0x30].copy_from_slice(&basis_off.to_le_bytes());
    l5_bytes[0x30..0x38].copy_from_slice(&mo_off.to_le_bytes());
    let l5_path = tmp_dir.join("high_l7.gbw");
    std::fs::write(&l5_path, &l5_bytes).unwrap();

    let mut app = App::new();
    app.open(Path::new("tests/xyz/C2H4.xyz"));
    assert_eq!(app.mol.atoms.len(), 6);

    app.open(&v1_path);
    assert_eq!(app.mol.atoms.len(), 6, "failed .gbw open must preserve active molecule");
    assert!(
        app.message.contains("format version") && app.message.contains("0x1494F"),
        "expected version reason in status message, got: {}",
        app.message
    );
    assert_eq!(
        app.dialogs.error_prompt.as_ref().map(|p| p.title.as_str()),
        Some("Cannot Open File"),
        "open error modal must use file-open title rather than DCD trajectory title"
    );

    app.dialogs.error_prompt = None;
    app.open(&l5_path);
    assert_eq!(app.mol.atoms.len(), 6, "failed l=7 .gbw open must preserve active molecule");
    assert!(
        app.message.contains("l=7") && app.message.contains("k shell"),
        "expected l=7 reason in status message, got: {}",
        app.message
    );
    assert_eq!(
        app.dialogs.error_prompt.as_ref().map(|p| p.title.as_str()),
        Some("Cannot Open File"),
        "l=7 error modal must use Cannot Open File title"
    );

    // 4. Open-file dialog filter patterns must include every new wavefunction pattern (*.gbw, *.uno..*.uco, *.molden.input, *.molden.inp)
    for pat in [
        "*.gbw",
        "*.uno",
        "*.unso",
        "*.qro",
        "*.loc",
        "*.uco",
        "*.molden.input",
        "*.molden.inp",
    ] {
        assert!(
            export::save_dialog::OPEN_WAVEFUNC_FILTER_PATTERNS.contains(pat),
            "OPEN_WAVEFUNC_FILTER_PATTERNS missing {pat}"
        );
        assert!(
            export::save_dialog::OPEN_ALL_SUPPORTED_FILTER_PATTERNS.contains(pat),
            "OPEN_ALL_SUPPORTED_FILTER_PATTERNS missing {pat}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn gbw_end_to_end_orbitals_density_spin_density_esp_and_attach() {
    use crate::chem::{
        basis::{ShellConvention, Spin, double_factorial},
        esp::EspEvaluator,
        orbital_eval::{
            GridQuality, auto_grid_spec, eval_density_from_orbitals_on_grid, eval_orbital_on_grid,
        },
    };
    use crate::io::{export::SaveTargetPolicy, volumetric::fchk::parse_fchk_str};
    use std::path::Path;

    // 1. Real ORCA 7 RHF .gbw vs ground-truth .molden.input parity (orbitals, density, ESP)
    let mut app = App::new();
    app.open(Path::new("tests/Orca_gbw/raman-orca_rhf.gbw"));
    assert_eq!(app.mol.atoms.len(), 3);
    assert!(!app.surf_win.want, "opening .gbw must not auto-pop Surfaces window");
    assert_eq!(app.surf_win.selected_mo, Some(4), "Alpha HOMO must be selected");
    assert_eq!(app.mol.save_policy, SaveTargetPolicy::DirectSaveAs);
    assert!(app.ensure_analyse_availability().3, "Analyse -> Surfaces must be enabled");

    let wf_gbw_rhf = app.fields.wavefunction.clone().expect("RHF .gbw wavefunction");
    assert_eq!(wf_gbw_rhf.nbf, 43);
    assert_eq!(wf_gbw_rhf.orbitals.len(), 43);
    assert!(!wf_gbw_rhf.unrestricted);

    let mut app_molden = App::new();
    app_molden.open(Path::new("tests/Orca_gbw/raman-orca_rhf.molden.input"));
    let wf_mol_rhf = app_molden
        .fields
        .wavefunction
        .clone()
        .expect("RHF .molden.input wavefunction");

    let spec = auto_grid_spec(&wf_gbw_rhf.coords_bohr, GridQuality::Medium);
    for mo_idx in [1usize, 3, 4, 5] {
        let g_gbw = eval_orbital_on_grid(&wf_gbw_rhf, mo_idx, spec, "gbw_mo".into(), None).unwrap();
        let g_mol = eval_orbital_on_grid(&wf_mol_rhf, mo_idx, spec, "mol_mo".into(), None).unwrap();
        let norm: f64 = g_gbw
            .data
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            * g_gbw.voxel_volume();
        assert!(
            (norm - 1.0).abs() < 0.015,
            "RHF .gbw MO {mo_idx} norm integral = {norm}"
        );
        let max_diff = g_gbw
            .data
            .iter()
            .zip(&g_mol.data)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "RHF .gbw vs .molden.input MO {mo_idx} max grid diff = {max_diff}"
        );
    }

    let rho_gbw =
        eval_density_from_orbitals_on_grid(&wf_gbw_rhf, false, spec, "rho".into(), None).unwrap();
    let rho_mol =
        eval_density_from_orbitals_on_grid(&wf_mol_rhf, false, spec, "rho".into(), None).unwrap();
    assert!((rho_gbw.integrate() - 10.0).abs() < 0.15);
    let rho_diff = rho_gbw
        .data
        .iter()
        .zip(&rho_mol.data)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(rho_diff < 1e-5, "RHF density max diff = {rho_diff}");

    let dm_gbw = wf_gbw_rhf.total_density_lower_tri().unwrap();
    let dm_mol = wf_mol_rhf.total_density_lower_tri().unwrap();
    let esp_gbw = EspEvaluator::new(&wf_gbw_rhf, &dm_gbw);
    let esp_mol = EspEvaluator::new(&wf_mol_rhf, &dm_mol);
    let o_pos = wf_gbw_rhf.coords_bohr[0];
    for delta in [[1.8, 0.4, -0.7], [-1.5, -1.2, 0.9], [0.3, 2.1, 1.4]] {
        let pt = [o_pos[0] + delta[0], o_pos[1] + delta[1], o_pos[2] + delta[2]];
        let v_g = esp_gbw.eval_point(pt);
        let v_m = esp_mol.eval_point(pt);
        assert!(
            (v_g - v_m).abs() < 1e-6,
            "ESP mismatch at {pt:?}: gbw={v_g}, molden={v_m}"
        );
    }

    // 2. Real ORCA 7 UHF: open .out structure first, then attach .gbw without resetting source_path
    let mut app_uhf = App::new();
    let uhf_out = Path::new("tests/Orca_gbw/raman-orca_uhf.out");
    app_uhf.open(uhf_out);
    assert_eq!(app_uhf.mol.atoms.len(), 3);
    assert!(app_uhf.fields.wavefunction.is_none());

    app_uhf.open(Path::new("tests/Orca_gbw/raman-orca_uhf.gbw"));
    assert_eq!(
        app_uhf.mol.source_path.as_deref(),
        Some(uhf_out),
        "attaching .gbw onto matching .out must preserve source_path"
    );
    let wf_uhf = app_uhf.fields.wavefunction.clone().expect("attached UHF .gbw");
    assert!(wf_uhf.unrestricted);
    assert_eq!(wf_uhf.orbitals.len(), 86);
    let dens_opts = app_uhf.fields.density_options();
    assert!(
        dens_opts.iter().any(|(_, l)| l.contains("Total Electron Density"))
            && dens_opts.iter().any(|(_, l)| l.contains("Spin Density")),
        "UHF .gbw must expose both Total and Spin Density options: {dens_opts:?}"
    );

    let mut app_uhf_mol = App::new();
    app_uhf_mol.open(Path::new("tests/Orca_gbw/raman-orca_uhf.molden.input"));
    let wf_uhf_mol = app_uhf_mol.fields.wavefunction.clone().unwrap();
    for mo_idx in [4usize, 43 + 4] {
        let g_a = eval_orbital_on_grid(&wf_uhf, mo_idx, spec, "uhf_mo".into(), None).unwrap();
        let g_b = eval_orbital_on_grid(&wf_uhf_mol, mo_idx, spec, "uhf_mol".into(), None).unwrap();
        let diff = g_a
            .data
            .iter()
            .zip(&g_b.data)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(diff < 1e-5, "UHF MO {mo_idx} (alpha/beta) diff = {diff}");
    }

    // 3. ORCA 6 (0x2494f) + open-shell .uno Spin Density integral + ECP effective nuclear charge ESP
    let tmp_dir = std::env::temp_dir().join(format!("cmdview_gbw_e2e_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);

    let fch_txt = std::fs::read_to_string("tests/cube_fchk/4.fch").unwrap();
    let wf_fch = parse_fchk_str(&fch_txt).unwrap();

    #[derive(Clone, Copy)]
    struct V2Spin<'a> {
        mos: &'a [Vec<f64>],
        occ: &'a [f64],
        ene: &'a [f64],
    }

    // Helper encoding a `Wavefunction` into ORCA 6 (`0x2494f`) unprefixed binary `.gbw` bytes.
    let encode_wf_v2 = |wf: &crate::chem::Wavefunction,
                        z_override: Option<&[i32]>,
                        spins: &[V2Spin<'_>]|
     -> Vec<u8> {
        let mut buf = vec![0u8; 0x80];
        buf[0x00..0x08].copy_from_slice(&0xFFFF_FFFF_FFFF_FFFF_u64.to_le_bytes());
        buf[0x08..0x10].copy_from_slice(&0x2494f_u64.to_le_bytes());
        let geom_off = buf.len() as u64;
        buf.extend_from_slice(&(wf.atoms.len() as i32).to_le_bytes());
        for (i, (&xyz, &q)) in wf.coords_bohr.iter().zip(&wf.nuclear_charges).enumerate() {
            for c in xyz {
                buf.extend_from_slice(&c.to_le_bytes());
            }
            buf.extend_from_slice(&q.to_le_bytes());
            buf.extend_from_slice(&0.0_f64.to_le_bytes());
            buf.extend_from_slice(&12.0_f64.to_le_bytes());
            let z = z_override.map_or(q.round() as i32, |zs| zs[i]);
            buf.extend_from_slice(&z.to_le_bytes());
            buf.extend_from_slice(&0_i32.to_le_bytes());
        }
        let basis_off = buf.len() as u64;
        buf.extend_from_slice(&6_i32.to_le_bytes());
        buf.extend_from_slice(&(wf.atoms.len() as i32).to_le_bytes());
        let mut first_ao = 0_i32;
        for (atom_idx, &center) in wf.coords_bohr.iter().enumerate() {
            let atom_shells: Vec<_> = wf
                .shells
                .iter()
                .filter(|s| {
                    (s.center[0] - center[0]).abs() < 1e-8
                        && (s.center[1] - center[1]).abs() < 1e-8
                        && (s.center[2] - center[2]).abs() < 1e-8
                })
                .collect();
            buf.extend_from_slice(&(atom_idx as i32).to_le_bytes());
            buf.extend_from_slice(&(atom_shells.len() as i32).to_le_bytes());
            for sh in atom_shells {
                let np = sh.exps.len();
                buf.extend_from_slice(&(sh.l as i32).to_le_bytes());
                buf.extend_from_slice(&first_ao.to_le_bytes());
                buf.extend_from_slice(&(np as i32).to_le_bytes());
                buf.extend_from_slice(&0_i32.to_le_bytes());
                first_ao += (2 * sh.l as i32) + 1;
                for p in 0..37 {
                    buf.extend_from_slice(&sh.exps.get(p).copied().unwrap_or(0.0).to_le_bytes());
                }
                let df_sqrt = double_factorial(2 * sh.l as i32 - 1).sqrt();
                for p in 0..37 {
                    let c = sh.norm_coefs.get(p).map_or(0.0, |&nc| nc * df_sqrt);
                    buf.extend_from_slice(&c.to_le_bytes());
                }
            }
        }
        let mo_off = buf.len() as u64;
        let n_mo = spins[0].mos.len();
        buf.extend_from_slice(&(spins.len() as i32).to_le_bytes());
        buf.extend_from_slice(&(n_mo as i32).to_le_bytes());
        buf.extend_from_slice(&0_i32.to_le_bytes());
        for &V2Spin { mos, occ, ene } in spins {
            let mut flat = vec![0.0_f64; wf.nbf * n_mo];
            for (mo_i, coefs) in mos.iter().enumerate() {
                let mut ao = 0usize;
                for sh in &wf.shells {
                    let dim = 2 * sh.l as usize + 1;
                    if sh.l == 1 {
                        flat[ao * n_mo + mo_i] = coefs[ao + 2];
                        flat[(ao + 1) * n_mo + mo_i] = coefs[ao];
                        flat[(ao + 2) * n_mo + mo_i] = coefs[ao + 1];
                    } else {
                        for k in 0..dim {
                            let mut v = coefs[ao + k];
                            if sh.convention == ShellConvention::Fchk && sh.l == 3 && k >= 5 {
                                v = -v;
                            }
                            flat[(ao + k) * n_mo + mo_i] = v;
                        }
                    }
                    ao += dim;
                }
            }
            for v in &flat {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for v in occ {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for v in ene {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf.resize(buf.len() + 2 * n_mo * 4, 0);
        }
        buf[0x20..0x28].copy_from_slice(&geom_off.to_le_bytes());
        buf[0x28..0x30].copy_from_slice(&basis_off.to_le_bytes());
        buf[0x30..0x38].copy_from_slice(&mo_off.to_le_bytes());
        buf
    };

    let fch_mos: Vec<Vec<f64>> = wf_fch.orbitals.iter().map(|o| o.coefs.clone()).collect();
    let fch_occ: Vec<f64> = wf_fch.orbitals.iter().map(|o| o.occ).collect();
    let fch_ene: Vec<f64> = wf_fch.orbitals.iter().map(|o| o.energy_eh).collect();

    // 3a. ORCA 6 RHF parity against 4.fch
    let v2_path = tmp_dir.join("water_v2.gbw");
    std::fs::write(
        &v2_path,
        encode_wf_v2(
            &wf_fch,
            None,
            &[V2Spin {
                mos: &fch_mos,
                occ: &fch_occ,
                ene: &fch_ene,
            }],
        ),
    )
    .unwrap();
    let mut app_v2 = App::new();
    app_v2.open(&v2_path);
    let wf_v2 = app_v2.fields.wavefunction.clone().unwrap();
    let spec_fch = auto_grid_spec(&wf_fch.coords_bohr, GridQuality::Medium);
    let homo_fch = eval_orbital_on_grid(&wf_fch, 4, spec_fch, "fch".into(), None).unwrap();
    let homo_v2 = eval_orbital_on_grid(&wf_v2, 4, spec_fch, "v2".into(), None).unwrap();
    let max_v2_diff = homo_fch
        .data
        .iter()
        .zip(&homo_v2.data)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_v2_diff < 1e-5, "ORCA 6 .gbw vs 4.fch HOMO diff = {max_v2_diff}");

    // 3b. Companion .uno open-shell (5 Alpha, 4 Beta) attached onto matching .xyz -> Spin Density integral ≈ 1.0
    let xyz_path = tmp_dir.join("water.xyz");
    let mut xyz_txt = format!("{}\nwater\n", wf_fch.atoms.len());
    for a in &wf_fch.atoms {
        xyz_txt.push_str(&format!("{} {:.8} {:.8} {:.8}\n", a.s, a.p[0], a.p[1], a.p[2]));
    }
    std::fs::write(&xyz_path, xyz_txt).unwrap();

    let mut a_occ = vec![0.0; wf_fch.orbitals.len()];
    for o in a_occ.iter_mut().take(5) {
        *o = 1.0;
    }
    let mut b_occ = vec![0.0; wf_fch.orbitals.len()];
    for o in b_occ.iter_mut().take(4) {
        *o = 1.0;
    }
    let uno_path = tmp_dir.join("water_cation.uno");
    std::fs::write(
        &uno_path,
        encode_wf_v2(
            &wf_fch,
            None,
            &[
                V2Spin {
                    mos: &fch_mos,
                    occ: &a_occ,
                    ene: &fch_ene,
                },
                V2Spin {
                    mos: &fch_mos,
                    occ: &b_occ,
                    ene: &fch_ene,
                },
            ],
        ),
    )
    .unwrap();

    let mut app_uno = App::new();
    app_uno.open(&xyz_path);
    app_uno.open(&uno_path);
    assert_eq!(app_uno.mol.source_path.as_deref(), Some(xyz_path.as_path()));
    let wf_uno = app_uno.fields.wavefunction.clone().unwrap();
    assert!(wf_uno.unrestricted && wf_uno.has_spin_density());
    let spin_grid =
        eval_density_from_orbitals_on_grid(&wf_uno, true, spec_fch, "spin".into(), None).unwrap();
    let spin_int = spin_grid.integrate();
    assert!(
        (spin_int - 1.0).abs() < 0.02,
        "open-shell .uno Spin Density integral = {spin_int}, expected ~1.0"
    );

    // 3c. ECP effective nuclear charge ESP check (Pd: Z = 46, nuclear_charge = 18.0, 2 valence e- -> Q_net = +16)
    let ecp_shell = crate::chem::basis::Shell::new(
        [0.0, 0.0, 0.0],
        0,
        false,
        ShellConvention::MoldenStandard,
        vec![4.0],
        &[1.0],
        true,
        true,
    );
    let ecp_wf_src = crate::chem::Wavefunction {
        atoms: vec![crate::chem::Atom {
            s: "Pd".into(),
            p: [0.0, 0.0, 0.0],
        }],
        coords_bohr: vec![[0.0, 0.0, 0.0]],
        nuclear_charges: vec![18.0],
        shells: vec![ecp_shell],
        nbf: 1,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
        orbitals: vec![crate::chem::basis::Orbital {
            index_1based: 1,
            energy_eh: -0.5,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: "1a".into(),
            coefs: vec![1.0],
        }],
        densities: Vec::new(),
    };
    let ecp_path = tmp_dir.join("pd_ecp.gbw");
    let one_mo_vec = [vec![1.0]];
    std::fs::write(
        &ecp_path,
        encode_wf_v2(
            &ecp_wf_src,
            Some(&[46]),
            &[V2Spin {
                mos: &one_mo_vec,
                occ: &[2.0],
                ene: &[-0.5],
            }],
        ),
    )
    .unwrap();
    let wf_ecp = crate::io::volumetric::gbw::parse_gbw_file(&ecp_path).unwrap();
    assert_eq!(wf_ecp.atoms[0].s, "Pd");
    assert_eq!(wf_ecp.nuclear_charges, vec![18.0]);
    let dm_ecp = wf_ecp.total_density_lower_tri().unwrap();
    let esp_ecp = EspEvaluator::new(&wf_ecp, &dm_ecp);
    let v_far = esp_ecp.eval_point([0.0, 0.0, 20.0]);
    assert!(
        (v_far - (16.0 / 20.0)).abs() < 1e-5,
        "ECP ESP must use effective nuclear_charge=18 (Q_net=16 -> V=0.8), got {v_far}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn orca7_v6z_gbw_and_molden_with_g_h_i_shells_match_orthonormality_and_grids() {
    use crate::chem::{
        basis::{Spin, max_orthonormality_error},
        esp::EspEvaluator,
        orbital_eval::{
            GridQuality, auto_grid_spec, eval_density_from_orbitals_on_grid, eval_orbital_on_grid,
        },
    };
    use std::path::Path;

    // 1. Real aug-cc-pV6Z RHF (322 AOs, incl. g, h, and i shells): .gbw vs .molden.input
    let mut app_gbw = App::new();
    app_gbw.open(Path::new("tests/Orca_gbw/raman-orca_rhf-v6z.gbw"));
    let wf_gbw = app_gbw
        .fields
        .wavefunction
        .clone()
        .expect("load raman-orca_rhf-v6z.gbw");
    assert_eq!(wf_gbw.atoms.len(), 3);
    assert_eq!(wf_gbw.nbf, 322);
    assert_eq!(wf_gbw.orbitals.len(), 322);
    assert!(wf_gbw.shells.iter().any(|s| s.l == 4));
    assert!(wf_gbw.shells.iter().any(|s| s.l == 5));
    assert!(wf_gbw.shells.iter().any(|s| s.l == 6));

    // Check C^T S C ≈ I across the full 322-MO spectrum (including high-l virtual orbitals!)
    let err_gbw = max_orthonormality_error(&wf_gbw.shells, &wf_gbw.orbitals, Spin::Alpha, 322);
    assert!(
        err_gbw < 1e-8,
        "aug-cc-pV6Z RHF .gbw full 322-MO C^T S C error = {err_gbw}"
    );

    let mut app_mol = App::new();
    app_mol.open(Path::new("tests/Orca_gbw/raman-orca_rhf-v6z.molden.input"));
    let wf_mol = app_mol
        .fields
        .wavefunction
        .clone()
        .expect("load raman-orca_rhf-v6z.molden.input");
    assert_eq!(wf_mol.nbf, 322);
    assert_eq!(wf_mol.orbitals.len(), 322);
    let err_mol = max_orthonormality_error(&wf_mol.shells, &wf_mol.orbitals, Spin::Alpha, 80);
    assert!(
        err_mol < 1e-5,
        "aug-cc-pV6Z RHF .molden.input C^T S C error = {err_mol}"
    );

    // Find a virtual MO with strong h/i shell weight and verify voxel-for-voxel .gbw vs .molden.input parity
    let mut hi_ao_indices = Vec::new();
    let mut off = 0usize;
    for sh in &wf_gbw.shells {
        let n = sh.nbf();
        if sh.l >= 5 {
            hi_ao_indices.extend(off..off + n);
        }
        off += n;
    }
    assert!(!hi_ao_indices.is_empty());
    let hi_mo_idx = wf_gbw
        .orbitals
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            let wa: f64 = hi_ao_indices.iter().map(|&i| a.coefs[i].abs()).sum();
            let wb: f64 = hi_ao_indices.iter().map(|&i| b.coefs[i].abs()).sum();
            wa.partial_cmp(&wb).unwrap()
        })
        .map(|(idx, _)| idx)
        .unwrap();

    let spec = auto_grid_spec(&wf_gbw.coords_bohr, GridQuality::Coarse);
    for mo_idx in [4usize, hi_mo_idx] {
        let g_a = eval_orbital_on_grid(&wf_gbw, mo_idx, spec, "gbw".into(), None).unwrap();
        let g_b = eval_orbital_on_grid(&wf_mol, mo_idx, spec, "mol".into(), None).unwrap();
        let diff = g_a
            .data
            .iter()
            .zip(&g_b.data)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff < 1e-4,
            "v6z MO {mo_idx} .gbw vs .molden.input max diff = {diff}"
        );
    }

    let rho_g = eval_density_from_orbitals_on_grid(&wf_gbw, false, spec, "rho".into(), None).unwrap();
    let rho_m = eval_density_from_orbitals_on_grid(&wf_mol, false, spec, "rho".into(), None).unwrap();
    let rho_diff = rho_g
        .data
        .iter()
        .zip(&rho_m.data)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    assert!(rho_diff < 1e-4, "v6z density max diff = {rho_diff}");

    let dm_g = wf_gbw.total_density_lower_tri().unwrap();
    let dm_m = wf_mol.total_density_lower_tri().unwrap();
    let esp_g = EspEvaluator::new(&wf_gbw, &dm_g);
    let esp_m = EspEvaluator::new(&wf_mol, &dm_m);
    let o_pt = wf_gbw.coords_bohr[0];
    let probe = [o_pt[0] + 1.6, o_pt[1] - 0.8, o_pt[2] + 1.1];
    let v_probe_g = esp_g.eval_point(probe);
    let v_probe_m = esp_m.eval_point(probe);
    assert!(
        (v_probe_g - v_probe_m).abs() < 1e-5,
        "v6z ESP .gbw ({v_probe_g}) vs .molden.input ({v_probe_m}) mismatch"
    );

    // 2. Real aug-cc-pV6Z UHF (644 MOs: 322 Alpha + 322 Beta) attached onto .out vs .molden.input
    let mut app_uhf = App::new();
    app_uhf.open(Path::new("tests/Orca_gbw/raman-orca_uhf-v6z.out"));
    assert_eq!(app_uhf.mol.atoms.len(), 3);
    app_uhf.open(Path::new("tests/Orca_gbw/raman-orca_uhf-v6z.gbw"));
    let wf_uhf = app_uhf
        .fields
        .wavefunction
        .clone()
        .expect("attach raman-orca_uhf-v6z.gbw");
    assert!(wf_uhf.unrestricted);
    assert_eq!(wf_uhf.nbf, 322);
    assert_eq!(wf_uhf.orbitals.len(), 644);
    let err_uhf_b = max_orthonormality_error(&wf_uhf.shells, &wf_uhf.orbitals, Spin::Beta, 322);
    assert!(err_uhf_b < 1e-8, "aug-cc-pV6Z UHF full 322 Beta C^T S C error = {err_uhf_b}");

    let mut app_uhf_mol = App::new();
    app_uhf_mol.open(Path::new("tests/Orca_gbw/raman-orca_uhf-v6z.molden.input"));
    let wf_uhf_mol = app_uhf_mol
        .fields
        .wavefunction
        .clone()
        .expect("load raman-orca_uhf-v6z.molden.input");
    assert_eq!(wf_uhf_mol.orbitals.len(), 644);
    // Check both Alpha and Beta high-l virtual MOs match voxel-for-voxel between UHF .gbw and .molden.input
    for mo_idx in [322 + 4, 322 + hi_mo_idx] {
        let g_u_gbw = eval_orbital_on_grid(&wf_uhf, mo_idx, spec, "u_gbw".into(), None).unwrap();
        let g_u_mol =
            eval_orbital_on_grid(&wf_uhf_mol, mo_idx, spec, "u_mol".into(), None).unwrap();
        let u_diff = g_u_gbw
            .data
            .iter()
            .zip(&g_u_mol.data)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            u_diff < 1e-4,
            "v6z UHF Beta MO {mo_idx} .gbw vs .molden.input max diff = {u_diff}"
        );
    }
}

#[test]
fn gbw_open_uses_single_decoded_snapshot_for_attach_and_scene_replace() {
    use std::path::Path;

    let tmp_dir = std::env::temp_dir().join(format!("cmdview_gbw_snap_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // 1. Scene replacement failure atomicity: a .gbw with valid geometry & basis headers but a
    // corrupt NaN MO payload must NOT wipe the active scene or leave a geometry-only scene without
    // a wavefunction error modal.
    let mut corrupt_mo_bytes = std::fs::read("tests/Orca_gbw/raman-orca_rhf.gbw").unwrap();
    let mo_off = u64::from_le_bytes(corrupt_mo_bytes[0x30..0x38].try_into().unwrap()) as usize;
    // ORCA 7 prefixed MO matrix payload starts after 12-byte MO header + 24-byte prefixed header.
    let first_mo_f64_off = mo_off + 12 + 24;
    corrupt_mo_bytes[first_mo_f64_off..first_mo_f64_off + 8]
        .copy_from_slice(&f64::NAN.to_le_bytes());
    let corrupt_mo_path = tmp_dir.join("corrupt_mo_payload.gbw");
    std::fs::write(&corrupt_mo_path, &corrupt_mo_bytes).unwrap();

    let mut app = App::new();
    app.open(Path::new("tests/xyz/C2H4.xyz"));
    assert_eq!(app.mol.atoms.len(), 6);

    app.open(&corrupt_mo_path);
    assert_eq!(
        app.mol.atoms.len(),
        6,
        "corrupt MO payload in .gbw must not commit a geometry-only replacement scene"
    );
    assert_eq!(
        app.dialogs.error_prompt.as_ref().map(|p| p.title.as_str()),
        Some("Cannot Open File"),
        "corrupt MO payload in .gbw must report Cannot Open File diagnostic"
    );

    // 2. Deterministic TOCTOU single-snapshot proof (cross-platform): overwrite the .gbw file on
    // disk immediately after the first read completes, verifying that both attach and scene
    // replacement read the checkpoint exactly once and bind geometry + wavefunction to that snapshot.
    let h2o_gbw = std::fs::read("tests/Orca_gbw/raman-orca_rhf.gbw").unwrap();
    // Build a valid 1-atom He ORCA 6 .gbw payload that an external writer swaps onto disk after read #1.
    let mut one_atom_gbw = vec![0u8; 0x80];
    one_atom_gbw[0x00..0x08].copy_from_slice(&0xFFFF_FFFF_FFFF_FFFF_u64.to_le_bytes());
    one_atom_gbw[0x08..0x10].copy_from_slice(&0x2494f_u64.to_le_bytes());
    let g_off = one_atom_gbw.len() as u64;
    one_atom_gbw.extend_from_slice(&1_i32.to_le_bytes());
    let mut arec = [0u8; 56];
    arec[24..32].copy_from_slice(&2.0_f64.to_le_bytes());
    arec[40..48].copy_from_slice(&4.0_f64.to_le_bytes());
    arec[48..52].copy_from_slice(&2_i32.to_le_bytes());
    one_atom_gbw.extend_from_slice(&arec);
    let b_off = one_atom_gbw.len() as u64;
    one_atom_gbw.extend_from_slice(&6_i32.to_le_bytes());
    one_atom_gbw.extend_from_slice(&1_i32.to_le_bytes());
    one_atom_gbw.extend_from_slice(&0_i32.to_le_bytes());
    one_atom_gbw.extend_from_slice(&1_i32.to_le_bytes());
    let mut srec = vec![0u8; 608];
    srec[8..12].copy_from_slice(&1_i32.to_le_bytes()); // n_prim = 1, l = 0, first_ao = 0
    srec[16..24].copy_from_slice(&1.5_f64.to_le_bytes());
    srec[16 + 37 * 8..24 + 37 * 8].copy_from_slice(&1.0_f64.to_le_bytes());
    one_atom_gbw.extend_from_slice(&srec);
    let m_off = one_atom_gbw.len() as u64;
    one_atom_gbw.extend_from_slice(&1_i32.to_le_bytes()); // n_spin = 1
    one_atom_gbw.extend_from_slice(&1_i32.to_le_bytes()); // n_mo = 1
    one_atom_gbw.extend_from_slice(&0_i32.to_le_bytes());
    one_atom_gbw.extend_from_slice(&1.0_f64.to_le_bytes()); // coef
    one_atom_gbw.extend_from_slice(&2.0_f64.to_le_bytes()); // occ
    one_atom_gbw.extend_from_slice(&(-0.9_f64).to_le_bytes()); // ene
    one_atom_gbw.extend_from_slice(&0_u64.to_le_bytes()); // sym
    one_atom_gbw[0x20..0x28].copy_from_slice(&g_off.to_le_bytes());
    one_atom_gbw[0x28..0x30].copy_from_slice(&b_off.to_le_bytes());
    one_atom_gbw[0x30..0x38].copy_from_slice(&m_off.to_le_bytes());

    // 2a. Attach path: file is replaced with 1-atom He immediately after read #1.
    let attach_gbw_path = tmp_dir.join("live_attach.gbw");
    std::fs::write(&attach_gbw_path, &h2o_gbw).unwrap();
    let mut app_attach = App::new();
    app_attach.open(Path::new("tests/Orca_gbw/raman-orca_uhf.out"));
    assert_eq!(app_attach.mol.atoms.len(), 3);

    let attach_reads = std::rc::Rc::new(std::cell::Cell::new(0usize));
    let attach_reads_hook = attach_reads.clone();
    let attach_target = attach_gbw_path.clone();
    let replacement_he = one_atom_gbw.clone();
    crate::io::volumetric::gbw::with_test_gbw_read_hook(
        move |p| {
            if p == attach_target.as_path() {
                attach_reads_hook.set(attach_reads_hook.get() + 1);
                std::fs::write(&attach_target, &replacement_he).unwrap();
            }
        },
        || {
            app_attach.open(&attach_gbw_path);
        },
    );
    assert_eq!(
        attach_reads.get(),
        1,
        "App::open attach must read .gbw from a single snapshot"
    );
    let wf = app_attach
        .fields
        .wavefunction
        .as_ref()
        .expect("attached wavefunction from single snapshot");
    assert_eq!(
        wf.atoms.len(),
        app_attach.mol.atoms.len(),
        "attached wavefunction must match the 3-atom geometry validated by attach"
    );
    assert_eq!(wf.nbf, 43);

    // 2b. Scene-replacement path: file is replaced with corrupt MO bytes immediately after read #1.
    let replace_gbw_path = tmp_dir.join("live_replace.gbw");
    std::fs::write(&replace_gbw_path, &h2o_gbw).unwrap();
    let mut app_replace = App::new();
    app_replace.open(Path::new("tests/xyz/C2H4.xyz"));
    assert_eq!(app_replace.mol.atoms.len(), 6);

    let replace_reads = std::rc::Rc::new(std::cell::Cell::new(0usize));
    let replace_reads_hook = replace_reads.clone();
    let replace_target = replace_gbw_path.clone();
    crate::io::volumetric::gbw::with_test_gbw_read_hook(
        move |p| {
            if p == replace_target.as_path() {
                replace_reads_hook.set(replace_reads_hook.get() + 1);
                std::fs::write(&replace_target, &corrupt_mo_bytes).unwrap();
            }
        },
        || {
            app_replace.open(&replace_gbw_path);
        },
    );
    assert_eq!(
        replace_reads.get(),
        1,
        "App::open scene replacement must read .gbw from a single snapshot"
    );
    assert_eq!(app_replace.mol.atoms.len(), 3);
    assert_eq!(
        app_replace.fields.wavefunction.as_ref().map(|w| w.nbf),
        Some(43),
        "scene replacement must install the wavefunction decoded in the first snapshot"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn legacy_orca_4_5_60_gbw_app_open_density_esp_and_attach() {
    use crate::chem::{
        esp::EspEvaluator,
        orbital_eval::{GridQuality, auto_grid_spec, eval_density_from_orbitals_on_grid, eval_orbital_on_grid},
    };
    use crate::io::{export::SaveTargetPolicy, volumetric::gbw::with_test_gbw_read_hook};
    use std::path::Path;

    // 1. Open ORCA 6.0.1 NH3 legacy .gbw via App::open in a single bounded read and evaluate HOMO + density
    let nh3_path = Path::new("tests/Orca_gbw/Orca-6.gbw");
    let read_count = std::rc::Rc::new(std::cell::Cell::new(0usize));
    let read_count_hook = std::rc::Rc::clone(&read_count);
    let mut app_nh3 = App::new();
    with_test_gbw_read_hook(
        move |_| {
            read_count_hook.set(read_count_hook.get() + 1);
        },
        || {
            app_nh3.open(nh3_path);
        },
    );
    assert_eq!(
        read_count.get(),
        1,
        "legacy .gbw open must decode from a single read"
    );
    assert_eq!(app_nh3.mol.atoms.len(), 4);
    assert_eq!(app_nh3.surf_win.selected_mo, Some(4), "NH3 HOMO (#5, 0-based 4) must be selected");
    assert_eq!(app_nh3.mol.save_policy, SaveTargetPolicy::DirectSaveAs);
    let wf_nh3 = app_nh3.fields.wavefunction.clone().expect("Orca-6.gbw wavefunction");
    let spec_nh3 = auto_grid_spec(&wf_nh3.coords_bohr, GridQuality::Medium);
    let homo_nh3 = eval_orbital_on_grid(&wf_nh3, 4, spec_nh3, "homo".into(), None).unwrap();
    let homo_norm = homo_nh3
        .data
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        * homo_nh3.voxel_volume();
    assert!((homo_norm - 1.0).abs() < 0.02, "Orca-6.gbw HOMO norm = {homo_norm}");
    let rho_nh3 = eval_density_from_orbitals_on_grid(&wf_nh3, false, spec_nh3, "rho".into(), None).unwrap();
    assert!((rho_nh3.integrate() - 10.0).abs() < 0.2, "Orca-6.gbw density integral = {}", rho_nh3.integrate());

    // 2. Open legacy ORCA 4.2.1 (528-byte shells), 5.0.4, and 6.0.0 RHF + UHF .gbw via App::open
    for ver in ["421", "504", "600"] {
        let rhf_path = format!("tests/Orca_gbw/orca-{ver}-rhf.gbw");
        let mut app_r = App::new();
        app_r.open(Path::new(&rhf_path));
        assert_eq!(app_r.mol.atoms.len(), 5, "{rhf_path}");
        assert_eq!(app_r.surf_win.selected_mo, Some(26), "{rhf_path} HOMO (#27, 0-based 26)");
        let wf_r = app_r.fields.wavefunction.clone().expect("legacy RHF wavefunction");
        let dm_r = wf_r.total_density_lower_tri().expect("total density matrix");
        let esp = EspEvaluator::new(&wf_r, &dm_r);
        // Net charge of neutral Cu-CH2-Ir(ECP q=17) with 54 valence electrons is 0 -> far-field monopole vanishes.
        let v_far = esp.eval_point([10.0, 2.0, 40.0]);
        assert!(
            v_far.abs() < 0.02,
            "{rhf_path} far-field neutral-ECP ESP = {v_far} Ha (expected ~0)"
        );

        let uhf_path = format!("tests/Orca_gbw/orca-{ver}-uhf.gbw");
        let mut app_u = App::new();
        app_u.open(Path::new(&uhf_path));
        assert_eq!(app_u.mol.atoms.len(), 5, "{uhf_path}");
        let wf_u = app_u.fields.wavefunction.clone().expect("legacy UHF wavefunction");
        assert!(wf_u.unrestricted && wf_u.has_spin_density(), "{uhf_path}");
        let dens_opts = app_u.fields.density_options();
        assert!(
            dens_opts.iter().any(|(_, l)| l.contains("Total Electron Density"))
                && dens_opts.iter().any(|(_, l)| l.contains("Spin Density")),
            "{uhf_path} density options = {dens_opts:?}"
        );
    }
}

#[test]
fn attaching_new_wavefunction_retires_stale_jobs_cache_and_guards_cube_export() {
    use crate::chem::orbital_eval::GridQuality;
    use std::path::Path;
    use std::time::{Duration, Instant};

    let tmp_dir = std::env::temp_dir().join(format!("cmdview_wf_gen_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let wait_job = |app: &mut App| {
        let deadline = Instant::now() + Duration::from_secs(10);
        while app.fields.active_job.is_some() {
            if app.fields.poll_job(app.mol.origin).is_some() {
                break;
            }
            assert!(Instant::now() < deadline, "timed out waiting for surface job");
            std::thread::sleep(Duration::from_millis(5));
        }
    };

    // Open wavefunction A (ORCA 7 RHF H2O) and compute MO 5 (index 4) at Coarse quality.
    let mut app = App::new();
    app.fields.grid_quality = GridQuality::Coarse;
    app.open(Path::new("tests/Orca_gbw/raman-orca_rhf.gbw"));
    assert!(app.fields.request_orbital(4, false, app.mol.origin));
    wait_job(&mut app);
    assert_eq!(app.fields.grids.len(), 1);
    let mo5_from_wf_a = app.fields.grids[0].data.clone();

    // Attach an external .cube file at the matching geometry so we also verify external grids survive.
    let ext_cube_path = tmp_dir.join("external_probe.cube");
    crate::io::export::save_cube(
        &ext_cube_path,
        &app.mol.atoms,
        app.mol.origin,
        &app.fields.grids[0],
    )
    .unwrap();
    app.open(&ext_cube_path);
    assert_eq!(app.fields.grids.len(), 2, "computed MO 5 + attached external .cube");

    // Start an in-flight orbital job on wavefunction A right before attaching wavefunction B.
    assert!(app.fields.request_orbital(2, true, app.mol.origin));
    assert!(app.fields.active_job.is_some());

    // Build wavefunction B at the identical H2O geometry by permuting the on-disk MO columns of
    // `raman-orca_rhf.gbw` (swap MO column 4 with MO column 0 in the [ao][mo] matrix).
    let mut wf_b_bytes = std::fs::read("tests/Orca_gbw/raman-orca_rhf.gbw").unwrap();
    let mo_off = u64::from_le_bytes(wf_b_bytes[0x30..0x38].try_into().unwrap()) as usize;
    let n_mo = 43usize;
    let n_ao = 43usize;
    let mat_start = mo_off + 12 + 24; // 12-byte MO header + 24-byte prefixed array header
    for ao in 0..n_ao {
        let c0_off = mat_start + (ao * n_mo) * 8;
        let c4_off = mat_start + (ao * n_mo + 4) * 8;
        let mut b0 = [0u8; 8];
        let mut b4 = [0u8; 8];
        b0.copy_from_slice(&wf_b_bytes[c0_off..c0_off + 8]);
        b4.copy_from_slice(&wf_b_bytes[c4_off..c4_off + 8]);
        wf_b_bytes[c0_off..c0_off + 8].copy_from_slice(&b4);
        wf_b_bytes[c4_off..c4_off + 8].copy_from_slice(&b0);
    }
    let wf_b_path = tmp_dir.join("swapped_orbitals.gbw");
    std::fs::write(&wf_b_path, &wf_b_bytes).unwrap();

    // Attach wavefunction B onto the matching H2O scene.
    app.open(&wf_b_path);
    assert!(
        app.fields.active_job.is_none(),
        "attaching a new wavefunction must retire any pending job from the previous wavefunction"
    );
    assert_eq!(
        app.fields.grids.len(),
        1,
        "previous wavefunction's computed grids must be retired while keeping external .cube grids"
    );

    // Requesting the SAME orbital index (4) and SAME quality (Coarse) must compute wavefunction B's
    // orbital rather than reusing wavefunction A's cached MO 5 grid.
    assert!(app.fields.request_orbital(4, false, app.mol.origin));
    wait_job(&mut app);
    let mo5_idx = app.fields.selected_field.expect("installed MO 5 from wf B");
    let mo5_from_wf_b = &app.fields.grids[mo5_idx].data;
    let diff_ab = if mo5_from_wf_a.len() == mo5_from_wf_b.len() {
        mo5_from_wf_a
            .iter()
            .zip(mo5_from_wf_b)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max)
    } else {
        1.0
    };
    assert!(
        diff_ab > 0.05,
        "MO 5 after attaching wavefunction B must reflect B's swapped orbital, not A's cached grid (max diff = {diff_ab})"
    );

    // Late-arriving background job result tagged with a stale wavefunction generation must be
    // discarded by `poll_job` without polluting `grids` or `grid_cache`.
    let cur_gen = app.fields.wf_gen;
    let stale_gen = cur_gen.saturating_sub(1);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut stale_grid = (*app.fields.grids[mo5_idx]).clone();
    stale_grid.label = "Stale MO".into();
    stale_grid.wf_gen = Some(stale_gen);
    tx.send(crate::app::fields::JobResult::Grid {
        wf_gen: stale_gen,
        cache_key: "mo:0:Coarse".into(),
        grid: stale_grid.clone(),
        add_surface: true,
    })
    .unwrap();
    app.fields.active_job = Some(crate::app::fields::ActiveJob {
        wf_gen: stale_gen,
        label: "Stale job".into(),
        ctrl: crate::chem::orbital_eval::EvalControl::default(),
        rx,
        auto: false,
        auto_surface_id: None,
        esp_surface_id: None,
        handle: None,
    });
    let grids_before = app.fields.grids.len();
    let _ = app.fields.poll_job(app.mol.origin);
    assert_eq!(
        app.fields.grids.len(),
        grids_before,
        "poll_job must reject JobResult from a superseded wavefunction generation"
    );

    // Cube export must allow current-generation wavefunction grids and external .cube grids,
    // while refusing any grid tagged with a stale wavefunction generation.
    let valid_cube_out = tmp_dir.join("valid_wf_b_mo5.cube");
    app.fields.selected_field = Some(mo5_idx);
    app.dialogs.test_next_save_path = Some(valid_cube_out.clone());
    app.export_active_cube();
    assert!(valid_cube_out.exists(), "current-generation MO 5 Cube export must succeed");

    let stale_slot = app.fields.grids.len();
    app.fields.grids.push(std::sync::Arc::new(stale_grid));
    app.fields.selected_field = Some(stale_slot);
    let stale_cube_out = tmp_dir.join("stale_should_not_exist.cube");
    app.dialogs.test_next_save_path = Some(stale_cube_out.clone());
    app.export_active_cube();
    assert!(
        !stale_cube_out.exists(),
        "Cube export must refuse grids produced by a superseded wavefunction generation"
    );
    assert!(
        app.message.contains("previous wavefunction"),
        "expected stale wavefunction warning, got: {}",
        app.message
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn molden_inp_supports_both_molden_import_and_gaussian_open_save_contract() {
    use crate::io::{export, formats};
    use std::path::Path;

    let tmp_dir = std::env::temp_dir().join(format!("cmdview_molden_inp_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // 1. Existing Molden wavefunction named `*.molden.inp` imports as Molden wavefunction with DirectSaveAs.
    let orca_molden_inp = tmp_dir.join("orca_wf.molden.inp");
    std::fs::copy("tests/Orca_gbw/raman-orca_rhf.molden.input", &orca_molden_inp).unwrap();
    let mut app_wf = App::new();
    app_wf.open(&orca_molden_inp);
    assert_eq!(app_wf.mol.atoms.len(), 3);
    assert!(
        app_wf.fields.wavefunction.is_some(),
        "Molden wavefunction named *.molden.inp must load its wavefunction"
    );
    assert_eq!(app_wf.mol.save_policy, export::SaveTargetPolicy::DirectSaveAs);

    // 2. Genuine single-set Gaussian input named `*.molden.inp` opens as Gaussian input and
    // supports coordinate-only in-place Save (Ctrl+S) preserving route & trailing blocks verbatim.
    let gau_src = concat!(
        "%chk=opt_job.chk\n",
        "# opt freq wb97xd/6-31G(d) geom=connectivity\n",
        "\n",
        "Gaussian input with .molden.inp filename\n",
        "\n",
        "0 1\n",
        "O    0.00000000    0.00000000    0.11730000\n",
        "H    0.00000000    0.75720000   -0.46920000\n",
        "H    0.00000000   -0.75720000   -0.46920000\n",
        "\n",
        "1 2 1.0 3 1.0\n",
        "2\n",
        "3\n",
    );
    let gau_molden_inp = tmp_dir.join("opt_job.molden.inp");
    std::fs::write(&gau_molden_inp, gau_src).unwrap();

    let mut app_gau = App::new();
    app_gau.open(&gau_molden_inp);
    assert_eq!(
        app_gau.mol.atoms.len(),
        3,
        "genuine Gaussian input named *.molden.inp must open cleanly"
    );
    assert!(app_gau.fields.wavefunction.is_none());
    assert_eq!(
        app_gau.mol.save_policy,
        export::SaveTargetPolicy::InPlaceSingleSet,
        "single-set Gaussian input named *.molden.inp must preserve InPlaceSingleSet save policy"
    );
    app_gau.mol.atoms[0].p[2] += 0.25;
    app_gau.save_coordinates();
    let spliced = std::fs::read_to_string(&gau_molden_inp).unwrap();
    assert!(spliced.contains("%chk=opt_job.chk"));
    assert!(spliced.contains("# opt freq wb97xd/6-31G(d) geom=connectivity"));
    assert!(spliced.contains("H    0.00000000    0.75720000   -0.46920000"));
    assert!(spliced.contains("1 2 1.0 3 1.0"));
    let reloaded_spliced = formats::open(&gau_molden_inp).expect("reload spliced *.molden.inp");
    assert!(
        (reloaded_spliced.atoms[0].p[2] - 0.3673).abs() < 1e-6,
        "in-place Save must update shifted O z-coordinate in *.molden.inp, got:\n{spliced}"
    );
    // Calling Save As (`save_coordinates_to_new_path`) on the active Gaussian `*.molden.inp` path
    // must NOT clobber the Gaussian input file with `[Molden Format]`!
    app_gau.save_coordinates_to_new_path(gau_molden_inp.clone(), true);
    let after_save_as_same = std::fs::read_to_string(&gau_molden_inp).unwrap();
    assert!(
        after_save_as_same.contains("%chk=opt_job.chk")
            && !after_save_as_same.starts_with("[Molden Format]"),
        "Save As to active Gaussian *.molden.inp must preserve Gaussian input, got:\n{after_save_as_same}"
    );

    // 3. Save As and trajectory-coordinate export (`export::save_structure`) to new `*.molden.inp`
    // destinations must write Gaussian input files cleanly.
    // 3. Save As and trajectory-coordinate export (`export::save_structure`) to new `*.molden.inp`
    // destinations write Molden files cleanly, while plain `*.inp` remains Gaussian input.
    let mut app_xyz = App::new();
    app_xyz.open(Path::new("tests/xyz/C2H4.xyz"));
    assert_eq!(app_xyz.mol.atoms.len(), 6);

    let save_as_dest = tmp_dir.join("saved_as.molden.inp");
    app_xyz.save_coordinates_to_new_path(save_as_dest.clone(), true);
    assert!(
        save_as_dest.exists(),
        "Save As to *.molden.inp must succeed (msg = {})",
        app_xyz.message
    );
    assert_eq!(app_xyz.mol.save_policy, export::SaveTargetPolicy::DirectSaveAs);
    let molden_txt = std::fs::read_to_string(&save_as_dest).unwrap();
    assert!(
        molden_txt.starts_with("[Molden Format]"),
        "new *.molden.inp must save as Molden, got:\n{molden_txt}"
    );
    let reloaded_save_as = formats::open(&save_as_dest).expect("reload Save As *.molden.inp");
    assert_eq!(reloaded_save_as.atoms.len(), 6);

    let plain_inp_dest = tmp_dir.join("saved_as.inp");
    app_xyz.save_coordinates_to_new_path(plain_inp_dest.clone(), true);
    assert!(plain_inp_dest.exists());
    assert_eq!(app_xyz.mol.save_policy, export::SaveTargetPolicy::InPlaceSingleSet);
    assert!(
        !std::fs::read_to_string(&plain_inp_dest)
            .unwrap()
            .starts_with("[Molden Format]")
    );
    assert_eq!(formats::open(&plain_inp_dest).unwrap().atoms.len(), 6);

    let traj_dest = tmp_dir.join("frame1.molden.inp");
    export::save_structure(
        &traj_dest,
        &app_xyz.mol.atoms,
        &app_xyz.mol.bonds,
        app_xyz.mol.origin,
        app_xyz.mol.cell,
    )
    .expect("trajectory coordinate export to *.molden.inp must succeed as Molden");
    assert!(std::fs::read_to_string(&traj_dest).unwrap().starts_with("[Molden Format]"));
    let reloaded_traj = formats::open(&traj_dest).expect("reload trajectory-exported *.molden.inp");
    assert_eq!(reloaded_traj.atoms.len(), 6);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn save_as_fchk_and_molden_variants_preserve_wavefunctions_vibrations_and_policies() {
    use crate::chem::{
        esp::EspEvaluator,
        orbital_eval::{GridQuality, auto_grid_spec, eval_orbital_on_grid},
    };
    use crate::io::export::SaveTargetPolicy;
    use std::path::Path;

    let tmp_dir = std::env::temp_dir().join(format!("cmdview_save_wf_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // 1. High-l (s..i) ORCA 7 v6z .gbw -> all 7 .fchk/.fch & .molden/.molf/.mold/.molden.input/.molden.inp extensions
    let gbw_v6z = Path::new("tests/Orca_gbw/raman-orca_rhf-v6z.gbw");
    let mut app_v6z = App::new();
    app_v6z.open(gbw_v6z);
    let wf_ref = app_v6z.fields.wavefunction.clone().expect("v6z wavefunction");
    let spec = auto_grid_spec(&wf_ref.coords_bohr, GridQuality::Coarse);
    let homo_ref = eval_orbital_on_grid(&wf_ref, 4, spec, "homo_ref".into(), None).unwrap();
    let dm_ref = wf_ref.total_density_lower_tri().unwrap();
    let esp_ref = EspEvaluator::new(&wf_ref, &dm_ref);
    let probe_pt = [
        wf_ref.coords_bohr[0][0] + 1.7,
        wf_ref.coords_bohr[0][1] - 0.9,
        wf_ref.coords_bohr[0][2] + 1.3,
    ];
    let v_ref = esp_ref.eval_point(probe_pt);

    // Refuses overwriting the active non-coordinate source file
    let tmp_gbw = tmp_dir.join("active.gbw");
    std::fs::copy(gbw_v6z, &tmp_gbw).unwrap();
    let mut app_guard = App::new();
    app_guard.open(&tmp_gbw);
    app_guard.save_coordinates_to_new_path(tmp_gbw.clone(), true);
    assert!(
        app_guard.message.contains("Refused to overwrite"),
        "msg={}",
        app_guard.message
    );

    for fname in [
        "v6z_out.fchk",
        "v6z_out.fch",
        "v6z_out.molden",
        "v6z_out.molf",
        "v6z_out.mold",
        "v6z_out.molden.input",
        "v6z_out.molden.inp",
    ] {
        let dest = tmp_dir.join(fname);
        app_v6z.save_coordinates_to_new_path(dest.clone(), false);
        assert!(dest.exists(), "{fname} must be written (msg={})", app_v6z.message);

        let mut app_re = App::new();
        app_re.open(&dest);
        assert_eq!(app_re.mol.atoms.len(), 3, "{fname} atoms");
        assert_eq!(app_re.mol.save_policy, SaveTargetPolicy::DirectSaveAs, "{fname} save_policy");
        let wf_re = app_re
            .fields
            .wavefunction
            .clone()
            .unwrap_or_else(|| panic!("{fname} must reload with full Wavefunction"));
        assert_eq!(wf_re.nbf, 322, "{fname} nbf");
        let homo_re = eval_orbital_on_grid(&wf_re, 4, spec, "homo_re".into(), None).unwrap();
        let diff = homo_ref
            .data
            .iter()
            .zip(&homo_re.data)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(diff < 1e-5, "{fname} HOMO grid diff = {diff}");
        let dm_re = wf_re.total_density_lower_tri().unwrap();
        let esp_re = EspEvaluator::new(&wf_re, &dm_re);
        let v_re = esp_re.eval_point(probe_pt);
        assert!((v_ref - v_re).abs() < 1e-5, "{fname} ESP {v_re} vs {v_ref}");
    }

    // 2. Legacy ORCA 4.2.1 UHF with Ir ECP (q = 17) -> .fchk & .molden.input preserve unrestricted MOs & ECP ESP
    let mut app_ecp = App::new();
    app_ecp.open(Path::new("tests/Orca_gbw/orca-421-uhf.gbw"));
    for fname in ["ecp_421.fchk", "ecp_421.molden.input"] {
        let dest = tmp_dir.join(fname);
        app_ecp.save_coordinates_to_new_path(dest.clone(), false);
        assert!(dest.exists(), "{fname} (msg={})", app_ecp.message);
        let mut app_re = App::new();
        app_re.open(&dest);
        let wf_re = app_re.fields.wavefunction.clone().expect("reloaded ECP UHF wf");
        assert!(wf_re.unrestricted && wf_re.has_spin_density(), "{fname}");
        assert_eq!(wf_re.nuclear_charges, vec![29.0, 6.0, 1.0, 1.0, 17.0], "{fname}");
        let dm_re = wf_re.total_density_lower_tri().unwrap();
        let esp_re = EspEvaluator::new(&wf_re, &dm_re);
        let v_far = esp_re.eval_point([10.0, 2.0, 40.0]);
        assert!(v_far.abs() < 0.02, "{fname} neutral-ECP far ESP = {v_far}");
    }

    // 3. No wavefunction loaded (raman-orca.out with lazy vibrations): .fchk refuses, .molden
    // lazily discovers and saves geometry + vibrations without requiring Vibrations window open.
    let mut app_out = App::new();
    app_out.open(Path::new("tests/Orca_outputs/raman-orca.out"));
    assert!(app_out.fields.wavefunction.is_none());
    assert!(
        app_out.vib.vibrations.is_none(),
        "vibrations load lazily on demand before Molden export"
    );

    let refused_fchk = tmp_dir.join("no_wf.fchk");
    app_out.save_coordinates_to_new_path(refused_fchk.clone(), true);
    assert!(!refused_fchk.exists(), ".fchk without wavefunction must not create a file");
    assert!(
        app_out.message.contains("no wavefunction loaded"),
        "msg={}",
        app_out.message
    );

    let vib_molden = tmp_dir.join("geom_vibs.molden");
    app_out.save_coordinates_to_new_path(vib_molden.clone(), true);
    assert!(vib_molden.exists(), "msg={}", app_out.message);
    assert!(
        app_out.message.contains("geometry & vibrations")
            && app_out.message.contains("no wavefunction loaded"),
        "Molden without wavefunction must export lazy vibrations and note status: {}",
        app_out.message
    );
    assert_eq!(app_out.mol.save_policy, SaveTargetPolicy::DirectSaveAs);

    let mut app_vib_re = App::new();
    app_vib_re.open(&vib_molden);
    assert_eq!(app_vib_re.mol.atoms.len(), app_out.mol.atoms.len());
    assert!(app_vib_re.fields.wavefunction.is_none());
    assert!(app_vib_re.ensure_vibrations_loaded());
    assert_eq!(
        app_vib_re.vib.vibrations.as_ref().map(|v| v.modes.len()),
        app_out.vib.vibrations.as_ref().map(|v| v.modes.len())
    );

    // 4. Periodic crystal cell round-trips through App Save As to .molden.input (geometry) and .fchk/.molden (wavefunction)
    let mut app_cif = App::new();
    app_cif.open(Path::new("tests/CP2K/Uracil.cif"));
    let orig_cif_cell = app_cif.mol.cell.expect("Uracil.cif periodic cell");
    let cif_molden = tmp_dir.join("uracil_cell.molden.input");
    app_cif.save_coordinates_to_new_path(cif_molden.clone(), false);
    assert!(cif_molden.exists());
    let mut app_cif_re = App::new();
    app_cif_re.open(&cif_molden);
    let re_cif_cell = app_cif_re.mol.cell.expect("reloaded Molden periodic cell");
    for i in 0..6 {
        assert!((re_cif_cell[i] - orig_cif_cell[i]).abs() < 1e-5);
    }

    let mut app_pbc_wf = App::new();
    app_pbc_wf.open(Path::new("tests/Orca_gbw/raman-orca_rhf.gbw"));
    let pbc_box = [10.25, 11.50, 12.75, 85.0, 95.0, 105.0];
    app_pbc_wf.mol.cell = Some(pbc_box);
    for fname in ["pbc_wf.fchk", "pbc_wf.molden"] {
        let dest = tmp_dir.join(fname);
        app_pbc_wf.save_coordinates_to_new_path(dest.clone(), false);
        assert!(dest.exists(), "{fname}");
        let mut app_re = App::new();
        app_re.open(&dest);
        let re_cell = app_re.mol.cell.unwrap_or_else(|| panic!("{fname} must preserve cell"));
        assert!(app_re.fields.wavefunction.is_some(), "{fname} must preserve wavefunction");
        for i in 0..6 {
            assert!((re_cell[i] - pbc_box[i]).abs() < 1e-5, "{fname} cell[{i}]");
        }
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn attaching_wavefunction_cancels_pending_surface_edit_before_retiring_surface() {
    use crate::app::{SurfaceDrag, SurfaceTextField};
    use crate::chem::orbital_eval::GridQuality;
    use crate::ui::TextInput;
    use std::path::Path;
    use std::time::{Duration, Instant};
    use winit::keyboard::{Key, NamedKey};

    let tmp_dir = std::env::temp_dir().join(format!("cmdview_attach_edit_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let mut app = App::new();
    app.fields.grid_quality = GridQuality::Coarse;
    app.open(Path::new("tests/Orca_gbw/raman-orca_rhf.gbw"));
    assert!(app.fields.request_orbital(4, false, app.mol.origin));
    let deadline = Instant::now() + Duration::from_secs(10);
    while app.fields.active_job.is_some() {
        if app.fields.poll_job(app.mol.origin).is_some() {
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for orbital job");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(app.fields.surfaces.len(), 1);

    // Attach an external .cube grid and create a second surface for it with a known custom isovalue.
    let ext_cube = tmp_dir.join("external_surviving.cube");
    crate::io::export::save_cube(&ext_cube, &app.mol.atoms, app.mol.origin, &app.fields.grids[0])
        .unwrap();
    app.open(&ext_cube);
    let ext_surf_idx = app
        .fields
        .create_surface_for_field(1, app.mol.origin)
        .expect("create external surface");
    app.fields.surfaces[ext_surf_idx].iso = 0.042;
    app.fields.rebuild_surface_blocking(ext_surf_idx, app.mol.origin);
    assert_eq!(app.fields.surfaces.len(), 2);

    // Select computed surface 0 and begin an isovalue text edit + slider drag on it.
    app.fields.selected_surface = Some(0);
    app.surf_win.active_input = Some((
        SurfaceTextField::Iso,
        TextInput::new_selected("0.1234".into(), true, 12),
    ));
    app.surf_win.drag = Some(SurfaceDrag::Iso);

    // Attach a matching wavefunction: computed surface 0 is retired and external surface becomes selected.
    app.open(Path::new("tests/Orca_gbw/raman-orca_uhf.gbw"));
    assert_eq!(app.fields.surfaces.len(), 1, "only external surface should survive");
    assert!(
        app.surf_win.active_input.is_none() && app.surf_win.drag.is_none(),
        "attaching a wavefunction must cancel pending surface edits/drags before retiring surfaces"
    );

    // Pressing Enter or releasing mouse afterwards must not mutate the surviving external surface.
    let _ = app.handle_surface_input_key(&Key::Named(NamedKey::Enter));
    let _ = app.surface_mouse_up();
    assert!(
        (app.fields.surfaces[0].iso - 0.042).abs() < 1e-6,
        "surviving external surface iso must remain 0.042, got {}",
        app.fields.surfaces[0].iso
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn export_active_cube_borrows_grid_without_cloning_voxel_buffer() {
    use crate::chem::{
        Atom,
        grid::{FieldKind, ScalarGrid},
    };
    use std::path::PathBuf;

    #[cfg(target_os = "linux")]
    if std::env::var_os("CMDVIEW_CUBE_NOCLONE_256M_CHILD").is_none() {
        let exe = std::env::current_exe().expect("test binary path");
        let status = std::process::Command::new("sh")
            .arg("-c")
            .arg("ulimit -v 262144 && exec \"$1\" --exact app::tests::surface_tests::export_active_cube_borrows_grid_without_cloning_voxel_buffer --nocapture")
            .arg("sh")
            .arg(&exe)
            .env("CMDVIEW_CUBE_NOCLONE_256M_CHILD", "1")
            .status()
            .expect("spawn 256 MiB bounded child");
        assert!(
            status.success(),
            "export_active_cube cloned the voxel buffer and exceeded 256 MiB: {status}"
        );
        return;
    }

    let mut app = App::new();
    app.mol.atoms.push(Atom {
        s: "H".into(),
        p: [0.0, 0.0, 0.0],
    });
    // 256 x 256 x 384 f32 grid = 96 MiB: fits once under 256 MiB RLIMIT_AS, but cloning it before
    // or across the save dialog would allocate a second 96 MiB buffer and abort.
    let dims = [256usize, 256, 384];
    let large_grid = ScalarGrid {
        origin: [0.0; 3],
        axes: [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],
        dims,
        data: vec![0.0_f32; dims[0] * dims[1] * dims[2]],
        kind: FieldKind::Density,
        label: "Large Grid".into(),
        periodic: false,
        native_ev: false,
        wf_gen: None,
        min_val: 0.0,
        max_val: 0.0,
    };
    app.fields.grids.push(std::sync::Arc::new(large_grid));
    app.fields.selected_field = Some(0);

    // 1. User cancels the save dialog (`test_next_save_path == None`): zero voxel clone.
    app.dialogs.test_next_save_path = None;
    app.export_active_cube();

    // 2. Dialog returns a path and reaches `export::save_cube(..., grid)` by borrow: zero voxel clone.
    app.dialogs.test_next_save_path = Some(PathBuf::from("probe.unsupported_ext"));
    app.export_active_cube();
    assert!(
        app.message.contains("Unsupported volumetric export format"),
        "expected save_cube extension check after borrowing grid, got: {}",
        app.message
    );
}

#[test]
fn unso_format_loads_real_orca7_fixture_evaluates_orbitals_and_attaches() {
    use crate::chem::{
        basis::{Spin, max_orthonormality_error},
        orbital_eval::{GridQuality, auto_grid_spec, eval_orbital_on_grid},
    };
    use crate::io::export::SaveTargetPolicy;
    use std::path::Path;

    // 1. Direct open of real ORCA 7 aug-cc-pV6Z `.unso` (Unrestricted Natural Spin-Orbitals)
    let unso_path = Path::new("tests/Orca_gbw/orca_uno.unso");
    let mut app = App::new();
    app.open(unso_path);
    assert_eq!(app.mol.atoms.len(), 3, "orca_uno.unso must load 3-atom H2O geometry");
    assert_eq!(app.mol.save_policy, SaveTargetPolicy::DirectSaveAs);
    assert!(app.ensure_analyse_availability().3, "Analyse -> Surfaces must be enabled for .unso");

    let wf = app
        .fields
        .wavefunction
        .clone()
        .expect("orca_uno.unso must install Wavefunction");
    assert_eq!(wf.nbf, 322);
    assert_eq!(wf.orbitals.len(), 322);
    assert!(wf.shells.iter().any(|s| s.l == 6), "must include i-shells");
    assert!(
        wf.orbitals.iter().all(|o| o.occ.abs() < 1e-12),
        "fixture occupations are expected to be ~0; a signed-occupation case needs its own test"
    );
    assert_eq!(
        wf.occ_kind,
        crate::chem::basis::OrbitalOccupationKind::SpinDensity,
        ".unso must carry SpinDensity occupation semantics"
    );
    assert!(!wf.has_total_electron_density());
    assert!(wf.total_density_lower_tri().is_none());

    // Density options on singlet .unso must expose Spin Density only (never Total Electron Density),
    // and Compute ESP must remain disabled without a separate total electron density.
    let dens_opts = app.fields.density_options();
    assert_eq!(
        dens_opts,
        vec![(crate::app::fields::DensityOption::SpinOrbital, "Spin Density".to_string())]
    );
    assert!(
        !app.fields.request_density(
            crate::app::fields::DensityOption::TotalOrbital,
            false,
            app.mol.origin,
        ),
        "TotalOrbital density must be refused for .unso without total electron density"
    );
    assert!(!app.fields.can_compute_wavefunction_esp());

    let err = max_orthonormality_error(&wf.shells, &wf.orbitals, Spin::Alpha, 322);
    assert!(
        err < 1e-8,
        "orca_uno.unso full 322-MO C^T S C error = {err}"
    );

    let spec = auto_grid_spec(&wf.coords_bohr, GridQuality::Coarse);
    let mo_grid = eval_orbital_on_grid(&wf, 4, spec, "UNSO 5".into(), None)
        .expect("evaluate UNSO orbital on 3D grid");
    let norm: f64 = mo_grid
        .data
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        * mo_grid.voxel_volume();
    assert!(
        (norm - 1.0).abs() < 0.03,
        "UNSO orbital #5 L2 norm integral = {norm}, expected ~1.0"
    );

    // 2. Attach `.unso` (and companion `.uno` / `.qro` / `.loc` / `.uco`) onto `orca_uno.log`
    let out_path = Path::new("tests/Orca_gbw/orca_uno.log");
    let mut app_attach = App::new();
    app_attach.open(out_path);
    assert_eq!(app_attach.mol.atoms.len(), 3);
    assert!(app_attach.fields.wavefunction.is_none());

    app_attach.open(unso_path);
    assert_eq!(
        app_attach.mol.source_path.as_deref(),
        Some(out_path),
        "attaching .unso onto matching .log must preserve source_path"
    );
    assert_eq!(
        app_attach.fields.wavefunction.as_ref().map(|w| w.orbitals.len()),
        Some(322)
    );
}

#[test]
fn molden_app_open_loads_geo_only_freq_only_and_wavefunction_variants() {
    use crate::io::export::SaveTargetPolicy;
    use std::path::Path;

    let tmp_dir = std::env::temp_dir().join(format!("cmdview_molden_nonwf_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // 1. Geo-only Molden opens at final frame (53) with DirectSaveAs and no wavefunction
    let mut app_geo = App::new();
    app_geo.open(Path::new("tests/molcas-molpro/7a2.geo.molden"));
    assert_eq!(app_geo.mol.atoms.len(), 2);
    assert!(app_geo.fields.wavefunction.is_none());
    assert_eq!(app_geo.mol.save_policy, SaveTargetPolicy::DirectSaveAs);

    // 2. Freq-only Molden (including when named *.molden.inp) opens [FR-COORD] in Angstroms with DirectSaveAs
    let freq_inp = tmp_dir.join("2b1_freq.molden.inp");
    std::fs::copy("tests/molcas-molpro/2b1.freq.molden", &freq_inp).unwrap();
    let mut app_freq = App::new();
    app_freq.open(&freq_inp);
    assert_eq!(app_freq.mol.atoms.len(), 4);
    assert!(app_freq.fields.wavefunction.is_none());
    assert_eq!(app_freq.mol.save_policy, SaveTargetPolicy::DirectSaveAs);

    // 3. Wavefunction + frequency Molden (h2co_freq.molden) loads [Atoms] Angs AND 38 MOs / 40 BF
    let mut app_wf = App::new();
    app_wf.open(Path::new("tests/molcas-molpro/h2co_freq.molden"));
    assert_eq!(app_wf.mol.atoms.len(), 4);
    let wf = app_wf.fields.wavefunction.as_ref().expect("h2co_freq.molden wavefunction");
    assert_eq!(wf.nbf, 40);
    assert_eq!(wf.orbitals.len(), 38);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn attaching_noncanonical_wavefunction_onto_xyz_refreshes_open_properties_window() {
    use crate::app::PropsTab;
    use crate::io::export::SaveTargetPolicy;
    use std::path::Path;

    let tmp_dir = std::env::temp_dir().join(format!("cmdview_attach_props_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Create single-frame H2CO .xyz matching h2co_boys.molden geometry
    let h2co_xyz = tmp_dir.join("h2co.xyz");
    std::fs::write(
        &h2co_xyz,
        "4\nh2co\nC 0.0000000000 0.0000000000 -0.6203930707\nO 0.0000000000 0.0000000000 0.5925090134\nH 0.9360096420 0.0000000000 -1.1985794735\nH -0.9360096420 0.0000000000 -1.1985794735\n",
    )
    .unwrap();

    let mut app = App::new();
    app.open(&h2co_xyz);
    assert_eq!(app.mol.save_policy, SaveTargetPolicy::InPlaceSingleSet);
    assert!(!app.ensure_analyse_availability().0, "plain .xyz has no QM metadata yet");

    // Attach canonical h2co_can.molden first and open Properties window
    app.open(Path::new("tests/molcas-molpro/h2co_can.molden"));
    assert_eq!(app.mol.source_path.as_deref(), Some(h2co_xyz.as_path()));
    assert_eq!(app.mol.save_policy, SaveTargetPolicy::InPlaceSingleSet);
    assert!(app.ensure_analyse_availability().0);
    app.toggle_properties_window();
    assert!(app.props_win.want);
    assert!(app.props_win.data.as_ref().unwrap().homo_eh.is_some());

    // Now attach localized h2co_boys.molden while Properties window is already open:
    // must refresh immediately, preserve dipole, and suppress non-canonical HOMO/LUMO!
    app.open(Path::new("tests/molcas-molpro/h2co_boys.molden"));
    let d = app.props_win.data.as_ref().unwrap();
    assert!(d.homo_eh.is_none() && d.lumo_eh.is_none(), "LOCALI attached onto .xyz must suppress HOMO/LUMO");
    assert!(d.dipole_total_debye.is_some());

    // Opening a file with charges, switching to Charges tab, then opening a file without charges resets tab to Summary
    app.open(Path::new("tests/gaussian_outputs/2-methyloxirane_Raman.out"));
    app.toggle_properties_window();
    app.props_win.tab = PropsTab::Charges;
    app.open(Path::new("tests/molcas-molpro/h2co_freq.molden"));
    app.toggle_properties_window();
    assert_eq!(app.props_win.tab, PropsTab::Summary);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn parse_gbw_bytes_negative_occupations_and_unso_spin_density_semantics() {
    use crate::app::{SurfaceTab, fields::DensityOption};
    use crate::chem::{
        basis::{DensityMatrix, OrbitalOccupationKind},
        grid::FieldKind,
        orbital_eval::{GridQuality, auto_grid_spec, eval_density_from_orbitals_on_grid},
    };
    use crate::io::volumetric::gbw::parse_gbw_bytes;
    use crate::render::{Buffers, Canvas};

    // Build a minimal v2 (0x2494f) GBW buffer with 3 well-separated H atoms (0, 6, 12 Bohr along Z),
    // 1 normalized s-shell (alpha = 1.0) per atom (n_ao = 3, nearly orthogonal), and 3 MOs = I_3.
    let build_v2_3ao_signed = |occs: [f64; 3]| -> Vec<u8> {
        let mut buf = Vec::with_capacity(4096);
        buf.resize(0x80, 0);
        buf[0x00..0x08].copy_from_slice(&0xFFFF_FFFF_FFFF_FFFF_u64.to_le_bytes());
        buf[0x08..0x10].copy_from_slice(&0x2494f_u64.to_le_bytes());

        let geom_off = buf.len() as u64;
        buf.extend_from_slice(&3_i32.to_le_bytes());
        for idx in 0..3 {
            let z_bohr = (idx as f64) * 6.0;
            buf.extend_from_slice(&0.0_f64.to_le_bytes());
            buf.extend_from_slice(&0.0_f64.to_le_bytes());
            buf.extend_from_slice(&z_bohr.to_le_bytes());
            buf.extend_from_slice(&1.0_f64.to_le_bytes()); // nuclear charge
            buf.extend_from_slice(&0.0_f64.to_le_bytes());
            buf.extend_from_slice(&1.008_f64.to_le_bytes());
            buf.extend_from_slice(&1_i32.to_le_bytes()); // Z = 1
            buf.extend_from_slice(&0_i32.to_le_bytes());
        }

        let basis_off = buf.len() as u64;
        buf.extend_from_slice(&6_i32.to_le_bytes());
        buf.extend_from_slice(&3_i32.to_le_bytes()); // 3 atom blocks
        for idx in 0..3_i32 {
            buf.extend_from_slice(&idx.to_le_bytes());
            buf.extend_from_slice(&1_i32.to_le_bytes()); // 1 s-shell
            buf.extend_from_slice(&0_i32.to_le_bytes()); // l = 0
            buf.extend_from_slice(&idx.to_le_bytes()); // first_ao
            buf.extend_from_slice(&1_i32.to_le_bytes()); // n_prim = 1
            buf.extend_from_slice(&0_i32.to_le_bytes());
            for p in 0..37 {
                let e = if p == 0 { 1.0_f64 } else { 0.0 };
                buf.extend_from_slice(&e.to_le_bytes());
            }
            for p in 0..37 {
                let c = if p == 0 { 1.0_f64 } else { 0.0 };
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }

        let mo_off = buf.len() as u64;
        buf.extend_from_slice(&1_i32.to_le_bytes()); // n_spin = 1
        buf.extend_from_slice(&3_i32.to_le_bytes()); // n_mo = 3
        buf.extend_from_slice(&0_i32.to_le_bytes());
        // [ao][mo] = 3x3 identity
        for ao in 0..3 {
            for mo in 0..3 {
                let c = if ao == mo { 1.0_f64 } else { 0.0 };
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        for &o in &occs {
            buf.extend_from_slice(&o.to_le_bytes());
        }
        for (k, _) in occs.iter().enumerate() {
            buf.extend_from_slice(&(-0.5 + k as f64 * 0.2).to_le_bytes());
        }
        buf.resize(buf.len() + 2 * 3 * 4, 0);

        buf[0x20..0x28].copy_from_slice(&geom_off.to_le_bytes());
        buf[0x28..0x30].copy_from_slice(&basis_off.to_le_bytes());
        buf[0x30..0x38].copy_from_slice(&mo_off.to_le_bytes());
        buf
    };

    // 1. Positive net sum (+1.40 - 0.40 = +1.00) WITH a negative spin-density occupation (-0.40)
    //    AND all-negative net sum (-0.85 - 0.35 = -1.20): both must preserve signed `occ`,
    //    classify `occ_kind == SpinDensity`, and set `(n_alpha, n_beta) == (0, 0)`.
    let wf = parse_gbw_bytes(&build_v2_3ao_signed([1.40, -0.40, 0.0])).expect("parse signed UNSO bytes");
    assert_eq!(wf.occ_kind, OrbitalOccupationKind::SpinDensity);
    assert_eq!((wf.n_alpha, wf.n_beta), (0, 0), "UNSO spin weights must not be summed as electron counts");
    assert_eq!(wf.orbitals[0].occ, 1.40);
    assert_eq!(wf.orbitals[1].occ, -0.40);
    assert_eq!(wf.orbitals[2].occ, 0.0);
    assert!(wf.alpha_homo_index().is_none());
    assert!(!wf.has_total_electron_density());
    assert!(wf.total_density_lower_tri().is_none());

    let wf_neg = parse_gbw_bytes(&build_v2_3ao_signed([-0.85, -0.35, 0.0])).expect("parse negative-sum bytes");
    assert_eq!(wf_neg.occ_kind, OrbitalOccupationKind::SpinDensity);
    assert_eq!((wf_neg.n_alpha, wf_neg.n_beta), (0, 0));
    assert_eq!(wf_neg.orbitals[0].occ, -0.85);
    assert_eq!(wf_neg.orbitals[1].occ, -0.35);

    // 2. Orbitals table styling must use `mo.occ.abs() > 0.01` so MO #2 (`occ = -0.40`) renders
    //    occupied row fill (`0xf8fafc`), while MO #3 (`occ = 0.0`) renders unoccupied (`0xffffff`).
    let mut app = App::new();
    app.mol.atoms = wf.atoms.clone();
    app.fields.set_wavefunction(wf.clone());
    app.surf_win.win.size = (840, 620);
    app.surf_win.tab = SurfaceTab::Orbitals;
    app.surf_win.selected_mo = Some(0);
    app.surf_win.hover_mo = None;

    let (w, h) = (840i32, 620i32);
    let lay = app.surface_layout(w, h, 1.0);
    let mut px = vec![0xffffff_u32; (w * h) as usize];
    let mut buf = Buffers::default();
    app.paint_surfaces(&mut Canvas { px: &mut px, buf: &mut buf, w, h }, 1.0);
    let sample_x = (lay.fields_r.0 + lay.fields_r.2 - 24) as usize;
    let row1_y = (lay.mo_list_top + lay.mo_row_h + lay.mo_row_h / 2) as usize;
    let row2_y = (lay.mo_list_top + 2 * lay.mo_row_h + lay.mo_row_h / 2) as usize;
    assert_eq!(
        px[row1_y * w as usize + sample_x],
        0xf8fafc,
        "negative-occupation UNSO row (occ = -0.40) must receive occupied row fill 0xf8fafc via mo.occ.abs() > 0.01"
    );
    assert_eq!(
        px[row2_y * w as usize + sample_x],
        0xffffff,
        "zero-occupation UNSO row (occ = 0.0) must remain 0xffffff"
    );

    // 3. Density reconstruction exposes Spin Density only, refuses TotalOrbital, and reconstructs
    //    both positive (+1.40) and negative (-0.40) spin lobes integrating to +1.00.
    let spec = auto_grid_spec(&wf.coords_bohr, GridQuality::Coarse);
    assert!(
        eval_density_from_orbitals_on_grid(&wf, false, spec, "tot".into(), None).is_none(),
        "total electron density from orbitals must return None on SpinDensity wavefunctions"
    );
    assert_eq!(
        app.fields.density_options(),
        vec![(DensityOption::SpinOrbital, "Spin Density".to_string())]
    );
    assert!(app.fields.request_density(DensityOption::SpinOrbital, false, app.mol.origin));
    for _ in 0..200 {
        if app.fields.poll_job(app.mol.origin).is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let fi = app.fields.selected_field.expect("computed UNSO spin density");
    let spin_g = &app.fields.grids[fi];
    assert_eq!(spin_g.kind, FieldKind::SpinDensity);
    assert!(spin_g.max_val > 0.1 && spin_g.min_val < -0.05, "expected +/- spin lobes: [{}, {}]", spin_g.min_val, spin_g.max_val);
    let spin_int = spin_g.integrate();
    assert!((spin_int - 1.0).abs() < 0.03, "signed UNSO spin integral = {spin_int}, expected ~1.0");

    // Without a separate total electron density, Compute ESP is disabled in both model & UI.
    assert!(!app.fields.surfaces.is_empty());
    assert!(!app.fields.can_compute_wavefunction_esp());
    assert!(!app.fields.request_computed_esp(0, false, app.mol.origin));
    app.surf_win.win.mouse = (
        (lay.auto_esp_r.0 + lay.auto_esp_r.2 / 2) as f32,
        (lay.auto_esp_r.1 + lay.auto_esp_r.3 / 2) as f32,
    );
    assert!(!app.surface_mouse_down(), "clicking disabled Compute ESP on UNSO must be a no-op");
    assert!(app.fields.active_job.is_none());

    // 4. Supplying a separate total electron DensityMatrix re-enables Total Density and Compute ESP!
    let mut wf_with_tot = wf.clone();
    // Lower-triangular 3x3 total density matrix with diagonal [1.0, 1.0, 1.0] (neutral 3e- on 3 H nuclei)
    wf_with_tot.densities.push(DensityMatrix {
        label: "Total SCF Density".into(),
        is_spin: false,
        lower_tri: vec![1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
    });
    app.fields.set_wavefunction(wf_with_tot);
    assert!(app.fields.request_orbital(0, false, app.mol.origin));
    for _ in 0..200 {
        if app.fields.poll_job(app.mol.origin).is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    app.fields.flush_surface_builds();
    assert_eq!(
        app.fields.density_options(),
        vec![
            (DensityOption::Matrix(0), "Total SCF Density".to_string()),
            (DensityOption::SpinOrbital, "Spin Density".to_string()),
        ]
    );
    assert!(app.fields.can_compute_wavefunction_esp());
    assert!(app.fields.request_computed_esp(0, false, app.mol.origin));
    for _ in 0..200 {
        if app.fields.poll_job(app.mol.origin).is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(app.fields.surfaces[0].mapped_computed_esp);
}

#[test]
fn comment5_unso_with_single_potential_cube_allows_clearing_map_button() {
    use crate::chem::grid::{FieldKind, ScalarGrid};
    use crate::render::{Buffers, Canvas};
    use std::path::Path;

    let mut app = App::new();
    app.open(Path::new("tests/Orca_gbw/orca_uno.unso"));
    assert!(!app.fields.can_compute_wavefunction_esp());

    // Attach a single Potential grid and create a surface on it (grids.len() == 1, can_wf_esp == false)
    let mut data = vec![0.0_f32; 125];
    for (i, v) in data.iter_mut().enumerate() {
        *v = ((i as f32) - 62.0) * 0.01;
    }
    let grid = ScalarGrid::new(
        [-2.0, -2.0, -2.0],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [5, 5, 5],
        data,
        FieldKind::Potential,
        "Electrostatic Potential".into(),
        false,
    );
    let range = app.fields.add_grids(vec![grid]);
    assert_eq!(app.fields.grids.len(), 1);
    assert!(app.fields.create_surface_for_field(range.start, app.mol.origin).is_some());
    assert!(!app.fields.surfaces[0].is_mapped());

    let (w, h) = (840_i32, 620_i32);
    app.surf_win.win.size = (w, h);
    let lay = app.surface_layout(w, h, 1.0);

    // Click Auto ESP -> maps grid 0 onto surface 0
    app.surf_win.win.mouse = (
        (lay.auto_esp_r.0 + lay.auto_esp_r.2 / 2) as f32,
        (lay.auto_esp_r.1 + lay.auto_esp_r.3 / 2) as f32,
    );
    assert!(app.surface_mouse_down(), "Auto ESP must map attached Potential cube");
    assert_eq!(app.fields.surfaces[0].mapped_field, Some(0));
    assert!(app.fields.surfaces[0].is_mapped());

    // Map button must render enabled + active (#2563EB), NOT disabled (#F8FAFC)
    app.surf_win.win.mouse = (0.0, 0.0);
    let mut px = vec![0xffffff_u32; (w * h) as usize];
    let mut buf = Buffers::default();
    app.paint_surfaces(&mut Canvas { px: &mut px, buf: &mut buf, w, h }, 1.0);
    let map_bg = px[((lay.map_field_r.1 + 4) * w + (lay.map_field_r.0 + 5)) as usize];
    assert_eq!(
        map_bg, 0x2563eb,
        "Map button must remain enabled (#2563EB) while mapped even when grids.len() == 1 and can_wf_esp == false (got #{map_bg:06x})"
    );

    // Clicking Map must clear the mapping back to None
    app.surf_win.win.mouse = (
        (lay.map_field_r.0 + lay.map_field_r.2 / 2) as f32,
        (lay.map_field_r.1 + lay.map_field_r.3 / 2) as f32,
    );
    assert!(app.surface_mouse_down(), "clicking Map must clear existing mapping");
    assert!(
        !app.fields.surfaces[0].is_mapped(),
        "Map click must reset surface mapping back to None"
    );
}

#[test]
fn comment6_empty_mo_esp_guard_signed_molden_spindensity_attached_vibs_and_wf_reuse() {
    use crate::app::fields::DensityOption;
    use crate::chem::basis::OrbitalOccupationKind;
    use crate::io::volumetric::molden::parse_molden_str;
    use std::path::Path;

    let tmp = std::env::temp_dir().join(format!("cmdview_c6_surf_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. [Atoms] + [GTO] without [MO]: must NOT enable total density or wavefunction ESP
    let atoms_gto_only = "\
[Molden Format]
[Atoms] Angs
H 1 1 0.0 0.0 0.0
H 2 1 0.0 0.0 0.74
[GTO]
1 0
s 1 1.00
 1.0000000 1.0000000

2 0
s 1 1.00
 1.0000000 1.0000000

";
    let wf_no_mo = parse_molden_str(atoms_gto_only).expect("parse basis-only Molden");
    assert!(wf_no_mo.orbitals.is_empty());
    assert!(
        !wf_no_mo.has_total_electron_density(),
        "basis-only Molden without occupied [MO]s must not claim total electron density"
    );
    assert!(wf_no_mo.total_density_lower_tri().is_none());
    let mut app = App::new();
    app.mol.atoms = wf_no_mo.atoms.clone();
    app.fields.set_wavefunction(wf_no_mo);
    assert!(!app.fields.can_compute_wavefunction_esp());
    assert!(app.fields.density_options().is_empty());
    assert!(!app.fields.request_density(DensityOption::TotalOrbital, false, app.mol.origin));

    // 2. Signed Molden occupations (e.g. UNSO exported to Molden) must classify as SpinDensity
    let signed_molden = "\
[Molden Format]
[Atoms] Angs
H 1 1 0.0 0.0 0.0
H 2 1 0.0 0.0 3.0
[GTO]
1 0
s 1 1.00
 1.0000000 1.0000000

2 0
s 1 1.00
 1.0000000 1.0000000

[MO]
Sym= 1a
Ene= -0.5000
Spin= Alpha
Occup= 1.250000
 1 1.0000000
 2 0.0000000
Sym= 2a
Ene= -0.2000
Spin= Alpha
Occup= -0.350000
 1 0.0000000
 2 1.0000000
";
    let wf_signed = parse_molden_str(signed_molden).expect("parse signed-occupation Molden");
    assert_eq!(wf_signed.occ_kind, OrbitalOccupationKind::SpinDensity);
    assert_eq!((wf_signed.n_alpha, wf_signed.n_beta), (0, 0));
    assert!(!wf_signed.has_total_electron_density());
    assert!(wf_signed.has_spin_density());

    // 3. Attaching a Molden file with [FREQ] onto a matching .xyz must enable and load Vibrations
    let h2co_xyz = tmp.join("h2co.xyz");
    std::fs::write(
        &h2co_xyz,
        "4\nh2co\nC 0.0000000000 0.0000000000 -0.6083502449\nO 0.0000000000 0.0000000000 0.5737175020\nH 0.9324833891 0.0000000000 -1.1952051307\nH -0.9324833891 0.0000000000 -1.1952051307\n",
    )
    .unwrap();
    let mut app_vib = App::new();
    app_vib.open(&h2co_xyz);
    assert!(!app_vib.ensure_analyse_availability().1);
    app_vib.open(Path::new("tests/molcas-molpro/h2co_freq.molden"));
    assert_eq!(
        app_vib.props_win.attached_wf_path.as_deref(),
        Some(Path::new("tests/molcas-molpro/h2co_freq.molden"))
    );
    assert!(
        app_vib.ensure_analyse_availability().1,
        "Analyse -> Vibrational Frequencies must check attached Molden fallback"
    );
    app_vib.toggle_vibrations();
    assert!(app_vib.vib_win.want);
    assert_eq!(app_vib.vib.vibrations.as_ref().unwrap().modes.len(), 6);

    // 4. Opening Properties must reuse already-loaded self.fields.wavefunction without reparsing [GTO]/[MO] from disk
    let reuse_molden = tmp.join("reuse_wf.molden");
    std::fs::copy("tests/molcas-molpro/h2co_can.molden", &reuse_molden).unwrap();
    let mut app_reuse = App::new();
    app_reuse.open(&reuse_molden);
    assert_eq!(app_reuse.fields.wavefunction.as_ref().unwrap().nbf, 40);
    // Replace disk file with a 1-BF Molden stub before opening Properties:
    // if Properties reuses self.fields.wavefunction, n_basis remains 40 instead of reparsing 1 BF from disk!
    std::fs::write(
        &reuse_molden,
        "[Molden Format]\n[Molpro variables]\n_PROGRAM=RHF-SCF\n_ENERGY=-113.87554428\n[Atoms] Angs\nC 1 6 0.0 0.0 -0.62\n[GTO]\n1 0\ns 1 1.0\n1.0 1.0\n\n[MO]\nSym= 1a\nEne= -0.5\nSpin= Alpha\nOccup= 2.0\n1 1.0\n",
    )
    .unwrap();
    app_reuse.toggle_properties_window();
    assert_eq!(
        app_reuse.props_win.data.as_ref().unwrap().n_basis,
        Some(40),
        "Properties must reuse loaded self.fields.wavefunction rather than reparsing Molden basis from disk"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

fn wait_for_job(app: &mut App) -> Option<String> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(180);
    while app.fields.active_job.is_some() {
        if let Some(msg) = app.fields.poll_job(app.mol.origin) {
            app.fields.flush_surface_builds();
            return Some(msg);
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for background surface job"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    app.fields.flush_surface_builds();
    None
}

#[test]
fn density_request_completes_on_cpu_when_compute_slot_unavailable() {
    use crate::app::compute_slot::ComputeSlot;
    use crate::app::fields::DensityOption;
    use crate::chem::orbital_eval::GridQuality;

    let mut app = App::new();
    let wf = synthetic_esp_test_wavefunction();
    app.mol.atoms = wf.atoms.clone();
    app.fields.set_wavefunction(wf);
    app.fields.grid_quality = GridQuality::Coarse;
    app.fields.compute = ComputeSlot::new_unavailable("test");

    assert!(app.fields.request_density(DensityOption::Matrix(0), false, app.mol.origin));
    let msg = wait_for_job(&mut app).expect("density job should finish on CPU");
    assert!(msg.starts_with("Computed "), "unexpected status: {msg}");
    assert_eq!(app.fields.grids.len(), 1);
    assert_eq!(app.fields.surfaces.len(), 1);

    let (_, _, _, _, info_lines) = app.info_box();
    assert!(
        info_lines.iter().any(|l| l.starts_with("Compute:")),
        "Info box must report Compute status line: {info_lines:?}"
    );
}

#[test]
fn cache_hit_shares_voxel_buffer() {
    use crate::app::compute_slot::ComputeSlot;
    use crate::app::fields::DensityOption;
    use crate::chem::orbital_eval::GridQuality;
    use std::sync::Arc;

    let mut app = App::new();
    let wf = synthetic_esp_test_wavefunction();
    app.mol.atoms = wf.atoms.clone();
    app.fields.set_wavefunction(wf);
    app.fields.grid_quality = GridQuality::Coarse;
    app.fields.compute = ComputeSlot::new_unavailable("test");
    let wf_gen = app.fields.wf_gen;
    let dens_key = "dens:mat:0:Coarse";

    // 1. Compute density (populates grids[0] and grid_cache with the same Arc<ScalarGrid>).
    assert!(app.fields.request_density(DensityOption::Matrix(0), false, app.mol.origin));
    let msg = wait_for_job(&mut app).expect("density job should finish");
    assert!(msg.starts_with("Computed "), "unexpected status: {msg}");
    let dens_idx = app.fields.selected_field.expect("density field index");
    let dens_arc: Arc<ScalarGrid> = Arc::clone(&app.fields.grids[dens_idx]);
    let dens_ptr = dens_arc.data.as_ptr();
    let cached_before = app
        .fields
        .cache_get(wf_gen, dens_key)
        .expect("density entry must be cached");
    assert!(Arc::ptr_eq(&dens_arc, &cached_before));
    assert_eq!(cached_before.data.as_ptr(), dens_ptr);

    // 2. Switch to and compute a second field (MO 1).
    assert!(app.fields.request_orbital(0, false, app.mol.origin));
    let msg2 = wait_for_job(&mut app).expect("orbital job should finish");
    assert!(msg2.starts_with("Computed "), "unexpected status: {msg2}");
    let orb_idx = app.fields.selected_field.expect("orbital field index");
    assert_ne!(orb_idx, dens_idx);

    // 3. Switch back to density via cache hit (replaces existing slot without cloning).
    assert!(app.fields.request_density(DensityOption::Matrix(0), false, app.mol.origin));
    assert!(app.fields.active_job.is_none(), "expected synchronous cache hit");
    let hit_idx = app.fields.selected_field.expect("selected density after cache hit");
    assert_eq!(hit_idx, dens_idx);
    assert!(Arc::ptr_eq(&app.fields.grids[hit_idx], &dens_arc));
    assert_eq!(app.fields.grids[hit_idx].data.as_ptr(), dens_ptr);
    let cached_after = app
        .fields
        .cache_get(wf_gen, dens_key)
        .expect("density entry must remain cached");
    assert!(Arc::ptr_eq(&app.fields.grids[hit_idx], &cached_after));

    // 4. Remove the grid slot and reinstall strictly from cache: buffer pointer stays identical.
    assert!(app.fields.remove_field(hit_idx).is_some());
    assert!(app.fields.request_density(DensityOption::Matrix(0), false, app.mol.origin));
    assert!(app.fields.active_job.is_none(), "expected synchronous cache hit after remove");
    let reinstall_idx = app.fields.selected_field.expect("reinstalled density field index");
    assert!(Arc::ptr_eq(&app.fields.grids[reinstall_idx], &dens_arc));
    assert_eq!(app.fields.grids[reinstall_idx].data.as_ptr(), dens_ptr);
    let cached_reinstall = app
        .fields
        .cache_get(wf_gen, dens_key)
        .expect("density entry must remain cached after reinstall");
    assert!(Arc::ptr_eq(&app.fields.grids[reinstall_idx], &cached_reinstall));
}

fn synthetic_esp_test_wavefunction() -> crate::chem::basis::Wavefunction {
    use crate::chem::basis::{
        DensityMatrix, Orbital, OrbitalOccupationKind, Shell, ShellConvention, Spin, Wavefunction,
    };
    use crate::chem::Atom;

    let centers = [[0.0, 0.0, 0.0], [1.8, 0.4, -0.3], [-1.2, 1.4, 0.6]];
    let shells = vec![
        Shell::new(centers[0], 0, true, ShellConvention::Fchk, vec![2.5, 0.6], &[0.4, 0.7], true, true),
        Shell::new(centers[0], 1, true, ShellConvention::Fchk, vec![1.1, 0.35], &[0.5, 0.6], true, true),
        Shell::new(centers[0], 2, true, ShellConvention::Fchk, vec![0.8], &[1.0], true, true),
        Shell::new(centers[1], 0, true, ShellConvention::Fchk, vec![1.8, 0.5], &[0.45, 0.65], true, true),
        Shell::new(centers[1], 4, true, ShellConvention::Fchk, vec![0.95], &[1.0], true, true),
        Shell::new(centers[2], 5, true, ShellConvention::Fchk, vec![1.05], &[1.0], true, true),
    ];
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mut coefs = vec![0.0_f64; nbf];
    for (i, slot) in coefs.iter_mut().enumerate() {
        *slot = if i % 3 == 0 { 0.2 } else { 0.08 };
    }
    let mut wf = Wavefunction {
        atoms: vec![
            Atom { s: "C".into(), p: [0.0, 0.0, 0.0] },
            Atom { s: "O".into(), p: [(1.8 * BOHR_TO_ANG) as f32, (0.4 * BOHR_TO_ANG) as f32, (-0.3 * BOHR_TO_ANG) as f32] },
            Atom { s: "N".into(), p: [(-1.2 * BOHR_TO_ANG) as f32, (1.4 * BOHR_TO_ANG) as f32, (0.6 * BOHR_TO_ANG) as f32] },
        ],
        coords_bohr: centers.to_vec(),
        nuclear_charges: vec![6.0, 8.0, 7.0],
        shells,
        nbf,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vec![Orbital {
            index_1based: 1,
            energy_eh: -0.5,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: String::new(),
            coefs,
        }],
        densities: Vec::new(),
    };
    let lower_tri = wf.density_from_orbitals(false);
    wf.densities.push(DensityMatrix {
        label: "Total SCF Density".into(),
        lower_tri,
        is_spin: false,
    });
    wf
}

fn attach_synthetic_sphere_surface(app: &mut App) {
    let n = 22usize;
    let step = 0.35_f64;
    let half = (n as f64 - 1.0) * 0.5 * step;
    let r2_ref = 2.4_f64 * 2.4_f64;
    let mut data = Vec::with_capacity(n * n * n);
    for i in 0..n {
        let x = -half + i as f64 * step;
        for j in 0..n {
            let y = -half + j as f64 * step;
            for k in 0..n {
                let z = -half + k as f64 * step;
                data.push((r2_ref - (x * x + y * y + z * z)) as f32);
            }
        }
    }
    let grid = ScalarGrid::new(
        [-half, -half, -half],
        [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        [n, n, n],
        data,
        FieldKind::Density,
        "synth_sphere".into(),
        false,
    );
    app.fields.add_grids(vec![grid]);
    let si = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .expect("sphere surface");
    app.fields.flush_surface_builds();
    assert!(app.fields.surfaces[si].meshes[0].pos.len() > 500);
}

fn sample_esp_job_progress(app: &mut App, also_grid: bool) -> (Vec<u32>, String) {
    use std::sync::atomic::Ordering;

    assert!(app.fields.request_computed_esp(0, also_grid, app.mol.origin));
    let progress = app
        .fields
        .active_job
        .as_ref()
        .expect("ESP job should be spawned")
        .ctrl
        .progress
        .clone();
    let mut samples = vec![progress.load(Ordering::Relaxed)];
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(180);
    let msg = loop {
        samples.push(progress.load(Ordering::Relaxed));
        if let Some(m) = app.fields.poll_job(app.mol.origin) {
            samples.push(progress.load(Ordering::Relaxed));
            break m;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for ESP job"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    for pair in samples.windows(2) {
        assert!(
            pair[1] >= pair[0],
            "ESP progress regressed from {} to {} (samples={samples:?})",
            pair[0],
            pair[1]
        );
    }
    assert_eq!(
        samples.last().copied(),
        Some(1000),
        "ESP progress should finish at 1000 (samples={samples:?})"
    );
    (samples, msg)
}

#[test]
fn esp_progress_is_monotonic_and_evaluator_reused() {
    use crate::app::compute_slot::ComputeSlot;
    use crate::app::fields::ESP_EVAL_BUILDS;
    use crate::chem::orbital_eval::GridQuality;
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    let mut app = App::new();
    app.fields.compute = ComputeSlot::new_unavailable("test");
    app.fields.grid_quality = GridQuality::Coarse;
    app.fields.set_wavefunction(synthetic_esp_test_wavefunction());
    attach_synthetic_sphere_surface(&mut app);

    let global_before = ESP_EVAL_BUILDS.load(Ordering::Relaxed);
    let local_before = app.fields.esp_eval_builds.load(Ordering::Relaxed);

    // Job 1 (CPU, vertices only): builds evaluator once and caches it.
    let (_s1, msg1) = sample_esp_job_progress(&mut app, false);
    assert!(msg1.contains("ESP"), "unexpected message: {msg1}");
    assert_eq!(
        app.fields.esp_eval_builds.load(Ordering::Relaxed) - local_before,
        1,
        "first ESP job must build evaluator once"
    );
    assert!(
        ESP_EVAL_BUILDS.load(Ordering::Relaxed) > global_before,
        "global ESP_EVAL_BUILDS counter must increment on build"
    );
    let cached1 = Arc::clone(
        &app.fields
            .esp_eval_cache
            .as_ref()
            .expect("esp_eval_cache populated after job 1")
            .2,
    );

    // Job 2 (CPU, vertices only): reuses cached evaluator with 0 builds.
    let before_j2 = app.fields.esp_eval_builds.load(Ordering::Relaxed);
    let (_s2, _msg2) = sample_esp_job_progress(&mut app, false);
    assert_eq!(
        app.fields.esp_eval_builds.load(Ordering::Relaxed) - before_j2,
        0,
        "second ESP job must reuse cached evaluator"
    );
    let cached2 = &app
        .fields
        .esp_eval_cache
        .as_ref()
        .expect("esp_eval_cache preserved after job 2")
        .2;
    assert!(Arc::ptr_eq(&cached1, cached2));

    // Job 3 (CPU, vertices + grid): still reuses cached evaluator and never regresses across grid phase.
    let before_j3 = app.fields.esp_eval_builds.load(Ordering::Relaxed);
    let (_s3, _msg3) = sample_esp_job_progress(&mut app, true);
    assert_eq!(
        app.fields.esp_eval_builds.load(Ordering::Relaxed) - before_j3,
        0,
        "also_grid ESP job must reuse cached evaluator"
    );

    // set_wavefunction clears cache; next job rebuilds once.
    app.fields.set_wavefunction(synthetic_esp_test_wavefunction());
    assert!(
        app.fields.esp_eval_cache.is_none(),
        "set_wavefunction must clear esp_eval_cache"
    );
    let before_j4 = app.fields.esp_eval_builds.load(Ordering::Relaxed);
    let (_s4, _msg4) = sample_esp_job_progress(&mut app, false);
    assert_eq!(
        app.fields.esp_eval_builds.load(Ordering::Relaxed) - before_j4,
        1,
        "ESP job after set_wavefunction must rebuild evaluator"
    );

    // clear clears cache.
    app.fields.clear();
    assert!(
        app.fields.esp_eval_cache.is_none(),
        "clear must clear esp_eval_cache"
    );

    // GPU path (runs when a hardware adapter exists or CMDVIEW_ALLOW_SOFTWARE_GPU=1).
    #[cfg(feature = "gpu")]
    if let Ok(dev) = crate::gpu::compute::device::ComputeDevice::open_headless(
        crate::app::settings::env_allow_software_gpu(),
    ) {
        let mut gpu_app = App::new();
        gpu_app.fields.grid_quality = GridQuality::Coarse;
        gpu_app.fields.compute.set_ready_next_gen(dev);
        gpu_app
            .fields
            .set_wavefunction(synthetic_esp_test_wavefunction());
        attach_synthetic_sphere_surface(&mut gpu_app);

        let g0 = gpu_app.fields.esp_eval_builds.load(Ordering::Relaxed);
        let (_gs1, _) = sample_esp_job_progress(&mut gpu_app, false);
        assert_eq!(gpu_app.fields.esp_eval_builds.load(Ordering::Relaxed) - g0, 1);
        let g_cached1 = Arc::clone(&gpu_app.fields.esp_eval_cache.as_ref().unwrap().2);

        let g1 = gpu_app.fields.esp_eval_builds.load(Ordering::Relaxed);
        let (_gs2, _) = sample_esp_job_progress(&mut gpu_app, false);
        assert_eq!(gpu_app.fields.esp_eval_builds.load(Ordering::Relaxed) - g1, 0);
        assert!(Arc::ptr_eq(
            &g_cached1,
            &gpu_app.fields.esp_eval_cache.as_ref().unwrap().2
        ));

        let g2 = gpu_app.fields.esp_eval_builds.load(Ordering::Relaxed);
        let (_gs3, _) = sample_esp_job_progress(&mut gpu_app, true);
        assert_eq!(gpu_app.fields.esp_eval_builds.load(Ordering::Relaxed) - g2, 0);
    }
}

fn synthetic_slow_density_wavefunction() -> crate::chem::basis::Wavefunction {
    use crate::chem::basis::{
        DensityMatrix, Orbital, OrbitalOccupationKind, Shell, ShellConvention, Spin, Wavefunction,
    };
    use crate::chem::Atom;

    // 6-atom cluster with 18 shells (~60 basis functions) so Fine CPU density evaluation stays
    // mid-slab well past 50 ms even on fast multi-core CPUs while finishing in a few seconds.
    let centers = [
        [0.0, 0.0, 0.0],
        [2.2, 0.3, -0.2],
        [-2.0, 1.1, 0.4],
        [0.5, -2.3, 0.9],
        [-0.8, 0.6, -2.4],
        [1.4, 2.0, 1.6],
    ];
    let symbols = ["C", "O", "N", "C", "O", "N"];
    let charges = [6.0, 8.0, 7.0, 6.0, 8.0, 7.0];
    let mut atoms = Vec::with_capacity(centers.len());
    let mut shells = Vec::with_capacity(centers.len() * 3);
    for (i, &c) in centers.iter().enumerate() {
        atoms.push(Atom {
            s: symbols[i].into(),
            p: [
                (c[0] * BOHR_TO_ANG) as f32,
                (c[1] * BOHR_TO_ANG) as f32,
                (c[2] * BOHR_TO_ANG) as f32,
            ],
        });
        shells.push(Shell::new(
            c,
            0,
            true,
            ShellConvention::Fchk,
            vec![2.6, 0.65, 0.22],
            &[0.35, 0.55, 0.3],
            true,
            true,
        ));
        shells.push(Shell::new(
            c,
            1,
            true,
            ShellConvention::Fchk,
            vec![1.2, 0.38],
            &[0.5, 0.6],
            true,
            true,
        ));
        shells.push(Shell::new(
            c,
            2,
            true,
            ShellConvention::Fchk,
            vec![0.75],
            &[1.0],
            true,
            true,
        ));
    }
    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    let mut coefs_a = vec![0.0_f64; nbf];
    let mut coefs_b = vec![0.0_f64; nbf];
    for i in 0..nbf {
        coefs_a[i] = if i % 2 == 0 { 0.08 } else { 0.04 };
        coefs_b[i] = if i % 3 == 0 { 0.09 } else { -0.03 };
    }
    let mut wf = Wavefunction {
        atoms,
        coords_bohr: centers.to_vec(),
        nuclear_charges: charges.to_vec(),
        shells,
        nbf,
        n_alpha: 1,
        n_beta: 1,
        unrestricted: false,
        occ_kind: OrbitalOccupationKind::TotalElectron,
        orbitals: vec![Orbital {
            index_1based: 1,
            energy_eh: -0.5,
            occ: 2.0,
            spin: Spin::Alpha,
            sym: String::new(),
            coefs: coefs_a.clone(),
        }],
        densities: Vec::new(),
    };
    let tri_a = wf.density_from_orbitals(false);
    wf.orbitals[0].coefs = coefs_b;
    let tri_b = wf.density_from_orbitals(false);
    wf.orbitals[0].coefs = coefs_a;
    wf.densities.push(DensityMatrix {
        label: "First Density".into(),
        lower_tri: tri_a,
        is_spin: false,
    });
    wf.densities.push(DensityMatrix {
        label: "Second Density".into(),
        lower_tri: tri_b,
        is_spin: false,
    });
    wf
}

#[test]
fn cancelled_job_is_joined_before_successor_runs() {
    use crate::app::compute_slot::ComputeSlot;
    use crate::app::fields::{DensityOption, ACTIVE_POOLS};
    use crate::chem::orbital_eval::GridQuality;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    let mut app = App::new();
    let wf = synthetic_slow_density_wavefunction();
    app.mol.atoms = wf.atoms.clone();
    app.fields.set_wavefunction(wf);
    app.fields.grid_quality = GridQuality::Fine;
    app.fields.compute = ComputeSlot::new_unavailable("cpu");

    assert!(app.fields.request_density(DensityOption::Matrix(0), false, app.mol.origin));
    let wait_start = Instant::now();
    while app.fields.active_pools.load(Ordering::SeqCst) == 0 {
        assert!(
            wait_start.elapsed() < Duration::from_secs(5),
            "first CPU density job never entered evaluator pool"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        ACTIVE_POOLS.load(Ordering::SeqCst) >= 1,
        "global ACTIVE_POOLS must reflect active evaluator pool"
    );

    std::thread::sleep(Duration::from_millis(50));
    assert!(
        app.fields.active_job.is_some()
            && app.fields.active_pools.load(Ordering::SeqCst) == 1
            && app.fields.poll_job(app.mol.origin).is_none(),
        "first Fine CPU density job must still be mid-slab at 50 ms"
    );

    // Start second Fine CPU density job; successor must join predecessor before entering pool.
    assert!(app.fields.request_density(DensityOption::Matrix(1), false, app.mol.origin));
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut final_msg = None;
    while app.fields.active_job.is_some() {
        assert!(
            app.fields.active_pools.load(Ordering::SeqCst) <= 1,
            "overlapping evaluator pools detected on FieldState"
        );
        if let Some(msg) = app.fields.poll_job(app.mol.origin) {
            final_msg = Some(msg);
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for second density job");
        std::thread::sleep(Duration::from_millis(1));
    }

    assert_eq!(final_msg.as_deref(), Some("Computed Second Density"));
    assert_eq!(
        app.fields.max_active_pools.load(Ordering::SeqCst),
        1,
        "predecessor job must be joined before successor enters compute pool"
    );
    assert_eq!(app.fields.active_pools.load(Ordering::SeqCst), 0);
    assert_eq!(app.fields.grids.len(), 1);
    assert_eq!(app.fields.grids[0].label, "Second Density");
    let wf_gen = app.fields.wf_gen;
    assert!(
        app.fields.cache_get(wf_gen, "dens:mat:0:Fine").is_none(),
        "cancelled first job result must never be cached or installed"
    );
    for h in app.fields.retiring.drain(..) {
        let _ = h.join();
    }
}

#[test]
fn ui_thread_never_joins() {
    use crate::app::compute_slot::ComputeSlot;
    use crate::app::fields::DensityOption;
    use crate::chem::orbital_eval::GridQuality;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    let mut app = App::new();
    let wf = synthetic_slow_density_wavefunction();
    app.mol.atoms = wf.atoms.clone();
    app.fields.set_wavefunction(wf);
    app.fields.grid_quality = GridQuality::Fine;
    app.fields.compute = ComputeSlot::new_unavailable("cpu");

    assert!(app.fields.request_density(DensityOption::Matrix(0), false, app.mol.origin));
    let wait_start = Instant::now();
    while app.fields.active_pools.load(Ordering::SeqCst) == 0 {
        assert!(
            wait_start.elapsed() < Duration::from_secs(5),
            "CPU density job never entered evaluator pool"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        app.fields.active_pools.load(Ordering::SeqCst),
        1,
        "worker must be mid-slab before cancel_job"
    );

    let t0 = Instant::now();
    app.fields.cancel_job();
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_millis(5),
        "cancel_job blocked UI thread for {elapsed:?} (expected < 5 ms)"
    );
    assert!(app.fields.active_job.is_none());
    assert!(
        !app.fields.retiring.is_empty(),
        "cancelled worker handle must be moved to retiring instead of dropped"
    );

    // Clean up worker thread after verifying cancel_job did not join on the UI thread.
    for h in app.fields.retiring.drain(..) {
        let _ = h.join();
    }
    assert_eq!(app.fields.active_pools.load(Ordering::SeqCst), 0);
}

#[test]
fn auto_job_policy_respects_user_priority() {
    use crate::app::compute_slot::ComputeSlot;
    use crate::app::fields::{DensityOption, PendingAutoJob};
    use crate::chem::orbital_eval::GridQuality;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    let mut app = App::new();
    app.fields.compute = ComputeSlot::new_unavailable("cpu");
    app.fields.compute.set_force_ready(true);
    app.fields.grid_quality = GridQuality::Coarse;
    let wf = synthetic_slow_density_wavefunction();
    app.mol.atoms = wf.atoms.clone();
    app.fields.set_wavefunction(wf);
    attach_synthetic_sphere_surface(&mut app);

    // Switch to Fine for a reliably in-flight user job, queue an auto ESP job behind it.
    app.fields.grid_quality = GridQuality::Fine;
    assert!(app.fields.request_density(DensityOption::Matrix(0), true, app.mol.origin));
    let user_ctrl = app.fields.active_job.as_ref().unwrap().ctrl.clone();
    assert!(!app.fields.active_job.as_ref().unwrap().auto);

    // Auto job must NOT cancel user job; it queues in background_job.
    assert!(app.fields.request_computed_esp_auto(0, false, app.mol.origin));
    assert!(!user_ctrl.is_cancelled(), "auto job must never cancel a running user job");
    assert_eq!(
        app.fields.background_job,
        Some(PendingAutoJob {
            surf_idx: 0,
            also_grid: false,
            mol_origin_ang: app.mol.origin,
        })
    );

    // Removing an unrelated surface? Keep surface 0; verify remove_surface clears if same.
    // Here wait for user job to finish -> poll_job must automatically start the queued auto job.
    let deadline = Instant::now() + Duration::from_secs(60);
    let user_msg = loop {
        if let Some(m) = app.fields.poll_job(app.mol.origin) {
            break m;
        }
        assert!(Instant::now() < deadline, "timed out waiting for user job");
        std::thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(user_msg, "Computed First Density");
    assert!(
        app.fields.background_job.is_none(),
        "poll_job must consume background_job when starting it"
    );
    assert!(
        app.fields.active_job.as_ref().is_some_and(|j| j.auto),
        "queued auto ESP job must start automatically after user job completes"
    );

    // User request targeting the same surface cancels the running auto job and clears pending.
    let auto_ctrl = app.fields.active_job.as_ref().unwrap().ctrl.clone();
    assert!(app.fields.request_computed_esp(0, false, app.mol.origin));
    assert!(
        auto_ctrl.is_cancelled(),
        "user request must cancel a running auto job"
    );
    assert!(!app.fields.active_job.as_ref().unwrap().auto);
    let esp_msg = wait_for_job(&mut app).expect("user ESP job should finish");
    assert_eq!(esp_msg, "Mapped computed ESP onto surface");
    assert!(app.fields.surfaces[0].mapped_computed_esp);
    assert_eq!(app.fields.active_pools.load(Ordering::SeqCst), 0);
    assert_eq!(app.fields.max_active_pools.load(Ordering::SeqCst), 1);

    // Manually changing a surface's mapping clears pending auto ESP and cancels a running auto ESP
    // job for that surface (both mapping to None and mapping to a field).
    assert!(app.fields.request_computed_esp_auto(0, false, app.mol.origin));
    let surf0_id = app.fields.surfaces[0].id;
    let auto_ctrl_none = app.fields.active_job.as_ref().unwrap().ctrl.clone();
    assert_eq!(
        app.fields.active_job.as_ref().unwrap().auto_surface_id,
        Some(surf0_id)
    );
    app.fields.background_job = Some(PendingAutoJob {
        surf_idx: 0,
        also_grid: false,
        mol_origin_ang: app.mol.origin,
    });
    app.fields.set_surface_mapping(0, None, app.mol.origin);
    assert!(
        auto_ctrl_none.is_cancelled(),
        "set_surface_mapping(None) must cancel a running auto ESP job targeting the surface"
    );
    assert!(app.fields.active_job.is_none());
    assert!(
        app.fields.background_job.is_none(),
        "set_surface_mapping(None) must clear pending auto ESP for the surface"
    );

    assert!(app.fields.request_computed_esp_auto(0, false, app.mol.origin));
    let auto_ctrl_field = app.fields.active_job.as_ref().unwrap().ctrl.clone();
    app.fields.background_job = Some(PendingAutoJob {
        surf_idx: 0,
        also_grid: false,
        mol_origin_ang: app.mol.origin,
    });
    app.fields.set_surface_mapping(0, Some(0), app.mol.origin);
    assert!(
        auto_ctrl_field.is_cancelled(),
        "set_surface_mapping(Some) must cancel a running auto ESP job targeting the surface"
    );
    assert!(app.fields.active_job.is_none());
    assert!(app.fields.background_job.is_none());

    // Cache-hit user requests (density, orbital, density-diff) must cancel an in-flight user job
    // so the superseded job can never finish later and overwrite the cached selection.
    // Reset wavefunction so Matrix(0) is uncached and stays in-flight on Fine quality.
    app.fields
        .set_wavefunction(synthetic_slow_density_wavefunction());
    let wf_gen = app.fields.wf_gen;
    let cached_grid = |label: &str| {
        std::sync::Arc::new(
            ScalarGrid::new(
                [-1.0, -1.0, -1.0],
                [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
                [5, 5, 5],
                vec![0.1; 125],
                FieldKind::Density,
                label.into(),
                false,
            )
            .with_wf_gen(Some(wf_gen)),
        )
    };
    app.fields
        .cache_put(wf_gen, "dens:mat:1:Fine".into(), cached_grid("Cached Dens 1"));
    app.fields
        .cache_put(wf_gen, "mo:0:Fine".into(), cached_grid("Cached MO 1"));
    app.fields
        .cache_put(wf_gen, "dens:diff:0:1:Fine".into(), cached_grid("Cached Diff"));

    for (kind, expected_lbl) in [
        ("density", "Cached Dens 1"),
        ("orbital", "Cached MO 1"),
        ("diff", "Cached Diff"),
    ] {
        assert!(app.fields.request_density(DensityOption::Matrix(0), false, app.mol.origin));
        assert!(
            app.fields.active_job.is_some(),
            "expected uncached slow user job for {kind} iteration"
        );
        let wait_start = Instant::now();
        while app.fields.active_pools.load(Ordering::SeqCst) == 0 {
            assert!(wait_start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        let inflight_ctrl = app.fields.active_job.as_ref().unwrap().ctrl.clone();
        assert!(!app.fields.active_job.as_ref().unwrap().auto);
        let ok = match kind {
            "density" => app.fields.request_density(DensityOption::Matrix(1), false, app.mol.origin),
            "orbital" => app.fields.request_orbital(0, false, app.mol.origin),
            _ => app.fields.request_density_matrix_diff(0, 1, app.mol.origin),
        };
        assert!(ok, "{kind} cache-hit request should succeed");
        assert!(
            inflight_ctrl.is_cancelled(),
            "{kind} cache-hit must cancel in-flight user job"
        );
        assert!(app.fields.active_job.is_none());
        let sel = app.fields.selected_field.expect("selected cached field");
        assert_eq!(app.fields.grids[sel].label, expected_lbl);
        assert!(app.fields.poll_job(app.mol.origin).is_none());
    }

    // Verify remove_surface cancels a running auto ESP job for the removed surface and
    // remaps/clears background_job cleanly.
    app.fields.flush_surface_builds();
    assert!(app.fields.request_computed_esp_auto(0, false, app.mol.origin));
    let auto_ctrl_rm = app.fields.active_job.as_ref().unwrap().ctrl.clone();
    app.fields.remove_surface(0);
    assert!(
        auto_ctrl_rm.is_cancelled(),
        "remove_surface must cancel a running auto ESP job targeting the removed surface"
    );
    assert!(app.fields.active_job.is_none());

    // Ensure 2 surfaces exist before testing remove_surface remapping (1 -> 0) and clearing (0 -> None).
    let fi_remap = app.fields.add_grids(vec![(*cached_grid("Remap Field")).clone()]).start;
    app.fields
        .create_surface_for_field(fi_remap, app.mol.origin)
        .expect("remap surface");
    assert_eq!(app.fields.surfaces.len(), 2);

    app.fields.background_job = Some(PendingAutoJob {
        surf_idx: 1,
        also_grid: false,
        mol_origin_ang: app.mol.origin,
    });
    app.fields.remove_surface(0);
    assert_eq!(
        app.fields.background_job,
        Some(PendingAutoJob {
            surf_idx: 0,
            also_grid: false,
            mol_origin_ang: app.mol.origin,
        })
    );
    app.fields.remove_surface(0);
    assert!(app.fields.background_job.is_none());

    // Verify remove_field cancels a running auto ESP job targeting a surface extracted from that field.
    let fi_tmp = app.fields.add_grids(vec![(*cached_grid("Tmp Field")).clone()]).start;
    let si_tmp = app
        .fields
        .create_surface_for_field(fi_tmp, app.mol.origin)
        .expect("tmp surface");
    app.fields.flush_surface_builds();
    assert!(app.fields.request_computed_esp_auto(si_tmp, false, app.mol.origin));
    let auto_ctrl_rf = app.fields.active_job.as_ref().unwrap().ctrl.clone();
    assert!(app.fields.remove_field(fi_tmp).is_some());
    assert!(
        auto_ctrl_rf.is_cancelled(),
        "remove_field must cancel a running auto ESP job targeting a removed surface"
    );
    assert!(app.fields.active_job.is_none());

    app.fields.background_job = Some(PendingAutoJob {
        surf_idx: 0,
        also_grid: false,
        mol_origin_ang: app.mol.origin,
    });
    app.fields.clear();
    assert!(app.fields.background_job.is_none());
    for h in app.fields.retiring.drain(..) {
        let _ = h.join();
    }
}

fn synthetic_builder_sphere_grid(n: usize) -> std::sync::Arc<ScalarGrid> {
    let step = 6.0 / (n.saturating_sub(1).max(1) as f64);
    let half = (n as f64 - 1.0) * 0.5 * step;
    let mut data = Vec::with_capacity(n * n * n);
    for i in 0..n {
        let x = -half + i as f64 * step;
        for j in 0..n {
            let y = -half + j as f64 * step;
            for k in 0..n {
                let z = -half + k as f64 * step;
                let r2 = x * x + y * y + z * z;
                data.push((-0.25 * r2 as f32).exp());
            }
        }
    }
    std::sync::Arc::new(ScalarGrid::new(
        [-half, -half, -half],
        [[step, 0.0, 0.0], [0.0, step, 0.0], [0.0, 0.0, step]],
        [n, n, n],
        data,
        FieldKind::Density,
        "synth_builder_sphere".into(),
        false,
    ))
}

#[test]
fn surface_build_latest_wins_off_ui_thread() {
    use crate::app::surface_build::{SurfaceBuildRequest, SurfaceBuilder};

    let grid = synthetic_builder_sphere_grid(24);
    let mut builder = SurfaceBuilder::new();
    assert_eq!(builder.in_flight(), 0);
    assert_eq!(builder.queued(), 0);

    for (build_gen, iso) in [(1u64, 0.10f32), (2, 0.20), (3, 0.35)] {
        builder.request(SurfaceBuildRequest {
            build_gen,
            surf_idx: 0,
            surface_id: 0,
            grid: std::sync::Arc::clone(&grid),
            iso: Some(iso),
            lobe_mode: LobeMode::PositiveOnly,
            mapped: None,
            map_auto: false,
            mol_origin_ang: [0.0; 3],
        });
    }

    let results = builder.flush();
    assert_eq!(results.len(), 1, "only latest generation should be returned");
    let res = &results[0];
    assert_eq!(res.build_gen, 3, "expected gen 3 to win, got {}", res.build_gen);
    assert_eq!(res.surf_idx, 0);
    assert!((res.iso - 0.35).abs() < 1e-6);
    assert!(!res.meshes.is_empty(), "extracted mesh should be non-empty");
    assert_ne!(
        res.worker_thread_id,
        std::thread::current().id(),
        "surface build must run off the caller/UI thread"
    );

    // Also confirm `iso == None` runs `suggest_isovalue` on the worker thread and surface deletion
    // never installs a cancelled surface's result onto a shifted neighbor.
    let mut app = App::new();
    let g0 = (*grid).clone();
    let g1 = (*grid).clone();
    let expected_iso = g0.suggest_isovalue().iso;
    app.fields.add_grids(vec![g0, g1]);
    let s0 = app.fields.create_surface_for_field(0, app.mol.origin).unwrap();
    let s1 = app.fields.create_surface_for_field(1, app.mol.origin).unwrap();
    assert_eq!((s0, s1), (0, 1));
    let surviving_id = app.fields.surfaces[1].id;
    app.fields.surfaces[1].iso = 0.42;
    app.fields.rebuild_surface(1, app.mol.origin);
    app.fields.remove_surface(0);
    app.fields.flush_surface_builds();
    assert_eq!(app.fields.surfaces.len(), 1);
    assert_eq!(app.fields.surfaces[0].id, surviving_id);
    assert!((app.fields.surfaces[0].iso - 0.42).abs() < 1e-6);
    assert!(!app.fields.surfaces[0].meshes.is_empty());

    let s_auto = app.fields.create_surface_for_field(0, app.mol.origin).unwrap();
    app.fields.flush_surface_builds();
    assert!(
        (app.fields.surfaces[s_auto].iso - expected_iso).abs() < 1e-6,
        "worker auto-iso mismatch: got {}, expected {}",
        app.fields.surfaces[s_auto].iso,
        expected_iso
    );
    assert!(!app.fields.surfaces[s_auto].meshes.is_empty());

    // Regression: calling set_surface_mapping(None) while a mapped build sits completed-but-unpolled
    // must discard that stale result so m.val remains empty after polling/flushing.
    let mut map_app = App::new();
    let map_g0 = (*grid).clone();
    let map_g1 = (*grid).clone();
    map_app.fields.add_grids(vec![map_g0, map_g1]);
    let msi = map_app
        .fields
        .create_surface_for_field(0, map_app.mol.origin)
        .unwrap();
    map_app.fields.flush_surface_builds();
    map_app
        .fields
        .set_surface_mapping(msi, Some(1), map_app.mol.origin);
    map_app.fields.wait_surface_builder_idle();
    map_app.fields.set_surface_mapping(msi, None, map_app.mol.origin);
    map_app.fields.flush_surface_builds();
    assert!(map_app.fields.surfaces[msi].mapped_field.is_none());
    assert!(
        map_app.fields.surfaces[msi]
            .meshes
            .iter()
            .all(|m| m.val.is_empty()),
        "cleared mapping must not be overwritten by completed-but-unpolled mapped build"
    );

    // Regression: calling remove_field(mapped_idx) while a mapped build is pending must cancel
    // that mapped build so values from the deleted field never install.
    map_app
        .fields
        .set_surface_mapping(msi, Some(1), map_app.mol.origin);
    map_app.fields.wait_surface_builder_idle();
    assert!(map_app.fields.remove_field(1).is_some());
    map_app.fields.flush_surface_builds();
    assert_eq!(map_app.fields.surfaces.len(), 1);
    assert!(map_app.fields.surfaces[0].mapped_field.is_none());
    assert!(
        map_app.fields.surfaces[0]
            .meshes
            .iter()
            .all(|m| m.val.is_empty()),
        "deleted mapped field values must never install onto surviving surface"
    );

    // Regression: calling request_computed_esp immediately after create_surface_for_field (before
    // flush_surface_builds) defers ESP until the surface build installs fresh meshes and then runs
    // automatically.
    let mut esp_app = App::new();
    let wf = synthetic_esp_test_wavefunction();
    esp_app.mol.atoms = wf.atoms.clone();
    esp_app.fields.set_wavefunction(wf);
    esp_app.fields.grid_quality = crate::chem::orbital_eval::GridQuality::Coarse;
    esp_app.fields.compute = crate::app::compute_slot::ComputeSlot::new_unavailable("cpu");
    esp_app.fields.add_grids(vec![(*grid).clone()]);
    let esi = esp_app
        .fields
        .create_surface_for_field(0, esp_app.mol.origin)
        .unwrap();
    assert!(
        esp_app
            .fields
            .request_computed_esp(esi, false, esp_app.mol.origin)
    );
    if esp_app.fields.has_pending_surface_builds() {
        assert!(
            esp_app.fields.active_job.is_none(),
            "ESP requested while surface build is pending should defer until build installs"
        );
    }
    let esp_deadline = std::time::Instant::now() + std::time::Duration::from_secs(180);
    let mut esp_msg = None;
    while std::time::Instant::now() < esp_deadline {
        let _ = esp_app.fields.poll_surface_builds();
        if let Some(msg) = esp_app.fields.poll_job(esp_app.mol.origin) {
            esp_msg = Some(msg);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(esp_msg.as_deref(), Some("Mapped computed ESP onto surface"));
    assert!(esp_app.fields.surfaces[esi].mapped_computed_esp);
    assert!(
        !esp_app.fields.surfaces[esi].meshes.is_empty()
            && esp_app.fields.surfaces[esi]
                .meshes
                .iter()
                .all(|m| !m.pos.is_empty() && m.val.len() == m.pos.len()),
        "deferred ESP must populate vertex values on the freshly extracted surface meshes"
    );

    // Regression: locking iso while pending_auto_iso is active must not lock placeholder 0.02 or 0.0.
    let mut lock_app = App::new();
    lock_app.fields.add_grids(vec![(*grid).clone(), (*grid).clone()]);
    let _ = lock_app
        .fields
        .create_surface_for_field(0, lock_app.mol.origin)
        .unwrap();
    assert!(lock_app.fields.surfaces[0].iso > 0.0);
    lock_app.fields.set_iso_locked(true);
    let s_second = lock_app
        .fields
        .create_surface_for_field(1, lock_app.mol.origin)
        .unwrap();
    lock_app.fields.flush_surface_builds();
    assert!(
        (lock_app.fields.surfaces[s_second].iso - expected_iso).abs() < 1e-6,
        "new surface while only pending_auto_iso exists must auto-suggest rather than lock placeholder"
    );
    assert!(
        lock_app.fields.iso_lock_max_abs.is_some_and(|v| v > 0.0),
        "iso_lock_max_abs should initialize once pending_auto_iso resolves"
    );
    assert!(!lock_app.fields.is_auto_iso_pending(0));
    assert!(!lock_app.fields.is_auto_iso_pending(s_second));

    // Regression: starting a newer user job (request_orbital) after a deferred user
    // request_computed_esp must clear the stale deferred user ESP so surface 0's build finishing
    // never cancels the newer user job.
    let mut race_app = App::new();
    let wf = synthetic_esp_test_wavefunction();
    race_app.mol.atoms = wf.atoms.clone();
    race_app.fields.set_wavefunction(wf);
    race_app.fields.grid_quality = crate::chem::orbital_eval::GridQuality::Coarse;
    race_app.fields.compute = crate::app::compute_slot::ComputeSlot::new_unavailable("cpu");
    race_app.fields.add_grids(vec![(*grid).clone()]);
    let rsi = race_app
        .fields
        .create_surface_for_field(0, race_app.mol.origin)
        .unwrap();
    assert!(
        race_app
            .fields
            .request_computed_esp(rsi, false, race_app.mol.origin)
    );
    assert!(race_app.fields.request_orbital(0, false, race_app.mol.origin));
    let orb_ctrl = race_app.fields.active_job.as_ref().unwrap().ctrl.clone();
    let orb_label = race_app.fields.active_job.as_ref().unwrap().label.clone();
    race_app.fields.flush_surface_builds();
    assert!(
        !orb_ctrl.is_cancelled(),
        "stale deferred user ESP must not cancel a newer user orbital job when build finishes"
    );
    assert_eq!(
        race_app.fields.active_job.as_ref().map(|j| j.label.as_str()),
        Some(orb_label.as_str())
    );
    race_app.fields.clear();
    for h in race_app.fields.retiring.drain(..) {
        let _ = h.join();
    }
}

#[test]
fn concurrent_surface_requests_bounded() {
    use crate::app::surface_build::{SurfaceBuildRequest, SurfaceBuilder};

    let grid = synthetic_builder_sphere_grid(24);
    let mut builder = SurfaceBuilder::new();
    let mut expected_last = [(0u64, 0.0f32); 3];

    for i in 0..50usize {
        let surf_idx = i % 3;
        let build_gen = (i + 1) as u64;
        let iso = 0.05 + 0.01 * (i as f32);
        expected_last[surf_idx] = (build_gen, iso);
        builder.request(SurfaceBuildRequest {
            build_gen,
            surf_idx,
            surface_id: 0,
            grid: std::sync::Arc::clone(&grid),
            iso: Some(iso),
            lobe_mode: LobeMode::PositiveOnly,
            mapped: None,
            map_auto: false,
            mol_origin_ang: [0.0; 3],
        });
        let inflight = builder.in_flight();
        let queued = builder.queued();
        assert!(
            inflight <= 1,
            "expected in_flight() <= 1, got {inflight} at step {i}"
        );
        assert!(
            queued <= 3,
            "expected queued() <= 3, got {queued} at step {i}"
        );
    }

    let results = builder.flush();
    assert_eq!(builder.in_flight(), 0);
    assert_eq!(builder.queued(), 0);
    let mut installed = [None; 3];
    for res in results {
        assert_ne!(res.worker_thread_id, std::thread::current().id());
        installed[res.surf_idx] = Some((res.build_gen, res.iso));
    }
    for surf_idx in 0..3 {
        let (build_gen, iso) = installed[surf_idx].expect("surface should receive final result");
        let (exp_gen, exp_iso) = expected_last[surf_idx];
        assert_eq!(build_gen, exp_gen, "surface {surf_idx} gen mismatch");
        assert!(
            (iso - exp_iso).abs() < 1e-6,
            "surface {surf_idx} iso mismatch: got {iso}, expected {exp_iso}"
        );
    }
}

fn reference_sort_auto_map_range(
    meshes: &[crate::surface::SurfaceMesh],
    kind: FieldKind,
    native_ev: bool,
) -> Option<(f32, f32)> {
    let mut vals: Vec<f32> = Vec::new();
    for m in meshes {
        for &v in &m.val {
            if v.is_finite() {
                vals.push(v);
            }
        }
    }
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    let p05 = vals[((n as f64 * 0.05) as usize).min(n - 1)];
    let p95 = vals[((n as f64 * 0.95) as usize).min(n - 1)];
    let symmetric = !native_ev
        && (matches!(
            kind,
            FieldKind::Potential
                | FieldKind::SpinDensity
                | FieldKind::DensityDiff
                | FieldKind::Orbital
        ) || (p05 < 0.0 && p95 > 0.0));
    if symmetric {
        let m = p05.abs().max(p95.abs()).max(1e-4);
        Some((-m, m))
    } else if (p95 - p05).abs() < 1e-6 {
        Some((p05 - 1e-3, p95 + 1e-3))
    } else {
        Some((p05, p95))
    }
}

fn mesh_with_vals(vals: Vec<f32>) -> crate::surface::SurfaceMesh {
    crate::surface::SurfaceMesh {
        pos: Vec::new(),
        nrm: Vec::new(),
        val: vals,
        tri: Vec::new(),
        sign: 1,
    }
}

#[test]
fn auto_map_range_histogram_matches_sort() {
    use crate::app::surface_build::compute_auto_map_range;

    let n = 100_000usize;
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u01 = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 40) as u32) as f32 / (1u32 << 24) as f32
    };

    // 1. Skewed signed potential split across two meshes with non-finite values mixed in
    let mut v1 = Vec::with_capacity(n / 2 + 2);
    let mut v2 = Vec::with_capacity(n / 2 + 2);
    v1.push(f32::NAN);
    v2.push(f32::INFINITY);
    v2.push(f32::NEG_INFINITY);
    for i in 0..n {
        let u = next_u01();
        let val = (u - 0.35) * 2.4 + (u * u * u) * 1.1;
        if i % 2 == 0 {
            v1.push(val);
        } else {
            v2.push(val);
        }
    }
    let meshes_signed = vec![mesh_with_vals(v1), mesh_with_vals(v2)];
    let (min_s, max_s) = meshes_signed
        .iter()
        .flat_map(|m| m.val.iter().copied())
        .filter(|v| v.is_finite())
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    let tol_s = (max_s - min_s) / 4096.0 + 1e-6;
    for (kind, native_ev) in [
        (FieldKind::Potential, false),
        (FieldKind::Potential, true),
        (FieldKind::Other, false),
    ] {
        let (rmin, rmax) = reference_sort_auto_map_range(&meshes_signed, kind, native_ev).unwrap();
        let (gmin, gmax) = compute_auto_map_range(&meshes_signed, kind, native_ev).unwrap();
        assert!(
            (gmin - rmin).abs() <= tol_s && (gmax - rmax).abs() <= tol_s,
            "mismatch for ({kind:?}, native_ev={native_ev}): got=({gmin}, {gmax}), ref=({rmin}, {rmax}), tol={tol_s}"
        );
    }

    // 2. Positive-only asymmetric density
    let mut pos_vals = Vec::with_capacity(n);
    for _ in 0..n {
        let u = next_u01();
        pos_vals.push(0.02 + u * u * 3.5);
    }
    let meshes_pos = vec![mesh_with_vals(pos_vals)];
    let (min_p, max_p) = meshes_pos[0]
        .val
        .iter()
        .copied()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    let tol_p = (max_p - min_p) / 4096.0 + 1e-6;
    let (rmin, rmax) =
        reference_sort_auto_map_range(&meshes_pos, FieldKind::Density, false).unwrap();
    let (gmin, gmax) = compute_auto_map_range(&meshes_pos, FieldKind::Density, false).unwrap();
    assert!(
        (gmin - rmin).abs() <= tol_p && (gmax - rmax).abs() <= tol_p,
        "positive density mismatch: got=({gmin}, {gmax}), ref=({rmin}, {rmax}), tol={tol_p}"
    );

    // 3. Adversarial step cliff right at p05 boundary (5% at 0.0, 95% at 1.0)
    let mut cliff = vec![0.0f32; 5_000];
    cliff.resize(n, 1.0);
    let meshes_cliff = vec![mesh_with_vals(cliff)];
    let (rmin, rmax) =
        reference_sort_auto_map_range(&meshes_cliff, FieldKind::Other, false).unwrap();
    let (gmin, gmax) = compute_auto_map_range(&meshes_cliff, FieldKind::Other, false).unwrap();
    let tol_c = 1.0 / 4096.0 + 1e-6;
    assert!(
        (gmin - rmin).abs() <= tol_c && (gmax - rmax).abs() <= tol_c,
        "cliff mismatch: got=({gmin}, {gmax}), ref=({rmin}, {rmax}), tol={tol_c}"
    );

    // 4. Constant field and empty/non-finite fallbacks
    let meshes_const = vec![mesh_with_vals(vec![0.5; 256])];
    assert_eq!(
        compute_auto_map_range(&meshes_const, FieldKind::Other, false),
        reference_sort_auto_map_range(&meshes_const, FieldKind::Other, false)
    );
    assert_eq!(
        compute_auto_map_range(&meshes_const, FieldKind::Potential, false),
        reference_sort_auto_map_range(&meshes_const, FieldKind::Potential, false)
    );
    let meshes_empty = vec![mesh_with_vals(vec![f32::NAN, f32::INFINITY])];
    assert_eq!(compute_auto_map_range(&meshes_empty, FieldKind::Other, false), None);
    assert_eq!(compute_auto_map_range(&[], FieldKind::Other, false), None);
}

#[test]
fn auto_esp_waits_behind_user_job() {
    use crate::app::compute_slot::ComputeSlot;
    use crate::app::fields::PendingAutoJob;
    use crate::chem::orbital_eval::GridQuality;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    let mut app = App::new();
    let wf = synthetic_slow_density_wavefunction();
    app.mol.atoms = wf.atoms.clone();
    app.fields.set_wavefunction(wf);
    app.fields.compute = ComputeSlot::new_unavailable("test cpu fallback");
    app.fields.compute.set_force_ready(true);
    assert!(app.fields.compute.is_ready());
    assert!(
        app.fields.compute.wait_ready(Duration::from_millis(5)).is_none(),
        "force_ready must still route compute execution to CPU fallback"
    );

    attach_synthetic_sphere_surface(&mut app);
    // Mark surface 0 as already having computed ESP with a custom range.
    let saved_min = -0.042_f32;
    let saved_max = 0.042_f32;
    app.fields.surfaces[0].mapped_computed_esp = true;
    app.fields.surfaces[0].appearance.map_min = saved_min;
    app.fields.surfaces[0].appearance.map_max = saved_max;
    app.fields.surfaces[0].esp_stale = false;
    let surf0_id = app.fields.surfaces[0].id;

    // Start a slow user MO job on Fine quality (add_surface = true so surface 0 keeps its field).
    app.fields.grid_quality = GridQuality::Fine;
    assert!(app.fields.request_orbital(0, true, app.mol.origin));
    let wait_start = Instant::now();
    while app.fields.active_pools.load(Ordering::SeqCst) == 0 {
        assert!(wait_start.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(1));
    }
    let user_ctrl = app.fields.active_job.as_ref().unwrap().ctrl.clone();
    assert!(!app.fields.active_job.as_ref().unwrap().auto);

    // First iso change installs while the user MO job is running: auto ESP must wait behind it.
    let origin1 = [0.25_f32, -0.1, 0.05];
    app.fields.surfaces[0].iso = 0.35;
    app.fields.rebuild_surface(0, origin1);
    app.fields.flush_surface_builds();
    assert!(!user_ctrl.is_cancelled(), "auto ESP must never cancel a running user MO job");
    assert!(!app.fields.surfaces[0].mapped_computed_esp);
    assert!(!app.fields.surfaces[0].esp_stale);
    assert!(
        app.fields.surfaces[0].meshes.iter().all(|m| m.val.is_empty()),
        "freshly rebuilt surface meshes should start without stale vertex values"
    );
    assert_eq!(app.fields.surfaces[0].appearance.map_min, saved_min);
    assert_eq!(app.fields.surfaces[0].appearance.map_max, saved_max);
    assert_eq!(
        app.fields.background_job,
        Some(PendingAutoJob {
            surf_idx: 0,
            also_grid: false,
            mol_origin_ang: origin1,
        })
    );

    // Second consecutive iso change replaces the queued pending auto job with the latest origin.
    let origin2 = [-0.15_f32, 0.2, 0.1];
    app.fields.surfaces[0].iso = 0.55;
    app.fields.rebuild_surface(0, origin2);
    app.fields.flush_surface_builds();
    assert!(!user_ctrl.is_cancelled(), "second iso change must still not cancel user MO job");
    assert_eq!(
        app.fields.background_job,
        Some(PendingAutoJob {
            surf_idx: 0,
            also_grid: false,
            mol_origin_ang: origin2,
        })
    );

    // Wait for user MO job to complete; poll_job must consume background_job and launch auto ESP.
    let user_msg = wait_for_job(&mut app).expect("user MO job should complete");
    assert!(user_msg.starts_with("Computed MO 1"), "unexpected user msg: {user_msg}");
    assert!(app.fields.background_job.is_none());
    assert!(
        app.fields
            .active_job
            .as_ref()
            .is_some_and(|j| j.auto && j.auto_surface_id == Some(surf0_id)),
        "pending auto ESP must start immediately after user MO job completes"
    );

    let auto_msg = wait_for_job(&mut app).expect("auto ESP job should complete");
    assert_eq!(auto_msg, "Mapped computed ESP onto surface");
    assert!(app.fields.surfaces[0].mapped_computed_esp);
    assert!(!app.fields.surfaces[0].esp_stale);
    assert!(
        !app.fields.surfaces[0].meshes.is_empty()
            && app.fields.surfaces[0]
                .meshes
                .iter()
                .all(|m| !m.pos.is_empty() && m.val.len() == m.pos.len())
    );

    // Consecutive iso changes while an auto ESP job is already running (no user job) cancel the
    // stale auto job and start a fresh auto ESP job for the latest mesh.
    app.fields.surfaces[0].iso = 0.45;
    app.fields.rebuild_surface(0, origin2);
    app.fields.flush_surface_builds();
    let iso3_auto_ctrl = app.fields.active_job.as_ref().unwrap().ctrl.clone();
    assert!(app.fields.active_job.as_ref().unwrap().auto);
    app.fields.surfaces[0].iso = 0.65;
    app.fields.rebuild_surface(0, origin2);
    app.fields.flush_surface_builds();
    assert!(
        iso3_auto_ctrl.is_cancelled(),
        "second iso change must cancel stale running auto ESP job"
    );
    assert!(
        app.fields
            .active_job
            .as_ref()
            .is_some_and(|j| j.auto && j.auto_surface_id == Some(surf0_id)),
        "replacement auto ESP job must start immediately after cancelling stale auto job"
    );
    assert_eq!(
        wait_for_job(&mut app).as_deref(),
        Some("Mapped computed ESP onto surface")
    );
    assert!(app.fields.surfaces[0].mapped_computed_esp);

    // Cancelling surface 0's auto ESP job must NOT clobber an unrelated surface's user deferred ESP.
    let g_slow = (*synthetic_builder_sphere_grid(48)).clone();
    app.fields.add_grids(vec![g_slow]);
    let s1 = app
        .fields
        .create_surface_for_field(app.fields.grids.len() - 1, app.mol.origin)
        .expect("second surface");
    let surf1_id = app.fields.surfaces[s1].id;
    // Defer a user ESP request on surface 1 while surface 1's 48^3 build is pending.
    assert!(app.fields.request_computed_esp(s1, false, app.mol.origin));
    let s1_was_deferred = app.fields.has_pending_esp_after_build(surf1_id, false);
    assert!(
        s1_was_deferred,
        "48^3 surface build should still be pending so user ESP defers"
    );
    // Kick off auto ESP on surface 0 via iso change #3 (without flushing s1's build yet? flush s0 via separate check).
    // Note: flush_surface_builds would also install s1, so test auto-cancel directly via a queued auto job on s0:
    assert!(app.fields.request_computed_esp_auto(0, false, origin2));
    let stale_auto_ctrl = app.fields.active_job.as_ref().unwrap().ctrl.clone();
    assert!(app.fields.active_job.as_ref().unwrap().auto);
    assert!(app.fields.request_computed_esp_auto(0, false, origin2));
    assert!(stale_auto_ctrl.is_cancelled(), "stale auto job on surface 0 must be cancelled");
    assert!(
        app.fields.has_pending_esp_after_build(surf1_id, false),
        "cancelling surface 0's auto ESP job must NOT clobber surface 1's pending user ESP"
    );
    // Now flush s1's build; s1's deferred user ESP must take over active_job with auto == false.
    app.fields.flush_surface_builds();
    assert!(
        app.fields.active_job.as_ref().is_some_and(|j| !j.auto),
        "surface 1's deferred user ESP must start once s1's build installs"
    );
    let _ = wait_for_job(&mut app);
    assert!(
        app.fields.surfaces[s1].mapped_computed_esp,
        "surface 1's deferred user ESP must finish and map onto surface 1"
    );

    // Explicit clear operations (switch_surface_to_field, set_surface_mapping, set_wavefunction)
    // must reset esp_stale = false and never queue auto ESP on rebuild.
    // First verify an iso rebuild installing during an in-flight user (!auto) vertex-ESP job
    // on a Ready slot preserves ESP intent and queues background_job without cancelling the user job.
    app.fields.surfaces[0].mapped_computed_esp = false;
    app.fields.surfaces[0].esp_stale = false;
    let origin_u = [0.05_f32, -0.05, 0.12];
    assert!(app.fields.request_computed_esp(0, false, origin_u));
    let user_esp_ctrl = app.fields.active_job.as_ref().unwrap().ctrl.clone();
    assert!(!app.fields.active_job.as_ref().unwrap().auto);
    assert_eq!(
        app.fields.active_job.as_ref().unwrap().esp_surface_id,
        Some(surf0_id)
    );
    app.fields.surfaces[0].iso = 0.3;
    app.fields.rebuild_surface(0, origin_u);
    app.fields.flush_surface_builds();
    assert!(
        !user_esp_ctrl.is_cancelled(),
        "iso rebuild during user vertex-ESP job must never cancel the user job"
    );
    assert_eq!(
        app.fields.background_job,
        Some(PendingAutoJob {
            surf_idx: 0,
            also_grid: false,
            mol_origin_ang: origin_u,
        }),
        "iso rebuild during user vertex-ESP job on Ready slot must queue auto ESP behind it"
    );
    let _ = wait_for_job(&mut app);
    assert!(
        app.fields
            .active_job
            .as_ref()
            .is_some_and(|j| j.auto && j.auto_surface_id == Some(surf0_id)),
        "queued auto ESP must start after stale user vertex-ESP job finishes"
    );
    assert_eq!(
        wait_for_job(&mut app).as_deref(),
        Some("Mapped computed ESP onto surface")
    );
    assert!(app.fields.surfaces[0].mapped_computed_esp);
    assert!(!app.fields.surfaces[0].esp_stale);

    // If compute transitions Ready -> Unavailable while background_job waits behind a user job,
    // poll_job must NOT launch a CPU auto job and must mark the surface esp_stale = true.
    app.fields.grid_quality = GridQuality::Fine;
    assert!(app
        .fields
        .request_density(crate::app::fields::DensityOption::Matrix(0), true, app.mol.origin));
    let wait_loss = Instant::now();
    while app.fields.active_pools.load(Ordering::SeqCst) == 0 {
        assert!(wait_loss.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(1));
    }
    app.fields.surfaces[0].iso = 0.5;
    app.fields.rebuild_surface(0, origin_u);
    app.fields.flush_surface_builds();
    assert!(app.fields.background_job.is_some());
    assert!(!app.fields.surfaces[0].esp_stale);
    let rev_before = app.fields.surface_rev;
    app.fields.compute.set_force_ready(false);
    assert!(!app.fields.compute.is_ready());
    let loss_msg = wait_for_job(&mut app).expect("user density job should complete");
    assert_eq!(loss_msg, "Computed First Density");
    assert!(app.fields.background_job.is_none());
    assert!(
        app.fields.active_job.is_none(),
        "poll_job must not start an auto CPU ESP job after slot becomes Unavailable"
    );
    assert!(app.fields.surfaces[0].esp_stale);
    assert!(!app.fields.surfaces[0].mapped_computed_esp);
    assert!(app.fields.surface_rev > rev_before);
    app.fields.compute.set_force_ready(true);

    app.fields.surfaces[0].mapped_computed_esp = true;
    app.fields.surfaces[0].esp_stale = true;
    app.fields.switch_surface_to_field(0, 0, app.mol.origin);
    app.fields.flush_surface_builds();
    assert!(!app.fields.surfaces[0].esp_stale);
    assert!(!app.fields.surfaces[0].mapped_computed_esp);
    assert!(app.fields.active_job.is_none());
    assert!(app.fields.background_job.is_none());

    app.fields.surfaces[0].mapped_computed_esp = true;
    app.fields.surfaces[0].esp_stale = true;
    app.fields.set_surface_mapping(0, Some(0), app.mol.origin);
    app.fields.flush_surface_builds();
    assert!(!app.fields.surfaces[0].esp_stale);
    assert!(!app.fields.surfaces[0].mapped_computed_esp);
    assert!(app.fields.active_job.is_none());
    assert!(app.fields.background_job.is_none());

    app.fields.surfaces[0].mapped_computed_esp = true;
    app.fields.surfaces[0].esp_stale = true;
    app.fields.set_wavefunction(synthetic_esp_test_wavefunction());
    assert!(!app.fields.surfaces[0].esp_stale);
    assert!(!app.fields.surfaces[0].mapped_computed_esp);
    assert!(app.fields.active_job.is_none());
    assert!(app.fields.background_job.is_none());

    app.fields.clear();
    for h in app.fields.retiring.drain(..) {
        let _ = h.join();
    }
}

#[test]
fn esp_eviction_marks_evicted_surface_stale() {
    use crate::app::compute_slot::ComputeSlot;
    use crate::app::fields::{ActiveJob, PendingAutoJob};
    use crate::chem::orbital_eval::EvalControl;
    use std::sync::mpsc;

    let mut app = App::new();
    let wf = synthetic_slow_density_wavefunction();
    app.mol.atoms = wf.atoms.clone();
    app.fields.set_wavefunction(wf);
    app.fields.compute = ComputeSlot::new_unavailable("test cpu fallback");
    app.fields.compute.set_force_ready(true);

    let g = (*synthetic_builder_sphere_grid(12)).clone();
    app.fields.add_grids(vec![g]);
    let sa = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .expect("surface A");
    let sb = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .expect("surface B");
    app.fields.flush_surface_builds();
    let surf_a_id = app.fields.surfaces[sa].id;
    let surf_b_id = app.fields.surfaces[sb].id;

    // Hold a synthetic user job active so rebuilt surfaces queue into background_job.
    let (_tx_hold, rx_hold) = mpsc::channel();
    app.fields.active_job = Some(ActiveJob {
        wf_gen: app.fields.wf_gen,
        label: "user job".into(),
        ctrl: EvalControl::default(),
        rx: rx_hold,
        auto: false,
        auto_surface_id: None,
        esp_surface_id: None,
        handle: None,
    });

    app.fields.surfaces[sa].mapped_computed_esp = true;
    app.fields.surfaces[sa].esp_stale = false;
    app.fields.surfaces[sb].mapped_computed_esp = true;
    app.fields.surfaces[sb].esp_stale = false;

    // Surface A rebuilds first and enters background_job.
    app.fields.surfaces[sa].iso = 0.35;
    app.fields.rebuild_surface(sa, app.mol.origin);
    app.fields.flush_surface_builds();
    assert!(!app.fields.surfaces[sa].mapped_computed_esp);
    assert!(!app.fields.surfaces[sa].esp_stale);
    assert_eq!(
        app.fields.background_job,
        Some(PendingAutoJob {
            surf_idx: sa,
            also_grid: false,
            mol_origin_ang: app.mol.origin,
        })
    );

    // Surface B rebuilds and evicts surface A from background_job -> A must be marked esp_stale.
    let rev_before = app.fields.surface_rev;
    app.fields.surfaces[sb].iso = 0.45;
    app.fields.rebuild_surface(sb, app.mol.origin);
    app.fields.flush_surface_builds();
    assert_eq!(
        app.fields.background_job,
        Some(PendingAutoJob {
            surf_idx: sb,
            also_grid: false,
            mol_origin_ang: app.mol.origin,
        })
    );
    assert!(
        app.fields.surfaces[sa].esp_stale,
        "evicting surface A from background_job must mark surface A esp_stale"
    );
    assert!(!app.fields.surfaces[sb].esp_stale);
    assert!(app.fields.surface_rev > rev_before);

    // Direct request_computed_esp_auto eviction also marks the evicted surface stale.
    app.fields.surfaces[sb].esp_stale = false;
    assert!(app.fields.request_computed_esp_auto(sa, false, app.mol.origin));
    assert!(
        app.fields.surfaces[sb].esp_stale,
        "request_computed_esp_auto replacing background_job must mark evicted surface B esp_stale"
    );
    assert_eq!(app.fields.background_job.map(|j| j.surf_idx), Some(sa));

    // Same-batch install_surface_results with active_job = None: B starts auto ESP and A goes stale.
    drop(_tx_hold);
    app.fields.active_job = None;
    app.fields.background_job = None;
    app.fields.surfaces[sa].mapped_computed_esp = true;
    app.fields.surfaces[sa].esp_stale = false;
    app.fields.surfaces[sb].mapped_computed_esp = true;
    app.fields.surfaces[sb].esp_stale = false;
    app.fields.surfaces[sa].iso = 0.30;
    app.fields.surfaces[sb].iso = 0.40;
    app.fields.rebuild_surface(sa, app.mol.origin);
    app.fields.rebuild_surface(sb, app.mol.origin);
    app.fields.flush_surface_builds();
    assert!(
        app.fields.surfaces[sa].esp_stale,
        "same-batch rebuild installing A then B must mark evicted surface A esp_stale"
    );
    assert!(
        app.fields
            .active_job
            .as_ref()
            .is_some_and(|j| j.auto && j.auto_surface_id == Some(surf_b_id)),
        "surface B should launch auto ESP after evicting surface A in the same batch"
    );
    let _ = wait_for_job(&mut app);

    // pending_esp_after_build auto eviction (both auto->auto and user->auto).
    let g_slow = (*synthetic_builder_sphere_grid(48)).clone();
    app.fields.add_grids(vec![g_slow]);
    let slow_fi = app.fields.grids.len() - 1;
    let p_a = app
        .fields
        .create_surface_for_field(slow_fi, app.mol.origin)
        .expect("slow surface A");
    let p_b = app
        .fields
        .create_surface_for_field(slow_fi, app.mol.origin)
        .expect("slow surface B");
    let p_a_id = app.fields.surfaces[p_a].id;
    let p_b_id = app.fields.surfaces[p_b].id;
    app.fields.surfaces[p_a].esp_stale = false;
    app.fields.surfaces[p_b].esp_stale = false;
    assert!(app.fields.request_computed_esp_auto(p_a, false, app.mol.origin));
    assert!(
        app.fields.has_pending_esp_after_build(p_a_id, true),
        "48^3 build for p_a should defer auto ESP into pending_esp_after_build"
    );
    let rev_before_auto = app.fields.surface_rev;
    assert!(app.fields.request_computed_esp_auto(p_b, false, app.mol.origin));
    assert!(app.fields.has_pending_esp_after_build(p_b_id, true));
    assert!(
        app.fields.surfaces[p_a].esp_stale,
        "auto pending_esp_after_build overwrite must mark evicted surface p_a esp_stale"
    );
    assert!(app.fields.surface_rev > rev_before_auto);

    // User (!auto) pending_esp_after_build for p_a overwriting auto pending_esp_after_build for p_b.
    app.fields.surfaces[p_a].esp_stale = false;
    app.fields.surfaces[p_b].esp_stale = false;
    assert!(app.fields.request_computed_esp(p_a, false, app.mol.origin));
    assert!(app.fields.has_pending_esp_after_build(p_a_id, false));
    assert!(
        app.fields.surfaces[p_b].esp_stale,
        "user pending_esp_after_build overwriting auto pending_esp_after_build must mark p_b esp_stale"
    );

    // Keep test clean and verify surf_a_id was referenced consistently.
    assert_ne!(surf_a_id, surf_b_id);
    app.fields.flush_surface_builds();
    app.fields.clear();
    for h in app.fields.retiring.drain(..) {
        let _ = h.join();
    }
}

#[test]
fn cancel_and_cache_hit_drain_background_job() {
    use crate::app::compute_slot::ComputeSlot;
    use crate::app::fields::{ActiveJob, DensityOption};
    use crate::chem::grid::{FieldKind, ScalarGrid};
    use crate::chem::orbital_eval::EvalControl;
    use std::sync::{mpsc, Arc};

    let mut app = App::new();
    let wf = synthetic_slow_density_wavefunction();
    app.mol.atoms = wf.atoms.clone();
    app.fields.set_wavefunction(wf);
    app.fields.compute = ComputeSlot::new_unavailable("test cpu fallback");
    app.fields.compute.set_force_ready(true);
    app.surf_win.win.size = (840, 620);

    let g = (*synthetic_builder_sphere_grid(12)).clone();
    app.fields.add_grids(vec![g]);
    let sa = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .expect("surface A");
    let sb = app
        .fields
        .create_surface_for_field(0, app.mol.origin)
        .expect("surface B");
    app.fields.flush_surface_builds();
    let surf_a_id = app.fields.surfaces[sa].id;
    let surf_b_id = app.fields.surfaces[sb].id;

    // Seed cached grids for MO 0, Matrix(0), and diff(0, 0) at the active quality.
    let q_lbl = app.fields.grid_quality.label().to_string();
    let wf_gen = app.fields.wf_gen;
    let mk_cached = |label: &str, kind: FieldKind| {
        Arc::new(
            ScalarGrid::new(
                [-1.0, -1.0, -1.0],
                [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
                [5, 5, 5],
                vec![0.1; 125],
                kind,
                label.into(),
                false,
            )
            .with_wf_gen(Some(wf_gen)),
        )
    };
    app.fields
        .cache_put(wf_gen, format!("mo:0:{q_lbl}"), mk_cached("MO 1", FieldKind::Orbital));
    app.fields.cache_put(
        wf_gen,
        format!("dens:mat:0:{q_lbl}"),
        mk_cached("First Density", FieldKind::Density),
    );
    app.fields.cache_put(
        wf_gen,
        format!("dens:diff:0:0:{q_lbl}"),
        mk_cached("Diff 0-0", FieldKind::DensityDiff),
    );

    let hold_user_job = |app: &mut App| {
        let (tx, rx) = mpsc::channel();
        app.fields.active_job = Some(ActiveJob {
            wf_gen: app.fields.wf_gen,
            label: "user job".into(),
            ctrl: EvalControl::default(),
            rx,
            auto: false,
            auto_surface_id: None,
            esp_surface_id: None,
            handle: None,
        });
        tx
    };
    let click_cancel = |app: &mut App| {
        let lay = app.surface_layout(840, 620, 1.0);
        let r = lay.job_cancel_r;
        app.surf_win.win.mouse = ((r.0 + r.2 / 2) as f32, (r.1 + r.3 / 2) as f32);
        assert!(app.surface_mouse_down(), "clicking Cancel button should be handled");
    };

    // (a) Cache-hit orbital, density, and density-diff requests drain background_job for surface A.
    for kind in 0..3 {
        let _tx = hold_user_job(&mut app);
        app.fields.surfaces[sa].mapped_computed_esp = true;
        app.fields.surfaces[sa].esp_stale = false;
        app.fields.surfaces[sa].iso = 0.35 + kind as f32 * 0.05;
        app.fields.rebuild_surface(sa, app.mol.origin);
        app.fields.flush_surface_builds();
        assert_eq!(app.fields.background_job.map(|j| j.surf_idx), Some(sa));
        let ok = match kind {
            0 => app.fields.request_orbital(0, true, app.mol.origin),
            1 => app
                .fields
                .request_density(DensityOption::Matrix(0), true, app.mol.origin),
            _ => app.fields.request_density_matrix_diff(0, 0, app.mol.origin),
        };
        assert!(ok);
        assert!(
            app.fields.background_job.is_none(),
            "cache-hit request kind {kind} must drain background_job"
        );
        assert!(
            app.fields
                .active_job
                .as_ref()
                .is_some_and(|j| j.auto && j.auto_surface_id == Some(surf_a_id)),
            "cache-hit request kind {kind} must start queued auto ESP for surface A"
        );
        assert_eq!(
            wait_for_job(&mut app).as_deref(),
            Some("Mapped computed ESP onto surface")
        );
        assert!(app.fields.surfaces[sa].mapped_computed_esp);
    }

    // (b) Explicit user Cancel on a user MO/density job drains background_job for surface A.
    let _tx = hold_user_job(&mut app);
    app.fields.surfaces[sa].mapped_computed_esp = true;
    app.fields.surfaces[sa].esp_stale = false;
    app.fields.surfaces[sa].iso = 0.55;
    app.fields.rebuild_surface(sa, app.mol.origin);
    app.fields.flush_surface_builds();
    assert_eq!(app.fields.background_job.map(|j| j.surf_idx), Some(sa));
    click_cancel(&mut app);
    assert!(app.fields.background_job.is_none());
    assert!(
        app.fields
            .active_job
            .as_ref()
            .is_some_and(|j| j.auto && j.auto_surface_id == Some(surf_a_id)),
        "cancelling user MO/density job must drain queued auto ESP for surface A"
    );
    assert_eq!(
        wait_for_job(&mut app).as_deref(),
        Some("Mapped computed ESP onto surface")
    );
    assert!(app.fields.surfaces[sa].mapped_computed_esp);

    // (c1) Explicit user Cancel of an in-flight user vertex-ESP job marks surface A esp_stale and
    // clears surface A's own queued background_job so it does not immediately restart.
    app.fields.selected_surface = Some(sa);
    app.fields.surfaces[sa].mapped_computed_esp = false;
    app.fields.surfaces[sa].esp_stale = false;
    assert!(app.fields.request_computed_esp(sa, false, app.mol.origin));
    app.fields.surfaces[sa].iso = 0.60;
    app.fields.rebuild_surface(sa, app.mol.origin);
    app.fields.flush_surface_builds();
    assert_eq!(app.fields.background_job.map(|j| j.surf_idx), Some(sa));
    click_cancel(&mut app);
    assert!(app.fields.active_job.is_none());
    assert!(app.fields.background_job.is_none());
    assert!(app.fields.surfaces[sa].esp_stale);
    assert!(app.show_recompute_esp_button());

    // (c2) Explicit user Cancel of an in-flight auto ESP job marks surface A esp_stale.
    app.fields.surfaces[sa].mapped_computed_esp = false;
    app.fields.surfaces[sa].esp_stale = false;
    assert!(app.fields.request_computed_esp_auto(sa, false, app.mol.origin));
    click_cancel(&mut app);
    assert!(app.fields.active_job.is_none());
    assert!(app.fields.surfaces[sa].esp_stale);

    // (c3) Explicit user Cancel of surface A's user vertex-ESP job while surface B waits in
    // background_job marks A esp_stale AND drains B's queued auto ESP.
    app.fields.surfaces[sa].mapped_computed_esp = false;
    app.fields.surfaces[sa].esp_stale = false;
    app.fields.surfaces[sb].mapped_computed_esp = true;
    app.fields.surfaces[sb].esp_stale = false;
    assert!(app.fields.request_computed_esp(sa, false, app.mol.origin));
    app.fields.surfaces[sb].iso = 0.50;
    app.fields.rebuild_surface(sb, app.mol.origin);
    app.fields.flush_surface_builds();
    assert_eq!(app.fields.background_job.map(|j| j.surf_idx), Some(sb));
    click_cancel(&mut app);
    assert!(app.fields.surfaces[sa].esp_stale);
    assert!(app.fields.background_job.is_none());
    assert!(
        app.fields
            .active_job
            .as_ref()
            .is_some_and(|j| j.auto && j.auto_surface_id == Some(surf_b_id)),
        "cancelling surface A ESP job must still drain surface B's queued auto ESP"
    );
    let _ = wait_for_job(&mut app);

    app.fields.clear();
    for h in app.fields.retiring.drain(..) {
        let _ = h.join();
    }
}

#[test]
fn save_as_fchk_without_wavefunction_and_refused_saves_open_error_modal() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "cmdview_save_err_modal_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // 1. Opening an .xyz or .cif file and choosing Save As -> .fchk pops up the visible
    //    `Cannot Save File` modal dialog (even when an atom is currently picked).
    for (src_rel, out_name) in [
        ("tests/xyz/water.xyz", "water_out.fchk"),
        ("tests/CP2K/Uracil.cif", "uracil_out.fchk"),
    ] {
        let mut app = App::new();
        app.view.last_size = (640, 480);
        app.open(Path::new(src_rel));
        app.input.pick = vec![0]; // picked atom would hide title-bar `self.message`, modal must still appear
        let dest_fchk = tmp_dir.join(out_name);
        app.dialogs.test_next_save_path = Some(dest_fchk.clone());
        app.save_coordinates_as();

        assert!(!dest_fchk.exists(), "{out_name} must not be created without a wavefunction");
        let prompt = app
            .dialogs
            .error_prompt
            .as_ref()
            .expect("Cannot Save File error modal must open when .fchk export fails");
        assert_eq!(prompt.title, "Cannot Save File");
        assert!(
            prompt.lines.join(" ").contains("no wavefunction loaded"),
            "modal body must explain missing wavefunction: {:?}",
            prompt.lines
        );

        let px = render(&mut app, 640, 480);
        assert!(
            px.contains(&0xdc2626),
            "red modal border must render on screen for {src_rel}"
        );

        // Clicking dismisses the error modal and marks overlay dirty
        app.view.overlay_dirty = false;
        app.click();
        assert!(app.dialogs.error_prompt.is_none());
        assert!(app.view.overlay_dirty);
    }

    // 2. Overwrite refusals also open the modal, and a subsequent valid Save As clears it.
    let tmp_src = tmp_dir.join("ethene_guard.fchk");
    std::fs::copy("tests/cube_fchk/ethene.fchk", &tmp_src).unwrap();
    let mut app_wf = App::new();
    app_wf.view.last_size = (640, 480);
    app_wf.open(&tmp_src);
    app_wf.save_coordinates_to_new_path(tmp_src.clone(), true);
    assert_eq!(
        app_wf.dialogs.error_prompt.as_ref().map(|p| p.title.as_str()),
        Some("Cannot Save File")
    );

    let ok_fchk = tmp_dir.join("ethene_ok.fchk");
    app_wf.save_coordinates_to_new_path(ok_fchk.clone(), true);
    assert!(ok_fchk.exists());
    assert!(
        app_wf.dialogs.error_prompt.is_none(),
        "successful Save As must clear any previous error modal"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn error_modal_survives_post_dialog_bleed_and_reopens_every_fchk_or_chk_attempt() {
    use winit::event::{ElementState, MouseButton};
    use winit::keyboard::{Key, NamedKey};

    let tmp_dir = std::env::temp_dir().join(format!(
        "cmdview_save_err_repeat_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let mut app = App::new();
    app.view.last_size = (640, 480);
    app.open(Path::new("tests/xyz/water.xyz"));

    // Repeat 3 consecutive Save As attempts (.fchk, .chk, .fchk) to ensure the modal
    // opens every single time and survives post-dialog orphan MouseUp / Enter bleed-through.
    for (attempt, fname, expected_substr) in [
        (1usize, "try1.fchk", "no wavefunction loaded"),
        (2usize, "try2.chk", ".fchk"),
        (3usize, "try3.fchk", "no wavefunction loaded"),
    ] {
        let dest = tmp_dir.join(fname);
        app.dialogs.test_next_save_path = Some(dest.clone());
        app.dialogs.test_simulate_native_dialog_close = true;
        app.save_coordinates_as();

        assert!(!dest.exists(), "attempt {attempt}: {fname} must not exist");
        let prompt = app
            .dialogs
            .error_prompt
            .as_ref()
            .unwrap_or_else(|| panic!("attempt {attempt}: modal must open for {fname}"));
        assert_eq!(prompt.title, "Cannot Save File");
        assert!(
            prompt.lines.join(" ").contains(expected_substr),
            "attempt {attempt}: unexpected lines {:?}",
            prompt.lines
        );

        let (bx, by, _bw, _bh, ok_r) = app.error_box(prompt);

        // (a) Orphan MouseInput::Released (e.g. double-click release falling through from Win32
        //     GetSaveFileNameW without a prior Pressed on CMDView) must NOT dismiss the modal.
        app.input.mouse = ((ok_r.0 + 4) as f32, (ok_r.1 + 4) as f32);
        app.on_main_mouse_button(ElementState::Released, MouseButton::Left);
        assert!(
            app.dialogs.error_prompt.is_some(),
            "attempt {attempt}: orphan MouseUp without MouseDown must not dismiss modal"
        );

        // (b) Buffered/repeated Enter key press immediately after native dialog teardown must NOT dismiss.
        let _ = app.on_main_key_press_for_error(&Key::Named(NamedKey::Enter), true);
        let _ = app.on_main_key_press_for_error(&Key::Named(NamedKey::Enter), false);
        assert!(
            app.dialogs.error_prompt.is_some(),
            "attempt {attempt}: post-dialog Enter bleed-through must not dismiss modal"
        );

        // (c) Clicking inside the modal text area (not on OK button) must NOT dismiss.
        app.input.mouse = ((bx + 16) as f32, (by + 18) as f32);
        app.on_main_mouse_button(ElementState::Pressed, MouseButton::Left);
        app.on_main_mouse_button(ElementState::Released, MouseButton::Left);
        assert!(
            app.dialogs.error_prompt.is_some(),
            "attempt {attempt}: clicking inside modal body text must not dismiss modal"
        );

        // (d) Deliberate full click (Pressed + Released) on the OK button DOES dismiss the modal.
        app.input.mouse = ((ok_r.0 + ok_r.2 / 2) as f32, (ok_r.1 + ok_r.3 / 2) as f32);
        app.on_main_mouse_button(ElementState::Pressed, MouseButton::Left);
        app.on_main_mouse_button(ElementState::Released, MouseButton::Left);
        assert!(
            app.dialogs.error_prompt.is_none(),
            "attempt {attempt}: clicking OK must dismiss modal cleanly"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn save_as_protects_gaussian_analysis_path_after_intermediate_xyz_save() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "cmdview_gau_analysis_guard_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let gau_src = "%chk=job.chk\n#p sp hf/sto-3g\n\nGaussian input named .molden.inp\n\n0 1\nH  0.000000  0.000000  0.000000\nH  0.000000  0.000000  0.740000\n\n";
    let gau_path = tmp_dir.join("job.molden.inp");
    std::fs::write(&gau_path, gau_src).unwrap();

    let mut app = App::new();
    app.open(&gau_path);
    let copy_xyz = tmp_dir.join("copy.xyz");
    app.save_coordinates_to_new_path(copy_xyz.clone(), true);
    assert!(copy_xyz.exists());

    // Now source_path is copy.xyz while analysis_path is still job.molden.inp:
    // saving to job.molden.inp must STILL refuse format-changing Molden overwrite!
    app.save_coordinates_to_new_path(gau_path.clone(), true);
    assert_eq!(
        std::fs::read_to_string(&gau_path).unwrap(),
        gau_src,
        "original Gaussian analysis_path must not be overwritten with Molden content"
    );
    assert!(
        app.message.contains("Refused to overwrite Gaussian input"),
        "unexpected message: {}",
        app.message
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn save_as_protects_separately_attached_wavefunction_file() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "cmdview_attached_wf_guard_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let attached_molden = tmp_dir.join("h2co_can.molden");
    std::fs::copy("tests/molcas-molpro/h2co_can.molden", &attached_molden).unwrap();
    let orig_bytes = std::fs::read(&attached_molden).unwrap();

    // Save matching XYZ geometry first, reopen pure XYZ, then attach h2co_can.molden
    let mut prep = App::new();
    prep.open(&attached_molden);
    let xyz_path = tmp_dir.join("h2co_geom.xyz");
    prep.save_coordinates_to_new_path(xyz_path.clone(), false);

    let mut app = App::new();
    app.open(&xyz_path);
    app.open(&attached_molden);
    assert_eq!(
        app.props_win.attached_wf_path.as_deref(),
        Some(attached_molden.as_path())
    );

    app.save_coordinates_to_new_path(attached_molden.clone(), true);
    assert_eq!(
        std::fs::read(&attached_molden).unwrap(),
        orig_bytes,
        "attached Molden wavefunction file must not be overwritten on Save As"
    );
    assert!(
        app.message.contains("Refused to overwrite attached"),
        "unexpected message: {}",
        app.message
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn win32_open_filters_stay_under_max_path_and_support_orca_orbital_and_densities_diagnostics() {
    use crate::io::{export, formats};
    use std::path::Path;

    // 1. Win32 PathMatchSpecW / GetOpenFileNameW documents MAX_PATH (260 WCHARs, i.e. <= 259 chars + NUL)
    //    for filter pattern strings. Exceeding 260 chars can break native file-type filtering on Windows.
    let all_len = export::save_dialog::OPEN_ALL_SUPPORTED_FILTER_PATTERNS
        .encode_utf16()
        .count();
    let wf_len = export::save_dialog::OPEN_WAVEFUNC_FILTER_PATTERNS
        .encode_utf16()
        .count();
    assert!(
        all_len < 260,
        "OPEN_ALL_SUPPORTED_FILTER_PATTERNS length ({all_len}) must be < 260 (Win32 MAX_PATH)"
    );
    assert!(
        wf_len < 260,
        "OPEN_WAVEFUNC_FILTER_PATTERNS length ({wf_len}) must be < 260 (Win32 MAX_PATH)"
    );

    // 2. Additional ORCA binary checkpoint extensions (.mp2nat, .nat, .nto) must route to GBW loader
    for (fname, expected_id) in [
        ("job.mp2nat", "mp2nat"),
        ("job.nat", "nat"),
        ("job.nto", "nto"),
    ] {
        let p = Path::new(fname);
        assert_eq!(formats::format_id(p), expected_id);
        assert!(
            formats::find_loader(p).and_then(|l| l.open_snapshot).is_some(),
            "{fname} must route to GBW snapshot loader"
        );
        assert_eq!(
            export::classify_source_file(p, 3),
            export::SaveTargetPolicy::DirectSaveAs
        );
    }

    // 3. Opening an ORCA companion `.densities` archive must display the `Cannot Open File` modal
    //    directing the user to open the corresponding `.gbw` file instead of failing silently.
    let mut app = App::new();
    app.open(Path::new("tests/Orca_gbw/raman-orca_rhf.densities"));
    assert_eq!(
        app.dialogs.error_prompt.as_ref().map(|p| p.title.as_str()),
        Some("Cannot Open File"),
        "opening .densities must display Cannot Open File modal"
    );
    assert!(
        app.message.contains(".densities") && app.message.contains(".gbw"),
        "expected .densities -> .gbw guidance, got: {}",
        app.message
    );

    // 4. About `info_box()` must report the active renderer status rather than falling back to
    //    `CPU (Software)` while `self.backend` is temporarily taken during overlay painting.
    app.renderer_reason.clear();
    app.view.active_renderer_status = Some("GPU — Test Adapter (Vulkan)".into());
    let (_, _, _, _, info_lines) = app.info_box();
    assert!(
        info_lines.iter().any(|l| l == "Renderer: GPU — Test Adapter (Vulkan)"),
        "expected active GPU status line in About info_box, got: {info_lines:?}"
    );
    app.view.active_renderer_status = None;
}
