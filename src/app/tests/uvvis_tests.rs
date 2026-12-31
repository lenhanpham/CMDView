//! Tests for TD-DFT / TDA UV-Vis & ECD parsing (Gaussian, ORCA, VASP), optical evaluation,
//! split-pane UI rendering, CSV export, and the smart-positioned Properties flyout submenu.

use super::*;
use crate::io::export;
use crate::io::trajectory::Program;
use crate::io::uvvis::{
    Broadening, OpticalAxis, OpticalKind, Polarization, SpinFilter, SpinKind, UvVisData,
    UvVisSpectrum, VaspOpticalMode,
};
use std::path::Path;
use std::time::{Duration, Instant};

#[test]
fn gaussian_tddft_and_tda_fixtures_parse_singlets_triplets_and_ecd() {
    let files = [
        ("tests/gaussian-tddft/full-tddft-50-50.log", 15, true),
        ("tests/gaussian-tddft/full-tddft-singlets.log", 15, true),
        ("tests/gaussian-tddft/full-tddft-triplets.log", 15, false),
        ("tests/gaussian-tddft/gaussian-tda-tddft-50-50.log", 10, true),
        ("tests/gaussian-tddft/gaussian-tda-tddft-singlets.log", 10, false),
        ("tests/gaussian-tddft/gaussian-tda-tddft-triplets.log", 10, false),
        ("tests/gaussian-tddft/tddft-50-50.log", 15, true),
        ("tests/gaussian-tddft/tddft-singlets.log", 15, true),
        ("tests/gaussian-tddft/tddft-triplets.log", 15, false),
    ];

    for (path, min_states, expect_mixed) in files {
        let spec = UvVisSpectrum::from_file(Path::new(path))
            .unwrap_or_else(|| panic!("failed to parse Gaussian TD-DFT file: {path}"));
        assert_eq!(spec.program, Program::Gaussian, "{path}");
        assert!(!spec.is_dielectric(), "{path}");
        let states = spec.states();
        assert!(
            states.len() >= min_states,
            "{path}: expected >= {min_states} states, got {}",
            states.len()
        );
        assert_eq!(spec.has_mixed_spin(), expect_mixed, "{path}: mixed-spin check");
        assert!(
            states.iter().all(|s| s.energy_ev > 0.1 && s.wavelength_nm > 10.0 && !s.transitions.is_empty()),
            "{path}: every state must have valid energy, wavelength, and MO transitions"
        );
    }

    // Detailed value verification on chiral singlet TDA output (UV-Vis + ECD rotatory strengths)
    let chiral = UvVisSpectrum::from_file(Path::new("tests/gaussian-tddft/gaussian-tda-tddft-singlets.log")).unwrap();
    assert!(chiral.has_ecd(), "chiral Gaussian TD-DFT must provide ECD rotatory strengths");
    let s1 = &chiral.states()[0];
    assert_eq!(s1.multiplicity, SpinKind::Singlet);
    assert!((s1.energy_ev - 3.7734).abs() < 1e-3);
    assert!((s1.wavelength_nm - 328.57).abs() < 0.05);
    assert!((s1.f_osc - 0.1918).abs() < 1e-3);
    assert!((s1.rotatory.unwrap() - 41.0808).abs() < 1e-2);
    let s5 = &chiral.states()[4];
    assert!((s5.rotatory.unwrap() - (-36.9388)).abs() < 1e-2);

    // Broadened UV-Vis and signed ECD evaluation
    let eps_peak = chiral.eval_discrete(3.7734, OpticalKind::UvVis, Broadening::Gaussian, 0.30, SpinFilter::All);
    assert!(eps_peak > 5000.0, "expected strong UV-Vis molar absorptivity, got {eps_peak}");
    let de_pos = chiral.eval_discrete(3.7734, OpticalKind::Ecd, Broadening::Gaussian, 0.30, SpinFilter::All);
    let de_neg = chiral.eval_discrete(4.3372, OpticalKind::Ecd, Broadening::Gaussian, 0.30, SpinFilter::All);
    assert!(de_pos > 5.0, "expected positive Cotton effect at state 1, got {de_pos}");
    assert!(de_neg < -5.0, "expected negative Cotton effect at state 5, got {de_neg}");

    // Verify no-space MO line parsing ("175A ->180A") in gaussian-tda-tddft-50-50.log
    let tda50 = UvVisSpectrum::from_file(Path::new("tests/gaussian-tddft/gaussian-tda-tddft-50-50.log")).unwrap();
    assert!(tda50.states()[0].transitions.iter().any(|t| t.to == "180A"));
}

#[test]
fn orca_5_and_6_tddft_fixtures_parse_uvvis_ecd_and_handle_aborted_runs() {
    // 1. ORCA 5 TDA mixed singlets + spin-forbidden triplets
    let o5 = UvVisSpectrum::from_file(Path::new("tests/tddft_orca/orca-tda-tddft-1.out")).unwrap();
    assert_eq!(o5.program, Program::Orca);
    assert_eq!(o5.states().len(), 20);
    assert!(o5.has_mixed_spin());
    assert!(o5.has_ecd());
    let singlets: Vec<_> = o5.states().iter().filter(|s| s.multiplicity == SpinKind::Singlet).collect();
    let triplets: Vec<_> = o5.states().iter().filter(|s| s.multiplicity == SpinKind::Triplet).collect();
    assert_eq!(singlets.len(), 10);
    assert_eq!(triplets.len(), 10);
    assert!((singlets[0].wavelength_nm - 310.6).abs() < 0.2);
    assert!((singlets[0].f_osc - 0.239858).abs() < 1e-4);
    assert!(!singlets[0].transitions.is_empty());
    assert!(triplets.iter().all(|t| t.f_osc == 0.0));

    // 2. ORCA 6 mixed singlets + triplets
    let o6_mix = UvVisSpectrum::from_file(Path::new("tests/tddft_orca/orca-tddft-mix.out")).unwrap();
    assert_eq!(o6_mix.program, Program::Orca);
    assert_eq!(o6_mix.states().len(), 10);
    assert!(o6_mix.has_mixed_spin());
    assert!(o6_mix.has_ecd());
    let bright = o6_mix.states().iter().find(|s| s.f_osc > 0.09).expect("bright state 4-1A");
    assert!((bright.energy_ev - 5.219356).abs() < 1e-3);
    assert!((bright.wavelength_nm - 237.5).abs() < 0.2);
    assert!(!bright.transitions.is_empty());

    // 3. ORCA 6 singlets only
    let o6_s = UvVisSpectrum::from_file(Path::new("tests/tddft_orca/orca-tddft-singlets.out")).unwrap();
    assert_eq!(o6_s.states().len(), 5);
    assert!(!o6_s.has_mixed_spin());

    // 4. Aborted / unconverged ORCA CIS runs return None cleanly without panicking
    assert!(UvVisSpectrum::from_file(Path::new("tests/tddft_orca/orca-full-tddft-mix.out")).is_none());
    assert!(UvVisSpectrum::from_file(Path::new("tests/tddft_orca/orca-full-tddft-singlets.out")).is_none());
}

#[test]
fn vasp_tddft_vasprun_parses_dielectric_tensor_absorption_and_transitions() {
    let spec = UvVisSpectrum::from_file(Path::new("tests/vasp_tddft/vasprun-td.xml"))
        .expect("tests/vasp_tddft/vasprun-td.xml must parse dielectric optical data");
    assert_eq!(spec.program, Program::Vasp);
    assert!(spec.is_dielectric());
    assert!(!spec.has_ecd());

    let UvVisData::Dielectric { energies_ev, eps_imag, eps_real, peaks } = &spec.data else {
        panic!("expected dielectric optical data for VASP");
    };
    assert!(energies_ev.len() >= 2500, "expected dense dielectric grid, got {}", energies_ev.len());
    assert_eq!(energies_ev.len(), eps_imag.len());
    assert_eq!(energies_ev.len(), eps_real.len());
    assert!(!peaks.is_empty(), "expected top optical transitions from <opticaltransitions>");

    // Static real dielectric constant eps1(0) should be positive (~11.9 isotropic)
    let e1_zero = spec.eval_dielectric(0.0, VaspOpticalMode::EpsReal, Polarization::Iso);
    assert!(e1_zero > 5.0 && e1_zero < 25.0, "unexpected static eps1(0) = {e1_zero}");
    // Optical absorption above bandgap (~2.5 eV) must be positive
    let alpha = spec.eval_dielectric(3.0, VaspOpticalMode::Absorption, Polarization::Iso);
    assert!(alpha > 100.0, "expected positive absorption coefficient at 3 eV, got {alpha}");

    // CSV export works cleanly for VASP dielectric data
    let csv = export::format_uvvis_csv(&spec);
    assert!(csv.starts_with("Energy_eV,Wavelength_nm,Eps1_Iso,Eps2_Iso,Absorption_cm-1"));
    assert!(csv.lines().count() > 2500);
}

#[test]
fn uvvis_and_ecd_window_ui_states_switching_rendering_and_csv() {
    let mut app = App::new();
    app.open(Path::new("tests/gaussian-tddft/gaussian-tda-tddft-singlets.log"));
    app.toggle_uvvis();
    assert!(app.uvvis.want);
    assert!(app.uvvis.spectrum.is_some());
    assert!(app.has_ecd());

    // Render UV-Vis split-pane window
    let (w, h) = (780, 560);
    app.uvvis.win.size = (w, h);
    let lay = app.uvvis_layout(w, h, 1.0);
    let mut px = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();
    buf.reset(px.len());
    let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
    app.paint_uvvis(&mut canvas, 1.0);
    // UV-Vis button Active (#2563EB), ECD button Inactive (#F3F4F6)
    assert_eq!(px[((lay.uv_r.1 + 4) * w + lay.uv_r.0 + 4) as usize], 0x2563eb);
    assert_eq!(px[((lay.ecd_r.1 + 4) * w + lay.ecd_r.0 + 4) as usize], 0xf3f4f6);
    // Broadened UV-Vis blue curve rendered
    assert!(px.iter().any(|&c| c == 0x2563eb));

    // Switch to ECD mode -> ECD button Active (#2563EB), purple ECD curve (#7C3AED) rendered
    assert!(app.set_optical_kind(OpticalKind::Ecd));
    app.select_uvvis_row(0);
    px.fill(0xffffff);
    buf.reset(px.len());
    let mut canvas2 = Canvas { px: &mut px, buf: &mut buf, w, h };
    app.paint_uvvis(&mut canvas2, 1.0);
    assert_eq!(px[((lay.ecd_r.1 + 4) * w + lay.ecd_r.0 + 4) as usize], 0x2563eb);
    assert_eq!(px[((lay.uv_r.1 + 4) * w + lay.uv_r.0 + 4) as usize], 0xf3f4f6);
    assert!(px.iter().any(|&c| c == 0x7c3aed), "ECD spectrum curve should be rendered");
    assert!(px.iter().any(|&c| c == 0xf59e0b), "selected state highlight should be rendered");

    // Chart-only PNG export rendering succeeds
    let mut epx = vec![0xffffffu32; 800 * 480];
    let mut ebuf = Buffers::default();
    let mut ecan = Canvas { px: &mut epx, buf: &mut ebuf, w: 800, h: 480 };
    app.paint_uvvis_ex(&mut ecan, 1.0, true);
    assert!(epx.iter().any(|&c| c == 0x7c3aed));

    // CSV export includes rotatory strengths
    let csv = export::format_uvvis_csv(app.uvvis.spectrum.as_ref().unwrap());
    assert!(csv.starts_with("State,Spin,Symmetry,Energy_eV,Wavelength_nm,Oscillator_Strength,Rotatory_Strength_cgs"));
    assert!(csv.contains("41.0808"));

    // On VASP dielectric file, ECD button is disabled (#F8FAFC) and skipped by Tab focus
    app.open(Path::new("tests/vasp_tddft/vasprun-td.xml"));
    app.toggle_uvvis();
    assert!(app.uvvis.want);
    assert!(!app.has_ecd());
    assert_eq!(app.uvvis.axis, OpticalAxis::Ev);
    let mask = app.uvvis_enabled_mask();
    assert!(!mask[1], "ECD must be disabled for VASP dielectric spectra");
    app.uvvis.win.btn_focus = Some(0);
    assert!(app.uvvis.win.step_toolbar_focus_enabled(&mask, 1));
    assert_eq!(app.uvvis.win.btn_focus, Some(2), "Tab focus must skip disabled ECD button");
}

#[test]
fn properties_submenu_smart_positioning_availability_and_tooltips() {
    use super::super::menu::{ANALYSE_MENU_ROW, OpenSubmenu};

    let mut app = App::new();
    app.open(Path::new("tests/gaussian-tddft/gaussian-tda-tddft-singlets.log"));
    app.view.last_size = (900, 700);

    // Clicking Analyse opens the flyout submenu to the right of the main menu
    let prop_r = app.menu_item_rect(ANALYSE_MENU_ROW);
    app.input.mouse = ((prop_r.0 + 12) as f32, (prop_r.1 + 12) as f32);
    assert!(app.click_menu());
    assert_eq!(app.view.open_submenu, Some(OpenSubmenu::Analyse));

    // Tall window (900x700): opens downward, top-aligned with Analyse row
    let sub_tall = app.submenu_layout_at(OpenSubmenu::Analyse, 900, 700, 1.0);
    let main_panel = app.menu_panel_rect_at(1.0);
    assert!(sub_tall.panel_r.0 > main_panel.0 + main_panel.2);
    assert_eq!(sub_tall.panel_r.1, prop_r.1 - 8);
    assert!(sub_tall.panel_r.1 + sub_tall.panel_r.3 <= 700 - 4);

    // Short window (900x180): downward would clip bottom -> automatically flips upward inside bounds
    let sub_short = app.submenu_layout_at(OpenSubmenu::Analyse, 900, 180, 1.0);
    assert!(sub_short.panel_r.1 < prop_r.1 - 8, "submenu should flip upward on short window");
    assert!(sub_short.panel_r.1 >= 4);
    assert!(sub_short.panel_r.1 + sub_short.panel_r.3 <= 180 - 4);

    // Availability: Properties... (0) enabled, Vibrations... (1) disabled (#F8FAFC), UV-Vis / ECD... (2) enabled (#F3F4F6)
    let pitems = app.analyse_menu_items();
    assert_eq!(pitems[0].label, "Properties...");
    assert!(pitems[0].enabled, "Properties should be enabled on Gaussian TD-DFT log");
    assert!(!pitems[1].enabled, "Vibrations should be disabled on TD-DFT-only file");
    assert!(pitems[2].enabled, "UV-Vis / ECD should be enabled on TD-DFT file");

    // Hovering disabled Vibrations item (idx 1) still shows explanatory tooltip after 450 ms
    let t0 = Instant::now();
    app.input.mouse = ((sub_tall.items[1].0 + 8) as f32, (sub_tall.items[1].1 + 8) as f32);
    assert!(app.update_menu_hover_at(t0));
    assert_eq!(app.view.sub_hover, Some(1));
    assert!(app.view.sub_tooltip.tick_at(t0 + Duration::from_millis(450)));
    assert!(app.view.sub_tooltip.tick_at(t0 + Duration::from_millis(570)));
    assert_eq!(app.view.sub_tooltip.render_state_at(t0 + Duration::from_secs(2)), Some((1, 1.0)));

    // Render main window with submenu open: disabled Vibrations=#F8FAFC, enabled UV-Vis=#F3F4F6
    let px = render(&mut app, 900, 700);
    assert_eq!(px[((sub_tall.items[1].1 + 4) * 900 + sub_tall.items[1].0 + 4) as usize], 0xf8fafc);
    assert_eq!(px[((sub_tall.items[2].1 + 4) * 900 + sub_tall.items[2].0 + 4) as usize], 0xf3f4f6);

    // Clicking disabled Vibrations does not close submenu or open vibrations
    assert!(app.click_menu());
    assert_eq!(app.view.open_submenu, Some(OpenSubmenu::Analyse));
    assert!(!app.vib_win.want);

    // Clicking enabled UV-Vis / ECD opens UV-Vis window and closes submenu
    app.input.mouse = ((sub_tall.items[2].0 + 8) as f32, (sub_tall.items[2].1 + 8) as f32);
    assert!(app.click_menu());
    assert_eq!(app.view.open_submenu, None);
    assert!(app.uvvis.want);
}
