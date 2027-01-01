//! Unit tests for renderer settings, CLI/env overrides, fallback policy, overlay alpha recovery, and WGSL validation.

use crate::app::settings::{
    compute_marker_path, crash_marker_path, reset_gpu_compute_at, resolve_compute_preference,
    resolve_cpu_threads, resolve_renderer_preference, write_compute_marker_at, CliOptions,
    ComputePreference, RendererPreference, Settings,
};
use crate::app::App;
use crate::chem::screening::ScreeningAccuracy;
use crate::platform::display_has_remote_host;
use crate::render::material::{LightPreset, MaterialPreset, QualityPreset};
use std::ffi::OsString;
use std::path::PathBuf;

#[test]
fn cli_and_env_override_priority_works() {
    let args = |xs: &[&str]| xs.iter().map(OsString::from).collect::<Vec<_>>();

    let c1 = CliOptions::parse_args(args(&["cmdview", "tests/xyz/C2H4.xyz"]));
    assert_eq!(c1.renderer, None);
    assert_eq!(c1.file, Some(PathBuf::from("tests/xyz/C2H4.xyz")));

    let c2 = CliOptions::parse_args(args(&["cmdview", "--cpu", "mol.xyz"]));
    assert_eq!(c2.renderer, Some(RendererPreference::Cpu));
    assert_eq!(c2.file, Some(PathBuf::from("mol.xyz")));

    let c3 = CliOptions::parse_args(args(&["cmdview", "--renderer=gpu", "a.pdb"]));
    assert_eq!(c3.renderer, Some(RendererPreference::Gpu));
    assert_eq!(c3.file, Some(PathBuf::from("a.pdb")));

    let c4 = CliOptions::parse_args(args(&["cmdview", "a.pdb", "--renderer", "auto"]));
    assert_eq!(c4.renderer, Some(RendererPreference::Auto));
    assert_eq!(c4.file, Some(PathBuf::from("a.pdb")));

    // Priority: CLI > env > saved
    assert_eq!(
        resolve_renderer_preference(
            Some(RendererPreference::Cpu),
            Some("gpu"),
            RendererPreference::Auto
        ),
        RendererPreference::Cpu
    );
    assert_eq!(
        resolve_renderer_preference(None, Some("gpu"), RendererPreference::Cpu),
        RendererPreference::Gpu
    );
    assert_eq!(
        resolve_renderer_preference(None, Some("invalid"), RendererPreference::Cpu),
        RendererPreference::Cpu
    );
    assert_eq!(
        resolve_renderer_preference(None, None, RendererPreference::Auto),
        RendererPreference::Auto
    );

    // Compute preference parsing, CLI parsing, and CLI > env > saved priority
    assert_eq!(ComputePreference::parse("AUTO"), Some(ComputePreference::Auto));
    assert_eq!(ComputePreference::parse("GPU"), Some(ComputePreference::Gpu));
    assert_eq!(ComputePreference::parse(" cpu "), Some(ComputePreference::Cpu));
    assert_eq!(ComputePreference::parse("bogus"), None);
    assert_eq!(ComputePreference::Auto.as_str(), "auto");
    assert_eq!(ComputePreference::Gpu.as_str(), "gpu");
    assert_eq!(ComputePreference::Cpu.as_str(), "cpu");

    assert_eq!(
        resolve_compute_preference(
            Some(ComputePreference::Cpu),
            Some("gpu".into()),
            ComputePreference::Auto
        ),
        ComputePreference::Cpu
    );
    assert_eq!(
        resolve_compute_preference(None, Some("gpu".into()), ComputePreference::Cpu),
        ComputePreference::Gpu
    );
    assert_eq!(
        resolve_compute_preference(None, Some("bogus".into()), ComputePreference::Cpu),
        ComputePreference::Cpu
    );
    assert_eq!(
        resolve_compute_preference(None, None, ComputePreference::Auto),
        ComputePreference::Auto
    );

    let cli = CliOptions::parse_args(args(&["x", "--compute=cpu", "--reset-gpu-compute"]));
    assert_eq!(cli.compute, Some(ComputePreference::Cpu));
    assert!(cli.reset_gpu_compute);

    let cli_space = CliOptions::parse_args(args(&["x", "--compute", "gpu", "mol.xyz"]));
    assert_eq!(cli_space.compute, Some(ComputePreference::Gpu));
    assert!(!cli_space.reset_gpu_compute);
    assert_eq!(cli_space.file, Some(PathBuf::from("mol.xyz")));
}

#[test]
fn settings_ini_roundtrip_and_corrupt_recovery() {
    let s = Settings {
        renderer: RendererPreference::Gpu,
        compute: ComputePreference::Cpu,
        cpu_threads: 3,
        screening: ScreeningAccuracy::Fast,
        quality: QualityPreset::Ultra,
        light_preset: LightPreset::StudioThreePoint,
        atom_material: MaterialPreset::Metal,
        bond_material: MaterialPreset::Wood,
        background_rgb: 0x112233,
    };
    let text = s.to_ini();
    assert!(text.contains("cpu_threads=3\n"));
    assert!(text.contains("screening=fast\n"));
    assert_eq!(Settings::parse_ini(&text), s);

    assert_eq!(resolve_cpu_threads(0, 8), 4);
    assert_eq!(resolve_cpu_threads(0, 7), 3);
    assert_eq!(resolve_cpu_threads(0, 2), 1);
    assert_eq!(resolve_cpu_threads(0, 1), 1);
    assert_eq!(resolve_cpu_threads(0, 0), 1);
    assert_eq!(resolve_cpu_threads(32, 8), 8);
    assert_eq!(resolve_cpu_threads(3, 8), 3);

    let s_default = Settings {
        compute: ComputePreference::Cpu,
        screening: ScreeningAccuracy::Exact,
        ..Settings::default()
    };
    assert_eq!(s_default.cpu_threads, 0);
    assert_eq!(Settings::parse_ini(&s_default.to_ini()).compute, ComputePreference::Cpu);
    assert_eq!(Settings::parse_ini(&s_default.to_ini()).screening, ScreeningAccuracy::Exact);
    assert_eq!(Settings::parse_ini("compute=nonsense\n").compute, ComputePreference::Auto);
    assert_eq!(Settings::parse_ini("screening=nonsense\n").screening, ScreeningAccuracy::Standard);
    assert_eq!(Settings::parse_ini("cpu_threads=bogus\n").cpu_threads, 0);

    // Corrupt lines, unknown keys, and bad hex values fall back gracefully to defaults.
    let corrupt = "\
        # comment\n\
        not_a_pair\n\
        renderer=quantum_banana\n\
        compute=quantum_tpu\n\
        cpu_threads=-5\n\
        screening=quantum_screen\n\
        quality=high\n\
        background=zzzzzz\n\
        unknown_key=12345\n";
    let parsed = Settings::parse_ini(corrupt);
    assert_eq!(parsed.renderer, RendererPreference::Auto);
    assert_eq!(parsed.compute, ComputePreference::Auto);
    assert_eq!(parsed.cpu_threads, 0);
    assert_eq!(parsed.screening, ScreeningAccuracy::Standard);
    assert_eq!(parsed.quality, QualityPreset::High);
    assert_eq!(parsed.background_rgb, 0xffffff);
}

#[test]
fn compute_crash_marker_write_and_reset_isolated() {
    if let (Some(compute_path), Some(gpu_path)) = (compute_marker_path(), crash_marker_path()) {
        assert_eq!(compute_path.file_name().and_then(|n| n.to_str()), Some("compute-init.lock"));
        assert_eq!(compute_path.parent(), gpu_path.parent());
    }

    let dir = std::env::temp_dir().join(format!(
        "cmdview-compute-lock-test-{}",
        std::process::id()
    ));
    let marker = dir.join("compute-init.lock");
    let _ = std::fs::remove_file(&marker);
    assert!(!marker.exists());

    write_compute_marker_at(&marker);
    assert!(marker.exists());

    reset_gpu_compute_at(Some(&marker)).unwrap();
    assert!(!marker.exists());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn remote_x11_display_detection() {
    assert!(!display_has_remote_host(""));
    assert!(!display_has_remote_host(":0"));
    assert!(!display_has_remote_host(":1.0"));
    assert!(!display_has_remote_host("/private/tmp/com.apple.launchd/org.xquartz:0"));
    assert!(display_has_remote_host("localhost:10.0"));
    assert!(display_has_remote_host("192.168.1.5:0.0"));
}

#[test]
fn info_box_reports_renderer_status() {
    let app = App::new();
    let (_, _, _, _, lines) = app.info_box();
    assert!(
        lines.iter().any(|l| l.starts_with("Renderer: CPU")),
        "Info box should report active renderer status: {lines:?}"
    );
    assert!(
        lines.iter().any(|l| l.starts_with("Compute:")),
        "Info box should report active compute status: {lines:?}"
    );
}

#[cfg(feature = "gpu")]
mod gpu_unit_tests {
    use super::*;
    use crate::gpu::context::LossTracker;
    use crate::gpu::probe::{
        decide, is_software_adapter_name, AdapterKind, AdapterSummary, ApiBackend, Decision,
        GpuTier, ProbeInputs,
    };
    use crate::render::gpu::overlay::{recover_premultiplied_rgba, OVERLAY_WGSL};
    use crate::render::{Buffers, Canvas};
    use std::time::{Duration, Instant};

    fn hardware_tier_a() -> AdapterSummary {
        AdapterSummary {
            name: "Discrete GPU".into(),
            driver: "Vendor Driver".into(),
            backend: ApiBackend::Vulkan,
            kind: AdapterKind::DiscreteGpu,
            max_texture_dimension_2d: 16384,
            max_storage_buffers_per_shader_stage: 8,
            has_compute: true,
            supports_rgba16f_render: true,
        }
    }

    fn base_inputs() -> ProbeInputs {
        ProbeInputs {
            preference: RendererPreference::Auto,
            crash_marker: false,
            remote_session: false,
            allow_software_gpu: false,
            timed_out: false,
            adapter: Some(hardware_tier_a()),
        }
    }

    #[test]
    fn fallback_policy_table_covers_all_cases() {
        // 1. Clean hardware adapter in Auto -> Tier A GPU
        assert_eq!(
            decide(&base_inputs()),
            Decision::UseGpu {
                tier: GpuTier::TierA,
                adapter: hardware_tier_a(),
            }
        );

        // 2. Forced CPU ignores hardware adapter
        let mut p = base_inputs();
        p.preference = RendererPreference::Cpu;
        assert!(matches!(decide(&p), Decision::UseCpu { .. }));

        // 3. Crash marker disables GPU in Auto, but forced GPU allows retry
        let mut p = base_inputs();
        p.crash_marker = true;
        assert!(matches!(decide(&p), Decision::UseCpu { .. }));
        p.preference = RendererPreference::Gpu;
        assert!(matches!(decide(&p), Decision::UseGpu { tier: GpuTier::TierA, .. }));

        // 4. Remote session chooses CPU in Auto, allows forced GPU
        let mut p = base_inputs();
        p.remote_session = true;
        assert!(matches!(decide(&p), Decision::UseCpu { .. }));
        p.preference = RendererPreference::Gpu;
        assert!(matches!(decide(&p), Decision::UseGpu { .. }));

        // 5. Probe timeout or no adapter -> CPU
        let mut p = base_inputs();
        p.timed_out = true;
        assert!(matches!(decide(&p), Decision::UseCpu { .. }));
        let mut p = base_inputs();
        p.adapter = None;
        assert!(matches!(decide(&p), Decision::UseCpu { .. }));

        // 6. Software adapters (llvmpipe, lavapipe, WARP, SwiftShader, Cpu kind) -> CPU in Auto
        for name in [
            "llvmpipe (LLVM 19.1.0, 256 bits)",
            "lavapipe",
            "Microsoft Basic Render Driver",
            "Google SwiftShader",
            "SVGA3D; build: RELEASE",
        ] {
            assert!(is_software_adapter_name(name, ""), "expected software: {name}");
            let mut p = base_inputs();
            let mut a = hardware_tier_a();
            a.name = name.into();
            p.adapter = Some(a);
            assert!(matches!(decide(&p), Decision::UseCpu { .. }), "Auto should skip {name}");
            // Forced GPU or allow_software_gpu permits software adapter
            p.allow_software_gpu = true;
            assert!(matches!(decide(&p), Decision::UseGpu { .. }));
            p.allow_software_gpu = false;
            p.preference = RendererPreference::Gpu;
            assert!(matches!(decide(&p), Decision::UseGpu { .. }));
        }

        // 7. Tier B (OpenGL downlevel, no compute, 4096 texture limit)
        let mut p = base_inputs();
        let mut gl = hardware_tier_a();
        gl.backend = ApiBackend::Gl;
        gl.has_compute = false;
        gl.supports_rgba16f_render = false;
        gl.max_texture_dimension_2d = 4096;
        p.adapter = Some(gl.clone());
        assert_eq!(decide(&p), Decision::UseGpu { tier: GpuTier::TierB, adapter: gl });

        // 8. Below 4096 texture limit -> rejected to CPU
        let mut p = base_inputs();
        let mut tiny = hardware_tier_a();
        tiny.max_texture_dimension_2d = 2048;
        p.adapter = Some(tiny);
        assert!(matches!(decide(&p), Decision::UseCpu { .. }));
    }

    #[test]
    fn loss_tracker_allows_one_reinit_then_falls_back_within_60s() {
        let mut tracker = LossTracker::default();
        let t0 = Instant::now();
        assert!(tracker.allow_reinit(t0));
        assert!(!tracker.allow_reinit(t0 + Duration::from_secs(15)));
        assert!(tracker.allow_reinit(t0 + Duration::from_secs(61)));
    }

    #[test]
    fn overlay_black_white_alpha_recovery_is_exact() {
        let (w, h) = (80i32, 40i32);
        let len = (w * h) as usize;
        let mut black = vec![0x0000_0000u32; len];
        let mut white = vec![0x00ff_ffffu32; len];
        let mut buf = Buffers::default();

        let draw = |px: &mut [u32], buf: &mut Buffers| {
            let mut c = Canvas { px, buf, w, h };
            // Opaque blue button + semi-transparent dark card
            c.rounded_rect(4, 4, 30, 20, 4.0, 0x2563eb, 0x2563eb, 1.0);
            c.rounded_rect(40, 4, 30, 20, 4.0, 0x1f2937, 0x374151, 0.5);
        };
        draw(&mut black, &mut buf);
        draw(&mut white, &mut buf);

        let mut rgba = vec![0u8; len * 4];
        recover_premultiplied_rgba(&black, &white, &mut rgba);

        // Untouched corner pixel -> fully transparent
        let p0 = 0;
        assert_eq!(&rgba[p0..p0 + 4], &[0, 0, 0, 0]);

        // Interior of opaque #2563EB button -> exact RGB, alpha 255
        let pi = (14 * w as usize + 18) * 4;
        assert_eq!(&rgba[pi..pi + 4], &[0x25, 0x63, 0xeb, 255]);

        // Interior of 50% alpha card -> alpha ~= 128 and premultiplied RGB matches black render
        let ps = (14 * w as usize + 54) * 4;
        let alpha = rgba[ps + 3];
        assert!((alpha as i32 - 128).abs() <= 2, "expected alpha ~128, got {alpha}");
        let b_px = black[14 * w as usize + 54];
        assert_eq!(rgba[ps], ((b_px >> 16) & 255) as u8);
        assert_eq!(rgba[ps + 1], ((b_px >> 8) & 255) as u8);
        assert_eq!(rgba[ps + 2], (b_px & 255) as u8);
    }

    #[test]
    fn all_gpu_wgsl_shaders_validate_offline_with_naga() {
        use crate::gpu::compute::density::DENSITY_WGSL;
        use crate::gpu::compute::esp::ESP_WGSL;
        use crate::gpu::compute::orbitals::ORBITAL_WGSL;
        use crate::render::gpu::labels::LABELS_WGSL;
        use crate::render::gpu::pathtrace::TRACE_WGSL;
        use crate::render::gpu::pipelines::impostor::{AXES_WGSL, CYLINDER_WGSL, SPHERE_WGSL};
        use crate::render::gpu::pipelines::iso_preview::ISO_PREVIEW_WGSL;
        use crate::render::gpu::pipelines::mesh::{MESH_WGSL, OIT_RESOLVE_WGSL, OUTLINE_WGSL};
        use crate::render::gpu::pipelines::post::POST_WGSL;
        use crate::render::gpu::pipelines::shadow::SHADOW_WGSL;

        let shaders = [
            ("overlay.wgsl", OVERLAY_WGSL),
            ("sphere.wgsl", SPHERE_WGSL),
            ("cylinder.wgsl", CYLINDER_WGSL),
            ("axes.wgsl", AXES_WGSL),
            ("labels.wgsl", LABELS_WGSL),
            ("mesh.wgsl", MESH_WGSL),
            ("oit_resolve.wgsl", OIT_RESOLVE_WGSL),
            ("outline.wgsl", OUTLINE_WGSL),
            ("shadow.wgsl", SHADOW_WGSL),
            ("post.wgsl", POST_WGSL),
            ("trace.wgsl", TRACE_WGSL),
            ("orbital.wgsl", ORBITAL_WGSL),
            ("density.wgsl", DENSITY_WGSL),
            ("esp.wgsl", ESP_WGSL),
            ("iso_preview.wgsl", ISO_PREVIEW_WGSL),
        ];
        for (name, src) in shaders {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name} failed to parse:\n{}", e.emit_to_string(src)));
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            let info = validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name} failed naga validation: {e:?}"));
            let mut hlsl_out = String::new();
            let hlsl_opts = naga::back::hlsl::Options::default();
            for ep in &module.entry_points {
                hlsl_out.clear();
                let pipe_opts = naga::back::hlsl::PipelineOptions {
                    entry_point: Some((ep.stage, ep.name.clone())),
                    multisampled: false,
                };
                let mut writer =
                    naga::back::hlsl::Writer::new(&mut hlsl_out, &hlsl_opts, &pipe_opts);
                writer
                    .write(&module, &info, None)
                    .unwrap_or_else(|e| panic!("{name} ({}) failed HLSL translation: {e:?}", ep.name));
                assert!(!hlsl_out.is_empty());
            }
        }
        let ids = crate::gpu::compute::kernels::KernelId::ALL;
        assert_eq!(ids.len(), 13, "expected 13 KernelId::ALL variants");
        for id in ids {
            let src = crate::gpu::compute::kernels::kernel_source(id);
            match id {
                crate::gpu::compute::kernels::KernelId::EspMultipolePoints => {
                    assert!(src.contains("fn cs_esp_multipole_points"));
                    assert!(src.contains("const WG_POINTS: u32 = 64u;"));
                }
                crate::gpu::compute::kernels::KernelId::EspMultipoleGrid => {
                    assert!(src.contains("fn cs_esp_multipole_grid"));
                    assert!(src.contains("const WG_GRID_Z: u32 = 4u;"));
                }
                crate::gpu::compute::kernels::KernelId::EspTier0Points => {
                    assert!(src.contains("fn cs_esp_tier0_points"));
                    assert!(src.contains("const WG_POINTS: u32 = 64u;"));
                }
                crate::gpu::compute::kernels::KernelId::EspTier0Grid => {
                    assert!(src.contains("fn cs_esp_tier0_grid"));
                    assert!(src.contains("const WG_GRID_Z: u32 = 4u;"));
                }
                crate::gpu::compute::kernels::KernelId::EspTier1Points => {
                    assert!(src.contains("const WMAX: u32 = 35u;"));
                    assert!(src.contains("fn eval_pair_l4("));
                    assert!(src.contains("const WG_POINTS: u32 = 64u;"));
                }
                crate::gpu::compute::kernels::KernelId::EspTier1Grid => {
                    assert!(src.contains("const WMAX: u32 = 35u;"));
                    assert!(src.contains("fn eval_pair_l4("));
                    assert!(src.contains("const WG_GRID_Z: u32 = 4u;"));
                }
                crate::gpu::compute::kernels::KernelId::EspTier2Points => {
                    assert!(src.contains("const WMAX: u32 = 165u;"));
                    assert!(src.contains("const PAIR_TILE: u32 = 16u;"));
                    assert!(src.contains("fn eval_pair_rys_l8("));
                    assert!(!src.contains("r_buf"));
                    assert!(src.contains("const WG_POINTS: u32 = 64u;"));
                }
                crate::gpu::compute::kernels::KernelId::EspTier2Grid => {
                    assert!(src.contains("const WMAX: u32 = 165u;"));
                    assert!(src.contains("const PAIR_TILE: u32 = 16u;"));
                    assert!(src.contains("fn eval_pair_rys_l8("));
                    assert!(!src.contains("r_buf"));
                    assert!(src.contains("const WG_GRID_Z: u32 = 4u;"));
                }
                crate::gpu::compute::kernels::KernelId::EspTier3Points => {
                    assert!(src.contains("const WMAX: u32 = 455u;"));
                    assert!(src.contains("const PAIR_TILE: u32 = 4u;"));
                    assert!(src.contains("fn eval_pair_rys_l12("));
                    assert!(!src.contains("r_buf"));
                    assert!(src.contains("const WG_POINTS: u32 = 64u;"));
                }
                crate::gpu::compute::kernels::KernelId::EspTier3Grid => {
                    assert!(src.contains("const WMAX: u32 = 455u;"));
                    assert!(src.contains("const PAIR_TILE: u32 = 4u;"));
                    assert!(src.contains("fn eval_pair_rys_l12("));
                    assert!(!src.contains("r_buf"));
                    assert!(src.contains("const WG_GRID_Z: u32 = 4u;"));
                }
                _ => {}
            }
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{id:?} failed to parse:\n{}", e.emit_to_string(&src)));
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            let info = validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("{id:?} failed naga validation: {e:?}"));
            let (ep_name, bindings): (&str, &[u32]) = match id {
                crate::gpu::compute::kernels::KernelId::OrbitalGrid => ("cs_orbital", &[0, 1, 2, 3, 4, 5]),
                crate::gpu::compute::kernels::KernelId::DensityOrbitalsGrid => {
                    ("cs_density_orbitals", &[0, 1, 2, 3, 4, 5, 6])
                }
                crate::gpu::compute::kernels::KernelId::DensityMatrixGrid => {
                    ("cs_density_matrix", &[0, 1, 2, 3, 4, 5, 6, 7])
                }
                crate::gpu::compute::kernels::KernelId::EspMultipolePoints => {
                    ("cs_esp_multipole_points", &[0, 1, 2, 3, 5, 8, 10, 11])
                }
                crate::gpu::compute::kernels::KernelId::EspMultipoleGrid => {
                    ("cs_esp_multipole_grid", &[0, 2, 3, 5, 8, 10, 11])
                }
                crate::gpu::compute::kernels::KernelId::EspTier0Points => {
                    ("cs_esp_tier0_points", &[0, 1, 2, 3, 4, 5, 6, 8, 9])
                }
                crate::gpu::compute::kernels::KernelId::EspTier1Points => {
                    ("cs_esp_tier_points", &[0, 1, 2, 3, 4, 5, 6, 8, 9])
                }
                crate::gpu::compute::kernels::KernelId::EspTier2Points
                | crate::gpu::compute::kernels::KernelId::EspTier3Points => {
                    ("cs_esp_tier_points", &[0, 1, 2, 3, 4, 5, 6, 8, 12])
                }
                crate::gpu::compute::kernels::KernelId::EspTier0Grid => {
                    ("cs_esp_tier0_grid", &[0, 2, 3, 4, 5, 6, 8, 9])
                }
                crate::gpu::compute::kernels::KernelId::EspTier1Grid => {
                    ("cs_esp_tier_grid", &[0, 2, 3, 4, 5, 6, 8, 9])
                }
                crate::gpu::compute::kernels::KernelId::EspTier2Grid
                | crate::gpu::compute::kernels::KernelId::EspTier3Grid => {
                    ("cs_esp_tier_grid", &[0, 2, 3, 4, 5, 6, 8, 12])
                }
            };
            let mut binding_map = naga::back::hlsl::BindingMap::default();
            for &b in bindings {
                binding_map.insert(
                    naga::ResourceBinding { group: 0, binding: b },
                    naga::back::hlsl::BindTarget {
                        space: 0,
                        register: b,
                        binding_array_size: None,
                        dynamic_storage_buffer_offsets_index: None,
                        restrict_indexing: true,
                    },
                );
            }
            let hlsl_opts = naga::back::hlsl::Options {
                fake_missing_bindings: false,
                binding_map,
                ..naga::back::hlsl::Options::default()
            };
            let pipe_opts = naga::back::hlsl::PipelineOptions {
                entry_point: Some((naga::ShaderStage::Compute, ep_name.to_string())),
                multisampled: false,
            };
            let mut hlsl_out = String::new();
            let mut writer = naga::back::hlsl::Writer::new(&mut hlsl_out, &hlsl_opts, &pipe_opts);
            writer
                .write(&module, &info, None)
                .unwrap_or_else(|e| panic!("{id:?} failed DX12 HLSL translation: {e:?}"));
            assert!(!hlsl_out.is_empty());
        }
    }

    #[test]
    fn esp_kernels_dx12_hlsl_avoid_warp_fxc_crash_patterns() {
        use crate::gpu::compute::kernels::{KernelId, kernel_source};

        type EspHlslCase = (KernelId, &'static str, &'static [(u32, u32)]);
        let esp_cases: &[EspHlslCase] = &[
            // (binding, dx12 register within its CBV/SRV/UAV class)
            (
                KernelId::EspMultipolePoints,
                "cs_esp_multipole_points",
                &[(0, 0), (1, 0), (2, 1), (3, 2), (5, 0), (8, 1), (10, 3), (11, 4)],
            ),
            (
                KernelId::EspMultipoleGrid,
                "cs_esp_multipole_grid",
                &[(0, 0), (2, 0), (3, 1), (5, 0), (8, 1), (10, 2), (11, 3)],
            ),
            (
                KernelId::EspTier0Points,
                "cs_esp_tier0_points",
                &[(0, 0), (1, 0), (2, 1), (3, 2), (4, 3), (5, 0), (6, 4), (8, 1), (9, 5)],
            ),
            (
                KernelId::EspTier0Grid,
                "cs_esp_tier0_grid",
                &[(0, 0), (2, 0), (3, 1), (4, 2), (5, 0), (6, 3), (8, 1), (9, 4)],
            ),
            (
                KernelId::EspTier1Points,
                "cs_esp_tier_points",
                &[(0, 0), (1, 0), (2, 1), (3, 2), (4, 3), (5, 0), (6, 4), (8, 1), (9, 5)],
            ),
            (
                KernelId::EspTier1Grid,
                "cs_esp_tier_grid",
                &[(0, 0), (2, 0), (3, 1), (4, 2), (5, 0), (6, 3), (8, 1), (9, 4)],
            ),
            (
                KernelId::EspTier2Points,
                "cs_esp_tier_points",
                &[(0, 0), (1, 0), (2, 1), (3, 2), (4, 3), (5, 0), (6, 4), (8, 1), (12, 5)],
            ),
            (
                KernelId::EspTier2Grid,
                "cs_esp_tier_grid",
                &[(0, 0), (2, 0), (3, 1), (4, 2), (5, 0), (6, 3), (8, 1), (12, 4)],
            ),
            (
                KernelId::EspTier3Points,
                "cs_esp_tier_points",
                &[(0, 0), (1, 0), (2, 1), (3, 2), (4, 3), (5, 0), (6, 4), (8, 1), (12, 5)],
            ),
            (
                KernelId::EspTier3Grid,
                "cs_esp_tier_grid",
                &[(0, 0), (2, 0), (3, 1), (4, 2), (5, 0), (6, 3), (8, 1), (12, 4)],
            ),
        ];

        for &(id, ep_name, bindings) in esp_cases {
            let src = kernel_source(id);
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{id:?} failed to parse:\n{}", e.emit_to_string(&src)));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{id:?} failed naga validation: {e:?}"));

            for sm in [
                naga::back::hlsl::ShaderModel::V5_1,
                naga::back::hlsl::ShaderModel::V6_5,
            ] {
                let mut binding_map = naga::back::hlsl::BindingMap::default();
                for &(b, reg) in bindings {
                    binding_map.insert(
                        naga::ResourceBinding { group: 0, binding: b },
                        naga::back::hlsl::BindTarget {
                            space: 0,
                            register: reg,
                            binding_array_size: None,
                            dynamic_storage_buffer_offsets_index: None,
                            restrict_indexing: false,
                        },
                    );
                }
                // Match wgpu-hal DX12 pipeline layout Naga options (`device.rs:1553-1575`).
                let hlsl_opts = naga::back::hlsl::Options {
                    shader_model: sm,
                    binding_map,
                    fake_missing_bindings: false,
                    special_constants_binding: None,
                    immediates_target: None,
                    dynamic_storage_buffer_offsets_targets: Default::default(),
                    zero_initialize_workgroup_memory: true,
                    restrict_indexing: true,
                    sampler_heap_target: Default::default(),
                    sampler_buffer_binding_map: Default::default(),
                    external_texture_binding_map: Default::default(),
                    force_loop_bounding: true,
                    task_dispatch_limits: None,
                    mesh_shader_primitive_indices_clamp: true,
                    ray_query_initialization_tracking: true,
                };
                let pipe_opts = naga::back::hlsl::PipelineOptions {
                    entry_point: Some((naga::ShaderStage::Compute, ep_name.to_string())),
                    multisampled: false,
                };
                let mut hlsl = String::new();
                let mut writer = naga::back::hlsl::Writer::new(&mut hlsl, &hlsl_opts, &pipe_opts);
                writer
                    .write(&module, &info, None)
                    .unwrap_or_else(|e| panic!("{id:?} ({sm:?}) failed DX12 HLSL write: {e:?}"));

                assert!(
                    !hlsl.contains("groupshared GpuHermitePair")
                        && !hlsl.contains("groupshared GpuMultipoleNode")
                        && !hlsl.contains("groupshared GpuCluster"),
                    "{id:?} ({sm:?}) must keep groupshared memory free of custom structs (avoids WARP JITBaseVariable::OptimizeCopy crash)"
                );
                assert!(
                    !hlsl.contains("struct Fx96"),
                    "{id:?} ({sm:?}) must represent Fx96 as native uint4 rather than a custom struct"
                );
                assert!(
                    !hlsl.contains("float buf_b[") && !hlsl.contains("float r_b["),
                    "{id:?} ({sm:?}) must use single-buffer in-place Hermite recurrence"
                );
                match id {
                    KernelId::EspMultipolePoints | KernelId::EspMultipoleGrid => {
                        assert!(
                            !hlsl.contains("boys_table") && !hlsl.contains("eval_pair"),
                            "{id:?} ({sm:?}) must not include dead Boys/Hermite pair functions"
                        );
                    }
                    KernelId::EspTier0Points
                    | KernelId::EspTier0Grid
                    | KernelId::EspTier1Points
                    | KernelId::EspTier1Grid => {
                        assert!(
                            !hlsl.contains("eval_pair_tier(") && !hlsl.contains("r_buf"),
                            "{id:?} ({sm:?}) must remain register-only without high-L array helpers"
                        );
                    }
                    _ => {
                        let expected_rys_reg = if matches!(
                            id,
                            KernelId::EspTier2Points | KernelId::EspTier3Points
                        ) {
                            "register(t5)"
                        } else {
                            "register(t4)"
                        };
                        assert!(
                            hlsl.contains("rys_tab")
                                && hlsl.contains(expected_rys_reg)
                                && !hlsl.contains("register(t12)"),
                            "{id:?} ({sm:?}) must bind rys_tab (@binding(12)) to compact DX12 SRV {expected_rys_reg}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn esp_tier23_hlsl_stays_compact_for_fxc() {
        use crate::gpu::compute::kernels::{KernelId, kernel_source};

        type Tier23HlslCase = (KernelId, &'static str, &'static [(u32, u32)], usize);
        let cases: &[Tier23HlslCase] = &[
            (
                KernelId::EspTier2Points,
                "cs_esp_tier_points",
                &[(0, 0), (1, 0), (2, 1), (3, 2), (4, 3), (5, 0), (6, 4), (8, 1), (12, 5)],
                55_000,
            ),
            (
                KernelId::EspTier2Grid,
                "cs_esp_tier_grid",
                &[(0, 0), (2, 0), (3, 1), (4, 2), (5, 0), (6, 3), (8, 1), (12, 4)],
                55_000,
            ),
            (
                KernelId::EspTier3Points,
                "cs_esp_tier_points",
                &[(0, 0), (1, 0), (2, 1), (3, 2), (4, 3), (5, 0), (6, 4), (8, 1), (12, 5)],
                105_000,
            ),
            (
                KernelId::EspTier3Grid,
                "cs_esp_tier_grid",
                &[(0, 0), (2, 0), (3, 1), (4, 2), (5, 0), (6, 3), (8, 1), (12, 4)],
                105_000,
            ),
        ];

        for &(id, ep_name, bindings, max_hlsl_bytes) in cases {
            let src = kernel_source(id);
            assert!(
                src.contains("ri < n_roots"),
                "{id:?} must use dynamic n_roots loop bound so FXC does not 7x-unroll high-l Rys contractions"
            );
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{id:?} parse failed:\n{}", e.emit_to_string(&src)));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{id:?} validate failed: {e:?}"));

            let mut binding_map = naga::back::hlsl::BindingMap::default();
            for &(b, reg) in bindings {
                binding_map.insert(
                    naga::ResourceBinding { group: 0, binding: b },
                    naga::back::hlsl::BindTarget {
                        space: 0,
                        register: reg,
                        binding_array_size: None,
                        dynamic_storage_buffer_offsets_index: None,
                        restrict_indexing: false,
                    },
                );
            }
            let hlsl_opts = naga::back::hlsl::Options {
                shader_model: naga::back::hlsl::ShaderModel::V5_1,
                binding_map,
                fake_missing_bindings: false,
                zero_initialize_workgroup_memory: true,
                restrict_indexing: true,
                force_loop_bounding: false,
                ..naga::back::hlsl::Options::default()
            };
            let pipe_opts = naga::back::hlsl::PipelineOptions {
                entry_point: Some((naga::ShaderStage::Compute, ep_name.to_string())),
                multisampled: false,
            };
            let mut hlsl = String::new();
            let mut writer = naga::back::hlsl::Writer::new(&mut hlsl, &hlsl_opts, &pipe_opts);
            writer
                .write(&module, &info, None)
                .unwrap_or_else(|e| panic!("{id:?} SM5.1 HLSL write failed: {e:?}"));

            eprintln!(
                "{id:?}: wgsl_bytes={} hlsl_bytes={} hlsl_lines={}",
                src.len(),
                hlsl.len(),
                hlsl.lines().count()
            );
            assert_eq!(
                hlsl.matches("eval_pair_dense(").count(),
                2,
                "{id:?} HLSL must have exactly 1 definition + 1 call site of eval_pair_dense (avoiding 2x FXC inline duplication)"
            );
            assert!(
                !hlsl.contains("sz_"),
                "{id:?} HLSL must not declare hundreds of mutable sz_t_u local variables"
            );
            assert!(
                hlsl.len() <= max_hlsl_bytes,
                "{id:?} SM5.1 HLSL size {} exceeds FXC-friendly budget {}",
                hlsl.len(),
                max_hlsl_bytes
            );
        }
    }

    #[test]
    fn quad_wireframe_index_extractor_skips_interior_diagonals() {
        use crate::render::gpu::buffers::build_quad_wireframe_indices;
        // One quad split into two triangles ([0,1,2], [0,2,3]) -> 4 perimeter edges = 8 indices
        let tris = [[0u32, 1, 2], [0, 2, 3]];
        let edges = build_quad_wireframe_indices(&tris);
        assert_eq!(edges, vec![0, 1, 1, 2, 2, 3, 3, 0]);
    }

    #[test]
    fn gpu_headless_parity_with_cpu_when_adapter_available() {
        use crate::app::tests::load_xyz;
        use crate::app::Style;
        use crate::render::gpu::{create_headless_device, GpuRenderer};

        let Some((device, queue, tier)) = create_headless_device() else {
            // Headless environment without Vulkan/GL/DX12/Metal driver: skip cleanly.
            return;
        };

        let mut renderer = GpuRenderer::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            tier,
        )
        .expect("GpuRenderer creation failed on available adapter");

        let mut app = load_xyz(
            "4\n\n\
             C  0.00  0.00  0.00\n\
             O  1.22  0.00  0.00\n\
             H -0.60  0.94  0.00\n\
             H -0.60 -0.94  0.00\n",
        );
        app.view.show_menu = false;
        app.view.axes = false;
        app.view.style = Style::BallAndStick;
        app.rotate(0.3, 0.4);

        let (w, h) = (240i32, 180i32);
        // Pure 3D CPU render (for_export = true hides collapsed menu header pill)
        let cpu_px = app.render_offscreen_via_backend(w, h, 1.0, 1.0, true, None);
        let gpu_px = app
            .render_headless_gpu(&mut renderer, &device, &queue, w as u32, h as u32)
            .expect("GPU offscreen render failed");

        let mut inter = 0usize;
        let mut union = 0usize;
        for (&c, &g) in cpu_px.iter().zip(&gpu_px) {
            let cm = c != 0xffffff;
            let gm = g != 0xffffff;
            if cm && gm {
                inter += 1;
            }
            if cm || gm {
                union += 1;
            }
        }
        assert!(union > 500, "rendered scene should be non-blank (union={union})");
        let iou = inter as f64 / union as f64;
        assert!(
            iou >= 0.94,
            "GPU vs CPU silhouette IoU too low: {iou:.4} (inter={inter}, union={union})"
        );
    }

    #[test]
    fn gpu_pbr_materials_and_auto_metal_preserve_exact_background_color() {
        use crate::app::tests::load_xyz;
        use crate::render::gpu::{create_headless_device, GpuRenderer};
        use crate::render::material::{BackgroundStyle, MaterialPreset};

        let Some((device, queue, tier)) = create_headless_device() else {
            return;
        };

        let mut renderer = GpuRenderer::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            tier,
        )
        .expect("GpuRenderer creation failed");

        let mut app = load_xyz("2\n\nFe 0.0 0.0 0.0\nC 1.8 0.0 0.0\n");
        app.view.show_menu = false;
        app.view.axes = false;

        let (w, h) = (120u32, 90u32);
        let cases: &[(&str, bool, MaterialPreset, BackgroundStyle, f32, u32)] = &[
            ("auto-metal white", true, MaterialPreset::Plastic, BackgroundStyle::Solid(0xffffff), 1.0, 0xffffff),
            ("metal preset white", false, MaterialPreset::Metal, BackgroundStyle::Solid(0xffffff), 1.0, 0xffffff),
            ("gold preset white low exposure", false, MaterialPreset::Gold, BackgroundStyle::Solid(0xffffff), 0.5, 0xffffff),
            ("matte preset light gray", false, MaterialPreset::Matte, BackgroundStyle::Solid(0xf1f5f9), 1.0, 0xf1f5f9),
            ("chrome preset dark slate", false, MaterialPreset::Chrome, BackgroundStyle::Solid(0x0f172a), 1.4, 0x0f172a),
        ];

        for &(label, auto_metal, mat, bg, exposure, expected_rgb) in cases {
            app.render_settings.metal_elements_auto = auto_metal;
            app.render_settings.atom_material = mat;
            app.render_settings.bond_material = mat;
            app.render_settings.background = bg;
            app.render_settings.exposure = exposure;
            app.bump_style_rev();

            let px = app
                .render_headless_gpu(&mut renderer, &device, &queue, w, h)
                .expect("GPU offscreen render failed");
            // Check all 4 corners (pure background)
            for &(cx, cy) in &[(1u32, 1u32), (w - 2, 1), (1, h - 2), (w - 2, h - 2)] {
                let got = px[(cy * w + cx) as usize];
                let dr = (((got >> 16) & 255) as i32 - ((expected_rgb >> 16) & 255) as i32).abs();
                let dg = (((got >> 8) & 255) as i32 - ((expected_rgb >> 8) & 255) as i32).abs();
                let db = ((got & 255) as i32 - (expected_rgb & 255) as i32).abs();
                assert!(
                    dr <= 1 && dg <= 1 && db <= 1,
                    "{label}: corner ({cx},{cy}) expected #{expected_rgb:06x}, got #{got:06x}"
                );
            }
        }

        // Fast GPU tiled export (5-sample centered RGSS, force_ultra = false) preserves PBR materials & dark slate background
        app.render_settings.atom_material = MaterialPreset::Gold;
        app.render_settings.background = BackgroundStyle::Solid(0x0f172a);
        app.bump_style_rev();
        app.sync_scene_cache(true);
        let cam = app.make_camera(w as i32, h as i32, 1.0, None);
        let frame = app.build_frame(cam, &[], None);
        let fast_img = crate::render::gpu::tiled::render_tiled_hq(
            &device, &queue, tier, 2048, &frame, w, h, 5, false, false,
        )
        .expect("GPU fast tiled export failed");
        assert_eq!(fast_img.len(), (w * h) as usize);
        let corner = fast_img[(w + 1) as usize];
        assert!(
            (corner[0] * 255.0 - 0x0f as f32).abs() <= 1.5
                && (corner[1] * 255.0 - 0x17 as f32).abs() <= 1.5
                && (corner[2] * 255.0 - 0x2a as f32).abs() <= 1.5,
            "fast tiled export corner expected #0f172a, got {:?}",
            corner
        );

        // Default Headlight + Plastic mode on Tier A gets smooth AA edges in BOTH single-sample FXAA and 5-sample RGSS
        if tier == GpuTier::TierA {
            app.render_settings = crate::render::material::RenderSettings::default();
            app.bump_style_rev();
            let px_fxaa = app
                .render_headless_gpu_samples(&mut renderer, &device, &queue, w, h, 1)
                .expect("Headlight FXAA render failed");
            let px_rgss = app
                .render_headless_gpu_samples(&mut renderer, &device, &queue, w, h, 5)
                .expect("Headlight 5-sample RGSS render failed");
            // Corner background stays exact #FFFFFF
            assert_eq!(px_fxaa[(w + 1) as usize], 0xffffff);
            assert_eq!(px_rgss[(w + 1) as usize], 0xffffff);
            // Count smooth anti-aliased boundary pixels blended against white background (bright gray/tint != 0xffffff)
            let count_aa_edge = |px: &[u32]| -> usize {
                px.iter()
                    .filter(|&&c| {
                        if c == 0xffffff {
                            return false;
                        }
                        let r = (c >> 16) & 255;
                        let g = (c >> 8) & 255;
                        let b = c & 255;
                        r > 180 && g > 180 && b > 180
                    })
                    .count()
            };
            assert!(
                count_aa_edge(&px_fxaa) >= 20,
                "Headlight FXAA should smooth silhouette edges against white background"
            );
            assert!(
                count_aa_edge(&px_rgss) >= 20,
                "Headlight 5-sample RGSS should smooth silhouette edges against white background"
            );

            // Volumetric 3D surfaces respond to Render & Camera Lighting direction and Soft Shadows
            let surf_pos = [
                [-1.5f32, -1.5, 0.0],
                [ 1.5, -1.5, 0.0],
                [ 1.5,  1.5, 0.0],
                [-1.5,  1.5, 0.0],
            ];
            let surf_nrm = [[0.0f32, 0.0, 1.0]; 4];
            let surf_tri = [[0u32, 1, 2], [0, 2, 3]];
            let surf_col = [0x3b82f6u32];
            let sd = crate::render::scene::SurfaceDraw {
                pos: &surf_pos,
                nrm: &surf_nrm,
                tri: &surf_tri,
                colors: &surf_col,
                material: crate::render::mesh_raster::MeshMaterial {
                    opacity: 0.75,
                    ambient: 0.28,
                    diffuse: 0.72,
                    specular: 0.35,
                    shininess: 32.0,
                    rim_strength: 0.35,
                    cel_bands: 0,
                    flat_shading: false,
                    all_layers: true,
                    mesh_overlay: false,
                    surface_id: 1,
                },
                outline: crate::render::mesh_raster::OutlineSpec::default(),
                wireframe: false,
                dots: false,
            };
            app.render_settings.light_preset = LightPreset::Sunlight;
            app.render_settings.key_azimuth_deg = -35.0;
            app.render_settings.key_elevation_deg = 30.0;
            app.render_settings.key_intensity = 1.8;
            app.render_settings.shadows = false;
            app.sync_scene_cache(true);
            let cam = app.make_camera(w as i32, h as i32, 1.0, None);
            let sdraws = [sd];
            let frame_bright = app.build_frame(cam, &sdraws, None);
            let px_bright = renderer
                .render_offscreen_rgb_samples(&device, &queue, w, h, &frame_bright, 1)
                .expect("Surface bright Sunlight render failed");

            app.render_settings.key_intensity = 0.25;
            let frame_dim = app.build_frame(cam, &sdraws, None);
            let px_dim = renderer
                .render_offscreen_rgb_samples(&device, &queue, w, h, &frame_dim, 1)
                .expect("Surface dim Sunlight render failed");
            assert_ne!(
                px_bright, px_dim,
                "3D transparent surface should respond to Render & Camera lighting intensity"
            );

            // Enable soft shadows and confirm shadow pass + surface shader validate and render cleanly
            app.render_settings.key_intensity = 1.5;
            app.render_settings.shadows = true;
            let frame_sh = app.build_frame(cam, &sdraws, None);
            let px_sh = renderer
                .render_offscreen_rgb_samples(&device, &queue, w, h, &frame_sh, 1)
                .expect("Surface soft shadow render failed");
            assert_eq!(px_sh.len(), (w * h) as usize);
        }
    }

    #[test]
    fn gpu_headlight_orbital_surfaces_stay_invariant_across_atom_bond_materials() {
        use crate::app::tests::load_xyz;
        use crate::chem::grid::{FieldKind, ScalarGrid, ANG_TO_BOHR};
        use crate::render::gpu::{create_headless_device, GpuRenderer};
        use crate::render::material::{LightPreset, MaterialPreset, RenderSettings};
        use crate::render::mesh_raster::{MeshMaterial, OutlineSpec};
        use crate::render::scene::{IsoPreviewSpec, SurfaceDraw};

        let Some((device, queue, tier)) = create_headless_device() else {
            eprintln!("SKIP: no headless wgpu adapter available");
            return;
        };
        eprintln!("Running orbital material invariance test on {tier:?}");

        let (w, h) = (160u32, 160u32);
        let mut renderer = GpuRenderer::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            tier,
        )
        .expect("GpuRenderer creation failed");

        // Place atoms/bond strictly in the lower half (world y < 0 => screen y > h/2)
        // and orbital lobes strictly in the upper half (world y > 0 => screen y < h/2).
        let mut app = load_xyz("2\n\nFe -0.75 0.0 0.0\nC 0.75 0.0 0.0\n");
        app.mol.atoms[0].p = [-0.75, -2.0, 0.0];
        app.mol.atoms[1].p = [0.75, -2.0, 0.0];
        app.view.size = 4.2;
        app.scene_cache.revs.geometry += 1;
        app.view.show_menu = false;
        app.view.axes = false;
        app.render_settings = RenderSettings::default();
        assert_eq!(app.render_settings.light_preset, LightPreset::Headlight);
        assert!(app.render_settings.camera_fixed_lights);

        // Curved front lobe (+, blue #2563eb) and slightly offset back lobe (-, red #dc2626) in upper half
        let pos_a = [
            [-1.8f32, 1.0, 0.3],
            [0.4, 1.0, 0.5],
            [0.4, 2.8, 0.2],
            [-1.8, 2.8, 0.1],
        ];
        let nrm_a = [
            [-0.45f32, -0.35, 0.82],
            [0.30, -0.30, 0.91],
            [0.35, 0.40, 0.85],
            [-0.40, 0.45, 0.80],
        ];
        let pos_b = [
            [-0.4f32, 1.1, -0.4],
            [1.8, 1.1, -0.2],
            [1.8, 2.9, -0.3],
            [-0.4, 2.9, -0.5],
        ];
        let nrm_b = [
            [-0.30f32, -0.40, 0.87],
            [0.45, -0.35, 0.82],
            [0.40, 0.45, 0.80],
            [-0.35, 0.40, 0.85],
        ];
        let tri = [[0u32, 1, 2], [0, 2, 3]];
        let col_pos = [0x2563ebu32];
        let col_neg = [0xdc2626u32];

        let base_mat = MeshMaterial {
            opacity: 0.85,
            ambient: 0.32,
            diffuse: 0.68,
            specular: 0.35,
            shininess: 12.0,
            rim_strength: 0.15,
            cel_bands: 0,
            flat_shading: false,
            all_layers: false,
            mesh_overlay: false,
            surface_id: 1,
        };

        let upper_rows = (h / 2 - 10) as usize;
        let upper_end = upper_rows * (w as usize);
        let lower_start = ((h / 2 + 10) as usize) * (w as usize);

        let assert_upper_matches =
            |mode_label: &str, mat_label: &str, min_px: usize, base_px: &[u32], test_px: &[u32]| {
                let non_white = base_px[..upper_end].iter().filter(|&&c| c != 0xffffff).count();
                assert!(
                    non_white >= min_px,
                    "{mode_label}: upper half must contain visible surface pixels (got {non_white}, min {min_px})"
                );
                for idx in 0..upper_end {
                    let a = base_px[idx];
                    let b = test_px[idx];
                    let dr = (((a >> 16) & 255) as i32 - ((b >> 16) & 255) as i32).abs();
                    let dg = (((a >> 8) & 255) as i32 - ((b >> 8) & 255) as i32).abs();
                    let db = ((a & 255) as i32 - (b & 255) as i32).abs();
                    assert!(
                        dr <= 1 && dg <= 1 && db <= 1,
                        "{mode_label} ({mat_label}): pixel ({}, {}) changed from #{a:06x} (Plastic) to #{b:06x}",
                        idx % (w as usize),
                        idx / (w as usize),
                    );
                }
            };

        let presets_to_check = [
            ("Metal", MaterialPreset::Metal, false),
            ("Gold", MaterialPreset::Gold, false),
            ("Glass", MaterialPreset::Glass, false),
            ("Toon", MaterialPreset::Toon, false),
            ("Flat", MaterialPreset::Flat, false),
            ("Auto-Metal", MaterialPreset::Plastic, true),
        ];

        // Check 1: FrontLayer semi-transparent orbital (default orbital opacity = 0.85) + outline, 1spp & 5spp
        let front_draws = [
            SurfaceDraw {
                pos: &pos_a,
                nrm: &nrm_a,
                tri: &tri,
                colors: &col_pos,
                material: base_mat,
                outline: OutlineSpec {
                    enabled: true,
                    width_px: 1.5,
                    color: 0x1e293b,
                },
                wireframe: false,
                dots: false,
            },
            SurfaceDraw {
                pos: &pos_b,
                nrm: &nrm_b,
                tri: &tri,
                colors: &col_neg,
                material: MeshMaterial {
                    surface_id: 2,
                    ..base_mat
                },
                outline: OutlineSpec::default(),
                wireframe: false,
                dots: false,
            },
        ];

        // Check 2: AllLayers (WBOIT) overlapping semi-transparent orbital lobes
        let oit_mat = MeshMaterial {
            all_layers: true,
            ..base_mat
        };
        let oit_draws = [
            SurfaceDraw {
                pos: &pos_a,
                nrm: &nrm_a,
                tri: &tri,
                colors: &col_pos,
                material: oit_mat,
                outline: OutlineSpec::default(),
                wireframe: false,
                dots: false,
            },
            SurfaceDraw {
                pos: &pos_b,
                nrm: &nrm_b,
                tri: &tri,
                colors: &col_neg,
                material: oit_mat,
                outline: OutlineSpec::default(),
                wireframe: false,
                dots: false,
            },
        ];

        // Check 3: Wireframe (Mesh) & Check 4: Dots surface modes
        let wire_draws = [SurfaceDraw {
            pos: &pos_a,
            nrm: &nrm_a,
            tri: &tri,
            colors: &col_pos,
            material: base_mat,
            outline: OutlineSpec::default(),
            wireframe: true,
            dots: false,
        }];
        let dot_draws = [SurfaceDraw {
            pos: &pos_a,
            nrm: &nrm_a,
            tri: &tri,
            colors: &col_pos,
            material: base_mat,
            outline: OutlineSpec::default(),
            wireframe: false,
            dots: true,
        }];

        for &(mode_label, draws, spp, min_px) in &[
            ("FrontLayer 1spp", &front_draws[..], 1u32, 80usize),
            ("FrontLayer 5spp", &front_draws[..], 5u32, 80usize),
            ("AllLayers WBOIT 1spp", &oit_draws[..], 1u32, 80usize),
            ("Wireframe 1spp", &wire_draws[..], 1u32, 60usize),
            ("Dots 1spp", &dot_draws[..], 1u32, 20usize),
        ] {
            app.render_settings.atom_material = MaterialPreset::Plastic;
            app.render_settings.bond_material = MaterialPreset::Plastic;
            app.render_settings.metal_elements_auto = false;
            app.bump_style_rev();
            app.sync_scene_cache(false);
            let cam = app.make_camera(w as i32, h as i32, 1.0, None);
            let base_frame = app.build_frame(cam, draws, None);
            let base_px = renderer
                .render_offscreen_rgb_samples(&device, &queue, w, h, &base_frame, spp)
                .expect("Plastic baseline surface render failed");

            for &(mat_label, preset, auto_metal) in &presets_to_check {
                app.render_settings.atom_material = preset;
                app.render_settings.bond_material = preset;
                app.render_settings.metal_elements_auto = auto_metal;
                app.bump_style_rev();
                app.sync_scene_cache(false);
                let frame = app.build_frame(cam, draws, None);
                let test_px = renderer
                    .render_offscreen_rgb_samples(&device, &queue, w, h, &frame, spp)
                    .expect("Non-Plastic surface render failed");

                assert_upper_matches(mode_label, mat_label, min_px, &base_px, &test_px);
                if preset == MaterialPreset::Gold {
                    assert_ne!(
                        &base_px[lower_start..],
                        &test_px[lower_start..],
                        "{mode_label}: switching atoms/bonds to Gold must still change atom/bond pixels"
                    );
                }
            }
        }

        // Check 5: Live 3D-texture ray-marched IsoPreview (active while dragging Isovalue slider)
        let dims = [16usize, 16, 16];
        let step_b = 0.22 * ANG_TO_BOHR;
        let origin_b = [-1.65 * ANG_TO_BOHR, 0.5 * ANG_TO_BOHR, -1.65 * ANG_TO_BOHR];
        let mut gdata = vec![0.0f32; dims[0] * dims[1] * dims[2]];
        for ix in 0..dims[0] {
            let x = -1.65 + ix as f32 * 0.22;
            for iy in 0..dims[1] {
                let y = 0.5 + iy as f32 * 0.22;
                for iz in 0..dims[2] {
                    let z = -1.65 + iz as f32 * 0.22;
                    let r2_pos = (x + 0.65) * (x + 0.65) + (y - 2.0) * (y - 2.0) + z * z;
                    let r2_neg = (x - 0.65) * (x - 0.65) + (y - 2.0) * (y - 2.0) + z * z;
                    let val = (-2.2 * r2_pos).exp() - (-2.2 * r2_neg).exp();
                    gdata[(ix * dims[1] + iy) * dims[2] + iz] = val;
                }
            }
        }
        let grid = ScalarGrid {
            origin: origin_b,
            axes: [[step_b, 0.0, 0.0], [0.0, step_b, 0.0], [0.0, 0.0, step_b]],
            dims,
            data: gdata,
            kind: FieldKind::Orbital,
            label: "p-orbital".into(),
            periodic: false,
            native_ev: false,
            wf_gen: None,
            min_val: -1.0,
            max_val: 1.0,
        };
        let make_iso_spec = || IsoPreviewSpec {
            grid: &grid,
            mol_origin_ang: [0.0, 0.0, 0.0],
            iso: 0.25,
            lobe_mode: 0,
            pos_color: 0x2563eb,
            neg_color: 0xdc2626,
            opacity: 0.85,
            ambient: 0.32,
            diffuse: 0.68,
            specular: 0.35,
            shininess: 12.0,
            rim_strength: 0.15,
        };

        app.render_settings.atom_material = MaterialPreset::Plastic;
        app.render_settings.bond_material = MaterialPreset::Plastic;
        app.render_settings.metal_elements_auto = false;
        app.bump_style_rev();
        app.sync_scene_cache(false);
        let cam = app.make_camera(w as i32, h as i32, 1.0, None);
        let mut base_iso_frame = app.build_frame(cam, &[], None);
        base_iso_frame.iso_preview = Some(make_iso_spec());
        let base_iso_px = renderer
            .render_offscreen_rgb_samples(&device, &queue, w, h, &base_iso_frame, 1)
            .expect("Plastic IsoPreview render failed");

        for &(mat_label, preset, auto_metal) in &presets_to_check {
            app.render_settings.atom_material = preset;
            app.render_settings.bond_material = preset;
            app.render_settings.metal_elements_auto = auto_metal;
            app.bump_style_rev();
            app.sync_scene_cache(false);
            let mut test_iso_frame = app.build_frame(cam, &[], None);
            test_iso_frame.iso_preview = Some(make_iso_spec());
            let test_iso_px = renderer
                .render_offscreen_rgb_samples(&device, &queue, w, h, &test_iso_frame, 1)
                .expect("Non-Plastic IsoPreview render failed");
            assert_upper_matches("IsoPreview 1spp", mat_label, 80, &base_iso_px, &test_iso_px);
        }
    }

    #[test]
    fn gpu_compute_shell_packing_and_headless_crosscheck() {
        use crate::chem::basis::{Orbital, Shell, ShellConvention, Spin, Wavefunction};
        use crate::chem::esp::EspEvaluator;
        use crate::chem::grid::FieldKind;
        use crate::chem::orbital_eval::{auto_grid_spec, GridQuality};
        use crate::chem::Atom;
        use crate::gpu::compute::density::{eval_density_from_orbitals_gpu, eval_density_matrix_gpu};
        use crate::gpu::compute::esp::eval_esp_points_gpu;
        use crate::gpu::compute::orbitals::eval_orbital_on_grid_gpu;
        use crate::gpu::compute::pack_wavefunction_shells;
        use crate::render::gpu::create_headless_device;

        let shells = vec![
            Shell::new([0.0, 0.0, 0.0], 0, true, ShellConvention::Fchk, vec![3.42, 0.62], &[0.15, 0.54], true, true),
            Shell::new([0.0, 0.0, 0.0], 1, true, ShellConvention::Fchk, vec![0.85], &[1.0], true, true),
            Shell::new([0.0, 0.0, 1.4], 2, true, ShellConvention::Fchk, vec![0.60], &[1.0], true, true),
            Shell::new([0.0, 0.0, 1.4], 3, false, ShellConvention::MoldenStandard, vec![0.50], &[1.0], true, true),
            Shell::new([0.0, 0.0, 1.4], 4, true, ShellConvention::MoldenFlipFg, vec![0.40], &[1.0], true, true),
        ];
        let nbf: usize = shells.iter().map(Shell::nbf).sum();
        assert_eq!(nbf, 1 + 3 + 5 + 10 + 9);
        let mut coefs = vec![0.0; nbf];
        coefs[0] = 0.72;
        coefs[3] = -0.45;
        coefs[4] = 0.25;
        let wf = Wavefunction {
            atoms: vec![
                Atom { s: "O".into(), p: [0.0, 0.0, 0.0] },
                Atom { s: "H".into(), p: [0.0, 0.0, 0.74] },
            ],
            coords_bohr: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
            nuclear_charges: vec![8.0, 1.0],
            shells,
            nbf,
            n_alpha: 1,
            n_beta: 1,
            unrestricted: false,
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals: vec![Orbital {
                index_1based: 1,
                energy_eh: -0.5,
                occ: 2.0,
                spin: Spin::Alpha,
                sym: "A1".into(),
                coefs,
            }],
            densities: Vec::new(),
        };

        let (g_shells, g_prims) = pack_wavefunction_shells(&wf).expect("pack_wavefunction_shells");
        assert_eq!(g_shells.len(), 5);
        assert_eq!(g_prims.len(), 6);
        assert_eq!(g_shells[0].meta[2], 0);
        assert_eq!(g_shells[1].meta[2], 1);
        assert_eq!(g_shells[2].meta[2], 4);
        assert_eq!(g_shells[3].meta[2], 9);
        assert_eq!(g_shells[4].meta[2], 19);

        // If a Tier A GPU adapter is available, run full orbital/density/ESP GPU vs CPU f64 cross-check
        let Some((device, queue, tier)) = create_headless_device() else {
            return;
        };
        if tier != GpuTier::TierA {
            return;
        }
        let dev = crate::gpu::compute::device::ComputeDevice::shared(device, queue, "test".into());
        let spec = auto_grid_spec(&wf.coords_bohr, GridQuality::Coarse);
        let g_mo = eval_orbital_on_grid_gpu(&dev, &wf, 0, spec, "MO 1".into(), None)
            .expect("GPU orbital compute + CPU f64 validation")
            .expect("not cancelled");
        assert_eq!(g_mo.dims, spec.dims);

        let g_dens = eval_density_from_orbitals_gpu(&dev, &wf, false, spec, "Rho".into(), None)
            .expect("GPU orbital density + CPU f64 validation")
            .expect("not cancelled");
        assert_eq!(g_dens.dims, spec.dims);

        let dm = wf.total_density_lower_tri().unwrap();
        let g_dm = eval_density_matrix_gpu(&dev, &wf, &dm, FieldKind::Density, spec, "DM".into(), None)
            .expect("GPU density matrix + CPU f64 validation")
            .expect("not cancelled");
        assert_eq!(g_dm.dims, spec.dims);

        let esp_eval = std::sync::Arc::new(EspEvaluator::new(&wf, &dm));
        let pts = vec![[1.5, 0.5, 0.2], [-1.2, 0.8, 1.0], [0.0, 2.2, 0.7]];
        let g_esp = eval_esp_points_gpu(&dev, &esp_eval, &pts, None, (0, 1000))
            .expect("GPU ESP + CPU f64 validation")
            .expect("not cancelled");
        assert_eq!(g_esp.len(), pts.len());
    }

    #[test]
    fn gpu_compute_packs_and_evaluates_pure_h_and_i_shells_and_guards_high_l_esp() {
        use crate::chem::Atom;
        use crate::chem::basis::{Orbital, Shell, ShellConvention, Spin, Wavefunction};
        use crate::chem::esp::EspEvaluator;
        use crate::chem::grid::FieldKind;
        use crate::chem::orbital_eval::{GridQuality, auto_grid_spec};
        use crate::gpu::compute::density::{
            eval_density_from_orbitals_gpu, eval_density_matrix_gpu,
        };
        use crate::gpu::compute::esp::eval_esp_points_gpu;
        use crate::gpu::compute::orbitals::eval_orbital_on_grid_gpu;
        use crate::gpu::compute::pack_wavefunction_shells;
        use crate::render::gpu::create_headless_device;

        // 1. Pure h (l=5, 11 AOs) and pure i (l=6, 13 AOs) shells must pack cleanly for GPU compute
        let shells = vec![
            Shell::new(
                [0.0, 0.0, 0.0],
                5,
                true,
                ShellConvention::MoldenFlipFg,
                vec![0.85],
                &[1.0],
                true,
                true,
            ),
            Shell::new(
                [0.2, -0.3, 1.1],
                6,
                true,
                ShellConvention::MoldenFlipFg,
                vec![0.72],
                &[1.0],
                true,
                true,
            ),
        ];
        let nbf: usize = shells.iter().map(Shell::nbf).sum();
        assert_eq!(nbf, 11 + 13);
        // Populate non-zero weights on EVERY h and i component (including |m|=3,4 and |m|=5,6!)
        // so the 16-probe GPU vs CPU f64 cross-check verifies every single polynomial & sign!
        let coefs: Vec<f64> = (0..nbf)
            .map(|k| ((k as f64 + 1.0) * 0.13) * if k % 2 == 0 { 1.0 } else { -0.8 })
            .collect();
        let wf = Wavefunction {
            atoms: vec![
                Atom {
                    s: "O".into(),
                    p: [0.0, 0.0, 0.0],
                },
                Atom {
                    s: "H".into(),
                    p: [0.1, -0.15, 0.58],
                },
            ],
            coords_bohr: vec![[0.0, 0.0, 0.0], [0.2, -0.3, 1.1]],
            nuclear_charges: vec![8.0, 1.0],
            shells,
            nbf,
            n_alpha: 1,
            n_beta: 1,
            unrestricted: false,
            occ_kind: crate::chem::basis::OrbitalOccupationKind::TotalElectron,
            orbitals: vec![Orbital {
                index_1based: 1,
                energy_eh: -0.4,
                occ: 2.0,
                spin: Spin::Alpha,
                sym: String::new(),
                coefs,
            }],
            densities: Vec::new(),
        };

        let (g_shells, g_prims) =
            pack_wavefunction_shells(&wf).expect("pack pure h and i shells for GPU compute");
        assert_eq!(g_shells.len(), 2);
        assert_eq!(g_prims.len(), 2);
        assert_eq!(g_shells[0].meta[2], 0);
        assert_eq!(g_shells[1].meta[2], 11);

        // 2. Cartesian h (l=5, 21 AOs > 15-slot WGSL array) must be rejected cleanly so caller uses CPU
        let mut wf_cart_h = wf.clone();
        wf_cart_h.shells[0] = Shell::new(
            [0.0, 0.0, 0.0],
            5,
            false,
            ShellConvention::Fchk,
            vec![0.85],
            &[1.0],
            true,
            true,
        );
        assert!(
            pack_wavefunction_shells(&wf_cart_h).is_err(),
            "Cartesian h shell must fall back to CPU evaluator"
        );
        let mut wf_cart_i = wf.clone();
        wf_cart_i.shells[1] = Shell::new(
            [0.2, -0.3, 1.1],
            6,
            false,
            ShellConvention::Fchk,
            vec![0.72],
            &[1.0],
            true,
            true,
        );
        assert!(
            pack_wavefunction_shells(&wf_cart_i).is_err(),
            "Cartesian i shell must fall back to CPU evaluator"
        );
        let mut wf_l7 = wf.clone();
        wf_l7.shells[0].l = 7;
        assert!(
            pack_wavefunction_shells(&wf_l7).is_err(),
            "l=7 shell must be rejected by GPU shell packer"
        );

        // 3. Headless GPU execution (orbital, orbital density, density matrix, and safe high-l ESP fallback)
        let Some((device, queue, tier)) = create_headless_device() else {
            return;
        };
        if tier != GpuTier::TierA {
            return;
        }
        let dev = crate::gpu::compute::device::ComputeDevice::shared(device, queue, "test".into());
        let spec = auto_grid_spec(&wf.coords_bohr, GridQuality::Coarse);
        let g_mo = eval_orbital_on_grid_gpu(&dev, &wf, 0, spec, "HI MO".into(), None)
            .expect("GPU h/i orbital compute + 16-probe CPU f64 cross-check")
            .expect("not cancelled");
        assert_eq!(g_mo.dims, spec.dims);

        let g_dens =
            eval_density_from_orbitals_gpu(&dev, &wf, false, spec, "HI Rho".into(), None)
                .expect("GPU h/i orbital density + 16-probe CPU f64 cross-check")
                .expect("not cancelled");
        assert_eq!(g_dens.dims, spec.dims);

        let dm = wf.total_density_lower_tri().unwrap();
        let g_dm = eval_density_matrix_gpu(
            &dev,
            &wf,
            &dm,
            FieldKind::Density,
            spec,
            "HI DM".into(),
            None,
        )
        .expect("GPU h/i density matrix + 16-probe CPU f64 cross-check")
        .expect("not cancelled");
        assert_eq!(g_dm.dims, spec.dims);

        // High-l_sum (l_sum = 10..12) ESP now evaluates on the GPU via the hi kernel variant.
        let esp_eval = std::sync::Arc::new(EspEvaluator::new(&wf, &dm));
        assert!(esp_eval.pairs.iter().any(|p| p.l_sum > 8));
        let pts = vec![[1.5, 0.5, 0.2], [-1.2, 0.8, 1.0]];
        let g_esp = eval_esp_points_gpu(&dev, &esp_eval, &pts, None, (0, 1000))
            .expect("eval_esp_points_gpu must evaluate high-l_sum ESP via hi variant")
            .expect("not cancelled");
        let c_esp = esp_eval.eval_points(&pts, None).expect("CPU ESP failed");
        assert_eq!(g_esp.len(), pts.len());
        for (i, (&g, &c)) in g_esp.iter().zip(&c_esp).enumerate() {
            assert!(
                crate::chem::probes::within_tolerance(
                    crate::chem::probes::ProbeKind::Esp,
                    g as f64,
                    c as f64,
                ),
                "high-l ESP mismatch at pt {i}: gpu={g:.6e} cpu={c:.6e}"
            );
        }
    }

    #[test]
    fn compute_smoke_test_passes_on_headless_device() {
        let allow_sw = crate::app::settings::env_allow_software_gpu();
        let dev = match crate::gpu::compute::device::ComputeDevice::open_headless(allow_sw) {
            Ok(d) => d,
            Err(err) => {
                eprintln!("SKIP: headless compute device unavailable ({err})");
                return;
            }
        };
        crate::gpu::compute::validate::run_compute_smoke_test(&dev)
            .expect("compute smoke test must pass on available adapter");
        assert!(!dev.has_failed(), "smoke test must leave device healthy");
    }

    #[test]
    fn gpu_progressive_aa_clears_previous_orbital_when_surface_changes() {
        use crate::app::tests::load_xyz;
        use crate::render::gpu::{create_headless_device, GpuRenderer};
        use crate::render::material::{LightPreset, QualityPreset, RenderSettings};
        use crate::render::mesh_raster::{MeshMaterial, OutlineSpec};
        use crate::render::scene::SurfaceDraw;

        let Some((device, queue, tier)) = create_headless_device() else {
            eprintln!("SKIP: no headless wgpu adapter available");
            return;
        };
        if tier != crate::gpu::probe::GpuTier::TierA {
            eprintln!("SKIP: progressive HDR accumulation only active on TierA (got {tier:?})");
            return;
        }

        let (w, h) = (160u32, 160u32);
        let mut renderer = GpuRenderer::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            tier,
        )
        .expect("GpuRenderer creation failed");

        // Keep atoms in the lower half so upper-left and upper-right isolate Orbital A vs Orbital B.
        let mut app = load_xyz("2\n\nC -0.67 0.0 0.0\nC 0.67 0.0 0.0\n");
        app.mol.atoms[0].p = [-0.67, -2.2, 0.0];
        app.mol.atoms[1].p = [0.67, -2.2, 0.0];
        app.view.size = 4.2;
        app.scene_cache.revs.geometry += 1;
        app.view.show_menu = false;
        app.view.axes = false;

        let pos_left = [
            [-2.4f32, 0.9, 0.2],
            [-0.5, 0.9, 0.3],
            [-0.5, 2.8, 0.2],
            [-2.4, 2.8, 0.1],
        ];
        let pos_right = [
            [0.5f32, 0.9, 0.2],
            [2.4, 0.9, 0.3],
            [2.4, 2.8, 0.2],
            [0.5, 2.8, 0.1],
        ];
        let nrm = [
            [0.0f32, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let tri = [[0u32, 1, 2], [0, 2, 3]];
        let col_blue = [0x2563ebu32];
        let col_red = [0xdc2626u32];
        let mat = MeshMaterial {
            opacity: 0.85,
            ambient: 0.32,
            diffuse: 0.68,
            specular: 0.35,
            shininess: 12.0,
            rim_strength: 0.15,
            cel_bands: 0,
            flat_shading: false,
            all_layers: false,
            mesh_overlay: false,
            surface_id: 1,
        };

        let run_sample_range = |renderer: &mut GpuRenderer,
                                frame: &crate::render::scene::SceneFrame<'_>,
                                start_sample: u32,
                                end_sample: u32|
         -> Vec<u32> {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Test Progressive Accum Swapchain"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let unpadded_bpr = w * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = unpadded_bpr.div_ceil(align) * align;
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Test Progressive Accum Staging"),
                size: (padded_bpr as u64) * (h as u64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            for s in start_sample..end_sample {
                let is_first = s == start_sample;
                let is_last = s + 1 == end_sample;
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Test Progressive Accum Encoder"),
                });
                renderer.encode_scene_pass(
                    &device,
                    &queue,
                    &mut encoder,
                    &view,
                    w,
                    h,
                    frame,
                    s,
                    is_first,
                    is_last,
                );
                if is_last {
                    encoder.copy_texture_to_buffer(
                        wgpu::TexelCopyTextureInfo {
                            texture: &tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyBufferInfo {
                            buffer: &staging,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(padded_bpr),
                                rows_per_image: Some(h),
                            },
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                }
                queue.submit(std::iter::once(encoder.finish()));
            }

            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().unwrap().unwrap();
            let mapped = slice.get_mapped_range().unwrap();
            let mut out = Vec::with_capacity((w * h) as usize);
            for row in 0..h {
                let start = (row * padded_bpr) as usize;
                let row_bytes = &mapped[start..start + (w * 4) as usize];
                let (pixels, _) = row_bytes.as_chunks::<4>();
                for px in pixels {
                    out.push(((px[0] as u32) << 16) | ((px[1] as u32) << 8) | (px[2] as u32));
                }
            }
            drop(mapped);
            staging.unmap();
            out
        };

        let upper_rows = (h / 2 - 12) as usize;
        let left_x_end = (w / 2 - 10) as usize;
        let right_x_start = (w / 2 + 10) as usize;

        // Exercise both Headlight (`post_tonemap_surfaces` -> `blit_accum`) and PBR (`post_accum`)
        // under `QualityPreset::Balanced` (16 total progressive AA samples).
        for light_preset in [LightPreset::Headlight, LightPreset::StudioThreePoint] {
            app.render_settings = RenderSettings {
                quality: QualityPreset::Balanced,
                light_preset,
                ..RenderSettings::default()
            };
            app.bump_style_rev();

            // 1. Initial 5-sample RGSS pass for Orbital A (left lobe).
            app.fields.bump_surface_rev();
            app.sync_scene_cache(false);
            let cam = app.make_camera(w as i32, h as i32, 1.0, None);
            let draws_a = [SurfaceDraw {
                pos: &pos_left,
                nrm: &nrm,
                tri: &tri,
                colors: &col_blue,
                material: mat,
                outline: OutlineSpec::default(),
                wireframe: false,
                dots: false,
            }];
            let frame_a = app.build_frame(cam, &draws_a, None);
            let px_a = run_sample_range(&mut renderer, &frame_a, 0, 5);

            let mut left_a_pixels = 0usize;
            for y in 0..upper_rows {
                for x in 0..left_x_end {
                    if px_a[y * (w as usize) + x] != 0xffffff {
                        left_a_pixels += 1;
                    }
                }
            }
            assert!(
                left_a_pixels >= 80,
                "{light_preset:?}: Orbital A must draw visible pixels in upper-left quadrant (got {left_a_pixels})"
            );

            // 2. Switch to Orbital B (right lobe) and continue sample indices 5..16 (Balanced target_spp = 16),
            // reproducing a coalesced refinement redraw right after a new orbital surface is installed.
            app.fields.bump_surface_rev();
            app.sync_scene_cache(false);
            let draws_b = [SurfaceDraw {
                pos: &pos_right,
                nrm: &nrm,
                tri: &tri,
                colors: &col_red,
                material: mat,
                outline: OutlineSpec::default(),
                wireframe: false,
                dots: false,
            }];
            let frame_b = app.build_frame(cam, &draws_b, None);
            let px_b = run_sample_range(&mut renderer, &frame_b, 5, 16);

            let mut retained_ghost_pixels = 0usize;
            let mut sample_ghost_hex = 0xffffffu32;
            for y in 0..upper_rows {
                for x in 0..left_x_end {
                    let c = px_b[y * (w as usize) + x];
                    if c != 0xffffff {
                        retained_ghost_pixels += 1;
                        sample_ghost_hex = c;
                    }
                }
            }
            assert_eq!(
                retained_ghost_pixels, 0,
                "{light_preset:?}: previous Orbital A retained {retained_ghost_pixels} ghost pixels (e.g. #{sample_ghost_hex:06x}) in upper-left quadrant after switching to Orbital B at Balanced quality"
            );

            let mut right_b_red_pixels = 0usize;
            for y in 0..upper_rows {
                for x in right_x_start..(w as usize) {
                    let c = px_b[y * (w as usize) + x];
                    let r = ((c >> 16) & 255) as i32;
                    let b = (c & 255) as i32;
                    if r > b + 60 {
                        right_b_red_pixels += 1;
                    }
                }
            }
            assert!(
                right_b_red_pixels >= 80,
                "{light_preset:?}: new Orbital B must appear cleanly in upper-right quadrant (got {right_b_red_pixels} red pixels)"
            );
        }
    }

    #[test]
    fn gpu_five_sample_rgss_preserves_first_sample_on_fresh_and_resized_targets() {
        use crate::app::tests::load_xyz;
        use crate::render::gpu::{create_headless_device, GpuRenderer};
        use crate::render::material::{QualityPreset, RenderSettings};

        let Some((device, queue, tier)) = create_headless_device() else {
            eprintln!("SKIP: no headless wgpu adapter available");
            return;
        };
        if tier != crate::gpu::probe::GpuTier::TierA {
            eprintln!("SKIP: progressive HDR accumulation only active on TierA (got {tier:?})");
            return;
        }

        let mut renderer = GpuRenderer::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            tier,
        )
        .expect("GpuRenderer creation failed");

        // Diagonal diatomic bond + spheres produce subpixel silhouette edges across all 4 RGSS offsets.
        let mut app = load_xyz("2\n\nC -0.6 0.55 0.0\nO 0.6 -0.55 0.0\n");
        app.view.show_menu = false;
        app.view.axes = false;
        app.render_settings = RenderSettings {
            quality: QualityPreset::Balanced,
            ..RenderSettings::default()
        };
        app.bump_style_rev();

        let (w, h) = (128u32, 128u32);
        let px_fresh = app
            .render_headless_gpu_samples(&mut renderer, &device, &queue, w, h, 5)
            .expect("fresh-target 5-sample render failed");
        let px_warm = app
            .render_headless_gpu_samples(&mut renderer, &device, &queue, w, h, 5)
            .expect("warm-target 5-sample render failed");

        let diff_fresh = px_fresh
            .iter()
            .zip(&px_warm)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            diff_fresh, 0,
            "fresh-target 5-sample render differed at {diff_fresh} pixels from warm-target render (first sample lost during target creation)"
        );

        // Resize while `sample_index > 0` (samples 3..8 = 5 passes at (96, 80)): size-change guard must
        // reset accumulation to eff_sample [0, 1, 2, 3, 4] and match a warm 5-sample (96, 80) render.
        let (rw, rh) = (96u32, 80u32);
        app.sync_scene_cache(true);
        let rcam = app.make_camera(rw as i32, rh as i32, 1.0, None);
        let rframe = app.build_frame(rcam, &[], None);
        let rtex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Test Resized Mid-Accum Color"),
            size: wgpu::Extent3d {
                width: rw,
                height: rh,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let rview = rtex.create_view(&wgpu::TextureViewDescriptor::default());
        let rbpr = (rw * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let rstaging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Test Resized Mid-Accum Staging"),
            size: (rbpr as u64) * (rh as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for s in 3..8u32 {
            let is_last = s == 7;
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Test Resized Mid-Accum Encoder"),
            });
            renderer.encode_scene_pass(
                &device,
                &queue,
                &mut enc,
                &rview,
                rw,
                rh,
                &rframe,
                s,
                s == 3,
                is_last,
            );
            if is_last {
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &rtex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &rstaging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(rbpr),
                            rows_per_image: Some(rh),
                        },
                    },
                    wgpu::Extent3d {
                        width: rw,
                        height: rh,
                        depth_or_array_layers: 1,
                    },
                );
            }
            queue.submit(std::iter::once(enc.finish()));
        }
        let rslice = rstaging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        rslice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let rmapped = rslice.get_mapped_range().unwrap();
        let mut px_mid_resize = Vec::with_capacity((rw * rh) as usize);
        for row in 0..rh {
            let start = (row * rbpr) as usize;
            let (pixels, _) = rmapped[start..start + (rw * 4) as usize].as_chunks::<4>();
            for px in pixels {
                px_mid_resize.push(((px[0] as u32) << 16) | ((px[1] as u32) << 8) | (px[2] as u32));
            }
        }
        drop(rmapped);
        rstaging.unmap();

        let px_resize_warm = app
            .render_headless_gpu_samples(&mut renderer, &device, &queue, rw, rh, 5)
            .expect("warm (96, 80) 5-sample render failed");
        let diff_mid_resize = px_mid_resize
            .iter()
            .zip(&px_resize_warm)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            diff_mid_resize, 0,
            "mid-accumulation resize (samples 3..8) differed at {diff_mid_resize} pixels from warm 5-sample render"
        );

        // Resize back to (w, h) and verify 5-sample parity holds.
        let px_after_resize = app
            .render_headless_gpu_samples(&mut renderer, &device, &queue, w, h, 5)
            .expect("post-resize 5-sample render failed");

        let diff_resize = px_after_resize
            .iter()
            .zip(&px_warm)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            diff_resize, 0,
            "post-resize 5-sample render differed at {diff_resize} pixels from warm-target render (first sample lost during resize target recreation)"
        );
    }
}

#[test]
fn materials_and_light_rig_cover_all_presets() {
    use crate::render::material::{LightPreset, MaterialPreset, QualityPreset, RenderSettings};

    assert_eq!(MaterialPreset::ALL.len(), 19);
    for (i, &m) in MaterialPreset::ALL.iter().enumerate() {
        assert_eq!(m.index() as usize, i);
        assert!(!m.label().is_empty());
        let p = m.params();
        assert!((0.0..=1.0).contains(&p.metallic));
        assert!((0.01..=1.0).contains(&p.roughness));
    }

    let mut rs = RenderSettings::default();
    assert!(!rs.uses_pbr());
    for &lp in &LightPreset::ALL {
        rs.light_preset = lp;
        let rig = rs.build_light_rig();
        let d0 = rig.lights[0].dir;
        let l = (d0[0] * d0[0] + d0[1] * d0[1] + d0[2] * d0[2]).sqrt();
        assert!((l - 1.0).abs() < 1e-4, "key light dir should be unit length for {lp:?}");
    }
    assert!(rs.uses_pbr());
    assert_eq!(QualityPreset::Performance.next(), QualityPreset::Balanced);
    assert_eq!(QualityPreset::Ultra.next(), QualityPreset::Performance);

    // Switching atom/bond materials under default Headlight must keep 3D surface lighting invariant
    let mut rs_mat = RenderSettings::default();
    assert!(!rs_mat.surface_uses_pbr_lighting());
    for &m in &MaterialPreset::ALL {
        rs_mat.atom_material = m;
        rs_mat.bond_material = m;
        rs_mat.metal_elements_auto = true;
        assert!(
            !rs_mat.surface_uses_pbr_lighting(),
            "changing atom/bond material to {m:?} under Headlight must not flip 3D surface lighting"
        );
    }
    // Switching Lighting preset, shadows, or sliders DOES engage the multi-light surface rig
    rs_mat.light_preset = LightPreset::StudioThreePoint;
    assert!(rs_mat.surface_uses_pbr_lighting());
    rs_mat.light_preset = LightPreset::Headlight;
    rs_mat.shadows = true;
    assert!(rs_mat.surface_uses_pbr_lighting());
    rs_mat.shadows = false;
    rs_mat.key_intensity = 1.4;
    assert!(rs_mat.surface_uses_pbr_lighting());
}

#[test]
fn camera_best_view_slerp_and_saved_slots_work() {
    use crate::app::camera_views::best_view_rotation;
    use crate::app::tests::load_xyz;
    use crate::render::camera::Projection;
    use std::time::{Duration, Instant};

    // Planar rod elongated along Z (span 10), medium along Y (span 2), flat along X (span 0)
    let pts = [
        [0.0, -1.0, -5.0],
        [0.0, 1.0, -5.0],
        [0.0, -1.0, 5.0],
        [0.0, 1.0, 5.0],
    ];
    let r = best_view_rotation(&pts);
    // Determinant must be +1 (right-handed rotation)
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    assert!((det - 1.0).abs() < 1e-4, "expected proper rotation det=+1, got {det}");
    // Longest axis (world Z) should map onto view X (|r[0][2]| ~= 1)
    assert!(r[0][2].abs() > 0.99, "expected longest axis along view X, got {:?}", r[0]);
    // Thinnest axis (world X) should map onto view Z (|r[2][0]| ~= 1)
    assert!(r[2][0].abs() > 0.99, "expected thinnest axis along view Z, got {:?}", r[2]);

    // Saved slot + smooth transition + projection toggle
    let mut app = load_xyz("2\n\nFe 0 0 0\nC 2 0 0\n");
    app.view.zoom = 1.75;
    app.toggle_projection();
    assert!(matches!(app.view.projection, Projection::Perspective { .. }));
    app.save_camera_slot(0);

    app.reset();
    app.toggle_projection();
    assert_eq!(app.view.projection, Projection::Orthographic);
    assert!(app.recall_camera_slot(0));
    assert!((app.view.zoom - 1.75).abs() < 1e-5);
    assert!(matches!(app.view.projection, Projection::Perspective { .. }));
    assert!(app.view.cam_transition.is_some());

    // Advance transition to completion
    let (changed, next) = app.tick_camera_transition(Instant::now() + Duration::from_secs(1));
    assert!(changed);
    assert!(next.is_none());
    assert!(app.view.cam_transition.is_none());
}

#[test]
fn phase4_hotkeys_render_window_tabs_and_auto_metal_work() {
    use crate::app::render_view::RenderAction;
    use crate::app::tests::load_xyz;
    use crate::app::RenderTab;
    use crate::render::material::{MaterialPreset, QualityPreset};
    use crate::render::{Buffers, Canvas};
    use winit::keyboard::{Key, ModifiersState};

    let mut app = load_xyz("2\n\nFe 0 0 0\nC 2.1 0 0\n");
    assert!(!app.render_win.want);
    assert!(app.handle_main_key(&Key::Character("g".into())));
    assert!(app.render_win.want);

    let q0 = app.render_settings.quality;
    assert!(app.handle_main_key(&Key::Character("q".into())));
    assert_eq!(app.render_settings.quality, q0.next());

    assert!(app.handle_main_key(&Key::Character("c".into())));
    assert!(matches!(
        app.view.projection,
        crate::render::camera::Projection::Perspective { .. }
    ));

    // X / Shift+X camera direction hotkeys
    assert!(app.handle_main_key(&Key::Character("x".into())));
    assert!(app.view.cam_transition.is_some());
    app.input.mods = ModifiersState::SHIFT;
    assert!(app.handle_main_key(&Key::Character("y".into())));
    assert!(app.message.contains("-Y"));
    app.input.mods = ModifiersState::empty();

    // Auto-metal assigns Metal material to Fe and keeps C on atom_material (Wood)
    app.render_settings.atom_material = MaterialPreset::Wood;
    app.render_settings.metal_elements_auto = true;
    app.sync_scene_cache(false);
    assert_eq!(app.scene_cache.atom_instances[0].material_id, MaterialPreset::Metal.index());
    assert_eq!(app.scene_cache.atom_instances[1].material_id, MaterialPreset::Wood.index());

    // Paint all 6 Settings subwindow tabs cleanly without panic
    let (w, h) = (520i32, 560i32);
    let mut px = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();
    for tab in RenderTab::ALL {
        assert!(app.trigger_render_action(RenderAction::Tab(tab)));
        let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
        app.paint_render_window(&mut canvas, 1.0);
        let lay = app.render_layout(w, h, 1.0);
        assert!(lay.controls.len() >= 5);
    }
    assert!(app.trigger_render_action(RenderAction::SetQuality(QualityPreset::High)));
    assert_eq!(app.render_settings.quality, QualityPreset::High);

    // Lighting sliders and Scene-Fixed Lights engage PBR when moved from defaults,
    // and Best Suggestion / Reset Sliders apply and restore curated values.
    let mut rs = crate::render::material::RenderSettings::default();
    assert!(!rs.uses_pbr());
    rs.key_azimuth_deg = 15.0;
    assert!(rs.uses_pbr());
    rs = crate::render::material::RenderSettings::default();
    rs.key_elevation_deg = 50.0;
    assert!(rs.uses_pbr());
    rs = crate::render::material::RenderSettings::default();
    rs.key_intensity = 1.4;
    assert!(rs.uses_pbr());
    rs = crate::render::material::RenderSettings::default();
    rs.exposure = 1.25;
    assert!(rs.uses_pbr());
    rs = crate::render::material::RenderSettings::default();
    rs.camera_fixed_lights = false;
    assert!(rs.uses_pbr());

    assert!(app.trigger_render_action(RenderAction::ResetDefaults));
    assert!(!app.render_settings.uses_pbr());
    for &lp in &LightPreset::ALL {
        assert!(app.trigger_render_action(RenderAction::SetLight(lp)));
        assert!(app.trigger_render_action(RenderAction::ApplySuggestedLighting));
        let (az, el, ki, exp) = lp.suggested_sliders();
        assert_eq!(app.render_settings.key_azimuth_deg, az);
        assert_eq!(app.render_settings.key_elevation_deg, el);
        assert_eq!(app.render_settings.key_intensity, ki);
        assert_eq!(app.render_settings.exposure, exp);
        assert!(app.render_settings.uses_pbr());
    }
    assert!(app.trigger_render_action(RenderAction::SetLight(LightPreset::Headlight)));
    assert!(app.trigger_render_action(RenderAction::ResetLightingSliders));
    assert!(!app.render_settings.uses_pbr());
}

#[test]
fn png_encoder_supports_rgba8_rgb16_and_rgba16_headers() {
    use crate::io::export::{encode_png_rgb16, encode_png_rgba16, encode_png_rgba8, encode_pub_png};

    let (w, h) = (8u32, 6u32);
    let n = (w * h) as usize;
    let srgb: Vec<[f32; 4]> = (0..n)
        .map(|i| [i as f32 / n as f32, 0.5, 0.25, if i % 2 == 0 { 1.0 } else { 0.0 }])
        .collect();

    let cases = [
        (encode_pub_png(w, h, &srgb, 300, false, false), 8u8, 2u8),
        (encode_pub_png(w, h, &srgb, 300, true, false), 8u8, 6u8),
        (encode_pub_png(w, h, &srgb, 600, false, true), 16u8, 2u8),
        (encode_pub_png(w, h, &srgb, 600, true, true), 16u8, 6u8),
        (encode_png_rgba8(w, h, &vec![128u8; n * 4], 300), 8u8, 6u8),
        (encode_png_rgb16(w, h, &vec![32768u16; n * 3], 300), 16u8, 2u8),
        (encode_png_rgba16(w, h, &vec![65535u16; n * 4], 300), 16u8, 6u8),
    ];
    for (bytes, exp_depth, exp_ctype) in cases {
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&bytes[12..16], b"IHDR");
        assert_eq!(u32::from_be_bytes(bytes[16..20].try_into().unwrap()), w);
        assert_eq!(u32::from_be_bytes(bytes[20..24].try_into().unwrap()), h);
        assert_eq!(bytes[24], exp_depth);
        assert_eq!(bytes[25], exp_ctype);
        assert!(bytes.windows(4).any(|c| c == b"pHYs"));
        assert!(bytes.windows(4).any(|c| c == b"IDAT"));
        assert_eq!(&bytes[bytes.len() - 8..bytes.len() - 4], b"IEND");
    }
}

#[test]
fn sah_bvh_and_cpu_path_tracer_render_pbr_and_transparent_bg() {
    use crate::app::tests::load_xyz;
    use crate::render::material::{LightPreset, MaterialPreset};
    use crate::render::raytrace::bvh::RtScene;
    use crate::render::raytrace::cpu_tracer::trace_cpu;
    use crate::render::raytrace::PathTraceConfig;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let mut app = load_xyz(
        "4\n\n\
         C  0.00  0.00  0.00\n\
         O  1.22  0.00  0.00\n\
         H -0.60  0.94  0.00\n\
         H -0.60 -0.94  0.00\n",
    );
    app.render_settings.light_preset = LightPreset::StudioThreePoint;
    app.render_settings.atom_material = MaterialPreset::Wood;
    app.render_settings.bond_material = MaterialPreset::Gold;
    app.sync_scene_cache(true);

    let (w, h) = (96u32, 72u32);
    let cam = app.make_camera(w as i32, h as i32, 1.0, None);
    let frame = app.build_frame(cam, &[], None);
    let rt_scene = RtScene::from_frame(&frame);
    assert_eq!(rt_scene.spheres.len(), 4);
    assert!(!rt_scene.cylinders.is_empty());
    assert!(!rt_scene.nodes.is_empty());

    // Ray along -Z through origin hits central carbon atom
    let hit = rt_scene.intersect([0.0, 0.0, 10.0], [0.0, 0.0, -1.0], 0.001, 100.0);
    assert!(hit.is_some(), "BVH ray through origin should hit central C atom");
    // Ray far off-axis misses cleanly
    assert!(rt_scene.intersect([50.0, 50.0, 10.0], [0.0, 0.0, -1.0], 0.001, 100.0).is_none());

    // Render with transparent background via multithreaded CPU path tracer
    let cfg = PathTraceConfig {
        width: w,
        height: h,
        samples: 4,
        max_bounces: 2,
        transparent_bg: true,
        dof_aperture: 0.0,
        dof_focus_dist: 0.0,
        camera: cam,
        look: app.render_settings,
    };
    let done = AtomicUsize::new(0);
    let cancel = AtomicBool::new(false);
    let img = trace_cpu(&rt_scene, &cfg, &done, &cancel).expect("CPU path trace should complete");
    assert_eq!(img.len(), (w * h) as usize);
    assert!(done.load(Ordering::Relaxed) >= 1);
    // Corner pixel is transparent background; center pixel hits the molecule
    assert!(img[0][3] < 0.01, "corner should be transparent, got alpha={}", img[0][3]);
    let center = img[(h as usize / 2) * w as usize + (w as usize / 2)];
    assert!(center[3] > 0.9, "center should be opaque atom hit, got alpha={}", center[3]);

    // Pre-cancelled job aborts immediately and returns None
    cancel.store(true, Ordering::Relaxed);
    assert!(trace_cpu(&rt_scene, &cfg, &done, &cancel).is_none());
}

#[test]
fn path_tracer_preserves_exact_bg_surface_appearance_and_zero_nan_speckles() {
    use crate::app::tests::load_xyz;
    use crate::render::material::{BackgroundStyle, LightPreset, RenderSettings};
    use crate::render::mesh_raster::{MeshMaterial, OutlineSpec};
    use crate::render::raytrace::bvh::RtScene;
    use crate::render::raytrace::cpu_tracer::trace_cpu;
    use crate::render::raytrace::PathTraceConfig;
    use crate::render::scene::SurfaceDraw;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    let mut app = load_xyz("2\n\nNb 0.0 -1.6 0.0\nSi 0.0 -3.0 0.0\n");
    app.mol.atoms[0].p = [0.0, -1.6, 0.0];
    app.mol.atoms[1].p = [0.0, -3.0, 0.0];
    app.view.size = 3.8;
    app.scene_cache.revs.geometry += 1;
    app.view.show_menu = false;
    app.view.axes = false;
    app.render_settings = RenderSettings::default();
    assert_eq!(app.render_settings.light_preset, LightPreset::Headlight);
    assert_eq!(app.render_settings.background, BackgroundStyle::Solid(0xffffff));

    // Closed 2-wall box/pillow lobe in upper half (front quad at z=+0.4, back quad at z=-0.4)
    // so rays through the lobe encounter BOTH front and back walls just like real closed orbitals,
    // and include normal directions where Headlight `dot(v_dir, hv)` approaches 1.0.
    let pos = [
        // Front wall (z = +0.4)
        [-1.4f32, 0.6, 0.4],
        [1.4, 0.6, 0.4],
        [1.4, 2.6, 0.4],
        [-1.4, 2.6, 0.4],
        // Back wall (z = -0.4)
        [-1.4, 0.6, -0.4],
        [1.4, 0.6, -0.4],
        [1.4, 2.6, -0.4],
        [-1.4, 2.6, -0.4],
    ];
    let nrm = [
        [-0.25f32, -0.20, 0.947],
        [0.25, -0.20, 0.947],
        [0.0, 0.0, 1.0],
        [-0.15, 0.25, 0.956],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
    ];
    let tri = [[0u32, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]];
    let col_blue = [0x2563ebu32];

    let satin_mat = MeshMaterial {
        opacity: 0.85,
        ambient: 0.32,
        diffuse: 0.68,
        specular: 0.35,
        shininess: 12.0,
        rim_strength: 0.15,
        cel_bands: 0,
        flat_shading: false,
        all_layers: false,
        mesh_overlay: false,
        surface_id: 1,
    };
    let draws_satin = [SurfaceDraw {
        pos: &pos,
        nrm: &nrm,
        tri: &tri,
        colors: &col_blue,
        material: satin_mat,
        outline: OutlineSpec::default(),
        wireframe: false,
        dots: false,
    }];

    let (w, h) = (96u32, 96u32);
    app.sync_scene_cache(true);
    let cam = app.make_camera(w as i32, h as i32, 1.0, None);
    let frame_satin = app.build_frame(cam, &draws_satin, None);
    let rt_satin = RtScene::from_frame(&frame_satin);

    let cfg = PathTraceConfig {
        width: w,
        height: h,
        samples: 16,
        max_bounces: 3,
        transparent_bg: false,
        dof_aperture: 0.0,
        dof_focus_dist: 0.0,
        camera: cam,
        look: app.render_settings,
    };

    let check_pt_image = |label: &str, img: &[[f32; 4]]| {
        assert_eq!(img.len(), (w * h) as usize);
        // 1) Pure white #FFFFFF background must remain exact #FFFFFF (not ACES-grayed #E8E8E8 ~ 0.909)
        for &(cx, cy) in &[(1usize, 1usize), (w as usize - 2, 1), (1, h as usize - 2)] {
            let p = img[cy * w as usize + cx];
            assert!(
                (p[0] - 1.0).abs() < 0.005 && (p[1] - 1.0).abs() < 0.005 && (p[2] - 1.0).abs() < 0.005,
                "{label}: white background corner ({cx},{cy}) darkened to {:?}",
                p
            );
        }
        // 2) Zero NaN or pitch-black #000000 speckle dots anywhere in the image
        for (idx, p) in img.iter().enumerate() {
            assert!(
                p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[3].is_finite(),
                "{label}: non-finite pixel at {idx}: {p:?}"
            );
            let is_black = p[0] < 0.02 && p[1] < 0.02 && p[2] < 0.02;
            assert!(
                !is_black,
                "{label}: pitch-black NaN speckle dot at ({}, {}): {p:?}",
                idx % w as usize,
                idx / w as usize
            );
        }
        // 3) Interior pixels of the uniform FrontLayer orbital must be smooth (no stochastic 2-wall roulette grain)
        let row_y = 22usize;
        let p_a = img[row_y * w as usize + 46];
        let p_b = img[row_y * w as usize + 47];
        let diff = (p_a[0] - p_b[0]).abs() + (p_a[1] - p_b[1]).abs() + (p_a[2] - p_b[2]).abs();
        assert!(
            diff < 0.04,
            "{label}: adjacent orbital pixels have stochastic grain ({p_a:?} vs {p_b:?}, diff={diff})"
        );
    };

    let done = AtomicUsize::new(0);
    let cancel = AtomicBool::new(false);
    let cpu_satin = trace_cpu(&rt_satin, &cfg, &done, &cancel).expect("CPU path trace");
    check_pt_image("CPU PathTracer", &cpu_satin);

    // 4) Changing surface appearance (e.g. Satin specular=0.35, ambient=0.32 vs Unlit/Matte ambient=0.85, diffuse=0.15, specular=0.0)
    //    must genuinely change the path-traced 3D surface (not discard `SurfaceDraw.material` for hardcoded Plastic)
    let draws_flat = [SurfaceDraw {
        material: MeshMaterial {
            ambient: 0.85,
            diffuse: 0.15,
            specular: 0.0,
            rim_strength: 0.0,
            ..satin_mat
        },
        ..draws_satin[0]
    }];
    let frame_flat = app.build_frame(cam, &draws_flat, None);
    let rt_flat = RtScene::from_frame(&frame_flat);
    let cpu_flat = trace_cpu(&rt_flat, &cfg, &done, &cancel).expect("CPU flat surface path trace");
    let lobe_px_idx = 22 * (w as usize) + 48;
    let lobe_delta = (cpu_satin[lobe_px_idx][0] - cpu_flat[lobe_px_idx][0]).abs()
        + (cpu_satin[lobe_px_idx][1] - cpu_flat[lobe_px_idx][1]).abs()
        + (cpu_satin[lobe_px_idx][2] - cpu_flat[lobe_px_idx][2]).abs();
    assert!(
        lobe_delta > 0.05,
        "path tracer must respect SurfaceDraw.material appearance instead of hardcoding Plastic (delta={lobe_delta})"
    );

    // 5) Per-vertex mapped colors must interpolate smoothly across barycentrics (not flat triangle average)
    let map_pos = [[-1.0f32, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]];
    let map_nrm = [[0.0f32, 0.0, 1.0]; 3];
    let map_tri = [[0u32, 1, 2]];
    let map_cols = [0xff0000u32, 0x00ff00, 0x0000ff];
    let map_draw = [SurfaceDraw {
        pos: &map_pos,
        nrm: &map_nrm,
        tri: &map_tri,
        colors: &map_cols,
        material: satin_mat,
        outline: OutlineSpec::default(),
        wireframe: false,
        dots: false,
    }];
    let map_rt = RtScene::from_frame(&app.build_frame(cam, &map_draw, None));
    let hit_near_v0 = map_rt
        .intersect([-0.85, -0.85, 5.0], [0.0, 0.0, -1.0], 0.01, 20.0)
        .expect("hit near v0");
    assert!(
        hit_near_v0.albedo[0] > 0.75 && hit_near_v0.albedo[1] < 0.20,
        "per-vertex color near red vertex v0 should stay predominantly red, got {:?}",
        hit_near_v0.albedo
    );

    // 6) Under Headlight + Camera-Fixed Lights, changing atom/bond material (Plastic -> Gold)
    //    must not alter the path-traced 3D orbital surface color; transparent_bg must preserve semi-transparent alpha
    let mut cfg_gold = cfg;
    cfg_gold.look.atom_material = crate::render::material::MaterialPreset::Gold;
    cfg_gold.look.bond_material = crate::render::material::MaterialPreset::Gold;
    let cpu_gold = trace_cpu(&rt_satin, &cfg_gold, &done, &cancel).expect("CPU gold atoms path trace");
    let mat_inv_delta = (cpu_satin[lobe_px_idx][0] - cpu_gold[lobe_px_idx][0]).abs()
        + (cpu_satin[lobe_px_idx][1] - cpu_gold[lobe_px_idx][1]).abs()
        + (cpu_satin[lobe_px_idx][2] - cpu_gold[lobe_px_idx][2]).abs();
    assert!(
        mat_inv_delta < 0.005,
        "Headlight orbital surface should stay invariant when atom/bond material changes (delta={mat_inv_delta})"
    );

    let mut cfg_trans = cfg;
    cfg_trans.transparent_bg = true;
    let cpu_trans = trace_cpu(&rt_satin, &cfg_trans, &done, &cancel).expect("CPU transparent bg path trace");
    let lobe_alpha = cpu_trans[lobe_px_idx][3];
    assert!(
        (0.80..0.95).contains(&lobe_alpha),
        "translucent 0.85 orbital over transparent BG should retain semi-transparent alpha, got {lobe_alpha}"
    );

    // 7) Also verify GPU compute path tracer (`GpuPathTraceJob` + `trace.wgsl`) when Tier-A adapter is present
    #[cfg(feature = "gpu")]
    if let Some((device, queue, crate::gpu::probe::GpuTier::TierA)) =
        crate::render::gpu::create_headless_device()
    {
        let mut job = crate::render::gpu::pathtrace::GpuPathTraceJob::new(
            &device,
            &queue,
            &rt_satin,
            cfg,
        )
        .expect("GpuPathTraceJob init");
        while !job.is_done() {
            job.step(&device, &queue).expect("GpuPathTraceJob step");
        }
        let gpu_satin = job.take_output();
        check_pt_image("GPU PathTracer", &gpu_satin);
        let cpu_gpu_lobe_diff = (cpu_satin[lobe_px_idx][0] - gpu_satin[lobe_px_idx][0]).abs()
            + (cpu_satin[lobe_px_idx][1] - gpu_satin[lobe_px_idx][1]).abs()
            + (cpu_satin[lobe_px_idx][2] - gpu_satin[lobe_px_idx][2]).abs();
        assert!(
            cpu_gpu_lobe_diff < 0.03,
            "CPU and GPU path tracers must match on 3D orbital surfaces (diff={cpu_gpu_lobe_diff})"
        );
    }
}

#[test]
fn path_tracer_atoms_inside_and_outside_orbitals_match_live_materials_without_dots_or_bands() {
    use crate::app::tests::load_xyz;
    use crate::render::material::{LightPreset, MaterialPreset, RenderSettings};
    use crate::render::mesh_raster::{MeshMaterial, OutlineSpec};
    use crate::render::raytrace::bvh::RtScene;
    use crate::render::raytrace::cpu_tracer::trace_cpu;
    use crate::render::raytrace::PathTraceConfig;
    use crate::render::scene::SurfaceDraw;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    // Reproduce NbSi3 nodal-plane geometry (`homo-.cub`):
    // - Left Si at (-1.8, 0.0, 0.0): completely outside both orbital lobes
    // - Top Si at (-0.1, +1.1, 0.0): enclosed inside top blue (+) closed lobe
    // - Bottom Si at (-0.1, -1.1, 0.0): enclosed inside bottom pink (-) closed lobe
    // - Right Nb at (+1.5, 0.0, 0.0): straddles the nodal gap y in [-0.14, +0.14] with its
    //   equatorial strip exposed and its top/bottom caps enclosed inside the +/- closed lobes.
    let mut app = load_xyz(
        "4\n\nSi -1.8 0.0 0.0\nSi -0.1 1.1 0.0\nSi -0.1 -1.1 0.0\nNb 1.5 0.0 0.0\n",
    );
    app.mol.atoms[0].p = [-1.8, 0.0, 0.0];
    app.mol.atoms[1].p = [-0.1, 1.1, 0.0];
    app.mol.atoms[2].p = [-0.1, -1.1, 0.0];
    app.mol.atoms[3].p = [1.5, 0.0, 0.0];
    app.view.size = 3.2;
    app.scene_cache.revs.geometry += 1;
    app.scene_cache.revs.topology += 1;
    app.view.show_menu = false;
    app.view.axes = false;
    app.render_settings = RenderSettings::default();

    // Closed 6-face box mesh helper so every ray leaving an enclosed atom pierces the mesh in all 3D directions
    let make_closed_box = |x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32| {
        let p = [
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], // front
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], // back
        ];
        let n = [
            [-0.577f32, -0.577, 0.577], [0.577, -0.577, 0.577], [0.577, 0.577, 0.577], [-0.577, 0.577, 0.577],
            [-0.577, -0.577, -0.577], [0.577, -0.577, -0.577], [0.577, 0.577, -0.577], [-0.577, 0.577, -0.577],
        ];
        let t = [
            [0u32, 1, 2], [0, 2, 3], // front (+z)
            [5, 4, 7], [5, 7, 6], // back (-z)
            [4, 0, 3], [4, 3, 7], // left (-x)
            [1, 5, 6], [1, 6, 2], // right (+x)
            [3, 2, 6], [3, 6, 7], // top (+y)
            [4, 5, 1], [4, 1, 0], // bottom (-y)
        ];
        (p, n, t)
    };

    let (pos_p, nrm_p, tri_p) = make_closed_box(-0.9, 2.4, 0.14, 2.0, -0.95, 0.95);
    let (pos_m, nrm_m, tri_m) = make_closed_box(-0.9, 2.4, -2.0, -0.14, -0.95, 0.95);
    let col_pos = [0x93b5e1u32];
    let col_neg = [0xe2a8a8u32];
    let surf_mat = MeshMaterial {
        opacity: 0.82,
        ambient: 0.32,
        diffuse: 0.68,
        specular: 0.35,
        shininess: 12.0,
        rim_strength: 0.15,
        cel_bands: 0,
        flat_shading: false,
        all_layers: false,
        mesh_overlay: false,
        surface_id: 0,
    };
    let draws = [
        SurfaceDraw {
            pos: &pos_p,
            nrm: &nrm_p,
            tri: &tri_p,
            colors: &col_pos,
            material: surf_mat,
            outline: OutlineSpec::default(),
            wireframe: false,
            dots: false,
        },
        SurfaceDraw {
            pos: &pos_m,
            nrm: &nrm_m,
            tri: &tri_m,
            colors: &col_neg,
            material: surf_mat,
            outline: OutlineSpec::default(),
            wireframe: false,
            dots: false,
        },
    ];

    let (w, h) = (128u32, 128u32);
    app.sync_scene_cache(true);
    let cam = app.make_camera(w as i32, h as i32, 1.0, None);
    let (k, pan_x, pan_y) = cam.ortho_params();
    let world_to_px = |wx: f32, wy: f32| -> (usize, usize) {
        let sx = ((w as f32 * 0.5 + pan_x) + wx * k).round() as usize;
        let sy = ((h as f32 * 0.5 + pan_y) - wy * k).round() as usize;
        (sx.min(w as usize - 1), sy.min(h as usize - 1))
    };

    let rt_no_surf = RtScene::from_frame(&app.build_frame(cam, &[], None));
    let rt_with_surf = RtScene::from_frame(&app.build_frame(cam, &draws, None));

    let done = AtomicUsize::new(0);
    let cancel = AtomicBool::new(false);

    // --- Case 1: Default Live settings (`Headlight + Plastic`, `!uses_pbr()`) ---
    let cfg_default = PathTraceConfig {
        width: w,
        height: h,
        samples: 16,
        max_bounces: 3,
        transparent_bg: false,
        dof_aperture: 0.0,
        dof_focus_dist: 0.0,
        camera: cam,
        look: RenderSettings::default(),
    };
    let cpu_def_no = trace_cpu(&rt_no_surf, &cfg_default, &done, &cancel).unwrap();
    let cpu_def_ws = trace_cpu(&rt_with_surf, &cfg_default, &done, &cancel).unwrap();

    let (nb_eq_x, nb_eq_y) = world_to_px(1.5, 0.0);
    let (si_left_x, si_left_y) = world_to_px(-1.8, 0.0);
    let (si_top_x, si_top_y) = world_to_px(-0.1, 1.1);

    let verify_default = |label: &str, img_no: &[[f32; 4]], img_ws: &[[f32; 4]]| {
        // 1a) Exposed Nb equatorial strip (in nodal gap between lobes) & left Si atom must NOT be
        //     darkened or tinted by orbital shadows or orbital reflections when orbitals are shown
        for &(tag, px_x, px_y) in &[
            ("Nb equatorial strip", nb_eq_x, nb_eq_y),
            ("Left Si center", si_left_x, si_left_y),
            ("Left Si right side", si_left_x + 5, si_left_y),
        ] {
            let a = img_no[px_y * w as usize + px_x];
            let b = img_ws[px_y * w as usize + px_x];
            let d = (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs();
            assert!(
                d < 0.01,
                "{label}: {tag} ({px_x},{px_y}) changed when orbitals added ({a:?} vs {b:?}, diff={d})"
            );
        }
        // 1b) Default Headlight sphere center must match Live Headlight sphere shading (no ACES graying or 2nd bullseye)
        //     At sphere center (nx=0, ny=0): light = 0.35^2 + 0.35^2 = 0.245, gloss = 0, factor = 1.25 - 0.4*0.245 = 1.152.
        //     Upper-left (-0.35*r, +0.35*r) must be brighter than center, and lower-right (+0.35*r, -0.35*r) dimmer than center.
        let p_c = img_ws[si_left_y * w as usize + si_left_x];
        let p_ul = img_ws[(si_left_y - 3) * w as usize + (si_left_x - 3)];
        let p_lr = img_ws[(si_left_y + 3) * w as usize + (si_left_x + 3)];
        let lum = |p: [f32; 4]| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
        assert!(
            lum(p_ul) > lum(p_c) && lum(p_c) > lum(p_lr),
            "{label}: default Headlight sphere should decrease smoothly from upper-left highlight ({p_ul:?}) -> center ({p_c:?}) -> lower-right ({p_lr:?})"
        );
        // 1c) Zero Monte Carlo speckle dots on smooth interior atom surface
        let p_n1 = img_ws[nb_eq_y * w as usize + nb_eq_x];
        let p_n2 = img_ws[nb_eq_y * w as usize + (nb_eq_x + 1)];
        let step_nb = ((p_n1[0] - p_n2[0]).abs() + (p_n1[1] - p_n2[1]).abs() + (p_n1[2] - p_n2[2]).abs()) / 3.0;
        assert!(
            step_nb < 0.03,
            "{label}: adjacent Nb equatorial pixels have speckle noise ({p_n1:?} vs {p_n2:?}, step={step_nb})"
        );
    };
    verify_default("CPU Default", &cpu_def_no, &cpu_def_ws);

    // --- Case 2: PBR Studio Lighting + Shadows (`uses_pbr() == true`, `Plastic` atoms) ---
    let pbr_look = RenderSettings {
        light_preset: LightPreset::StudioThreePoint,
        atom_material: MaterialPreset::Plastic,
        shadows: true,
        ..RenderSettings::default()
    };
    let cfg_pbr = PathTraceConfig {
        look: pbr_look,
        ..cfg_default
    };
    let cpu_pbr_no = trace_cpu(&rt_no_surf, &cfg_pbr, &done, &cancel).unwrap();
    let cpu_pbr_ws = trace_cpu(&rt_with_surf, &cfg_pbr, &done, &cancel).unwrap();

    let verify_pbr = |label: &str, img_no: &[[f32; 4]], img_ws: &[[f32; 4]]| {
        // 2a) Exposed Nb equatorial strip & left Si right side must NOT receive dark tent shadows or
        //     blue/pink oval reflections from volumetric orbital lobes
        for &(tag, px_x, px_y) in &[
            ("PBR Nb equatorial strip", nb_eq_x, nb_eq_y),
            ("PBR Left Si right side", si_left_x + 5, si_left_y),
        ] {
            let a = img_no[px_y * w as usize + px_x];
            let b = img_ws[px_y * w as usize + px_x];
            let d = (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs();
            assert!(
                d < 0.015,
                "{label}: {tag} darkened/tinted by orbital mesh ({a:?} vs {b:?}, diff={d})"
            );
        }
        // 2b) Enclosed top Si atom (inside 0.82-opacity blue lobe) must stay brightly lit underneath
        //     the translucent lobe rather than darkened by 50-72% orbital shadow + trapped GI
        let top_with_lobe = img_ws[si_top_y * w as usize + si_top_x];
        let top_atom_only = img_no[si_top_y * w as usize + si_top_x];
        // Blue lobe pixel away from atom (`x = +0.7, y = +1.1`)
        let (lobe_x, lobe_y) = world_to_px(0.7, 1.1);
        let pure_lobe_over_white = img_ws[lobe_y * w as usize + lobe_x];
        // Since pure_lobe_over_white = a*C_lobe + (1-a)*1.0 and top_with_lobe = a*C_lobe + (1-a)*top_atom_only,
        // `pure_lobe_over_white - top_with_lobe` must be approximately `(1 - a) * (1.0 - top_atom_only)`!
        let a_est = 0.82f32;
        for ch in 0..3 {
            let expected_diff = (1.0 - a_est) * (1.0 - top_atom_only[ch]);
            let actual_diff = pure_lobe_over_white[ch] - top_with_lobe[ch];
            assert!(
                (actual_diff - expected_diff).abs() < 0.06,
                "{label}: enclosed top Si ch={ch} was overly darkened inside lobe (lobe_white={pure_lobe_over_white:?}, top_with_lobe={top_with_lobe:?}, atom_only={top_atom_only:?})"
            );
        }
        // 2c) Smooth highlight neighborhood on PBR Plastic sphere (no white stipple firefly dots)
        let mut max_step = 0.0f32;
        for dx in -2i32..2 {
            let i0 = (si_left_y as i32 * w as i32 + si_left_x as i32 + dx) as usize;
            let i1 = i0 + 1;
            let s = ((img_no[i0][0] - img_no[i1][0]).abs()
                + (img_no[i0][1] - img_no[i1][1]).abs()
                + (img_no[i0][2] - img_no[i1][2]).abs())
                / 3.0;
            max_step = max_step.max(s);
        }
        assert!(
            max_step < 0.08,
            "{label}: PBR Plastic sphere has high pixel-to-pixel stipple noise (max_step={max_step})"
        );
    };
    verify_pbr("CPU PBR", &cpu_pbr_no, &cpu_pbr_ws);

    #[cfg(feature = "gpu")]
    if let Some((device, queue, crate::gpu::probe::GpuTier::TierA)) =
        crate::render::gpu::create_headless_device()
    {
        let run_gpu = |rt: &RtScene, c: PathTraceConfig| -> Vec<[f32; 4]> {
            let mut job =
                crate::render::gpu::pathtrace::GpuPathTraceJob::new(&device, &queue, rt, c)
                    .expect("GpuPathTraceJob init");
            while !job.is_done() {
                job.step(&device, &queue).expect("GpuPathTraceJob step");
            }
            job.take_output()
        };
        let gpu_def_no = run_gpu(&rt_no_surf, cfg_default);
        let gpu_def_ws = run_gpu(&rt_with_surf, cfg_default);
        verify_default("GPU Default", &gpu_def_no, &gpu_def_ws);

        let gpu_pbr_no = run_gpu(&rt_no_surf, cfg_pbr);
        let gpu_pbr_ws = run_gpu(&rt_with_surf, cfg_pbr);
        verify_pbr("GPU PBR", &gpu_pbr_no, &gpu_pbr_ws);
    }
}

#[test]
fn publication_export_modal_options_and_size_presets_work() {
    use crate::app::tests::load_xyz;
    use crate::render::raytrace::{PubRenderMode, PubSizePreset};
    use crate::render::{Buffers, Canvas};

    let mut app = load_xyz("2\n\nC 0 0 0\nO 1.2 0 0\n");
    app.open_export_prompt();
    assert!(app.dialogs.export_prompt.is_some());

    let lay = app.export_box();
    // Click Path Traced mode button in the dedicated subwindow
    app.export_win.win.mouse = ((lay.mode_r[2].0 + 4) as f32, (lay.mode_r[2].1 + 4) as f32);
    assert!(app.export_click_options());
    assert_eq!(app.dialogs.export_mode, PubRenderMode::PathTraced);

    // Click Slide 16:9 preset
    app.export_win.win.mouse = ((lay.size_r[4].0 + 4) as f32, (lay.size_r[4].1 + 4) as f32);
    assert!(app.export_click_options());
    assert_eq!(app.dialogs.export_size_preset, PubSizePreset::Slide16x9);
    let (sw, sh, _, _) = app.export_dims_for_preset(300, PubSizePreset::Slide16x9);
    assert_eq!((sw, sh), (3840, 2160));

    // Toggle Transparent BG and 16-bit
    app.export_win.win.mouse = ((lay.transparent_r.0 + 4) as f32, (lay.transparent_r.1 + 4) as f32);
    assert!(app.export_click_options());
    assert!(app.dialogs.export_transparent);
    app.export_win.win.mouse = ((lay.bit16_r.0 + 4) as f32, (lay.bit16_r.1 + 4) as f32);
    assert!(app.export_click_options());
    assert!(app.dialogs.export_bit16);

    // Paint the Render Publication Image subwindow directly
    let (w, h) = app.export_win.win.size;
    let mut px = vec![0xffffffu32; (w * h) as usize];
    let mut buf = Buffers::default();
    let mut canvas = Canvas { px: &mut px, buf: &mut buf, w, h };
    app.paint_export_window(&mut canvas, 1.0);
    assert!(px.iter().any(|&c| c == 0x2563eb));
}

#[test]
fn redraw_requests_and_orbital_switches_clear_pending_gpu_refinement() {
    use crate::app::tests::load_xyz;
    use crate::chem::orbital_eval::GridQuality;
    use crate::render::material::QualityPreset;
    use std::path::Path;
    use std::time::{Duration, Instant};

    let mut app = load_xyz("2\n\nC 0 0 0\nO 1.2 0 0\n");
    app.render_settings.quality = QualityPreset::Balanced;

    // 1. Direct redraw helpers must cancel any armed/in-flight progressive AA refinement step
    // so coalesced OS RedrawRequested events never swallow a scene update into `is_refine_step = true`.
    let arm_refinement = |app: &mut crate::app::App| {
        app.view.refine_samples_done = 5;
        app.view.refine_step_pending = true;
        app.view.refine_due = Some(Instant::now() + Duration::from_millis(16));
    };

    arm_refinement(&mut app);
    app.request_redraw_all();
    assert!(!app.view.refine_step_pending, "request_redraw_all must clear refine_step_pending");
    assert_eq!(app.view.refine_samples_done, 0, "request_redraw_all must reset refine_samples_done");
    assert!(app.view.refine_due.is_none(), "request_redraw_all must clear refine_due");

    arm_refinement(&mut app);
    app.request_main_redraw_immediate();
    assert!(!app.view.refine_step_pending, "request_main_redraw_immediate must clear refine_step_pending");
    assert_eq!(app.view.refine_samples_done, 0, "request_main_redraw_immediate must reset refine_samples_done");
    assert!(app.view.refine_due.is_none(), "request_main_redraw_immediate must clear refine_due");

    arm_refinement(&mut app);
    app.view.last_draw_start = None;
    let _ = app.request_main_redraw_paced(Instant::now());
    assert!(!app.view.refine_step_pending, "request_main_redraw_paced must clear refine_step_pending");
    assert_eq!(app.view.refine_samples_done, 0, "request_main_redraw_paced must reset refine_samples_done");
    assert!(app.view.refine_due.is_none(), "request_main_redraw_paced must clear refine_due");

    // 2. Async orbital switch (`4.fch`: MO 0 -> MO 1) completing while a refinement step is pending
    // must reset progressive AA state on both `ComputeDone` and `SurfaceBuilt` polls.
    app.open(Path::new("tests/cube_fchk/4.fch"));
    app.fields.grid_quality = GridQuality::Coarse;
    assert!(app.fields.request_orbital(0, false, app.mol.origin));
    let deadline = Instant::now() + Duration::from_secs(10);
    while app.fields.has_active_work() {
        let _ = app.poll_compute_and_surfaces();
        assert!(Instant::now() < deadline, "timed out waiting for MO 0");
        std::thread::sleep(Duration::from_millis(5));
    }
    let _ = app.poll_compute_and_surfaces();
    let rev_mo0 = app.fields.surface_rev;

    // Arm progressive AA as if MO 0 finished its initial 5-sample Balanced pass and `tick_gpu_refinement` fired.
    arm_refinement(&mut app);
    assert!(app.fields.request_orbital(1, false, app.mol.origin));
    let mut redraw_polls = 0usize;
    let deadline = Instant::now() + Duration::from_secs(10);
    while app.fields.has_active_work() || redraw_polls == 0 {
        if app.poll_compute_and_surfaces() {
            redraw_polls += 1;
            assert!(
                !app.view.refine_step_pending && app.view.refine_samples_done == 0 && app.view.refine_due.is_none(),
                "poll_compute_and_surfaces redraw #{redraw_polls} must reset progressive AA refinement"
            );
            // If `ComputeDone` just handed mesh extraction to `SurfaceBuilder`, simulate the
            // main window redrawing + re-arming Balanced refinement right before `SurfaceBuilt` arrives.
            if app.fields.has_active_work() {
                arm_refinement(&mut app);
            }
        }
        if !app.fields.has_active_work() && redraw_polls > 0 {
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for MO 1");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(app.fields.surface_rev > rev_mo0, "switching to MO 1 must bump surface_rev");
    assert!(!app.view.refine_step_pending, "orbital switch completion must not leave refine_step_pending set");
    assert_eq!(app.view.refine_samples_done, 0, "orbital switch completion must reset refine_samples_done to 0");
    assert!(app.view.refine_due.is_none(), "orbital switch completion must clear refine_due");
}
