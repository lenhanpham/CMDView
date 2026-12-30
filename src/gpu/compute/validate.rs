//! Startup smoke test and pre-flight probe validation for GPU compute kernels.

use crate::chem::basis::{Orbital, OrbitalOccupationKind, Shell, ShellConvention, Spin, Wavefunction};
use crate::chem::orbital_eval::{eval_orbital_at_point, GridSpec};
use crate::chem::probes::{within_tolerance, ProbeKind};
use crate::chem::Atom;
use crate::gpu::compute::device::ComputeDevice;
use crate::gpu::compute::kernels::Kernel;
use crate::gpu::compute::orbitals::eval_orbital_on_grid_gpu;
use crate::gpu::compute::stream::{run_grid_chunks, run_point_chunks, ComputeTimings, GridJob};
use crate::gpu::compute::voxel_bohr;
use std::ops::Range;

/// Validate `probes` against `cpu_eval` by dispatching one `1x1x1` probe grid per probe.
/// When `job.per_chunk` is present, it receives single-plane `pi..(pi + 1)` ranges in the parent `job.spec` x-coordinates
/// so local-matrix candidate sets stay monotone subsets of aligned slabs.
/// Numerical mismatches return `Err` naming the failing probe without marking `job.dev` failed.
pub(crate) fn preflight_grid<'a>(
    job: &mut GridJob<'a, '_>,
    probes: &[[usize; 3]],
    cpu_eval: &dyn Fn([f64; 3]) -> f64,
    kind: ProbeKind,
) -> Result<(), String> {
    if probes.is_empty() {
        return Ok(());
    }
    let [nx, ny, nz] = job.spec.dims;
    let mut dummy_timings = ComputeTimings::default();
    let kind_name = kind.label();

    for &[pi, pj, pk] in probes {
        if pi >= nx || pj >= ny || pk >= nz {
            return Err(format!(
                "GPU {kind_name} pre-flight probe ({pi},{pj},{pk}) out of bounds for dims {dims:?}",
                dims = job.spec.dims
            ));
        }
        let origin = voxel_bohr(&job.spec, pi, pj, pk);
        let brick_spec = GridSpec {
            origin,
            axes: job.spec.axes,
            dims: [1, 1, 1],
        };
        let mut brick_out = vec![0.0f32; 1];

        let mut mapped_cb = job.per_chunk.as_deref_mut().map(|f| {
            move |r: Range<usize>| f((r.start + pi)..(r.end + pi))
        });
        let mut brick_job = GridJob {
            dev: job.dev,
            kernel: job.kernel,
            spec: brick_spec,
            bindings: job.bindings,
            seed_cost_per_voxel: job.seed_cost_per_voxel,
            meta: job.meta,
            meta_flags: job.meta_flags,
            max_slab_nx: job.max_slab_nx,
            accumulate: false,
            per_chunk: mapped_cb.as_mut().map(|cb| {
                cb as &mut dyn FnMut(Range<usize>) -> Result<Vec<(u32, wgpu::Buffer)>, String>
            }),
        };
        if run_grid_chunks(&mut brick_job, &mut brick_out, None, (0, 1), &mut dummy_timings)?
            .is_none()
        {
            return Err(format!(
                "GPU {kind_name} pre-flight unexpectedly cancelled at probe ({pi},{pj},{pk})"
            ));
        }

        let gpu_v = brick_out[0] as f64;
        let cpu_v = cpu_eval(origin);
        if !within_tolerance(kind, gpu_v, cpu_v) {
            return Err(format!(
                "GPU {kind_name} pre-flight mismatch at probe ({pi},{pj},{pk}): gpu={gpu_v:.6e}, cpu={cpu_v:.6e}"
            ));
        }
    }
    Ok(())
}

/// Validate `probe_indices` against `cpu_eval` in a single batched point-kernel dispatch.
/// Numerical mismatches return `Err` naming the failing probe index without marking `dev` failed.
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn preflight_points(
    dev: &ComputeDevice,
    kernel: &Kernel,
    points_bohr: &[[f64; 3]],
    probe_indices: &[usize],
    bindings: &[wgpu::BindGroupEntry<'_>],
    meta: [u32; 4],
    cpu_eval: &dyn Fn([f64; 3]) -> f64,
    kind: ProbeKind,
) -> Result<(), String> {
    if probe_indices.is_empty() {
        return Ok(());
    }
    let kind_name = kind.label();
    let mut probe_pts = Vec::with_capacity(probe_indices.len());
    for &idx in probe_indices {
        let Some(&p) = points_bohr.get(idx) else {
            return Err(format!(
                "GPU {kind_name} pre-flight probe index {idx} out of bounds for {} points",
                points_bohr.len()
            ));
        };
        probe_pts.push(p);
    }

    let mut probe_out = vec![0.0f32; probe_pts.len()];
    let mut dummy_timings = ComputeTimings::default();
    if run_point_chunks(
        dev,
        kernel,
        &probe_pts,
        bindings,
        1.0,
        meta,
        &mut probe_out,
        false,
        None,
        (0, probe_pts.len() as u32),
        &mut dummy_timings,
    )?
    .is_none()
    {
        return Err(format!("GPU {kind_name} pre-flight unexpectedly cancelled"));
    }

    for (k, &idx) in probe_indices.iter().enumerate() {
        let gpu_v = probe_out[k] as f64;
        let cpu_v = cpu_eval(probe_pts[k]);
        if !within_tolerance(kind, gpu_v, cpu_v) {
            return Err(format!(
                "GPU {kind_name} pre-flight mismatch at probe point {idx}: gpu={gpu_v:.6e}, cpu={cpu_v:.6e}"
            ));
        }
    }
    Ok(())
}

/// Run a single s-shell `OrbitalGrid` brick (4x4x4) on `dev` and verify every voxel against CPU `f64`.
pub(crate) fn run_compute_smoke_test(dev: &ComputeDevice) -> Result<(), String> {
    let shell = Shell::new(
        [0.0, 0.0, 0.0],
        0,
        true,
        ShellConvention::Fchk,
        vec![0.8],
        &[1.0],
        true,
        true,
    );
    let wf = Wavefunction {
        atoms: vec![Atom {
            s: "H".into(),
            p: [0.0, 0.0, 0.0],
        }],
        coords_bohr: vec![[0.0, 0.0, 0.0]],
        nuclear_charges: vec![1.0],
        shells: vec![shell],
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
    let spec = GridSpec {
        origin: [-1.0, -1.0, -1.0],
        axes: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
        dims: [4, 4, 4],
    };

    let grid = eval_orbital_on_grid_gpu(dev, &wf, 0, spec, "smoke".into(), None)?
        .ok_or_else(|| "Compute smoke test unexpectedly cancelled".to_string())?;
    if dev.has_failed() {
        let detail = dev
            .last_error
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .unwrap_or_else(|| "Compute GPU device reported failure during smoke test".into());
        return Err(detail);
    }
    if grid.dims != spec.dims || grid.data.len() != 64 {
        return Err(format!(
            "Compute smoke test unexpected grid shape: dims={:?}, len={}",
            grid.dims,
            grid.data.len()
        ));
    }

    let [nx, ny, nz] = spec.dims;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let idx = (i * ny + j) * nz + k;
                let cpu_v = eval_orbital_at_point(&wf, 0, voxel_bohr(&spec, i, j, k), true);
                let gpu_v = grid.data[idx] as f64;
                if !within_tolerance(ProbeKind::Orbital, gpu_v, cpu_v) {
                    return Err(format!(
                        "Compute smoke test mismatch at ({i},{j},{k}): gpu={gpu_v:.6e}, cpu={cpu_v:.6e}"
                    ));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::esp::EspEvaluator;
    use crate::chem::probes::{select_grid_probes, select_point_probes};
    use crate::gpu::bytes::{slice_as_bytes, PodBytes};
    use crate::gpu::compute::kernels::KernelId;
    use crate::gpu::compute::pack_wavefunction_shells;
    use crate::gpu::compute::stream::{upload_storage, GridJob};
    use std::cell::RefCell;
    use std::ops::Range;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TestNucleus {
        pos_q: [f32; 4],
    }
    unsafe impl PodBytes for TestNucleus {}

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TestPair {
        p_gamma: [f32; 4],
        meta: [u32; 4],
    }
    unsafe impl PodBytes for TestPair {}

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TestTerm {
        index: u32,
        weight: f32,
    }
    unsafe impl PodBytes for TestTerm {}

    fn single_h_wavefunction() -> Wavefunction {
        let shell = Shell::new(
            [0.0, 0.0, 0.0],
            0,
            true,
            ShellConvention::Fchk,
            vec![0.8],
            &[1.0],
            true,
            true,
        );
        Wavefunction {
            atoms: vec![Atom {
                s: "H".into(),
                p: [0.0, 0.0, 0.0],
            }],
            coords_bohr: vec![[0.0, 0.0, 0.0]],
            nuclear_charges: vec![1.0],
            shells: vec![shell],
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
        }
    }

    #[test]
    fn preflight_grid_and_points_pass_matching_and_fail_without_disabling_device() {
        let allow_sw = std::env::var("CMDVIEW_ALLOW_SOFTWARE_GPU")
            .ok()
            .is_some_and(|v| v == "1");
        let Ok(dev) = ComputeDevice::open_headless(allow_sw) else {
            return;
        };

        let wf = single_h_wavefunction();
        let spec = GridSpec {
            origin: [-2.0, -2.0, -2.0],
            axes: [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]],
            dims: [9, 9, 9],
        };
        let (mut gpu_shells, gpu_prims) = pack_wavefunction_shells(&wf).unwrap();
        gpu_shells[0].bound[0] = 1.0;
        let kernel = dev.kernels.get_checked(&dev, KernelId::OrbitalGrid).unwrap();
        let shells_buf = upload_storage(&dev, slice_as_bytes(&gpu_shells), "Test Shells").unwrap();
        let prims_buf = upload_storage(&dev, slice_as_bytes(&gpu_prims), "Test Prims").unwrap();
        let coefs_buf = upload_storage(&dev, slice_as_bytes(&[1.0f32]), "Test Coefs").unwrap();
        let bindings = [
            wgpu::BindGroupEntry {
                binding: 1,
                resource: shells_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: prims_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: coefs_buf.as_entire_binding(),
            },
        ];

        let cpu_ok = |p: [f64; 3]| eval_orbital_at_point(&wf, 0, p, true);
        let probes = select_grid_probes(&spec, &wf.coords_bohr, &cpu_ok, ProbeKind::Orbital);
        assert!(!probes.is_empty());

        let seen_ranges: RefCell<Vec<Range<usize>>> = RefCell::new(Vec::new());
        let mut per_chunk = |r: Range<usize>| -> Result<Vec<(u32, wgpu::Buffer)>, String> {
            seen_ranges.borrow_mut().push(r);
            let cand_buf =
                upload_storage(&dev, slice_as_bytes(&[1u32, 0u32]), "Test Candidates")?;
            Ok(vec![(4, cand_buf)])
        };
        let mut job = GridJob {
            dev: &dev,
            kernel: &kernel,
            spec,
            bindings: &bindings,
            seed_cost_per_voxel: 16.0,
            meta: [wf.nbf as u32, 0, 0, wf.shells.len() as u32],
            meta_flags: 0,
            max_slab_nx: None,
            accumulate: false,
            per_chunk: Some(&mut per_chunk),
        };
        preflight_grid(&mut job, &probes, &cpu_ok, ProbeKind::Orbital)
            .expect("matching orbital preflight must pass");
        assert!(!dev.has_failed());
        let expected_ranges: Vec<Range<usize>> = probes
            .iter()
            .map(|&[pi, _, _]| pi..(pi + 1))
            .collect();
        assert_eq!(*seen_ranges.borrow(), expected_ranges);

        let bad_cpu = |_: [f64; 3]| 99.0;
        let err = preflight_grid(&mut job, &probes[..1], &bad_cpu, ProbeKind::Orbital)
            .expect_err("mismatched orbital preflight must fail");
        let [pi, pj, pk] = probes[0];
        assert!(
            err.contains(&format!("({pi},{pj},{pk})")),
            "error must name failing probe: {err}"
        );
        assert!(
            !dev.has_failed(),
            "probe mismatch must not mark device failed"
        );

        // Points preflight (ESP)
        let dm = wf.density_from_orbitals(false);
        let esp_eval = EspEvaluator::new(&wf, &dm);
        let esp_kernel = dev.kernels.get_checked(&dev, KernelId::EspPoints).unwrap();
        let nuc_data = [TestNucleus {
            pos_q: [0.0, 0.0, 0.0, 1.0],
        }];
        let mut pair_data = Vec::new();
        let mut term_data = Vec::new();
        for pr in &esp_eval.pairs {
            let sqrt_2g = (2.0 * pr.gamma).sqrt();
            let t_start = term_data.len() as u32;
            let s = pr.term_start as usize;
            let e = s + pr.term_count as usize;
            for (&idx, &w) in esp_eval.term_index[s..e]
                .iter()
                .zip(&esp_eval.term_weight[s..e])
            {
                let ord = crate::gpu::compute::esp::hermite_ord(idx);
                term_data.push(TestTerm {
                    index: idx as u32,
                    weight: (w * sqrt_2g.powi(ord as i32)) as f32,
                });
            }
            pair_data.push(TestPair {
                p_gamma: [
                    pr.p[0] as f32,
                    pr.p[1] as f32,
                    pr.p[2] as f32,
                    pr.gamma as f32,
                ],
                meta: [t_start, pr.term_count, pr.l_sum as u32, 0],
            });
        }
        let nuc_buf = upload_storage(&dev, slice_as_bytes(&nuc_data), "Test ESP Nuc").unwrap();
        let pair_buf = upload_storage(&dev, slice_as_bytes(&pair_data), "Test ESP Pairs").unwrap();
        let term_buf = upload_storage(&dev, slice_as_bytes(&term_data), "Test ESP Terms").unwrap();
        let esp_bindings = [
            wgpu::BindGroupEntry {
                binding: 2,
                resource: nuc_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: pair_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: term_buf.as_entire_binding(),
            },
        ];
        let pts = vec![[0.05, 0.0, 0.0], [1.0, 0.5, 0.0], [-1.2, 0.4, 0.8]];
        let pt_probes = select_point_probes(&pts, &esp_eval.nuc_coords);
        assert_eq!(pt_probes, vec![1, 2]);
        let esp_cpu = |p: [f64; 3]| esp_eval.eval_point(p);
        preflight_points(
            &dev,
            &esp_kernel,
            &pts,
            &pt_probes,
            &esp_bindings,
            [1, 0, pair_data.len() as u32, 1],
            &esp_cpu,
            ProbeKind::Esp,
        )
        .expect("matching ESP preflight must pass");
        assert!(!dev.has_failed());

        let esp_err = preflight_points(
            &dev,
            &esp_kernel,
            &pts,
            &pt_probes,
            &esp_bindings,
            [1, 0, pair_data.len() as u32, 1],
            &bad_cpu,
            ProbeKind::Esp,
        )
        .expect_err("mismatched ESP preflight must fail");
        assert!(
            esp_err.contains("1"),
            "error must name failing probe index: {esp_err}"
        );
        assert!(
            !dev.has_failed(),
            "ESP probe mismatch must not mark device failed"
        );
    }
}
