//! Multithreaded Rust CPU Monte Carlo path tracer sharing `RtScene` (SAH BVH) and `MaterialPreset` with the GPU path tracer.
//! Provides identical publication-quality soft area shadows, global illumination, reflections, glass refraction,
//! procedural Wood/Marble/Brushed materials, DOF, and transparent backgrounds on VPS/headless/CPU-only systems.

use crate::chem::{cross, dot, len};
use crate::render::camera::Projection;
use crate::render::material::{BackgroundStyle, LightPreset, LightRig, MaterialParams, MaterialPreset};
use crate::render::raytrace::bvh::{RayHit, RtScene};
use crate::render::raytrace::PathTraceConfig;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const PI: f32 = std::f32::consts::PI;
const TAU: f32 = std::f32::consts::TAU;

/// Render `scene` with the multithreaded CPU path tracer into sRGB `[r, g, b, a]` floats in `[0, 1]`.
/// Updates `tiles_done` as 32x32 tiles complete and aborts early if `cancel` becomes `true`.
pub(crate) fn trace_cpu(
    scene: &RtScene,
    cfg: &PathTraceConfig,
    tiles_done: &AtomicUsize,
    cancel: &AtomicBool,
) -> Option<Vec<[f32; 4]>> {
    let w = cfg.width.max(1) as usize;
    let h = cfg.height.max(1) as usize;
    let mut out = vec![[0.0f32; 4]; w * h];

    let tile_sz = 32usize;
    let tx_cnt = w.div_ceil(tile_sz);
    let ty_cnt = h.div_ceil(tile_sz);
    let total_tiles = tx_cnt * ty_cnt;

    let rig = resolve_world_rig(cfg);
    let mats: [MaterialParams; 19] = MaterialPreset::ALL.map(MaterialPreset::params);
    let cam_basis = build_cam_basis(cfg);

    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(total_tiles.max(1))
        .min(16);

    // Split output rows into disjoint horizontal tile-row strips so workers need zero locks
    let mut tile_rows: Vec<(usize, usize, &mut [[f32; 4]])> = Vec::with_capacity(ty_cnt);
    let mut rem = &mut out[..];
    for ty in 0..ty_cnt {
        let y0 = ty * tile_sz;
        let y1 = (y0 + tile_sz).min(h);
        let elems = (y1 - y0) * w;
        let (strip, rest) = rem.split_at_mut(elems);
        rem = rest;
        tile_rows.push((y0, y1, strip));
    }

    let next_row = AtomicUsize::new(0);
    let row_mutexes: Vec<std::sync::Mutex<Option<&mut [[f32; 4]]>>> = tile_rows
        .into_iter()
        .map(|(_, _, s)| std::sync::Mutex::new(Some(s)))
        .collect();
    let cam_basis_ref = &cam_basis;
    let rig_ref = &rig;
    let mats_ref = &mats;

    std::thread::scope(|s| {
        for _ in 0..threads {
            let row_mutexes = &row_mutexes;
            let next_row = &next_row;
            s.spawn(move || loop {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let ty = next_row.fetch_add(1, Ordering::Relaxed);
                if ty >= ty_cnt {
                    return;
                }
                let y0 = ty * tile_sz;
                let y1 = (y0 + tile_sz).min(h);
                let mut guard = row_mutexes[ty].lock().unwrap();
                let Some(strip) = guard.take() else { continue };
                for tx in 0..tx_cnt {
                    if cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    let x0 = tx * tile_sz;
                    let x1 = (x0 + tile_sz).min(w);
                    render_tile(
                        scene,
                        cfg,
                        rig_ref,
                        mats_ref,
                        cam_basis_ref,
                        x0,
                        x1,
                        y0,
                        y1,
                        w,
                        strip,
                    );
                    tiles_done.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });

    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    Some(out)
}

struct CamBasis {
    right: [f32; 3],
    up: [f32; 3],
    fwd: [f32; 3], // points from origin toward camera (+Z in view space)
    k_ortho: f32,
    pan_x: f32,
    pan_y: f32,
    is_persp: bool,
    cam_dist: f32,
}

fn build_cam_basis(cfg: &PathTraceConfig) -> CamBasis {
    let r = cfg.camera.rot;
    // Rows of `rot` are world-space X_view, Y_view, Z_view
    let (k_ortho, pan_x, pan_y) = cfg.camera.ortho_params();
    let (is_persp, cam_dist) = match cfg.camera.projection {
        Projection::Orthographic => (false, (cfg.camera.size * 3.5).max(30.0)),
        Projection::Perspective { fov_y_deg } => {
            let half_fov = (fov_y_deg.clamp(5.0, 120.0) * 0.5).to_radians();
            let tan_h = half_fov.tan().max(1e-4);
            let dist = (cfg.camera.size / cfg.camera.zoom.max(1e-4)) / tan_h;
            (true, dist)
        }
    };
    CamBasis {
        right: r[0],
        up: r[1],
        fwd: r[2],
        k_ortho: k_ortho.max(1e-5),
        pan_x,
        pan_y,
        is_persp,
        cam_dist,
    }
}

fn resolve_world_rig(cfg: &PathTraceConfig) -> LightRig {
    let mut rig = cfg.look.build_light_rig();
    if cfg.look.camera_fixed_lights {
        let r = cfg.camera.rot;
        for l in &mut rig.lights {
            let v = l.dir;
            // Transform view-space light direction into world space using transpose(rot)
            let w = [
                r[0][0] * v[0] + r[1][0] * v[1] + r[2][0] * v[2],
                r[0][1] * v[0] + r[1][1] * v[1] + r[2][1] * v[2],
                r[0][2] * v[0] + r[1][2] * v[1] + r[2][2] * v[2],
            ];
            let wl = len(w).max(1e-6);
            l.dir = [w[0] / wl, w[1] / wl, w[2] / wl];
        }
    }
    rig
}

#[allow(clippy::too_many_arguments)]
fn render_tile(
    scene: &RtScene,
    cfg: &PathTraceConfig,
    rig: &LightRig,
    mats: &[MaterialParams; 19],
    cam: &CamBasis,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    full_w: usize,
    strip: &mut [[f32; 4]],
) {
    let wf = cfg.width as f32;
    let hf = cfg.height as f32;
    let spp = cfg.samples.max(1);
    let inv_spp = 1.0 / spp as f32;
    let exposure = cfg.look.exposure.max(0.05);
    let use_pbr = cfg.look.uses_pbr();
    let surface_use_rig = use_pbr && cfg.look.surface_uses_pbr_lighting();
    let cast_shadows = cfg.look.shadows || cfg.look.light_preset != LightPreset::Headlight;

    for y in y0..y1 {
        let row_off = (y - y0) * full_w;
        for x in x0..x1 {
            let mut sum_pbr_hdr = [0.0f32; 3];
            let mut sum_pbr_w = 0.0f32;
            let mut sum_surf_srgb = [0.0f32; 3];
            let mut sum_bg_w = 0.0f32;
            let mut rng = pcg_seed(x as u32, y as u32, 0x9e37_79b9);

            for s in 0..spp {
                let jx = if spp == 1 { 0.5 } else { rng_f32(&mut rng) };
                let jy = if spp == 1 { 0.5 } else { rng_f32(&mut rng) };
                let sx = x as f32 + jx;
                let sy = y as f32 + jy;

                let (ro, rd) = make_camera_ray(cam, sx, sy, wf, hf, cfg.dof_aperture, cfg.dof_focus_dist, &mut rng);
                let samp = trace_path(
                    scene,
                    cfg,
                    rig,
                    mats,
                    cam,
                    use_pbr,
                    surface_use_rig,
                    cast_shadows,
                    ro,
                    rd,
                    &mut rng,
                );
                sum_pbr_hdr[0] += samp.pbr_hdr[0];
                sum_pbr_hdr[1] += samp.pbr_hdr[1];
                sum_pbr_hdr[2] += samp.pbr_hdr[2];
                sum_pbr_w += samp.pbr_w;
                sum_surf_srgb[0] += samp.surf_srgb[0];
                sum_surf_srgb[1] += samp.surf_srgb[1];
                sum_surf_srgb[2] += samp.surf_srgb[2];
                sum_bg_w += samp.bg_w;
                let _ = s;
            }

            let avg_pbr_hdr = scale3(sum_pbr_hdr, inv_spp);
            let avg_pbr_w = (sum_pbr_w * inv_spp).clamp(0.0, 1.0);
            let avg_surf_srgb = scale3(sum_surf_srgb, inv_spp);
            let avg_bg_w = (sum_bg_w * inv_spp).clamp(0.0, 1.0);
            let center_uv = [(x as f32 + 0.5) / wf, (y as f32 + 0.5) / hf];

            strip[row_off + x] = resolve_pathtrace_pixel(
                avg_pbr_hdr,
                avg_pbr_w,
                avg_surf_srgb,
                avg_bg_w,
                exposure,
                cfg.look.background,
                center_uv,
                cfg.transparent_bg,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make_camera_ray(
    cam: &CamBasis,
    sx: f32,
    sy: f32,
    w: f32,
    h: f32,
    aperture: f32,
    focus_dist: f32,
    rng: &mut u32,
) -> ([f32; 3], [f32; 3]) {
    let vx = (sx - (w * 0.5 + cam.pan_x)) / cam.k_ortho;
    let vy = ((h * 0.5 + cam.pan_y) - sy) / cam.k_ortho;

    if !cam.is_persp {
        let mut ro = [
            cam.right[0] * vx + cam.up[0] * vy + cam.fwd[0] * cam.cam_dist,
            cam.right[1] * vx + cam.up[1] * vy + cam.fwd[1] * cam.cam_dist,
            cam.right[2] * vx + cam.up[2] * vy + cam.fwd[2] * cam.cam_dist,
        ];
        let mut rd = [-cam.fwd[0], -cam.fwd[1], -cam.fwd[2]];
        if aperture > 1e-4 {
            let (dx, dy) = sample_disk(rng);
            let f_plane = cam.cam_dist + focus_dist;
            let focus_p = [ro[0] + rd[0] * f_plane, ro[1] + rd[1] * f_plane, ro[2] + rd[2] * f_plane];
            ro = [
                ro[0] + (cam.right[0] * dx + cam.up[0] * dy) * aperture,
                ro[1] + (cam.right[1] * dx + cam.up[1] * dy) * aperture,
                ro[2] + (cam.right[2] * dx + cam.up[2] * dy) * aperture,
            ];
            rd = normalize3([focus_p[0] - ro[0], focus_p[1] - ro[1], focus_p[2] - ro[2]]);
        }
        (ro, rd)
    } else {
        let mut ro = [
            cam.fwd[0] * cam.cam_dist,
            cam.fwd[1] * cam.cam_dist,
            cam.fwd[2] * cam.cam_dist,
        ];
        // At z_view = 0, projection matches ortho scale k_ortho
        let target = [
            cam.right[0] * vx + cam.up[0] * vy,
            cam.right[1] * vx + cam.up[1] * vy,
            cam.right[2] * vx + cam.up[2] * vy,
        ];
        let mut rd = normalize3([target[0] - ro[0], target[1] - ro[1], target[2] - ro[2]]);
        if aperture > 1e-4 {
            let (dx, dy) = sample_disk(rng);
            let f_dist = (cam.cam_dist + focus_dist).max(0.5);
            let focus_p = [ro[0] + rd[0] * f_dist, ro[1] + rd[1] * f_dist, ro[2] + rd[2] * f_dist];
            ro = [
                ro[0] + (cam.right[0] * dx + cam.up[0] * dy) * aperture,
                ro[1] + (cam.right[1] * dx + cam.up[1] * dy) * aperture,
                ro[2] + (cam.right[2] * dx + cam.up[2] * dy) * aperture,
            ];
            rd = normalize3([focus_p[0] - ro[0], focus_p[1] - ro[1], focus_p[2] - ro[2]]);
        }
        (ro, rd)
    }
}

struct PathSample {
    pbr_hdr: [f32; 3],
    pbr_w: f32,
    surf_srgb: [f32; 3],
    bg_w: f32,
}

#[allow(clippy::too_many_arguments)]
fn trace_path(
    scene: &RtScene,
    cfg: &PathTraceConfig,
    rig: &LightRig,
    mats: &[MaterialParams; 19],
    cam: &CamBasis,
    use_pbr: bool,
    surface_use_rig: bool,
    cast_shadows: bool,
    mut ro: [f32; 3],
    mut rd: [f32; 3],
    rng: &mut u32,
) -> PathSample {
    let max_bounces = cfg.max_bounces.clamp(1, 6);
    let sun_ang = 0.02 + cfg.look.shadow_softness.clamp(0.0, 1.0) * 0.22;
    let cam_fixed = cfg.look.camera_fixed_lights;

    let mut rem_trans = 1.0f32;
    let mut surf_srgb = [0.0f32; 3];
    let mut pbr_hdr = [0.0f32; 3];
    let mut pbr_w = 0.0f32;
    let mut bg_w = 0.0f32;
    let mut seen_front_layer = false;
    let mut primary_atom_hit: Option<RayHit> = None;
    let mut need_atom_trace = true;

    let to_view = |v: [f32; 3]| -> [f32; 3] {
        [dot(cam.right, v), dot(cam.up, v), dot(cam.fwd, v)]
    };

    // 1. Deterministic primary-ray 3D surface compositing (preserves MeshMaterial appearance,
    //    eliminates stochastic two-wall Russian-roulette grain, and honors FrontLayer vs AllLayers).
    for _ in 0..16 {
        let Some(hit) = scene.intersect(ro, rd, 0.0015, 1e5) else {
            bg_w = rem_trans;
            need_atom_trace = false;
            break;
        };
        if hit.mat_id < 100 {
            primary_atom_hit = Some(hit);
            break;
        }

        let code = hit.mat_id - 100;
        let mat_slot = (code & 15) as usize;
        let sm = scene.surface_mats.get(mat_slot).copied().unwrap_or_default();
        let opacity = sm.light_a[0];
        let all_layers = sm.light_b[3] > 0.5;
        let is_translucent = opacity < 0.995;

        if is_translucent && !all_layers {
            if seen_front_layer {
                ro = add3(hit.pos, scale3(rd, 0.003));
                continue;
            }
            seen_front_layer = true;
        }

        let mut n_v = normalize3(to_view(hit.normal));
        if n_v[2] < 0.0 {
            n_v = [-n_v[0], -n_v[1], -n_v[2]];
        }
        let f = (1.0 - n_v[2]).clamp(0.0, 1.0);
        let fresnel = f * f * f;

        let ambient = sm.light_a[1];
        let diffuse = sm.light_a[2];
        let specular = sm.light_a[3];
        let shininess = sm.light_b[0].max(1.0);
        let rim_strength = sm.light_b[1];
        let cel_bands = sm.light_b[2];
        let alpha_hit = if is_translucent {
            (opacity + rim_strength * (1.0 - opacity) * fresnel).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let w_hit = rem_trans * alpha_hit;

        if !surface_use_rig {
            // Headlight surface shading in post-tonemap sRGB [0..1] space (matches Live GPU mesh.wgsl)
            let l1 = [-0.371_390_7f32, 0.433_289_1, 0.821_125_2];
            let h1 = [-0.194_681_4f32, 0.227_128_3, 0.954_203_9];
            let ndotl1 = dot(n_v, l1).max(0.0);
            let mut diff = 0.72 * ndotl1 + 0.28 * n_v[2];
            if cel_bands > 0.5 {
                diff = (((diff * cel_bands).floor() + 0.5) / cel_bands).clamp(0.18, 1.0);
            }
            let ndoth = dot(n_v, h1).clamp(0.0, 1.0);
            let spec = if specular > 0.001 && ndoth > 0.01 {
                specular * ndoth.powf(shininess)
            } else {
                0.0
            };
            let lit = ambient + diffuse * diff;
            let rim_glow = rim_strength * 0.28 * fresnel;
            for (dst, &alb) in surf_srgb.iter_mut().zip(&hit.albedo) {
                let sc = (alb * lit + spec + rim_glow).clamp(0.0, 1.0);
                *dst += w_hit * sc;
            }
        } else {
            // Full 4-light studio rig + soft atom-cast shadows + hemisphere ambient in linear HDR
            let albedo_lin = [
                srgb_to_linear(hit.albedo[0]),
                srgb_to_linear(hit.albedo[1]),
                srgb_to_linear(hit.albedo[2]),
            ];
            let v_dir = [-rd[0], -rd[1], -rd[2]];
            let shadow_o = add3(hit.pos, scale3(hit.normal, 0.004));
            let mut lo = [0.0f32; 3];
            for l in &rig.lights {
                if l.intensity <= 0.001 {
                    continue;
                }
                let l_base = normalize3(l.dir);
                let mut ndotl = dot(hit.normal, l_base).max(0.0);
                if cel_bands > 0.5 {
                    ndotl = (((ndotl * cel_bands).floor() + 0.5) / cel_bands).clamp(0.15, 1.0);
                }
                if ndotl <= 0.0001 {
                    continue;
                }
                let vis = if cast_shadows {
                    let (lx, ly) = sample_disk(rng);
                    let (lt, lb) = build_onb(l_base);
                    let l_jit = normalize3([
                        l_base[0] + (lt[0] * lx + lb[0] * ly) * sun_ang,
                        l_base[1] + (lt[1] * lx + lb[1] * ly) * sun_ang,
                        l_base[2] + (lt[2] * lx + lb[2] * ly) * sun_ang,
                    ]);
                    scene.shadow_transmittance(shadow_o, l_jit, 0.002, 1e4)
                } else {
                    1.0
                };
                if vis <= 0.001 {
                    continue;
                }
                let mut spec_term = 0.0f32;
                if specular > 0.001 {
                    let h_vec = normalize3_fallback(add3(l_base, v_dir), hit.normal);
                    let ndoth = dot(hit.normal, h_vec).clamp(0.0, 1.0);
                    if ndoth > 0.01 {
                        spec_term = specular * 0.45 * ndoth.powf(shininess);
                    }
                }
                for (dst, (&alb_c, &lc)) in lo.iter_mut().zip(albedo_lin.iter().zip(&l.color)) {
                    let l_col = lc * l.intensity;
                    *dst += (alb_c * (diffuse * 0.48) + spec_term) * l_col * ndotl * vis;
                }
            }
            let hemi_t = (n_v[1] * 0.5 + 0.5).clamp(0.0, 1.0);
            for c in 0..3 {
                let hemi = (rig.ambient_ground[c] * (1.0 - hemi_t) + rig.ambient_sky[c] * hemi_t)
                    * rig.ambient_strength;
                let rim_glow = rig.ambient_sky[c]
                    * (rim_strength * 0.28 * fresnel * (0.4 + 0.6 * rig.env_strength));
                let shdr = lo[c] + albedo_lin[c] * hemi * (0.45 + ambient * 1.1) + rim_glow;
                pbr_hdr[c] += w_hit * shdr;
            }
            pbr_w += w_hit;
        }

        rem_trans *= 1.0 - alpha_hit;
        if rem_trans < 0.004 {
            need_atom_trace = false;
            break;
        }
        ro = add3(hit.pos, scale3(rd, 0.003));
    }

    // 2. Atom, bond, vibration arrow, and unit cell shading (volumetric surface triangles excluded
    //    from atom shadow & secondary rays so enclosed atoms never get dark bands or trapped lobe dye).
    if need_atom_trace && rem_trans >= 0.004 {
        if !use_pbr {
            // Default Headlight + Plastic fast path: exact 1:1 visual parity with Live mode
            // (`sphere.wgsl` & `cylinder.wgsl`) in post-tonemap sRGB space.
            let maybe_hit = if let Some(h) = primary_atom_hit.take() {
                Some(h)
            } else {
                scene.intersect_atoms_only(ro, rd, 0.0015, 1e5)
            };
            if let Some(hit) = maybe_hit {
                let n_v = normalize3(to_view(hit.normal));
                let factor = if hit.prim_kind == 0 {
                    let hx = n_v[0] + 0.35;
                    let hy = -n_v[1] + 0.35;
                    let light = hx * hx + hy * hy;
                    let gloss = (1.0 - light * 6.0).max(0.0);
                    (1.25 - 0.4 * light).max(0.55) + 0.5 * gloss * gloss
                } else if hit.prim_kind == 2 {
                    0.9
                } else {
                    let cy = &scene.cylinders[hit.prim_idx as usize];
                    let ba = [cy.b[0] - cy.a[0], cy.b[1] - cy.a[1], cy.b[2] - cy.a[2]];
                    let ax = dot(cam.right, ba);
                    let ay = dot(cam.up, ba);
                    let len_xy = ax.hypot(ay);
                    let across = if len_xy > 1e-5 {
                        ((-ay / len_xy) * n_v[0] + (ax / len_xy) * n_v[1]).abs().clamp(0.0, 1.0)
                    } else {
                        n_v[0].hypot(n_v[1]).clamp(0.0, 1.0)
                    };
                    1.15 - 0.55 * across * across
                };
                for (dst, &alb) in surf_srgb.iter_mut().zip(&hit.albedo) {
                    *dst += rem_trans * (alb * factor).clamp(0.0, 1.0);
                }
            } else {
                bg_w += rem_trans;
            }
        } else {
            let mut throughput = [1.0f32; 3];
            let mut radiance = [0.0f32; 3];
            let mut hit_atom_primary = false;
            let mut prev_rough = 0.25f32;
            let mut bounce = 0u32;

            while bounce <= max_bounces {
                let maybe_hit = if bounce == 0 && primary_atom_hit.is_some() {
                    primary_atom_hit.take()
                } else {
                    scene.intersect_atoms_only(ro, rd, 0.0015, 1e5)
                };
                let Some(hit) = maybe_hit else {
                    if bounce == 0 && !hit_atom_primary {
                        bg_w += rem_trans;
                    } else {
                        let env_d = if cam_fixed { normalize3(to_view(rd)) } else { rd };
                        let env = eval_studio_env(env_d, prev_rough, rig);
                        radiance[0] += throughput[0] * env[0];
                        radiance[1] += throughput[1] * env[1];
                        radiance[2] += throughput[2] * env[2];
                    }
                    break;
                };

                if bounce == 0 {
                    hit_atom_primary = true;
                }

                let mat = mats[(hit.mat_id as usize).min(mats.len() - 1)];
                let mut albedo = [
                    srgb_to_linear(hit.albedo[0]),
                    srgb_to_linear(hit.albedo[1]),
                    srgb_to_linear(hit.albedo[2]),
                ];
                if mat.use_tint != 0 {
                    albedo = [
                        srgb_to_linear(mat.tint_rgb[0]),
                        srgb_to_linear(mat.tint_rgb[1]),
                        srgb_to_linear(mat.tint_rgb[2]),
                    ];
                }
                let mut rough = mat.roughness.clamp(0.04, 1.0);
                apply_procedural_pattern(hit.pos, mat.pattern, mat.pattern_scale, &mut albedo, &mut rough);
                prev_rough = rough;

                let v_dir = [-rd[0], -rd[1], -rd[2]];
                let front_face = dot(rd, hit.normal) < 0.0;
                let n = if front_face {
                    hit.normal
                } else {
                    [-hit.normal[0], -hit.normal[1], -hit.normal[2]]
                };
                let ndotv = dot(n, v_dir).clamp(0.001, 1.0);

                if mat.unlit != 0 {
                    radiance[0] += throughput[0] * albedo[0];
                    radiance[1] += throughput[1] * albedo[1];
                    radiance[2] += throughput[2] * albedo[2];
                    break;
                }

                let shadow_origin = add3(hit.pos, scale3(n, 0.004));

                // Glass dielectric refraction / reflection
                if mat.transmission > 0.2 {
                    // Front-surface direct specular glints so glass spheres keep crisp highlights
                    if front_face {
                        let a_g = (rough * rough).max(0.002);
                        let a2_g = a_g * a_g;
                        for l in &rig.lights {
                            if l.intensity <= 0.001 {
                                continue;
                            }
                            let l_base = normalize3(l.dir);
                            let ndotl = dot(n, l_base).max(0.0);
                            if ndotl <= 0.0001 {
                                continue;
                            }
                            let h_vec = normalize3_fallback(add3(l_base, v_dir), n);
                            let ndoth = dot(n, h_vec).clamp(0.0, 1.0);
                            let denom = ndoth * ndoth * (a2_g - 1.0) + 1.0;
                            let d_ggx = a2_g / (PI * denom * denom).max(1e-5);
                            let glint = (d_ggx * 0.06).min(4.0) * ndotl;
                            for c in 0..3 {
                                radiance[c] += throughput[c] * glint * l.color[c] * l.intensity;
                            }
                        }
                    }
                    let ior = mat.ior.max(1.05);
                    let eta = if front_face { 1.0 / ior } else { ior };
                    let f0 = ((1.0 - ior) / (1.0 + ior)).powi(2);
                    let fres = f0 + (1.0 - f0) * (1.0 - ndotv).clamp(0.0, 1.0).powi(5);
                    let sin2_t = eta * eta * (1.0 - ndotv * ndotv);
                    if sin2_t > 1.0 || rng_f32(rng) < fres {
                        let refl = reflect(rd, n);
                        let fuzz = rough * rough * 0.35;
                        rd = normalize3(add3(refl, scale3(sample_unit_sphere(rng), fuzz)));
                        ro = add3(hit.pos, scale3(n, 0.003));
                    } else {
                        let cos_t = (1.0 - sin2_t).max(0.0).sqrt();
                        let refr = [
                            eta * rd[0] + (eta * ndotv - cos_t) * n[0],
                            eta * rd[1] + (eta * ndotv - cos_t) * n[1],
                            eta * rd[2] + (eta * ndotv - cos_t) * n[2],
                        ];
                        let fuzz = rough * rough * 0.25;
                        rd = normalize3(add3(refr, scale3(sample_unit_sphere(rng), fuzz)));
                        ro = add3(hit.pos, scale3(n, -0.003));
                        throughput = [
                            throughput[0] * (0.35 + 0.65 * albedo[0]),
                            throughput[1] * (0.35 + 0.65 * albedo[1]),
                            throughput[2] * (0.35 + 0.65 * albedo[2]),
                        ];
                    }
                    bounce += 1;
                    continue;
                }

                let metallic = mat.metallic;
                let f0 = [
                    0.04 + (albedo[0] - 0.04) * metallic,
                    0.04 + (albedo[1] - 0.04) * metallic,
                    0.04 + (albedo[2] - 0.04) * metallic,
                ];

                // Direct 4-light BRDF evaluated at unjittered `l_base` (stipple-free highlights)
                // multiplied by soft disk-jittered atom/bond shadow transmittance `vis`.
                let a = rough * rough;
                let a2 = (a * a).max(1e-5);
                let k_g = (rough + 1.0) * (rough + 1.0) * 0.125;
                for l in &rig.lights {
                    if l.intensity <= 0.001 {
                        continue;
                    }
                    let l_base = normalize3(l.dir);
                    let raw_ndotl = dot(n, l_base);
                    let mut ndotl = ((raw_ndotl + mat.wrap_diffuse) / (1.0 + mat.wrap_diffuse)).max(0.0);
                    if mat.cel_bands > 0 {
                        let b = mat.cel_bands as f32;
                        ndotl = (((ndotl * b).floor() + 0.5) / b).clamp(0.15, 1.0);
                    }
                    if ndotl <= 0.0001 {
                        continue;
                    }
                    let vis = if cast_shadows {
                        let (lx, ly) = sample_disk(rng);
                        let (lt, lb) = build_onb(l_base);
                        let l_jit = normalize3([
                            l_base[0] + (lt[0] * lx + lb[0] * ly) * sun_ang,
                            l_base[1] + (lt[1] * lx + lb[1] * ly) * sun_ang,
                            l_base[2] + (lt[2] * lx + lb[2] * ly) * sun_ang,
                        ]);
                        scene.shadow_transmittance(shadow_origin, l_jit, 0.002, 1e4)
                    } else {
                        1.0
                    };
                    if vis <= 0.001 {
                        continue;
                    }
                    let h_vec = normalize3_fallback(add3(l_base, v_dir), n);
                    let ndoth = dot(n, h_vec).clamp(0.0, 1.0);
                    let vdoth = dot(v_dir, h_vec).clamp(0.0, 1.0);
                    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
                    let d_ggx = a2 / (PI * denom * denom).max(1e-5);
                    let g = (ndotv / (ndotv * (1.0 - k_g) + k_g)) * (ndotl / (ndotl * (1.0 - k_g) + k_g));
                    let pow5 = (1.0 - vdoth).clamp(0.0, 1.0).powi(5);
                    let mut cc = 0.0;
                    if mat.clearcoat > 0.01 {
                        let cd = ndoth * ndoth * (0.0036 - 1.0) + 1.0;
                        cc = (0.0036 / (PI * cd * cd).max(1e-5)) * 0.18 * mat.clearcoat;
                    }
                    for c in 0..3 {
                        let f = f0[c] + (1.0 - f0[c]) * pow5;
                        let spec = (d_ggx * g * f) / (4.0 * ndotv * ndotl).max(0.001);
                        let diff = (1.0 - f) * (1.0 - metallic) * albedo[c] / PI;
                        radiance[c] +=
                            throughput[c] * (diff + spec + cc) * l.color[c] * l.intensity * ndotl * vis;
                    }
                }

                // Hemisphere ambient + smooth local contact AO + studio environment IBL
                let n_env = if cam_fixed { normalize3(to_view(n)) } else { n };
                let hemi_t = (n_env[1] * 0.5 + 0.5).clamp(0.0, 1.0);
                let hemi = [
                    (rig.ambient_ground[0] * (1.0 - hemi_t) + rig.ambient_sky[0] * hemi_t) * rig.ambient_strength,
                    (rig.ambient_ground[1] * (1.0 - hemi_t) + rig.ambient_sky[1] * hemi_t) * rig.ambient_strength,
                    (rig.ambient_ground[2] * (1.0 - hemi_t) + rig.ambient_sky[2] * hemi_t) * rig.ambient_strength,
                ];

                let schlick_v = (1.0 - ndotv).clamp(0.0, 1.0).powi(5);
                // Rough microfacets cap dielectric grazing Fresnel (~0.19 on Plastic) so sphere rims
                // keep rich element color without dark concentric rings or funhouse bond mirrors.
                let f_max_d = (0.04 + (1.0 - rough) * 0.16 + mat.clearcoat * 0.10).clamp(0.04, 0.28);
                let f_env_d = 0.04 + (f_max_d - 0.04) * schlick_v;
                let rough_m = 1.0 - rough * 0.35;
                let f_env = [
                    f_env_d + ((f0[0] + (rough_m.max(f0[0]) - f0[0]) * schlick_v) - f_env_d) * metallic,
                    f_env_d + ((f0[1] + (rough_m.max(f0[1]) - f0[1]) * schlick_v) - f_env_d) * metallic,
                    f_env_d + ((f0[2] + (rough_m.max(f0[2]) - f0[2]) * schlick_v) - f_env_d) * metallic,
                ];

                if metallic < 0.99 {
                    let mut ao_tint = [1.0f32; 3];
                    if bounce == 0 && (cfg.look.ambient_occlusion || cast_shadows) {
                        let d_ao = sample_cosine_hemisphere(n, rng);
                        if let Some(h_ao) = scene.intersect_atoms_only(shadow_origin, d_ao, 0.002, 3.2) {
                            let occ = (1.0 - h_ao.t / 3.2).clamp(0.0, 1.0);
                            let ao_f = 1.0 - 0.32 * occ;
                            for (dst, &hc) in ao_tint.iter_mut().zip(&h_ao.albedo) {
                                let bleed = srgb_to_linear(hc) * 0.75 + 0.25;
                                *dst = ao_f * (1.0 + (bleed - 1.0) * (0.30 * occ));
                            }
                        }
                    }
                    for c in 0..3 {
                        let kd_env = (1.0 - f_env[c]) * (1.0 - metallic);
                        radiance[c] += throughput[c] * kd_env * albedo[c] * hemi[c] * ao_tint[c];
                    }
                }

                // Grazing velvet sheen & pearl iridescence (matching sphere.wgsl)
                let grazing = (1.0 - ndotv).clamp(0.0, 1.0).powi(3);
                if mat.sheen > 0.01 {
                    for c in 0..3 {
                        radiance[c] +=
                            throughput[c] * (albedo[c] * 0.55 + 0.45) * mat.sheen * grazing * 0.65;
                    }
                }
                if mat.iridescence > 0.01 {
                    let ph = (1.0 - ndotv) * TAU;
                    let iri = [
                        0.5 + 0.5 * ph.cos(),
                        0.5 + 0.5 * (ph + 2.094).cos(),
                        0.5 + 0.5 * (ph + 4.188).cos(),
                    ];
                    for c in 0..3 {
                        radiance[c] += throughput[c] * iri[c] * mat.iridescence * grazing * 0.55;
                    }
                }

                // Specular reflections: true multi-bounce inter-atom reflections for metals;
                // smooth roughness-convolved studio IBL for dielectrics (zero coin-flip grain).
                let refl_w = reflect(rd, n);
                if metallic > 0.05 && bounce < max_bounces {
                    let fuzz = rough * rough * 0.45;
                    let next_d = normalize3(add3(refl_w, scale3(sample_unit_sphere(rng), fuzz)));
                    if dot(next_d, n) > 0.0 {
                        throughput = [
                            throughput[0] * f_env[0],
                            throughput[1] * f_env[1],
                            throughput[2] * f_env[2],
                        ];
                        ro = shadow_origin;
                        rd = next_d;
                        bounce += 1;
                        continue;
                    }
                }
                let refl_env = if cam_fixed { normalize3(to_view(refl_w)) } else { refl_w };
                let env_spec = eval_studio_env(refl_env, rough, rig);
                for c in 0..3 {
                    radiance[c] += throughput[c] * f_env[c] * env_spec[c];
                }
                break;
            }

            if hit_atom_primary {
                pbr_hdr[0] += rem_trans * radiance[0];
                pbr_hdr[1] += rem_trans * radiance[1];
                pbr_hdr[2] += rem_trans * radiance[2];
                pbr_w += rem_trans;
            }
        }
    }

    PathSample {
        pbr_hdr,
        pbr_w,
        surf_srgb,
        bg_w,
    }
}

/// Shared pixel resolver for both CPU and GPU path tracers:
/// - ACES-tonemaps only linear HDR foreground (`avg_pbr_hdr` un-premultiplied by `avg_pbr_w`),
/// - Composites Headlight sRGB surfaces (`avg_surf_srgb`) in post-tonemap sRGB space,
/// - Preserves exact configured sRGB background colors (`#FFFFFF` stays exact `#FFFFFF`),
/// - Supports semi-transparent foreground coverage (`1.0 - avg_bg_w`) on transparent PNG exports.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_pathtrace_pixel(
    avg_pbr_hdr: [f32; 3],
    avg_pbr_w: f32,
    avg_surf_srgb: [f32; 3],
    avg_bg_w: f32,
    exposure: f32,
    bg: BackgroundStyle,
    uv: [f32; 2],
    transparent_bg: bool,
) -> [f32; 4] {
    let pbr_srgb = if avg_pbr_w > 1e-5 {
        let inv_w = 1.0 / avg_pbr_w;
        let unpremul = [
            (avg_pbr_hdr[0] * inv_w).max(0.0),
            (avg_pbr_hdr[1] * inv_w).max(0.0),
            (avg_pbr_hdr[2] * inv_w).max(0.0),
        ];
        let tm = aces_tonemap([
            unpremul[0] * exposure,
            unpremul[1] * exposure,
            unpremul[2] * exposure,
        ]);
        [linear_to_srgb(tm[0]), linear_to_srgb(tm[1]), linear_to_srgb(tm[2])]
    } else {
        [0.0; 3]
    };

    let fg_srgb = [
        (avg_surf_srgb[0] + pbr_srgb[0] * avg_pbr_w).clamp(0.0, 1.0),
        (avg_surf_srgb[1] + pbr_srgb[1] * avg_pbr_w).clamp(0.0, 1.0),
        (avg_surf_srgb[2] + pbr_srgb[2] * avg_pbr_w).clamp(0.0, 1.0),
    ];

    if transparent_bg {
        let fg_cov = (1.0 - avg_bg_w).clamp(0.0, 1.0);
        if fg_cov > 1e-4 {
            [
                (fg_srgb[0] / fg_cov).clamp(0.0, 1.0),
                (fg_srgb[1] / fg_cov).clamp(0.0, 1.0),
                (fg_srgb[2] / fg_cov).clamp(0.0, 1.0),
                fg_cov,
            ]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        }
    } else {
        let bg_srgb = eval_background_srgb(bg, uv);
        [
            (fg_srgb[0] + avg_bg_w * bg_srgb[0]).clamp(0.0, 1.0),
            (fg_srgb[1] + avg_bg_w * bg_srgb[1]).clamp(0.0, 1.0),
            (fg_srgb[2] + avg_bg_w * bg_srgb[2]).clamp(0.0, 1.0),
            1.0,
        ]
    }
}

pub(crate) fn eval_background_srgb(bg: BackgroundStyle, uv: [f32; 2]) -> [f32; 3] {
    let unpack_srgb = |c: u32| -> [f32; 3] {
        [
            ((c >> 16) & 255) as f32 / 255.0,
            ((c >> 8) & 255) as f32 / 255.0,
            (c & 255) as f32 / 255.0,
        ]
    };
    match bg {
        BackgroundStyle::Solid(c) => unpack_srgb(c),
        BackgroundStyle::VerticalGradient { top, bottom } => {
            let a = unpack_srgb(top);
            let b = unpack_srgb(bottom);
            let t = uv[1].clamp(0.0, 1.0);
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
        }
        BackgroundStyle::RadialVignette { center, edge } => {
            let a = unpack_srgb(center);
            let b = unpack_srgb(edge);
            let dx = (uv[0] - 0.5) * 1.5;
            let dy = (uv[1] - 0.5) * 1.5;
            let t = (dx * dx + dy * dy).clamp(0.0, 1.0);
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
        }
        BackgroundStyle::Transparent => [0.0; 3],
    }
}

/// Roughness-convolved studio environment IBL matching `sphere.wgsl` (`eval_studio_env`).
fn eval_studio_env(dir: [f32; 3], rough: f32, rig: &LightRig) -> [f32; 3] {
    let t = (dir[1] * 0.5 + 0.5).clamp(0.0, 1.0);
    let r2 = rough * rough;
    let box_sharp = 28.0 + (2.5 - 28.0) * r2;
    let sb1 = dot(dir, normalize3([-0.45, 0.72, 0.52])).max(0.0).powf(box_sharp);
    let sb2 = dot(dir, normalize3([0.68, 0.35, 0.64])).max(0.0).powf(box_sharp * 0.7);
    let horizon = (-dir[1].abs() * (9.0 + (2.0 - 9.0) * rough)).exp();
    let soft = sb1 * 1.45 + sb2 * 0.75;
    [
        ((rig.ambient_ground[0] * 0.55) * (1.0 - t) + (rig.ambient_sky[0] * 0.95) * t + soft + rig.ambient_sky[0] * horizon * 0.28)
            * rig.env_strength,
        ((rig.ambient_ground[1] * 0.55) * (1.0 - t) + (rig.ambient_sky[1] * 0.95) * t + soft * 0.98 + rig.ambient_sky[1] * horizon * 0.28)
            * rig.env_strength,
        ((rig.ambient_ground[2] * 0.55) * (1.0 - t) + (rig.ambient_sky[2] * 0.95) * t + soft * 0.95 + rig.ambient_sky[2] * horizon * 0.28)
            * rig.env_strength,
    ]
}

fn apply_procedural_pattern(p: [f32; 3], kind: u32, scale: f32, albedo: &mut [f32; 3], rough: &mut f32) {
    match kind {
        1 => {
            // Brushed metal streaks in object space (matches sphere.wgsl)
            let streak = noise3([p[0] * scale * 0.4, p[1] * scale * 5.0, p[2] * scale * 0.4]);
            *rough = (*rough + (streak - 0.5) * 0.16).clamp(0.06, 0.95);
            let m = 0.90 + 0.18 * streak;
            albedo[0] *= m;
            albedo[1] *= m;
            albedo[2] *= m;
        }
        2 => {
            // 3D Wood rings + grain (matches sphere.wgsl)
            let q = [p[0] * scale, p[1] * scale, p[2] * scale];
            let grain = fbm3([q[0], q[1] * 0.25, q[2]]);
            let ring_dist = q[0].hypot(q[2]) * 3.8 + grain * 2.4;
            let ring = 0.5 + 0.5 * (ring_dist * TAU).sin();
            let k = ring.max(0.0).powf(0.7);
            let dark = [albedo[0] * 0.42, albedo[1] * 0.28, albedo[2] * 0.18];
            let light = [
                albedo[0] * 0.45 + 0.76 * 0.55,
                albedo[1] * 0.45 + 0.52 * 0.55,
                albedo[2] * 0.45 + 0.28 * 0.55,
            ];
            for c in 0..3 {
                albedo[c] = dark[c] * (1.0 - k) + light[c] * k;
            }
            *rough = (*rough + (1.0 - ring) * 0.15).clamp(0.15, 0.95);
        }
        3 => {
            // 3D Marble veins (matches sphere.wgsl)
            let q = [p[0] * scale, p[1] * scale, p[2] * scale];
            let turb = fbm3([q[0] * 2.2, q[1] * 2.2, q[2] * 2.2]);
            let vein = ((q[0] + q[1] * 0.7 + turb * 2.8) * PI).sin().abs();
            let mask = (1.0 - vein).clamp(0.0, 1.0).powi(5);
            let base = [
                albedo[0] * 0.55 + 0.92 * 0.45,
                albedo[1] * 0.55 + 0.91 * 0.45,
                albedo[2] * 0.55 + 0.89 * 0.45,
            ];
            for c in 0..3 {
                albedo[c] = base[c] * (1.0 - mask) + (albedo[c] * 0.22) * mask;
            }
        }
        _ => {}
    }
}

fn hash3(p: [f32; 3]) -> f32 {
    let h = p[0] * 127.1 + p[1] * 311.7 + p[2] * 74.7;
    (h.sin() * 43758.5453).fract().abs()
}

fn noise3(p: [f32; 3]) -> f32 {
    let i = [p[0].floor(), p[1].floor(), p[2].floor()];
    let f = [p[0] - i[0], p[1] - i[1], p[2] - i[2]];
    let u = [f[0] * f[0] * (3.0 - 2.0 * f[0]), f[1] * f[1] * (3.0 - 2.0 * f[1]), f[2] * f[2] * (3.0 - 2.0 * f[2])];
    let n = |dx: f32, dy: f32, dz: f32| hash3([i[0] + dx, i[1] + dy, i[2] + dz]);
    let nx00 = n(0.0, 0.0, 0.0) * (1.0 - u[0]) + n(1.0, 0.0, 0.0) * u[0];
    let nx10 = n(0.0, 1.0, 0.0) * (1.0 - u[0]) + n(1.0, 1.0, 0.0) * u[0];
    let nx01 = n(0.0, 0.0, 1.0) * (1.0 - u[0]) + n(1.0, 0.0, 1.0) * u[0];
    let nx11 = n(0.0, 1.0, 1.0) * (1.0 - u[0]) + n(1.0, 1.0, 1.0) * u[0];
    let nxy0 = nx00 * (1.0 - u[1]) + nx10 * u[1];
    let nxy1 = nx01 * (1.0 - u[1]) + nx11 * u[1];
    nxy0 * (1.0 - u[2]) + nxy1 * u[2]
}

fn fbm3(mut q: [f32; 3]) -> f32 {
    let mut v = 0.0;
    let mut amp = 0.5;
    for _ in 0..3 {
        v += amp * noise3(q);
        q = [q[0] * 2.03 + 13.1, q[1] * 2.03 + 7.7, q[2] * 2.03 + 5.3];
        amp *= 0.5;
    }
    v
}

#[inline]
fn pcg_seed(x: u32, y: u32, salt: u32) -> u32 {
    let mut h = x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ salt;
    h = (h ^ (h >> 16)).wrapping_mul(0x45d9f3b);
    h ^ (h >> 16)
}

#[inline]
fn rng_f32(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(747796405).wrapping_add(2891336453);
    let word = ((*state >> ((*state >> 28).wrapping_add(4))) ^ *state).wrapping_mul(277803737);
    let res = (word >> 22) ^ word;
    (res as f32) * (1.0 / 4294967296.0)
}

fn sample_disk(rng: &mut u32) -> (f32, f32) {
    let r = rng_f32(rng).sqrt();
    let phi = rng_f32(rng) * 2.0 * PI;
    (r * phi.cos(), r * phi.sin())
}

fn sample_unit_sphere(rng: &mut u32) -> [f32; 3] {
    let z = 1.0 - 2.0 * rng_f32(rng);
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = rng_f32(rng) * 2.0 * PI;
    [r * phi.cos(), r * phi.sin(), z]
}

fn sample_cosine_hemisphere(n: [f32; 3], rng: &mut u32) -> [f32; 3] {
    let (dx, dy) = sample_disk(rng);
    let dz = (1.0 - dx * dx - dy * dy).max(0.0).sqrt();
    let (t, b) = build_onb(n);
    normalize3([
        t[0] * dx + b[0] * dy + n[0] * dz,
        t[1] * dx + b[1] * dy + n[1] * dz,
        t[2] * dx + b[2] * dy + n[2] * dz,
    ])
}

fn build_onb(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let up = if n[1].abs() < 0.92 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let t = normalize3(cross(up, n));
    let b = cross(n, t);
    (t, b)
}

fn reflect(i: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let d2 = 2.0 * dot(i, n);
    [i[0] - d2 * n[0], i[1] - d2 * n[1], i[2] - d2 * n[2]]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = len(v);
    if l > 1e-6 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, 1.0] }
}

fn normalize3_fallback(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l = len(v);
    if l > 1e-6 { [v[0] / l, v[1] / l, v[2] / l] } else { fallback }
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn aces_tonemap(x: [f32; 3]) -> [f32; 3] {
    [
        ((x[0] * (2.51 * x[0] + 0.03)) / (x[0] * (2.43 * x[0] + 0.59) + 0.14)).clamp(0.0, 1.0),
        ((x[1] * (2.51 * x[1] + 0.03)) / (x[1] * (2.43 * x[1] + 0.59) + 0.14)).clamp(0.0, 1.0),
        ((x[2] * (2.51 * x[2] + 0.03)) / (x[2] * (2.43 * x[2] + 0.59) + 0.14)).clamp(0.0, 1.0),
    ]
}
