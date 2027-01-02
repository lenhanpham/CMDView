//! Pure-CPU lighting, material, background, perspective projection, post-effect, and FXAA 3.11 passes.
//!
//! Shares `RenderSettings`, `MaterialPreset`, `LightPreset`, `BackgroundStyle`, and `Camera` with the
//! hardware backend while keeping `src/render/` independent of `app` and `ui`.

use std::sync::OnceLock;

use super::camera::{Camera, Projection};
use super::color::lerp;
use super::material::{
    normalize3, BackgroundStyle, MaterialParams, MaterialPreset, QualityPreset,
};
use super::mesh_raster::MeshMaterial;
use super::scene::SceneFrame;
use super::{band_row_ranges, Canvas};

struct SrgbTables {
    to_lin: [f32; 256],
    to_srgb: [u8; 4097],
}

fn srgb_tables() -> &'static SrgbTables {
    static TABLES: OnceLock<SrgbTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut to_lin = [0.0f32; 256];
        for (i, slot) in to_lin.iter_mut().enumerate() {
            let c = i as f32 * (1.0 / 255.0);
            *slot = if c <= 0.04045 {
                c * (1.0 / 12.92)
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
        }
        let mut to_srgb = [0u8; 4097];
        for (i, slot) in to_srgb.iter_mut().enumerate() {
            let cl = i as f32 * (1.0 / 4096.0);
            let s = if cl <= 0.003_130_8 {
                cl * 12.92
            } else {
                1.055 * cl.powf(1.0 / 2.4) - 0.055
            };
            *slot = (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        SrgbTables { to_lin, to_srgb }
    })
}

#[inline]
fn srgb_u32_to_linear(c: u32, tabs: &SrgbTables) -> [f32; 3] {
    [
        tabs.to_lin[((c >> 16) & 255) as usize],
        tabs.to_lin[((c >> 8) & 255) as usize],
        tabs.to_lin[(c & 255) as usize],
    ]
}

#[inline]
fn linear_chan_to_u8(x: f32, tabs: &SrgbTables) -> u32 {
    if x <= 0.003_130_8 {
        (x.max(0.0) * (12.92 * 255.0) + 0.5) as u32
    } else {
        let idx = ((x.min(1.0) * 4096.0) + 0.5) as usize;
        tabs.to_srgb[idx.min(4096)] as u32
    }
}

#[inline]
fn linear_to_srgb_u32(rgb: [f32; 3], tabs: &SrgbTables) -> u32 {
    let r = linear_chan_to_u8(rgb[0], tabs);
    let g = linear_chan_to_u8(rgb[1], tabs);
    let b = linear_chan_to_u8(rgb[2], tabs);
    (r << 16) | (g << 8) | b
}

#[inline]
fn aces_tonemap_chan(x: f32) -> f32 {
    let v = x.max(0.0);
    ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0)
}

#[inline]
fn aces_tonemap(c: [f32; 3]) -> [f32; 3] {
    [
        aces_tonemap_chan(c[0]),
        aces_tonemap_chan(c[1]),
        aces_tonemap_chan(c[2]),
    ]
}

#[inline]
fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    x2 * x2 * x
}

#[inline]
fn fract_pos(x: f32) -> f32 {
    x - x.floor()
}

#[inline]
fn mix_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn hash3(px: f32, py: f32, pz: f32) -> f32 {
    let h = px * 127.1 + py * 311.7 + pz * 74.7;
    fract_pos(h.sin() * 43_758.547)
}

fn noise3(p: [f32; 3]) -> f32 {
    let ix = p[0].floor();
    let iy = p[1].floor();
    let iz = p[2].floor();
    let fx = p[0] - ix;
    let fy = p[1] - iy;
    let fz = p[2] - iz;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let nx00 = mix_f32(hash3(ix, iy, iz), hash3(ix + 1.0, iy, iz), ux);
    let nx10 = mix_f32(hash3(ix, iy + 1.0, iz), hash3(ix + 1.0, iy + 1.0, iz), ux);
    let nx01 = mix_f32(hash3(ix, iy, iz + 1.0), hash3(ix + 1.0, iy, iz + 1.0), ux);
    let nx11 = mix_f32(
        hash3(ix, iy + 1.0, iz + 1.0),
        hash3(ix + 1.0, iy + 1.0, iz + 1.0),
        ux,
    );
    let nxy0 = mix_f32(nx00, nx10, uy);
    let nxy1 = mix_f32(nx01, nx11, uy);
    mix_f32(nxy0, nxy1, uz)
}

fn fbm3(mut q: [f32; 3]) -> f32 {
    let mut v = 0.0f32;
    let mut amp = 0.5f32;
    for _ in 0..3 {
        v += amp * noise3(q);
        q = [
            q[0] * 2.03 + 13.1,
            q[1] * 2.03 + 7.7,
            q[2] * 2.03 + 5.3,
        ];
        amp *= 0.5;
    }
    v
}

/// Perspective foreshortening helper matching the GPU vertex projection formula.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PerspectiveProj {
    pub(crate) cam_dist: f32,
}

impl PerspectiveProj {
    #[inline]
    pub(crate) fn from_camera(cam: &Camera) -> Option<Self> {
        match cam.projection {
            Projection::Orthographic => None,
            Projection::Perspective { fov_y_deg } => {
                let half_fov = (fov_y_deg.clamp(5.0, 120.0) * 0.5).to_radians();
                let half_h = cam.size / cam.zoom.max(1e-4);
                let cam_dist = half_h / half_fov.tan().max(1e-4);
                Some(Self { cam_dist })
            }
        }
    }

    #[inline]
    pub(crate) fn k_at(&self, k_ortho: f32, vz: f32) -> f32 {
        let dist_z = (self.cam_dist - vz).max(0.5);
        k_ortho * (self.cam_dist / dist_z)
    }
}

/// Evaluate exact perceptual sRGB background color at pixel `(x, y)` (untouched by tonemapping).
#[inline]
pub(crate) fn eval_background_rgb(bg: BackgroundStyle, x: i32, y: i32, w: i32, h: i32) -> u32 {
    match bg {
        BackgroundStyle::Solid(c) => c & 0xffffff,
        BackgroundStyle::Transparent => 0x000000,
        BackgroundStyle::VerticalGradient { top, bottom } => {
            let t = ((y as f32 + 0.5) / (h.max(1) as f32)).clamp(0.0, 1.0);
            lerp(top & 0xffffff, bottom & 0xffffff, t)
        }
        BackgroundStyle::RadialVignette { center, edge } => {
            let uv_x = (x as f32 + 0.5) / (w.max(1) as f32);
            let uv_y = (y as f32 + 0.5) / (h.max(1) as f32);
            let dx = (uv_x - 0.5) * 1.5;
            let dy = (uv_y - 0.5) * 1.5;
            let t = (dx * dx + dy * dy).clamp(0.0, 1.0);
            lerp(center & 0xffffff, edge & 0xffffff, t)
        }
    }
}

/// Fill `px` (`w x h`) with the configured `BackgroundStyle` using band parallelism when beneficial.
pub(crate) fn fill_background(
    px: &mut [u32],
    w: i32,
    h: i32,
    bg: BackgroundStyle,
    n_bands: usize,
) {
    if w <= 0 || h <= 0 || px.is_empty() {
        return;
    }
    let w_us = w as usize;
    match bg {
        BackgroundStyle::Solid(c) => px.fill(c & 0xffffff),
        BackgroundStyle::Transparent => px.fill(0x000000),
        BackgroundStyle::VerticalGradient { top, bottom } => {
            let inv_h = 1.0 / (h as f32);
            let c0 = top & 0xffffff;
            let c1 = bottom & 0xffffff;
            for y in 0..(h as usize) {
                let t = ((y as f32 + 0.5) * inv_h).clamp(0.0, 1.0);
                let row_col = lerp(c0, c1, t);
                px[y * w_us..(y + 1) * w_us].fill(row_col);
            }
        }
        BackgroundStyle::RadialVignette { center, edge } => {
            let c0 = center & 0xffffff;
            let c1 = edge & 0xffffff;
            let inv_w = 1.0 / (w as f32);
            let inv_h = 1.0 / (h as f32);
            let mut dx2 = Vec::with_capacity(w_us);
            for x in 0..w_us {
                let d = ((x as f32 + 0.5) * inv_w - 0.5) * 1.5;
                dx2.push(d * d);
            }
            let ranges = band_row_ranges(h, n_bands);
            if ranges.len() <= 1 {
                for y in 0..(h as usize) {
                    let dy = ((y as f32 + 0.5) * inv_h - 0.5) * 1.5;
                    let dy2 = dy * dy;
                    let row = &mut px[y * w_us..(y + 1) * w_us];
                    for (x, out) in row.iter_mut().enumerate() {
                        *out = lerp(c0, c1, (dx2[x] + dy2).clamp(0.0, 1.0));
                    }
                }
            } else {
                let dx2_ref = &dx2[..];
                let mut rem = px;
                let mut slices = Vec::with_capacity(ranges.len());
                for (y0, y1) in ranges {
                    let rows = (y1 - y0) as usize;
                    let (band_px, rest) = rem.split_at_mut(rows * w_us);
                    rem = rest;
                    slices.push((y0 as usize, y1 as usize, band_px));
                }
                std::thread::scope(|s| {
                    for (y0, y1, band_px) in slices {
                        s.spawn(move || {
                            for y in y0..y1 {
                                let dy = ((y as f32 + 0.5) * inv_h - 0.5) * 1.5;
                                let dy2 = dy * dy;
                                let row = &mut band_px[(y - y0) * w_us..(y - y0 + 1) * w_us];
                                for (x, out) in row.iter_mut().enumerate() {
                                    *out = lerp(c0, c1, (dx2_ref[x] + dy2).clamp(0.0, 1.0));
                                }
                            }
                        });
                    }
                });
            }
        }
    }
}

/// Precomputed per-frame lighting, material, and camera transform state for CPU PBR shading.
pub(crate) struct CpuLightContext {
    pub(crate) use_pbr: bool,
    pub(crate) surface_use_rig: bool,
    pub(crate) exposure: f32,
    pub(crate) bond_mat_id: u16,
    cam_rot: [[f32; 3]; 3],
    lights_active: [bool; 4],
    lights_dir: [[f32; 3]; 4],
    lights_half: [[f32; 3]; 4],
    lights_vdoth5: [f32; 4],
    lights_rad: [[f32; 3]; 4],
    ambient_sky: [f32; 3],
    ambient_ground: [f32; 3],
    ambient_strength: f32,
    env_strength: f32,
    mats: [MaterialParams; 19],
    tabs: &'static SrgbTables,
}

// Pre-normalized softbox studio highlight directions matching `sphere.wgsl` (`normalize([-0.45, 0.72, 0.52])`, `normalize([0.68, 0.35, 0.64])`).
const SB1_DIR: [f32; 3] = [-0.453_285_6, 0.725_256_9, 0.523_796_7];
const SB2_DIR: [f32; 3] = [0.681_169_5, 0.350_601_9, 0.641_100_7];

impl CpuLightContext {
    pub(crate) fn from_frame(frame: &SceneFrame<'_>) -> Self {
        let look = frame.look;
        let use_pbr = look.uses_pbr();
        let surface_use_rig = use_pbr && look.surface_uses_pbr_lighting();
        let rig = look.build_light_rig();
        let rot = frame.camera.rot;

        let mut lights_active = [false; 4];
        let mut lights_dir = [[0.0f32, 0.0, 1.0]; 4];
        let mut lights_half = [[0.0f32, 0.0, 1.0]; 4];
        let mut lights_vdoth5 = [0.0f32; 4];
        let mut lights_rad = [[0.0f32; 3]; 4];

        for (i, l) in rig.lights.iter().enumerate() {
            if l.intensity <= 0.001 {
                continue;
            }
            lights_active[i] = true;
            let raw_dir = if look.camera_fixed_lights {
                l.dir
            } else {
                [
                    rot[0][0] * l.dir[0] + rot[0][1] * l.dir[1] + rot[0][2] * l.dir[2],
                    rot[1][0] * l.dir[0] + rot[1][1] * l.dir[1] + rot[1][2] * l.dir[2],
                    rot[2][0] * l.dir[0] + rot[2][1] * l.dir[1] + rot[2][2] * l.dir[2],
                ]
            };
            let ld = normalize3(raw_dir);
            let hv = normalize3([ld[0], ld[1], ld[2] + 1.0]);
            let vdoth = hv[2].max(0.0);
            lights_dir[i] = ld;
            lights_half[i] = hv;
            lights_vdoth5[i] = pow5(1.0 - vdoth);
            lights_rad[i] = [
                l.color[0] * l.intensity,
                l.color[1] * l.intensity,
                l.color[2] * l.intensity,
            ];
        }

        let mut mats = [MaterialParams::default(); 19];
        for (i, &preset) in MaterialPreset::ALL.iter().enumerate() {
            mats[i] = preset.params();
        }

        Self {
            use_pbr,
            surface_use_rig,
            exposure: look.exposure.max(0.05),
            bond_mat_id: look.bond_material.index(),
            cam_rot: rot,
            lights_active,
            lights_dir,
            lights_half,
            lights_vdoth5,
            lights_rad,
            ambient_sky: rig.ambient_sky,
            ambient_ground: rig.ambient_ground,
            ambient_strength: rig.ambient_strength,
            env_strength: rig.env_strength,
            mats,
            tabs: srgb_tables(),
        }
    }

    /// Transform a view-space normal into world space (`rot^T * n_view`) so procedural 3D patterns stick rigidly to geometry.
    #[inline]
    pub(crate) fn view_to_world_dir(&self, nv: [f32; 3]) -> [f32; 3] {
        normalize3([
            self.cam_rot[0][0] * nv[0] + self.cam_rot[1][0] * nv[1] + self.cam_rot[2][0] * nv[2],
            self.cam_rot[0][1] * nv[0] + self.cam_rot[1][1] * nv[1] + self.cam_rot[2][1] * nv[2],
            self.cam_rot[0][2] * nv[0] + self.cam_rot[1][2] * nv[1] + self.cam_rot[2][2] * nv[2],
        ])
    }

    #[inline]
    fn eval_studio_env(&self, dir: [f32; 3], rough: f32) -> [f32; 3] {
        let sky = self.ambient_sky;
        let gnd = self.ambient_ground;
        let t = (dir[1] * 0.5 + 0.5).clamp(0.0, 1.0);
        let mut env = [
            mix_f32(gnd[0] * 0.55, sky[0] * 0.95, t),
            mix_f32(gnd[1] * 0.55, sky[1] * 0.95, t),
            mix_f32(gnd[2] * 0.55, sky[2] * 0.95, t),
        ];
        let box_sharp = mix_f32(28.0, 2.5, rough * rough);
        let d1 = (dir[0] * SB1_DIR[0] + dir[1] * SB1_DIR[1] + dir[2] * SB1_DIR[2]).max(0.0);
        let d2 = (dir[0] * SB2_DIR[0] + dir[1] * SB2_DIR[1] + dir[2] * SB2_DIR[2]).max(0.0);
        let sb1 = if d1 > 0.001 { d1.powf(box_sharp) } else { 0.0 };
        let sb2 = if d2 > 0.001 {
            d2.powf(box_sharp * 0.7)
        } else {
            0.0
        };
        let sb_sum = sb1 * 1.45 + sb2 * 0.75;
        let horizon = (-dir[1].abs() * mix_f32(9.0, 2.0, rough)).exp() * 0.28;
        env[0] = (env[0] + 1.00 * sb_sum + sky[0] * horizon) * self.env_strength;
        env[1] = (env[1] + 0.98 * sb_sum + sky[1] * horizon) * self.env_strength;
        env[2] = (env[2] + 0.95 * sb_sum + sky[2] * horizon) * self.env_strength;
        env
    }
}

/// Evaluate full PBR shading (GGX, clearcoat, sheen, iridescence, glass Fresnel, procedural 3D patterns,
/// studio IBL, exposure + ACES filmic tonemapping) returning perceptual sRGB `0xRRGGBB`.
pub(crate) fn shade_pbr_point(
    ctx: &CpuLightContext,
    mat_id: u16,
    base_rgb: u32,
    n_view: [f32; 3],
    p_world: [f32; 3],
) -> u32 {
    let mat = &ctx.mats[(mat_id as usize).min(ctx.mats.len() - 1)];
    let mut albedo = if mat.use_tint != 0 {
        [
            mat.tint_rgb[0].powf(2.2),
            mat.tint_rgb[1].powf(2.2),
            mat.tint_rgb[2].powf(2.2),
        ]
    } else {
        srgb_u32_to_linear(base_rgb, ctx.tabs)
    };
    let rough = mat.roughness.clamp(0.04, 1.0);
    let mut eff_rough = rough;

    match mat.pattern {
        1 => {
            // Brushed metal micro-streaks in object space
            let ps = mat.pattern_scale;
            let streak = noise3([p_world[0] * ps * 0.4, p_world[1] * ps * 5.0, p_world[2] * ps * 0.4]);
            eff_rough = (rough + (streak - 0.5) * 0.16).clamp(0.06, 0.95);
            let gain = 0.90 + 0.18 * streak;
            albedo = [albedo[0] * gain, albedo[1] * gain, albedo[2] * gain];
        }
        2 => {
            // 3D Procedural Wood (rings + fine grain)
            let ps = mat.pattern_scale;
            let q = [p_world[0] * ps, p_world[1] * ps, p_world[2] * ps];
            let grain = fbm3([q[0], q[1] * 0.25, q[2]]);
            let ring_dist = q[0].hypot(q[2]) * 3.8 + grain * 2.4;
            let ring = 0.5 + 0.5 * (ring_dist * std::f32::consts::TAU).sin();
            let dark_wood = [albedo[0] * 0.42, albedo[1] * 0.28, albedo[2] * 0.18];
            let light_wood = mix3(albedo, [0.76, 0.52, 0.28], 0.55);
            albedo = mix3(dark_wood, light_wood, ring.max(0.0).powf(0.7));
            eff_rough = (rough + (1.0 - ring) * 0.15).clamp(0.15, 0.95);
        }
        3 => {
            // 3D Procedural Marble veins
            let ps = mat.pattern_scale;
            let q = [p_world[0] * ps, p_world[1] * ps, p_world[2] * ps];
            let turb = fbm3([q[0] * 2.2, q[1] * 2.2, q[2] * 2.2]);
            let vein = ((q[0] + q[1] * 0.7 + turb * 2.8) * std::f32::consts::PI)
                .sin()
                .abs();
            let vein_mask = pow5((1.0 - vein).clamp(0.0, 1.0));
            let body = mix3(albedo, [0.92, 0.91, 0.89], 0.45);
            let dark = [albedo[0] * 0.22, albedo[1] * 0.22, albedo[2] * 0.22];
            albedo = mix3(body, dark, vein_mask);
        }
        _ => {}
    }

    let mut col = if mat.unlit != 0 {
        albedo
    } else {
        let metallic = mat.metallic;
        let clearcoat = mat.clearcoat;
        let sheen = mat.sheen;
        let transmission = mat.transmission;
        let iridescence = mat.iridescence;
        let wrap_diff = mat.wrap_diffuse;
        let cel_bands = mat.cel_bands as f32;

        let ndotv = n_view[2].max(0.001);
        let f0 = mix3([0.04, 0.04, 0.04], albedo, metallic);
        let a_ggx = eff_rough * eff_rough;
        let a2 = a_ggx * a_ggx;
        let k_g = (eff_rough + 1.0) * (eff_rough + 1.0) * 0.125;
        let g1v = ndotv / (ndotv * (1.0 - k_g) + k_g);
        let inv_pi = std::f32::consts::FRAC_1_PI;

        let mut lo = [0.0f32; 3];
        for li in 0..4 {
            if !ctx.lights_active[li] {
                continue;
            }
            let ld = ctx.lights_dir[li];
            let raw_ndotl = n_view[0] * ld[0] + n_view[1] * ld[1] + n_view[2] * ld[2];
            let mut ndotl = ((raw_ndotl + wrap_diff) / (1.0 + wrap_diff)).max(0.0);
            if cel_bands > 0.5 {
                ndotl = (((ndotl * cel_bands).floor() + 0.5) / cel_bands).clamp(0.15, 1.0);
            }
            if ndotl > 0.0001 {
                let hv = ctx.lights_half[li];
                let ndoth = (n_view[0] * hv[0] + n_view[1] * hv[1] + n_view[2] * hv[2]).max(0.0);
                let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
                let d_ggx = a2 / (std::f32::consts::PI * denom * denom).max(1e-5);
                let g1l = ndotl / (ndotl * (1.0 - k_g) + k_g);
                let vh5 = ctx.lights_vdoth5[li];
                let f_sch = [
                    f0[0] + (1.0 - f0[0]) * vh5,
                    f0[1] + (1.0 - f0[1]) * vh5,
                    f0[2] + (1.0 - f0[2]) * vh5,
                ];
                let spec_scale = (d_ggx * g1v * g1l) / (4.0 * ndotv * ndotl).max(0.001);
                let diff_gate = (1.0 - metallic) * (1.0 - transmission * 0.65) * inv_pi;
                let cc_add = if clearcoat > 0.01 {
                    let cd = ndoth * ndoth * (0.0036 - 1.0) + 1.0;
                    (0.0036 / (std::f32::consts::PI * cd * cd).max(1e-5)) * 0.18 * clearcoat
                } else {
                    0.0
                };
                let l_col = ctx.lights_rad[li];
                for c in 0..3 {
                    let kd = (1.0 - f_sch[c]) * diff_gate;
                    let spec = spec_scale * f_sch[c] + cc_add;
                    lo[c] += (kd * albedo[c] + spec) * l_col[c] * ndotl;
                }
            }
        }

        let hemi_t = (n_view[1] * 0.5 + 0.5).clamp(0.0, 1.0);
        let hemi = mix3(ctx.ambient_ground, ctx.ambient_sky, hemi_t);
        // reflect(-V, N) where V = (0, 0, 1) => (-V) - 2*dot(-V, N)*N = (2*nz*nx, 2*nz*ny, 2*nz*nz - 1)
        let two_nz = 2.0 * n_view[2];
        let refl_dir = [
            two_nz * n_view[0],
            two_nz * n_view[1],
            two_nz * n_view[2] - 1.0,
        ];
        let env_spec = ctx.eval_studio_env(refl_dir, eff_rough);
        let one_minus_nv = (1.0 - ndotv).clamp(0.0, 1.0);
        let nv5 = pow5(one_minus_nv);
        let gloss = 1.0 - eff_rough;
        let env_gate = (1.0 - metallic) * (1.0 - transmission * 0.55);

        let mut c_out = [0.0f32; 3];
        for c in 0..3 {
            let fres = f0[c] + (gloss.max(f0[c]) - f0[c]) * nv5;
            let kd_env = (1.0 - fres) * env_gate;
            c_out[c] =
                lo[c] + kd_env * albedo[c] * hemi[c] * ctx.ambient_strength + fres * env_spec[c];
        }

        let grazing = one_minus_nv * one_minus_nv * one_minus_nv;
        if sheen > 0.01 {
            let s_tint = mix3(albedo, [1.0, 1.0, 1.0], 0.45);
            let s_w = sheen * grazing * 0.65;
            c_out[0] += s_tint[0] * s_w;
            c_out[1] += s_tint[1] * s_w;
            c_out[2] += s_tint[2] * s_w;
        }
        if iridescence > 0.01 {
            let phase = one_minus_nv * std::f32::consts::TAU;
            let i_w = iridescence * grazing * 0.55;
            c_out[0] += (0.5 + 0.5 * phase.cos()) * i_w;
            c_out[1] += (0.5 + 0.5 * (phase + 2.094_395).cos()) * i_w;
            c_out[2] += (0.5 + 0.5 * (phase + 4.188_79).cos()) * i_w;
        }
        if transmission > 0.01 {
            let glass_f = one_minus_nv.powf(2.5);
            for c in 0..3 {
                let inner = albedo[c] * 0.55 + env_spec[c] * 0.35;
                let rim = env_spec[c] * 1.15 + albedo[c] * 0.25;
                c_out[c] = mix_f32(inner, rim, glass_f);
            }
        }
        c_out
    };

    col[0] *= ctx.exposure;
    col[1] *= ctx.exposure;
    col[2] *= ctx.exposure;
    linear_to_srgb_u32(aces_tonemap(col), ctx.tabs)
}

/// Evaluate multi-light PBR shading on a 3D volumetric surface fragment (matching `mesh.wgsl`).
#[inline]
pub(crate) fn shade_surface_pbr_pixel(
    ctx: &CpuLightContext,
    base_rgb: u32,
    mut nx: f32,
    mut ny: f32,
    mut nz: f32,
    mat: &MeshMaterial,
) -> (u32, u8) {
    let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
    if nlen > 1e-6 {
        let inv = 1.0 / nlen;
        nx *= inv;
        ny *= inv;
        nz *= inv;
    } else {
        nx = 0.0;
        ny = 0.0;
        nz = 1.0;
    }
    if nz < 0.0 {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }
    let f = (1.0 - nz).clamp(0.0, 1.0);
    let fresnel = f * f * f;

    let albedo = srgb_u32_to_linear(base_rgb, ctx.tabs);
    let shininess = mat.shininess.max(1.0);
    let cel_bands = mat.cel_bands as f32;

    let mut lo = [0.0f32; 3];
    for li in 0..4 {
        if !ctx.lights_active[li] {
            continue;
        }
        let ld = ctx.lights_dir[li];
        let mut ndotl = (nx * ld[0] + ny * ld[1] + nz * ld[2]).max(0.0);
        if cel_bands > 0.5 {
            ndotl = (((ndotl * cel_bands).floor() + 0.5) / cel_bands).clamp(0.15, 1.0);
        }
        if ndotl > 0.0001 {
            let diff_w = mat.diffuse * 0.48 * ndotl;
            let spec_w = if mat.specular > 0.001 {
                let hv = ctx.lights_half[li];
                let ndoth = (nx * hv[0] + ny * hv[1] + nz * hv[2]).max(0.0);
                if ndoth > 0.01 {
                    mat.specular * 0.45 * ndoth.powf(shininess) * ndotl
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let l_col = ctx.lights_rad[li];
            lo[0] += (albedo[0] * diff_w + spec_w) * l_col[0];
            lo[1] += (albedo[1] * diff_w + spec_w) * l_col[1];
            lo[2] += (albedo[2] * diff_w + spec_w) * l_col[2];
        }
    }

    let hemi_t = (ny * 0.5 + 0.5).clamp(0.0, 1.0);
    let hemi = mix3(ctx.ambient_ground, ctx.ambient_sky, hemi_t);
    let amb_scale = ctx.ambient_strength * (0.45 + mat.ambient * 1.1);
    let rim_scale = mat.rim_strength * 0.28 * fresnel * (0.4 + 0.6 * ctx.env_strength);

    let raw = [
        (lo[0] + albedo[0] * hemi[0] * amb_scale + ctx.ambient_sky[0] * rim_scale) * ctx.exposure,
        (lo[1] + albedo[1] * hemi[1] * amb_scale + ctx.ambient_sky[1] * rim_scale) * ctx.exposure,
        (lo[2] + albedo[2] * hemi[2] * amb_scale + ctx.ambient_sky[2] * rim_scale) * ctx.exposure,
    ];
    let rgb = linear_to_srgb_u32(aces_tonemap(raw), ctx.tabs);
    let alpha_f = if mat.opacity >= 0.995 {
        1.0
    } else {
        (mat.opacity + mat.rim_strength * (1.0 - mat.opacity) * fresnel).clamp(0.0, 1.0)
    };
    (rgb, (alpha_f * 255.0 + 0.5) as u8)
}

// Precomputed 8-tap canonical Vogel disk `(r_frac, cos(theta), sin(theta))` for depth AO.
const VOGEL_8: [(f32, f32, f32); 8] = [
    (0.250_000, -0.737_369, 0.675_490),
    (0.433_013, 0.087_426, -0.996_171),
    (0.559_017, 0.609_525, 0.792_767),
    (0.661_438, -0.977_631, -0.210_329),
    (0.750_000, 0.858_216, -0.513_289),
    (0.829_156, -0.323_875, 0.946_099),
    (0.901_388, -0.371_741, -0.928_336),
    (0.968_246, 0.875_643, 0.482_959),
];

/// Apply depth-based screen-space ambient occlusion, depth-cue fog (toward exact background RGB),
/// and slope-compensated global scene outlines across parallel horizontal bands.
pub(crate) fn apply_post_fx_par(
    canvas: &mut Canvas<'_>,
    frame: &SceneFrame<'_>,
    k: f32,
    n_bands: usize,
) {
    let look = frame.look;
    if !look.uses_pbr() || canvas.w <= 0 || canvas.h <= 0 {
        return;
    }
    let use_ao = look.ambient_occlusion && look.quality != QualityPreset::Performance;
    let use_fog = look.depth_cue && look.depth_cue_strength > 0.001;
    let use_outlines = look.outlines && look.outline_width > 0.05;
    if !use_ao && !use_fog && !use_outlines {
        return;
    }

    let w = canvas.w;
    let h = canvas.h;
    let w_us = w as usize;
    let k_safe = k.max(1.0);
    let inv_k = 1.0 / k_safe;
    let ratio = frame.camera.ratio.max(0.25);
    let z_range = (frame.camera.size * 4.0).max(20.0);
    let fog_span = (z_range * 0.28).max(4.0);
    let fog_strength = look.depth_cue_strength.clamp(0.0, 1.0);
    let bg = look.background;
    let outline_col = look.outline_color & 0xffffff;
    let outline_w = (look.outline_width * ratio).clamp(0.5, 4.5);
    let outline_rad = (outline_w + 0.5).ceil().clamp(1.0, 5.0) as i32;
    let outline_max_d = outline_w + 0.75;
    let thresh_ang = (7.5 * inv_k).max(0.45);
    let ao_rad_ang = 1.65f32;
    let ao_rad_px = (ao_rad_ang * k_safe).clamp(4.0 * ratio, 38.0 * ratio);

    let sf_active = canvas.buf.sf_active;
    let z_buf = &canvas.buf.z[..];
    let sf_z = if sf_active { &canvas.buf.sf_z[..] } else { &[][..] };
    let sf_a = if sf_active { &canvas.buf.sf_a[..] } else { &[][..] };

    let sample_z = |sx: i32, sy: i32| -> f32 {
        let cx = sx.clamp(0, w - 1) as usize;
        let cy = sy.clamp(0, h - 1) as usize;
        let idx = cy * w_us + cx;
        let zo = z_buf[idx];
        if sf_active && sf_a[idx] > 0 {
            zo.max(sf_z[idx])
        } else {
            zo
        }
    };

    let process_band = |y0: i32, y1: i32, band_px: &mut [u32]| {
        for y in y0..y1 {
            let row_off = (y - y0) as usize * w_us;
            for x in 0..w {
                let z0 = sample_z(x, y);
                if !z0.is_finite() {
                    continue;
                }
                let vz0 = z0 * inv_k;
                let mut col = band_px[row_off + x as usize];

                if use_ao {
                    let rot = fract_pos(((x as f32 * 12.9898 + y as f32 * 78.233).sin()) * 43_758.547)
                        * std::f32::consts::TAU;
                    let (sr, cr) = rot.sin_cos();
                    let mut occ = 0.0f32;
                    let mut w_sum = 0.0f32;
                    for &(r_frac, ct, st) in &VOGEL_8 {
                        let r_px = r_frac * ao_rad_px;
                        let ox = ((ct * cr - st * sr) * r_px).round() as i32;
                        let oy = ((ct * sr + st * cr) * r_px).round() as i32;
                        let zs = sample_z(x + ox, y + oy);
                        if zs.is_finite() {
                            let dz = zs * inv_k - vz0;
                            if dz > 0.08 {
                                let dist_xy = r_px * inv_k;
                                let t_range = (1.0 - dz.abs() / (ao_rad_ang * 1.4)).clamp(0.0, 1.0);
                                let range_w = t_range * t_range * (3.0 - 2.0 * t_range);
                                let angle_occ = dz / (dz * dz + dist_xy * dist_xy + 0.05).sqrt();
                                occ += angle_occ * range_w;
                            }
                            w_sum += 1.0;
                        } else {
                            w_sum += 0.5;
                        }
                    }
                    let ao = (1.0 - (occ / w_sum.max(1.0)) * 1.15).clamp(0.28, 1.0);
                    if ao < 0.999 {
                        let ao_u = (ao * 256.0 + 0.5) as u32;
                        let r = (((col >> 16) & 255) * ao_u) >> 8;
                        let g = (((col >> 8) & 255) * ao_u) >> 8;
                        let b = ((col & 255) * ao_u) >> 8;
                        col = (r << 16) | (g << 8) | b;
                    }
                }

                if use_fog {
                    let back_dist = ((-vz0) / fog_span + 0.15).clamp(0.0, 1.0);
                    let fog_f = (back_dist * fog_strength * 0.85).clamp(0.0, 0.88);
                    if fog_f > 0.002 {
                        let bg_c = eval_background_rgb(bg, x, y, w, h);
                        col = lerp(col, bg_c, fog_f);
                    }
                }

                if use_outlines {
                    let zl = sample_z(x - 1, y);
                    let zr = sample_z(x + 1, y);
                    let zu = sample_z(x, y - 1);
                    let zd = sample_z(x, y + 1);
                    let sx = if zl.is_finite() && zr.is_finite() {
                        (vz0 - zl * inv_k).abs().min((zr * inv_k - vz0).abs())
                    } else {
                        0.0
                    };
                    let sy = if zu.is_finite() && zd.is_finite() {
                        (vz0 - zu * inv_k).abs().min((zd * inv_k - vz0).abs())
                    } else {
                        0.0
                    };
                    let slope_ang = sx.hypot(sy);

                    let mut min_d = 100.0f32;
                    for dy in -outline_rad..=outline_rad {
                        for dx in -outline_rad..=outline_rad {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let dist = ((dx * dx + dy * dy) as f32).sqrt();
                            if dist > outline_max_d || dist >= min_d {
                                continue;
                            }
                            let nx = x + dx;
                            let ny = y + dy;
                            if nx < 0 || ny < 0 || nx >= w || ny >= h {
                                min_d = dist;
                                continue;
                            }
                            let zs = sample_z(nx, ny);
                            if !zs.is_finite() {
                                min_d = dist;
                            } else {
                                let dz = vz0 - zs * inv_k;
                                let slope_thresh =
                                    thresh_ang.max(dist * slope_ang * 1.85 + thresh_ang * 0.5);
                                if dz > slope_thresh {
                                    min_d = dist;
                                }
                            }
                        }
                    }
                    let cov = (outline_w + 0.5 - min_d).clamp(0.0, 1.0);
                    let edge = cov * cov * (3.0 - 2.0 * cov) * 0.85;
                    if edge > 0.008 {
                        col = lerp(col, outline_col, edge);
                    }
                }

                band_px[row_off + x as usize] = col;
            }
        }
    };

    let ranges = band_row_ranges(h, n_bands);
    if ranges.len() <= 1 {
        process_band(0, h, canvas.px);
    } else {
        let mut rem = &mut *canvas.px;
        let mut slices = Vec::with_capacity(ranges.len());
        for (y0, y1) in ranges {
            let rows = (y1 - y0) as usize;
            let (band_px, rest) = rem.split_at_mut(rows * w_us);
            rem = rest;
            slices.push((y0, y1, band_px));
        }
        let process_ref = &process_band;
        std::thread::scope(|s| {
            for (y0, y1, band_px) in slices {
                s.spawn(move || process_ref(y0, y1, band_px));
            }
        });
    }
}

#[inline]
fn luma_u32(c: u32) -> i32 {
    let r = ((c >> 16) & 255) as i32;
    let g = ((c >> 8) & 255) as i32;
    let b = (c & 255) as i32;
    // Fixed-point luma in [0..65280] (~256 * Rec.601 luma)
    77 * r + 150 * g + 29 * b
}

/// Run contour-tracing FXAA 3.11 over the 3D scene buffer `px` (prior to 2D HUD overlay painting).
/// Reads from an immutable snapshot in `scratch_src`, guaranteeing bit-exact 1-band == N-band determinism.
pub(crate) fn apply_fxaa_par(
    px: &mut [u32],
    scratch_src: &mut Vec<u32>,
    w: i32,
    h: i32,
    n_bands: usize,
) {
    if w < 3 || h < 3 || px.len() < (w * h) as usize {
        return;
    }
    let total = (w * h) as usize;
    if scratch_src.len() != total {
        scratch_src.resize(total, 0);
    }
    scratch_src.copy_from_slice(&px[..total]);
    let src = &scratch_src[..];
    let w_us = w as usize;

    let load_px = |x: i32, y: i32| -> u32 {
        let cx = x.clamp(0, w - 1) as usize;
        let cy = y.clamp(0, h - 1) as usize;
        src[cy * w_us + cx]
    };

    const STEPS: [i32; 10] = [1, 1, 1, 1, 1, 2, 2, 2, 4, 4];

    let process_band = |y0: i32, y1: i32, band_dst: &mut [u32]| {
        for y in y0..y1 {
            let dst_row = (y - y0) as usize * w_us;
            let src_row = y as usize * w_us;
            for x in 0..w {
                let c_m = src[src_row + x as usize];
                let l_m = luma_u32(c_m);
                let l_n = luma_u32(load_px(x, y - 1));
                let l_s = luma_u32(load_px(x, y + 1));
                let l_w = luma_u32(load_px(x - 1, y));
                let l_e = luma_u32(load_px(x + 1, y));

                let l_min = l_m.min(l_n.min(l_s).min(l_w.min(l_e)));
                let l_max = l_m.max(l_n.max(l_s).max(l_w.max(l_e)));
                let l_range = l_max - l_min;
                // 0.0312 * 65280 = 2037; 0.125 * l_max = l_max >> 3
                if l_range < 2037.max(l_max >> 3) {
                    continue;
                }

                let l_nw = luma_u32(load_px(x - 1, y - 1));
                let l_ne = luma_u32(load_px(x + 1, y - 1));
                let l_sw = luma_u32(load_px(x - 1, y + 1));
                let l_se = luma_u32(load_px(x + 1, y + 1));

                let edge_h = ((l_nw + l_ne) - 2 * l_n).abs()
                    + 2 * ((l_w + l_e) - 2 * l_m).abs()
                    + ((l_sw + l_se) - 2 * l_s).abs();
                let edge_v = ((l_nw + l_sw) - 2 * l_w).abs()
                    + 2 * ((l_n + l_s) - 2 * l_m).abs()
                    + ((l_ne + l_se) - 2 * l_e).abs();
                let is_horiz = edge_h >= edge_v;

                let l_pos = if is_horiz { l_s } else { l_e };
                let l_neg = if is_horiz { l_n } else { l_w };
                let g_pos = (l_pos - l_m).abs();
                let g_neg = (l_neg - l_m).abs();
                let is_neg_steeper = g_neg >= g_pos;

                let grad_scaled = 0.25 * (g_pos.max(g_neg) as f32);
                let l_other = if is_neg_steeper { l_neg } else { l_pos };
                let l_edge_avg = 0.5 * ((l_m + l_other) as f32);
                let step_sign = if is_neg_steeper { -1 } else { 1 };
                let (perp_x, perp_y) = if is_horiz {
                    (0, step_sign)
                } else {
                    (step_sign, 0)
                };
                let (tang_x, tang_y) = if is_horiz { (1, 0) } else { (0, 1) };

                let mut off_n = 0i32;
                let mut off_p = 0i32;
                let mut done_n = false;
                let mut done_p = false;
                let mut end_n = 0.0f32;
                let mut end_p = 0.0f32;

                for &st in &STEPS {
                    if !done_n {
                        off_n += st;
                        let pn_x = x - tang_x * off_n;
                        let pn_y = y - tang_y * off_n;
                        let ln0 = luma_u32(load_px(pn_x, pn_y)) as f32;
                        let ln1 = luma_u32(load_px(pn_x + perp_x, pn_y + perp_y)) as f32;
                        end_n = 0.5 * (ln0 + ln1) - l_edge_avg;
                        done_n = end_n.abs() >= grad_scaled;
                    }
                    if !done_p {
                        off_p += st;
                        let pp_x = x + tang_x * off_p;
                        let pp_y = y + tang_y * off_p;
                        let lp0 = luma_u32(load_px(pp_x, pp_y)) as f32;
                        let lp1 = luma_u32(load_px(pp_x + perp_x, pp_y + perp_y)) as f32;
                        end_p = 0.5 * (lp0 + lp1) - l_edge_avg;
                        done_p = end_p.abs() >= grad_scaled;
                    }
                    if done_n && done_p {
                        break;
                    }
                }

                let dist_n = (off_n as f32 - 0.5).max(0.5);
                let dist_p = (off_p as f32 - 0.5).max(0.5);
                let span = (dist_n + dist_p).max(1.0);
                let near_n = dist_n < dist_p;
                let dist_min = dist_n.min(dist_p);
                let l_m_lt_avg = (l_m as f32) < l_edge_avg;
                let good_span = if near_n {
                    (end_n < 0.0) != l_m_lt_avg
                } else {
                    (end_p < 0.0) != l_m_lt_avg
                };
                let edge_blend = if good_span {
                    (0.5 - dist_min / span).max(0.0)
                } else {
                    0.0
                };

                let l_avg_3x3 =
                    (2 * (l_n + l_s + l_w + l_e) + (l_nw + l_ne + l_sw + l_se)) as f32 / 12.0;
                let subpix_a =
                    ((l_avg_3x3 - l_m as f32).abs() / (l_range as f32).max(1.0)).clamp(0.0, 1.0);
                let subpix_b = (-2.0 * subpix_a + 3.0) * subpix_a * subpix_a;
                let subpix_blend = subpix_b * subpix_b * 0.75;

                let final_blend = edge_blend.max(subpix_blend);
                if final_blend > 0.002 {
                    let nb = load_px(x + perp_x, y + perp_y);
                    band_dst[dst_row + x as usize] = lerp(c_m, nb, final_blend);
                }
            }
        }
    };

    let ranges = band_row_ranges(h, n_bands);
    if ranges.len() <= 1 {
        process_band(0, h, &mut px[..total]);
    } else {
        let mut rem = &mut px[..total];
        let mut slices = Vec::with_capacity(ranges.len());
        for (y0, y1) in ranges {
            let rows = (y1 - y0) as usize;
            let (band_dst, rest) = rem.split_at_mut(rows * w_us);
            rem = rest;
            slices.push((y0, y1, band_dst));
        }
        let process_ref = &process_band;
        std::thread::scope(|s| {
            for (y0, y1, band_dst) in slices {
                s.spawn(move || process_ref(y0, y1, band_dst));
            }
        });
    }
}


/// Parallel integer-weighted bilinear upscale (`(sw, sh) -> (dw, dh)`) for smooth dynamic-resolution drag frames.
pub(crate) fn upscale_bilinear_par(
    src: &[u32],
    sw: i32,
    sh: i32,
    dst: &mut [u32],
    dw: i32,
    dh: i32,
    n_bands: usize,
) {
    if sw <= 0
        || sh <= 0
        || dw <= 0
        || dh <= 0
        || src.len() < (sw as usize) * (sh as usize)
        || dst.len() < (dw as usize) * (dh as usize)
    {
        return;
    }
    let sw_us = sw as usize;
    let sh_us = sh as usize;
    let dw_us = dw as usize;
    let dh_us = dh as usize;
    let scale_x = sw as f32 / dw as f32;
    let scale_y = sh as f32 / dh as f32;
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;

    let mut x_lut = Vec::with_capacity(dw_us);
    for dx in 0..dw_us {
        let fx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
        let x0 = fx.floor() as usize;
        let x1 = (x0 + 1).min(sw_us - 1);
        let wx = ((fx - x0 as f32) * 256.0 + 0.5) as u32;
        x_lut.push((x0, x1, wx.min(256)));
    }
    let x_lut_ref = &x_lut[..];

    let process_band = |y0_out: i32, y1_out: i32, band_dst: &mut [u32]| {
        for dy in (y0_out as usize)..(y1_out as usize) {
            let fy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
            let sy0 = fy.floor() as usize;
            let sy1 = (sy0 + 1).min(sh_us - 1);
            let wy = (((fy - sy0 as f32) * 256.0 + 0.5) as u32).min(256);
            let wy0 = 256 - wy;
            let r0 = &src[sy0 * sw_us..(sy0 + 1) * sw_us];
            let r1 = &src[sy1 * sw_us..(sy1 + 1) * sw_us];
            let out_row = &mut band_dst[(dy - y0_out as usize) * dw_us..(dy - y0_out as usize + 1) * dw_us];
            for (out, &(sx0, sx1, wx)) in out_row.iter_mut().zip(x_lut_ref.iter()) {
                let wx0 = 256 - wx;
                let w00 = wx0 * wy0;
                let w10 = wx * wy0;
                let w01 = wx0 * wy;
                let w11 = wx * wy;
                let c00 = r0[sx0];
                let c10 = r0[sx1];
                let c01 = r1[sx0];
                let c11 = r1[sx1];
                let r = (((c00 >> 16) & 255) * w00
                    + ((c10 >> 16) & 255) * w10
                    + ((c01 >> 16) & 255) * w01
                    + ((c11 >> 16) & 255) * w11
                    + 32_768)
                    >> 16;
                let g = (((c00 >> 8) & 255) * w00
                    + ((c10 >> 8) & 255) * w10
                    + ((c01 >> 8) & 255) * w01
                    + ((c11 >> 8) & 255) * w11
                    + 32_768)
                    >> 16;
                let b = ((c00 & 255) * w00
                    + (c10 & 255) * w10
                    + (c01 & 255) * w01
                    + (c11 & 255) * w11
                    + 32_768)
                    >> 16;
                *out = (r << 16) | (g << 8) | b;
            }
        }
    };

    let ranges = band_row_ranges(dh, n_bands);
    if ranges.len() <= 1 {
        process_band(0, dh, &mut dst[..dw_us * dh_us]);
    } else {
        let mut rem = &mut dst[..dw_us * dh_us];
        let mut slices = Vec::with_capacity(ranges.len());
        for (y0, y1) in ranges {
            let rows = (y1 - y0) as usize;
            let (band_dst, rest) = rem.split_at_mut(rows * dw_us);
            rem = rest;
            slices.push((y0, y1, band_dst));
        }
        let process_ref = &process_band;
        std::thread::scope(|s| {
            for (y0, y1, band_dst) in slices {
                s.spawn(move || process_ref(y0, y1, band_dst));
            }
        });
    }
}

/// Parallel exact `2x2` box-filter downsample (`(dw * 2, dh * 2) -> (dw, dh)`) for one-shot idle CPU supersampling.
pub(crate) fn downsample_2x2_par(
    src: &[u32],
    sw: i32,
    sh: i32,
    dst: &mut [u32],
    dw: i32,
    dh: i32,
    n_bands: usize,
) {
    if dw <= 0
        || dh <= 0
        || sw < dw * 2
        || sh < dh * 2
        || src.len() < (sw as usize) * (sh as usize)
        || dst.len() < (dw as usize) * (dh as usize)
    {
        return;
    }
    let sw_us = sw as usize;
    let dw_us = dw as usize;
    let dh_us = dh as usize;

    let process_band = |y0: i32, y1: i32, band_dst: &mut [u32]| {
        for dy in (y0 as usize)..(y1 as usize) {
            let r0 = &src[(dy * 2) * sw_us..(dy * 2 + 1) * sw_us];
            let r1 = &src[(dy * 2 + 1) * sw_us..(dy * 2 + 2) * sw_us];
            let out_row = &mut band_dst[(dy - y0 as usize) * dw_us..(dy - y0 as usize + 1) * dw_us];
            for (dx, out) in out_row.iter_mut().enumerate() {
                let sx = dx * 2;
                let c00 = r0[sx];
                let c10 = r0[sx + 1];
                let c01 = r1[sx];
                let c11 = r1[sx + 1];
                let rb = (((c00 & 0x00ff_00ff)
                    + (c10 & 0x00ff_00ff)
                    + (c01 & 0x00ff_00ff)
                    + (c11 & 0x00ff_00ff)
                    + 0x0002_0002)
                    >> 2)
                    & 0x00ff_00ff;
                let g = (((c00 & 0x0000_ff00)
                    + (c10 & 0x0000_ff00)
                    + (c01 & 0x0000_ff00)
                    + (c11 & 0x0000_ff00)
                    + 0x0000_0200)
                    >> 2)
                    & 0x0000_ff00;
                *out = rb | g;
            }
        }
    };

    let ranges = band_row_ranges(dh, n_bands);
    if ranges.len() <= 1 {
        process_band(0, dh, &mut dst[..dw_us * dh_us]);
    } else {
        let mut rem = &mut dst[..dw_us * dh_us];
        let mut slices = Vec::with_capacity(ranges.len());
        for (y0, y1) in ranges {
            let rows = (y1 - y0) as usize;
            let (band_dst, rest) = rem.split_at_mut(rows * dw_us);
            rem = rest;
            slices.push((y0, y1, band_dst));
        }
        let process_ref = &process_band;
        std::thread::scope(|s| {
            for (y0, y1, band_dst) in slices {
                s.spawn(move || process_ref(y0, y1, band_dst));
            }
        });
    }
}

#[inline]
fn fnv_mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x0000_0100_0000_01b3)
}

/// Deterministic 64-bit fingerprint of every 3D scene input consumed by `draw_frame_ex`.
/// Any camera, geometry, style, surface, lighting, background, or viewport mutation changes this hash.
pub(crate) fn cpu_frame_signature(w: i32, h: i32, frame: &SceneFrame<'_>) -> u64 {
    let mut sig = 0xcbf2_9ce4_8422_2325u64;
    sig = fnv_mix(sig, w as u64);
    sig = fnv_mix(sig, h as u64);

    sig = fnv_mix(sig, frame.revs.geometry);
    sig = fnv_mix(sig, frame.revs.topology);
    sig = fnv_mix(sig, frame.revs.style);
    sig = fnv_mix(sig, frame.revs.labels);
    sig = fnv_mix(sig, frame.revs.surfaces);

    for row in frame.camera.rot {
        for v in row {
            sig = fnv_mix(sig, v.to_bits() as u64);
        }
    }
    sig = fnv_mix(sig, frame.camera.zoom.to_bits() as u64);
    sig = fnv_mix(sig, frame.camera.pan.0.to_bits() as u64);
    sig = fnv_mix(sig, frame.camera.pan.1.to_bits() as u64);
    sig = fnv_mix(sig, frame.camera.size.to_bits() as u64);
    sig = fnv_mix(sig, frame.camera.viewport.0 as u64);
    sig = fnv_mix(sig, frame.camera.viewport.1 as u64);
    sig = fnv_mix(sig, frame.camera.ratio.to_bits() as u64);
    match frame.camera.projection {
        Projection::Orthographic => sig = fnv_mix(sig, 0),
        Projection::Perspective { fov_y_deg } => {
            sig = fnv_mix(sig, 1);
            sig = fnv_mix(sig, fov_y_deg.to_bits() as u64);
        }
    }
    match frame.camera.export_override {
        None => sig = fnv_mix(sig, 0),
        Some((k, px, py)) => {
            sig = fnv_mix(sig, 1);
            sig = fnv_mix(sig, k.to_bits() as u64);
            sig = fnv_mix(sig, px.to_bits() as u64);
            sig = fnv_mix(sig, py.to_bits() as u64);
        }
    }

    sig = fnv_mix(sig, frame.atom_style as u64);
    sig = fnv_mix(sig, frame.atoms.len() as u64);
    for a in frame.atoms {
        let flags = (u64::from(a.visible))
            | (u64::from(a.picked) << 1)
            | ((a.material_id as u64) << 2)
            | ((a.color as u64) << 18);
        sig = fnv_mix(sig, flags);
    }

    sig = fnv_mix(sig, frame.bonds.len() as u64);
    for b in frame.bonds {
        let kind_code = match b.kind {
            super::scene::BondKind::Solid(ord) => ord as u64,
            super::scene::BondKind::Aromatic => 256,
            super::scene::BondKind::Dative => 257,
        };
        sig = fnv_mix(sig, ((b.a as u64) << 32) | ((b.b as u64) << 10) | kind_code);
    }

    sig = fnv_mix(sig, frame.surfaces.len() as u64);
    sig = fnv_mix(sig, frame.ui_scale.to_bits() as u64);

    if let Some(labels) = frame.labels {
        sig = fnv_mix(sig, 1);
        sig = fnv_mix(sig, labels.texts.len() as u64);
        for s in labels.texts {
            sig = fnv_mix(sig, s.len() as u64);
            for &byte in s.as_bytes() {
                sig = fnv_mix(sig, byte as u64);
            }
        }
    } else {
        sig = fnv_mix(sig, 0);
    }

    if let Some(corners) = frame.cell_corners {
        sig = fnv_mix(sig, 1);
        for c in corners {
            for v in c {
                sig = fnv_mix(sig, v.to_bits() as u64);
            }
        }
    } else {
        sig = fnv_mix(sig, 0);
    }

    if let Some(arrows) = frame.arrows {
        sig = fnv_mix(sig, 1);
        sig = fnv_mix(sig, arrows.disp.len() as u64);
        sig = fnv_mix(sig, arrows.color as u64);
        sig = fnv_mix(sig, arrows.scale.to_bits() as u64);
        for d in arrows.disp {
            sig = fnv_mix(sig, d[0].to_bits() as u64);
            sig = fnv_mix(sig, d[1].to_bits() as u64);
            sig = fnv_mix(sig, d[2].to_bits() as u64);
        }
    } else {
        sig = fnv_mix(sig, 0);
    }

    for sd in frame.surfaces {
        sig = fnv_mix(sig, sd.pos.as_ptr() as usize as u64);
        sig = fnv_mix(sig, sd.pos.len() as u64);
        sig = fnv_mix(sig, sd.tri.len() as u64);
        sig = fnv_mix(sig, sd.colors.len() as u64);
        let c_step = (sd.colors.len() / 64).max(1);
        for &c in sd.colors.iter().step_by(c_step) {
            sig = fnv_mix(sig, c as u64);
        }
        sig = fnv_mix(sig, u64::from(sd.wireframe));
        sig = fnv_mix(sig, u64::from(sd.dots));
        sig = fnv_mix(sig, sd.material.opacity.to_bits() as u64);
        sig = fnv_mix(sig, sd.material.ambient.to_bits() as u64);
        sig = fnv_mix(sig, sd.material.diffuse.to_bits() as u64);
        sig = fnv_mix(sig, sd.material.specular.to_bits() as u64);
        sig = fnv_mix(sig, sd.material.shininess.to_bits() as u64);
        sig = fnv_mix(sig, sd.material.rim_strength.to_bits() as u64);
        sig = fnv_mix(sig, sd.material.cel_bands as u64);
        sig = fnv_mix(sig, u64::from(sd.material.mesh_overlay));
        sig = fnv_mix(sig, u64::from(sd.material.flat_shading));
        sig = fnv_mix(sig, u64::from(sd.material.all_layers));
        sig = fnv_mix(sig, u64::from(sd.outline.enabled));
        sig = fnv_mix(sig, sd.outline.width_px.to_bits() as u64);
        sig = fnv_mix(sig, sd.outline.color as u64);
    }

    let look = frame.look;
    sig = fnv_mix(sig, look.atom_material.index() as u64);
    sig = fnv_mix(sig, look.bond_material.index() as u64);
    sig = fnv_mix(sig, u64::from(look.metal_elements_auto));
    sig = fnv_mix(sig, look.light_preset as u64);
    sig = fnv_mix(sig, look.key_azimuth_deg.to_bits() as u64);
    sig = fnv_mix(sig, look.key_elevation_deg.to_bits() as u64);
    sig = fnv_mix(sig, look.key_intensity.to_bits() as u64);
    sig = fnv_mix(sig, look.quality.refinement_samples() as u64);
    sig = fnv_mix(sig, look.background.primary_rgb() as u64);
    sig = fnv_mix(sig, look.background.secondary_rgb() as u64);
    sig = fnv_mix(sig, look.background.mode_code() as u64);
    sig = fnv_mix(sig, u64::from(look.shadows));
    sig = fnv_mix(sig, u64::from(look.ambient_occlusion));
    sig = fnv_mix(sig, u64::from(look.outlines));
    sig = fnv_mix(sig, look.outline_width.to_bits() as u64);
    sig = fnv_mix(sig, look.outline_color as u64);
    sig = fnv_mix(sig, u64::from(look.depth_cue));
    sig = fnv_mix(sig, look.depth_cue_strength.to_bits() as u64);
    sig = fnv_mix(sig, look.exposure.to_bits() as u64);
    sig = fnv_mix(sig, u64::from(look.camera_fixed_lights));

    sig
}
