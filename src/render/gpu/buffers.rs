//! Persistent GPU scene buffers with revision-gated uploads (zero buffer churn on camera motion).

use crate::chem::{len, sub};
use crate::gpu::bytes::{as_bytes, slice_as_bytes, PodBytes};
use crate::render::camera::{Camera, Projection};
use crate::render::gpu::pipelines::shadow::ShadowCameraUniform;
use crate::render::material::{MaterialPreset, QualityPreset, RenderSettings};
use crate::render::mesh_raster::{MeshMaterial, OutlineSpec};
use crate::render::scene::{AtomRadiusStyle, BondKind, SceneFrame};

/// 112-byte camera uniform: the ONLY per-frame CPU->GPU write during interactive rotation/zoom/pan.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CameraUniform {
    pub(crate) rot_row0: [f32; 4],
    pub(crate) rot_row1: [f32; 4],
    pub(crate) rot_row2: [f32; 4],
    /// `[viewport_w, viewport_h, k_px_per_ang, ratio]`
    pub(crate) viewport_k_ratio: [f32; 4],
    /// `[pan_x, pan_y, z_range_ang, scene_is_linear]`
    pub(crate) pan_z_srgb: [f32; 4],
    /// `[is_perspective, cam_dist, tan_half_fov, ui_scale]`
    pub(crate) proj_misc: [f32; 4],
    /// `[jitter_x_px, jitter_y_px, sample_index, swapchain_is_srgb]`
    pub(crate) jitter_sample: [f32; 4],
}

unsafe impl PodBytes for CameraUniform {}

/// Low-discrepancy Halton sequence in base `b` for progressive subpixel anti-aliasing.
pub(crate) fn halton(mut idx: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let bf = base as f32;
    while idx > 0 {
        f /= bf;
        r += f * (idx % base) as f32;
        idx /= base;
    }
    r
}

impl CameraUniform {
    pub(crate) fn from_camera(
        cam: Camera,
        scene_is_linear: bool,
        swapchain_is_srgb: bool,
        ui_scale: f32,
        sample_index: u32,
    ) -> Self {
        let (k, pan_x, pan_y) = cam.ortho_params();
        let z_range = (cam.size * 4.0).max(20.0);
        let (is_persp, cam_dist, tan_half) = match cam.projection {
            Projection::Orthographic => (0.0, 0.0, 0.5),
            Projection::Perspective { fov_y_deg } => {
                let half_fov = (fov_y_deg.clamp(5.0, 120.0) * 0.5).to_radians();
                let tan_h = half_fov.tan().max(1e-4);
                let dist = (cam.size / cam.zoom.max(1e-4)) / tan_h;
                (1.0, dist, tan_h)
            }
        };
        let (jx, jy) = match sample_index {
            0 => (0.0, 0.0),
            // Exact symmetric 4x Rotated Grid (RGSS) for samples 1..=4 (zero mean shift, optimal 5-sample AA)
            1 => (0.125, 0.375),
            2 => (-0.125, -0.375),
            3 => (0.375, -0.125),
            4 => (-0.375, 0.125),
            _ => (halton(sample_index, 2) - 0.5, halton(sample_index, 3) - 0.5),
        };
        Self {
            rot_row0: [cam.rot[0][0], cam.rot[0][1], cam.rot[0][2], 0.0],
            rot_row1: [cam.rot[1][0], cam.rot[1][1], cam.rot[1][2], 0.0],
            rot_row2: [cam.rot[2][0], cam.rot[2][1], cam.rot[2][2], 0.0],
            viewport_k_ratio: [cam.viewport.0.max(1) as f32, cam.viewport.1.max(1) as f32, k, cam.ratio],
            pan_z_srgb: [pan_x, pan_y, z_range, if scene_is_linear { 1.0 } else { 0.0 }],
            proj_misc: [is_persp, cam_dist, tan_half, ui_scale.max(1.0)],
            jitter_sample: [
                jx,
                jy,
                sample_index as f32,
                if swapchain_is_srgb { 1.0 } else { 0.0 },
            ],
        }
    }
}

/// 80-byte GPU material preset matching `sphere.wgsl` / `cylinder.wgsl`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MaterialGpu {
    pub(crate) p0: [f32; 4],
    pub(crate) p1: [f32; 4],
    pub(crate) p2: [f32; 4],
    pub(crate) p3: [f32; 4],
    pub(crate) p4: [f32; 4],
}

unsafe impl PodBytes for MaterialGpu {}

impl MaterialGpu {
    fn from_preset(preset: MaterialPreset) -> Self {
        let p = preset.params();
        Self {
            p0: [p.metallic, p.roughness, p.clearcoat, p.sheen],
            p1: [p.transmission, p.ior, p.anisotropy, p.iridescence],
            p2: [p.wrap_diffuse, p.pattern_scale, p.pattern as f32, p.cel_bands as f32],
            p3: [p.tint_rgb[0], p.tint_rgb[1], p.tint_rgb[2], p.use_tint as f32],
            p4: [p.unlit as f32, 0.0, 0.0, 0.0],
        }
    }
}

/// Scene lighting, shadow-map basis, and 20-entry material table uploaded to `@group(0) @binding(1)`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SceneLightUniform {
    pub(crate) light_dir: [[f32; 4]; 4],
    pub(crate) light_col: [[f32; 4]; 4],
    pub(crate) ambient_sky: [f32; 4],
    pub(crate) ambient_ground: [f32; 4],
    pub(crate) shadow_row0: [f32; 4],
    pub(crate) shadow_row1: [f32; 4],
    pub(crate) shadow_row2: [f32; 4],
    /// `[shadow_extent, shadow_z_range, shadow_softness, flags_mask]`
    pub(crate) shadow_params: [f32; 4],
    pub(crate) mats: [MaterialGpu; 20],
}

unsafe impl PodBytes for SceneLightUniform {}

fn build_light_and_shadow(
    look: &RenderSettings,
    cam: Camera,
    hdr_out: bool,
) -> (SceneLightUniform, ShadowCameraUniform, bool) {
    let rig = look.build_light_rig();
    let use_pbr = look.uses_pbr();
    let use_shadows = use_pbr && look.shadows && look.quality != QualityPreset::Performance;

    let mut light_dir = [[0.0f32; 4]; 4];
    let mut light_col = [[0.0f32; 4]; 4];
    for (i, l) in rig.lights.iter().enumerate() {
        // Transform world-space lights into view space when scene-fixed; keep as-is when camera-fixed.
        let v = if look.camera_fixed_lights {
            l.dir
        } else {
            [
                cam.rot[0][0] * l.dir[0] + cam.rot[0][1] * l.dir[1] + cam.rot[0][2] * l.dir[2],
                cam.rot[1][0] * l.dir[0] + cam.rot[1][1] * l.dir[1] + cam.rot[1][2] * l.dir[2],
                cam.rot[2][0] * l.dir[0] + cam.rot[2][1] * l.dir[1] + cam.rot[2][2] * l.dir[2],
            ]
        };
        light_dir[i] = [v[0], v[1], v[2], 0.0];
        light_col[i] = [l.color[0], l.color[1], l.color[2], l.intensity];
    }

    // Build orthonormal world-space basis pointing toward key light for shadow map
    let key_v = [light_dir[0][0], light_dir[0][1], light_dir[0][2]];
    let key_w_raw = [
        cam.rot[0][0] * key_v[0] + cam.rot[1][0] * key_v[1] + cam.rot[2][0] * key_v[2],
        cam.rot[0][1] * key_v[0] + cam.rot[1][1] * key_v[1] + cam.rot[2][1] * key_v[2],
        cam.rot[0][2] * key_v[0] + cam.rot[1][2] * key_v[1] + cam.rot[2][2] * key_v[2],
    ];
    let kw_len = (key_w_raw[0] * key_w_raw[0] + key_w_raw[1] * key_w_raw[1] + key_w_raw[2] * key_w_raw[2]).sqrt();
    let lz = if kw_len > 1e-5 {
        [key_w_raw[0] / kw_len, key_w_raw[1] / kw_len, key_w_raw[2] / kw_len]
    } else {
        [0.0, 0.0, 1.0]
    };
    let ref_up = if lz[1].abs() < 0.92 { [0.0f32, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let lx_raw = [
        ref_up[1] * lz[2] - ref_up[2] * lz[1],
        ref_up[2] * lz[0] - ref_up[0] * lz[2],
        ref_up[0] * lz[1] - ref_up[1] * lz[0],
    ];
    let lx_len = (lx_raw[0] * lx_raw[0] + lx_raw[1] * lx_raw[1] + lx_raw[2] * lx_raw[2]).sqrt().max(1e-5);
    let lx = [lx_raw[0] / lx_len, lx_raw[1] / lx_len, lx_raw[2] / lx_len];
    let ly = [
        lz[1] * lx[2] - lz[2] * lx[1],
        lz[2] * lx[0] - lz[0] * lx[2],
        lz[0] * lx[1] - lz[1] * lx[0],
    ];

    let extent = (cam.size * 1.45).max(6.0);
    let z_range = (cam.size * 4.5).max(24.0);
    let surface_use_rig = use_pbr && look.surface_uses_pbr_lighting();
    let mut flags = 0u32;
    if use_shadows {
        flags |= 1;
    }
    if use_pbr {
        flags |= 2;
    }
    if hdr_out {
        flags |= 4;
    }
    if surface_use_rig {
        flags |= 8;
    }

    let mut mats = [MaterialGpu::from_preset(MaterialPreset::Plastic); 20];
    for (i, &preset) in MaterialPreset::ALL.iter().enumerate() {
        if i < mats.len() {
            mats[i] = MaterialGpu::from_preset(preset);
        }
    }

    let light_u = SceneLightUniform {
        light_dir,
        light_col,
        ambient_sky: [rig.ambient_sky[0], rig.ambient_sky[1], rig.ambient_sky[2], rig.ambient_strength],
        ambient_ground: [rig.ambient_ground[0], rig.ambient_ground[1], rig.ambient_ground[2], rig.env_strength],
        shadow_row0: [lx[0], lx[1], lx[2], 0.0],
        shadow_row1: [ly[0], ly[1], ly[2], 0.0],
        shadow_row2: [lz[0], lz[1], lz[2], 0.0],
        shadow_params: [extent, z_range, look.shadow_softness.clamp(0.0, 1.0), flags as f32],
        mats,
    };
    let shadow_u = ShadowCameraUniform {
        light_row0: [lx[0], lx[1], lx[2], 0.0],
        light_row1: [ly[0], ly[1], ly[2], 0.0],
        light_row2: [lz[0], lz[1], lz[2], 0.0],
        params: [extent, z_range, 0.0, 0.0],
    };
    (light_u, shadow_u, use_shadows)
}

/// 32-byte per-atom instance for ray-cast sphere impostors.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct AtomGpu {
    pub(crate) pos: [f32; 3],
    pub(crate) radius: f32,
    pub(crate) color: [f32; 3],
    /// bit 0: picked, bit 1: outlined, bit 2: min_px_stick (0.5 * ratio), bit 3: unlit_dot
    pub(crate) flags: u32,
}

unsafe impl PodBytes for AtomGpu {}

impl AtomGpu {
    pub(crate) const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32,
            2 => Float32x3,
            3 => Uint32,
        ],
    };
}

/// 64-byte per-segment instance for ray-cast cylinders (bonds, vibration arrows, unit cell edges).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CylinderGpu {
    pub(crate) a_pos: [f32; 3],
    pub(crate) radius: f32,
    pub(crate) b_pos: [f32; 3],
    pub(crate) off_world: f32,
    pub(crate) side: [f32; 3],
    /// bits 0..2: dash mode (0=solid, 1=dative7, 2=aromatic3); bit 3: pixel-space width; bit 4: flat unshaded; bit 5: cone taper
    pub(crate) flags: u32,
    pub(crate) color_a: u32,
    pub(crate) color_b: u32,
    pub(crate) min_px_w: f32,
    pub(crate) _pad: f32,
}

unsafe impl PodBytes for CylinderGpu {}

impl CylinderGpu {
    pub(crate) const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32,
            2 => Float32x3,
            3 => Float32,
            4 => Float32x3,
            5 => Uint32,
            6 => Uint32,
            7 => Uint32,
            8 => Float32,
        ],
    };
}

/// 32-byte surface mesh vertex uploaded once per surface rebuild.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SurfaceVertexGpu {
    pub(crate) pos: [f32; 3],
    pub(crate) _pad0: f32,
    pub(crate) nrm: [f32; 3],
    pub(crate) color_rgb: u32,
}

unsafe impl PodBytes for SurfaceVertexGpu {}

impl SurfaceVertexGpu {
    pub(crate) const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32,
            2 => Float32x3,
            3 => Uint32,
        ],
    };
}

/// 64-byte surface material uniform bound per surface draw call.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SurfaceMatUniform {
    /// `[opacity, ambient, diffuse, specular]`
    pub(crate) light_a: [f32; 4],
    /// `[shininess, rim_strength, cel_bands, flat_shading]`
    pub(crate) light_b: [f32; 4],
    /// `[surface_id_norm, is_transparent, is_all_layers, mesh_overlay]`
    pub(crate) flags: [f32; 4],
    /// `[outline_r, outline_g, outline_b, outline_width_px]`
    pub(crate) outline_rgba: [f32; 4],
}

unsafe impl PodBytes for SurfaceMatUniform {}

/// Persistent GPU buffers for one volumetric isosurface lobe.
pub(crate) struct GpuSurfaceMesh {
    pub(crate) vbuf: wgpu::Buffer,
    pub(crate) ibuf: wgpu::Buffer,
    pub(crate) wire_ibuf: wgpu::Buffer,
    pub(crate) dot_buf: Option<wgpu::Buffer>,
    pub(crate) tri_index_count: u32,
    pub(crate) wire_index_count: u32,
    pub(crate) vert_count: u32,
    pub(crate) material: MeshMaterial,
    pub(crate) outline: OutlineSpec,
    pub(crate) wireframe: bool,
    pub(crate) dots: bool,
}

/// Persistent revision-gated GPU buffers for atoms, bonds, arrows, unit cell, and surfaces.
pub(crate) struct GpuSceneBuffers {
    pub(crate) camera_buf: wgpu::Buffer,
    pub(crate) light_buf: wgpu::Buffer,

    pub(crate) atom_buf: Option<wgpu::Buffer>,
    pub(crate) atom_count: u32,
    atoms_sig: (u64, u64, AtomRadiusStyle, usize, u16, bool),

    pub(crate) cyl_buf: Option<wgpu::Buffer>,
    pub(crate) cyl_count: u32,
    cyls_sig: (u64, u64, u64, AtomRadiusStyle, usize, bool, u64, u16),

    pub(crate) surfaces: Vec<GpuSurfaceMesh>,
    surfaces_sig: (u64, usize, u64),
}

impl GpuSceneBuffers {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let camera_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView Camera Uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let light_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CMDView Scene Light Uniform"),
            size: std::mem::size_of::<SceneLightUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            camera_buf,
            light_buf,
            atom_buf: None,
            atom_count: 0,
            atoms_sig: (0, 0, AtomRadiusStyle::BallAndStick, usize::MAX, u16::MAX, false),
            cyl_buf: None,
            cyl_count: 0,
            cyls_sig: (0, 0, 0, AtomRadiusStyle::BallAndStick, usize::MAX, false, 0, u16::MAX),
            surfaces: Vec::new(),
            surfaces_sig: (0, usize::MAX, 0),
        }
    }

    pub(crate) fn update_camera_and_lights(
        &self,
        queue: &wgpu::Queue,
        frame: &SceneFrame<'_>,
        scene_is_linear: bool,
        swapchain_is_srgb: bool,
        hdr_out: bool,
        sample_index: u32,
    ) -> (ShadowCameraUniform, bool) {
        let cam_u = CameraUniform::from_camera(
            frame.camera,
            scene_is_linear,
            swapchain_is_srgb,
            frame.ui_scale,
            sample_index,
        );
        queue.write_buffer(&self.camera_buf, 0, as_bytes(&cam_u));
        let (light_u, shadow_u, use_shadows) = build_light_and_shadow(&frame.look, frame.camera, hdr_out);
        queue.write_buffer(&self.light_buf, 0, as_bytes(&light_u));
        (shadow_u, use_shadows)
    }

    /// Synchronize persistent GPU vertex/instance buffers only when revisions change.
    pub(crate) fn sync_from_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &SceneFrame<'_>,
    ) {
        // 1. Atoms (re-uploaded only when geometry/style revision, atom style, or material changes)
        let atom_mat_idx = frame.look.atom_material.index();
        let atom_sig = (
            frame.revs.geometry,
            frame.revs.style,
            frame.atom_style,
            frame.atoms.len(),
            atom_mat_idx,
            frame.look.metal_elements_auto,
        );
        if self.atoms_sig != atom_sig {
            let outlined = frame.atom_style != AtomRadiusStyle::Stick;
            let stick_flag = if frame.atom_style == AtomRadiusStyle::Stick { 4u32 } else { 0u32 };
            let mut data = Vec::with_capacity(frame.atoms.len());
            for a in frame.atoms {
                if !a.visible {
                    continue;
                }
                let radius = match frame.atom_style {
                    AtomRadiusStyle::BallAndStick => a.cov * 0.4,
                    AtomRadiusStyle::Sphere => a.vdw,
                    AtomRadiusStyle::Stick => 0.08,
                };
                let mut flags = stick_flag | (((a.material_id as u32) & 63) << 8);
                if a.picked {
                    flags |= 1;
                }
                if outlined {
                    flags |= 2;
                }
                data.push(AtomGpu {
                    pos: a.pos,
                    radius,
                    color: unpack_rgb(a.color),
                    flags,
                });
            }
            self.atom_count = data.len() as u32;
            self.atom_buf = upload_vertex_slice(device, queue, self.atom_buf.take(), &data, "CMDView Atoms");
            self.atoms_sig = atom_sig;
        }

        // 2. Bonds + vibration arrows + unit cell edges (unified cylinder impostor stream)
        let extra_sig = hash_cell_and_arrows(frame);
        let bond_mat_idx = frame.look.bond_material.index();
        let bond_mat_bits = ((bond_mat_idx as u32) & 63) << 8;
        let cyl_sig = (
            frame.revs.geometry,
            frame.revs.topology,
            frame.revs.style,
            frame.atom_style,
            frame.bonds.len(),
            frame.cell_corners.is_some(),
            extra_sig,
            bond_mat_idx,
        );
        if self.cyls_sig != cyl_sig {
            let mut cyls = Vec::with_capacity(frame.bonds.len() + 32);
            if frame.atom_style != AtomRadiusStyle::Sphere {
                for b in frame.bonds {
                    let (ia, ib) = (b.a as usize, b.b as usize);
                    if ia >= frame.atoms.len() || ib >= frame.atoms.len() {
                        continue;
                    }
                    let (aa, ab) = (&frame.atoms[ia], &frame.atoms[ib]);
                    if !aa.visible || !ab.visible {
                        continue;
                    }
                    if b.max_pbc_dist > 0.0 && len(sub(aa.pos, ab.pos)) > b.max_pbc_dist {
                        continue;
                    }
                    let mut push = |off: f32, width: f32, flags: u32| {
                        cyls.push(CylinderGpu {
                            a_pos: aa.pos,
                            radius: width * 0.5,
                            b_pos: ab.pos,
                            off_world: off,
                            side: b.side,
                            flags: flags | bond_mat_bits,
                            color_a: aa.color,
                            color_b: ab.color,
                            min_px_w: 1.0,
                            _pad: 0.0,
                        });
                    };
                    match b.kind {
                        BondKind::Dative => push(0.0, 0.11, 1),
                        BondKind::Aromatic => {
                            push(0.0, 0.13, 0);
                            push(0.2, 0.06, 2);
                        }
                        BondKind::Solid(2) => {
                            push(-0.1, 0.085, 0);
                            push(0.1, 0.085, 0);
                        }
                        BondKind::Solid(3) => {
                            push(-0.15, 0.075, 0);
                            push(0.0, 0.075, 0);
                            push(0.15, 0.075, 0);
                        }
                        BondKind::Solid(_) => push(0.0, 0.16, 0),
                    }
                }
            }

            // Vibration displacement arrows (3D shaft + tapered 3D cone arrowhead)
            if let Some(arrows) = frame.arrows {
                for (i, d) in arrows.disp.iter().enumerate() {
                    if i >= frame.atoms.len() || !frame.atoms[i].visible {
                        continue;
                    }
                    let mag = len(*d);
                    if mag < 0.08 {
                        continue;
                    }
                    let start = frame.atoms[i].pos;
                    let vec_w = [d[0] * arrows.scale, d[1] * arrows.scale, d[2] * arrows.scale];
                    let total_l = len(vec_w).max(1e-4);
                    let head_l = 0.24_f32.min(total_l * 0.45);
                    let shaft_frac = ((total_l - head_l) / total_l).max(0.0);
                    let neck = [
                        start[0] + vec_w[0] * shaft_frac,
                        start[1] + vec_w[1] * shaft_frac,
                        start[2] + vec_w[2] * shaft_frac,
                    ];
                    let tip = [start[0] + vec_w[0], start[1] + vec_w[1], start[2] + vec_w[2]];
                    cyls.push(CylinderGpu {
                        a_pos: start,
                        radius: 0.0375,
                        b_pos: neck,
                        off_world: 0.0,
                        side: [0.0, 1.0, 0.0],
                        flags: 0,
                        color_a: arrows.color,
                        color_b: arrows.color,
                        min_px_w: 1.8,
                        _pad: 0.0,
                    });
                    // 3D cone arrowhead (bit 5 = cone taper from radius at a_pos to 0 at b_pos)
                    cyls.push(CylinderGpu {
                        a_pos: neck,
                        radius: 0.105,
                        b_pos: tip,
                        off_world: 0.0,
                        side: [0.0, 1.0, 0.0],
                        flags: 1 << 5,
                        color_a: arrows.color,
                        color_b: arrows.color,
                        min_px_w: 3.0,
                        _pad: 0.0,
                    });
                }
            }

            // Unit cell 12 edges (pixel-width flat depth-tested cylinders)
            if let Some(corners) = frame.cell_corners {
                const EDGES: [(usize, usize); 12] = [
                    (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
                    (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
                ];
                for (a, b) in EDGES {
                    cyls.push(CylinderGpu {
                        a_pos: corners[a],
                        radius: 0.75, // half of 1.5 px (bit 3 = screen-space px)
                        b_pos: corners[b],
                        off_world: 0.0,
                        side: [0.0, 1.0, 0.0],
                        flags: (1 << 3) | (1 << 4),
                        color_a: 0x64748b,
                        color_b: 0x64748b,
                        min_px_w: 1.2,
                        _pad: 0.0,
                    });
                }
            }

            self.cyl_count = cyls.len() as u32;
            self.cyl_buf = upload_vertex_slice(device, queue, self.cyl_buf.take(), &cyls, "CMDView Cylinders");
            self.cyls_sig = cyl_sig;
        }

        // 3. Volumetric surfaces (re-uploaded only when surface rev or appearance/colors change)
        let surf_hash = hash_surface_draws(frame);
        let surf_sig = (frame.revs.surfaces, frame.surfaces.len(), surf_hash);
        if self.surfaces_sig != surf_sig {
            self.surfaces.clear();
            for sd in frame.surfaces {
                if sd.pos.is_empty() && sd.tri.is_empty() {
                    continue;
                }
                let per_vert = sd.colors.len() == sd.pos.len();
                let uniform_col = sd.colors.first().copied().unwrap_or(0x2563eb);
                let mut verts = Vec::with_capacity(sd.pos.len());
                for (vi, (&p, &n)) in sd.pos.iter().zip(sd.nrm).enumerate() {
                    verts.push(SurfaceVertexGpu {
                        pos: p,
                        _pad0: 0.0,
                        nrm: n,
                        color_rgb: if per_vert { sd.colors[vi] } else { uniform_col },
                    });
                }
                let mut tri_idx = Vec::with_capacity(sd.tri.len() * 3);
                for &[i0, i1, i2] in sd.tri {
                    tri_idx.push(i0);
                    tri_idx.push(i1);
                    tri_idx.push(i2);
                }
                let wire_idx = build_quad_wireframe_indices(sd.tri);

                let vbuf = create_filled_buffer(
                    device,
                    queue,
                    slice_as_bytes(&verts),
                    wgpu::BufferUsages::VERTEX,
                    "CMDView Surface Vertices",
                );
                let ibuf = create_filled_buffer(
                    device,
                    queue,
                    slice_as_bytes(&tri_idx),
                    wgpu::BufferUsages::INDEX,
                    "CMDView Surface Indices",
                );
                let wire_ibuf = create_filled_buffer(
                    device,
                    queue,
                    slice_as_bytes(&wire_idx),
                    wgpu::BufferUsages::INDEX,
                    "CMDView Surface Wire Indices",
                );

                let dot_buf = if sd.dots {
                    let dots: Vec<AtomGpu> = verts
                        .iter()
                        .map(|v| AtomGpu {
                            pos: v.pos,
                            radius: 0.035,
                            color: unpack_rgb(v.color_rgb),
                            flags: 8, // dot mode (min pixel radius)
                        })
                        .collect();
                    upload_vertex_slice(device, queue, None, &dots, "CMDView Surface Dots")
                } else {
                    None
                };

                self.surfaces.push(GpuSurfaceMesh {
                    vbuf,
                    ibuf,
                    wire_ibuf,
                    dot_buf,
                    tri_index_count: tri_idx.len() as u32,
                    wire_index_count: wire_idx.len() as u32,
                    vert_count: verts.len() as u32,
                    material: sd.material,
                    outline: sd.outline,
                    wireframe: sd.wireframe,
                    dots: sd.dots,
                });
            }
            self.surfaces_sig = surf_sig;
        }
    }
}

/// Extract clean quad-perimeter wireframe edges (skipping interior quad diagonals, matching `mesh_raster.rs`).
pub(crate) fn build_quad_wireframe_indices(tris: &[[u32; 3]]) -> Vec<u32> {
    let mut out = Vec::with_capacity(tris.len() * 4);
    let mut push_edge = |a: u32, b: u32| {
        out.push(a);
        out.push(b);
    };
    let mut idx = 0;
    while idx + 1 < tris.len() {
        let t0 = tris[idx];
        let t1 = tris[idx + 1];
        if t0[0] == t1[0] && t0[2] == t1[1] {
            push_edge(t0[0], t0[1]);
            push_edge(t0[1], t0[2]);
            push_edge(t1[1], t1[2]);
            push_edge(t1[2], t1[0]);
            idx += 2;
        } else if t0[1] == t1[0] && t0[2] == t1[2] {
            push_edge(t0[0], t0[1]);
            push_edge(t1[0], t1[1]);
            push_edge(t1[1], t1[2]);
            push_edge(t0[2], t0[0]);
            idx += 2;
        } else {
            push_edge(t0[0], t0[1]);
            push_edge(t0[1], t0[2]);
            push_edge(t0[2], t0[0]);
            idx += 1;
        }
    }
    if idx < tris.len() {
        let t = tris[idx];
        push_edge(t[0], t[1]);
        push_edge(t[1], t[2]);
        push_edge(t[2], t[0]);
    }
    out
}

#[inline]
pub(crate) fn unpack_rgb(c: u32) -> [f32; 3] {
    [
        ((c >> 16) & 255) as f32 / 255.0,
        ((c >> 8) & 255) as f32 / 255.0,
        (c & 255) as f32 / 255.0,
    ]
}

fn upload_vertex_slice<T: PodBytes>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    existing: Option<wgpu::Buffer>,
    data: &[T],
    label: &str,
) -> Option<wgpu::Buffer> {
    if data.is_empty() {
        return None;
    }
    let bytes = slice_as_bytes(data);
    let size = (bytes.len() as u64).max(16);
    if let Some(buf) = existing {
        if buf.size() >= size {
            queue.write_buffer(&buf, 0, bytes);
            return Some(buf);
        }
    }
    let alloc_size = size.next_power_of_two().max(256);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: alloc_size,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buf, 0, bytes);
    Some(buf)
}

fn create_filled_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
    label: &str,
) -> wgpu::Buffer {
    let size = (bytes.len() as u64).max(16);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buf, 0, bytes);
    }
    buf
}

fn fnv_mix(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x100000001b3)
}

fn hash_cell_and_arrows(frame: &SceneFrame<'_>) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    if let Some(c) = frame.cell_corners {
        for p in c {
            for v in p {
                h = fnv_mix(h, v.to_bits() as u64);
            }
        }
    }
    if let Some(arr) = frame.arrows {
        h = fnv_mix(h, arr.color as u64);
        h = fnv_mix(h, arr.scale.to_bits() as u64);
        h = fnv_mix(h, arr.disp.len() as u64);
        if let Some(first) = arr.disp.first() {
            h = fnv_mix(h, first[0].to_bits() as u64);
        }
    }
    h
}

fn hash_surface_draws(frame: &SceneFrame<'_>) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for sd in frame.surfaces {
        h = fnv_mix(h, sd.pos.len() as u64);
        h = fnv_mix(h, sd.tri.len() as u64);
        h = fnv_mix(h, sd.colors.len() as u64);
        if let Some(&c0) = sd.colors.first() {
            h = fnv_mix(h, c0 as u64);
        }
        if let Some(&cl) = sd.colors.last() {
            h = fnv_mix(h, cl as u64);
        }
        h = fnv_mix(h, sd.material.opacity.to_bits() as u64);
        h = fnv_mix(h, sd.material.ambient.to_bits() as u64);
        h = fnv_mix(h, sd.material.diffuse.to_bits() as u64);
        h = fnv_mix(h, sd.material.specular.to_bits() as u64);
        h = fnv_mix(h, sd.material.shininess.to_bits() as u64);
        h = fnv_mix(h, sd.material.rim_strength.to_bits() as u64);
        h = fnv_mix(h, sd.material.cel_bands as u64);
        if let Some(p0) = sd.pos.first() {
            h = fnv_mix(h, p0[0].to_bits() as u64);
            h = fnv_mix(h, p0[1].to_bits() as u64);
            h = fnv_mix(h, p0[2].to_bits() as u64);
        }
        if let Some(pl) = sd.pos.last() {
            h = fnv_mix(h, pl[0].to_bits() as u64);
            h = fnv_mix(h, pl[1].to_bits() as u64);
            h = fnv_mix(h, pl[2].to_bits() as u64);
        }
        h = fnv_mix(h, u64::from(sd.material.flat_shading));
        h = fnv_mix(h, u64::from(sd.material.all_layers));
        h = fnv_mix(h, u64::from(sd.material.mesh_overlay));
        h = fnv_mix(h, u64::from(sd.wireframe));
        h = fnv_mix(h, u64::from(sd.dots));
        h = fnv_mix(h, u64::from(sd.outline.enabled));
        h = fnv_mix(h, sd.outline.width_px.to_bits() as u64);
        h = fnv_mix(h, sd.outline.color as u64);
    }
    h
}

/// Fingerprint of every 3D scene input rendered into `hdr_accum_view` so progressive AA
/// automatically resets if a non-zero `sample_index` arrives after any scene mutation.
pub(super) fn accum_frame_signature(
    w: u32,
    h: u32,
    swapchain_is_srgb: bool,
    frame: &SceneFrame<'_>,
) -> u64 {
    use crate::render::camera::Projection;

    let mut sig = 0xcbf29ce484222325u64;
    sig = fnv_mix(sig, w as u64);
    sig = fnv_mix(sig, h as u64);
    sig = fnv_mix(sig, u64::from(swapchain_is_srgb));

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
    sig = fnv_mix(sig, frame.bonds.len() as u64);
    sig = fnv_mix(sig, frame.surfaces.len() as u64);
    sig = fnv_mix(sig, u64::from(frame.cell_corners.is_some()));
    sig = fnv_mix(sig, hash_cell_and_arrows(frame));
    sig = fnv_mix(sig, u64::from(frame.labels.is_some()));
    sig = fnv_mix(sig, frame.ui_scale.to_bits() as u64);
    sig = fnv_mix(sig, hash_surface_draws(frame));

    match &frame.iso_preview {
        None => sig = fnv_mix(sig, 0),
        Some(spec) => {
            sig = fnv_mix(sig, 1);
            sig = fnv_mix(sig, spec.grid as *const _ as usize as u64);
            sig = fnv_mix(sig, spec.grid.dims[0] as u64);
            sig = fnv_mix(sig, spec.grid.dims[1] as u64);
            sig = fnv_mix(sig, spec.grid.dims[2] as u64);
            for v in spec.mol_origin_ang {
                sig = fnv_mix(sig, v.to_bits() as u64);
            }
            sig = fnv_mix(sig, spec.iso.to_bits() as u64);
            sig = fnv_mix(sig, spec.lobe_mode as u64);
            sig = fnv_mix(sig, spec.pos_color as u64);
            sig = fnv_mix(sig, spec.neg_color as u64);
            sig = fnv_mix(sig, spec.opacity.to_bits() as u64);
            sig = fnv_mix(sig, spec.ambient.to_bits() as u64);
            sig = fnv_mix(sig, spec.diffuse.to_bits() as u64);
            sig = fnv_mix(sig, spec.specular.to_bits() as u64);
            sig = fnv_mix(sig, spec.shininess.to_bits() as u64);
            sig = fnv_mix(sig, spec.rim_strength.to_bits() as u64);
        }
    }

    let look = frame.look;
    sig = fnv_mix(sig, look.atom_material.index() as u64);
    sig = fnv_mix(sig, look.bond_material.index() as u64);
    sig = fnv_mix(sig, u64::from(look.metal_elements_auto));
    sig = fnv_mix(sig, look.light_preset as u64);
    sig = fnv_mix(sig, look.key_azimuth_deg.to_bits() as u64);
    sig = fnv_mix(sig, look.key_elevation_deg.to_bits() as u64);
    sig = fnv_mix(sig, look.key_intensity.to_bits() as u64);
    sig = fnv_mix(sig, look.shadow_softness.to_bits() as u64);
    sig = fnv_mix(sig, look.quality.shadow_map_size() as u64);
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
