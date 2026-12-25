//! Backend-agnostic 3D scene description (`SceneFrame`) and buffer revision counters.

use super::camera::Camera;
use super::material::RenderSettings;
use super::mesh_raster::{MeshMaterial, OutlineSpec};
use crate::chem::ScalarGrid;

/// Monotonic generation counters allowing GPU backends to re-upload only modified buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SceneRevisions {
    pub(crate) geometry: u64,
    pub(crate) topology: u64,
    pub(crate) style: u64,
    pub(crate) labels: u64,
    pub(crate) surfaces: u64,
}

/// World-space atom instance shared by CPU and GPU renderers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AtomInstance {
    pub(crate) pos: [f32; 3],
    pub(crate) color: u32,
    pub(crate) cov: f32,
    pub(crate) vdw: f32,
    pub(crate) text_color: u32,
    pub(crate) is_h: bool,
    pub(crate) visible: bool,
    pub(crate) picked: bool,
    #[allow(dead_code)]
    pub(crate) material_id: u16,
}

/// Molecular style governing atom sphere radius and outline behavior.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AtomRadiusStyle {
    BallAndStick,
    Sphere,
    Stick,
}

/// Bond rendering topology style.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BondKind {
    Solid(u8),
    Dative,
    Aromatic,
}

/// World-space bond descriptor referencing atom indices so motion updates need not rebuild bonds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BondInstance {
    pub(crate) a: u32,
    pub(crate) b: u32,
    pub(crate) side: [f32; 3],
    pub(crate) kind: BondKind,
    /// Non-zero when periodic boundary bond clipping is enabled (`max_d` in Angstroms).
    pub(crate) max_pbc_dist: f32,
}

/// Vibrational displacement arrow descriptors.
#[derive(Clone, Copy)]
pub(crate) struct ArrowSet<'a> {
    pub(crate) disp: &'a [[f32; 3]],
    pub(crate) color: u32,
    pub(crate) scale: f32,
}

/// Cached atom label strings (indexed by atom index; empty string skips label).
#[derive(Clone, Copy)]
pub(crate) struct LabelSet<'a> {
    pub(crate) texts: &'a [String],
}

/// One volumetric isosurface lobe ready for backend rasterization (independent of `surface::Surface`).
pub(crate) struct SurfaceDraw<'a> {
    pub(crate) pos: &'a [[f32; 3]],
    pub(crate) nrm: &'a [[f32; 3]],
    pub(crate) tri: &'a [[u32; 3]],
    /// Either length 1 (uniform color) or length `pos.len()` (per-vertex mapped colors).
    pub(crate) colors: &'a [u32],
    pub(crate) material: MeshMaterial,
    pub(crate) outline: OutlineSpec,
    pub(crate) wireframe: bool,
    pub(crate) dots: bool,
}

/// Live GPU 3D-texture ray-marched isosurface preview active while dragging the Isovalue slider.
#[allow(dead_code)]
pub(crate) struct IsoPreviewSpec<'a> {
    pub(crate) grid: &'a ScalarGrid,
    pub(crate) mol_origin_ang: [f32; 3],
    pub(crate) iso: f32,
    /// `0 = Both`, `1 = Positive`, `2 = Negative`
    pub(crate) lobe_mode: u32,
    pub(crate) pos_color: u32,
    pub(crate) neg_color: u32,
    pub(crate) opacity: f32,
    pub(crate) ambient: f32,
    pub(crate) diffuse: f32,
    pub(crate) specular: f32,
    pub(crate) shininess: f32,
    pub(crate) rim_strength: f32,
}

/// Complete, self-contained description of one 3D frame consumed by both CPU and GPU backends.
pub(crate) struct SceneFrame<'a> {
    pub(crate) camera: Camera,
    pub(crate) atoms: &'a [AtomInstance],
    pub(crate) atom_style: AtomRadiusStyle,
    pub(crate) bonds: &'a [BondInstance],
    pub(crate) arrows: Option<ArrowSet<'a>>,
    pub(crate) cell_corners: Option<[[f32; 3]; 8]>,
    pub(crate) labels: Option<LabelSet<'a>>,
    pub(crate) surfaces: &'a [SurfaceDraw<'a>],
    #[allow(dead_code)]
    pub(crate) iso_preview: Option<IsoPreviewSpec<'a>>,
    pub(crate) show_axes: bool,
    pub(crate) ui_scale: f32,
    #[allow(dead_code)]
    pub(crate) look: &'a RenderSettings,
    #[allow(dead_code)]
    pub(crate) revs: SceneRevisions,
    pub(crate) bands_override: Option<usize>,
}
