//! Isosurface extraction (Surface Nets), surface meshes, colormaps, and appearance presets.

pub(crate) mod colormap;
pub(crate) mod extract;
pub(crate) mod mesh;
pub(crate) mod style;

pub(crate) use colormap::ColormapKind;
#[cfg(test)]
pub(crate) use extract::extract_surface_meshes;
pub(crate) use extract::{extract_surface_meshes_cancelable, sample_mapped_field};
pub(crate) use mesh::{Surface, SurfaceMesh};
pub(crate) use style::{
    Appearance, DisplayUnits, LobeMode, SurfacePreset, TransparencyMode, LOBE_PALETTES,
    SWATCH_COLORS,
};
