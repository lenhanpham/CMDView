//! Surface mesh and active surface descriptor types.

use crate::surface::Appearance;

/// Extracted triangle mesh for a single isosurface lobe (`sign = +1` or `-1`).
/// Positions are stored in centered world Angstroms (same space as `Molecule.atoms`).
#[derive(Clone, Debug, Default)]
pub(crate) struct SurfaceMesh {
    pub(crate) pos: Vec<[f32; 3]>,
    pub(crate) nrm: Vec<[f32; 3]>,
    /// Optional mapped scalar value at each vertex (in atomic units / field native units).
    pub(crate) val: Vec<f32>,
    pub(crate) tri: Vec<[u32; 3]>,
    pub(crate) sign: i8,
}

impl SurfaceMesh {
    pub(crate) fn is_empty(&self) -> bool {
        self.tri.is_empty() && self.pos.is_empty()
    }
}

/// A configured volumetric isosurface bound to a field in `FieldState`.
#[derive(Clone, Debug)]
pub(crate) struct Surface {
    #[allow(dead_code)]
    pub(crate) id: usize,
    pub(crate) build_gen: u64,
    pub(crate) field_idx: usize,
    pub(crate) iso: f32,
    pub(crate) meshes: Vec<SurfaceMesh>,
    pub(crate) mapped_field: Option<usize>,
    /// True when vertex values were computed directly from the loaded wavefunction's ESP.
    pub(crate) mapped_computed_esp: bool,
    /// True when previously computed vertex ESP was cleared by a rebuild while no compute device was ready.
    pub(crate) esp_stale: bool,
    pub(crate) appearance: Appearance,
    pub(crate) visible: bool,
}

impl Surface {
    pub(crate) fn is_mapped(&self) -> bool {
        self.mapped_field.is_some() || self.mapped_computed_esp
    }

    pub(crate) fn total_triangles(&self) -> usize {
        self.meshes.iter().map(|m| m.tri.len()).sum()
    }

    /// Min and max of mapped scalar values across all lobes, if mapped.
    #[cfg(test)]
    pub(crate) fn mapped_value_range(&self) -> Option<(f32, f32)> {
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for m in &self.meshes {
            for &v in &m.val {
                if v.is_finite() {
                    if v < mn {
                        mn = v;
                    }
                    if v > mx {
                        mx = v;
                    }
                }
            }
        }
        (mn.is_finite() && mx.is_finite()).then_some((mn, mx))
    }
}
