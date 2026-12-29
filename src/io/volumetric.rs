//! Parsers for volumetric scalar grids and wavefunctions (cube/cub, fchk/fch, molden, VASP grids).

pub(crate) mod cube;
pub(crate) mod fchk;
pub(crate) mod gbw;
pub(crate) mod molden;
pub(crate) mod vasp_grid;

use crate::chem::{ScalarGrid, Wavefunction};

/// Loaded volumetric field data returned by a format loader.
pub(crate) enum FieldSource {
    Grids(Vec<ScalarGrid>),
    Wavefunction(Wavefunction),
}
