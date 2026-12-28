//! Writer for ASCII `.cube` volumetric scalar grid files.

use crate::chem::elements;
use crate::chem::grid::{ScalarGrid, ANG_TO_BOHR};
use crate::chem::Atom;
use std::fmt::Write as _;
use std::path::Path;

pub(crate) fn save_cube(
    path: &Path,
    atoms: &[Atom],
    origin_ang: [f32; 3],
    grid: &ScalarGrid,
) -> Result<(), String> {
    if let Some(ext) = path
        .extension()
        .and_then(|e| e.to_str())
        .filter(|e| !e.is_empty())
    {
        let low = ext.to_ascii_lowercase();
        if !matches!(low.as_str(), "cube" | "cub") {
            return Err(format!(
                "Unsupported volumetric export format '.{low}' (supported: .cube, .cub)"
            ));
        }
    }
    let text = format_cube(atoms, origin_ang, grid);
    std::fs::write(path, text).map_err(|e| format!("Failed to write cube: {e}"))
}

pub(crate) fn format_cube(atoms: &[Atom], origin_ang: [f32; 3], grid: &ScalarGrid) -> String {
    let [nx, ny, nz] = grid.dims;
    let mut out = String::with_capacity(grid.data.len() * 14 + atoms.len() * 64 + 256);
    let _ = writeln!(out, "CMDView Volumetric Cube");
    let _ = writeln!(out, "{} ({})", grid.label, grid.kind.label());
    let _ = writeln!(
        out,
        "{:5} {:12.6} {:12.6} {:12.6}",
        atoms.len(),
        grid.origin[0],
        grid.origin[1],
        grid.origin[2]
    );
    for a in 0..3 {
        let _ = writeln!(
            out,
            "{:5} {:12.6} {:12.6} {:12.6}",
            grid.dims[a], grid.axes[a][0], grid.axes[a][1], grid.axes[a][2]
        );
    }
    for atom in atoms {
        let z = symbol_to_z(&atom.s);
        let x = (atom.p[0] as f64 + origin_ang[0] as f64) * ANG_TO_BOHR;
        let y = (atom.p[1] as f64 + origin_ang[1] as f64) * ANG_TO_BOHR;
        let zc = (atom.p[2] as f64 + origin_ang[2] as f64) * ANG_TO_BOHR;
        let _ = writeln!(out, "{:5} {:12.6} {:12.6} {:12.6} {:12.6}", z, z as f64, x, y, zc);
    }
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let v = grid.value(i, j, k);
                let _ = write!(out, " {:12.5E}", v);
                if k % 6 == 5 || k + 1 == nz {
                    out.push('\n');
                }
            }
        }
    }
    out
}

fn symbol_to_z(sym: &str) -> usize {
    elements::TABLE
        .iter()
        .position(|(s, _, _, _)| s.eq_ignore_ascii_case(sym))
        .map_or(0, |i| i + 1)
}
