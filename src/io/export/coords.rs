//! Xuất tọa độ cấu trúc sang XYZ, MOL, MOL2, CIF, PDB và GRO.

use crate::chem::bonds::Bond;
use crate::chem::Atom;
use crate::io::cell::cell_vectors;
use std::fmt::Write as _;
use std::path::Path;


fn world_pos(a: &Atom, origin: [f32; 3]) -> [f32; 3] {
    [a.p[0] + origin[0], a.p[1] + origin[1], a.p[2] + origin[2]]
}

pub fn format_xyz(atoms: &[Atom], origin: [f32; 3]) -> String {
    let mut s = format!("{}\nExported by CMDView\n", atoms.len());
    for a in atoms {
        let p = world_pos(a, origin);
        let _ = writeln!(s, "{:<4} {:14.8} {:14.8} {:14.8}", a.s, p[0], p[1], p[2]);
    }
    s
}

pub fn format_mol(atoms: &[Atom], bonds: &[Bond], origin: [f32; 3]) -> String {
    let mut s = String::from("CMDView\n  CMDView\n\n");
    if atoms.len() <= 999 && bonds.len() <= 999 {
        let _ = writeln!(s, "{:3}{:3}  0  0  0  0  0  0  0  0999 V2000", atoms.len(), bonds.len());
        for a in atoms {
            let p = world_pos(a, origin);
            let _ = writeln!(
                s,
                "{:10.4}{:10.4}{:10.4} {:<3} 0  0  0  0  0  0  0  0  0  0  0  0",
                p[0], p[1], p[2], a.s
            );
        }
        for b in bonds {
            let order = if b.aromatic { 4 } else { b.order.clamp(1, 3) };
            let _ = writeln!(s, "{:3}{:3}{:3}  0  0  0  0", b.a + 1, b.b + 1, order);
        }
        s.push_str("M  END\n");
    } else {
        s.push_str("  0  0  0  0  0  0  0  0  0  0999 V3000\n");
        s.push_str("M  V30 BEGIN CTAB\n");
        let _ = writeln!(s, "M  V30 COUNTS {} {} 0 0 0", atoms.len(), bonds.len());
        s.push_str("M  V30 BEGIN ATOM\n");
        for (i, a) in atoms.iter().enumerate() {
            let p = world_pos(a, origin);
            let _ = writeln!(s, "M  V30 {} {} {:.4} {:.4} {:.4} 0", i + 1, a.s, p[0], p[1], p[2]);
        }
        s.push_str("M  V30 END ATOM\nM  V30 BEGIN BOND\n");
        for (i, b) in bonds.iter().enumerate() {
            let order = if b.aromatic { 4 } else { b.order.clamp(1, 3) };
            let _ = writeln!(s, "M  V30 {} {} {} {}", i + 1, order, b.a + 1, b.b + 1);
        }
        s.push_str("M  V30 END BOND\nM  V30 END CTAB\nM  END\n");
    }
    s
}

pub fn format_mol2(atoms: &[Atom], bonds: &[Bond], origin: [f32; 3]) -> String {
    let mut s = format!(
        "@<TRIPOS>MOLECULE\nCMDView\n {} {} 0 0 0\nSMALL\nNO_CHARGES\n\n@<TRIPOS>ATOM\n",
        atoms.len(),
        bonds.len()
    );
    for (i, a) in atoms.iter().enumerate() {
        let p = world_pos(a, origin);
        let label = format!("{}{}", a.s, i + 1);
        let _ = writeln!(
            s,
            "{:>7} {:<8} {:10.4} {:10.4} {:10.4} {:<8} 1 MOL1        0.0000",
            i + 1, label, p[0], p[1], p[2], a.s
        );
    }
    s.push_str("@<TRIPOS>BOND\n");
    for (i, b) in bonds.iter().enumerate() {
        let typ = if b.aromatic { "ar" } else if b.order == 2 { "2" } else if b.order == 3 { "3" } else { "1" };
        let _ = writeln!(s, "{:>6} {:>5} {:>5} {}", i + 1, b.a + 1, b.b + 1, typ);
    }
    s
}

pub fn format_cif(atoms: &[Atom], origin: [f32; 3]) -> String {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for a in atoms {
        let p = world_pos(a, origin);
        for k in 0..3 {
            min[k] = min[k].min(p[k]);
            max[k] = max[k].max(p[k]);
        }
    }
    if atoms.is_empty() {
        min = [0.0; 3];
        max = [0.0; 3];
    }
    let cell = [0, 1, 2].map(|k| ((max[k] - min[k]) + 10.0).max(10.0));
    let mut s = format!(
        "data_CMDView\n\
_symmetry_space_group_name_H-M   'P 1'\n\
_cell_length_a                   {:.5}\n\
_cell_length_b                   {:.5}\n\
_cell_length_c                   {:.5}\n\
_cell_angle_alpha                90.00000\n\
_cell_angle_beta                 90.00000\n\
_cell_angle_gamma                90.00000\n\
loop_\n\
_symmetry_equiv_pos_as_xyz\n\
  'x, y, z'\n\
loop_\n\
_atom_site_label\n\
_atom_site_type_symbol\n\
_atom_site_fract_x\n\
_atom_site_fract_y\n\
_atom_site_fract_z\n",
        cell[0], cell[1], cell[2]
    );
    for (i, a) in atoms.iter().enumerate() {
        let p = world_pos(a, origin);
        let f = [0, 1, 2].map(|k| (p[k] - min[k] + 5.0) / cell[k]);
        let label = format!("{}{}", a.s, i + 1);
        let _ = writeln!(s, "  {:<6} {:<4} {:10.6} {:10.6} {:10.6}", label, a.s, f[0], f[1], f[2]);
    }
    s
}

pub fn format_pdb(atoms: &[Atom], bonds: &[Bond], origin: [f32; 3]) -> String {
    let mut s = String::from("REMARK   Exported by CMDView\n");
    for (i, a) in atoms.iter().enumerate() {
        let p = world_pos(a, origin);
        let serial = (i + 1) % 100_000;
        let name = if a.s.len() == 1 { format!(" {:<3}", a.s) } else { format!("{:<4}", &a.s[..a.s.len().min(4)]) };
        let elem = &a.s[..a.s.len().min(2)];
        let _ = writeln!(
            s,
            "HETATM{:>5} {:4} MOL A   1    {:8.3}{:8.3}{:8.3}  1.00  0.00          {:>2}",
            serial, name, p[0], p[1], p[2], elem
        );
    }
    if atoms.len() <= 99_999 {
        let mut adj: Vec<Vec<usize>> = vec![vec![]; atoms.len()];
        for b in bonds {
            adj[b.a].push(b.b + 1);
            adj[b.b].push(b.a + 1);
        }
        for (i, nbrs) in adj.iter().enumerate() {
            for chunk in nbrs.chunks(4) {
                let _ = write!(s, "CONECT{:>5}", i + 1);
                for &j in chunk {
                    let _ = write!(s, "{:>5}", j);
                }
                s.push('\n');
            }
        }
    }
    s.push_str("END\n");
    s
}

pub fn format_gro(atoms: &[Atom], origin: [f32; 3], cell: Option<[f64; 6]>) -> String {
    let mut s = format!("Exported by CMDView\n{:>5}\n", atoms.len());
    for (i, a) in atoms.iter().enumerate() {
        let p = world_pos(a, origin);
        let serial = (i + 1) % 100_000;
        let _ = writeln!(
            s,
            "{:>5}{:<5}{:>5}{:>5}{:8.3}{:8.3}{:8.3}",
            1,
            "MOL",
            &a.s[..a.s.len().min(5)],
            serial,
            p[0] * 0.1,
            p[1] * 0.1,
            p[2] * 0.1
        );
    }
    if let Some([va, vb, vc]) = cell.and_then(cell_vectors) {
        let ortho = vb[0].abs() < 1e-5 && vc[0].abs() < 1e-5 && vc[1].abs() < 1e-5;
        if ortho {
            let _ = writeln!(
                s,
                "{:10.5}{:10.5}{:10.5}",
                va[0] * 0.1,
                vb[1] * 0.1,
                vc[2] * 0.1
            );
        } else {
            let _ = writeln!(
                s,
                "{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}{:10.5}",
                va[0] * 0.1,
                vb[1] * 0.1,
                vc[2] * 0.1,
                va[1] * 0.1,
                va[2] * 0.1,
                vb[0] * 0.1,
                vb[2] * 0.1,
                vc[0] * 0.1,
                vc[1] * 0.1
            );
        }
    } else {
        s.push_str("   0.00000   0.00000   0.00000\n");
    }
    s
}

pub fn save_structure(
    path: &Path,
    atoms: &[Atom],
    bonds: &[Bond],
    origin: [f32; 3],
    cell: Option<[f64; 6]>,
) -> Result<(), String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("xyz").to_lowercase();
    let content = match ext.as_str() {
        "mol" | "sdf" => format_mol(atoms, bonds, origin),
        "mol2" => format_mol2(atoms, bonds, origin),
        "cif" | "mmcif" => format_cif(atoms, origin),
        "pdb" | "ent" => format_pdb(atoms, bonds, origin),
        "gro" => format_gro(atoms, origin, cell),
        _ => format_xyz(atoms, origin),
    };
    std::fs::write(path, content).map_err(|e| format!("Failed to write file: {e}"))
}
