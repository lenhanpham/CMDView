//! Xuất tọa độ cấu trúc sang XYZ, MOL, MOL2, CIF, PDB, GRO và VASP POSCAR.

use crate::chem::bonds::Bond;
use crate::chem::Atom;
use crate::io::cell::{cart_to_frac, cell_vectors};
use crate::io::formats::output_format_id;
use std::fmt::Write as _;
use std::path::Path;


pub(crate) fn world_pos(a: &Atom, origin: [f32; 3]) -> [f32; 3] {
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

pub fn format_poscar(atoms: &[Atom], origin: [f32; 3], cell: Option<[f64; 6]>) -> String {
    let mut species: Vec<&str> = Vec::new();
    for a in atoms {
        if !species.contains(&a.s.as_str()) {
            species.push(a.s.as_str());
        }
    }
    let mut grouped: Vec<Vec<[f32; 3]>> = vec![Vec::new(); species.len()];
    for a in atoms {
        if let Some(si) = species.iter().position(|&sp| sp == a.s.as_str()) {
            grouped[si].push(world_pos(a, origin));
        }
    }

    let (va, vb, vc, shift) = if let Some([a, b, c]) = cell.and_then(cell_vectors) {
        (
            [a[0] as f64, a[1] as f64, a[2] as f64],
            [b[0] as f64, b[1] as f64, b[2] as f64],
            [c[0] as f64, c[1] as f64, c[2] as f64],
            [0.0f64; 3],
        )
    } else {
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
        let box_l = [0, 1, 2].map(|k| ((max[k] - min[k]) + 10.0).max(10.0) as f64);
        (
            [box_l[0], 0.0, 0.0],
            [0.0, box_l[1], 0.0],
            [0.0, 0.0, box_l[2]],
            [5.0 - min[0] as f64, 5.0 - min[1] as f64, 5.0 - min[2] as f64],
        )
    };

    let mut s = String::from("Exported by CMDView\n   1.00000000000000\n");
    for v in [va, vb, vc] {
        let _ = writeln!(s, "  {:20.16}  {:20.16}  {:20.16}", v[0], v[1], v[2]);
    }
    for sp in &species {
        let _ = write!(s, "  {sp:>4}");
    }
    s.push('\n');
    for grp in &grouped {
        let _ = write!(s, "  {:>4}", grp.len());
    }
    s.push_str("\nDirect\n");
    for grp in &grouped {
        for p in grp {
            let cart = [p[0] as f64 + shift[0], p[1] as f64 + shift[1], p[2] as f64 + shift[2]];
            let f = cart_to_frac(va, vb, vc, cart).unwrap_or([0.0; 3]);
            let _ = writeln!(s, "  {:18.14}  {:18.14}  {:18.14}", f[0], f[1], f[2]);
        }
    }
    s
}

fn atomic_number(sym: &str) -> usize {
    crate::chem::elements::TABLE
        .iter()
        .position(|e| e.0.eq_ignore_ascii_case(sym))
        .map_or(0, |i| i + 1)
}

pub fn format_gaussian_input(
    atoms: &[Atom],
    origin: [f32; 3],
    cell: Option<[f64; 6]>,
    stem: &str,
) -> String {
    let chk_stem = if stem.trim().is_empty() {
        "structure"
    } else {
        stem.trim()
    };
    let total_electrons: usize = atoms.iter().map(|a| atomic_number(&a.s)).sum();
    let mult = if total_electrons.is_multiple_of(2) { 1 } else { 2 };
    let mut s = format!(
        "%chk={chk_stem}.chk\n# opt freq wb97xd/6-31G(d)\n\nOPT + Freq\n\n0 {mult}\n"
    );
    for a in atoms {
        let p = world_pos(a, origin);
        let _ = writeln!(s, "{:<4} {:14.8} {:14.8} {:14.8}", a.s, p[0], p[1], p[2]);
    }
    if let Some([va, vb, vc]) = cell.and_then(cell_vectors) {
        for v in [va, vb, vc] {
            let _ = writeln!(s, "Tv   {:14.8} {:14.8} {:14.8}", v[0], v[1], v[2]);
        }
    }
    s.push('\n');
    s
}

pub(crate) fn is_gaussian_input_path(path: &Path) -> bool {
    matches!(output_format_id(path).as_str(), "com" | "gjf" | "inp" | "gau")
}

pub(crate) fn save_gaussian_with_template(
    path: &Path,
    atoms: &[Atom],
    origin: [f32; 3],
    cell: Option<[f64; 6]>,
    template: Option<&str>,
) -> Result<String, String> {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("structure");
    let content = if path.exists() {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Failed to read existing Gaussian input: {e}"))?;
        let existing = String::from_utf8_lossy(&bytes);
        crate::io::formats::gaussian_input::replace_coordinates(&existing, atoms, origin).ok_or_else(
            || {
                "Cannot replace coordinates in existing Gaussian input (unsupported non-Cartesian block); use Save As to a new file".to_string()
            },
        )?
    } else if let Some(tpl) = template {
        crate::io::formats::gaussian_input::replace_coordinates(tpl, atoms, origin)
            .unwrap_or_else(|| format_gaussian_input(atoms, origin, cell, stem))
    } else {
        format_gaussian_input(atoms, origin, cell, stem)
    };
    atomic_write(path, content.as_bytes())?;
    Ok(content)
}

pub fn save_structure(
    path: &Path,
    atoms: &[Atom],
    bonds: &[Bond],
    origin: [f32; 3],
    cell: Option<[f64; 6]>,
) -> Result<(), String> {
    let id = output_format_id(path);
    if matches!(id.as_str(), "com" | "gjf" | "inp" | "gau") {
        return save_gaussian_with_template(path, atoms, origin, cell, None).map(|_| ());
    }
    if matches!(id.as_str(), "molden" | "molf" | "mold") {
        return super::wavefunction::save_molden(path, atoms, origin, cell, None, None).map(|_| ());
    }
    if matches!(id.as_str(), "fchk" | "fch") {
        return super::wavefunction::save_fchk(path, atoms, origin, cell, None);
    }
    let content = match id.as_str() {
        "xyz" => format_xyz(atoms, origin),
        "mol" | "sdf" => format_mol(atoms, bonds, origin),
        "mol2" => format_mol2(atoms, bonds, origin),
        "cif" | "mmcif" => format_cif(atoms, origin),
        "pdb" | "ent" => format_pdb(atoms, bonds, origin),
        "gro" => format_gro(atoms, origin, cell),
        "poscar" | "contcar" | "vasp" => format_poscar(atoms, origin, cell),
        _ if path.extension().is_none() => format_xyz(atoms, origin),
        "chk" => {
            return Err(
                "Cannot export binary checkpoint (.chk): save as Formatted Checkpoint (.fchk or .fch) instead"
                    .into(),
            );
        }
        other => {
            return Err(format!(
                "Unsupported coordinate format '.{other}' (supported: .xyz, .mol, .sdf, .mol2, .cif, .mmcif, .pdb, .ent, .gro, .vasp, POSCAR, CONTCAR, .com, .gjf, .inp, .gau, .fchk, .fch, .molden, .molf, .mold, .molden.input, .molden.inp)"
            ));
        }
    };
    atomic_write(path, content.as_bytes())
}

pub(crate) fn atomic_write(path: &Path, data: &[u8]) -> Result<(), String> {
    atomic_write_with(path, |f| std::io::Write::write_all(f, data))
}

pub(crate) fn atomic_write_with<W>(path: &Path, write_fn: W) -> Result<(), String>
where
    W: FnOnce(&mut std::fs::File) -> std::io::Result<()>,
{
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let target = if std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    } else {
        path.to_path_buf()
    };
    let dir = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let base = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("structure");
    let pid = std::process::id();

    let mut opened = None;
    let mut last_err = None;
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".cmdview_tmp_{base}_{pid}_{seq}"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => {
                opened = Some((candidate, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                last_err = Some(e);
            }
            Err(e) => return Err(format!("Failed to write file: {e}")),
        }
    }
    let Some((tmp_path, mut tmp_file)) = opened else {
        let msg = last_err
            .map(|e| e.to_string())
            .unwrap_or_else(|| "could not allocate temporary file".into());
        return Err(format!("Failed to write file: {msg}"));
    };

    #[cfg(unix)]
    if let Ok(meta) = std::fs::metadata(&target) {
        let _ = tmp_file.set_permissions(meta.permissions());
    }

    let write_res = (|| -> std::io::Result<()> {
        write_fn(&mut tmp_file)?;
        tmp_file.flush()?;
        tmp_file.sync_all()
    })();
    drop(tmp_file);

    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("Failed to write file: {e}"));
    }

    if let Err(e) = std::fs::rename(&tmp_path, &target) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("Failed to write file: {e}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn atomic_write_leaves_existing_file_intact_on_mid_write_failure() {
        let tmp = std::env::temp_dir().join(format!("cmdview_atomic_write_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let target = tmp.join("original.xyz");
        let orig = "2\noriginal intact payload\nC 0.00000000 0.00000000 0.00000000\nO 1.21000000 0.00000000 0.00000000\n"
            .repeat(8);
        std::fs::write(&target, &orig).unwrap();

        let res = atomic_write_with(&target, |f| {
            f.write_all(b"partial truncated prefix")?;
            Err(std::io::Error::other("simulated disk quota exceeded"))
        });
        assert!(res.is_err(), "mid-write error must propagate Err");
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            orig,
            "failed write must leave previous file completely intact"
        );
        let entries: Vec<_> = std::fs::read_dir(&tmp)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["original.xyz".to_string()], "temp files must be cleaned up");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}


