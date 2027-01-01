//! Parser for formatted checkpoint files (`.fchk`, `.fch`).

use crate::chem::basis::{DensityMatrix, Orbital, Shell, ShellConvention, Spin, Wavefunction};
use crate::chem::elements;
use crate::chem::grid::BOHR_TO_ANG;
use crate::chem::Atom;
use crate::io::formats::Structure;
use crate::io::volumetric::FieldSource;
use std::collections::HashMap;
use std::path::Path;

pub(crate) fn load_fchk_structure(path: &Path) -> Option<Structure> {
    let bytes = std::fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let (wf, cell) = parse_fchk_str_with_cell(&text)?;
    Some(Structure {
        atoms: wf.atoms,
        bonds: Vec::new(),
        cell,
    })
}

pub(crate) fn load_fchk_fields(path: &Path) -> Option<FieldSource> {
    let bytes = std::fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let wf = parse_fchk_str(&text)?;
    Some(FieldSource::Wavefunction(wf))
}

pub(crate) fn load_fchk_snapshot(path: &Path) -> Result<(Structure, FieldSource), Option<String>> {
    let bytes = std::fs::read(path).map_err(|_| None)?;
    let text = String::from_utf8_lossy(&bytes);
    let (wf, cell) = parse_fchk_str_with_cell(&text).ok_or(None)?;
    let structure = Structure {
        atoms: wf.atoms.clone(),
        bonds: Vec::new(),
        cell,
    };
    Ok((structure, FieldSource::Wavefunction(wf)))
}

enum FchkVal {
    Int(i64),
    IntVec(Vec<i64>),
    RealVec(Vec<f64>),
}

pub(crate) fn parse_fchk_str(text: &str) -> Option<Wavefunction> {
    parse_fchk_str_with_cell(text).map(|(wf, _)| wf)
}

pub(crate) fn parse_fchk_str_with_cell(text: &str) -> Option<(Wavefunction, Option<[f64; 6]>)> {
    let mut lines = text.lines().peekable();
    // Skip 2 header lines (title + job/method/basis)
    let _title = lines.next()?;
    let _job = lines.next()?;

    let mut map: HashMap<String, FchkVal> = HashMap::new();
    let mut density_keys: Vec<String> = Vec::new();

    while let Some(raw_line) = lines.next() {
        let line = raw_line.trim_end_matches('\r');
        let Some((label, ty, count_opt, inline_val)) = parse_fchk_header(line) else {
            continue;
        };
        match (ty, count_opt) {
            ('I', None) => {
                if let Ok(v) = inline_val.trim().parse::<i64>() {
                    map.insert(label, FchkVal::Int(v));
                }
            }
            ('R', None) => {}
            ('I', Some(n)) => {
                let mut vals = Vec::with_capacity(n);
                while vals.len() < n {
                    let Some(dl) = lines.next() else { break };
                    for tok in dl.split_whitespace() {
                        if let Ok(v) = tok.parse::<i64>() {
                            vals.push(v);
                            if vals.len() >= n {
                                break;
                            }
                        }
                    }
                }
                map.insert(label, FchkVal::IntVec(vals));
            }
            ('R', Some(n)) => {
                let mut vals = Vec::with_capacity(n);
                while vals.len() < n {
                    let Some(dl) = lines.next() else { break };
                    for tok in dl.split_whitespace() {
                        if let Some(v) = parse_f64_fchk(tok) {
                            vals.push(v);
                            if vals.len() >= n {
                                break;
                            }
                        }
                    }
                }
                if label.ends_with(" Density") {
                    density_keys.push(label.clone());
                }
                map.insert(label, FchkVal::RealVec(vals));
            }
            ('C', Some(_)) | ('H', Some(_)) | ('L', Some(_)) => {
                // Skip string/logical array lines until next recognized header
                while let Some(&peek) = lines.peek() {
                    if parse_fchk_header(peek.trim_end_matches('\r')).is_some() {
                        break;
                    }
                    lines.next();
                }
            }
            _ => {}
        }
    }

    let atomic_nums = get_int_vec(&map, "Atomic numbers")?;
    let coords_flat = get_real_vec(&map, "Current cartesian coordinates")?;
    let natom = atomic_nums.len();
    if natom == 0 || coords_flat.len() < natom * 3 {
        return None;
    }
    let nuc_charges_raw = get_real_vec(&map, "Nuclear charges");
    let mut atoms = Vec::with_capacity(natom);
    let mut coords_bohr = Vec::with_capacity(natom);
    let mut nuclear_charges = Vec::with_capacity(natom);
    for i in 0..natom {
        let z = atomic_nums[i] as i32;
        let sym = if z >= 1 && (z as usize) <= elements::TABLE.len() {
            elements::TABLE[(z - 1) as usize].0.to_string()
        } else {
            "X".to_string()
        };
        let b = [coords_flat[3 * i], coords_flat[3 * i + 1], coords_flat[3 * i + 2]];
        coords_bohr.push(b);
        atoms.push(Atom {
            s: sym,
            p: [
                (b[0] * BOHR_TO_ANG) as f32,
                (b[1] * BOHR_TO_ANG) as f32,
                (b[2] * BOHR_TO_ANG) as f32,
            ],
        });
        let q = nuc_charges_raw
            .and_then(|v| v.get(i).copied())
            .unwrap_or(z as f64);
        nuclear_charges.push(q);
    }

    let n_alpha = get_int(&map, "Number of alpha electrons").unwrap_or(0).max(0) as usize;
    let n_beta = get_int(&map, "Number of beta electrons").unwrap_or(0).max(0) as usize;
    let nbf_hdr = get_int(&map, "Number of basis functions").unwrap_or(0).max(0) as usize;

    let shell_types = get_int_vec(&map, "Shell types")?;
    let prim_per_shell = get_int_vec(&map, "Number of primitives per shell")?;
    let shell_atom_map = get_int_vec(&map, "Shell to atom map");
    let shell_coords = get_real_vec(&map, "Coordinates of each shell");
    let prim_exps = get_real_vec(&map, "Primitive exponents")?;
    let contr_coefs = get_real_vec(&map, "Contraction coefficients")?;
    let sp_p_coefs = get_real_vec(&map, "P(S=P) Contraction coefficients");

    if shell_types.len() != prim_per_shell.len() {
        return None;
    }

    let mut shells = Vec::with_capacity(shell_types.len());
    let mut p_off = 0usize;
    for (si, (&st, &np_i)) in shell_types.iter().zip(prim_per_shell.iter()).enumerate() {
        let np = np_i.max(0) as usize;
        if p_off + np > prim_exps.len() || p_off + np > contr_coefs.len() {
            return None;
        }
        let center = if let Some(sc) = shell_coords {
            if si * 3 + 2 < sc.len() {
                [sc[si * 3], sc[si * 3 + 1], sc[si * 3 + 2]]
            } else {
                [0.0; 3]
            }
        } else if let Some(amap) = shell_atom_map {
            let aidx = amap.get(si).copied().unwrap_or(1).max(1) as usize - 1;
            coords_bohr.get(aidx).copied().unwrap_or([0.0; 3])
        } else {
            [0.0; 3]
        };
        let exps = prim_exps[p_off..p_off + np].to_vec();
        let coefs = &contr_coefs[p_off..p_off + np];

        if st == -1 {
            // SP shell -> split into S shell + P shell
            shells.push(Shell::new(
                center,
                0,
                false,
                ShellConvention::Fchk,
                exps.clone(),
                coefs,
                true,
                true,
            ));
            let p_coefs = sp_p_coefs
                .and_then(|v| v.get(p_off..p_off + np))
                .unwrap_or(coefs);
            shells.push(Shell::new(
                center,
                1,
                false,
                ShellConvention::Fchk,
                exps,
                p_coefs,
                true,
                true,
            ));
        } else {
            let l = st.unsigned_abs() as u8;
            let pure = st < 0;
            shells.push(Shell::new(
                center,
                l,
                pure,
                ShellConvention::Fchk,
                exps,
                coefs,
                true,
                true,
            ));
        }
        p_off += np;
    }

    let nbf: usize = shells.iter().map(Shell::nbf).sum();
    if nbf == 0 || (nbf_hdr > 0 && nbf != nbf_hdr) {
        return None;
    }

    let has_beta = map.contains_key("Beta MO coefficients");
    let unrestricted = has_beta;
    let mut orbitals = Vec::new();

    if let Some(a_coefs) = get_real_vec(&map, "Alpha MO coefficients") {
        let a_energies = get_real_vec(&map, "Alpha Orbital Energies");
        let nmo = a_coefs.len() / nbf;
        for m in 0..nmo {
            let energy_eh = a_energies.and_then(|e| e.get(m).copied()).unwrap_or(0.0);
            let occ = if unrestricted {
                if m < n_alpha { 1.0 } else { 0.0 }
            } else if m < n_beta {
                2.0
            } else if m < n_alpha {
                1.0
            } else {
                0.0
            };
            orbitals.push(Orbital {
                index_1based: m + 1,
                energy_eh,
                occ,
                spin: Spin::Alpha,
                sym: String::new(),
                coefs: a_coefs[m * nbf..(m + 1) * nbf].to_vec(),
            });
        }
    }

    if let Some(b_coefs) = get_real_vec(&map, "Beta MO coefficients") {
        let b_energies = get_real_vec(&map, "Beta Orbital Energies");
        let nmo = b_coefs.len() / nbf;
        for m in 0..nmo {
            let energy_eh = b_energies.and_then(|e| e.get(m).copied()).unwrap_or(0.0);
            let occ = if m < n_beta { 1.0 } else { 0.0 };
            orbitals.push(Orbital {
                index_1based: m + 1,
                energy_eh,
                occ,
                spin: Spin::Beta,
                sym: String::new(),
                coefs: b_coefs[m * nbf..(m + 1) * nbf].to_vec(),
            });
        }
    }

    let expected_tri = nbf * (nbf + 1) / 2;
    let mut densities = Vec::new();
    for key in density_keys {
        if let Some(vals) = get_real_vec(&map, &key) {
            if vals.len() == expected_tri {
                let is_spin = key.to_ascii_lowercase().contains("spin");
                densities.push(DensityMatrix {
                    label: key,
                    is_spin,
                    lower_tri: vals.to_vec(),
                });
            }
        }
    }

    let has_spin_dm = densities.iter().any(|d| d.is_spin);
    let has_tot_dm = densities.iter().any(|d| !d.is_spin);
    let occ_kind = if n_alpha == 0 && n_beta == 0 && has_spin_dm && !has_tot_dm {
        crate::chem::basis::OrbitalOccupationKind::SpinDensity
    } else {
        crate::chem::basis::OrbitalOccupationKind::TotalElectron
    };

    let cell = parse_fchk_cell(&map);

    Some((
        Wavefunction {
            atoms,
            coords_bohr,
            nuclear_charges,
            shells,
            nbf,
            n_alpha,
            n_beta,
            unrestricted,
            occ_kind,
            orbitals,
            densities,
        },
        cell,
    ))
}

fn parse_fchk_cell(map: &HashMap<String, FchkVal>) -> Option<[f64; 6]> {
    let n_tv = get_int(map, "Number of translation vectors");
    if n_tv == Some(0) {
        return None;
    }
    let tv = get_real_vec(map, "Translation vectors").or_else(|| {
        map.iter().find_map(|(k, v)| {
            if (k.eq_ignore_ascii_case("translation vectors")
                || k.eq_ignore_ascii_case("cartesian translation vectors"))
                && let FchkVal::RealVec(vec) = v
            {
                Some(vec.as_slice())
            } else {
                None
            }
        })
    })?;
    if n_tv.unwrap_or(3) != 3 || tv.len() < 9 {
        return None;
    }
    let va = [tv[0] * BOHR_TO_ANG, tv[1] * BOHR_TO_ANG, tv[2] * BOHR_TO_ANG];
    let vb = [tv[3] * BOHR_TO_ANG, tv[4] * BOHR_TO_ANG, tv[5] * BOHR_TO_ANG];
    let vc = [tv[6] * BOHR_TO_ANG, tv[7] * BOHR_TO_ANG, tv[8] * BOHR_TO_ANG];
    crate::io::cell::cell_from_vectors(va, vb, vc)
}

fn parse_fchk_header(line: &str) -> Option<(String, char, Option<usize>, &str)> {
    if line.len() < 45 {
        return None;
    }
    let bytes = line.as_bytes();
    // Standard Fchk column 43 (0-based) holds type char I / R / C / L / H, preceded by spaces
    let ty_b = bytes[43];
    if !matches!(ty_b, b'I' | b'R' | b'C' | b'L' | b'H') {
        return None;
    }
    if bytes[42] != b' ' || bytes[44] != b' ' {
        return None;
    }
    let label = line[..43].trim();
    if label.is_empty() || !label.as_bytes()[0].is_ascii_alphabetic() {
        return None;
    }
    let rest = line[44..].trim();
    if let Some(after_n) = rest.strip_prefix("N=") {
        let count: usize = after_n.trim().parse().ok()?;
        Some((label.to_string(), ty_b as char, Some(count), ""))
    } else {
        Some((label.to_string(), ty_b as char, None, rest))
    }
}

fn parse_f64_fchk(s: &str) -> Option<f64> {
    if let Ok(v) = s.parse::<f64>() {
        return v.is_finite().then_some(v);
    }
    s.replace(['D', 'd'], "e").parse::<f64>().ok().filter(|v| v.is_finite())
}

fn get_int(map: &HashMap<String, FchkVal>, key: &str) -> Option<i64> {
    match map.get(key)? {
        FchkVal::Int(v) => Some(*v),
        _ => None,
    }
}

fn get_int_vec<'a>(map: &'a HashMap<String, FchkVal>, key: &str) -> Option<&'a [i64]> {
    match map.get(key)? {
        FchkVal::IntVec(v) => Some(v),
        _ => None,
    }
}

fn get_real_vec<'a>(map: &'a HashMap<String, FchkVal>, key: &str) -> Option<&'a [f64]> {
    match map.get(key)? {
        FchkVal::RealVec(v) => Some(v),
        _ => None,
    }
}
