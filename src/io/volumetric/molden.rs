//! Parser for Molden wavefunction files (`.molden`, `.molf`, `.mold`) with automatic
//! basis normalization & sign-convention calibration via analytic `C^T S C ≈ I`.

use crate::chem::basis::{
    max_orthonormality_error, Orbital, Shell, ShellConvention, Spin, Wavefunction,
};
use crate::chem::elements;
use crate::chem::grid::{ANG_TO_BOHR, BOHR_TO_ANG};
use crate::chem::Atom;
use crate::io::formats::Structure;
use crate::io::volumetric::FieldSource;
use std::path::Path;

pub(crate) fn load_molden_structure(path: &Path) -> Option<Structure> {
    let bytes = std::fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let wf = parse_molden_str(&text)?;
    Some(Structure {
        atoms: wf.atoms,
        bonds: Vec::new(),
        cell: None,
    })
}

pub(crate) fn load_molden_fields(path: &Path) -> Option<FieldSource> {
    let bytes = std::fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let wf = parse_molden_str(&text)?;
    Some(FieldSource::Wavefunction(wf))
}

struct RawShell {
    atom_idx: usize,
    l: u8,
    exps: Vec<f64>,
    coefs: Vec<f64>,
}

pub(crate) fn parse_molden_str(text: &str) -> Option<Wavefunction> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Sec {
        None,
        Atoms,
        Gto,
        Mo,
    }

    let mut sec = Sec::None;
    let mut atoms_au = false;
    let mut pure_d = false;
    let mut pure_f = false;
    let mut pure_g = false;
    let mut explicit_cart_f = false;

    let mut atoms: Vec<Atom> = Vec::new();
    let mut coords_bohr: Vec<[f64; 3]> = Vec::new();
    let mut nuclear_charges: Vec<f64> = Vec::new();

    let mut raw_shells: Vec<RawShell> = Vec::new();
    let mut cur_gto_atom: Option<usize> = None;

    // Collect MO blocks as raw sparse entries first, then expand to nbf
    struct RawMo {
        sym: String,
        energy: f64,
        spin: Spin,
        occ: f64,
        entries: Vec<(usize, f64)>,
    }
    let mut raw_mos: Vec<RawMo> = Vec::new();
    let mut cur_mo: Option<RawMo> = None;

    let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();
    let mut li = 0usize;
    while li < lines.len() {
        let trimmed = lines[li].trim();
        li += 1;
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('[') {
            if let Some(mo) = cur_mo.take() {
                if !mo.entries.is_empty() {
                    raw_mos.push(mo);
                }
            }
            let lower = trimmed.to_ascii_lowercase();
            if lower.starts_with("[atoms]") {
                sec = Sec::Atoms;
                atoms_au = lower.contains("au");
            } else if lower.starts_with("[gto]") {
                sec = Sec::Gto;
                cur_gto_atom = None;
            } else if lower.starts_with("[mo]") {
                sec = Sec::Mo;
            } else {
                // Spherical/Cartesian flags
                if lower.starts_with("[5d7f]") {
                    pure_d = true;
                    pure_f = true;
                } else if lower.starts_with("[5d10f]") {
                    pure_d = true;
                    pure_f = false;
                    explicit_cart_f = true;
                } else if lower.starts_with("[5d]") {
                    pure_d = true;
                    if !explicit_cart_f {
                        pure_f = true;
                    }
                } else if lower.starts_with("[6d]") {
                    pure_d = false;
                } else if lower.starts_with("[7f]") {
                    pure_f = true;
                } else if lower.starts_with("[10f]") {
                    pure_f = false;
                    explicit_cart_f = true;
                } else if lower.starts_with("[9g]") {
                    pure_g = true;
                } else if lower.starts_with("[15g]") {
                    pure_g = false;
                }
                sec = Sec::None;
            }
            continue;
        }

        match sec {
            Sec::Atoms => {
                let w: Vec<&str> = trimmed.split_whitespace().collect();
                if w.len() >= 6 {
                    let z: i32 = w[2].parse().unwrap_or(0);
                    let sym = if z >= 1 && (z as usize) <= elements::TABLE.len() {
                        elements::TABLE[(z - 1) as usize].0.to_string()
                    } else {
                        crate::chem::symbol(w[0])
                    };
                    let (Some(x), Some(y), Some(zc)) =
                        (parse_f64_molden(w[3]), parse_f64_molden(w[4]), parse_f64_molden(w[5]))
                    else {
                        continue;
                    };
                    let (bohr, ang) = if atoms_au {
                        (
                            [x, y, zc],
                            [
                                (x * BOHR_TO_ANG) as f32,
                                (y * BOHR_TO_ANG) as f32,
                                (zc * BOHR_TO_ANG) as f32,
                            ],
                        )
                    } else {
                        (
                            [x * ANG_TO_BOHR, y * ANG_TO_BOHR, zc * ANG_TO_BOHR],
                            [x as f32, y as f32, zc as f32],
                        )
                    };
                    atoms.push(Atom { s: sym, p: ang });
                    coords_bohr.push(bohr);
                    nuclear_charges.push(z.max(0) as f64);
                }
            }
            Sec::Gto => {
                let w: Vec<&str> = trimmed.split_whitespace().collect();
                if w.is_empty() {
                    continue;
                }
                let first_lower = w[0].to_ascii_lowercase();
                if matches!(first_lower.as_str(), "s" | "p" | "sp" | "d" | "f" | "g") {
                    let Some(atom_idx) = cur_gto_atom else {
                        continue;
                    };
                    let np: usize = w.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
                    let mut exps = Vec::with_capacity(np);
                    let mut c1 = Vec::with_capacity(np);
                    let mut c2 = Vec::new();
                    for _ in 0..np {
                        while li < lines.len() && lines[li].trim().is_empty() {
                            li += 1;
                        }
                        if li >= lines.len() {
                            break;
                        }
                        let pw: Vec<&str> = lines[li].split_whitespace().collect();
                        li += 1;
                        if pw.len() >= 2 {
                            if let (Some(e), Some(c)) =
                                (parse_f64_molden(pw[0]), parse_f64_molden(pw[1]))
                            {
                                exps.push(e);
                                c1.push(c);
                                if first_lower == "sp" {
                                    c2.push(pw.get(2).and_then(|s| parse_f64_molden(s)).unwrap_or(0.0));
                                }
                            }
                        }
                    }
                    if first_lower == "sp" {
                        raw_shells.push(RawShell {
                            atom_idx,
                            l: 0,
                            exps: exps.clone(),
                            coefs: c1,
                        });
                        raw_shells.push(RawShell {
                            atom_idx,
                            l: 1,
                            exps,
                            coefs: c2,
                        });
                    } else {
                        let l = match first_lower.as_str() {
                            "s" => 0,
                            "p" => 1,
                            "d" => 2,
                            "f" => 3,
                            "g" => 4,
                            _ => 0,
                        };
                        raw_shells.push(RawShell {
                            atom_idx,
                            l,
                            exps,
                            coefs: c1,
                        });
                    }
                } else if let Ok(a1) = w[0].parse::<usize>() {
                    if a1 >= 1 && a1 <= atoms.len() {
                        cur_gto_atom = Some(a1 - 1);
                    }
                }
            }
            Sec::Mo => {
                let lower = trimmed.to_ascii_lowercase();
                if lower.starts_with("sym=")
                    || lower.starts_with("ene=")
                    || lower.starts_with("spin=")
                    || lower.starts_with("occup=")
                {
                    if let Some(eq) = trimmed.find('=') {
                        let key = trimmed[..eq].trim().to_ascii_lowercase();
                        let val = trimmed[eq + 1..].trim();
                        // If we already collected coefficients for cur_mo, start a new MO
                        if cur_mo.as_ref().is_some_and(|m| !m.entries.is_empty()) {
                            if let Some(prev) = cur_mo.take() {
                                raw_mos.push(prev);
                            }
                        }
                        let mo = cur_mo.get_or_insert_with(|| RawMo {
                            sym: String::new(),
                            energy: 0.0,
                            spin: Spin::Alpha,
                            occ: 0.0,
                            entries: Vec::new(),
                        });
                        match key.as_str() {
                            "sym" => mo.sym = val.to_string(),
                            "ene" => {
                                if let Some(v) = parse_f64_molden(val) {
                                    mo.energy = v;
                                }
                            }
                            "spin" => {
                                mo.spin = if val.to_ascii_lowercase().starts_with('b') {
                                    Spin::Beta
                                } else {
                                    Spin::Alpha
                                };
                            }
                            "occup" => {
                                if let Some(v) = parse_f64_molden(val) {
                                    mo.occ = v;
                                }
                            }
                            _ => {}
                        }
                    }
                } else {
                    let w: Vec<&str> = trimmed.split_whitespace().collect();
                    if w.len() >= 2 {
                        if let (Ok(idx1), Some(val)) = (w[0].parse::<usize>(), parse_f64_molden(w[1])) {
                            if idx1 >= 1 {
                                let mo = cur_mo.get_or_insert_with(|| RawMo {
                                    sym: String::new(),
                                    energy: 0.0,
                                    spin: Spin::Alpha,
                                    occ: 0.0,
                                    entries: Vec::new(),
                                });
                                mo.entries.push((idx1 - 1, val));
                            }
                        }
                    }
                }
            }
            Sec::None => {}
        }
    }
    if let Some(mo) = cur_mo.take() {
        if !mo.entries.is_empty() {
            raw_mos.push(mo);
        }
    }

    if atoms.is_empty() || raw_shells.is_empty() {
        return None;
    }

    let is_pure = |l: u8| match l {
        2 => pure_d,
        3 => pure_f,
        4 => pure_g,
        _ => false,
    };

    let build_shells = |apply_prim: bool, renorm: bool, conv: ShellConvention| -> Vec<Shell> {
        raw_shells
            .iter()
            .map(|rs| {
                let center = coords_bohr.get(rs.atom_idx).copied().unwrap_or([0.0; 3]);
                Shell::new(
                    center,
                    rs.l,
                    is_pure(rs.l),
                    conv,
                    rs.exps.clone(),
                    &rs.coefs,
                    apply_prim,
                    renorm,
                )
            })
            .collect()
    };

    let sample_shells = build_shells(true, true, ShellConvention::MoldenStandard);
    let nbf: usize = sample_shells.iter().map(Shell::nbf).sum();
    if nbf == 0 {
        return None;
    }

    let mut has_beta = false;
    let mut a_count = 0usize;
    let mut b_count = 0usize;
    let mut orbitals = Vec::with_capacity(raw_mos.len());
    for rmo in raw_mos {
        let mut coefs = vec![0.0f64; nbf];
        for (idx, val) in rmo.entries {
            if idx < nbf {
                coefs[idx] = val;
            }
        }
        let idx1 = match rmo.spin {
            Spin::Alpha => {
                a_count += 1;
                a_count
            }
            Spin::Beta => {
                has_beta = true;
                b_count += 1;
                b_count
            }
        };
        orbitals.push(Orbital {
            index_1based: idx1,
            energy_eh: rmo.energy,
            occ: rmo.occ,
            spin: rmo.spin,
            sym: rmo.sym,
            coefs,
        });
    }

    // Calibrate contraction normalization & pure f/g sign convention using C^T S C ≈ I
    let has_pure_fg = raw_shells.iter().any(|rs| (rs.l == 3 && pure_f) || (rs.l == 4 && pure_g));
    let convs: &[ShellConvention] = if has_pure_fg {
        &[ShellConvention::MoldenStandard, ShellConvention::MoldenFlipFg]
    } else {
        &[ShellConvention::MoldenStandard]
    };
    let norm_modes = [(true, true), (true, false), (false, true), (false, false)];

    let mut best_shells = sample_shells;
    let mut best_err = f64::INFINITY;
    if !orbitals.is_empty() {
        for &conv in convs {
            for &(apply_prim, renorm) in &norm_modes {
                let cand = build_shells(apply_prim, renorm, conv);
                let err = max_orthonormality_error(&cand, &orbitals, Spin::Alpha, 12);
                if err < best_err {
                    best_err = err;
                    best_shells = cand;
                }
                if best_err < 1e-4 {
                    break;
                }
            }
            if best_err < 1e-4 {
                break;
            }
        }
    }

    // Infer electron counts from orbital occupations
    let (n_alpha, n_beta) = if has_beta {
        let na = orbitals
            .iter()
            .filter(|o| o.spin == Spin::Alpha)
            .map(|o| o.occ)
            .sum::<f64>()
            .round() as usize;
        let nb = orbitals
            .iter()
            .filter(|o| o.spin == Spin::Beta)
            .map(|o| o.occ)
            .sum::<f64>()
            .round() as usize;
        (na, nb)
    } else {
        let total_e = orbitals.iter().map(|o| o.occ).sum::<f64>().round() as usize;
        let na = total_e.div_ceil(2);
        let nb = total_e / 2;
        (na, nb)
    };

    Some(Wavefunction {
        atoms,
        coords_bohr,
        nuclear_charges,
        shells: best_shells,
        nbf,
        n_alpha,
        n_beta,
        unrestricted: has_beta,
        orbitals,
        densities: Vec::new(),
    })
}

fn parse_f64_molden(s: &str) -> Option<f64> {
    if let Ok(v) = s.parse::<f64>() {
        return v.is_finite().then_some(v);
    }
    s.replace(['D', 'd'], "e").parse::<f64>().ok().filter(|v| v.is_finite())
}
