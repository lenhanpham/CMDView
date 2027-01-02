//! Export molecular wavefunctions, coordinates, and vibrational modes to Formatted Checkpoint
//! (`.fchk`, `.fch`) and Molden (`.molden`, `.molf`, `.mold`, `.molden.input`, `.molden.inp`).

use std::fmt::Write as _;
use std::path::Path;

use crate::chem::{
    Atom, Wavefunction,
    basis::{
        CART_G_MOLDEN, OrbitalOccupationKind, Shell, ShellConvention, Spin, cart_monomials,
        contracted_axial_self_overlap, prim_norm_axial,
    },
    elements,
    grid::ANG_TO_BOHR,
};
use crate::io::vibrations::Vibrations;

use super::coords::{atomic_write, world_pos};

/// Summary of what sections were written into a Molden file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MoldenExportOutcome {
    Wavefunction { with_vibrations: bool },
    GeometryAndVibrations,
    GeometryOnly { topology_changed: bool },
}

struct ExportShell {
    atom_idx: usize,
    center: [f64; 3],
    l: u8,
    pure: bool,
    exps: Vec<f64>,
    raw_coefs: Vec<f64>,
    ao_scale: f64,
}

struct SyncedWavefunction {
    coords_bohr: Vec<[f64; 3]>,
    atomic_nums: Vec<i32>,
    nuclear_charges: Vec<f64>,
    shells: Vec<ExportShell>,
}

fn symbol_to_atomic_number(sym: &str) -> i32 {
    let trimmed = sym.trim();
    if trimmed.eq_ignore_ascii_case("Bq") || trimmed.eq_ignore_ascii_case("X") {
        return 0;
    }
    for (idx, &(el, _, _, _)) in elements::TABLE.iter().enumerate() {
        if el.eq_ignore_ascii_case(trimmed) {
            return (idx + 1) as i32;
        }
    }
    const HEAVY: &[&str] = &[
        "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
        "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
    ];
    for (offset, &el) in HEAVY.iter().enumerate() {
        if el.eq_ignore_ascii_case(trimmed) {
            return 96 + offset as i32;
        }
    }
    0
}

fn is_ghost_or_unknown_sym(sym: &str) -> bool {
    let t = sym.trim();
    t.eq_ignore_ascii_case("Bq") || t.eq_ignore_ascii_case("X")
}

fn atoms_match_wavefunction(atoms: &[Atom], wf: &Wavefunction) -> bool {
    if atoms.len() != wf.atoms.len() || atoms.len() != wf.coords_bohr.len() {
        return false;
    }
    atoms.iter().zip(&wf.atoms).all(|(a, b)| {
        a.s.trim().eq_ignore_ascii_case(b.s.trim())
            || (is_ghost_or_unknown_sym(&a.s) && is_ghost_or_unknown_sym(&b.s))
    })
}

fn nearest_atom_index(coords_bohr: &[[f64; 3]], center: [f64; 3]) -> usize {
    let mut best_idx = 0usize;
    let mut best_d2 = f64::INFINITY;
    for (i, &c) in coords_bohr.iter().enumerate() {
        let dx = center[0] - c[0];
        let dy = center[1] - c[1];
        let dz = center[2] - c[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < best_d2 {
            best_d2 = d2;
            best_idx = i;
        }
    }
    best_idx
}

fn denormalize_shell(sh: &Shell, atom_idx: usize, center: [f64; 3]) -> ExportShell {
    let s = contracted_axial_self_overlap(&sh.exps, &sh.norm_coefs, sh.l);
    let (coef_div, ao_scale) = if s > 1e-24 && (s - 1.0).abs() > 1e-12 {
        let sq = s.sqrt();
        (sq, sq)
    } else {
        (1.0, 1.0)
    };
    let raw_coefs: Vec<f64> = sh
        .exps
        .iter()
        .zip(&sh.norm_coefs)
        .map(|(&alpha, &nc)| {
            let n_ax = prim_norm_axial(alpha, sh.l);
            if n_ax > 0.0 {
                nc / (n_ax * coef_div)
            } else {
                0.0
            }
        })
        .collect();
    ExportShell {
        atom_idx,
        center,
        l: sh.l,
        pure: sh.pure,
        exps: sh.exps.clone(),
        raw_coefs,
        ao_scale,
    }
}

fn sync_wavefunction_geometry(atoms: &[Atom], origin: [f32; 3], wf: &Wavefunction) -> Option<SyncedWavefunction> {
    if !atoms_match_wavefunction(atoms, wf) {
        return None;
    }
    let scene_bohr: Vec<[f64; 3]> = atoms
        .iter()
        .map(|a| {
            let w = world_pos(a, origin);
            [
                w[0] as f64 * ANG_TO_BOHR,
                w[1] as f64 * ANG_TO_BOHR,
                w[2] as f64 * ANG_TO_BOHR,
            ]
        })
        .collect();
    let unedited = scene_bohr.iter().zip(&wf.coords_bohr).all(|(s, r)| {
        (s[0] - r[0]).abs() <= 1e-4 && (s[1] - r[1]).abs() <= 1e-4 && (s[2] - r[2]).abs() <= 1e-4
    });
    let coords_bohr = if unedited {
        wf.coords_bohr.clone()
    } else {
        scene_bohr
    };

    let atomic_nums: Vec<i32> = atoms
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let z = symbol_to_atomic_number(&a.s);
            if z > 0 {
                z
            } else {
                let q = wf.nuclear_charges.get(i).copied().unwrap_or(0.0);
                if q >= 0.5 && (q - q.round()).abs() < 1e-6 && q.round() <= 118.0 {
                    q.round() as i32
                } else {
                    0
                }
            }
        })
        .collect();
    let nuclear_charges: Vec<f64> = (0..atoms.len())
        .map(|i| {
            wf.nuclear_charges
                .get(i)
                .copied()
                .unwrap_or(atomic_nums[i].max(0) as f64)
        })
        .collect();

    let mut shells = Vec::with_capacity(wf.shells.len());
    for sh in &wf.shells {
        let atom_idx = nearest_atom_index(&wf.coords_bohr, sh.center);
        let center = if unedited {
            sh.center
        } else {
            let old_c = wf.coords_bohr[atom_idx];
            let new_c = coords_bohr[atom_idx];
            [
                sh.center[0] + (new_c[0] - old_c[0]),
                sh.center[1] + (new_c[1] - old_c[1]),
                sh.center[2] + (new_c[2] - old_c[2]),
            ]
        };
        shells.push(denormalize_shell(sh, atom_idx, center));
    }

    Some(SyncedWavefunction {
        coords_bohr,
        atomic_nums,
        nuclear_charges,
        shells,
    })
}

/// Build per-target-AO `(src_ao_idx, scale_with_sign)` mapping from `wf.shells` to `target_conv`,
/// ordered according to `shell_order` (slice indices into `orig_shells` / `export_shells`).
fn build_ao_transform(
    orig_shells: &[Shell],
    export_shells: &[ExportShell],
    shell_order: &[usize],
    target_conv: ShellConvention,
) -> Vec<(usize, f64)> {
    let mut orig_bases = Vec::with_capacity(orig_shells.len());
    let mut nbf = 0usize;
    for sh in orig_shells {
        orig_bases.push(nbf);
        nbf += sh.nbf();
    }
    let mut map = Vec::with_capacity(nbf);
    for &si in shell_order {
        let sh = &orig_shells[si];
        let esh = &export_shells[si];
        let base = orig_bases[si];
        let dim = sh.nbf();
        let scale = esh.ao_scale;
        let src_conv = sh.convention;
        let flip_fg = (src_conv == ShellConvention::MoldenFlipFg)
            != (target_conv == ShellConvention::MoldenFlipFg);
        let switch_fchk_molden =
            (src_conv == ShellConvention::Fchk) != (target_conv == ShellConvention::Fchk);

        if sh.pure && sh.l >= 3 {
            let flip_hi = if sh.l == 3 { 6 } else { 8 };
            for k in 0..dim {
                let sgn = if flip_fg && (5..=flip_hi).contains(&k) {
                    -1.0
                } else {
                    1.0
                };
                map.push((base + k, sgn * scale));
            }
        } else if !sh.pure && sh.l == 4 && switch_fchk_molden {
            let fchk_m = cart_monomials(4);
            if target_conv == ShellConvention::Fchk {
                // Source is Molden (CART_G_MOLDEN), target is Fchk (fchk_m)
                for &mono in fchk_m {
                    let rel = CART_G_MOLDEN
                        .iter()
                        .position(|&m| m == mono)
                        .unwrap_or(0);
                    map.push((base + rel, scale));
                }
            } else {
                // Source is Fchk (fchk_m), target is Molden (CART_G_MOLDEN)
                for &mono in &CART_G_MOLDEN {
                    let rel = fchk_m.iter().position(|&m| m == mono).unwrap_or(0);
                    map.push((base + rel, scale));
                }
            }
        } else if !sh.pure && matches!(sh.l, 5 | 6) && switch_fchk_molden {
            for k in (0..dim).rev() {
                map.push((base + k, scale));
            }
        } else {
            for k in 0..dim {
                map.push((base + k, scale));
            }
        }
    }
    map
}

fn build_export_spin_density_lower_tri(wf: &Wavefunction) -> Option<Vec<f64>> {
    let n = wf.nbf;
    if n == 0 {
        return None;
    }
    if wf.occ_kind == OrbitalOccupationKind::SpinDensity || wf.unrestricted {
        return Some(wf.density_from_orbitals(true));
    }
    if wf.n_alpha == wf.n_beta {
        return None;
    }
    // Single-channel restricted open-shell: only synthesize Spin SCF Density when every orbital
    // carries canonical integer ROHF occupation (`0`, `1`, or `2`). Fractional natural orbitals
    // (`.uno`) do not uniquely determine `P_alpha - P_beta` from `P_alpha + P_beta` weights alone.
    let valid_orbs: Vec<&crate::chem::basis::Orbital> =
        wf.orbitals.iter().filter(|o| o.coefs.len() == n).collect();
    if valid_orbs.is_empty() {
        return None;
    }
    let all_integer_rohf = valid_orbs.iter().all(|o| {
        o.occ.abs() < 1e-5 || (o.occ - 1.0).abs() < 1e-5 || (o.occ - 2.0).abs() < 1e-5
    });
    if !all_integer_rohf {
        return None;
    }
    let mut tri = vec![0.0f64; n * (n + 1) / 2];
    for mo in valid_orbs {
        if (mo.occ - 1.0).abs() < 1e-5 {
            for i in 0..n {
                let ci = mo.coefs[i];
                if ci.abs() < 1e-14 {
                    continue;
                }
                let row = i * (i + 1) / 2;
                for j in 0..=i {
                    tri[row + j] += ci * mo.coefs[j];
                }
            }
        }
    }
    Some(tri)
}

fn transform_mo_coefs(coefs: &[f64], ao_map: &[(usize, f64)]) -> Vec<f64> {
    ao_map
        .iter()
        .map(|&(src, factor)| coefs.get(src).copied().unwrap_or(0.0) * factor)
        .collect()
}

fn transform_lower_tri(lower_tri: &[f64], ao_map: &[(usize, f64)]) -> Vec<f64> {
    let n = ao_map.len();
    let mut out = Vec::with_capacity(n * (n + 1) / 2);
    for (i, &(si, fi)) in ao_map.iter().enumerate() {
        for &(sj, fj) in ao_map.iter().take(i + 1) {
            let (r, c) = if si >= sj { (si, sj) } else { (sj, si) };
            let v = lower_tri.get(r * (r + 1) / 2 + c).copied().unwrap_or(0.0);
            out.push(v * fi * fj);
        }
    }
    out
}

fn fmt_sci_fixed(v: f64, width: usize, prec: usize) -> String {
    let val = if v == 0.0 { 0.0 } else { v };
    let s = format!("{val:.prec$E}");
    if let Some(pos) = s.find('E') {
        let (mant, exp_part) = s.split_at(pos);
        let exp: i32 = exp_part[1..].parse().unwrap_or(0);
        let formatted = format!("{mant}E{exp:+03}");
        format!("{formatted:>width$}")
    } else {
        format!("{s:>width$}")
    }
}

fn push_fchk_int_scalar(out: &mut String, label: &str, val: i64) {
    let _ = writeln!(out, "{label:<43}I     {val:>12}");
}

fn push_fchk_int_vec(out: &mut String, label: &str, vals: &[i64]) {
    let _ = writeln!(out, "{label:<43}I   N={:>12}", vals.len());
    for chunk in vals.chunks(6) {
        for &v in chunk {
            let _ = write!(out, "{v:>12}");
        }
        out.push('\n');
    }
}

fn push_fchk_real_vec(out: &mut String, label: &str, vals: &[f64]) {
    let _ = writeln!(out, "{label:<43}R   N={:>12}", vals.len());
    for chunk in vals.chunks(5) {
        for &v in chunk {
            out.push_str(&fmt_sci_fixed(v, 16, 8));
        }
        out.push('\n');
    }
}

pub(crate) fn format_fchk(
    atoms: &[Atom],
    origin: [f32; 3],
    cell: Option<[f64; 6]>,
    wf: Option<&Wavefunction>,
) -> Result<String, String> {
    let Some(wf) = wf else {
        return Err(
            "Cannot export .fchk: no wavefunction loaded (open or attach a .gbw, .fchk, or .molden wavefunction first)"
                .into(),
        );
    };
    if atoms.is_empty() {
        return Err("No structure loaded to save".into());
    }
    let Some(synced) = sync_wavefunction_geometry(atoms, origin, wf) else {
        return Err(
            "Cannot export .fchk: scene atoms no longer match the loaded wavefunction; reload the wavefunction first"
                .into(),
        );
    };
    if synced.shells.is_empty() || wf.nbf == 0 {
        return Err("Cannot export .fchk: loaded wavefunction contains zero basis shells".into());
    }

    let fchk_shell_order: Vec<usize> = (0..wf.shells.len()).collect();
    let ao_map = build_ao_transform(
        &wf.shells,
        &synced.shells,
        &fchk_shell_order,
        ShellConvention::Fchk,
    );
    let natom = atoms.len();
    let nbf = wf.nbf;

    let (n_alpha, n_beta, n_elec, charge_i, mult_i) =
        if wf.occ_kind == OrbitalOccupationKind::SpinDensity {
            (0usize, 0usize, 0usize, 0i64, 1i64)
        } else {
            let na = wf.n_alpha;
            let nb = wf.n_beta;
            let ne = na + nb;
            let sum_q: f64 = synced.nuclear_charges.iter().sum();
            let chg = (sum_q - ne as f64).round() as i64;
            let mult = (na.abs_diff(nb) + 1) as i64;
            (na, nb, ne, chg, mult)
        };

    let alpha_mos: Vec<_> = wf.orbitals.iter().filter(|o| o.spin == Spin::Alpha).collect();
    let beta_mos: Vec<_> = wf.orbitals.iter().filter(|o| o.spin == Spin::Beta).collect();
    let n_indep = if !alpha_mos.is_empty() {
        alpha_mos.len()
    } else {
        nbf
    };
    let max_l = synced.shells.iter().map(|s| s.l as i64).max().unwrap_or(0);
    let max_contr = synced
        .shells
        .iter()
        .map(|s| s.exps.len() as i64)
        .max()
        .unwrap_or(0);
    let total_prims: usize = synced.shells.iter().map(|s| s.exps.len()).sum();

    let mut out = String::with_capacity(4096 + nbf * n_indep * 20);
    out.push_str("CMDView Wavefunction Export\n");
    let method_tag = if wf.unrestricted { "USCF" } else { "RSCF" };
    let _ = writeln!(out, "SP        {method_tag:<60}Custom");

    push_fchk_int_scalar(&mut out, "Number of atoms", natom as i64);
    push_fchk_int_scalar(&mut out, "Charge", charge_i);
    push_fchk_int_scalar(&mut out, "Multiplicity", mult_i);
    push_fchk_int_scalar(&mut out, "Number of electrons", n_elec as i64);
    push_fchk_int_scalar(&mut out, "Number of alpha electrons", n_alpha as i64);
    push_fchk_int_scalar(&mut out, "Number of beta electrons", n_beta as i64);
    let cell_vecs = cell.and_then(crate::io::cell::cell_vectors_f64);
    push_fchk_int_scalar(&mut out, "Number of basis functions", nbf as i64);
    push_fchk_int_scalar(&mut out, "Number of independent functions", n_indep as i64);
    push_fchk_int_scalar(
        &mut out,
        "Number of translation vectors",
        if cell_vecs.is_some() { 3 } else { 0 },
    );
    push_fchk_int_scalar(&mut out, "Number of contracted shells", synced.shells.len() as i64);
    push_fchk_int_scalar(&mut out, "Highest angular momentum", max_l);
    push_fchk_int_scalar(&mut out, "Largest degree of contraction", max_contr);
    push_fchk_int_scalar(&mut out, "Number of primitive shells", total_prims as i64);

    let z_i64: Vec<i64> = synced.atomic_nums.iter().map(|&z| z as i64).collect();
    push_fchk_int_vec(&mut out, "Atomic numbers", &z_i64);
    push_fchk_real_vec(&mut out, "Nuclear charges", &synced.nuclear_charges);

    let mut coords_flat = Vec::with_capacity(natom * 3);
    for c in &synced.coords_bohr {
        coords_flat.extend_from_slice(c);
    }
    push_fchk_real_vec(&mut out, "Current cartesian coordinates", &coords_flat);
    if let Some([va, vb, vc]) = cell_vecs {
        let tv_bohr = [
            va[0] * ANG_TO_BOHR,
            va[1] * ANG_TO_BOHR,
            va[2] * ANG_TO_BOHR,
            vb[0] * ANG_TO_BOHR,
            vb[1] * ANG_TO_BOHR,
            vb[2] * ANG_TO_BOHR,
            vc[0] * ANG_TO_BOHR,
            vc[1] * ANG_TO_BOHR,
            vc[2] * ANG_TO_BOHR,
        ];
        push_fchk_real_vec(&mut out, "Translation vectors", &tv_bohr);
    }

    let shell_types: Vec<i64> = synced
        .shells
        .iter()
        .map(|s| {
            let l = s.l as i64;
            if s.l >= 2 && s.pure { -l } else { l }
        })
        .collect();
    let prims_per_shell: Vec<i64> = synced.shells.iter().map(|s| s.exps.len() as i64).collect();
    let shell_atom_map: Vec<i64> = synced
        .shells
        .iter()
        .map(|s| (s.atom_idx + 1) as i64)
        .collect();
    let mut prim_exps = Vec::with_capacity(total_prims);
    let mut contr_coefs = Vec::with_capacity(total_prims);
    let mut shell_coords = Vec::with_capacity(synced.shells.len() * 3);
    for s in &synced.shells {
        prim_exps.extend_from_slice(&s.exps);
        contr_coefs.extend_from_slice(&s.raw_coefs);
        shell_coords.extend_from_slice(&s.center);
    }
    push_fchk_int_vec(&mut out, "Shell types", &shell_types);
    push_fchk_int_vec(&mut out, "Number of primitives per shell", &prims_per_shell);
    push_fchk_int_vec(&mut out, "Shell to atom map", &shell_atom_map);
    push_fchk_real_vec(&mut out, "Primitive exponents", &prim_exps);
    push_fchk_real_vec(&mut out, "Contraction coefficients", &contr_coefs);
    push_fchk_real_vec(&mut out, "Coordinates of each shell", &shell_coords);

    if !alpha_mos.is_empty() {
        let a_ene: Vec<f64> = alpha_mos.iter().map(|o| o.energy_eh).collect();
        let mut a_coefs = Vec::with_capacity(alpha_mos.len() * nbf);
        for mo in &alpha_mos {
            a_coefs.extend(transform_mo_coefs(&mo.coefs, &ao_map));
        }
        push_fchk_real_vec(&mut out, "Alpha Orbital Energies", &a_ene);
        push_fchk_real_vec(&mut out, "Alpha MO coefficients", &a_coefs);
    }
    if wf.unrestricted && !beta_mos.is_empty() {
        let b_ene: Vec<f64> = beta_mos.iter().map(|o| o.energy_eh).collect();
        let mut b_coefs = Vec::with_capacity(beta_mos.len() * nbf);
        for mo in &beta_mos {
            b_coefs.extend(transform_mo_coefs(&mo.coefs, &ao_map));
        }
        push_fchk_real_vec(&mut out, "Beta Orbital Energies", &b_ene);
        push_fchk_real_vec(&mut out, "Beta MO coefficients", &b_coefs);
    }

    let expected_tri = nbf * (nbf + 1) / 2;
    let mut emitted_total_scf = false;
    let mut emitted_spin_scf = false;
    for dm in &wf.densities {
        if dm.lower_tri.len() != expected_tri {
            continue;
        }
        if dm.label == "Total SCF Density" {
            emitted_total_scf = true;
        } else if dm.label == "Spin SCF Density" {
            emitted_spin_scf = true;
        }
        let conv_tri = transform_lower_tri(&dm.lower_tri, &ao_map);
        push_fchk_real_vec(&mut out, &dm.label, &conv_tri);
    }
    if !emitted_total_scf
        && wf.has_total_electron_density()
        && let Some(tot) = wf.total_density_lower_tri()
        && tot.len() == expected_tri
    {
        let conv_tri = transform_lower_tri(&tot, &ao_map);
        push_fchk_real_vec(&mut out, "Total SCF Density", &conv_tri);
    }
    if !emitted_spin_scf
        && wf.has_spin_density()
        && let Some(spin_tri) = build_export_spin_density_lower_tri(wf)
    {
        let force_spin = wf.occ_kind == OrbitalOccupationKind::SpinDensity;
        if spin_tri.len() == expected_tri
            && (force_spin || spin_tri.iter().any(|&v| v.abs() > 1e-14))
        {
            let conv_tri = transform_lower_tri(&spin_tri, &ao_map);
            push_fchk_real_vec(&mut out, "Spin SCF Density", &conv_tri);
        }
    }

    Ok(out)
}

pub(crate) fn save_fchk(
    path: &Path,
    atoms: &[Atom],
    origin: [f32; 3],
    cell: Option<[f64; 6]>,
    wf: Option<&Wavefunction>,
) -> Result<(), String> {
    let text = format_fchk(atoms, origin, cell, wf)?;
    atomic_write(path, text.as_bytes())
}

fn shell_letter(l: u8) -> Result<&'static str, String> {
    match l {
        0 => Ok("s"),
        1 => Ok("p"),
        2 => Ok("d"),
        3 => Ok("f"),
        4 => Ok("g"),
        5 => Ok("h"),
        6 => Ok("i"),
        other => Err(format!("Unsupported Molden shell angular momentum l={other}")),
    }
}

fn append_molden_vibrations(
    out: &mut String,
    coords_bohr: &[[f64; 3]],
    atoms: &[Atom],
    vibs: &Vibrations,
) {
    out.push_str("[FREQ]\n");
    for m in &vibs.modes {
        let _ = writeln!(out, "{:>14.6}", m.freq_cm1);
    }
    out.push_str("[FR-COORD]\n");
    for (a, c) in atoms.iter().zip(coords_bohr) {
        let sym = if a.s.trim().is_empty() { "X" } else { a.s.trim() };
        let _ = writeln!(out, "{sym:<3} {:>16.10} {:>16.10} {:>16.10}", c[0], c[1], c[2]);
    }
    out.push_str("[FR-NORM-COORD]\n");
    for (idx0, m) in vibs.modes.iter().enumerate() {
        let _ = writeln!(out, "vibration {}", idx0 + 1);
        for d in m.disp.iter().take(atoms.len()) {
            let _ = writeln!(out, "{:>14.8} {:>14.8} {:>14.8}", d[0], d[1], d[2]);
        }
    }
    let has_ir = vibs.has_ir_intensities();
    let has_rm = vibs.has_raman_activities();
    let all_have_both = has_ir
        && has_rm
        && vibs
            .modes
            .iter()
            .all(|m| m.ir_intensity.is_some() && m.raman_activity.is_some());
    if all_have_both {
        out.push_str("[INT]\n");
        for m in &vibs.modes {
            let _ = writeln!(
                out,
                "{:>14.6} {:>14.6}",
                m.ir_intensity.unwrap_or(0.0),
                m.raman_activity.unwrap_or(0.0)
            );
        }
    } else {
        if has_ir
            && let Some(last_ir) = vibs.modes.iter().rposition(|m| m.ir_intensity.is_some())
        {
            out.push_str("[INT]\n");
            for m in &vibs.modes[..=last_ir] {
                match m.ir_intensity {
                    Some(v) => {
                        let _ = writeln!(out, "{v:>14.6}");
                    }
                    None => {
                        let _ = writeln!(out, "{:>14}", "-");
                    }
                }
            }
        }
        if has_rm
            && let Some(last_rm) = vibs.modes.iter().rposition(|m| m.raman_activity.is_some())
        {
            out.push_str("[RAMAN]\n");
            for m in &vibs.modes[..=last_rm] {
                match m.raman_activity {
                    Some(v) => {
                        let _ = writeln!(out, "{v:>14.6}");
                    }
                    None => {
                        let _ = writeln!(out, "{:>14}", "-");
                    }
                }
            }
        }
    }
}

pub(crate) fn format_molden(
    atoms: &[Atom],
    origin: [f32; 3],
    cell: Option<[f64; 6]>,
    wf: Option<&Wavefunction>,
    vibs: Option<&Vibrations>,
) -> Result<(String, MoldenExportOutcome), String> {
    if atoms.is_empty() {
        return Err("No structure loaded to save".into());
    }
    let cell_vecs = cell.and_then(crate::io::cell::cell_vectors_f64);
    let matching_vibs = vibs.filter(|v| {
        !v.modes.is_empty()
            && v.modes.iter().all(|m| m.disp.len() == atoms.len())
    });

    let synced_opt = wf.and_then(|w| sync_wavefunction_geometry(atoms, origin, w));
    let topology_changed = wf.is_some() && synced_opt.is_none();

    if let (Some(wf), Some(synced)) = (wf, synced_opt)
        && !synced.shells.is_empty()
        && wf.nbf > 0
    {
        let loses_total_density =
            wf.has_total_electron_density() && !wf.has_total_electron_orbitals();
        let has_nonzero_spin_dm = wf
            .densities
            .iter()
            .any(|d| d.is_spin && d.lower_tri.iter().any(|&v| v.abs() > 1e-10));
        let orbitals_carry_spin = match wf.occ_kind {
            OrbitalOccupationKind::SpinDensity => wf.has_usable_occupied_orbitals(),
            OrbitalOccupationKind::TotalElectron => {
                wf.has_usable_occupied_orbitals() && (wf.unrestricted || wf.n_alpha != wf.n_beta)
            }
        };
        let loses_spin_density = has_nonzero_spin_dm && !orbitals_carry_spin;
        let matrix_only_without_mos = !wf.densities.is_empty() && wf.orbitals.is_empty();
        if loses_total_density || loses_spin_density || matrix_only_without_mos {
            return Err(
                "Cannot export Molden: wavefunction stores density in matrix-only form without occupied orbitals to reproduce it (save as .fchk instead)"
                    .into(),
            );
        }

        for (si, sh) in synced.shells.iter().enumerate() {
            let ac = synced.coords_bohr[sh.atom_idx];
            let d2 = (sh.center[0] - ac[0]).powi(2)
                + (sh.center[1] - ac[1]).powi(2)
                + (sh.center[2] - ac[2]).powi(2);
            if d2 > 1e-6 {
                return Err(format!(
                    "Cannot export Molden: shell {} is {:.4} Bohr away from atom {} (Molden [GTO] requires atom-centered shells; save as .fchk instead)",
                    si + 1,
                    d2.sqrt(),
                    sh.atom_idx + 1
                ));
            }
        }

        // Molden spherical/Cartesian tags apply globally per angular momentum l >= 2.
        let mut pure_by_l: [Option<bool>; 7] = [None; 7];
        for sh in &synced.shells {
            let _ = shell_letter(sh.l)?;
            if sh.l >= 2 {
                let slot = &mut pure_by_l[sh.l as usize];
                if let Some(prev) = *slot
                    && prev != sh.pure
                {
                    return Err(format!(
                        "Cannot export Molden: wavefunction mixes spherical and Cartesian l={} shells",
                        sh.l
                    ));
                }
                *slot = Some(sh.pure);
            }
        }

        let mut shells_per_atom = vec![0usize; atoms.len()];
        for sh in &synced.shells {
            if sh.atom_idx < shells_per_atom.len() {
                shells_per_atom[sh.atom_idx] += 1;
            }
        }

        // Order shells grouped by atom_idx so `[GTO]` declarations and `[MO]` AO indices match
        // even when `wf.shells` interleaves shells across atoms.
        let mut molden_shell_order = Vec::with_capacity(synced.shells.len());
        for atom_idx in 0..atoms.len() {
            for (si, sh) in synced.shells.iter().enumerate() {
                if sh.atom_idx == atom_idx {
                    molden_shell_order.push(si);
                }
            }
        }
        let ao_map = build_ao_transform(
            &wf.shells,
            &synced.shells,
            &molden_shell_order,
            ShellConvention::MoldenStandard,
        );
        let mut out = String::with_capacity(4096 + wf.orbitals.len() * wf.nbf * 28);
        let title_line = if wf.occ_kind == OrbitalOccupationKind::SpinDensity {
            " Exported by CMDView (Unrestricted Natural Spin-Orbitals)"
        } else {
            " Exported by CMDView"
        };
        let _ = writeln!(out, "[Molden Format]\n[Title]\n{title_line}\n");
        if let Some([va, vb, vc]) = cell_vecs {
            out.push_str("[Cell] AU\n");
            for v in [va, vb, vc] {
                let _ = writeln!(
                    out,
                    " {:>20.10} {:>20.10} {:>20.10}",
                    v[0] * ANG_TO_BOHR,
                    v[1] * ANG_TO_BOHR,
                    v[2] * ANG_TO_BOHR
                );
            }
        }
        out.push_str("[Atoms] AU\n");

        for (idx, a) in atoms.iter().enumerate() {
            let z = synced.atomic_nums[idx].max(0);
            let q = synced.nuclear_charges[idx];
            let is_ghost = q.abs() < 1e-9 && shells_per_atom[idx] > 0;
            let label = if is_ghost {
                "Bq"
            } else if !a.s.trim().is_empty() {
                a.s.trim()
            } else {
                "X"
            };
            let z_print = if is_ghost { 0 } else { z };
            let c = synced.coords_bohr[idx];
            let _ = writeln!(
                out,
                "{label:<2} {:>4} {:>3}  {:>20.10} {:>20.10} {:>20.10}",
                idx + 1,
                z_print,
                c[0],
                c[1],
                c[2]
            );
        }

        let pseudo_atoms: Vec<usize> = (0..atoms.len())
            .filter(|&i| {
                let z = synced.atomic_nums[i];
                let q = synced.nuclear_charges[i];
                z >= 1 && q > 0.0 && (z as f64 - q).abs() > 0.5
            })
            .collect();
        if !pseudo_atoms.is_empty() {
            out.push_str("[Pseudo]\n");
            for i in pseudo_atoms {
                let sym = atoms[i].s.trim();
                let _ = writeln!(
                    out,
                    "{sym:<2} {:>4} {:>4}",
                    i + 1,
                    synced.nuclear_charges[i].round() as i64
                );
            }
        }

        out.push_str("[GTO]\n");
        for atom_idx in 0..atoms.len() {
            let _ = writeln!(out, "{:>3} 0", atom_idx + 1);
            for sh in synced.shells.iter().filter(|s| s.atom_idx == atom_idx) {
                let lbl = shell_letter(sh.l)?;
                let _ = writeln!(out, "{lbl} {:>3} 1.00", sh.exps.len());
                for (&exp, &coef) in sh.exps.iter().zip(&sh.raw_coefs) {
                    let _ = writeln!(
                        out,
                        "{} {}",
                        fmt_sci_fixed(exp, 20, 10),
                        fmt_sci_fixed(coef, 20, 10)
                    );
                }
            }
            out.push('\n');
        }

        let any_pure_hi = matches!(pure_by_l[5], Some(true)) || matches!(pure_by_l[6], Some(true));
        match pure_by_l[2] {
            Some(true) => out.push_str("[5D]\n"),
            Some(false) => out.push_str("[6D]\n"),
            None if any_pure_hi => out.push_str("[5D]\n"),
            None => {}
        }
        match pure_by_l[3] {
            Some(true) => out.push_str("[7F]\n"),
            Some(false) => out.push_str("[10F]\n"),
            None if any_pure_hi => out.push_str("[7F]\n"),
            None => {}
        }
        match pure_by_l[4] {
            Some(true) => out.push_str("[9G]\n"),
            Some(false) => out.push_str("[15G]\n"),
            None if any_pure_hi => out.push_str("[9G]\n"),
            None => {}
        }
        match pure_by_l[5] {
            Some(true) => out.push_str("[11H]\n"),
            Some(false) => out.push_str("[21H]\n"),
            None => {}
        }
        match pure_by_l[6] {
            Some(true) => out.push_str("[13I]\n"),
            Some(false) => out.push_str("[28I]\n"),
            None => {}
        }

        if !wf.orbitals.is_empty() {
            out.push_str("[MO]\n");
            for spin in [Spin::Alpha, Spin::Beta] {
                let spin_str = match spin {
                    Spin::Alpha => "Alpha",
                    Spin::Beta => "Beta",
                };
                for mo in wf.orbitals.iter().filter(|o| o.spin == spin) {
                    let sym = if mo.sym.trim().is_empty() {
                        format!("{}a", mo.index_1based)
                    } else {
                        mo.sym.trim().to_string()
                    };
                    let _ = writeln!(out, " Sym= {sym}");
                    let _ = writeln!(out, " Ene= {}", fmt_sci_fixed(mo.energy_eh, 20, 14));
                    let _ = writeln!(out, " Spin= {spin_str}");
                    let _ = writeln!(out, " Occup= {:10.6}", mo.occ);
                    let conv_coefs = transform_mo_coefs(&mo.coefs, &ao_map);
                    for (ao_i, &c) in conv_coefs.iter().enumerate() {
                        let _ = writeln!(out, "{:>4} {}", ao_i + 1, fmt_sci_fixed(c, 22, 14));
                    }
                }
            }
        }

        let with_vibrations = if let Some(v) = matching_vibs {
            append_molden_vibrations(&mut out, &synced.coords_bohr, atoms, v);
            true
        } else {
            false
        };
        return Ok((out, MoldenExportOutcome::Wavefunction { with_vibrations }));
    }

    // Geometry-only (and optional vibrations) Molden export
    let mut out = String::with_capacity(2048);
    out.push_str("[Molden Format]\n[Title]\n Exported by CMDView\n\n");
    if let Some([va, vb, vc]) = cell_vecs {
        out.push_str("[Cell] Angs\n");
        for v in [va, vb, vc] {
            let _ = writeln!(out, " {:>16.10} {:>16.10} {:>16.10}", v[0], v[1], v[2]);
        }
    }
    out.push_str("[Atoms] Angs\n");
    let mut coords_bohr = Vec::with_capacity(atoms.len());
    for (idx, a) in atoms.iter().enumerate() {
        let z = symbol_to_atomic_number(&a.s).max(0);
        let label = if a.s.trim().is_empty() { "X" } else { a.s.trim() };
        let w = world_pos(a, origin);
        let _ = writeln!(
            out,
            "{label:<2} {:>4} {:>3}  {:>16.10} {:>16.10} {:>16.10}",
            idx + 1,
            z,
            w[0] as f64,
            w[1] as f64,
            w[2] as f64
        );
        coords_bohr.push([
            w[0] as f64 * ANG_TO_BOHR,
            w[1] as f64 * ANG_TO_BOHR,
            w[2] as f64 * ANG_TO_BOHR,
        ]);
    }

    if let Some(v) = matching_vibs
        && !topology_changed
    {
        append_molden_vibrations(&mut out, &coords_bohr, atoms, v);
        Ok((out, MoldenExportOutcome::GeometryAndVibrations))
    } else {
        Ok((out, MoldenExportOutcome::GeometryOnly { topology_changed }))
    }
}

pub(crate) fn save_molden(
    path: &Path,
    atoms: &[Atom],
    origin: [f32; 3],
    cell: Option<[f64; 6]>,
    wf: Option<&Wavefunction>,
    vibs: Option<&Vibrations>,
) -> Result<MoldenExportOutcome, String> {
    let (text, outcome) = format_molden(atoms, origin, cell, wf, vibs)?;
    atomic_write(path, text.as_bytes())?;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::{
        basis::{
            Orbital, OrbitalOccupationKind, Shell, ShellConvention, Spin, compute_overlap_matrix,
            max_orthonormality_error,
        },
        grid::{ANG_TO_BOHR, BOHR_TO_ANG, FieldKind},
        orbital_eval::{
            GridQuality, auto_grid_spec, eval_density_from_orbitals_on_grid,
            eval_density_matrix_on_grid, eval_orbital_on_grid,
        },
    };
    use crate::io::{
        formats,
        vibrations::Vibrations,
        volumetric::{
            fchk::parse_fchk_str,
            gbw::parse_gbw_file,
            molden::{load_molden_snapshot, parse_molden_str},
        },
    };

    fn orthonormal_mos(shells: &[Shell]) -> Vec<Vec<f64>> {
        let n: usize = shells.iter().map(Shell::nbf).sum();
        let s = compute_overlap_matrix(shells);
        let mut l = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = s[i * n + j];
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    l[i * n + i] = sum.max(1e-14).sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }
        let mut linv = vec![0.0_f64; n * n];
        for i in 0..n {
            linv[i * n + i] = 1.0 / l[i * n + i];
            for j in 0..i {
                let mut sum = 0.0;
                for k in j..i {
                    sum -= l[i * n + k] * linv[k * n + j];
                }
                linv[i * n + j] = sum / l[i * n + i];
            }
        }
        (0..n).map(|m| linv[m * n..(m + 1) * n].to_vec()).collect()
    }

    fn build_synthetic_s_through_i_wf(
        pure: bool,
        conv: ShellConvention,
        unrestricted: bool,
    ) -> Wavefunction {
        let coords_bohr = vec![[0.12, -0.21, 0.09], [1.65, 0.85, -0.72]];
        let atoms: Vec<Atom> = [("O", coords_bohr[0]), ("H", coords_bohr[1])]
            .into_iter()
            .map(|(sym, b)| Atom {
                s: sym.into(),
                p: [
                    (b[0] * BOHR_TO_ANG) as f32,
                    (b[1] * BOHR_TO_ANG) as f32,
                    (b[2] * BOHR_TO_ANG) as f32,
                ],
            })
            .collect();
        let shells = vec![
            Shell::new(coords_bohr[0], 0, false, conv, vec![8.5, 1.7], &[0.35, 0.75], true, true),
            Shell::new(coords_bohr[0], 1, false, conv, vec![2.4, 0.7], &[0.45, 0.68], true, true),
            Shell::new(coords_bohr[0], 2, pure, conv, vec![1.3], &[1.0], true, true),
            Shell::new(coords_bohr[0], 3, pure, conv, vec![1.05], &[1.0], true, true),
            Shell::new(coords_bohr[0], 4, pure, conv, vec![0.9], &[1.0], true, true),
            Shell::new(coords_bohr[0], 5, pure, conv, vec![0.78], &[1.0], true, true),
            Shell::new(coords_bohr[0], 6, pure, conv, vec![0.66], &[1.0], true, true),
            Shell::new(coords_bohr[1], 0, false, conv, vec![2.1, 0.45], &[0.4, 0.7], true, true),
            Shell::new(coords_bohr[1], 1, false, conv, vec![0.8], &[1.0], true, true),
        ];
        let alpha_mos = orthonormal_mos(&shells);
        let nbf = alpha_mos.len();
        let mut orbitals = Vec::new();
        let n_alpha = 5usize;
        let n_beta = 4usize;
        for (m, coefs) in alpha_mos.iter().enumerate() {
            let occ = if unrestricted {
                if m < n_alpha { 1.0 } else { 0.0 }
            } else if m < n_alpha {
                2.0
            } else {
                0.0
            };
            orbitals.push(Orbital {
                index_1based: m + 1,
                energy_eh: -18.0 + m as f64 * 0.42,
                occ,
                spin: Spin::Alpha,
                sym: String::new(),
                coefs: coefs.clone(),
            });
        }
        if unrestricted {
            let mut beta_mos = alpha_mos;
            beta_mos.reverse();
            for (m, coefs) in beta_mos.into_iter().enumerate() {
                orbitals.push(Orbital {
                    index_1based: m + 1,
                    energy_eh: -17.7 + m as f64 * 0.44,
                    occ: if m < n_beta { 1.0 } else { 0.0 },
                    spin: Spin::Beta,
                    sym: String::new(),
                    coefs,
                });
            }
        }
        let n_beta_out = if unrestricted { n_beta } else { n_alpha };
        Wavefunction {
            atoms,
            coords_bohr,
            nuclear_charges: vec![8.0, 1.0],
            shells,
            nbf,
            n_alpha,
            n_beta: n_beta_out,
            unrestricted,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals,
            densities: Vec::new(),
        }
    }

    #[test]
    fn fchk_and_molden_roundtrip_pure_and_cartesian_s_through_i_shells() {
        for (pure, conv, unrestricted) in [
            (true, ShellConvention::MoldenFlipFg, false),
            (true, ShellConvention::MoldenFlipFg, true),
            (false, ShellConvention::Fchk, false),
            (false, ShellConvention::MoldenStandard, true),
        ] {
            let wf = build_synthetic_s_through_i_wf(pure, conv, unrestricted);
            let spec = auto_grid_spec(&wf.coords_bohr, GridQuality::Coarse);

            let fchk_txt = format_fchk(&wf.atoms, [0.0; 3], None, Some(&wf)).expect("format_fchk");
            let wf_fchk = parse_fchk_str(&fchk_txt).expect("re-parse exported fchk");
            assert_eq!(wf_fchk.nbf, wf.nbf);
            assert_eq!(wf_fchk.unrestricted, unrestricted);
            let err_fa =
                max_orthonormality_error(&wf_fchk.shells, &wf_fchk.orbitals, Spin::Alpha, 16);
            assert!(err_fa < 1e-6, "pure={pure} conv={conv:?} fchk Alpha C^T S C = {err_fa}");
            if unrestricted {
                let err_fb =
                    max_orthonormality_error(&wf_fchk.shells, &wf_fchk.orbitals, Spin::Beta, 16);
                assert!(err_fb < 1e-6, "pure={pure} conv={conv:?} fchk Beta C^T S C = {err_fb}");
            }

            let (molden_txt, outcome) =
                format_molden(&wf.atoms, [0.0; 3], None, Some(&wf), None).expect("format_molden");
            assert_eq!(outcome, MoldenExportOutcome::Wavefunction { with_vibrations: false });
            let wf_mol = parse_molden_str(&molden_txt).expect("re-parse exported molden");
            assert_eq!(wf_mol.nbf, wf.nbf);
            assert_eq!(wf_mol.unrestricted, unrestricted);
            let err_ma =
                max_orthonormality_error(&wf_mol.shells, &wf_mol.orbitals, Spin::Alpha, 16);
            assert!(err_ma < 1e-9, "pure={pure} conv={conv:?} molden Alpha C^T S C = {err_ma}");

            for mo_idx in [0usize, 4, wf.nbf - 1] {
                let g_ref = eval_orbital_on_grid(&wf, mo_idx, spec, "ref".into(), None).unwrap();
                let g_fch =
                    eval_orbital_on_grid(&wf_fchk, mo_idx, spec, "fch".into(), None).unwrap();
                let g_mol =
                    eval_orbital_on_grid(&wf_mol, mo_idx, spec, "mol".into(), None).unwrap();
                let df = g_ref
                    .data
                    .iter()
                    .zip(&g_fch.data)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let dm = g_ref
                    .data
                    .iter()
                    .zip(&g_mol.data)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(df < 1e-5, "pure={pure} conv={conv:?} mo={mo_idx} fchk diff={df}");
                assert!(dm < 1e-5, "pure={pure} conv={conv:?} mo={mo_idx} molden diff={dm}");
            }

            let rho_ref =
                eval_density_from_orbitals_on_grid(&wf, false, spec, "rho".into(), None).unwrap();
            let total_dm = wf_fchk
                .densities
                .iter()
                .find(|d| !d.is_spin)
                .expect("exported Total SCF Density");
            let rho_fch = eval_density_matrix_on_grid(
                &wf_fchk,
                &total_dm.lower_tri,
                FieldKind::Density,
                spec,
                "rho_fch".into(),
                None,
            )
            .unwrap();
            let drho = rho_ref
                .data
                .iter()
                .zip(&rho_fch.data)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(drho < 1e-5, "pure={pure} conv={conv:?} fchk matrix density diff={drho}");
        }
    }

    #[test]
    fn ecp_ghost_unso_and_edited_atom_coordinates_roundtrip_cleanly() {
        // 1. ECP effective nuclear charges (Cu-CH2-Ir with Ir Z=77, nuclear_charge=17.0)
        let wf_ecp =
            parse_gbw_file(Path::new("tests/Orca_gbw/orca-600-rhf.gbw")).expect("orca-600-rhf");
        let fchk_ecp = format_fchk(&wf_ecp.atoms, [0.0; 3], None, Some(&wf_ecp)).unwrap();
        let wf_ecp_fchk = parse_fchk_str(&fchk_ecp).unwrap();
        assert_eq!(wf_ecp_fchk.nuclear_charges, vec![29.0, 6.0, 1.0, 1.0, 17.0]);

        let (molden_ecp, _) =
            format_molden(&wf_ecp.atoms, [0.0; 3], None, Some(&wf_ecp), None).unwrap();
        assert!(molden_ecp.contains("[Pseudo]"), "ECP Molden export must emit [Pseudo]");
        let wf_ecp_mol = parse_molden_str(&molden_ecp).unwrap();
        assert_eq!(wf_ecp_mol.nuclear_charges, vec![29.0, 6.0, 1.0, 1.0, 17.0]);

        // 2. Signed spin-only .unso round-trips spin density without fabricating total density
        let wf_unso =
            parse_gbw_file(Path::new("tests/Orca_gbw/orca_uno.unso")).expect("orca_uno.unso");
        let (molden_unso, _) =
            format_molden(&wf_unso.atoms, [0.0; 3], None, Some(&wf_unso), None).unwrap();
        let wf_unso_mol = parse_molden_str(&molden_unso).unwrap();
        assert_eq!(wf_unso_mol.occ_kind, OrbitalOccupationKind::SpinDensity);
        assert!(!wf_unso_mol.has_total_electron_density());
        assert!(wf_unso_mol.has_spin_density());

        let fchk_unso = format_fchk(&wf_unso.atoms, [0.0; 3], None, Some(&wf_unso)).unwrap();
        let wf_unso_fchk = parse_fchk_str(&fchk_unso).unwrap();
        assert_eq!(wf_unso_fchk.occ_kind, OrbitalOccupationKind::SpinDensity);
        assert!(!wf_unso_fchk.has_total_electron_density());
        assert!(wf_unso_fchk.has_spin_density());

        // 3. Translating atom 0 in scene coordinates shifts atom 0 and its shells in Bohr
        let wf_h2o =
            parse_gbw_file(Path::new("tests/Orca_gbw/raman-orca_rhf.gbw")).expect("raman-orca_rhf");
        let mut moved_atoms = wf_h2o.atoms.clone();
        moved_atoms[0].p[0] += 0.4;
        let expected_x_bohr = moved_atoms[0].p[0] as f64 * ANG_TO_BOHR;

        let fchk_moved = format_fchk(&moved_atoms, [0.0; 3], None, Some(&wf_h2o)).unwrap();
        let wf_f_moved = parse_fchk_str(&fchk_moved).unwrap();
        assert!((wf_f_moved.coords_bohr[0][0] - expected_x_bohr).abs() < 1e-4);
        assert!((wf_f_moved.shells[0].center[0] - expected_x_bohr).abs() < 1e-4);

        let (molden_moved, _) =
            format_molden(&moved_atoms, [0.0; 3], None, Some(&wf_h2o), None).unwrap();
        let wf_m_moved = parse_molden_str(&molden_moved).unwrap();
        assert!((wf_m_moved.coords_bohr[0][0] - expected_x_bohr).abs() < 1e-4);
        assert!((wf_m_moved.shells[0].center[0] - expected_x_bohr).abs() < 1e-4);
    }

    #[test]
    fn no_wavefunction_and_topology_mismatch_follow_approach_2_and_vibrations_roundtrip() {
        let out_path = Path::new("tests/Orca_outputs/raman-orca.out");
        let st = formats::open(out_path).expect("open raman-orca.out");
        let vibs = Vibrations::from_file(out_path).expect("vibrations from raman-orca.out");

        let err_no_wf = format_fchk(&st.atoms, [0.0; 3], None, None).unwrap_err();
        assert!(err_no_wf.contains("no wavefunction loaded"), "err={err_no_wf}");

        let wf_h2o =
            parse_gbw_file(Path::new("tests/Orca_gbw/raman-orca_rhf.gbw")).expect("raman-orca_rhf");
        let err_mismatch =
            format_fchk(&wf_h2o.atoms[..2], [0.0; 3], None, Some(&wf_h2o)).unwrap_err();
        assert!(err_mismatch.contains("no longer match"), "err={err_mismatch}");

        let (mol_mismatch, out_mismatch) =
            format_molden(&wf_h2o.atoms[..2], [0.0; 3], None, Some(&wf_h2o), None).unwrap();
        assert_eq!(
            out_mismatch,
            MoldenExportOutcome::GeometryOnly {
                topology_changed: true
            }
        );
        assert!(!mol_mismatch.contains("[GTO]") && !mol_mismatch.contains("[MO]"));

        let (mol_vib, out_vib) =
            format_molden(&st.atoms, [0.0; 3], None, None, Some(&vibs)).expect("molden geom+vibs");
        assert_eq!(out_vib, MoldenExportOutcome::GeometryAndVibrations);
        assert!(!mol_vib.contains("[GTO]") && mol_vib.contains("[FREQ]"));

        let tmp = std::env::temp_dir().join(format!("cmdview_wf_exp_{}.molden", std::process::id()));
        std::fs::write(&tmp, &mol_vib).unwrap();
        let (re_st, re_wf) = load_molden_snapshot(&tmp).expect("reload geom+vib molden");
        assert_eq!(re_st.atoms.len(), st.atoms.len());
        assert!(re_wf.is_none(), "geometry+vibrations Molden must not fabricate a wavefunction");
        let re_vibs = Vibrations::from_file(&tmp).expect("reload Molden vibrations");
        assert_eq!(re_vibs.modes.len(), vibs.modes.len());
        for (orig_m, re_m) in vibs.modes.iter().zip(&re_vibs.modes) {
            assert!((re_m.freq_cm1 - orig_m.freq_cm1).abs() < 0.05);
            assert!(
                (re_m.ir_intensity.unwrap_or(0.0) - orig_m.ir_intensity.unwrap_or(0.0)).abs() < 0.05
            );
            assert!(
                (re_m.raman_activity.unwrap_or(0.0) - orig_m.raman_activity.unwrap_or(0.0)).abs()
                    < 0.05
            );
            for (da, db) in orig_m.disp.iter().zip(&re_m.disp) {
                for axis in 0..3 {
                    assert!((da[axis] - db[axis]).abs() < 1e-4);
                }
            }
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn review_fixes_rohf_spin_density_interleaved_shells_bq_ghost_uno_and_unnorm_shells() {
        // 1. Restricted open-shell ROHF (!unrestricted, n_alpha = 2, n_beta = 1, occ = [2.0, 1.0, 0.0]):
        //    exported .fchk Spin SCF Density must integrate to ~1.0 (singly occupied SOMO only),
        //    NEVER 3.0 (total electron density)!
        //    Also includes interleaved shell ordering (atom 0 s, atom 1 s, atom 0 p) and
        //    non-unit contracted shell (`renorm_contracted = false`, `ao_scale != 1.0`) + Bq/X ghost match.
        let coords_bohr = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 3.2]];
        let wf_atoms = vec![
            Atom {
                s: "Li".into(),
                p: [0.0, 0.0, 0.0],
            },
            Atom {
                s: "Bq".into(),
                p: [0.0, 0.0, (3.2 * BOHR_TO_ANG) as f32],
            },
        ];
        // Scene atoms use "X" for the Z=0 ghost (as produced by parse_fchk_str) while wf uses "Bq".
        let scene_atoms = vec![
            wf_atoms[0].clone(),
            Atom {
                s: "X".into(),
                p: wf_atoms[1].p,
            },
        ];
        // Interleaved shells: atom 0 (s, non-unit contraction), atom 1 (s, ghost), atom 0 (p)
        let shells = vec![
            Shell::new(
                coords_bohr[0],
                0,
                false,
                ShellConvention::MoldenStandard,
                vec![2.4, 0.65],
                &[0.8, 0.9],
                true,
                false, // non-unit contracted axial self-overlap -> ao_scale != 1.0
            ),
            Shell::new(
                coords_bohr[1],
                0,
                false,
                ShellConvention::MoldenStandard,
                vec![0.5],
                &[1.0],
                true,
                true,
            ),
            Shell::new(
                coords_bohr[0],
                1,
                false,
                ShellConvention::MoldenStandard,
                vec![0.9],
                &[1.0],
                true,
                true,
            ),
        ];
        let mos = orthonormal_mos(&shells);
        let nbf = mos.len(); // 1 + 1 + 3 = 5
        let rohf_occ = [2.0, 1.0, 0.0, 0.0, 0.0];
        let rohf_orbs: Vec<Orbital> = mos
            .iter()
            .enumerate()
            .map(|(i, c)| Orbital {
                index_1based: i + 1,
                energy_eh: -2.5 + i as f64 * 0.5,
                occ: rohf_occ[i],
                spin: Spin::Alpha,
                sym: String::new(),
                coefs: c.clone(),
            })
            .collect();
        let wf_rohf = Wavefunction {
            atoms: wf_atoms.clone(),
            coords_bohr: coords_bohr.clone(),
            nuclear_charges: vec![3.0, 0.0],
            shells: shells.clone(),
            nbf,
            n_alpha: 2,
            n_beta: 1,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: rohf_orbs,
            densities: Vec::new(),
        };
        let spec = auto_grid_spec(&coords_bohr, GridQuality::Medium);

        let fchk_rohf =
            format_fchk(&scene_atoms, [0.0; 3], None, Some(&wf_rohf)).expect("ROHF + Bq/X fchk export");
        let wf_rohf_fchk = parse_fchk_str(&fchk_rohf).expect("re-parse ROHF fchk");
        let tot_dm = wf_rohf_fchk
            .densities
            .iter()
            .find(|d| !d.is_spin)
            .expect("ROHF Total SCF Density");
        let spin_dm = wf_rohf_fchk
            .densities
            .iter()
            .find(|d| d.is_spin)
            .expect("ROHF Spin SCF Density");
        let tot_grid = eval_density_matrix_on_grid(
            &wf_rohf_fchk,
            &tot_dm.lower_tri,
            FieldKind::Density,
            spec,
            "tot".into(),
            None,
        )
        .unwrap();
        let spin_grid = eval_density_matrix_on_grid(
            &wf_rohf_fchk,
            &spin_dm.lower_tri,
            FieldKind::SpinDensity,
            spec,
            "spin".into(),
            None,
        )
        .unwrap();
        assert!(
            (tot_grid.integrate() - 3.0).abs() < 0.08,
            "ROHF total integral = {}",
            tot_grid.integrate()
        );
        assert!(
            (spin_grid.integrate() - 1.0).abs() < 0.05,
            "ROHF spin integral must be ~1.0 (not 3.0 total density), got {}",
            spin_grid.integrate()
        );

        // Interleaved shells + Bq ghost + non-unit contraction round-trip through Molden
        let (mol_rohf, _) =
            format_molden(&scene_atoms, [0.0; 3], None, Some(&wf_rohf), None).expect("ROHF molden");
        assert!(mol_rohf.contains("Bq "), "ghost center must emit Bq in Molden");
        let wf_rohf_mol = parse_molden_str(&mol_rohf).expect("re-parse interleaved Molden");
        let err_interleaved =
            max_orthonormality_error(&wf_rohf_mol.shells, &wf_rohf_mol.orbitals, Spin::Alpha, nbf);
        assert!(
            err_interleaved < 1e-9,
            "interleaved Molden C^T S C error = {err_interleaved}"
        );
        for mo_i in 0..nbf {
            let g0 = eval_orbital_on_grid(&wf_rohf, mo_i, spec, "g0".into(), None).unwrap();
            let gm = eval_orbital_on_grid(&wf_rohf_mol, mo_i, spec, "gm".into(), None).unwrap();
            let diff = g0
                .data
                .iter()
                .zip(&gm.data)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(diff < 1e-5, "interleaved Molden MO {mo_i} grid diff = {diff}");
        }

        // 2. Restricted fractional natural orbitals (.uno with odd electrons): must preserve
        //    fractional Total SCF Density and omit fabricated Spin SCF Density in .fchk
        let uno_occ = [1.82, 0.94, 0.24, 0.0, 0.0];
        let mut wf_uno = wf_rohf.clone();
        for (o, &occ) in wf_uno.orbitals.iter_mut().zip(&uno_occ) {
            o.occ = occ;
        }
        let fchk_uno = format_fchk(&scene_atoms, [0.0; 3], None, Some(&wf_uno)).unwrap();
        let wf_uno_fchk = parse_fchk_str(&fchk_uno).unwrap();
        assert!(
            !wf_uno_fchk.densities.iter().any(|d| d.is_spin),
            "restricted fractional .uno must not emit fabricated Spin SCF Density"
        );
        let uno_tot = wf_uno_fchk.densities.iter().find(|d| !d.is_spin).unwrap();
        let g_uno_ref =
            eval_density_from_orbitals_on_grid(&wf_uno, false, spec, "uno_ref".into(), None)
                .unwrap();
        let g_uno_fch = eval_density_matrix_on_grid(
            &wf_uno_fchk,
            &uno_tot.lower_tri,
            FieldKind::Density,
            spec,
            "uno_fch".into(),
            None,
        )
        .unwrap();
        let uno_diff = g_uno_ref
            .data
            .iter()
            .zip(&g_uno_fch.data)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(uno_diff < 1e-5, "fractional .uno Total SCF Density diff = {uno_diff}");

        // 3. Open-shell signed .unso spin-density integral parity (< 1e-4) across .fchk & .molden
        let signed_occ = [0.85, 0.45, -0.30, 0.0, 0.0];
        let mut wf_signed_unso = wf_rohf;
        wf_signed_unso.n_alpha = 0;
        wf_signed_unso.n_beta = 0;
        wf_signed_unso.occ_kind = OrbitalOccupationKind::SpinDensity;
        for (o, &occ) in wf_signed_unso.orbitals.iter_mut().zip(&signed_occ) {
            o.occ = occ;
        }
        let g_spin_ref = eval_density_from_orbitals_on_grid(
            &wf_signed_unso,
            true,
            spec,
            "s_ref".into(),
            None,
        )
        .unwrap();
        let (mol_su, _) =
            format_molden(&scene_atoms, [0.0; 3], None, Some(&wf_signed_unso), None).unwrap();
        let wf_su_mol = parse_molden_str(&mol_su).unwrap();
        let g_spin_mol =
            eval_density_from_orbitals_on_grid(&wf_su_mol, true, spec, "s_mol".into(), None)
                .unwrap();
        let fchk_su = format_fchk(&scene_atoms, [0.0; 3], None, Some(&wf_signed_unso)).unwrap();
        let wf_su_fch = parse_fchk_str(&fchk_su).unwrap();
        let su_dm = wf_su_fch.densities.iter().find(|d| d.is_spin).unwrap();
        let g_spin_fch = eval_density_matrix_on_grid(
            &wf_su_fch,
            &su_dm.lower_tri,
            FieldKind::SpinDensity,
            spec,
            "s_fch".into(),
            None,
        )
        .unwrap();
        assert!((g_spin_ref.integrate() - g_spin_mol.integrate()).abs() < 1e-4);
        assert!((g_spin_ref.integrate() - g_spin_fch.integrate()).abs() < 1e-4);
    }

    #[test]
    fn periodic_cell_roundtrips_in_fchk_and_molden_wavefunction_and_geometry_modes() {
        use crate::io::volumetric::fchk::load_fchk_snapshot;

        let triclinic = [9.42, 11.15, 13.68, 82.5, 97.25, 108.4];
        let wf_h2o =
            parse_gbw_file(Path::new("tests/Orca_gbw/raman-orca_rhf.gbw")).expect("raman-orca_rhf");
        let tmp_dir =
            std::env::temp_dir().join(format!("cmdview_pbc_wf_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        // 1. Periodic .fchk (`Number of translation vectors = 3` + `Translation vectors` in Bohr)
        let fchk_pbc_path = tmp_dir.join("pbc_water.fchk");
        save_fchk(
            &fchk_pbc_path,
            &wf_h2o.atoms,
            [0.0; 3],
            Some(triclinic),
            Some(&wf_h2o),
        )
        .expect("save periodic fchk");
        let fchk_txt = std::fs::read_to_string(&fchk_pbc_path).unwrap();
        assert!(fchk_txt.contains("Number of translation vectors"));
        assert!(fchk_txt.contains("Translation vectors"));
        let (st_fchk, _) = load_fchk_snapshot(&fchk_pbc_path).expect("reload periodic fchk");
        let re_fchk_cell = st_fchk.cell.expect("periodic fchk must populate Structure.cell");
        for i in 0..6 {
            assert!(
                (re_fchk_cell[i] - triclinic[i]).abs() < 1e-5,
                "fchk cell[{i}]: {} vs {}",
                re_fchk_cell[i],
                triclinic[i]
            );
        }

        // Non-periodic .fchk must emit `Number of translation vectors = 0` and reload with `cell == None`
        let fchk_mol_path = tmp_dir.join("mol_water.fchk");
        save_fchk(&fchk_mol_path, &wf_h2o.atoms, [0.0; 3], None, Some(&wf_h2o)).unwrap();
        let (st_mol_fchk, _) = load_fchk_snapshot(&fchk_mol_path).unwrap();
        assert!(st_mol_fchk.cell.is_none());

        // 2. Periodic wavefunction .molden (`[Cell] AU` + `[Atoms] AU`)
        let molden_wf_path = tmp_dir.join("pbc_wf.molden");
        save_molden(
            &molden_wf_path,
            &wf_h2o.atoms,
            [0.0; 3],
            Some(triclinic),
            Some(&wf_h2o),
            None,
        )
        .expect("save periodic wavefunction molden");
        let (st_mwf, src_mwf) =
            load_molden_snapshot(&molden_wf_path).expect("reload periodic wf molden");
        assert!(src_mwf.is_some());
        let re_mwf_cell = st_mwf.cell.expect("periodic wf molden must populate Structure.cell");
        for i in 0..6 {
            assert!(
                (re_mwf_cell[i] - triclinic[i]).abs() < 1e-5,
                "wf molden cell[{i}]: {} vs {}",
                re_mwf_cell[i],
                triclinic[i]
            );
        }

        // 3. Periodic geometry-only .molden (`[Cell] Angs` + `[Atoms] Angs`, e.g. from CIF/POSCAR)
        let cif_st = formats::open(Path::new("tests/CP2K/Uracil.cif")).expect("open Uracil.cif");
        let cif_cell = cif_st.cell.expect("Uracil.cif cell");
        let molden_geo_path = tmp_dir.join("uracil_pbc.molden");
        save_molden(
            &molden_geo_path,
            &cif_st.atoms,
            [0.0; 3],
            Some(cif_cell),
            None,
            None,
        )
        .expect("save periodic geometry molden");
        let (st_mgeo, src_mgeo) =
            load_molden_snapshot(&molden_geo_path).expect("reload periodic geom molden");
        assert!(src_mgeo.is_none());
        let re_mgeo_cell = st_mgeo.cell.expect("periodic geom molden cell");
        for i in 0..6 {
            assert!((re_mgeo_cell[i] - cif_cell[i]).abs() < 1e-5);
        }

        // 4. CP2K-style `[Cell]` variants: unit line `Angs` / `AU` on next line, bare `[Cell]`
        //    inheriting `[Atoms] AU`, and 6-parameter `[Cell]` (`a b c alpha beta gamma`)
        let cp2k_next_line_au = concat!(
            "[Molden Format]\n",
            "[Cell]\n",
            "AU\n",
            "  10.00000000   0.00000000   0.00000000\n",
            "   0.00000000  12.00000000   0.00000000\n",
            "   0.00000000   0.00000000  14.00000000\n",
            "[Atoms] AU\n",
            "H  1  1  0.0  0.0  0.0\n",
        );
        let cp2k_path = tmp_dir.join("cp2k_au.molden");
        std::fs::write(&cp2k_path, cp2k_next_line_au).unwrap();
        let (st_cp2k, _) = load_molden_snapshot(&cp2k_path).unwrap();
        let c_cp2k = st_cp2k.cell.expect("CP2K [Cell] AU next-line format");
        assert!((c_cp2k[0] - 10.0 * BOHR_TO_ANG).abs() < 1e-5);
        assert!((c_cp2k[1] - 12.0 * BOHR_TO_ANG).abs() < 1e-5);
        assert!((c_cp2k[2] - 14.0 * BOHR_TO_ANG).abs() < 1e-5);

        let six_param_molden = concat!(
            "[Molden Format]\n",
            "[Cell]\n",
            " 8.50  9.25  11.00  90.0  101.5  90.0\n",
            "[Atoms] Angs\n",
            "H  1  1  0.0  0.0  0.0\n",
        );
        let six_path = tmp_dir.join("six_param.molden");
        std::fs::write(&six_path, six_param_molden).unwrap();
        let (st_six, _) = load_molden_snapshot(&six_path).unwrap();
        let c_six = st_six.cell.expect("6-parameter [Cell]");
        assert!((c_six[0] - 8.50).abs() < 1e-6 && (c_six[4] - 101.5).abs() < 1e-6);

        // `[Cell (AU)]` with unit inside the brackets
        let bracket_au_molden = concat!(
            "[Molden Format]\n",
            "[Cell (AU)]\n",
            "  10.0  0.0  0.0\n",
            "   0.0 11.0  0.0\n",
            "   0.0  0.0 12.0\n",
            "[Atoms] Angs\n",
            "H  1  1  0.0  0.0  0.0\n",
        );
        let bracket_au_path = tmp_dir.join("bracket_au.molden");
        std::fs::write(&bracket_au_path, bracket_au_molden).unwrap();
        let (st_bau, _) = load_molden_snapshot(&bracket_au_path).unwrap();
        let c_bau = st_bau.cell.expect("[Cell (AU)]");
        assert!(
            (c_bau[0] - 10.0 * BOHR_TO_ANG).abs() < 1e-5,
            "expected Bohr->Ang scaling for [Cell (AU)], got {}",
            c_bau[0]
        );

        // 5. Periodic Molden with `[PBC]` + `[Cell] (Angs)` + trailing `[KMesh]`/`[KPoint]`/`[KMO]`
        //    (self-contained inline fixture so CI never depends on git-ignored local files)
        let inline_pbc_molden = concat!(
            "[Molden Format]\n",
            "[Title]\n",
            " Synthetic periodic k-mesh Molden test\n",
            "[Atoms] (Angs)\n",
            "H  1  1  1.100000  4.000000  4.000000\n",
            "H  2  1  1.900000  4.000000  4.000000\n",
            "[GTO]\n",
            "1 0\n",
            " s 1 1.00\n",
            "    1.200000  1.000000\n\n",
            "2 0\n",
            " s 1 1.00\n",
            "    1.200000  1.000000\n\n",
            "[MO]\n",
            " Sym= 1a\n",
            " Ene= -0.550000\n",
            " Spin= Alpha\n",
            " Occup= 2.000000\n",
            " 1  0.600000\n",
            " 2  0.600000\n",
            "[PBC]\n",
            "version 1\n",
            "periodic T T T\n",
            "[Cell] (Angs)\n",
            "   3.2000000000   0.0000000000   0.0000000000\n",
            "   0.0000000000   7.5000000000   0.0000000000\n",
            "   0.0000000000   0.0000000000   7.5000000000\n",
            "[KMesh]\n",
            "2 1 1 gamma\n",
            "[KPoint]\n",
            "1  0.000000  0.000000  0.000000  0.500000\n",
            "2  0.500000  0.000000  0.000000  0.500000\n",
            "[KMO]\n",
            " K= 2\n",
            " Sym= 1k\n",
            " Ene= -0.480000\n",
            " Spin= Alpha\n",
            " Occup= 2.000000\n",
            " 1  0.600000  0.000000\n",
            " 2 -0.600000  0.000000\n",
        );
        let pbc_h2_fixture = tmp_dir.join("synthetic_pbc_kmo.molden");
        std::fs::write(&pbc_h2_fixture, inline_pbc_molden).unwrap();
        let (st_h2_pbc, src_h2_pbc) =
            load_molden_snapshot(&pbc_h2_fixture).expect("open synthetic periodic kmo molden");
        assert_eq!(st_h2_pbc.atoms.len(), 2);
        let h2_cell = st_h2_pbc.cell.expect("periodic kmo molden cell");
        assert_eq!(h2_cell, [3.2, 7.5, 7.5, 90.0, 90.0, 90.0]);
        let Some(crate::io::volumetric::FieldSource::Wavefunction(wf_h2_pbc)) = src_h2_pbc else {
            panic!("expected Wavefunction from synthetic periodic kmo molden");
        };
        let h2_fchk_out = tmp_dir.join("pbc_h2_chain.fchk");
        save_fchk(
            &h2_fchk_out,
            &st_h2_pbc.atoms,
            [0.0; 3],
            st_h2_pbc.cell,
            Some(&wf_h2_pbc),
        )
        .expect("export periodic H2 to fchk");
        let (re_h2_fchk, _) = load_fchk_snapshot(&h2_fchk_out).expect("reload periodic H2 fchk");
        let re_h2_cell = re_h2_fchk.cell.expect("reloaded periodic H2 fchk cell");
        for i in 0..6 {
            assert!((re_h2_cell[i] - h2_cell[i]).abs() < 1e-5);
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn molden_vibrations_preserve_missing_ir_and_raman_intensities_without_zeroing() {
        use crate::io::trajectory::Program;
        use crate::io::vibrations::{SpectrumKind, VibMode};

        let atoms = vec![
            Atom { s: "H".into(), p: [0.0, 0.0, 0.0] },
            Atom { s: "H".into(), p: [0.0, 0.0, 0.74] },
        ];
        // 1. Trailing missing IR intensity: [Some(42.5), None]
        let vibs_trailing = Vibrations {
            program: Program::Molden,
            base_atoms: atoms.clone(),
            modes: vec![
                VibMode {
                    index: 1,
                    freq_cm1: 1500.0,
                    symmetry: "A".into(),
                    ir_intensity: Some(42.5),
                    raman_activity: None,
                    disp: vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
                },
                VibMode {
                    index: 2,
                    freq_cm1: 3200.0,
                    symmetry: "A".into(),
                    ir_intensity: None,
                    raman_activity: None,
                    disp: vec![[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
                },
            ],
        };
        let (txt1, _) = format_molden(&atoms, [0.0; 3], None, None, Some(&vibs_trailing)).unwrap();
        let re1 = Vibrations::from_bytes(txt1.as_bytes()).expect("reload trailing-None vibs");
        assert_eq!(re1.modes.len(), 2);
        assert_eq!(re1.modes[0].ir_intensity, Some(42.5));
        assert_eq!(
            re1.modes[1].ir_intensity, None,
            "missing IR intensity must remain None rather than becoming Some(0.0)"
        );
        assert_eq!(re1.mode_intensity(&re1.modes[1], SpectrumKind::Ir), 1.0);

        // 2. Interior missing IR + mixed partial Raman: mode 0 (None, Some(12.0)), mode 1 (Some(18.0), None)
        let vibs_mixed = Vibrations {
            program: Program::Molden,
            base_atoms: atoms.clone(),
            modes: vec![
                VibMode {
                    index: 1,
                    freq_cm1: 1200.0,
                    symmetry: "A".into(),
                    ir_intensity: None,
                    raman_activity: Some(12.0),
                    disp: vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
                },
                VibMode {
                    index: 2,
                    freq_cm1: 2400.0,
                    symmetry: "A".into(),
                    ir_intensity: Some(18.0),
                    raman_activity: None,
                    disp: vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
                },
            ],
        };
        let (txt2, _) = format_molden(&atoms, [0.0; 3], None, None, Some(&vibs_mixed)).unwrap();
        let re2 = Vibrations::from_bytes(txt2.as_bytes()).expect("reload mixed-None vibs");
        assert_eq!(re2.modes[0].ir_intensity, None);
        assert_eq!(re2.modes[0].raman_activity, Some(12.0));
        assert_eq!(re2.modes[1].ir_intensity, Some(18.0));
        assert_eq!(re2.modes[1].raman_activity, None);
    }

    #[test]
    fn molden_export_rejects_matrix_only_density_and_reloaded_unso_fchk() {
        use crate::chem::basis::{DensityMatrix, Orbital};
        use crate::io::volumetric::fchk::parse_fchk_str;

        let atoms = vec![Atom { s: "H".into(), p: [0.0, 0.0, 0.0] }];
        let sh = Shell::new(
            [0.0, 0.0, 0.0],
            0,
            false,
            ShellConvention::MoldenStandard,
            vec![1.0],
            &[1.0],
            true,
            true,
        );

        // 1. Density-only wavefunction (no orbitals, non-zero Total SCF Density)
        let wf_dm_only = Wavefunction {
            atoms: atoms.clone(),
            coords_bohr: vec![[0.0, 0.0, 0.0]],
            nuclear_charges: vec![1.0],
            shells: vec![sh.clone()],
            nbf: 1,
            n_alpha: 1,
            n_beta: 0,
            unrestricted: true,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: Vec::new(),
            densities: vec![DensityMatrix {
                label: "Total SCF Density".into(),
                is_spin: false,
                lower_tri: vec![1.0],
            }],
        };
        assert!(
            format_molden(&atoms, [0.0; 3], None, Some(&wf_dm_only), None).is_err(),
            "density-only wavefunction without orbitals must not silently discard density on Molden export"
        );

        // 2. Radical UNSO -> exported to FCHK -> reloaded (all orbital occ == 0, spin density in matrix) -> Molden
        let wf_rad_unso = Wavefunction {
            atoms: atoms.clone(),
            coords_bohr: vec![[0.0, 0.0, 0.0]],
            nuclear_charges: vec![1.0],
            shells: vec![sh],
            nbf: 1,
            n_alpha: 0,
            n_beta: 0,
            unrestricted: false,
            occ_kind: OrbitalOccupationKind::SpinDensity,
            orbitals: vec![Orbital {
                index_1based: 1,
                energy_eh: 0.0,
                occ: 1.0,
                spin: Spin::Alpha,
                sym: "1a".into(),
                coefs: vec![1.0],
            }],
            densities: Vec::new(),
        };
        let fchk_txt = format_fchk(&atoms, [0.0; 3], None, Some(&wf_rad_unso)).unwrap();
        let reloaded_fchk = parse_fchk_str(&fchk_txt).expect("reload UNSO FCHK");
        assert!(reloaded_fchk.has_spin_density());
        assert!(
            format_molden(&atoms, [0.0; 3], None, Some(&reloaded_fchk), None).is_err(),
            "reloaded UNSO FCHK with matrix-only Spin SCF Density must be rejected on Molden export"
        );
    }

    #[test]
    fn molden_export_rejects_off_atom_basis_shell_centers() {
        use crate::chem::basis::Orbital;

        let atoms = vec![Atom { s: "H".into(), p: [0.0, 0.0, 0.0] }];
        let off_center_shell = Shell::new(
            [1.0, 0.0, 0.0], // 1.0 Bohr off the H nucleus at [0, 0, 0]
            0,
            false,
            ShellConvention::Fchk,
            vec![1.0],
            &[1.0],
            true,
            true,
        );
        let wf_off = Wavefunction {
            atoms: atoms.clone(),
            coords_bohr: vec![[0.0, 0.0, 0.0]],
            nuclear_charges: vec![1.0],
            shells: vec![off_center_shell],
            nbf: 1,
            n_alpha: 1,
            n_beta: 0,
            unrestricted: true,
            occ_kind: OrbitalOccupationKind::TotalElectron,
            orbitals: vec![Orbital {
                index_1based: 1,
                energy_eh: -0.5,
                occ: 1.0,
                spin: Spin::Alpha,
                sym: "1a".into(),
                coefs: vec![1.0],
            }],
            densities: Vec::new(),
        };
        assert!(
            format_fchk(&atoms, [0.0; 3], None, Some(&wf_off)).is_ok(),
            "FCHK stores per-shell coordinates and must accept off-atom shells"
        );
        let err = format_molden(&atoms, [0.0; 3], None, Some(&wf_off), None)
            .expect_err("Molden [GTO] cannot preserve off-atom shell centers and must error");
        assert!(err.contains("away from atom"), "unexpected error: {err}");
    }
}
