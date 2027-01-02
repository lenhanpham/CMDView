//! Cross-format molecular & calculation metadata extractor for Gaussian, ORCA (`.log`/`.out`,
//! case-insensitive), Molden, and loaded wavefunctions.

mod gaussian;
mod molden;
mod orca;

use crate::chem::{
    Atom,
    basis::{Orbital, Spin, Wavefunction},
    elements,
};
use crate::io::formats::format_id;
use crate::io::text::read_lossy_line;
use crate::io::trajectory::{HARTREE_TO_EV, HARTREE_TO_KCAL};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub const AU_DIPOLE_TO_DEBYE: f64 = 2.541746473;

/// Standard IUPAC atomic weights (amu) for Z = 1..=95 aligned 1:1 with `chem::elements::TABLE`.
const STANDARD_ATOMIC_WEIGHTS: [f64; 95] = [
    1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180, // H..Ne
    22.990, 24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.948, 39.098, 40.078, // Na..Ca
    44.956, 47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38, // Sc..Zn
    69.723, 72.630, 74.922, 78.971, 79.904, 83.798, 85.468, 87.62, 88.906, 91.224, // Ga..Zr
    92.906, 95.95, 98.0, 101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71, // Nb..Sn
    121.76, 127.60, 126.90, 131.29, 132.91, 137.33, 138.91, 140.12, 140.91, 144.24, // Sb..Nd
    145.0, 150.36, 151.96, 157.25, 158.93, 162.50, 164.93, 167.26, 168.93, 173.05, // Pm..Yb
    174.97, 178.49, 180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59, // Lu..Hg
    204.38, 207.2, 208.98, 209.0, 210.0, 222.0, 223.0, 226.0, 227.0, 232.04, // Tl..Th
    231.04, 238.03, 237.0, 244.0, 243.0, // Pa..Am
];

pub(crate) fn atomic_number_of(sym: &str) -> Option<usize> {
    elements::TABLE
        .iter()
        .position(|&(s, _, _, _)| s.eq_ignore_ascii_case(sym))
        .map(|i| i + 1)
}

pub(crate) fn atomic_mass_of(sym: &str) -> f64 {
    atomic_number_of(sym)
        .and_then(|z| STANDARD_ATOMIC_WEIGHTS.get(z - 1).copied())
        .unwrap_or(0.0)
}

pub fn compute_formula_and_mass(atoms: &[Atom]) -> (String, f64) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_mass = 0.0;
    for a in atoms {
        if a.s.is_empty() {
            continue;
        }
        *counts.entry(a.s.clone()).or_insert(0) += 1;
        total_mass += atomic_mass_of(&a.s);
    }
    let mut formula = String::new();
    let append_elem = |out: &mut String, sym: &str, n: usize| {
        out.push_str(sym);
        if n > 1 {
            out.push_str(&n.to_string());
        }
    };
    if let Some(nc) = counts.remove("C") {
        append_elem(&mut formula, "C", nc);
        if let Some(nh) = counts.remove("H") {
            append_elem(&mut formula, "H", nh);
        }
    }
    for (sym, n) in counts {
        append_elem(&mut formula, &sym, n);
    }
    (formula, total_mass)
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChargeScheme {
    pub name: String,
    pub charges: Vec<f64>,
    pub aux_label: Option<&'static str>,
    pub aux_values: Vec<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ThermoSummary {
    pub temperature_k: Option<f64>,
    pub pressure_atm: Option<f64>,
    pub zpe_eh: Option<f64>,
    pub sum_zpe_eh: Option<f64>,
    pub thermal_energy_eh: Option<f64>,
    pub enthalpy_eh: Option<f64>,
    pub entropy_ts_eh: Option<f64>,
    pub gibbs_eh: Option<f64>,
    pub imag_modes: Option<usize>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct OptConvergenceItem {
    pub name: String,
    pub value: f64,
    pub threshold: Option<f64>,
    pub converged: Option<bool>,
}

#[derive(Clone, Debug, Default)]
pub struct MolecularProperties {
    pub program: Option<String>,
    pub calc_type: Option<String>,
    pub method: Option<String>,
    pub scf_reference: Option<String>,
    pub basis: Option<String>,
    pub solvation: Option<String>,
    pub route_or_keywords: Option<String>,
    pub status: Option<String>,

    pub formula: Option<String>,
    pub mass_amu: Option<f64>,
    pub charge: Option<i32>,
    pub multiplicity: Option<u32>,
    pub alpha_electrons: Option<f64>,
    pub beta_electrons: Option<f64>,
    pub total_electrons: Option<f64>,
    pub point_group: Option<String>,
    pub rot_constants_ghz: Option<[f64; 3]>,

    pub n_basis: Option<usize>,
    pub n_primitives: Option<usize>,
    pub n_mos: Option<usize>,
    pub homo_eh: Option<f64>,
    pub lumo_eh: Option<f64>,
    pub beta_homo_eh: Option<f64>,
    pub beta_lumo_eh: Option<f64>,
    pub non_canonical_orbitals: bool,
    pub wavefunction_source: Option<String>,

    pub scf_energy_eh: Option<f64>,
    pub final_energy_eh: Option<f64>,
    pub final_energy_label: Option<String>,
    pub nuclear_repulsion_eh: Option<f64>,
    pub dispersion_eh: Option<f64>,

    pub thermo: ThermoSummary,

    pub dipole_debye: Option<[f64; 3]>,
    pub dipole_total_debye: Option<f64>,
    pub iso_polarizability_au: Option<f64>,

    pub opt_converged: Option<bool>,
    pub opt_steps: Option<usize>,
    pub opt_items: Vec<OptConvergenceItem>,

    pub atom_symbols: Vec<String>,
    pub atom_coords_ang: Vec<[f32; 3]>,
    pub charge_sets: Vec<ChargeScheme>,
    pub forces_eh_bohr: Vec<[f64; 3]>,
}

pub(crate) fn upsert_charge_scheme(sets: &mut Vec<ChargeScheme>, scheme: ChargeScheme) {
    if scheme.charges.is_empty() {
        return;
    }
    if let Some(existing) = sets
        .iter_mut()
        .find(|s| s.name.eq_ignore_ascii_case(&scheme.name))
    {
        *existing = scheme;
    } else {
        sets.push(scheme);
    }
}

pub fn is_non_canonical_wf_ext(ext_or_id: &str) -> bool {
    matches!(
        ext_or_id.to_ascii_lowercase().as_str(),
        "loc" | "uno" | "unso" | "uco" | "mp2nat" | "nat" | "nto"
    )
}

pub(crate) fn evaluate_canonical_frontier_orbitals(
    orbitals: &[Orbital],
    unrestricted: bool,
    force_non_canonical: bool,
) -> (Option<f64>, Option<f64>, Option<f64>, Option<f64>, bool) {
    if force_non_canonical || orbitals.is_empty() {
        return (None, None, None, None, force_non_canonical);
    }
    let full_occ = if unrestricted { 1.0 } else { 2.0 };
    for o in orbitals {
        if o.occ < -0.02
            || o.occ > full_occ + 0.02
            || (o.occ - o.occ.round()).abs() > 0.02
        {
            return (None, None, None, None, true);
        }
    }
    let frontier_for_spin = |spin: Spin| -> (Option<f64>, Option<f64>) {
        let mut homo: Option<f64> = None;
        let mut lumo: Option<f64> = None;
        for o in orbitals.iter().filter(|o| !unrestricted || o.spin == spin) {
            if o.occ >= 0.5 {
                homo = Some(homo.map_or(o.energy_eh, |prev| prev.max(o.energy_eh)));
            } else {
                lumo = Some(lumo.map_or(o.energy_eh, |prev| prev.min(o.energy_eh)));
            }
        }
        match (homo, lumo) {
            (Some(h), Some(l)) if h.abs() < 1e-12 && l.abs() < 1e-12 => (None, None),
            (Some(h), None) if h.abs() < 1e-12 => (None, None),
            pair => pair,
        }
    };
    let (ah, al) = frontier_for_spin(Spin::Alpha);
    let (bh, bl) = if unrestricted {
        frontier_for_spin(Spin::Beta)
    } else {
        (None, None)
    };
    let all_zero = ah.is_none() && al.is_none() && bh.is_none() && bl.is_none();
    (ah, al, bh, bl, all_zero)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QmLogKind {
    Gaussian,
    Orca,
}

fn detect_qm_log_kind<R: BufRead>(reader: &mut R) -> Option<QmLogKind> {
    let mut raw = Vec::with_capacity(256);
    for _ in 0..2_000 {
        let Some(line) = read_lossy_line(reader, &mut raw) else {
            break;
        };
        if line.contains("Entering Gaussian System")
            || line.contains("Entering Link 1")
            || line.contains("Gaussian 16")
            || line.contains("Gaussian 09")
            || line.contains("Gaussian 03")
            || line.contains("Gaussian 98")
            || line.contains("SCF Done:")
            || matches!(
                line.trim(),
                "Standard orientation:" | "Input orientation:" | "Z-Matrix orientation:"
            )
        {
            return Some(QmLogKind::Gaussian);
        }
        if line.contains("O   R   C   A")
            || line.contains("CARTESIAN COORDINATES (ANGSTROEM)")
            || line.contains("FINAL SINGLE POINT ENERGY")
            || line.contains("ORCA TERMINATED NORMALLY")
        {
            return Some(QmLogKind::Orca);
        }
    }
    None
}

pub fn has_metadata_fast(path: Option<&Path>, has_wavefunction: bool) -> bool {
    if has_wavefunction {
        return true;
    }
    let Some(p) = path else {
        return false;
    };
    match format_id(p).as_str() {
        "molden" | "molf" | "mold" | "fchk" | "fch" | "gbw" | "uno" | "unso" | "qro" | "loc"
        | "uco" | "mp2nat" | "nat" | "nto" => std::fs::metadata(p).is_ok_and(|m| m.len() > 0),
        "log" | "out" => {
            let Ok(file) = File::open(p) else {
                return false;
            };
            let mut reader = BufReader::with_capacity(16 * 1024, file.take(64 * 1024));
            detect_qm_log_kind(&mut reader).is_some()
        }
        _ => false,
    }
}

#[cfg(test)]
pub fn from_file(path: &Path) -> Option<MolecularProperties> {
    from_file_with_wf(path, None)
}

pub fn from_file_with_wf(
    path: &Path,
    loaded_wf: Option<&Wavefunction>,
) -> Option<MolecularProperties> {
    match format_id(path).as_str() {
        "log" | "out" => {
            let mut file = File::open(path).ok()?;
            let kind = {
                let mut probe = BufReader::with_capacity(16 * 1024, (&mut file).take(64 * 1024));
                detect_qm_log_kind(&mut probe)?
            };
            file.seek(SeekFrom::Start(0)).ok()?;
            let mut reader = BufReader::with_capacity(64 * 1024, file);
            match kind {
                QmLogKind::Gaussian => gaussian::parse_gaussian_properties(&mut reader),
                QmLogKind::Orca => orca::parse_orca_properties(&mut reader),
            }
        }
        "molden" | "molf" | "mold" => {
            let file = File::open(path).ok()?;
            let mut reader = BufReader::with_capacity(64 * 1024, file);
            molden::parse_molden_properties_with_wf(&mut reader, loaded_wf)
        }
        _ => None,
    }
}

impl MolecularProperties {
    pub fn enrich_from_molecule_and_wavefunction(
        &mut self,
        atoms: &[Atom],
        wf: Option<&Wavefunction>,
        wf_format_id: Option<&str>,
    ) {
        self.enrich_from_molecule_and_wavefunction_ex(atoms, wf, wf_format_id, false);
    }

    pub fn enrich_from_molecule_and_wavefunction_ex(
        &mut self,
        atoms: &[Atom],
        wf: Option<&Wavefunction>,
        wf_format_id: Option<&str>,
        replace_wf_metadata: bool,
    ) {
        if !atoms.is_empty() {
            if self.atom_symbols.len() != atoms.len() {
                self.atom_symbols = atoms.iter().map(|a| a.s.clone()).collect();
                self.atom_coords_ang = atoms.iter().map(|a| a.p).collect();
            }
            let (formula, mass) = compute_formula_and_mass(atoms);
            if self.formula.is_none() && !formula.is_empty() {
                self.formula = Some(formula);
            }
            if self.mass_amu.is_none() && mass > 0.0 {
                self.mass_amu = Some(mass);
            }
            let natom = atoms.len();
            self.charge_sets.retain(|cs| cs.charges.len() == natom);
            if self.forces_eh_bohr.len() != natom {
                self.forces_eh_bohr.clear();
            }
        }

        if replace_wf_metadata && wf.is_some() {
            self.n_primitives = None;
            self.non_canonical_orbitals = false;
            self.homo_eh = None;
            self.lumo_eh = None;
            self.beta_homo_eh = None;
            self.beta_lumo_eh = None;
        }

        let ext_non_canon = wf_format_id.is_some_and(is_non_canonical_wf_ext);
        if ext_non_canon {
            self.non_canonical_orbitals = true;
            self.homo_eh = None;
            self.lumo_eh = None;
            self.beta_homo_eh = None;
            self.beta_lumo_eh = None;
        }

        if let Some(w) = wf {
            if replace_wf_metadata {
                self.n_basis = Some(w.nbf);
                self.n_mos = Some(w.orbitals.len());
            } else {
                self.n_basis.get_or_insert(w.nbf);
                self.n_mos.get_or_insert(w.orbitals.len());
            }
            if self.program.is_none()
                && let Some(fid) = wf_format_id
            {
                self.program = Some(match fid {
                    "gbw" | "uno" | "unso" | "qro" | "loc" | "uco" | "mp2nat" | "nat" | "nto" => {
                        "ORCA Wavefunction".into()
                    }
                    "fchk" | "fch" => "Formatted Checkpoint".into(),
                    "molden" | "molf" | "mold" => "Molden Wavefunction".into(),
                    _ => "Wavefunction".into(),
                });
            }
            if self.calc_type.is_none() {
                self.calc_type = Some(
                    if w.occ_kind == crate::chem::basis::OrbitalOccupationKind::SpinDensity {
                        "Unrestricted Natural Spin-Orbitals".into()
                    } else if w.unrestricted {
                        "Unrestricted Wavefunction".into()
                    } else {
                        "Restricted Wavefunction".into()
                    },
                );
            }
            let is_spin_only =
                w.occ_kind == crate::chem::basis::OrbitalOccupationKind::SpinDensity
                    || w.orbitals.iter().any(|o| o.occ < -1e-4);
            if !is_spin_only {
                let tot_e: f64 = w.orbitals.iter().map(|o| o.occ.max(0.0)).sum();
                if tot_e > 0.0 {
                    self.total_electrons.get_or_insert(tot_e);
                    if w.unrestricted {
                        let na: f64 = w
                            .orbitals
                            .iter()
                            .filter(|o| o.spin == Spin::Alpha)
                            .map(|o| o.occ.max(0.0))
                            .sum();
                        let nb: f64 = w
                            .orbitals
                            .iter()
                            .filter(|o| o.spin == Spin::Beta)
                            .map(|o| o.occ.max(0.0))
                            .sum();
                        self.alpha_electrons.get_or_insert(na);
                        self.beta_electrons.get_or_insert(nb);
                    }
                    let sum_z: f64 = w.nuclear_charges.iter().sum();
                    if self.charge.is_none() && sum_z > 0.0 && (tot_e - tot_e.round()).abs() < 0.05 {
                        self.charge = Some(sum_z.round() as i32 - tot_e.round() as i32);
                    }
                }
            }

            let (ah, al, bh, bl, non_canon) = evaluate_canonical_frontier_orbitals(
                &w.orbitals,
                w.unrestricted,
                self.non_canonical_orbitals || is_spin_only,
            );
            if non_canon {
                self.non_canonical_orbitals = true;
                self.homo_eh = None;
                self.lumo_eh = None;
                self.beta_homo_eh = None;
                self.beta_lumo_eh = None;
            } else if replace_wf_metadata {
                self.homo_eh = ah;
                self.lumo_eh = al;
                self.beta_homo_eh = bh;
                self.beta_lumo_eh = bl;
            } else {
                if self.homo_eh.is_none() {
                    self.homo_eh = ah;
                }
                if self.lumo_eh.is_none() {
                    self.lumo_eh = al;
                }
                if self.beta_homo_eh.is_none() {
                    self.beta_homo_eh = bh;
                }
                if self.beta_lumo_eh.is_none() {
                    self.beta_lumo_eh = bl;
                }
            }
        }
    }

    pub fn has_meaningful_data(&self) -> bool {
        self.program.is_some()
            || self.method.is_some()
            || self.basis.is_some()
            || self.final_energy_eh.is_some()
            || self.scf_energy_eh.is_some()
            || self.homo_eh.is_some()
            || self.dipole_total_debye.is_some()
            || self.n_basis.is_some()
            || !self.charge_sets.is_empty()
            || !self.forces_eh_bohr.is_empty()
            || !self.opt_items.is_empty()
    }

    /// Builds grouped key-value rows for the `Summary` tab and `Summary` CSV export,
    /// omitting any section that has zero populated properties.
    pub fn summary_sections(&self) -> Vec<(&'static str, Vec<(String, String)>)> {
        let mut out = Vec::new();

        // 1. Overview
        let mut ov = Vec::new();
        if let Some(p) = &self.program {
            ov.push(("Program".into(), p.clone()));
        }
        if let Some(ct) = &self.calc_type {
            ov.push(("Calculation".into(), ct.clone()));
        }
        if let Some(m) = &self.method {
            ov.push(("Method".into(), m.clone()));
        }
        if let Some(b) = &self.basis {
            ov.push(("Basis Set".into(), b.clone()));
        }
        if let Some(sol) = &self.solvation {
            ov.push(("Solvation".into(), sol.clone()));
        }
        if let Some(rk) = &self.route_or_keywords {
            ov.push(("Keywords".into(), rk.clone()));
        }
        if let Some(st) = &self.status {
            ov.push(("Status".into(), st.clone()));
        }
        if !ov.is_empty() {
            out.push(("Overview", ov));
        }

        // 2. Molecule & Symmetry
        let mut mol = Vec::new();
        if let Some(f) = &self.formula {
            let val = match self.mass_amu {
                Some(m) => format!("{f} ({m:.3} amu)"),
                None => f.clone(),
            };
            mol.push(("Formula / Mass".into(), val));
        } else if let Some(m) = self.mass_amu {
            mol.push(("Molecular Mass".into(), format!("{m:.3} amu")));
        }
        match (self.charge, self.multiplicity) {
            (Some(q), Some(mult)) => {
                mol.push(("Charge / Multiplicity".into(), format!("{q:+} / {mult}")));
            }
            (Some(q), None) => mol.push(("Charge".into(), format!("{q:+}")
            )),
            (None, Some(mult)) => mol.push(("Multiplicity".into(), mult.to_string())),
            (None, None) => {}
        }
        match (self.total_electrons, self.alpha_electrons, self.beta_electrons) {
            (_, Some(na), Some(nb)) => {
                let tot = self.total_electrons.unwrap_or(na + nb);
                mol.push((
                    "Electrons".into(),
                    format!("{:.2} ({:.2} alpha / {:.2} beta)", tot, na, nb),
                ));
            }
            (Some(tot), _, _) => mol.push(("Electrons".into(), format!("{tot:.2}"))),
            _ => {}
        }
        if let Some(pg) = &self.point_group {
            mol.push(("Point Group".into(), pg.clone()));
        }
        if let Some([a, b, c]) = self.rot_constants_ghz {
            mol.push((
                "Rotational Constants".into(),
                format!("{a:.4}, {b:.4}, {c:.4} GHz"),
            ));
        }
        if !mol.is_empty() {
            out.push(("Molecule & Symmetry", mol));
        }

        // 3. Energetics & Orbitals
        let mut en = Vec::new();
        if let Some(fe) = self.final_energy_eh {
            let lbl = self.final_energy_label.as_deref().unwrap_or("Final Energy");
            en.push((
                lbl.to_string(),
                format!("{fe:.8} Eh ({:.4} eV)", fe * HARTREE_TO_EV),
            ));
        }
        if let Some(se) = self.scf_energy_eh
            && self.final_energy_eh.is_none_or(|fe| (fe - se).abs() > 1e-8)
        {
            let scf_lbl = match &self.scf_reference {
                Some(r) => format!("SCF Energy ({r})"),
                None => "SCF Energy".into(),
            };
            en.push((
                scf_lbl,
                format!("{se:.8} Eh ({:.4} eV)", se * HARTREE_TO_EV),
            ));
        }
        if let Some(de) = self.dispersion_eh {
            en.push((
                "Dispersion Correction".into(),
                format!("{de:.8} Eh ({:.2} kcal/mol)", de * HARTREE_TO_KCAL),
            ));
        }
        if let Some(nr) = self.nuclear_repulsion_eh {
            en.push(("Nuclear Repulsion".into(), format!("{nr:.6} Eh")));
        }
        if let Some(wf_src) = &self.wavefunction_source {
            en.push(("Wavefunction Source".into(), wf_src.clone()));
        }
        match (self.n_basis, self.n_primitives, self.n_mos) {
            (Some(nbf), Some(npr), Some(nmo)) => en.push((
                "Basis / Orbitals".into(),
                format!("{nbf} BF ({npr} primitives), {nmo} MOs"),
            )),
            (Some(nbf), Some(npr), None) => {
                en.push(("Basis Functions".into(), format!("{nbf} BF ({npr} primitives)")))
            }
            (Some(nbf), None, Some(nmo)) => {
                en.push(("Basis / Orbitals".into(), format!("{nbf} BF, {nmo} MOs")))
            }
            (Some(nbf), None, None) => en.push(("Basis Functions".into(), format!("{nbf} BF"))),
            _ => {}
        }
        if let Some(h) = self.homo_eh {
            en.push((
                "HOMO".into(),
                format!("{:.4} eV ({h:.5} Eh)", h * HARTREE_TO_EV),
            ));
        }
        if let Some(l) = self.lumo_eh {
            en.push((
                "LUMO".into(),
                format!("{:.4} eV ({l:.5} Eh)", l * HARTREE_TO_EV),
            ));
        }
        if let (Some(h), Some(l)) = (self.homo_eh, self.lumo_eh) {
            let gap = l - h;
            en.push((
                "HOMO-LUMO Gap".into(),
                format!("{:.4} eV ({gap:.5} Eh)", gap * HARTREE_TO_EV),
            ));
        }
        if let (Some(bh), Some(bl)) = (self.beta_homo_eh, self.beta_lumo_eh) {
            en.push((
                "Beta HOMO / LUMO".into(),
                format!(
                    "{:.4} / {:.4} eV (Gap {:.4} eV)",
                    bh * HARTREE_TO_EV,
                    bl * HARTREE_TO_EV,
                    (bl - bh) * HARTREE_TO_EV
                ),
            ));
        } else if self.non_canonical_orbitals && self.n_mos.is_some() {
            en.push((
                "Orbital Type".into(),
                "Localized / Natural / Multi-reference (non-canonical)".into(),
            ));
        }
        if !en.is_empty() {
            out.push(("Energetics & Orbitals", en));
        }

        // 4. Thermochemistry
        let mut th = Vec::new();
        match (self.thermo.temperature_k, self.thermo.pressure_atm) {
            (Some(t), Some(p)) => th.push(("Conditions".into(), format!("{t:.2} K, {p:.2} atm"))),
            (Some(t), None) => th.push(("Temperature".into(), format!("{t:.2} K"))),
            _ => {}
        }
        if let Some(zpe) = self.thermo.zpe_eh {
            th.push((
                "Zero-Point Energy (ZPE)".into(),
                format!("{zpe:.6} Eh ({:.2} kcal/mol)", zpe * HARTREE_TO_KCAL),
            ));
        }
        if let Some(ez) = self.thermo.sum_zpe_eh {
            th.push(("Electronic + ZPE".into(), format!("{ez:.6} Eh")));
        }
        if let Some(u) = self.thermo.thermal_energy_eh {
            th.push(("Thermal Energy (U)".into(), format!("{u:.6} Eh")));
        }
        if let Some(h) = self.thermo.enthalpy_eh {
            th.push(("Enthalpy (H)".into(), format!("{h:.6} Eh")));
        }
        if let Some(ts) = self.thermo.entropy_ts_eh {
            th.push((
                "Entropy Term (T*S)".into(),
                format!("{ts:.6} Eh ({:.2} kcal/mol)", ts * HARTREE_TO_KCAL),
            ));
        }
        if let Some(g) = self.thermo.gibbs_eh {
            th.push(("Gibbs Free Energy (G)".into(), format!("{g:.6} Eh")));
        }
        if let Some(ni) = self.thermo.imag_modes {
            th.push(("Imaginary Modes".into(), ni.to_string()));
        }
        if !th.is_empty() {
            out.push(("Thermochemistry", th));
        }

        // 5. Multipole & Polarizability
        let mut mp = Vec::new();
        if let Some([dx, dy, dz]) = self.dipole_debye {
            mp.push((
                "Dipole (X, Y, Z)".into(),
                format!("({dx:+.4}, {dy:+.4}, {dz:+.4}) D"),
            ));
        }
        if let Some(dt) = self.dipole_total_debye {
            mp.push(("Total Dipole".into(), format!("{dt:.4} Debye")));
        }
        if let Some(pol) = self.iso_polarizability_au {
            mp.push(("Isotropic Polarizability".into(), format!("{pol:.4} Bohr^3")));
        }
        if !mp.is_empty() {
            out.push(("Multipole & Polarizability", mp));
        }

        // 6. Optimization Convergence
        let mut oc = Vec::new();
        match (self.opt_steps, self.opt_converged) {
            (Some(s), Some(c)) => oc.push((
                "Optimization".into(),
                format!("{s} steps ({})", if c { "Converged" } else { "Not converged" }),
            )),
            (Some(s), None) => oc.push(("Optimization Steps".into(), s.to_string())),
            (None, Some(c)) => oc.push((
                "Optimization".into(),
                if c { "Converged".into() } else { "Not converged".into() },
            )),
            (None, None) => {}
        }
        for item in &self.opt_items {
            let detail = match (item.threshold, item.converged) {
                (Some(thr), Some(c)) => format!(
                    "{:.6} (thr {:.6}, {})",
                    item.value,
                    thr,
                    if c { "YES" } else { "NO" }
                ),
                (Some(thr), None) => format!("{:.6} (thr {:.6})", item.value, thr),
                (None, _) => format!("{:.6}", item.value),
            };
            oc.push((item.name.clone(), detail));
        }
        if !oc.is_empty() {
            out.push(("Optimization Convergence", oc));
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::export::{PropsCsvTab, format_properties_csv, save_properties_csv};
    use std::path::Path;

    #[test]
    fn gaussian_properties_extract_summary_thermo_charges_forces_and_convergence() {
        let path = Path::new("tests/gaussian_outputs/2-methyloxirane_Raman.out");
        assert!(has_metadata_fast(Some(path), false));
        let p = from_file(path).expect("parse Gaussian properties");
        assert!(p.program.as_deref().unwrap_or("").contains("Gaussian 09"));
        assert_eq!(p.method.as_deref(), Some("RB3LYP"));
        assert_eq!(p.basis.as_deref(), Some("6-31G(d)"));
        assert_eq!(p.formula.as_deref(), Some("C3H6O"));
        assert_eq!(p.charge, Some(0));
        assert_eq!(p.multiplicity, Some(1));
        assert_eq!(p.point_group.as_deref(), Some("C1"));
        assert_eq!(p.n_basis, Some(72));
        assert_eq!(p.n_primitives, Some(136));
        assert!((p.scf_energy_eh.unwrap() - (-193.108518110)).abs() < 1e-7);
        assert!((p.final_energy_eh.unwrap() - (-193.108518110)).abs() < 1e-7);
        assert!((p.homo_eh.unwrap() - (-0.26247)).abs() < 1e-5);
        assert!((p.lumo_eh.unwrap() - 0.10580).abs() < 1e-5);
        assert!((p.thermo.zpe_eh.unwrap() - 0.085962).abs() < 1e-5);
        assert!((p.thermo.enthalpy_eh.unwrap() - (-193.017218)).abs() < 1e-5);
        assert!((p.thermo.gibbs_eh.unwrap() - (-193.048919)).abs() < 1e-5);
        assert!((p.dipole_total_debye.unwrap() - 1.9695).abs() < 1e-4);
        assert_eq!(p.charge_sets.len(), 2);
        assert_eq!(p.charge_sets[0].name, "Mulliken");
        assert_eq!(p.charge_sets[0].charges.len(), 10);
        assert!((p.charge_sets[0].charges[2] - (-0.441683)).abs() < 1e-5);
        assert_eq!(p.charge_sets[1].name, "APT");
        assert!((p.charge_sets[1].charges[2] - (-0.536756)).abs() < 1e-5);
        assert_eq!(p.forces_eh_bohr.len(), 10);
        assert!((p.forces_eh_bohr[0][0] - (-0.000067851)).abs() < 1e-8);
        assert_eq!(p.opt_items.len(), 4);
    }

    #[test]
    fn gaussian_multistep_resets_step_accumulators_and_skips_dummy_atoms() {
        let syn = "\
 Entering Gaussian System
 # B3LYP/6-31G(d) Opt
 ---------------------------------------------------------------------
 Charge = 0 Multiplicity = 1
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2         -1           0        0.500000    0.000000    0.000000
      3          8           0        1.250000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -113.200000     A.U. after 8 cycles
            Population analysis using the SCF density.
 Alpha  occ. eigenvalues --  -19.10000  -0.90000
 Alpha virt. eigenvalues --   -0.05000   0.50000
 Mulliken charges:
               1
     1  C    0.300000
     2  Bq   0.000000
     3  O   -0.300000
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2         -1           0        0.500000    0.000000    0.000000
      3          8           0        1.200000    0.000000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RB3LYP) =  -113.350000     A.U. after 6 cycles
            Population analysis using the SCF density.
 Alpha  occ. eigenvalues --  -19.20000  -0.42000
 Alpha virt. eigenvalues --    0.14000   0.60000
 Mulliken charges:
               1
     1  C    0.220000
     2  Bq   0.000000
     3  O   -0.220000
 Normal termination of Gaussian 16.
";
        let tmp = std::env::temp_dir().join(format!("cmdview_g_multi_{}.log", std::process::id()));
        std::fs::write(&tmp, syn).unwrap();
        let p = from_file(&tmp).expect("parse multi-step Gaussian log");
        let _ = std::fs::remove_file(&tmp);

        assert!((p.final_energy_eh.unwrap() - (-113.35)).abs() < 1e-6);
        assert!((p.homo_eh.unwrap() - (-0.42)).abs() < 1e-5, "must not retain step 1 eigenvalues");
        assert!((p.lumo_eh.unwrap() - 0.14).abs() < 1e-5, "must not retain step 1 virtuals (-0.05)");
        assert_eq!(p.charge_sets.len(), 1, "must overwrite same-named Mulliken scheme across steps");
        assert_eq!(p.charge_sets[0].charges, vec![0.22, -0.22], "must skip Bq dummy center");
    }

    #[test]
    fn orca_properties_support_case_insensitive_out_and_log_extensions() {
        let out_path = Path::new("tests/Orca_gbw/raman-orca_rhf.out");
        let tmp_log = std::env::temp_dir().join(format!("CMDVIEW_ORCA_{}.LOG", std::process::id()));
        std::fs::copy(out_path, &tmp_log).unwrap();

        for pth in [out_path, tmp_log.as_path()] {
            assert!(has_metadata_fast(Some(pth), false), "fast probe failed for {}", pth.display());
            let p = from_file(pth).expect("parse ORCA properties");
            assert!(p.program.as_deref().unwrap_or("").contains("ORCA 7.0.0"));
            assert_eq!(p.basis.as_deref(), Some("def2-TZVP"));
            assert!(p.solvation.as_deref().unwrap_or("").to_ascii_uppercase().contains("WATER"));
            assert_eq!(p.charge, Some(0));
            assert_eq!(p.multiplicity, Some(1));
            assert_eq!(p.point_group.as_deref(), Some("C2v"));
            assert!((p.final_energy_eh.unwrap() - (-76.452033064327)).abs() < 1e-8);
            assert!((p.homo_eh.unwrap() - (-0.417481)).abs() < 1e-5);
            assert!((p.lumo_eh.unwrap() - 0.078606).abs() < 1e-5);
            assert!((p.dipole_total_debye.unwrap() - 2.320156209).abs() < 1e-4);
            assert!((p.thermo.enthalpy_eh.unwrap() - (-76.43419316)).abs() < 1e-6);
            assert!((p.thermo.gibbs_eh.unwrap() - (-76.45590044)).abs() < 1e-6);
            assert_eq!(p.charge_sets.len(), 3);
            assert_eq!(p.charge_sets[0].name, "Mulliken");
            assert!((p.charge_sets[0].charges[0] - (-0.830776)).abs() < 1e-5);
            assert_eq!(p.charge_sets[1].name, "Loewdin");
            assert!((p.charge_sets[1].charges[0] - (-0.523300)).abs() < 1e-5);
            assert_eq!(p.charge_sets[2].name, "Mayer");
            assert_eq!(p.charge_sets[2].aux_label, Some("Valence"));
            assert!((p.charge_sets[2].aux_values[0] - 1.6421).abs() < 1e-4);
        }
        let _ = std::fs::remove_file(&tmp_log);
    }

    #[test]
    fn molden_properties_cover_molpro_openmolcas_noncanonical_guards_and_forces_calibration() {
        // 1. Canonical Molpro (h2co_can & h2co_freq): net charge = 0 (NOT _CHARGE=1), energy & HOMO/LUMO present
        let p_can = from_file(Path::new("tests/molcas-molpro/h2co_can.molden")).unwrap();
        assert!(p_can.program.as_deref().unwrap_or("").contains("Molpro"));
        assert_eq!(p_can.charge, Some(0));
        assert_eq!(p_can.multiplicity, Some(1));
        assert!((p_can.final_energy_eh.unwrap() - (-113.8755442862774)).abs() < 1e-7);
        assert!(p_can.homo_eh.is_some() && p_can.lumo_eh.is_some());
        assert!((p_can.dipole_total_debye.unwrap() - 1.074130092355224 * AU_DIPOLE_TO_DEBYE).abs() < 1e-4);

        let p_freq = from_file(Path::new("tests/molcas-molpro/h2co_freq.molden")).unwrap();
        assert_eq!(p_freq.point_group.as_deref(), Some("C2v"));
        assert_eq!(p_freq.charge, Some(0));
        assert!(p_freq.final_energy_eh.is_some());
        assert!(p_freq.homo_eh.is_some() && p_freq.lumo_eh.is_some());

        // 2. Non-canonical localized & NBO Molpro files: suppress bogus _ENERGY and HOMO/LUMO!
        for path in [
            "tests/molcas-molpro/h2co_boys.molden",
            "tests/molcas-molpro/h2co_pm.molden",
            "tests/molcas-molpro/h2co_nbo.molden",
        ] {
            let p_loc = from_file(Path::new(path)).unwrap();
            assert_eq!(p_loc.charge, Some(0), "{path}");
            assert!(p_loc.final_energy_eh.is_none(), "{path} must not report bogus _ENERGY");
            assert!(p_loc.homo_eh.is_none() && p_loc.lumo_eh.is_none(), "{path} must suppress HOMO/LUMO");
            assert!(
                (p_loc.dipole_total_debye.unwrap() - 1.074130092355224 * AU_DIPOLE_TO_DEBYE).abs() < 1e-4,
                "{path} must preserve _DM*_SCF dipole"
            );
        }

        // 3. OpenMolcas RASSCF (1a1.rasscf.molden): Mulliken charges parsed, multi-ref HOMO/LUMO suppressed
        let p_ras = from_file(Path::new("tests/molden/1a1.rasscf.molden")).unwrap();
        assert!(p_ras.program.as_deref().unwrap_or("").contains("OpenMolcas"));
        assert_eq!(p_ras.charge_sets.len(), 1);
        assert_eq!(p_ras.charge_sets[0].name, "Mulliken");
        assert_eq!(p_ras.charge_sets[0].charges.len(), 4);
        assert!(p_ras.homo_eh.is_none() && p_ras.lumo_eh.is_none());

        // 4. OpenMolcas 7a2.geo.molden + non-zero [FORCES] calibration (Eh/A -> Eh/Bohr) + truncated tail
        let p_geo = from_file(Path::new("tests/molcas-molpro/7a2.geo.molden")).unwrap();
        assert_eq!(p_geo.opt_steps, Some(53));
        assert!((p_geo.final_energy_eh.unwrap() - (-4_106.814_905_641_467)).abs() < 1e-8);
        assert_eq!(p_geo.forces_eh_bohr.len(), 2);

        let om_forces = "\
 [MOLDEN FORMAT]
 [N_GEO]
 2
 [GEOCONV]
 energy
 -4106.8107358577
 -4106.8120991686
 max-force
 0.0351618
 0.0282835
 [GEOMETRIES] (XYZ)
 2
 -4106.8107358577
 Nb 0 0 0
 Si 0 0 2.278
 2
 -4106.8120991686
 Nb 0 0 -0.011
 Si 0 0 2.289
 [FORCES]
 point 1
 2
 0.0 0.0 -0.0664462
 0.0 0.0  0.0664462
 point 2
 2
 0.0 0.0 -0.0534481
 0.0 0.0  0.0534481
 point 3
 2
 0.0 0.0 -0.0100000
";
        let tmp_f = std::env::temp_dir().join(format!("cmdview_om_forces_{}.molden", std::process::id()));
        std::fs::write(&tmp_f, om_forces).unwrap();
        let p_omf = from_file(&tmp_f).unwrap();
        let _ = std::fs::remove_file(&tmp_f);
        assert_eq!(p_omf.forces_eh_bohr.len(), 2, "truncated point 3 must fall back to complete point 2");
        assert!(
            (p_omf.forces_eh_bohr[1][2] - 0.0282835).abs() < 1e-5,
            "OpenMolcas Eh/A forces must calibrate to Eh/Bohr (got {})",
            p_omf.forces_eh_bohr[1][2]
        );

        // 5. Wavefunction enrichment with .unso suppresses HOMO/LUMO while populating formula/mass/BF/MOs
        let wf = crate::io::volumetric::gbw::load_gbw_snapshot(Path::new("tests/Orca_gbw/orca_uno.unso"))
            .map(|(s, src)| match src {
                crate::io::volumetric::FieldSource::Wavefunction(w) => (s.atoms, w),
                _ => unreachable!(),
            })
            .unwrap();
        let mut p_wf = MolecularProperties::default();
        p_wf.enrich_from_molecule_and_wavefunction(&wf.0, Some(&wf.1), Some("unso"));
        assert!(p_wf.has_meaningful_data());
        assert_eq!(p_wf.formula.as_deref(), Some("H2O"));
        assert!((p_wf.mass_amu.unwrap() - 18.015).abs() < 0.02);
        assert_eq!(p_wf.n_basis, Some(322));
        assert_eq!(p_wf.n_mos, Some(322));
        assert!(p_wf.homo_eh.is_none() && p_wf.lumo_eh.is_none());

        // 6. CSV formatting & file export for Summary, Charges, and Forces
        let g = from_file(Path::new("tests/gaussian_outputs/2-methyloxirane_Raman.out")).unwrap();
        let csv_sum = format_properties_csv(&g, PropsCsvTab::Summary, 0);
        let csv_chg = format_properties_csv(&g, PropsCsvTab::Charges, 0);
        let csv_frc = format_properties_csv(&g, PropsCsvTab::Forces, 0);
        assert!(csv_sum.starts_with("Section,Property,Value\n") && csv_sum.contains("RB3LYP"));
        assert!(csv_chg.contains("Mulliken_Charge_e") && csv_chg.contains("APT_Charge_e"));
        assert!(csv_frc.starts_with("Index,Atom,Fx_Eh_Bohr,Fy_Eh_Bohr,Fz_Eh_Bohr,F_Norm_Eh_Bohr\n"));
        let tmp_csv = std::env::temp_dir().join(format!("cmdview_props_{}.csv", std::process::id()));
        save_properties_csv(&tmp_csv, &g, PropsCsvTab::Charges, 0).unwrap();
        assert!(tmp_csv.exists());
        let _ = std::fs::remove_file(&tmp_csv);
    }

    #[test]
    fn review_fixes_non_utf8_molden_equal_molpro_vars_orca_fractional_occ_gaussian_step_homo_and_non_orca_log()
    {
        use std::io::Cursor;

        let tmp = std::env::temp_dir().join(format!("cmdview_rev_fixes_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. Non-UTF-8 Latin-1 bytes in Molden [Title] + valid Molpro variables preceded by equal raw values
        let mut latin1_molden = Vec::new();
        latin1_molden.extend_from_slice(b"[Molden Format]\n[Title]\nH2O at 25 \xb0C (1.0 \xc5)\n");
        latin1_molden.extend_from_slice(
            b"[Molpro variables]\n\
              _PROGRAM=RHF-SCF\n\
              _KFIT=  10.00000000000000\n\
              _LASTNELEC=  10.00000000000000\n\
              _OTHER=  0.000000000000000\n\
              _LASTSPIN=  0.000000000000000\n\
              _ENERGR= -76.02676567000000\n\
              _ENERGY= -76.02676567000000\n\
              _PREVENUC=   9.18234567000000\n\
              _ENUC=   9.18234567000000\n\
              [Atoms] Angs\n\
              O 1 8 0.0 0.0 0.0\n\
              Bq 2 0 0.0 0.0 1.5\n\
              H 3 1 0.0 0.757 0.586\n\
              H 4 1 0.0 -0.757 0.586\n",
        );
        let molden_path = tmp.join("latin1_h2o.molden");
        std::fs::write(&molden_path, &latin1_molden).unwrap();
        let pm = from_file(&molden_path).expect("Latin-1 Molden must parse via lossy UTF-8");
        assert_eq!(pm.total_electrons, Some(10.0), "_LASTNELEC must not be dropped when equal to _KFIT");
        assert_eq!(pm.multiplicity, Some(1), "_LASTSPIN must not be dropped when equal to preceding 0.0");
        assert_eq!(pm.charge, Some(0), "Bq (Z=0) must not alter nuclear charge sum");
        assert!((pm.final_energy_eh.unwrap() - (-76.026_765_67)).abs() < 1e-8);
        assert!((pm.nuclear_repulsion_eh.unwrap() - 9.182_345_67).abs() < 1e-8);

        // 2. ORCA CASSCF / fractional-occupation ORBITAL ENERGIES suppresses HOMO/LUMO
        let orca_casscf = "\
                                 *****************
                                 * O   R   C   A *
                                 *****************
Program Version 6.0.1
FINAL SINGLE POINT ENERGY      -113.912345678
----------------
ORBITAL ENERGIES
----------------
  NO   OCC          E(Eh)            E(eV)
   0   2.0000     -19.123456      -520.375
   1   1.8500      -0.451234       -12.279
   2   0.1500       0.123456         3.359
   3   0.0000       0.654321        17.805
";
        let po = orca::parse_orca_properties(&mut Cursor::new(orca_casscf.as_bytes())).unwrap();
        assert!(po.non_canonical_orbitals, "fractional ORCA orbital occupations must mark non_canonical_orbitals");
        assert!(po.homo_eh.is_none() && po.lumo_eh.is_none());

        // 3. Multi-step Gaussian open-shell -> closed-shell resets stale Beta HOMO/LUMO,
        //    and trailing post-SCF MP2 density population block (without eigenvalues) preserves Step 2 HOMO/LUMO
        let g_open_to_closed = "\
 Entering Gaussian System, Link 0=g16
 --------------------------------------
 #P UB3LYP/6-31G(d)
 --------------------------------------
 SCF Done:  E(UB3LYP) =  -75.100000000     A.U. after   10 cycles
 Population analysis using the SCF density.
 Alpha  occ. eigenvalues --  -19.10000  -0.50000
 Alpha virt. eigenvalues --    0.10000   0.30000
 Beta  occ. eigenvalues --   -19.05000  -0.42000
 Beta virt. eigenvalues --     0.12000   0.35000
 Normal termination of Gaussian 16
 Entering Link 1
 --------------------------------------
 #P RMP2/6-31G(d)
 --------------------------------------
 SCF Done:  E(RHF) =  -76.020000000     A.U. after    8 cycles
 Population analysis using the SCF density.
 Alpha  occ. eigenvalues --  -19.20000  -0.48000
 Alpha virt. eigenvalues --    0.15000   0.40000
 Population analysis using the MP2 density.
 Normal termination of Gaussian 16
";
        let pg = gaussian::parse_gaussian_properties(&mut Cursor::new(g_open_to_closed.as_bytes())).unwrap();
        assert_eq!(pg.homo_eh, Some(-0.48));
        assert_eq!(pg.lumo_eh, Some(0.15));
        assert!(pg.beta_homo_eh.is_none() && pg.beta_lumo_eh.is_none(), "stale Beta frontier orbitals from step 1 must reset");

        // 4. Non-ORCA .log containing generic 'Program Version ' must NOT false-positive as ORCA
        let generic_md_log = tmp.join("md_sim.log");
        std::fs::write(&generic_md_log, "Generic MD Engine\nProgram Version 2.4.1\nStep 1 E = -12.3\n").unwrap();
        assert!(!has_metadata_fast(Some(&generic_md_log), false));
        assert!(from_file(&generic_md_log).is_none());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn comment4_gaussian_multijob_route_mp2_method_molden_forces_bounds_zero_dipole_and_orca_annotated_imag()
    {
        use std::io::Cursor;

        // 1. Standalone Gaussian MP2 job: Method must be MP2 (not SCF reference RHF), with separate SCF Energy (RHF)
        let mp2_alone = "\
 Entering Gaussian System, Link 0=g16
 --------------------------------------------------
 #P MP2/cc-pVTZ
 --------------------------------------------------
 Standard basis: CC-pVTZ (5D, 7F)
 SCF Done:  E(RHF) =  -76.010000000     A.U. after    8 cycles
 E2 =    -0.2400000000D+00 EUMP2 =    -0.76250000000000D+02
 Normal termination of Gaussian 16
";
        let p_mp2 = gaussian::parse_gaussian_properties(&mut Cursor::new(mp2_alone.as_bytes())).unwrap();
        assert_eq!(p_mp2.calc_type.as_deref(), Some("Single Point"));
        assert_eq!(p_mp2.route_or_keywords.as_deref(), Some("#P MP2/cc-pVTZ"));
        assert_eq!(p_mp2.method.as_deref(), Some("MP2"), "MP2 job must not be overwritten by SCF reference RHF");
        assert!((p_mp2.scf_energy_eh.unwrap() - (-76.01)).abs() < 1e-8);
        assert!((p_mp2.final_energy_eh.unwrap() - (-76.25)).abs() < 1e-8);
        let mp2_csv = format_properties_csv(&p_mp2, PropsCsvTab::Summary, 0);
        assert!(mp2_csv.contains("SCF Energy (RHF)"), "Summary must retain SCF reference separately: {mp2_csv}");

        // 2. Two-job Gaussian log with >420 header lines before route 1 (#P B3LYP/6-31G(d) Freq) + Job 2 (#P MP2/cc-pVTZ)
        let mut two_job = String::from(" Entering Gaussian System, Link 0=g16\n");
        for i in 0..430 {
            two_job.push_str(&format!(" %chk=comment_line_{i}.chk\n"));
        }
        two_job.push_str(
            " --------------------------------------------------\n\
             #P B3LYP/6-31G(d) Freq\n\
             --------------------------------------------------\n\
             SCF Done:  E(RB3LYP) =  -76.400000000     A.U. after    9 cycles\n\
             Normal termination of Gaussian 16\n\
             Entering Link 1 = /apps/g16/l1.exe PID=1234.\n\
             --------------------------------------------------\n\
             #P MP2/cc-pVTZ\n\
             --------------------------------------------------\n\
             SCF Done:  E(RHF) =  -76.010000000     A.U. after    8 cycles\n\
             E2 =    -0.2400000000D+00 EUMP2 =    -0.76250000000000D+02\n\
             Normal termination of Gaussian 16\n",
        );
        let p_two = gaussian::parse_gaussian_properties(&mut Cursor::new(two_job.as_bytes())).unwrap();
        assert_eq!(p_two.calc_type.as_deref(), Some("Single Point"), "Job 2 route must refresh calc_type");
        assert_eq!(p_two.route_or_keywords.as_deref(), Some("#P MP2/cc-pVTZ"));
        assert_eq!(p_two.method.as_deref(), Some("MP2"));
        assert!((p_two.final_energy_eh.unwrap() - (-76.25)).abs() < 1e-8);

        // Internal Link1 step in combined Opt+Freq (tests/gaussian_outputs/water-raman.log) must keep user's Opt + Freq (Raman) route
        let p_wr = from_file(Path::new("tests/gaussian_outputs/water-raman.log")).unwrap();
        assert_eq!(p_wr.calc_type.as_deref(), Some("Opt + Freq (Raman)"));

        // 3. Molden [FORCES] invalid / excessive declared atom count must fail cleanly without capacity panic
        let huge_forces = "\
[Molden Format]
[Atoms] Angs
H 1 1 0.0 0.0 0.0
[FORCES]
point 1
18446744073709551615
0.0 0.0 0.0
";
        assert!(
            molden::parse_molden_properties(&mut Cursor::new(huge_forces.as_bytes())).is_none(),
            "excessive [FORCES] count must return None without panicking"
        );
        let over_expected_forces = "\
[Molden Format]
[Atoms] Angs
H 1 1 0.0 0.0 0.0
[FORCES]
point 1
2
0.0 0.0 0.01
0.0 0.0 -0.01
";
        assert!(
            molden::parse_molden_properties(&mut Cursor::new(over_expected_forces.as_bytes())).is_none(),
            "[FORCES] count exceeding expected_natom must return None"
        );

        // 4. Molden explicit zero dipole (_DMX=_DMY=_DMZ=0) must be preserved when no nonzero SCF dipole exists
        let zero_dm = "\
[Molden Format]
[Molpro variables]
_PROGRAM=RHF-SCF
_DMX= 0.00000000000000
_DMY= 0.00000000000000
_DMZ= 0.00000000000000
[Atoms] Angs
C 1 6 0.0 0.0 0.0
";
        let p_zdm = molden::parse_molden_properties(&mut Cursor::new(zero_dm.as_bytes())).unwrap();
        assert_eq!(p_zdm.dipole_debye, Some([0.0, 0.0, 0.0]));
        assert_eq!(p_zdm.dipole_total_debye, Some(0.0));
        let zdm_csv = format_properties_csv(&p_zdm, PropsCsvTab::Summary, 0);
        assert!(zdm_csv.contains("0.0000 Debye"));

        // 5. ORCA VIBRATIONAL FREQUENCIES with trailing '***imaginary mode***' annotation must count imaginary modes
        let orca_imag = "\
                                 *****************
                                 * O   R   C   A *
                                 *****************
Program Version 6.0.1
FINAL SINGLE POINT ENERGY      -76.12345678
-----------------------
VIBRATIONAL FREQUENCIES
-----------------------
   0:         0.00 cm**-1
   1:      -125.30 cm**-1 ***imaginary mode***
   2:      1595.10 cm**-1
------------
NORMAL MODES
------------
";
        let p_oi = orca::parse_orca_properties(&mut Cursor::new(orca_imag.as_bytes())).unwrap();
        assert_eq!(p_oi.thermo.imag_modes, Some(1));
    }

    #[test]
    fn comment5_multijob_thermo_reset_molden_dummy_charges_forces_and_linear_incomplete_tail() {
        use crate::chem::grid::BOHR_TO_ANG;
        use std::io::Cursor;
        use std::time::Instant;

        // 1. Gaussian Freq job followed by MP2 Single Point user job must clear Job 1 thermochemistry
        let freq_then_mp2 = "\
 Entering Gaussian System, Link 0=g16
 --------------------------------------------------
 #P B3LYP/6-31G(d) Freq
 --------------------------------------------------
 SCF Done:  E(RB3LYP) =  -76.400000000     A.U. after    9 cycles
 Harmonic frequencies (cm**-1), IR intensities (KM/Mole), Raman scattering
 Frequencies --   -120.5000              1595.1000              3750.2000
 - Thermochemistry -
 Temperature   298.150 Kelvin.  Pressure   1.00000 Atm.
 Zero-point correction=                           0.021100 (Hartree/Particle)
 Sum of electronic and zero-point Energies=          -76.378900
 Sum of electronic and thermal Energies=             -76.376000
 Sum of electronic and thermal Enthalpies=           -76.375056
 Sum of electronic and thermal Free Energies=        -76.396500
 Normal termination of Gaussian 16
 Entering Link 1 = /apps/g16/l1.exe PID=1234.
 --------------------------------------------------
 #P MP2/cc-pVTZ
 --------------------------------------------------
 SCF Done:  E(RHF) =  -76.010000000     A.U. after    8 cycles
 E2 =    -0.2400000000D+00 EUMP2 =    -0.76250000000000D+02
 Normal termination of Gaussian 16
";
        let p_j2 = gaussian::parse_gaussian_properties(&mut Cursor::new(freq_then_mp2.as_bytes())).unwrap();
        assert_eq!(p_j2.method.as_deref(), Some("MP2"));
        assert_eq!(p_j2.calc_type.as_deref(), Some("Single Point"));
        assert_eq!(
            p_j2.thermo,
            ThermoSummary::default(),
            "Job 1 thermochemistry must be cleared when user Job 2 starts"
        );

        // Internal Link1 step in combined Opt+Freq (tests/gaussian_outputs/water-raman.log) must keep both Opt and Thermo
        let p_wr = from_file(Path::new("tests/gaussian_outputs/water-raman.log")).unwrap();
        assert_eq!(p_wr.calc_type.as_deref(), Some("Opt + Freq (Raman)"));
        assert!(p_wr.opt_steps.is_some());
        assert!(p_wr.thermo.gibbs_eh.is_some() && p_wr.thermo.enthalpy_eh.is_some());

        // 2. Geometry-only Molden with dummy center O, Bq(Z=0), H: apply retained indices [0, 2] to [CHARGE] and [FORCES]
        let molden_dummy_explicit = "\
[Molden Format]
[Atoms] Angs
O  1 8 0.0 0.0 0.0
Bq 2 0 0.0 0.0 1.0
H  3 1 0.0 0.0 2.0
[CHARGE] (Mulliken)
-0.65
 0.00
 0.65
[FORCES]
point 1
3
0.0 0.0  0.10
0.0 0.0  0.90
0.0 0.0 -0.10
";
        let pd_exp = molden::parse_molden_properties(&mut Cursor::new(molden_dummy_explicit.as_bytes()))
            .expect("explicit 3-row [FORCES] and [CHARGE] matching 3 source [Atoms] rows must parse");
        assert_eq!(pd_exp.atom_symbols, vec!["O", "H"]);
        assert_eq!(pd_exp.charge_sets.len(), 1);
        assert_eq!(pd_exp.charge_sets[0].charges, vec![-0.65, 0.65]);
        assert_eq!(pd_exp.forces_eh_bohr.len(), 2);
        // [CHARGE] sets OpenMolcas marker so default force scale is BOHR_TO_ANG
        assert!((pd_exp.forces_eh_bohr[0][2] - 0.10 * BOHR_TO_ANG).abs() < 1e-8);
        assert!(
            (pd_exp.forces_eh_bohr[1][2] - (-0.10 * BOHR_TO_ANG)).abs() < 1e-8,
            "H must receive row 2 force (-0.10), not Bq row 1 (0.90)"
        );

        let molden_dummy_implicit = "\
[Molden Format]
[Atoms] Angs
O  1 8 0.0 0.0 0.0
Bq 2 0 0.0 0.0 1.0
H  3 1 0.0 0.0 2.0
[FORCES]
point 1
0.0 0.0  0.10
0.0 0.0  0.90
0.0 0.0 -0.10
";
        let pd_imp = molden::parse_molden_properties(&mut Cursor::new(molden_dummy_implicit.as_bytes()))
            .expect("implicit 3-row [FORCES] must filter dummy row");
        assert_eq!(pd_imp.forces_eh_bohr.len(), 2);
        assert!(
            (pd_imp.forces_eh_bohr[1][2] - (-0.10)).abs() < 1e-8,
            "implicit [FORCES] without count must assign row 2 (-0.10) to H, not dummy row 1 (0.90)"
        );

        // 3. Linear-time handling of many consecutive incomplete trailing `point` markers
        let mut tail_stress = String::from("[Molden Format]\n[Atoms] Angs\n");
        let n_atoms = 4_000usize;
        for i in 0..n_atoms {
            tail_stress.push_str(&format!("H {} 1 0.0 0.0 {:.3}\n", i + 1, i as f64 * 0.1));
        }
        tail_stress.push_str(&format!("[FORCES]\npoint 1\n{n_atoms}\n"));
        for _ in 0..n_atoms {
            tail_stress.push_str("0.0 0.0 0.01\n");
        }
        for p in 2..=3_000 {
            tail_stress.push_str(&format!("point {p}\n"));
        }
        let t0 = Instant::now();
        let p_tail = molden::parse_molden_properties(&mut Cursor::new(tail_stress.as_bytes())).unwrap();
        assert_eq!(p_tail.forces_eh_bohr.len(), n_atoms);
        assert!(
            t0.elapsed().as_secs() < 5,
            "trailing incomplete point markers must parse in linear time (took {:?})",
            t0.elapsed()
        );
    }

    #[test]
    fn comment6_rohf_somo_unso_label_gaussian_irc_mass_g4mp2_scan_and_orca_r2scan_uks() {
        use std::io::Cursor;

        // 1. Restricted open-shell integral single occupation (2, 1, 0) must keep canonical frontier HOMO/LUMO
        let rohf_orbs = vec![
            Orbital {
                index_1based: 1,
                energy_eh: -0.85,
                occ: 2.0,
                spin: Spin::Alpha,
                sym: "A1".into(),
                coefs: Vec::new(),
            },
            Orbital {
                index_1based: 2,
                energy_eh: -0.42,
                occ: 1.0,
                spin: Spin::Alpha,
                sym: "B1".into(),
                coefs: Vec::new(),
            },
            Orbital {
                index_1based: 3,
                energy_eh: 0.11,
                occ: 0.0,
                spin: Spin::Alpha,
                sym: "A1".into(),
                coefs: Vec::new(),
            },
        ];
        let (ah, al, bh, bl, nc) = evaluate_canonical_frontier_orbitals(&rohf_orbs, false, false);
        assert!(!nc, "ROHF integral single occupation (occ=1.0) must not be treated as fractional");
        assert_eq!((ah, al, bh, bl), (Some(-0.42), Some(0.11), None, None));

        // ORCA ROKS single-table ORBITAL ENERGIES with occ 2.0, 1.0, 0.0 + r2SCAN-3c method (not scan!)
        let orca_roks_r2scan = "\
                                 *****************
                                 * O   R   C   A *
                                 *****************
Program Version 6.0.1
================================================================================
                                       INPUT FILE
================================================================================
|  1> ! ROKS r2SCAN-3c TightSCF
|  2> ****END OF INPUT****
FINAL SINGLE POINT ENERGY      -113.912345678
----------------
ORBITAL ENERGIES
----------------
  NO   OCC          E(Eh)            E(eV)
   0   2.0000     -19.123456      -520.375
   1   1.0000      -0.420000       -11.429
   2   0.0000       0.110000         2.993
";
        let po = orca::parse_orca_properties(&mut Cursor::new(orca_roks_r2scan.as_bytes())).unwrap();
        assert_eq!(po.method.as_deref(), Some("r2SCAN-3c"), "r2SCAN-3c must not match scan substring or ROKS spin token");
        assert_eq!(po.calc_type.as_deref(), Some("Single Point"), "r2SCAN-3c must not be reported as Relaxed Surface Scan");
        assert!(!po.non_canonical_orbitals);
        assert_eq!(po.homo_eh, Some(-0.42));
        assert_eq!(po.lumo_eh, Some(0.11));

        // Explicit `! ScanTS B3LYP def2-SVP` still reports Relaxed Surface Scan
        let orca_scants = "\
                                 * O   R   C   A *
INPUT FILE
|  1> ! ScanTS RKS B3LYP def2-SVP
|  2> ****END OF INPUT****
FINAL SINGLE POINT ENERGY      -76.100000
";
        let ps = orca::parse_orca_properties(&mut Cursor::new(orca_scants.as_bytes())).unwrap();
        assert_eq!(ps.calc_type.as_deref(), Some("Relaxed Surface Scan"));
        assert_eq!(ps.method.as_deref(), Some("B3LYP"));

        // Real ORCA UHF fixture (`!Freq UKS wB97M-D4 ...`): Method must be wB97M-D4, not UKS
        let p_uhf = from_file(Path::new("tests/Orca_gbw/raman-orca_uhf.out")).unwrap();
        assert_eq!(p_uhf.method.as_deref(), Some("wB97M-D4"));

        // 2. Standalone .unso enrichment must label Calculation as Unrestricted Natural Spin-Orbitals
        let (unso_s, unso_src) =
            crate::io::volumetric::gbw::load_gbw_snapshot(Path::new("tests/Orca_gbw/orca_uno.unso")).unwrap();
        let crate::io::volumetric::FieldSource::Wavefunction(unso_wf) = unso_src else {
            unreachable!()
        };
        let mut p_unso = MolecularProperties::default();
        p_unso.enrich_from_molecule_and_wavefunction(&unso_s.atoms, Some(&unso_wf), Some("unso"));
        assert_eq!(p_unso.calc_type.as_deref(), Some("Unrestricted Natural Spin-Orbitals"));

        // 3. Gaussian Tetrazine-irc.log: `# OF POINTS ALONG THE PATH` / `# OF STEPS` must NOT reset IRC route!
        let p_irc = from_file(Path::new("tests/gaussian_outputs/Tetrazine-irc.log")).unwrap();
        assert_eq!(p_irc.calc_type.as_deref(), Some("IRC"));
        assert!(p_irc.final_energy_eh.is_some());
        assert!(p_irc.basis.is_some());

        // 4. Gaussian multi-job on different molecules must clear stale Molecular mass from Job 1
        let two_mol = "\
 Entering Gaussian System, Link 0=g16
 --------------------------------------------------
 #P B3LYP/6-31G(d) Freq
 --------------------------------------------------
 Stoichiometry    C2H6O
 Molecular mass:   46.04186 amu.
 SCF Done:  E(RB3LYP) =  -155.000000000     A.U. after    9 cycles
 Normal termination of Gaussian 16
 Entering Link 1 = /apps/g16/l1.exe PID=1234.
 --------------------------------------------------
 #P HF/STO-3G
 --------------------------------------------------
                         Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          1           0        0.000000    0.000000    0.000000
      2          1           0        0.000000    0.000000    0.740000
 ---------------------------------------------------------------------
 SCF Done:  E(RHF) =  -1.117505884     A.U. after    4 cycles
 Normal termination of Gaussian 16
";
        let p_2m = gaussian::parse_gaussian_properties(&mut Cursor::new(two_mol.as_bytes())).unwrap();
        assert_eq!(p_2m.formula.as_deref(), Some("H2"));
        assert!(
            (p_2m.mass_amu.unwrap() - 2.016).abs() < 0.01,
            "Job 2 on H2 must recompute H2 mass (~2.016 amu), not retain Job 1 mass 46.04186 (got {:?})",
            p_2m.mass_amu
        );

        // 5. Gaussian composite CH3-CH3-G4MP2.log must report final G4MP2 Energy (-650.597659 Eh)
        let p_g4 = from_file(Path::new("tests/gaussian_outputs/CH3-CH3-G4MP2.log")).unwrap();
        assert_eq!(p_g4.method.as_deref(), Some("G4MP2"));
        assert_eq!(p_g4.final_energy_label.as_deref(), Some("G4MP2 Energy"));
        assert!((p_g4.final_energy_eh.unwrap() - (-650.597659)).abs() < 1e-6);

        // 6. Gaussian relaxed ModRedundant scan Tetrazine-scan.log (`on scan point`) must report Potential Surface Scan
        let p_scan = from_file(Path::new("tests/gaussian_outputs/Tetrazine-scan.log")).unwrap();
        assert_eq!(p_scan.calc_type.as_deref(), Some("Potential Surface Scan"));
    }

    #[test]
    fn molden_properties_ecp_nval_pseudo_and_atoms_zeff_net_charge() {
        // Molpro-style Molden with ECP on Au (`_LASTNELEC = 20.0` = 19 valence on Au + 1 on H):
        // Net charge must be `19 + 1 - 20 = 0`, NOT `79 + 1 - 20 = +60`.
        for ecp_molden in [
            "\
[Molden Format]
[Molpro variables]
_PROGRAM= RHF-SCF
_LASTNELEC= 20.0000000000000
_LASTSPIN= 0.0000000000000
[Nval]
Au 19
[Atoms] Angs
Au  1  79   0.000000   0.000000   0.000000
H   2   1   0.000000   0.000000   1.520000
",
            "\
[Molden Format]
[Molpro variables]
_PROGRAM= RHF-SCF
_LASTNELEC= 20.0000000000000
_LASTSPIN= 0.0000000000000
[Atoms] Angs
Au  1  79   0.000000   0.000000   0.000000
H   2   1   0.000000   0.000000   1.520000
[Pseudo]
Au  1  19
",
            "\
[Molden Format]
[Molpro variables]
_PROGRAM= RHF-SCF
_LASTNELEC= 20.0000000000000
_LASTSPIN= 0.0000000000000
[Atoms] Angs
Au  1  19   0.000000   0.000000   0.000000
H   2   1   0.000000   0.000000   1.520000
",
        ] {
            let tmp = std::env::temp_dir().join(format!(
                "cmdview_molpro_ecp_{}.molden",
                std::process::id()
            ));
            std::fs::write(&tmp, ecp_molden).unwrap();
            let props = from_file(&tmp).expect("parse Molpro ECP properties");
            let _ = std::fs::remove_file(&tmp);
            assert_eq!(props.formula.as_deref(), Some("AuH"));
            assert_eq!(
                props.charge,
                Some(0),
                "ECP valence electron count must be subtracted from effective nuclear charge sum (got {:?}) for:\n{ecp_molden}",
                props.charge
            );
        }
    }
}
