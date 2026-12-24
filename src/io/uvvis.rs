//! Parsers and spectrum evaluators for TD-DFT / TDA excited states, UV-Vis, ECD,
//! and periodic dielectric optical absorption (Gaussian, ORCA, and VASP vasprun.xml).

use crate::io::formats::vasp::xml_tag_text;
use crate::io::text::{parse_f64, read_lossy_line};
use crate::io::trajectory::Program;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub const EV_TO_NM: f64 = 1239.841984332;
pub const EV_TO_CM1: f64 = 8065.54429;
/// 2 / (hbar * c) in eV^-1 cm^-1 for optical absorption coefficient alpha = (2 E / hbar c) * kappa
pub const ALPHA_PREFACTOR_CM1_PER_EV: f64 = 1.013546143e5;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum OpticalKind {
    #[default]
    UvVis,
    Ecd,
}

impl OpticalKind {
    pub fn label(self) -> &'static str {
        match self {
            OpticalKind::UvVis => "UV-Vis",
            OpticalKind::Ecd => "ECD",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum OpticalAxis {
    #[default]
    Nm,
    Ev,
}

impl OpticalAxis {
    pub fn next(self) -> Self {
        match self {
            OpticalAxis::Nm => OpticalAxis::Ev,
            OpticalAxis::Ev => OpticalAxis::Nm,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            OpticalAxis::Nm => "nm",
            OpticalAxis::Ev => "eV",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Broadening {
    #[default]
    Gaussian,
    Lorentzian,
}

impl Broadening {
    pub fn next(self) -> Self {
        match self {
            Broadening::Gaussian => Broadening::Lorentzian,
            Broadening::Lorentzian => Broadening::Gaussian,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Broadening::Gaussian => "Gauss",
            Broadening::Lorentzian => "Lorentz",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SpinFilter {
    #[default]
    All,
    Singlet,
    Triplet,
}

impl SpinFilter {
    pub fn next(self) -> Self {
        match self {
            SpinFilter::All => SpinFilter::Singlet,
            SpinFilter::Singlet => SpinFilter::Triplet,
            SpinFilter::Triplet => SpinFilter::All,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            SpinFilter::All => "All",
            SpinFilter::Singlet => "Singlet",
            SpinFilter::Triplet => "Triplet",
        }
    }
    pub fn matches(self, spin: SpinKind) -> bool {
        match self {
            SpinFilter::All => true,
            SpinFilter::Singlet => spin == SpinKind::Singlet,
            SpinFilter::Triplet => spin == SpinKind::Triplet,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SpinKind {
    Singlet,
    Triplet,
    Doublet,
    Other,
}

impl SpinKind {
    pub fn short(self) -> &'static str {
        match self {
            SpinKind::Singlet => "S",
            SpinKind::Triplet => "T",
            SpinKind::Doublet => "D",
            SpinKind::Other => "M",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum VaspOpticalMode {
    #[default]
    Absorption,
    EpsImag,
    EpsReal,
}

impl VaspOpticalMode {
    pub fn next(self) -> Self {
        match self {
            VaspOpticalMode::Absorption => VaspOpticalMode::EpsImag,
            VaspOpticalMode::EpsImag => VaspOpticalMode::EpsReal,
            VaspOpticalMode::EpsReal => VaspOpticalMode::Absorption,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            VaspOpticalMode::Absorption => "Abs a",
            VaspOpticalMode::EpsImag => "Eps2",
            VaspOpticalMode::EpsReal => "Eps1",
        }
    }
    pub fn y_title(self) -> &'static str {
        match self {
            VaspOpticalMode::Absorption => "Absorption (cm-1)",
            VaspOpticalMode::EpsImag => "Imag Dielectric (eps2)",
            VaspOpticalMode::EpsReal => "Real Dielectric (eps1)",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Polarization {
    #[default]
    Iso,
    Xx,
    Yy,
    Zz,
}

impl Polarization {
    pub fn next(self) -> Self {
        match self {
            Polarization::Iso => Polarization::Xx,
            Polarization::Xx => Polarization::Yy,
            Polarization::Yy => Polarization::Zz,
            Polarization::Zz => Polarization::Iso,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Polarization::Iso => "Iso",
            Polarization::Xx => "XX",
            Polarization::Yy => "YY",
            Polarization::Zz => "ZZ",
        }
    }
    #[inline]
    pub fn select(self, v: [f32; 3]) -> f32 {
        match self {
            Polarization::Iso => (v[0] + v[1] + v[2]) / 3.0,
            Polarization::Xx => v[0],
            Polarization::Yy => v[1],
            Polarization::Zz => v[2],
        }
    }
}

#[derive(Clone, Debug)]
pub struct MoTransition {
    pub from: String,
    pub to: String,
    pub weight_pct: f32,
    pub deexcitation: bool,
}

#[derive(Clone, Debug)]
pub struct ExcitedState {
    pub index: usize,
    pub energy_ev: f32,
    pub wavelength_nm: f32,
    pub f_osc: f32,
    pub multiplicity: SpinKind,
    pub symmetry: String,
    pub s2: Option<f32>,
    pub rotatory: Option<f32>,
    pub transitions: Vec<MoTransition>,
}

impl ExcitedState {
    pub fn transition_summary(&self) -> String {
        if self.transitions.is_empty() {
            return "-".into();
        }
        let mut parts = Vec::new();
        for t in self.transitions.iter().take(2) {
            let arrow = if t.deexcitation { "<-" } else { "->" };
            parts.push(format!("{}{arrow}{} ({:.0}%)", t.from, t.to, t.weight_pct));
        }
        parts.join(", ")
    }
}

#[derive(Clone, Debug)]
pub enum UvVisData {
    Discrete {
        states: Vec<ExcitedState>,
        has_rotatory: bool,
    },
    Dielectric {
        energies_ev: Vec<f32>,
        eps_imag: Vec<[f32; 3]>,
        eps_real: Vec<[f32; 3]>,
        peaks: Vec<ExcitedState>,
    },
}

#[derive(Clone, Debug)]
pub struct UvVisSpectrum {
    pub program: Program,
    pub data: UvVisData,
}

impl UvVisSpectrum {
    pub fn from_file(path: &Path) -> Option<Self> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        if !matches!(ext.as_str(), "log" | "out" | "xml") {
            return None;
        }
        let mut file = std::fs::File::open(path).ok()?;
        Self::from_reader(&mut file)
    }

    pub fn from_reader<R: Read + Seek>(file: &mut R) -> Option<Self> {
        let program = detect_program(file)?;
        file.seek(SeekFrom::Start(0)).ok()?;
        let mut reader = BufReader::with_capacity(256 * 1024, file);
        match program {
            Program::Gaussian => parse_gaussian_tddft(&mut reader),
            Program::Orca => parse_orca_tddft(&mut reader),
            Program::Vasp => parse_vasp_optical(&mut reader),
            _ => None,
        }
    }

    pub fn is_dielectric(&self) -> bool {
        matches!(self.data, UvVisData::Dielectric { .. })
    }

    pub fn has_ecd(&self) -> bool {
        matches!(self.data, UvVisData::Discrete { has_rotatory: true, .. })
    }

    pub fn has_mixed_spin(&self) -> bool {
        let UvVisData::Discrete { states, .. } = &self.data else {
            return false;
        };
        let has_s = states.iter().any(|s| s.multiplicity == SpinKind::Singlet);
        let has_t = states.iter().any(|s| s.multiplicity == SpinKind::Triplet);
        has_s && has_t
    }

    pub fn states(&self) -> &[ExcitedState] {
        match &self.data {
            UvVisData::Discrete { states, .. } => states,
            UvVisData::Dielectric { peaks, .. } => peaks,
        }
    }

    /// Evaluates broadened UV-Vis molar absorptivity ε (L mol⁻¹ cm⁻¹) or ECD Δε (L mol⁻¹ cm⁻¹)
    /// at photon energy `e_ev` for discrete TD-DFT/TDA states.
    pub fn eval_discrete(
        &self,
        e_ev: f64,
        kind: OpticalKind,
        broadening: Broadening,
        fwhm_ev: f64,
        spin: SpinFilter,
    ) -> f64 {
        let UvVisData::Discrete { states, .. } = &self.data else {
            return 0.0;
        };
        let fwhm = fwhm_ev.clamp(0.02, 2.0);
        let delta_ev = fwhm / (2.0 * (2.0f64.ln()).sqrt());
        let gamma_ev = fwhm * 0.5;
        let delta_cm1 = delta_ev * EV_TO_CM1;
        let gamma_cm1 = gamma_ev * EV_TO_CM1;

        let mut sum = 0.0;
        for st in states {
            if !spin.matches(st.multiplicity) {
                continue;
            }
            let ei = st.energy_ev as f64;
            if ei <= 1e-4 {
                continue;
            }
            let de = e_ev - ei;
            match kind {
                OpticalKind::UvVis => {
                    let f = st.f_osc as f64;
                    if f <= 0.0 {
                        continue;
                    }
                    let contrib = match broadening {
                        Broadening::Gaussian => {
                            let u = de / delta_ev;
                            if u * u > 36.0 { continue; }
                            (1.3062974e8 / delta_cm1) * f * (-u * u).exp()
                        }
                        Broadening::Lorentzian => {
                            let de_cm1 = de * EV_TO_CM1;
                            (2.31526e8 / std::f64::consts::PI)
                                * f
                                * (gamma_cm1 / (de_cm1 * de_cm1 + gamma_cm1 * gamma_cm1))
                        }
                    };
                    sum += contrib;
                }
                OpticalKind::Ecd => {
                    let Some(r) = st.rotatory else { continue };
                    let r64 = r as f64;
                    if r64.abs() < 1e-9 {
                        continue;
                    }
                    let contrib = match broadening {
                        Broadening::Gaussian => {
                            let u = de / delta_ev;
                            if u * u > 36.0 { continue; }
                            (1.0 / (22.97 * std::f64::consts::PI.sqrt() * delta_ev))
                                * r64
                                * ei
                                * (-u * u).exp()
                        }
                        Broadening::Lorentzian => {
                            (1.0 / (22.97 * std::f64::consts::PI))
                                * r64
                                * ei
                                * (gamma_ev / (de * de + gamma_ev * gamma_ev))
                        }
                    };
                    sum += contrib;
                }
            }
        }
        sum
    }

    /// Evaluates VASP dielectric optical quantity at photon energy `e_ev` via linear interpolation.
    pub fn eval_dielectric(&self, e_ev: f64, mode: VaspOpticalMode, pol: Polarization) -> f64 {
        let UvVisData::Dielectric { energies_ev, eps_imag, eps_real, .. } = &self.data else {
            return 0.0;
        };
        if energies_ev.len() < 2 {
            return 0.0;
        }
        let target = e_ev as f32;
        if target < energies_ev[0] || target > *energies_ev.last().unwrap() {
            return 0.0;
        }
        let idx = energies_ev.partition_point(|&e| e < target);
        let (e1, e2) = if idx == 0 {
            (
                pol.select(eps_real[0]) as f64,
                pol.select(eps_imag[0]) as f64,
            )
        } else if idx >= energies_ev.len() {
            let last = energies_ev.len() - 1;
            (
                pol.select(eps_real[last]) as f64,
                pol.select(eps_imag[last]) as f64,
            )
        } else {
            let ea = energies_ev[idx - 1];
            let eb = energies_ev[idx];
            let t = if (eb - ea).abs() > 1e-9 {
                ((target - ea) / (eb - ea)).clamp(0.0, 1.0) as f64
            } else {
                0.0
            };
            let r_a = pol.select(eps_real[idx - 1]) as f64;
            let r_b = pol.select(eps_real[idx]) as f64;
            let i_a = pol.select(eps_imag[idx - 1]) as f64;
            let i_b = pol.select(eps_imag[idx]) as f64;
            (r_a + t * (r_b - r_a), i_a + t * (i_b - i_a))
        };
        match mode {
            VaspOpticalMode::EpsReal => e1,
            VaspOpticalMode::EpsImag => e2.max(0.0),
            VaspOpticalMode::Absorption => {
                let mag = (e1 * e1 + e2 * e2).sqrt();
                let kappa = ((mag - e1).max(0.0) * 0.5).sqrt();
                ALPHA_PREFACTOR_CM1_PER_EV * e_ev.max(0.0) * kappa
            }
        }
    }

    /// Computes clean default X-axis bounds `(x_min, x_max)` for the given axis & spin filter.
    pub fn x_range(&self, axis: OpticalAxis, spin: SpinFilter) -> (f64, f64) {
        match &self.data {
            UvVisData::Discrete { states, .. } => {
                let mut emin = f64::INFINITY;
                let mut emax = f64::NEG_INFINITY;
                for st in states {
                    if !spin.matches(st.multiplicity) || st.energy_ev <= 0.05 {
                        continue;
                    }
                    let e = st.energy_ev as f64;
                    emin = emin.min(e);
                    emax = emax.max(e);
                }
                if !emin.is_finite() {
                    return match axis {
                        OpticalAxis::Nm => (180.0, 600.0),
                        OpticalAxis::Ev => (1.5, 7.0),
                    };
                }
                match axis {
                    OpticalAxis::Ev => {
                        let span = (emax - emin).max(1.0);
                        let lo = (emin - span * 0.20).max(0.2);
                        let hi = emax + span * 0.20;
                        (lo, hi)
                    }
                    OpticalAxis::Nm => {
                        let l_min = EV_TO_NM / emax;
                        let l_max = EV_TO_NM / emin;
                        let pad = ((l_max - l_min) * 0.22).max(40.0);
                        let lo = (l_min - pad).max(100.0);
                        let hi = (l_max + pad).min(1200.0).max(lo + 50.0);
                        (lo, hi)
                    }
                }
            }
            UvVisData::Dielectric { energies_ev, .. } => {
                let max_e = energies_ev.last().copied().unwrap_or(10.0) as f64;
                match axis {
                    OpticalAxis::Ev => (0.0, max_e.min(12.0).max(2.0)),
                    OpticalAxis::Nm => (150.0, 900.0),
                }
            }
        }
    }
}

fn detect_program<R: Read + Seek>(file: &mut R) -> Option<Program> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    for _ in 0..2000 {
        let Some(line) = read_lossy_line(&mut reader, &mut buf) else { break };
        if line.contains("<modeling>") {
            return Some(Program::Vasp);
        }
        if line.contains("Entering Gaussian System")
            || line.contains("Gaussian 16")
            || line.contains("Gaussian 09")
            || line.contains("Gaussian 03")
            || line.contains("Excitation energies and oscillator strengths:")
        {
            return Some(Program::Gaussian);
        }
        if line.contains("O   R   C   A")
            || line.contains("ABSORPTION SPECTRUM VIA TRANSITION")
            || line.contains("TD-DFT/TDA EXCITED STATES")
            || line.contains("TD-DFT EXCITED STATES")
        {
            return Some(Program::Orca);
        }
    }
    None
}

// ============================================================================
// Gaussian TD-DFT / TDA parser (restricted, unrestricted, 50-50, singlets, triplets, CD)
// ============================================================================

fn parse_gaussian_spin(token: &str) -> (SpinKind, String) {
    let (mult_part, sym_part) = token.split_once('-').unwrap_or((token, "A"));
    let sym = if sym_part.is_empty() { "A".to_string() } else { sym_part.to_string() };
    let spin = match mult_part {
        "Singlet" => SpinKind::Singlet,
        "Triplet" => SpinKind::Triplet,
        "Doublet" => SpinKind::Doublet,
        other => match other.parse::<f32>() {
            Ok(m) if (m - 1.0).abs() < 0.45 => SpinKind::Singlet,
            Ok(m) if (m - 3.0).abs() < 0.45 => SpinKind::Triplet,
            Ok(m) if (m - 2.0).abs() < 0.45 => SpinKind::Doublet,
            _ => SpinKind::Other,
        },
    };
    (spin, sym)
}

fn parse_gaussian_tddft<R: BufRead>(reader: &mut R) -> Option<UvVisSpectrum> {
    let mut raw = Vec::with_capacity(256);

    let mut rot_vel: HashMap<usize, f32> = HashMap::new();
    let mut rot_len: HashMap<usize, f32> = HashMap::new();
    let mut cur_rot_vel: HashMap<usize, f32> = HashMap::new();
    let mut cur_rot_len: HashMap<usize, f32> = HashMap::new();

    #[derive(Clone, Copy, PartialEq)]
    enum Section {
        None,
        RotVel,
        RotLen,
        States,
    }
    let mut sec = Section::None;
    let mut states: Vec<ExcitedState> = Vec::new();
    let mut current: Option<ExcitedState> = None;

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let t = line.trim();

        if t.contains("R(velocity)") && t.contains("state") {
            sec = Section::RotVel;
            cur_rot_vel.clear();
            continue;
        }
        if t.contains("R(length)") && t.contains("state") {
            sec = Section::RotLen;
            cur_rot_len.clear();
            continue;
        }
        if t.starts_with("Excitation energies and oscillator strengths:") {
            if let Some(st) = current.take() {
                let _ = st;
            }
            states.clear();
            rot_vel = cur_rot_vel.clone();
            rot_len = cur_rot_len.clone();
            sec = Section::States;
            continue;
        }

        match sec {
            Section::RotVel | Section::RotLen => {
                let toks: Vec<&str> = t.split_whitespace().collect();
                if toks.len() >= 5 {
                    if let (Ok(idx), Ok(r)) = (toks[0].parse::<usize>(), toks[4].parse::<f32>()) {
                        if sec == Section::RotVel {
                            cur_rot_vel.insert(idx, r);
                        } else {
                            cur_rot_len.insert(idx, r);
                        }
                        continue;
                    }
                }
                sec = Section::None;
            }
            Section::States => {
                if t.starts_with("Excited State") {
                    if let Some(mut st) = current.take() {
                        finalize_transitions(&mut st);
                        states.push(st);
                    }
                    if let Some(st) = parse_gaussian_state_line(t) {
                        current = Some(st);
                    }
                    continue;
                }
                if let Some(st) = current.as_mut() {
                    if let Some(tr) = parse_gaussian_mo_line(t) {
                        st.transitions.push(tr);
                    } else if t.starts_with("SavETr:")
                        || t.starts_with("Leave Link")
                        || t.starts_with("Population analysis")
                        || t.starts_with("The electronic state")
                    {
                        if let Some(mut finished) = current.take() {
                            finalize_transitions(&mut finished);
                            states.push(finished);
                        }
                        sec = Section::None;
                    }
                }
            }
            Section::None => {}
        }
    }
    if let Some(mut st) = current.take() {
        finalize_transitions(&mut st);
        states.push(st);
    }

    if states.is_empty() {
        return None;
    }

    let mut has_rotatory = false;
    for st in &mut states {
        let r = rot_vel.get(&st.index).or_else(|| rot_len.get(&st.index)).copied();
        if let Some(rv) = r {
            st.rotatory = Some(rv);
            if rv.abs() > 1e-6 {
                has_rotatory = true;
            }
        }
    }

    Some(UvVisSpectrum {
        program: Program::Gaussian,
        data: UvVisData::Discrete { states, has_rotatory },
    })
}

fn parse_gaussian_state_line(line: &str) -> Option<ExcitedState> {
    // Example: "Excited State   4:  1.000-A      5.0896 eV  243.60 nm  f=0.1253  <S**2>=0.000"
    let (lhs, rhs) = line.split_once(':')?;
    let idx: usize = lhs.split_whitespace().last()?.parse().ok()?;
    let toks: Vec<&str> = rhs.split_whitespace().collect();
    if toks.len() < 6 {
        return None;
    }
    let (multiplicity, symmetry) = parse_gaussian_spin(toks[0]);
    let mut energy_ev = None;
    let mut wavelength_nm = None;
    let mut f_osc = 0.0f32;
    let mut s2 = None;

    for i in 1..toks.len() {
        if toks[i] == "eV" {
            energy_ev = toks[i - 1].parse::<f32>().ok();
        } else if toks[i] == "nm" {
            wavelength_nm = toks[i - 1].parse::<f32>().ok();
        } else if let Some(val) = toks[i].strip_prefix("f=") {
            f_osc = val.parse::<f32>().unwrap_or(0.0);
        } else if let Some(val) = toks[i].strip_prefix("<S**2>=") {
            s2 = val.parse::<f32>().ok();
        }
    }
    let e_ev = energy_ev?;
    let nm = wavelength_nm.unwrap_or_else(|| if e_ev > 1e-4 { (EV_TO_NM / e_ev as f64) as f32 } else { 0.0 });
    Some(ExcitedState {
        index: idx,
        energy_ev: e_ev,
        wavelength_nm: nm,
        f_osc: f_osc.max(0.0),
        multiplicity,
        symmetry,
        s2,
        rotatory: None,
        transitions: Vec::new(),
    })
}

fn parse_gaussian_mo_line(line: &str) -> Option<MoTransition> {
    let (deexc, sep) = if line.contains("->") {
        (false, "->")
    } else if line.contains("<-") {
        (true, "<-")
    } else {
        return None;
    };
    let (left, right) = line.split_once(sep)?;
    let from = left.trim();
    if from.is_empty() || !from.chars().next()?.is_ascii_digit() {
        return None;
    }
    let mut rit = right.split_whitespace();
    let to = rit.next()?;
    let coeff: f32 = rit.next()?.parse().ok()?;
    let unrestricted = from.ends_with('A') || from.ends_with('B');
    let weight_pct = if unrestricted {
        coeff * coeff * 100.0
    } else {
        2.0 * coeff * coeff * 100.0
    };
    Some(MoTransition {
        from: from.to_string(),
        to: to.to_string(),
        weight_pct,
        deexcitation: deexc,
    })
}

fn finalize_transitions(st: &mut ExcitedState) {
    st.transitions.sort_by(|a, b| b.weight_pct.total_cmp(&a.weight_pct));
    st.transitions.truncate(4);
}

// ============================================================================
// ORCA 5 & ORCA 6 TD-DFT / TDA parser (absorption electric dipole, CD, state MOs)
// ============================================================================

#[derive(Clone)]
struct OrcaStateBlock {
    mult_hint: SpinKind,
    state_num: usize,
    energy_ev: f32,
    s2: Option<f32>,
    transitions: Vec<MoTransition>,
}

fn parse_orca_tddft<R: BufRead>(reader: &mut R) -> Option<UvVisSpectrum> {
    let mut raw = Vec::with_capacity(256);

    #[derive(Clone, Copy, PartialEq)]
    enum Section {
        None,
        States,
        AbsElec,
        CdElec,
        CdVel,
    }

    let mut sec = Section::None;
    let mut cur_mult_hint = SpinKind::Singlet;
    let mut state_blocks: Vec<OrcaStateBlock> = Vec::new();
    let mut cur_block: Option<OrcaStateBlock> = None;

    let mut abs_states: Vec<(Option<(SpinKind, usize)>, ExcitedState)> = Vec::new();
    let mut cd_vel: Vec<(f32, f32)> = Vec::new(); // (energy_ev, R)
    let mut cd_elec: Vec<(f32, f32)> = Vec::new();

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let t = line.trim();

        if t.contains("EXCITED STATES")
            && (t.contains("TD-DFT") || t.contains("TDA") || t.contains("CIS"))
        {
            if let Some(b) = cur_block.take() {
                state_blocks.push(b);
            }
            cur_mult_hint = if t.contains("TRIPLET") {
                SpinKind::Triplet
            } else if t.contains("SINGLET") {
                SpinKind::Singlet
            } else {
                SpinKind::Other
            };
            if cur_mult_hint == SpinKind::Singlet {
                // Start of a new TDDFT output cycle (e.g., opt step): clear older state list
                state_blocks.clear();
            }
            sec = Section::States;
            continue;
        }
        if t.contains("ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS") {
            if let Some(b) = cur_block.take() {
                state_blocks.push(b);
            }
            abs_states.clear();
            cd_vel.clear();
            cd_elec.clear();
            sec = Section::AbsElec;
            continue;
        }
        if t.contains("ABSORPTION SPECTRUM VIA TRANSITION VELOCITY DIPOLE MOMENTS") {
            sec = Section::None;
            continue;
        }
        if t.contains("CD SPECTRUM VIA TRANSITION VELOCITY DIPOLE MOMENTS") {
            cd_vel.clear();
            sec = Section::CdVel;
            continue;
        }
        if t == "CD SPECTRUM" || t.contains("CD SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS") {
            cd_elec.clear();
            sec = Section::CdElec;
            continue;
        }

        match sec {
            Section::States => {
                if t.starts_with("STATE") && t.contains("E=") {
                    if let Some(b) = cur_block.take() {
                        state_blocks.push(b);
                    }
                    if let Some(b) = parse_orca_state_header(t, cur_mult_hint) {
                        cur_block = Some(b);
                    }
                    continue;
                }
                if let Some(b) = cur_block.as_mut() {
                    if let Some(tr) = parse_orca_mo_line(t) {
                        b.transitions.push(tr);
                    } else if t.starts_with("-----") && !b.transitions.is_empty() {
                        if let Some(done) = cur_block.take() {
                            state_blocks.push(done);
                        }
                        sec = Section::None;
                    }
                }
            }
            Section::AbsElec => {
                if t.is_empty() {
                    if !abs_states.is_empty() {
                        sec = Section::None;
                    }
                    continue;
                }
                if t.starts_with("---")
                    || t.starts_with("State")
                    || t.starts_with("Transition")
                    || t.starts_with("(cm-1)")
                    || t.starts_with("(eV)")
                {
                    continue;
                }
                if let Some(entry) = parse_orca_abs_row(t) {
                    abs_states.push(entry);
                }
            }
            Section::CdVel | Section::CdElec => {
                if t.is_empty() {
                    let has_any = if sec == Section::CdVel { !cd_vel.is_empty() } else { !cd_elec.is_empty() };
                    if has_any {
                        sec = Section::None;
                    }
                    continue;
                }
                if t.starts_with("---")
                    || t.starts_with("State")
                    || t.starts_with("Transition")
                    || t.starts_with("(cm-1)")
                    || t.starts_with("(eV)")
                {
                    continue;
                }
                if let Some((e_ev, r)) = parse_orca_cd_row(t) {
                    if sec == Section::CdVel {
                        cd_vel.push((e_ev, r));
                    } else {
                        cd_elec.push((e_ev, r));
                    }
                }
            }
            Section::None => {}
        }
    }
    if let Some(b) = cur_block.take() {
        state_blocks.push(b);
    }

    if abs_states.is_empty() {
        return None;
    }

    // Merge MO transitions and <S**2> from STATE blocks into ABSORPTION SPECTRUM rows
    let cd_list = if !cd_vel.is_empty() { &cd_vel } else { &cd_elec };
    let mut has_rotatory = false;
    let mut used_block = vec![false; state_blocks.len()];
    let mut states = Vec::with_capacity(abs_states.len());

    for (row_idx, (key, mut st)) in abs_states.into_iter().enumerate() {
        // Match state block: first by (multiplicity, state_num), else by closest energy
        let matched = key.and_then(|(mk, snum)| {
            state_blocks
                .iter()
                .enumerate()
                .position(|(bi, b)| !used_block[bi] && b.mult_hint == mk && b.state_num == snum)
        }).or_else(|| {
            state_blocks
                .iter()
                .enumerate()
                .filter(|(bi, b)| !used_block[*bi] && (b.energy_ev - st.energy_ev).abs() < 0.03)
                .min_by(|(_, a), (_, b)| {
                    (a.energy_ev - st.energy_ev)
                        .abs()
                        .total_cmp(&(b.energy_ev - st.energy_ev).abs())
                })
                .map(|(bi, _)| bi)
        });
        if let Some(bi) = matched {
            used_block[bi] = true;
            st.s2 = state_blocks[bi].s2;
            st.transitions = state_blocks[bi].transitions.clone();
            finalize_transitions(&mut st);
        }

        // Attach CD rotatory strength by matching row index or energy
        let rot = cd_list
            .get(row_idx)
            .filter(|(ce, _)| (*ce - st.energy_ev).abs() < 0.03)
            .map(|&(_, r)| r)
            .or_else(|| {
                cd_list
                    .iter()
                    .find(|(ce, _)| (*ce - st.energy_ev).abs() < 0.02)
                    .map(|&(_, r)| r)
            });
        if let Some(r) = rot {
            st.rotatory = Some(r);
            if r.abs() > 1e-6 {
                has_rotatory = true;
            }
        }
        states.push(st);
    }

    // Sort ascending by excitation energy and assign 1-based display index
    states.sort_by(|a, b| a.energy_ev.total_cmp(&b.energy_ev));
    for (k, st) in states.iter_mut().enumerate() {
        st.index = k + 1;
    }

    Some(UvVisSpectrum {
        program: Program::Orca,
        data: UvVisData::Discrete { states, has_rotatory },
    })
}

fn parse_orca_state_header(line: &str, default_mult: SpinKind) -> Option<OrcaStateBlock> {
    // Example: "STATE  1:  E=   0.170149 au      4.630 eV    37343.3 cm**-1 <S**2> =   0.000000 Mult 1"
    let (lhs, rhs) = line.split_once(':')?;
    let state_num: usize = lhs.split_whitespace().last()?.parse().ok()?;
    let toks: Vec<&str> = rhs.split_whitespace().collect();
    let mut energy_ev = None;
    let mut s2 = None;
    let mut mult = default_mult;
    for i in 0..toks.len() {
        if toks[i] == "eV" && i > 0 {
            energy_ev = toks[i - 1].parse::<f32>().ok();
        } else if toks[i] == "<S**2>" && i + 2 < toks.len() && toks[i + 1] == "=" {
            s2 = toks[i + 2].parse::<f32>().ok();
        } else if toks[i] == "Mult" && i + 1 < toks.len() {
            if let Ok(m) = toks[i + 1].parse::<usize>() {
                mult = match m {
                    1 => SpinKind::Singlet,
                    2 => SpinKind::Doublet,
                    3 => SpinKind::Triplet,
                    _ => SpinKind::Other,
                };
            }
        }
    }
    Some(OrcaStateBlock {
        mult_hint: mult,
        state_num,
        energy_ev: energy_ev?,
        s2,
        transitions: Vec::new(),
    })
}

fn parse_orca_mo_line(line: &str) -> Option<MoTransition> {
    // Example: "26a ->  29a  :     0.987777 (c=  0.99386962)"
    let (left, right) = line.split_once("->")?;
    let from = left.trim();
    if from.is_empty() || !from.chars().next()?.is_ascii_digit() {
        return None;
    }
    let (to_part, val_part) = right.split_once(':')?;
    let to = to_part.trim();
    let weight: f32 = val_part.split_whitespace().next()?.parse().ok()?;
    Some(MoTransition {
        from: from.to_string(),
        to: to.to_string(),
        weight_pct: weight * 100.0,
        deexcitation: false,
    })
}

fn parse_orca6_target(tok: &str) -> (Option<(SpinKind, usize)>, SpinKind, String) {
    // Example: "2-1A" -> state_num=2, mult=1 (Singlet), sym="A"
    // Example: "1-3A" -> state_num=1, mult=3 (Triplet), sym="A"
    let Some((num_s, rest)) = tok.split_once('-') else {
        return (None, SpinKind::Other, "A".into());
    };
    let snum = num_s.parse::<usize>().ok();
    let mult_digit: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let sym = rest[mult_digit.len()..].to_string();
    let sym = if sym.is_empty() { "A".into() } else { sym };
    let spin = match mult_digit.parse::<usize>() {
        Ok(1) => SpinKind::Singlet,
        Ok(2) => SpinKind::Doublet,
        Ok(3) => SpinKind::Triplet,
        _ => SpinKind::Other,
    };
    (snum.map(|n| (spin, n)), spin, sym)
}

fn parse_orca_abs_row(line: &str) -> Option<(Option<(SpinKind, usize)>, ExcitedState)> {
    let toks: Vec<&str> = line.split_whitespace().collect();
    if toks.len() < 4 {
        return None;
    }
    if toks.get(1) == Some(&"->") {
        // ORCA 6 format: 0-1A -> 2-1A   4.781665   38566.7   259.3   0.065193833 ...
        if toks.len() < 7 {
            return None;
        }
        let (key, spin, sym) = parse_orca6_target(toks[2]);
        let energy_ev: f32 = toks[3].parse().ok()?;
        let wavelength_nm: f32 = toks[5].parse().ok()?;
        let f_osc: f32 = toks[6].parse().unwrap_or(0.0);
        Some((
            key,
            ExcitedState {
                index: 0,
                energy_ev,
                wavelength_nm,
                f_osc: f_osc.max(0.0),
                multiplicity: spin,
                symmetry: sym,
                s2: None,
                rotatory: None,
                transitions: Vec::new(),
            },
        ))
    } else {
        // ORCA 5 format: 1   32200.3   310.6   0.239858534 ...  OR  11  27544.0  363.1  spin forbidden (mult=3)
        let snum: usize = toks[0].parse().ok()?;
        let cm1: f64 = toks[1].parse().ok()?;
        let energy_ev = (cm1 / EV_TO_CM1) as f32;
        let wavelength_nm: f32 = toks[2].parse().ok()?;
        let (f_osc, spin) = if line.contains("spin forbidden") {
            let mult = if line.contains("mult=3") {
                SpinKind::Triplet
            } else if line.contains("mult=2") {
                SpinKind::Doublet
            } else {
                SpinKind::Other
            };
            (0.0, mult)
        } else {
            (toks[3].parse::<f32>().ok()?.max(0.0), SpinKind::Singlet)
        };
        let key = (spin == SpinKind::Singlet).then_some((SpinKind::Singlet, snum));
        Some((
            key,
            ExcitedState {
                index: snum,
                energy_ev,
                wavelength_nm,
                f_osc,
                multiplicity: spin,
                symmetry: "A".into(),
                s2: None,
                rotatory: None,
                transitions: Vec::new(),
            },
        ))
    }
}

fn parse_orca_cd_row(line: &str) -> Option<(f32, f32)> {
    let toks: Vec<&str> = line.split_whitespace().collect();
    if toks.len() < 4 {
        return None;
    }
    if toks.get(1) == Some(&"->") {
        // ORCA 6: 0-1A -> 2-1A  4.781665  38566.7  259.3  0.06945 ...
        if toks.len() < 7 {
            return None;
        }
        let e_ev: f32 = toks[3].parse().ok()?;
        let r: f32 = toks[6].parse().unwrap_or(0.0);
        Some((e_ev, r))
    } else {
        // ORCA 5: 1  32200.3  310.6  184.92696 ...  OR  11  27544.0  363.1  spin forbidden
        let _idx: usize = toks[0].parse().ok()?;
        let cm1: f64 = toks[1].parse().ok()?;
        let e_ev = (cm1 / EV_TO_CM1) as f32;
        let r = if line.contains("spin forbidden") {
            0.0
        } else {
            toks[3].parse::<f32>().ok()?
        };
        Some((e_ev, r))
    }
}

// ============================================================================
// VASP vasprun.xml optical absorption parser (<dielectricfunction> + <opticaltransitions>)
// ============================================================================

fn parse_vasp_optical<R: BufRead>(reader: &mut R) -> Option<UvVisSpectrum> {
    let mut raw = Vec::with_capacity(256);

    let mut in_opt_trans = false;
    let mut in_diel = false;
    let mut in_imag = false;
    let mut in_real = false;

    let mut energies_imag: Vec<f32> = Vec::new();
    let mut eps_imag: Vec<[f32; 3]> = Vec::new();
    let mut eps_real: Vec<[f32; 3]> = Vec::new();
    // Retain up to 120 strongest transitions from <opticaltransitions> (energy_ev, strength)
    let mut top_trans: Vec<(f32, f32)> = Vec::new();

    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let t = line.trim();

        if t.contains("<varray") && t.contains("name=\"opticaltransitions\"") {
            in_opt_trans = true;
            top_trans.clear();
            continue;
        }
        if in_opt_trans {
            if t.contains("</varray>") {
                in_opt_trans = false;
            } else if t.contains("<v>") {
                if let Some(txt) = xml_tag_text(t, "v") {
                    let mut it = txt.split_whitespace();
                    if let (Some(es), Some(fs)) = (it.next(), it.next()) {
                        if let (Some(e), Some(f)) = (parse_f64(es), parse_f64(fs)) {
                            if e > 0.05 && f > 1e-3 {
                                push_top_transition(&mut top_trans, e as f32, f as f32, 120);
                            }
                        }
                    }
                }
            }
            continue;
        }

        if t.contains("<dielectricfunction") {
            in_diel = true;
            in_imag = false;
            in_real = false;
            energies_imag.clear();
            eps_imag.clear();
            eps_real.clear();
            continue;
        }
        if !in_diel {
            continue;
        }
        if t.contains("</dielectricfunction>") {
            in_diel = false;
            in_imag = false;
            in_real = false;
            continue;
        }
        if t.contains("<imag>") {
            in_imag = true;
            in_real = false;
            continue;
        }
        if t.contains("</imag>") {
            in_imag = false;
            continue;
        }
        if t.contains("<real>") {
            in_real = true;
            in_imag = false;
            continue;
        }
        if t.contains("</real>") {
            in_real = false;
            continue;
        }
        if (in_imag || in_real) && t.contains("<r>") {
            if let Some(txt) = xml_tag_text(t, "r") {
                let mut it = txt.split_whitespace();
                if let (Some(es), Some(xxs), Some(yys), Some(zzs)) =
                    (it.next(), it.next(), it.next(), it.next())
                {
                    if let (Some(e), Some(xx), Some(yy), Some(zz)) =
                        (parse_f64(es), parse_f64(xxs), parse_f64(yys), parse_f64(zzs))
                    {
                        if in_imag {
                            energies_imag.push(e as f32);
                            eps_imag.push([xx as f32, yy as f32, zz as f32]);
                        } else {
                            eps_real.push([xx as f32, yy as f32, zz as f32]);
                        }
                    }
                }
            }
        }
    }

    let n = energies_imag.len().min(eps_imag.len()).min(eps_real.len());
    if n < 2 {
        return None;
    }
    energies_imag.truncate(n);
    eps_imag.truncate(n);
    eps_real.truncate(n);

    // Build table peaks from top <opticaltransitions> (sorted by energy), or pick local maxima of eps2
    let peaks: Vec<ExcitedState> = if !top_trans.is_empty() {
        top_trans.sort_by(|a, b| a.0.total_cmp(&b.0));
        top_trans
            .into_iter()
            .enumerate()
            .map(|(k, (e_ev, strength))| ExcitedState {
                index: k + 1,
                energy_ev: e_ev,
                wavelength_nm: (EV_TO_NM / e_ev as f64) as f32,
                f_osc: strength,
                multiplicity: SpinKind::Singlet,
                symmetry: "Opt".into(),
                s2: None,
                rotatory: None,
                transitions: Vec::new(),
            })
            .collect()
    } else {
        let mut found = Vec::new();
        for i in 1..n - 1 {
            let y0 = (eps_imag[i - 1][0] + eps_imag[i - 1][1] + eps_imag[i - 1][2]) / 3.0;
            let y1 = (eps_imag[i][0] + eps_imag[i][1] + eps_imag[i][2]) / 3.0;
            let y2 = (eps_imag[i + 1][0] + eps_imag[i + 1][1] + eps_imag[i + 1][2]) / 3.0;
            if y1 > y0 && y1 >= y2 && y1 > 0.05 && energies_imag[i] > 0.05 {
                let e_ev = energies_imag[i];
                found.push(ExcitedState {
                    index: found.len() + 1,
                    energy_ev: e_ev,
                    wavelength_nm: (EV_TO_NM / e_ev as f64) as f32,
                    f_osc: y1,
                    multiplicity: SpinKind::Singlet,
                    symmetry: "Peak".into(),
                    s2: None,
                    rotatory: None,
                    transitions: Vec::new(),
                });
            }
        }
        found
    };

    Some(UvVisSpectrum {
        program: Program::Vasp,
        data: UvVisData::Dielectric {
            energies_ev: energies_imag,
            eps_imag,
            eps_real,
            peaks,
        },
    })
}

fn push_top_transition(top: &mut Vec<(f32, f32)>, e_ev: f32, f: f32, max_keep: usize) {
    if top.len() < max_keep {
        top.push((e_ev, f));
        return;
    }
    if let Some((min_idx, &(_, min_f))) = top
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.1.total_cmp(&b.1))
    {
        if f > min_f {
            top[min_idx] = (e_ev, f);
        }
    }
}
